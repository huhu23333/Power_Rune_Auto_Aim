#include "RollPredictor.h"
#include "CoordinateTransform.h"
#include <cmath>
#include <algorithm>
#include <limits>
#include <ceres/ceres.h>

RollPredictor::RollPredictor(float max_time_window, int min_data_points, float queue_time_threshold, int correction_window)
    : max_time_window_(max_time_window)
    , queue_time_threshold_(std::min(queue_time_threshold, max_time_window))
    , min_data_points_(min_data_points)
    , correction_window_(std::max(1, std::min(correction_window, min_data_points)))
{
    resetState();
}

void RollPredictor::resetState()
{
    queue_.clear();
    big_params_   = BigParams();
    small_params_ = SmallParams();
    fit_valid_    = false;
    fit_method_   = FitMethod::BIG;
    correction_bias_ = 0.0f;
    first_update_ = true;
    continuous_roll_ = 0.0f;
    last_signed_roll_   = 0.0f;
    jump_count_          = 0;
    last_update_timestamp_ = std::chrono::steady_clock::time_point();
    latest_timestamp_     = std::chrono::steady_clock::time_point();
    posi_ = cv::Vec3f();
    y_axis_R_ = cv::Mat();
}

void RollPredictor::reset()
{
    if (!first_update_ && queue_.empty() && !fit_valid_) {
        return;  // 已经处于重置状态
    }
    resetState();
}

void RollPredictor::update(float roll_raw,
                           const std::chrono::steady_clock::time_point& timestamp,
                           cv::Vec3f posi,
                           cv::Mat y_axis_R)
{
    posi_ = posi;
    y_axis_R_ = y_axis_R;

    // 应用方向符号：反转时将 roll 取负，使拟合模型保持一致
    float signed_roll = roll_raw * static_cast<float>(direction_);

    // ---- 相位连续化 (unwrap)，仿照 YAxisFilter 的 jump 机制 ----
    if (!first_update_) {
        // 检测跨 ±π 边界跳变：roll 从负半周期跳到正半周期 → 逆跳
        //                       roll 从正半周期跳到负半周期 → 正跳
        if (last_signed_roll_ < -static_cast<float>(M_PI) / 2.0f &&
            signed_roll > static_cast<float>(M_PI) / 2.0f) {
            jump_count_ -= 1;
        } else if (last_signed_roll_ > static_cast<float>(M_PI) / 2.0f &&
                   signed_roll < -static_cast<float>(M_PI) / 2.0f) {
            jump_count_ += 1;
        }
    } else {
        first_update_ = false;
    }
    last_signed_roll_ = signed_roll;

    // 连续化值 = 带方向符号的原始值 + 累计整圈偏移
    constexpr float TWO_PI = 2.0f * static_cast<float>(M_PI);
    continuous_roll_ = signed_roll + static_cast<float>(jump_count_) * TWO_PI;

    // ---- 将当前数据点入队 (已带方向符号) ----
    queue_.push_back({continuous_roll_, timestamp});

    // ---- 移除队头过期数据 ----
    while (!queue_.empty()) {
        float dt = std::chrono::duration<float>(timestamp - queue_.front().timestamp).count();
        if (dt > max_time_window_) {
            queue_.pop_front();
        } else {
            break;
        }
    }

    // 记录更新时间戳
    last_update_timestamp_ = timestamp;
    latest_timestamp_      = timestamp;

    // ---- 执行拟合 ----
    performFit();
}

void RollPredictor::updateWithoutData(
    const std::chrono::steady_clock::time_point& timestamp)
{
    // 无观测数据时，仅根据时间推移偏移 o_t（保持 t=0 对应当前时刻）
    if (fit_valid_ && last_update_timestamp_.time_since_epoch().count() > 0) {
        float dt = std::chrono::duration<float>(timestamp - last_update_timestamp_).count();
        if (dt > 0.0f) {
            big_params_.o_t += dt;
            small_params_.o_t += dt;
        }
    }

    // 移除队头过期数据
    while (!queue_.empty()) {
        float dt = std::chrono::duration<float>(timestamp - queue_.front().timestamp).count();
        if (dt > max_time_window_) {
            queue_.pop_front();
        } else {
            break;
        }
    }

    // 检查拟合有效判据
    if (!checkFitValidity()) {
        fit_valid_ = false;
    }

    last_update_timestamp_ = timestamp;
    latest_timestamp_      = timestamp;
}

float RollPredictor::predict_roll(float delta_t) const
{
    if (!fit_valid_) {
        return 0.0f;
    }

    if (fit_method_ == FitMethod::SMALL) {
        // 线性模型: r = pi/3 * (t + o_t_small)
        float tau = delta_t + small_params_.o_t;
        return (static_cast<float>(M_PI) / 3.0f * tau + correction_bias_) * static_cast<float>(direction_);
    }

    // 标准模型: r_signed = -a/ω * cos(ω*(t+o_t)) + (2.090 - a)*(t+o_t)
    // 实际输出乘以 direction_ 恢复符号
    // delta_t 可为任意实数值（正值=未来，负值=过去）
    float tau = delta_t + big_params_.o_t;
    float cos_term = -big_params_.a / big_params_.omega * std::cos(big_params_.omega * tau);
    float linear_term = (2.090f - big_params_.a) * tau;
    return (cos_term + linear_term + correction_bias_) * static_cast<float>(direction_);
}

std::pair<cv::Vec3f, cv::Mat> RollPredictor::predict_posi_and_R(float delta_t) const
{
    if (!fit_valid_) {
        return {cv::Vec3f(0.0f, 0.0f, 0.0f), cv::Mat::eye(3, 3, CV_32FC1)};
    }
    return {
        posi_,
        y_axis_R_ * CoordinateTransform::eulerToRotationMatrix({0.0f, 0.0f, predict_roll(delta_t)})
    };
}

std::unique_ptr<std::function<std::pair<cv::Vec3f, cv::Mat>(float)>> RollPredictor::capturePredictor() const
{
    // 捕获调用时刻的所有状态：基本类型按值，cv::Mat 深度克隆，cv::Vec3f 按值
    float a     = big_params_.a;
    float omega = big_params_.omega;
    float ot    = big_params_.o_t;
    int   dir   = direction_;
    bool  valid = fit_valid_;
    FitMethod method = fit_method_;
    float ot_small  = small_params_.o_t;
    float bias      = correction_bias_;
    cv::Vec3f pos   = posi_;
    cv::Mat   y_axis_R = y_axis_R_.clone();  // 深度复制旋转矩阵

    auto func = [a, omega, ot, dir, valid, method, ot_small, bias, pos, y_axis_R](float delta_t) -> std::pair<cv::Vec3f, cv::Mat> {
        if (!valid) {
            return {cv::Vec3f(0.0f, 0.0f, 0.0f), cv::Mat::eye(3, 3, CV_32FC1)};
        }
        float predicted_roll;
        if (method == FitMethod::SMALL) {
            float tau = delta_t + ot_small;
            predicted_roll = (static_cast<float>(M_PI) / 3.0f * tau + bias) * static_cast<float>(dir);
        } else {
            // 与 predict_roll 完全一致的逻辑
            float tau = delta_t + ot;
            float cos_term    = -a / omega * std::cos(omega * tau);
            float linear_term = (2.090f - a) * tau;
            predicted_roll = (cos_term + linear_term + bias) * static_cast<float>(dir);
        }

        cv::Mat roll_R = CoordinateTransform::eulerToRotationMatrix({0.0f, 0.0f, predicted_roll});
        cv::Mat predicted_R = y_axis_R * roll_R;

        return {pos, predicted_R};
    };

    return std::make_unique<std::function<std::pair<cv::Vec3f, cv::Mat>(float)>>(std::move(func));
}

void RollPredictor::getVisualizationPoints(
    std::vector<std::pair<float, float>>& fitted_curve,
    std::vector<std::pair<float, float>>& raw_points,
    int num_samples) const
{
    fitted_curve.clear();
    raw_points.clear();

    if (!fit_valid_ || queue_.empty()) {
        return;
    }

    // 最新更新时间戳作为 t=0（由 latest_timestamp_ 维护）
    const auto now = latest_timestamp_;

    // ---- 处理原始观测点：t = 该点到最新数据的时间差（负数） ----
    for (const auto& dp : queue_) {
        float t = -std::chrono::duration<float>(now - dp.timestamp).count();
        raw_points.emplace_back(t, dp.continuous_roll * static_cast<float>(direction_));
    }

    // ---- 生成拟合曲线：从 t_min（最旧的 t）到 t=0 ----
    float t_min = raw_points.front().first;  // 最负的值

    if (num_samples < 2) num_samples = 2;
    float step = -t_min / static_cast<float>(num_samples - 1);

    for (int i = 0; i < num_samples; ++i) {
        float t = t_min + step * static_cast<float>(i);
        float r = predict_roll(t);
        fitted_curve.emplace_back(t, r);
    }
}

// Ceres 残差计算仿函数（AutoDiff 自动求导）
// 模型: r_pred = -a/ω * cos(ω*(t+o_t)) + (2.090 - a)*(t+o_t)
// 残差: res = r_obs - r_pred
struct RollResidual {
    double t;
    double r_obs;

    RollResidual(double ti, double ri) : t(ti), r_obs(ri) {}

    template <typename T>
    bool operator()(const T* const a, const T* const omega, const T* const ot, T* residual) const {
        T tau         = T(t) + ot[0];
        T cos_term    = -a[0] / omega[0] * ceres::cos(omega[0] * tau);
        T linear_term = (T(2.090) - a[0]) * tau;
        residual[0]   = r_obs - (cos_term + linear_term);
        return true;
    }
};

bool RollPredictor::checkFitValidity() const
{
    if (queue_.size() < static_cast<size_t>(min_data_points_)) {
        return false;
    }
    // 队列时间跨度判据：最新点与最旧点的时间差必须 >= queue_time_threshold_
    auto time_span = std::chrono::duration<float>(
        queue_.back().timestamp - queue_.front().timestamp).count();
    if (time_span < queue_time_threshold_) {
        return false;
    }
    return true;
}

void RollPredictor::performFit()
{
    if (!checkFitValidity()) {
        fit_valid_ = false;
        return;
    }

    // 当前时间点为 t=0
    const auto now = queue_.back().timestamp;

    // 预计算每个数据点的 t_i 和 r_i
    const size_t N = queue_.size();
    std::vector<double> t_values(N);
    std::vector<double> r_values(N);

    for (size_t i = 0; i < N; ++i) {
        // t_i < 0 (历史时间)
        t_values[i] = -std::chrono::duration<double>(now - queue_[i].timestamp).count();
        r_values[i] = static_cast<double>(queue_[i].continuous_roll);
    }

    // ============================================================
    // 拟合 "big" 模型 (非线性)
    // ============================================================

    // ω 的绝对约束
    constexpr double OMEGA_MIN = 1.884;
    constexpr double OMEGA_MAX = 2.000;
    constexpr double OMEGA_STEP = 0.005;       // 固定步长

    // o_t 范围：对每个数据点 (t_i, r_i)，从线性模型 r ≈ (2.090-a)*(t+o_t) 反推 o_t
    // a ∈ [0.780, 1.045] → 2.090-a ∈ [1.045, 1.310]
    // 忽略余弦小振幅 (≤0.555 rad) → o_t ∈ [r_i/1.310-t_i, r_i/1.045-t_i]
    // 对所有点取并集，外加半周期余弦相位裕度
    constexpr double SLOPE_MIN = 1.310;  // min(2.090-a)
    constexpr double SLOPE_MAX = 1.045;  // max(2.090-a)
    constexpr double PERIOD_MARGIN = M_PI / OMEGA_MIN;  // 半周期 ≈ 1.67s

    double ot_lower = std::numeric_limits<double>::max();
    double ot_upper = std::numeric_limits<double>::lowest();
    for (size_t i = 0; i < N; ++i) {
        double o_i_min = r_values[i] / SLOPE_MIN - t_values[i];
        double o_i_max = r_values[i] / SLOPE_MAX - t_values[i];
        if (o_i_min < ot_lower) ot_lower = o_i_min;
        if (o_i_max > ot_upper) ot_upper = o_i_max;
    }
    ot_lower -= PERIOD_MARGIN;
    ot_upper += PERIOD_MARGIN;
    constexpr double OT_STEP = 0.05;          // 固定步长

    // a 的约束
    constexpr double A_MIN = 0.780;
    constexpr double A_MAX = 1.045;

    double big_best_a     = 0.0;
    double big_best_omega = 0.0;
    double big_best_ot    = 0.0;
    double big_best_rmse  = std::numeric_limits<double>::max();

    for (double omega = OMEGA_MIN; omega <= OMEGA_MAX + 1e-9; omega += OMEGA_STEP) {
        for (double ot = ot_lower; ot <= ot_upper + 1e-9; ot += OT_STEP) {
            // 对于给定 (ω, o_t)，a 有闭式解
            // 模型: r = a * (-cos(ω·τ)/ω - τ) + 2.090·τ,  τ = t + o_t
            // 设 f_i = -cos(ω·τ_i)/ω - τ_i, y_i = r_i - 2.090·τ_i
            // → a = Σ(f_i·y_i) / Σ(f_i²)

            double sum_fy = 0.0;
            double sum_ff = 0.0;

            for (size_t i = 0; i < N; ++i) {
                double tau = t_values[i] + ot;
                double fi = -std::cos(omega * tau) / omega - tau;
                double yi = r_values[i] - 2.090 * tau;
                sum_fy += fi * yi;
                sum_ff += fi * fi;
            }

            if (sum_ff < 1e-12) continue;

            double a = sum_fy / sum_ff;
            a = std::max(A_MIN, std::min(A_MAX, a));  // 钳制

            // 计算 RMSE
            double sum_sq = 0.0;
            for (size_t i = 0; i < N; ++i) {
                double tau = t_values[i] + ot;
                double r_pred = -a / omega * std::cos(omega * tau) + (2.090 - a) * tau;
                double err = r_values[i] - r_pred;
                sum_sq += err * err;
            }
            double rmse = std::sqrt(sum_sq / static_cast<double>(N));

            if (rmse < big_best_rmse) {
                big_best_rmse  = rmse;
                big_best_a     = a;
                big_best_omega = omega;
                big_best_ot    = ot;
            }
        }
    }

    bool big_valid = (big_best_rmse < std::numeric_limits<double>::max());

    // ======== 使用 big 模型，第二阶段：Ceres 精化 ========

    if (!big_valid) {
        // big 完全无效，直接使用 small 模型（先拟合 small）
        double sum_t_small = 0.0, sum_r_small = 0.0;
        for (size_t i = 0; i < N; ++i) {
            sum_t_small += t_values[i];
            sum_r_small += r_values[i];
        }
        double small_o_t = (3.0 / M_PI) * (sum_r_small / static_cast<double>(N))
                         - (sum_t_small / static_cast<double>(N));
        fit_method_       = FitMethod::SMALL;
        small_params_.o_t = static_cast<float>(small_o_t);
        fit_valid_        = true;

        // 计算修正偏置
        int n = std::min(correction_window_, static_cast<int>(N));
        std::vector<double> biases(n);
        const double PI_OVER_3 = M_PI / 3.0;
        for (int i = 0; i < n; ++i) {
            size_t idx = N - n + static_cast<size_t>(i);
            double tau = t_values[idx] + small_o_t;
            biases[static_cast<size_t>(i)] = r_values[idx] - PI_OVER_3 * tau;
        }
        std::sort(biases.begin(), biases.end());
        if (n % 2 == 1) {
            correction_bias_ = static_cast<float>(biases[n / 2]);
        } else {
            correction_bias_ = static_cast<float>((biases[n / 2 - 1] + biases[n / 2]) * 0.5);
        }
        return;
    }

    // 缩小搜索范围：粗最优值周围 ± 步长 * 2，同时限制在原始边界内
    double omega_lower = std::max(OMEGA_MIN, big_best_omega - OMEGA_STEP * 2);
    double omega_upper = std::min(OMEGA_MAX, big_best_omega + OMEGA_STEP * 2);
    double ot_lower_ref = std::max(ot_lower, big_best_ot - OT_STEP * 2);
    double ot_upper_ref = std::min(ot_upper, big_best_ot + OT_STEP * 2);

    ceres::Problem problem;

    double a_ref     = big_best_a;
    double omega_ref = big_best_omega;
    double ot_ref    = big_best_ot;

    for (size_t i = 0; i < N; ++i) {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<RollResidual, 1, 1, 1, 1>(
                new RollResidual(t_values[i], r_values[i])),
            nullptr,
            &a_ref, &omega_ref, &ot_ref);
    }

    problem.SetParameterLowerBound(&a_ref, 0, A_MIN);
    problem.SetParameterUpperBound(&a_ref, 0, A_MAX);
    problem.SetParameterLowerBound(&omega_ref, 0, omega_lower);
    problem.SetParameterUpperBound(&omega_ref, 0, omega_upper);
    problem.SetParameterLowerBound(&ot_ref, 0, ot_lower_ref);
    problem.SetParameterUpperBound(&ot_ref, 0, ot_upper_ref);

    ceres::Solver::Options options;
    options.linear_solver_type  = ceres::DENSE_QR;
    options.minimizer_progress_to_stdout = false;
    options.max_num_iterations = 50;
    options.function_tolerance = 1e-6;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    // 取 Ceres 精化后的参数（失败时回退粗搜索）
    double big_final_a     = a_ref;
    double big_final_omega = omega_ref;
    double big_final_ot    = ot_ref;
    if (!(summary.termination_type == ceres::CONVERGENCE ||
          summary.termination_type == ceres::NO_CONVERGENCE)) {
        big_final_a     = big_best_a;
        big_final_omega = big_best_omega;
        big_final_ot    = big_best_ot;
    }

    // ============================================================
    // 用 Ceres 精化后参数计算 big 模型的 RMSE
    // ============================================================

    double big_refined_sum_sq = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double tau = t_values[i] + big_final_ot;
        double r_pred = -big_final_a / big_final_omega * std::cos(big_final_omega * tau)
                      + (2.090 - big_final_a) * tau;
        double err = r_values[i] - r_pred;
        big_refined_sum_sq += err * err;
    }
    double big_refined_rmse = std::sqrt(big_refined_sum_sq / static_cast<double>(N));

    // ============================================================
    // 拟合 "small" 模型 (线性 y = pi/3 * (t + o_t_small))
    // ============================================================
    // 闭式解: o_t_small = (3/π) * (Σr_i / N) - (Σt_i / N)

    double sum_t = 0.0, sum_r = 0.0;
    for (size_t i = 0; i < N; ++i) {
        sum_t += t_values[i];
        sum_r += r_values[i];
    }
    double small_o_t = (3.0 / M_PI) * (sum_r / static_cast<double>(N)) - (sum_t / static_cast<double>(N));

    double small_sum_sq = 0.0;
    const double PI_OVER_3 = M_PI / 3.0;
    for (size_t i = 0; i < N; ++i) {
        double r_pred = PI_OVER_3 * (t_values[i] + small_o_t);
        double err = r_values[i] - r_pred;
        small_sum_sq += err * err;
    }
    double small_rmse = std::sqrt(small_sum_sq / static_cast<double>(N));

    // ============================================================
    // 比较两个模型，选择 MSE (即 RMSE) 更小者
    // ============================================================

    if (small_rmse < big_refined_rmse) {
        fit_method_       = FitMethod::SMALL;
        small_params_.o_t = static_cast<float>(small_o_t);
        fit_valid_        = true;
    } else {
        fit_method_     = FitMethod::BIG;
        big_params_.a   = static_cast<float>(big_final_a);
        big_params_.omega = static_cast<float>(big_final_omega);
        big_params_.o_t = static_cast<float>(big_final_ot);
        fit_valid_      = true;
    }

    // ============================================================
    // 计算修正偏置：取最新 n 个数据点，用当前模型预测（不加偏置），
    // 计算偏置 = 真值 - 预测值，取中位数
    // ============================================================

    int n = std::min(correction_window_, static_cast<int>(N));
    std::vector<double> biases;
    biases.reserve(n);

    for (size_t i = N - n; i < N; ++i) {
        double pred;
        if (fit_method_ == FitMethod::SMALL) {
            double tau = t_values[i] + small_params_.o_t;
            pred = PI_OVER_3 * tau;
        } else {
            double tau = t_values[i] + big_params_.o_t;
            pred = -big_params_.a / big_params_.omega * std::cos(big_params_.omega * tau)
                 + (2.090 - big_params_.a) * tau;
        }
        biases.push_back(r_values[i] - pred);
    }

    std::sort(biases.begin(), biases.end());
    if (n % 2 == 1) {
        correction_bias_ = static_cast<float>(biases[n / 2]);
    } else {
        correction_bias_ = static_cast<float>((biases[n / 2 - 1] + biases[n / 2]) * 0.5);
    }
}
