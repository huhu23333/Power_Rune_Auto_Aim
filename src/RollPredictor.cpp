#include "RollPredictor.h"
#include <cmath>
#include <algorithm>
#include <limits>
#include <ceres/ceres.h>

RollPredictor::RollPredictor(float max_time_window, int min_data_points)
    : max_time_window_(max_time_window)
    , min_data_points_(min_data_points)
{
    resetState();
}

void RollPredictor::resetState()
{
    queue_.clear();
    a_fitted_     = 0.0f;
    omega_fitted_ = 0.0f;
    o_t_fitted_   = 0.0f;
    fit_valid_    = false;
    first_update_ = true;
    continuous_roll_ = 0.0f;
    last_raw_roll_   = 0.0f;
    jump_count_          = 0;
    last_update_timestamp_ = std::chrono::steady_clock::time_point();
}

void RollPredictor::reset()
{
    if (!first_update_ && queue_.empty() && !fit_valid_) {
        return;  // 已经处于重置状态
    }
    resetState();
}

void RollPredictor::update(float roll_raw,
                           const std::chrono::steady_clock::time_point& timestamp)
{
    // 应用方向符号：反转时将 roll 取负，使拟合模型保持一致
    float signed_roll = roll_raw * static_cast<float>(direction_);

    // ---- 相位连续化 (unwrap)，仿照 YAxisFilter 的 jump 机制 ----
    if (!first_update_) {
        // 检测跨 ±π 边界跳变：roll 从负半周期跳到正半周期 → 逆跳
        //                       roll 从正半周期跳到负半周期 → 正跳
        if (last_raw_roll_ < -static_cast<float>(M_PI) / 2.0f &&
            signed_roll > static_cast<float>(M_PI) / 2.0f) {
            jump_count_ -= 1;
        } else if (last_raw_roll_ > static_cast<float>(M_PI) / 2.0f &&
                   signed_roll < -static_cast<float>(M_PI) / 2.0f) {
            jump_count_ += 1;
        }
    } else {
        first_update_ = false;
    }
    last_raw_roll_ = signed_roll;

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

    // ---- 执行拟合 ----
    if (static_cast<int>(queue_.size()) >= min_data_points_) {
        performFit();
    } else {
        fit_valid_ = false;
    }
}

void RollPredictor::updateWithoutData(
    const std::chrono::steady_clock::time_point& timestamp)
{
    // 无观测数据时，仅根据时间推移偏移 o_t（保持 t=0 对应当前时刻）
    if (fit_valid_ && last_update_timestamp_.time_since_epoch().count() > 0) {
        float dt = std::chrono::duration<float>(timestamp - last_update_timestamp_).count();
        if (dt > 0.0f) {
            o_t_fitted_ += dt;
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

    // 若队列被清空则拟合失效
    if (queue_.empty()) {
        fit_valid_ = false;
    }

    last_update_timestamp_ = timestamp;
}

float RollPredictor::predict(float delta_t) const
{
    if (!fit_valid_ || delta_t < 0.0f) {
        return 0.0f;
    }

    // 标准模型: r_signed = -a/ω * cos(ω*(t+o_t)) + (2.090 - a)*(t+o_t)
    // 实际输出乘以 direction_ 恢复符号
    float tau = delta_t + o_t_fitted_;
    float cos_term = -a_fitted_ / omega_fitted_ * std::cos(omega_fitted_ * tau);
    float linear_term = (2.090f - a_fitted_) * tau;
    return (cos_term + linear_term) * static_cast<float>(direction_);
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

void RollPredictor::performFit()
{
    if (queue_.size() < 5) {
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

    // Ceres 非线性最小二乘：同时优化 a, ω, o_t 三个参数
    ceres::Problem problem;

    // 初始值取约束范围的中点
    double a_init     = 0.9125;  // (0.780 + 1.045) / 2
    double omega_init = 1.942;   // (1.884 + 2.000) / 2
    double ot_init    = 0.0;

    for (size_t i = 0; i < N; ++i) {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<RollResidual, 1, 1, 1, 1>(
                new RollResidual(t_values[i], r_values[i])),
            nullptr,
            &a_init, &omega_init, &ot_init);
    }

    // 设置参数边界（仅 a 和 omega 有约束，o_t 无约束）
    problem.SetParameterLowerBound(&a_init, 0, 0.780);
    problem.SetParameterUpperBound(&a_init, 0, 1.045);
    problem.SetParameterLowerBound(&omega_init, 0, 1.884);
    problem.SetParameterUpperBound(&omega_init, 0, 2.000);

    ceres::Solver::Options options;
    options.linear_solver_type  = ceres::DENSE_QR;
    options.minimizer_progress_to_stdout = false;
    options.max_num_iterations = 100;
    options.function_tolerance = 1e-6;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    if (summary.termination_type == ceres::CONVERGENCE ||
        summary.termination_type == ceres::NO_CONVERGENCE) {
        a_fitted_     = static_cast<float>(a_init);
        omega_fitted_ = static_cast<float>(omega_init);
        o_t_fitted_   = static_cast<float>(ot_init);
        fit_valid_    = true;
    } else {
        fit_valid_ = false;
    }
}