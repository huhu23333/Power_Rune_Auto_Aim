#include "RollPredictor.h"
#include <cmath>
#include <algorithm>
#include <limits>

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
    fit_valid_    = false;
    first_update_ = true;
    continuous_roll_ = 0.0f;
    last_raw_roll_   = 0.0f;
    jump_count_    = 0;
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
    // ---- 相位连续化 (unwrap)，仿照 YAxisFilter 的 jump 机制 ----
    if (!first_update_) {
        // 检测跨 ±π 边界跳变：roll 从负半周期跳到正半周期 → 逆跳
        //                       roll 从正半周期跳到负半周期 → 正跳
        if (last_raw_roll_ < -static_cast<float>(M_PI) / 2.0f &&
            roll_raw > static_cast<float>(M_PI) / 2.0f) {
            jump_count_ -= 1;
        } else if (last_raw_roll_ > static_cast<float>(M_PI) / 2.0f &&
                   roll_raw < -static_cast<float>(M_PI) / 2.0f) {
            jump_count_ += 1;
        }
    } else {
        first_update_ = false;
    }
    last_raw_roll_ = roll_raw;

    // 连续化值 = 原始值 + 累计整圈偏移
    constexpr float TWO_PI = 2.0f * static_cast<float>(M_PI);
    continuous_roll_ = roll_raw + static_cast<float>(jump_count_) * TWO_PI;

    // ---- 将当前数据点入队 ----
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

    // ---- 执行拟合 ----
    if (static_cast<int>(queue_.size()) >= min_data_points_) {
        performFit();
    } else {
        fit_valid_ = false;
    }
}

float RollPredictor::predict(float delta_t) const
{
    if (!fit_valid_ || delta_t < 0.0f) {
        return 0.0f;
    }

    // r(t) = -a/ω * cos(ω*t) + (2.090 - a) * t
    float cos_term = -a_fitted_ / omega_fitted_ * std::cos(omega_fitted_ * delta_t);
    float linear_term = (2.090f - a_fitted_) * delta_t;
    return cos_term + linear_term;
}

void RollPredictor::performFit()
{
    if (queue_.size() < 2) {
        fit_valid_ = false;
        return;
    }

    // 当前时间点为 t=0
    const auto now = queue_.back().timestamp;

    // 预计算每个数据点的 t_i 和 r_i
    const size_t N = queue_.size();
    std::vector<float> t_values(N);
    std::vector<float> r_values(N);

    for (size_t i = 0; i < N; ++i) {
        // t_i < 0 (历史时间)
        t_values[i] = -std::chrono::duration<float>(now - queue_[i].timestamp).count();
        r_values[i] = queue_[i].continuous_roll;
    }

    // 网格搜索 omega ∈ [1.884, 2.000]
    constexpr float OMEGA_MIN  = 1.884f;
    constexpr float OMEGA_MAX  = 2.000f;
    constexpr float OMEGA_STEP = 0.001f;  // 约 0.058 rad/s 分辨率

    constexpr float A_MIN = 0.780f;
    constexpr float A_MAX = 1.045f;

    float best_a     = 0.0f;
    float best_omega = 0.0f;
    float best_rmse  = std::numeric_limits<float>::max();

    for (float omega = OMEGA_MIN; omega <= OMEGA_MAX; omega += OMEGA_STEP) {
        // 对于给定 omega，解析求解 a（最小二乘）
        // 模型: r = a * (-cos(ωt)/ω - t) + 2.090*t
        // 设 f_i = -cos(ω*t_i)/ω - t_i
        // 设 y_i = r_i - 2.090*t_i
        // 最小化 Σ(y_i - a*f_i)^2
        // → a = Σ(f_i * y_i) / Σ(f_i^2)

        float sum_fy = 0.0f;
        float sum_ff = 0.0f;

        for (size_t i = 0; i < N; ++i) {
            float ti = t_values[i];
            float fi = -std::cos(omega * ti) / omega - ti;
            float yi = r_values[i] - 2.090f * ti;

            sum_fy += fi * yi;
            sum_ff += fi * fi;
        }

        if (sum_ff < 1e-10f) continue;

        float a = sum_fy / sum_ff;

        // 钳制 a 到允许范围
        a = std::max(A_MIN, std::min(A_MAX, a));

        // 计算 RMSE: sqrt(Σ(r_i - r_pred)^2 / N)
        float sum_sq_err = 0.0f;
        for (size_t i = 0; i < N; ++i) {
            float ti = t_values[i];
            float r_pred = -a / omega * std::cos(omega * ti) + (2.090f - a) * ti;
            float err = r_values[i] - r_pred;
            sum_sq_err += err * err;
        }
        float rmse = std::sqrt(sum_sq_err / static_cast<float>(N));

        if (rmse < best_rmse) {
            best_rmse  = rmse;
            best_a     = a;
            best_omega = omega;
        }
    }

    if (best_rmse < std::numeric_limits<float>::max()) {
        a_fitted_     = best_a;
        omega_fitted_ = best_omega;
        fit_valid_    = true;
    } else {
        fit_valid_ = false;
    }
}