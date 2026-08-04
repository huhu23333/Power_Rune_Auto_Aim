#ifndef ROLL_PREDICTOR_H
#define ROLL_PREDICTOR_H

#include <deque>
#include <chrono>

/**
 * @brief 基于历史 roll 角数据的预测器，用于预测未来绕物体 Y 轴的旋转角度。
 *
 * 输入：欧拉角中的 roll 分量（范围 [-π, π]），内部自动做相位连续化 (unwrap)。
 * 模型：r(t) = -a/omega * cos(omega*t) + (2.090 - a) * t
 * 其中 t=0 对应当前时刻，a 和 omega 为拟合参数。
 *
 * 使用方式：
 *   1. 每帧调用 update(roll_raw, timestamp) 输入观测 roll 和时间戳
 *   2. 调用 predict(delta_t) 获取未来 delta_t 秒处的预测 roll
 *   3. 调用 isValid() 检查拟合是否有效
 */
class RollPredictor
{
public:
    /**
     * @brief 构造函数
     * @param max_time_window  队列中数据的最长保留时间（秒）
     * @param min_data_points  进行拟合所需的最小数据点数
     */
    RollPredictor(float max_time_window = 2.0f, int min_data_points = 10);

    /**
     * @brief 输入观测 roll 值和时间戳，内部做 unwrap 连续化、维护队列、执行拟合。
     * @param roll_raw   rotationMatrixToEuler 输出的 roll 分量（范围 [-π, π]）
     * @param timestamp  当前帧的时间戳
     */
    void update(float roll_raw,
                const std::chrono::steady_clock::time_point& timestamp);

    /**
     * @brief 基于拟合模型，预测未来 delta_t 秒处的 roll 值。
     * @param delta_t  预测时间（秒），> 0 表示向未来预测
     * @return 预测的连续 roll 值，若拟合无效则返回 0.0f
     */
    float predict(float delta_t) const;

    /**
     * @brief 重置预测器，清空队列和拟合状态。
     *        若已处于重置状态则自动跳过。
     */
    void reset();

    /**
     * @brief 当前拟合是否有效
     */
    bool isValid() const { return fit_valid_; }

    /**
     * @brief 获取拟合参数 a
     */
    float getA() const { return a_fitted_; }

    /**
     * @brief 获取拟合参数 omega
     */
    float getOmega() const { return omega_fitted_; }

    /**
     * @brief 获取当前连续化的 roll 值 r(0)
     */
    float getCurrentRoll() const { return continuous_roll_; }

private:
    struct DataPoint
    {
        float continuous_roll;
        std::chrono::steady_clock::time_point timestamp;
    };

    std::deque<DataPoint> queue_;
    float max_time_window_;
    int min_data_points_;

    // 拟合参数
    float a_fitted_     = 0.0f;
    float omega_fitted_ = 0.0f;
    bool  fit_valid_    = false;

    // 相位连续化 (unwrap) 状态（仿照 YAxisFilter 的 jump_a_ 机制）
    float last_raw_roll_    = 0.0f;
    float continuous_roll_  = 0.0f;
    int   jump_count_       = 0;
    bool  first_update_     = true;

    /**
     * @brief 将内部状态重置为初始值（由构造函数和 reset() 共用）
     */
    void resetState();

    /**
     * @brief 执行最小二乘拟合，结果存入 a_fitted_, omega_fitted_, fit_valid_
     */
    void performFit();
};

#endif // ROLL_PREDICTOR_H