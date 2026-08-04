#ifndef POWER_RUNE_TRACKER_H
#define POWER_RUNE_TRACKER_H

#include "YoloPoseInfer.h"
#include "PowerRunePoseSolver.h"
#include "CoordinateTransform.h"
#include "YAxisFilter.h"
#include "RollPredictor.h"
#include "PowerRuneVisualizer.h"

#include <opencv2/opencv.hpp>
#include <chrono>

/**
 * @brief 能量机关追踪流水线
 *
 * 将 process_start 到 process_end 之间的全部处理流程封装为单一类：
 *   设置相机位姿 → 推理 → 位姿解算 → 坐标转换 → Y轴滤波 → 预测 → 可视化渲染
 *
 * 内部拥有并初始化所有数据处理组件（PowerRunePoseSolver、CoordinateTransform、
 * YAxisFilter、PowerRuneVisualizer），外部只需传入 YoloPoseInfer 推理器。
 *
 * 所有时间点均来自外部传入的 frame_timestamp，内部不调用 chrono::steady_clock::now()。
 */
class PowerRuneTracker {
public:
    struct ProcessResult {
        cv::Mat display;
        size_t detection_count = 0;
    };

    /**
     * @param infer            YOLO推理器（外部传入，生命周期由调用者管理）
     * @param intrinsics       相机内参，用于构造 PowerRunePoseSolver
     * @param distortion       畸变系数，用于构造 PowerRunePoseSolver
     * @param conf_threshold   推理置信度阈值
     */
    PowerRuneTracker(YoloPoseInfer& infer,
                     const CameraIntrinsics& intrinsics,
                     const DistortionCoefficients& distortion,
                     float conf_threshold = 0.5f);

    /**
     * @brief 处理单帧图像
     * @param frame            输入图像
     * @param frame_timestamp  该帧的时间戳（来自输入源）
     * @return ProcessResult   包含绘制后的显示图像和检测数量
     */
    ProcessResult process(const cv::Mat& frame,
                          const std::chrono::steady_clock::time_point& frame_timestamp);

private:
    YoloPoseInfer& infer_;
    float conf_threshold_;
    std::chrono::steady_clock::time_point last_valid_timestamp_;

    // 内部拥有的数据处理组件
    PowerRunePoseSolver pose_solver_;
    CoordinateTransform coordinate_transform_;
    YAxisFilter y_axis_filter_;
    RollPredictor roll_predictor_;
    PowerRuneVisualizer visualizer_;

    std::chrono::steady_clock::time_point last_frame_timestamp_;
    bool first_frame_ = true;
};

#endif // POWER_RUNE_TRACKER_H