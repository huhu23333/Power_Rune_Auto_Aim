#ifndef POWER_RUNE_TRACKER_H
#define POWER_RUNE_TRACKER_H

#include "PowerRunePoseSolver.h"
#include "CoordinateTransform.h"
#include "YAxisFilter.h"
#include "YoloPoseInfer.h"

#include <opencv2/opencv.hpp>
#include <chrono>
#include <vector>

/**
 * @brief 追踪器数据处理结果
 *
 * 由 PowerRuneTracker::process 返回，包含所有需要可视化的数据。
 * main.cpp 可将其转换为 VisualizationData 传递给 PowerRuneVisualizer。
 */
struct TrackerResult {
    bool valid = false;

    // 原始解算结果 (世界坐标系)
    cv::Vec3f world_pos   = cv::Vec3f(0, 0, 0);
    cv::Vec3f world_euler = cv::Vec3f(0, 0, 0);
    cv::Mat   world_rot_mat;

    // 滤波后位姿
    cv::Vec3f filtered_pos;
    cv::Mat   filtered_R;

    // 预测位姿
    cv::Mat predicted_R;

    // 角速度与跳变信息
    float filtered_omega = 0.0f;
    int   jump_a         = 0;
    bool  flip           = false;
};

/**
 * @brief 封装能量机关位姿追踪的纯数据处理流程
 *
 * 包括位姿解算、坐标系转换、Y轴滤波等。
 * 所有可视化绘制逻辑已分离到 PowerRuneVisualizer 中。
 */
class PowerRuneTracker {
public:
    /**
     * @brief 构造函数
     * @param intrinsics 相机内参
     */
    explicit PowerRuneTracker(const CameraIntrinsics& intrinsics);

    /**
     * @brief 处理检测结果，进行位姿解算/坐标变换/滤波/预测
     * @param detections  YOLO 检测结果
     * @param time        当前时间点
     * @return TrackerResult 包含所有计算结果
     */
    TrackerResult process(
        const std::vector<PoseDetection>& detections,
        std::chrono::steady_clock::time_point time);

    /**
     * @brief 获取坐标转换器引用 (供外部可视化使用)
     */
    const CoordinateTransform& getCoordinateTransform() const { return coordinate_transform_; }

    /**
     * @brief 获取位姿解算器引用 (供外部可视化使用)
     */
    const PowerRunePoseSolver& getPoseSolver() const { return pose_solver_; }

private:
    CameraIntrinsics intrinsics_;
    DistortionCoefficients distortion_;
    PowerRunePoseSolver pose_solver_;
    CoordinateTransform coordinate_transform_;
    YAxisFilter y_axis_filter_;
    bool y_axis_filter_inited_;
    std::chrono::steady_clock::time_point y_axis_filter_last_time_;

    struct UpdateInfosStatic {
        bool flip = false;
        int a = 0;
    };
    UpdateInfosStatic update_infos_static_;
};

#endif // POWER_RUNE_TRACKER_H