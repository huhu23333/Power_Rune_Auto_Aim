#ifndef POWER_RUNE_TRACKER_H
#define POWER_RUNE_TRACKER_H

#include "PowerRunePoseSolver.h"
#include "CoordinateTransform.h"
#include "YAxisFilter.h"
#include "YoloPoseInfer.h"

#include <opencv2/opencv.hpp>
#include <chrono>
#include <array>
#include <vector>
#include <string>

/**
 * @brief 封装能量机关位姿追踪的完整处理流程
 *
 * 包括位姿解算、坐标系转换、Y轴滤波、可视化绘制等功能。
 * 将 process 函数及其依赖的辅助函数、全局变量封装为类。
 */
class PowerRuneTracker {
public:
    // ==================== 类别名称 ====================
    static constexpr const char* CLASS_NAMES[] = {
        "R_red", "target_red", "arrow_red", "small_activating_red",
        "R_blue", "target_blue", "arrow_blue", "small_activating_blue"
    };

    // ==================== 颜色常量 ====================
    static const cv::Scalar COLOR_WHITE;
    static const cv::Scalar COLOR_BLACK;
    static const cv::Scalar COLOR_GRAY;

    // 6 种高饱和颜色 (BGR)
    static const cv::Scalar OBJECT_PALETTE[];
    static constexpr int OBJECT_PALETTE_SIZE = 6;

    /**
     * @brief 构造函数
     * @param intrinsics 相机内参
     */
    explicit PowerRuneTracker(const CameraIntrinsics& intrinsics);

    /**
     * @brief 处理检测结果, 进行位姿解算/滤波/可视化
     * @param image       待绘制的图像
     * @param detections  YOLO 检测结果
     * @param time        当前时间点
     */
    void process(cv::Mat& image,
                 const std::vector<PoseDetection>& detections,
                 std::chrono::steady_clock::time_point time);

private:
    // ==================== 五边形生成 ====================
    static std::vector<cv::Point3f> generatePentagonPoints();

    /**
     * @brief 绘制检测框和关键点(独立工具函数)
     * @param image       待绘制的图像
     * @param detections  检测结果
     */
    static void drawDetections(cv::Mat& image,
                               const std::vector<PoseDetection>& detections);

    /**
     * @brief 绘制五边形与三轴
     * 所有顶点(五边形/三轴终点/中心点)均通过 world→cam→PnP→image 流程投影
     * @param pentagon_color     五边形颜色, 若为纯黑则不绘制
     * @param pentagon_thickness 五边形线宽
     * @param axis_colors        三轴颜色数组(3个Scalar)
     * @param axis_thickness     三轴线宽
     * @param center_color       中心点颜色
     * @param center_radius      中心点半径
     */
    static void drawPoseAxes(
        cv::Mat& image,
        const cv::Vec3f& world_pos,
        const cv::Mat& world_rot_mat,
        const cv::Scalar& pentagon_color,
        int pentagon_thickness,
        const std::array<cv::Scalar, 3>& axis_colors,
        int axis_thickness,
        const cv::Scalar& center_color,
        int center_radius,
        const CoordinateTransform& coordinate_transform,
        const PowerRunePoseSolver& pose_solver);

    // ==================== 成员变量 ====================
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

    // 五边形顶点(局部坐标)
    static const std::vector<cv::Point3f> pentagon_local_;
};

#endif // POWER_RUNE_TRACKER_H