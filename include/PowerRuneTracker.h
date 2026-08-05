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
#include <memory>
#include <vector>
#include <utility>

/**
 * @brief 流水线数据：贯穿所有处理阶段，各阶段只读之前阶段的数据，写入自己阶段的数据。
 *
 * 结构：总结构体 { 初始数据, 阶段1数据, 阶段2数据, 阶段3数据, 阶段4数据 }
 * 分支条件作为下阶段所需数据保存在本阶段产生数据中（如 Stage2Data::pose_valid）。
 */
struct PipelineData {
    // ==================== 初始数据（处理前外部传入） ====================
    struct InitialData {
        cv::Mat frame;
        std::chrono::steady_clock::time_point frame_timestamp;
        float cam_yaw   = 0.0f;
        float cam_pitch = 0.0f;
        float cam_roll  = 0.0f;
        float cam_x     = 0.0f;
        float cam_y     = 0.0f;
        float cam_z     = 0.0f;
    } initial;

    // ==================== 阶段1：推理 ====================
    struct Stage1Data {
        std::vector<PoseDetection> detections;
    } stage1;

    // ==================== 阶段2：位姿解算 + 坐标转换 ====================
    struct Stage2Data {
        CombinedPoseResult combined_pose;
        bool pose_valid = false;   // 供阶段3分支使用
        cv::Vec3f pr_world_posi   = cv::Vec3f(0, 0, 0);
        cv::Vec3f pr_world_euler  = cv::Vec3f(0, 0, 0);
        cv::Mat   pr_world_rot_mat;
    } stage2;

    // ==================== 阶段3：滤波 + 预测 ====================
    struct Stage3Data {
        float filtered_omega  = 0.0f;
        int   jump_a          = 0;
        bool  flip            = false;
        cv::Vec3f filtered_pos   = cv::Vec3f(0, 0, 0);
        cv::Mat   filtered_R;
        cv::Mat   predicted_R;
        float filtered_euler_roll = 0.0f;
        float angular_velocity    = 0.0f;
        // Roll 预测器输出
        bool  fit_valid    = false;
        float a_fitted     = 0.0f;
        float omega_fitted = 0.0f;
        float o_t_fitted   = 0.0f;
        int   direction    = 1;
        std::vector<std::pair<float, float>> fitted_curve;
        std::vector<std::pair<float, float>> raw_points;
    } stage3;

    // ==================== 阶段4：可视化绘制输出 ====================
    struct Stage4Data {
        cv::Mat display;
        size_t detection_count = 0;
    } stage4;
};

/**
 * @brief 能量机关追踪流水线
 *
 * 将 process 内部处理拆分为四个独立阶段：
 *   1. 推理 (Inference)
 *   2. 位姿解算 + 坐标转换 (Pose Estimation + Coordinate Transform)
 *   3. 滤波 + 预测 (Filtering + Prediction)
 *   4. 可视化绘制 (Visualization Rendering)
 *
 * 各阶段仅通过 PipelineData 读取之前阶段的产出、写入本阶段产出，
 * 不从外部或其他成员变量拿任何数据（全局常量和该阶段独占的处理组件除外）。
 */
class PowerRuneTracker {
public:
    struct ProcessResult {
        cv::Mat display;
        size_t detection_count = 0;
    };

    PowerRuneTracker();

    /**
     * @brief 处理单帧图像
     * @param frame            输入图像
     * @param frame_timestamp  该帧的时间戳（来自输入源）
     * @return ProcessResult   包含绘制后的显示图像和检测数量
     */
    ProcessResult process(const cv::Mat& frame,
                          const std::chrono::steady_clock::time_point& frame_timestamp);

private:
    // ==================== 阶段1：推理组件 ====================
    struct InferenceComponents {
        std::unique_ptr<YoloPoseInfer> infer_p;
    } inference_;

    // ==================== 阶段2：位姿解算 + 坐标转换组件 ====================
    struct PoseEstimationComponents {
        PowerRunePoseSolver pose_solver;
        CoordinateTransform coord_transform;
    } pose_estimation_;

    // ==================== 阶段3：滤波 + 预测组件 ====================
    struct FilterPredictComponents {
        YAxisFilter   y_axis_filter;
        RollPredictor roll_predictor;
        std::chrono::steady_clock::time_point last_valid_timestamp;
    } filter_predict_;

    // ==================== 阶段4：可视化绘制组件 ====================
    struct VisualizationComponents {
        PowerRuneVisualizer  visualizer;
        CoordinateTransform  coord_transform;
        PowerRunePoseSolver  pose_solver;   // 用于可视化中的3D→2D投影
    } visualization_;

    // ==================== 阶段方法 ====================
    void stage1_inference(PipelineData& data);
    void stage2_pose_estimation(PipelineData& data);
    void stage3_filter_predict(PipelineData& data);
    void stage4_visualization(PipelineData& data);
};

#endif // POWER_RUNE_TRACKER_H