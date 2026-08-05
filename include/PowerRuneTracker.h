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
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <stdexcept>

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
 * @brief 能量机关追踪流水线（异步阶段版本）
 *
 * 四个处理阶段各有独立线程，通过 start(data) 发起异步执行、isIdle() 轮询完成。
 * 构造时为每个阶段分配线程，析构时安全回收。
 */
class PowerRuneTracker {
public:
    struct ProcessResult {
        cv::Mat display;
        size_t detection_count = 0;
    };

    PowerRuneTracker();
    ~PowerRuneTracker();

    /**
     * @brief 处理单帧图像（同步风格：逐阶段 start → 轮询 isIdle → 下一阶段）
     * @param frame            输入图像
     * @param frame_timestamp  该帧的时间戳（来自输入源）
     * @return ProcessResult   包含绘制后的显示图像和检测数量
     */
    ProcessResult process(const cv::Mat& frame,
                          const std::chrono::steady_clock::time_point& frame_timestamp);

private:
    // ==================== 阶段1：推理 ====================
    struct Stage1 {
        std::unique_ptr<YoloPoseInfer> infer_p;

        std::thread worker;
        std::atomic<bool> idle{true};
        std::mutex mtx;
        std::condition_variable cv;
        std::vector<PipelineData*> data_list;
        bool exit_flag{false};

        void start(std::vector<PipelineData*>& d_list);
        bool isIdle() const;
        void run();
    } stage1_;

    // ==================== 阶段2：位姿解算 + 坐标转换 ====================
    struct Stage2 {
        PowerRunePoseSolver pose_solver;
        CoordinateTransform coord_transform;

        std::thread worker;
        std::atomic<bool> idle{true};
        std::mutex mtx;
        std::condition_variable cv;
        PipelineData* data{nullptr};
        bool exit_flag{false};

        Stage2(const CameraIntrinsics& intrinsics, const DistortionCoefficients& distortion)
            : pose_solver(intrinsics, distortion), coord_transform() {}

        void start(PipelineData& d);
        bool isIdle() const;
        void run();
    } stage2_;

    // ==================== 阶段3：滤波 + 预测 ====================
    struct Stage3 {
        YAxisFilter   y_axis_filter;
        RollPredictor roll_predictor;
        std::chrono::steady_clock::time_point last_valid_timestamp;

        std::thread worker;
        std::atomic<bool> idle{true};
        std::mutex mtx;
        std::condition_variable cv;
        PipelineData* data{nullptr};
        bool exit_flag{false};

        void start(PipelineData& d);
        bool isIdle() const;
        void run();
    } stage3_;

    // ==================== 阶段4：可视化绘制 ====================
    struct Stage4 {
        PowerRuneVisualizer  visualizer;
        CoordinateTransform  coord_transform;
        PowerRunePoseSolver  pose_solver;

        std::thread worker;
        std::atomic<bool> idle{true};
        std::mutex mtx;
        std::condition_variable cv;
        PipelineData* data{nullptr};
        bool exit_flag{false};

        Stage4(const CameraIntrinsics& intrinsics, const DistortionCoefficients& distortion)
            : visualizer(), coord_transform(), pose_solver(intrinsics, distortion) {}

        void start(PipelineData& d);
        bool isIdle() const;
        void run();
    } stage4_;
};

#endif // POWER_RUNE_TRACKER_H