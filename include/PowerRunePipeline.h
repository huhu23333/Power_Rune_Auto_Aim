#ifndef POWER_RUNE_PIPELINE_H
#define POWER_RUNE_PIPELINE_H

#include "YoloPoseInfer.h"
#include "PowerRunePoseSolver.h"
#include "CoordinateTransform.h"
#include "YAxisFilter.h"
#include "RollPredictor.h"
#include "PowerRuneVisualizer.h"
#include "TargetPositionCalculator.h"
#include "IInputMode.h"

#include <opencv2/opencv.hpp>
#include <chrono>
#include <memory>
#include <vector>
#include <deque>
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
        bool pose_valid = false;
        cv::Vec3f pr_world_posi   = cv::Vec3f(0, 0, 0);
        cv::Vec3f pr_world_euler  = cv::Vec3f(0, 0, 0);
        cv::Mat   pr_world_rot_mat;
        std::vector<int> rotation_counts;
    } stage2;

    // ==================== 阶段3：滤波 + 预测 ====================
    struct Stage3Data {
        float filtered_omega  = 0.0f;
        int   jump_a          = 0;
        bool  flip            = false;
        cv::Vec3f filtered_pos   = cv::Vec3f(0, 0, 0);
        cv::Mat   filtered_R;
        cv::Mat   filter_predicted_R;
        float filtered_euler_roll = 0.0f;
        float angular_velocity    = 0.0f;
        bool  fit_valid    = false;
        float a_fitted     = 0.0f;
        float omega_fitted = 0.0f;
        float o_t_fitted   = 0.0f;
        int   direction    = 1;
        std::vector<std::pair<float, float>> fitted_curve;
        std::vector<std::pair<float, float>> raw_points;
        std::pair<cv::Vec3f, cv::Mat> predictor_prediction;
        std::vector<int> filtered_rotation_counts;
    } stage3;

    // ==================== 阶段4：可视化绘制输出 ====================
    struct Stage4Data {
        cv::Mat display;
        size_t detection_count = 0;
    } stage4;
};

/**
 * @brief 能量机关追踪流水线（异步阶段 + 调度器版本）
 *
 * 四个阶段各有独立工作线程。调度器线程在构造时启动，轮询阶段状态并管理多级缓冲队列。
 * 外部通过 addFrame / tryPopFrame 投喂帧和提取到时帧。
 */
class PowerRunePipeline {
public:
    static constexpr int MAX_STAGE1_BATCH = 4;

    /**
     * @brief 始终有效的数据（不受 valid 控制）
     */
    struct AlwaysValidData {
        int queue_input  = 0;
        int queue_inter0 = 0;
        int queue_inter1 = 0;
        int queue_inter2 = 0;
        int queue_output = 0;
    };

    /**
     * @brief 受 valid 控制的数据
     */
    struct ValidData {
        cv::Mat display;
        size_t detection_count = 0;
    };

    struct ProcessResult {
        ValidData valid_data;
        AlwaysValidData always_valid_data;
        bool valid = false;
    };

    /**
     * @param max_queue_size   各阶段间缓冲队列最大长度 (a)，默认10
     * @param max_delay_seconds 提取帧的最大延迟秒数 (b)，默认0.2
     */
    PowerRunePipeline(int max_queue_size = 10, float max_delay_seconds = 0.2f);
    ~PowerRunePipeline();

    /**
     * @brief 输入帧：构造 PipelineData 加入输入缓冲队列
     * @note 当队列长度 >= max_queue_size 时阻塞
     */
    void addFrame(cv::Mat frame,
                  const std::chrono::steady_clock::time_point& frame_timestamp,
                  const ExtraInputInfo& extra_info = ExtraInputInfo{});

    /**
     * @brief 提取到时帧：若输出队列队头时间戳与传入时间戳相差 >= max_delay_seconds 则返回
     * @return ProcessResult，valid 为 false 表示未到时或队列为空
     */
    ProcessResult tryPopFrame(const std::chrono::steady_clock::time_point& timestamp);

private:
    static constexpr int NUM_STAGES = 4;
    static constexpr int NUM_QUEUES = NUM_STAGES + 1;  // 5个缓冲队列

    int max_queue_size_;
    float max_delay_seconds_;

    // ==================== 缓冲队列 ====================
    // 输入帧缓冲队列 (addFrame ↔ 调度器)
    std::deque<std::unique_ptr<PipelineData>> input_queue_;
    std::mutex input_mtx_;
    std::condition_variable input_cv_;

    // 阶段间缓冲队列 (0:阶段1→2, 1:阶段2→3, 2:阶段3→4) — 仅调度器访问，无需锁
    std::deque<std::unique_ptr<PipelineData>> inter_queues_[NUM_STAGES - 1];

    // 待输出帧缓冲队列 (调度器 ↔ tryPopFrame)
    std::deque<std::unique_ptr<PipelineData>> output_queue_;
    std::mutex output_mtx_;

    // ==================== 处理中数据 ====================
    // in_flight_[0] 对应阶段2, [1] 对应阶段3, [2] 对应阶段4（nullptr 表示无数据）
    std::unique_ptr<PipelineData> in_flight_[NUM_STAGES - 1];

    // 阶段1批量处理中数据（持有所有权，阶段完成后移入 inter_queues_[0]）
    std::vector<std::unique_ptr<PipelineData>> stage1_batch_;

    // ==================== 队列长度原子变量（调度器写入，tryPopFrame 读取） ====================
    std::atomic<int> queue_sizes_[NUM_QUEUES];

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

    // ==================== 调度器线程 ====================
    std::thread scheduler_thread_;
    std::atomic<bool> scheduler_exit_{false};

    void schedulerLoop();
};

#endif // POWER_RUNE_PIPELINE_H
