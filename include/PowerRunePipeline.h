#ifndef POWER_RUNE_PIPELINE_H
#define POWER_RUNE_PIPELINE_H

#include "PipelineStage.h"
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
#include <functional>
#include <memory>
#include <vector>
#include <deque>
#include <array>
#include <utility>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <stdexcept>

/**
 * @brief 流水线数据：贯穿所有处理阶段，各阶段只读之前阶段的数据，写入自己阶段的数据。
 *
 * 结构：总结构体 { 初始数据, 阶段1数据, 阶段2数据, 阶段3数据, 阶段4数据, 阶段5数据 }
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

    // ==================== 阶段1：预处理 ====================
    struct Stage1Data {
        cv::Mat frame;  // 预处理后图像 (INPUT_WIDTH x INPUT_HEIGHT)
    } stage1;

    // ==================== 阶段2：推理 ====================
    struct Stage2Data {
        std::shared_ptr<ov::Tensor> output_tensor;  // 该图所在 batch 的输出张量
        int batch_index = 0;                         // 该图在此 batch 中的索引
    } stage2;

    // ==================== 阶段3：后处理 ====================
    struct Stage3Data {
        std::vector<PoseDetection> detections;
    } stage3;

    // ==================== 阶段4：位姿解算 + 坐标转换 ====================
    struct Stage4Data {
        CombinedPoseResult combined_pose;
        bool pose_valid = false;
        cv::Vec3f pr_world_posi   = cv::Vec3f(0, 0, 0);
        cv::Vec3f pr_world_euler  = cv::Vec3f(0, 0, 0);
        cv::Mat   pr_world_rot_mat;
        std::vector<int> rotation_counts;
    } stage4;

    // ==================== 阶段5：滤波 + 预测 ====================
    struct Stage5Data {
        float filtered_omega  = 0.0f;
        int   jump_a          = 0;
        bool  flip            = false;
        cv::Vec3f filtered_pos   = cv::Vec3f(0, 0, 0);
        cv::Mat   filtered_R;
        cv::Mat   filter_predicted_R;
        float filtered_euler_roll = 0.0f;
        float angular_velocity    = 0.0f;
        bool  fit_valid    = false;
        RollPredictor::BigParams   big_params;
        RollPredictor::SmallParams small_params;
        int   direction    = 1;
        std::string fit_method;   // "big" 或 "small"
        float correction_bias = 0.0f;
        std::vector<std::pair<float, float>> fitted_curve;
        std::vector<std::pair<float, float>> raw_points;
        std::unique_ptr<std::function<std::pair<cv::Vec3f, cv::Mat>(float)>> predictor_lambda;
        std::vector<int> filtered_rotation_counts;
    } stage5;

    // ==================== 阶段6：可视化绘制输出 ====================
    struct Stage6Data {
        cv::Mat display;
        size_t detection_count = 0;
        std::unique_ptr<std::function<std::vector<cv::Vec3f>(float)>> predictor_target_lambda;
    } stage6;
};

/**
 * @brief 能量机关追踪流水线（事件驱动调度器版本）
 *
 * 六个阶段各有独立工作线程，由 PipelineStage 模板管理。
 * 调度器线程通过条件变量事件驱动，而非轮询。
 * 外部通过 addFrame / tryPopFrame 投喂帧和提取到时帧。
 */
class PowerRunePipeline {
public:
    static constexpr int NUM_STAGES = 6;
    static constexpr int NUM_QUEUES = NUM_STAGES + 1;  // 7个缓冲队列
    static constexpr int MAX_PREPROCESS_BATCH = 4;     // 预处理阶段最大批量
    static constexpr int MAX_INFERENCE_BATCH = 4;      // 推理阶段最大批量
    static constexpr int MAX_POSTPROCESS_BATCH = 4;    // 后处理阶段最大批量

    /**
     * @brief 始终有效的数据（不受 valid 控制）
     */
    struct AlwaysValidData {
        int queue_input  = 0;
        int queue_inter0 = 0;
        int queue_inter1 = 0;
        int queue_inter2 = 0;
        int queue_inter3 = 0;
        int queue_inter4 = 0;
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
     * @param queue_max_sizes  各缓冲队列最大长度数组 [input, inter0..inter4, output]
     * @param max_delay_seconds 提取帧的最大延迟秒数 (b)，默认0.2
     */
    PowerRunePipeline(const std::array<int, NUM_QUEUES>& queue_max_sizes = {10, 10, 10, 10, 10, 10, 10},
                      float max_delay_seconds = 0.2f);
    ~PowerRunePipeline();

    /**
     * @brief 输入帧：构造 PipelineData 加入输入缓冲队列
     * @note 当输入队列长度 >= queue_max_sizes_[0] 时阻塞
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
    // ==================== 类型别名 ====================
    using DataDeque = std::deque<std::unique_ptr<PipelineData>>;
    using StageType = PipelineStage<DataDeque>;

    // ==================== 配置 ====================
    std::array<int, NUM_QUEUES> queue_max_sizes_;
    float max_delay_seconds_;
    float conf_threshold_ = 0.5f;   // 置信度阈值（来自模型配置）

    // ==================== 缓冲队列（本类保有，PipelineStage 通过 InputFunc/OutputFunc 操作） ====================
    // 输入帧缓冲队列 (addFrame ↔ 调度器)
    DataDeque input_queue_;
    std::mutex input_mtx_;
    std::condition_variable input_cv_;

    // 阶段间缓冲队列 (0:阶段1→2, 1:阶段2→3, 2:阶段3→4, 3:阶段4→5, 4:阶段5→6) — 仅调度器访问
    DataDeque inter_queues_[NUM_STAGES - 1];

    // 待输出帧缓冲队列 (调度器 ↔ tryPopFrame)
    DataDeque output_queue_;
    std::mutex output_mtx_;

    // ==================== 队列长度原子变量（调度器写入，tryPopFrame 读取） ====================
    std::atomic<int> queue_sizes_[NUM_QUEUES];

    // ==================== 阶段上下文结构体（同阶段处理成员打包） ====================

    /// 阶段1上下文：预处理
    struct Stage1Ctx {
        YoloPose::YoloPosePreprocessor preprocessor;
    } s1_;

    /// 阶段2上下文：推理
    struct Stage2Ctx {
        std::unique_ptr<YoloPose::YoloPoseInfer> infer_p;
    } s2_;

    /// 阶段3上下文：后处理
    struct Stage3Ctx {
        std::unique_ptr<YoloPose::YoloPosePostprocessor> postprocessor;
    } s3_;

    /// 阶段4上下文：位姿解算 + 坐标转换
    struct Stage4Ctx {
        PowerRunePoseSolver pose_solver;
        CoordinateTransform coord_transform;

        Stage4Ctx(const CameraIntrinsics& i, const DistortionCoefficients& d)
            : pose_solver(i, d), coord_transform() {}
    } s4_;

    /// 阶段5上下文：滤波 + 预测
    struct Stage5Ctx {
        YAxisFilter   y_axis_filter;
        RollPredictor roll_predictor;
        std::chrono::steady_clock::time_point last_valid_timestamp;
        std::chrono::steady_clock::time_point last_frame_timestamp;  // 用于计算帧间 dt，每帧更新
    } s5_;

    /// 阶段6上下文：可视化
    struct Stage6Ctx {
        PowerRuneVisualizer  visualizer;
        CoordinateTransform  coord_transform;
        PowerRunePoseSolver  pose_solver;

        Stage6Ctx(const CameraIntrinsics& i, const DistortionCoefficients& d)
            : visualizer(), coord_transform(), pose_solver(i, d) {}
    } s6_;

    // ==================== PipelineStage 实例 ====================
    StageType stage1_;
    StageType stage2_;
    StageType stage3_;
    StageType stage4_;
    StageType stage5_;
    StageType stage6_;

    // ==================== 事件驱动调度器 ====================
    std::thread scheduler_thread_;
    std::atomic<bool> scheduler_exit_{false};
    std::mutex scheduler_mtx_;
    std::condition_variable scheduler_cv_;
    bool scheduler_should_check_{false};  // 受 scheduler_mtx_ 保护

    // ==================== 各阶段处理函数（PipelineStage 成员函数） ====================
    void processStage1(DataDeque& data);  // 预处理
    void processStage2(DataDeque& data);  // 推理
    void processStage3(DataDeque& data);  // 后处理
    void processStage4(DataDeque& data);  // 位姿解算
    void processStage5(DataDeque& data);  // 滤波 + 预测
    void processStage6(DataDeque& data);  // 可视化

    // ==================== 调度器 ====================
    void schedulerLoop();
    void wakeScheduler();            // 唤醒调度器（阶段完成 / 新帧到达共用）
    void tryAdvanceStages();         // 顺序调用各阶段 tryAdvance() + 更新队列长度
};

#endif // POWER_RUNE_PIPELINE_H
