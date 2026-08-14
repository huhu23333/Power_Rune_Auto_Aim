#include "PowerRunePipeline.h"
#include "PathResolver.h"
#include <string>
#include <iostream>

// ==================== 模型配置（暂时硬编码，后续可改为从文件/命令行读取）====================
struct ModelConfig {
    std::string model_path;     // ONNX / IR 模型路径
    std::string device;         // 推理设备，如 "GPU" / "CPU"
    bool manual_nms;            // true: 无 NMS 原始输出，需手动 NMS
    float conf_threshold;       // 置信度阈值
    int max_batch;              // 推理最大批量
};

static const ModelConfig& getModelConfig() {
    static const ModelConfig config{
        PathResolver::resolvePath("Model/SECDO-plussmall.onnx"),
        "GPU",
        true,
        0.5f,
        4,
    };
    return config;
}

// ==================== 相机参数 ====================
static const CameraIntrinsics intrinsics{
    650, 650,
    960, 540,
    1920, 1080
};

static const DistortionCoefficients distortion{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};


// ==================== 构造 ====================

PowerRunePipeline::PowerRunePipeline(const std::array<int, NUM_QUEUES>& queue_max_sizes,
                                     float max_delay_seconds)
    : queue_max_sizes_(queue_max_sizes)
    , max_delay_seconds_(max_delay_seconds)
    , s4_(intrinsics, distortion)
    , s6_(intrinsics, distortion)
{
    const ModelConfig& config = getModelConfig();

    // 根据配置初始化推理相关成员（仅此处调用一次 getModelConfig）
    conf_threshold_ = config.conf_threshold;
    s3_.postprocessor = std::make_unique<YoloPose::YoloPosePostprocessor>(config.manual_nms);

    // 初始化推理成员（YoloPoseInfer）
    if (config.model_path.size() >= 4 && config.model_path.substr(config.model_path.size() - 4) == ".xml") {
        std::string bin_path = config.model_path.substr(0, config.model_path.size() - 4) + ".bin";
        s2_.infer_p = std::make_unique<YoloPose::YoloPoseInfer>(
            config.model_path, bin_path, config.device, config.max_batch);
    } else {
        s2_.infer_p = std::make_unique<YoloPose::YoloPoseInfer>(
            config.model_path, config.device, config.max_batch);
    }

    std::cout << "========================================" << std::endl;
    std::cout << "YOLO-pose Model" << std::endl;
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "    Model: " << config.model_path << std::endl;
    std::cout << "    Device: " << config.device << std::endl;
    std::cout << "    Manual NMS: " << (config.manual_nms ? "true" : "false") << std::endl;
    std::cout << "    Confidence threshold: " << config.conf_threshold << std::endl;
    std::cout << "    Queue max sizes: ["
              << queue_max_sizes_[0] << ", "
              << queue_max_sizes_[1] << ", "
              << queue_max_sizes_[2] << ", "
              << queue_max_sizes_[3] << ", "
              << queue_max_sizes_[4] << ", "
              << queue_max_sizes_[5] << ", "
              << queue_max_sizes_[6] << "]" << std::endl;
    std::cout << "    Max delay: " << max_delay_seconds_ << "s" << std::endl;
    std::cout << "========================================" << std::endl;

    // ---- 阶段1：预处理 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &input_queue_;
        cfg.output_queue = &inter_queues_[0];
        cfg.input_mtx    = &input_mtx_;
        cfg.input_cv     = &input_cv_;
        cfg.max_batch    = MAX_PREPROCESS_BATCH;
        cfg.output_max   = queue_max_sizes_[1];
        cfg.process_fn   = [this](DataDeque& data) { processStage1(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage1_.launch(cfg);
    }


    // ---- 阶段2：推理 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[0];
        cfg.output_queue = &inter_queues_[1];
        cfg.max_batch    = MAX_INFERENCE_BATCH;
        cfg.output_max   = queue_max_sizes_[2];
        cfg.process_fn   = [this](DataDeque& data) { processStage2(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage2_.launch(cfg);
    }


    // ---- 阶段3：后处理 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[1];
        cfg.output_queue = &inter_queues_[2];
        cfg.max_batch    = MAX_POSTPROCESS_BATCH;
        cfg.output_max   = queue_max_sizes_[3];
        cfg.process_fn   = [this](DataDeque& data) { processStage3(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage3_.launch(cfg);
    }


    // ---- 阶段4：位姿解算 + 坐标转换 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[2];
        cfg.output_queue = &inter_queues_[3];
        cfg.max_batch    = 1;
        cfg.output_max   = queue_max_sizes_[4];
        cfg.process_fn   = [this](DataDeque& data) { processStage4(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage4_.launch(cfg);
    }


    // ---- 阶段5：滤波 + 预测 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[3];
        cfg.output_queue = &inter_queues_[4];
        cfg.max_batch    = 1;
        cfg.output_max   = queue_max_sizes_[5];
        cfg.process_fn   = [this](DataDeque& data) { processStage5(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage5_.launch(cfg);
    }


    // ---- 阶段6：可视化绘制 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[4];
        cfg.output_queue = &output_queue_;
        cfg.output_mtx   = &output_mtx_;
        cfg.max_batch    = 1;
        cfg.output_max   = queue_max_sizes_[6];
        cfg.process_fn   = [this](DataDeque& data) { processStage6(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage6_.launch(cfg);
    }

    // 阶段线程启动后再启动调度器
    scheduler_thread_ = std::thread(&PowerRunePipeline::schedulerLoop, this);
}



// ==================== 析构 ====================

PowerRunePipeline::~PowerRunePipeline()
{
    // 通知调度器退出
    scheduler_exit_.store(true);
    {
        std::lock_guard<std::mutex> lock(scheduler_mtx_);
        scheduler_should_check_ = true;
    }
    scheduler_cv_.notify_one();

    // 关闭所有阶段（内部设置 exit_flag 并 join）
    stage1_.shutdown();
    stage2_.shutdown();
    stage3_.shutdown();
    stage4_.shutdown();
    stage5_.shutdown();
    stage6_.shutdown();

    // 等待调度器退出
    if (scheduler_thread_.joinable()) scheduler_thread_.join();
}


// ==================== 阶段处理函数 ====================

void PowerRunePipeline::processStage1(DataDeque& data)
{
    std::vector<PipelineData*> ptrs;
    ptrs.reserve(data.size());
    for (auto& d : data) ptrs.push_back(d.get());

    std::vector<const cv::Mat*> frame_ptrs;
    frame_ptrs.reserve(ptrs.size());
    for (auto* d : ptrs) frame_ptrs.push_back(&d->initial.frame);

    std::vector<cv::Mat*> preprocessed_ptrs;
    preprocessed_ptrs.reserve(ptrs.size());
    for (auto* d : ptrs) preprocessed_ptrs.push_back(&d->stage1.frame);

    s1_.preprocessor.preprocess(frame_ptrs, preprocessed_ptrs);
}


void PowerRunePipeline::processStage2(DataDeque& data)
{
    std::vector<PipelineData*> ptrs;
    ptrs.reserve(data.size());
    for (auto& d : data) ptrs.push_back(d.get());

    std::vector<const cv::Mat*> preprocessed_ptrs;
    preprocessed_ptrs.reserve(ptrs.size());
    for (auto* d : ptrs)
        preprocessed_ptrs.push_back(&d->stage1.frame);

    // 推理：返回每个图对应的输出张量 + batch 内索引（同 batch 共享张量）
    auto outputs = s2_.infer_p->runInference(preprocessed_ptrs);
    for (size_t i = 0; i < ptrs.size(); ++i) {
        ptrs[i]->stage2.output_tensor = outputs[i].first;
        ptrs[i]->stage2.batch_index   = outputs[i].second;
    }
}

void PowerRunePipeline::processStage3(DataDeque& data)
{
    std::vector<PipelineData*> ptrs;
    ptrs.reserve(data.size());
    for (auto& d : data) ptrs.push_back(d.get());

    std::vector<std::shared_ptr<ov::Tensor>> tensors;
    std::vector<int> batch_indices, orig_ws, orig_hs;
    tensors.reserve(ptrs.size());
    batch_indices.reserve(ptrs.size());
    orig_ws.reserve(ptrs.size());
    orig_hs.reserve(ptrs.size());
    for (auto* d : ptrs) {
        tensors.push_back(d->stage2.output_tensor);
        batch_indices.push_back(d->stage2.batch_index);
        orig_ws.push_back(d->initial.frame.cols);
        orig_hs.push_back(d->initial.frame.rows);
    }

    // 并行后处理：张量 + batch 内索引 → 检测结果
    std::vector<std::vector<PoseDetection>> results;
    s3_.postprocessor->postprocessBatch(tensors, batch_indices, orig_ws, orig_hs,
                                       conf_threshold_, results);

    for (size_t i = 0; i < ptrs.size(); ++i)
        ptrs[i]->stage3.detections = std::move(results[i]);
}

void PowerRunePipeline::processStage4(DataDeque& data)
{
    if (data.empty()) return;
    PipelineData* d = data.front().get();

    s4_.coord_transform.updateCamOrientation(
        d->initial.cam_yaw, d->initial.cam_pitch, d->initial.cam_roll);
    s4_.coord_transform.updateCamPosition(
        d->initial.cam_x, d->initial.cam_y, d->initial.cam_z);

    d->stage4.combined_pose =
        s4_.pose_solver.estimateCombinedPose(d->stage3.detections);
    d->stage4.rotation_counts = d->stage4.combined_pose.rotation_counts;

    if (d->stage4.combined_pose.valid()) {
        d->stage4.pose_valid = true;
        d->stage4.pr_world_posi =
            s4_.coord_transform.pnpTvecToWorldPosi(d->stage4.combined_pose.tvec);
        d->stage4.pr_world_euler =
            s4_.coord_transform.pnpRvecToWorldEuler(d->stage4.combined_pose.rvec);
        d->stage4.pr_world_rot_mat =
            CoordinateTransform::eulerToRotationMatrix(d->stage4.pr_world_euler);
    } else {
        d->stage4.pose_valid = false;
    }
}


void PowerRunePipeline::processStage5(DataDeque& data)
{
    if (data.empty()) return;
    PipelineData* d = data.front().get();

    // 计算帧间 dt（用于 RollPredictor 预测），每帧更新 last_frame_timestamp
    float inter_frame_dt = std::chrono::duration<float>(
        d->initial.frame_timestamp - s5_.last_frame_timestamp).count();

    if (d->stage4.pose_valid) {
        float time_diff = std::chrono::duration<float>(
            d->initial.frame_timestamp - s5_.last_valid_timestamp).count();
        bool is_continuous = time_diff < 0.1f; // pi/5/2.09 = 0.30063, 必须小于这个值

        // 当 RollPredictor 拟合有效 且 非连续帧时，使用 RollPredictor 的预测旋转矩阵
        cv::Mat roll_predictor_R;
        if ((!is_continuous) && s5_.roll_predictor.isValid()) {
            if (s5_.roll_predictor.computeRMSE() < 0.3f) {
                auto predicted = s5_.roll_predictor.predict_posi_and_R(inter_frame_dt);
                roll_predictor_R = predicted.second;
            }
        }

        s5_.y_axis_filter.update(
            d->stage4.pr_world_posi,
            d->stage4.pr_world_rot_mat,
            d->initial.frame_timestamp,
            is_continuous,
            roll_predictor_R);
        s5_.last_valid_timestamp = d->initial.frame_timestamp;

        d->stage5.filtered_omega = s5_.y_axis_filter.getAngularVelocity();
        d->stage5.jump_a         = s5_.y_axis_filter.getJumpA();
        d->stage5.flip           = s5_.y_axis_filter.getFlip();
        d->stage5.filtered_pos   = s5_.y_axis_filter.getPosition();
        d->stage5.filtered_R     = s5_.y_axis_filter.getRotation(true);
        d->stage5.filter_predicted_R = s5_.y_axis_filter.predictRotation(0.3f, true);
        d->stage5.filtered_rotation_counts = s5_.y_axis_filter.processRotationCounts(
            d->stage4.rotation_counts);

        if (d->stage5.filtered_omega > 0.0f) {
            s5_.roll_predictor.setDirection(1);
        } else if (d->stage5.filtered_omega < 0.0f) {
            s5_.roll_predictor.setDirection(-1);
        }

        cv::Vec3f filtered_posi = s5_.y_axis_filter.getPosition();
        cv::Vec3f filtered_euler = CoordinateTransform::rotationMatrixToEuler(
            s5_.y_axis_filter.getRotation(true));
        d->stage5.filtered_euler_roll = filtered_euler[2];
        cv::Mat filtered_y_axis_R = CoordinateTransform::eulerToRotationMatrix(
            filtered_euler[0], filtered_euler[1], 0.0f);
        s5_.roll_predictor.update(filtered_euler[2], d->initial.frame_timestamp,
                                  filtered_posi, filtered_y_axis_R);
    } else {
        float time_since_valid = std::chrono::duration<float>(
            d->initial.frame_timestamp - s5_.last_valid_timestamp).count();
        if (time_since_valid > 3.0f) {
            s5_.y_axis_filter.reset();
            s5_.roll_predictor.reset();
        } else {
            s5_.roll_predictor.updateWithoutData(d->initial.frame_timestamp);
        }
    }

    d->stage5.fit_valid    = s5_.roll_predictor.isValid();
    d->stage5.big_params   = s5_.roll_predictor.getBigParams();
    d->stage5.small_params = s5_.roll_predictor.getSmallParams();
    d->stage5.direction    = s5_.roll_predictor.getDirection();
    d->stage5.fit_method   = s5_.roll_predictor.getFitMethodName();
    d->stage5.correction_bias = s5_.roll_predictor.getCorrectionBias();

    if (s5_.roll_predictor.isValid()) {
        s5_.roll_predictor.getVisualizationPoints(
            d->stage5.fitted_curve, d->stage5.raw_points);
        d->stage5.predictor_lambda = s5_.roll_predictor.capturePredictor();
    }

    d->stage5.angular_velocity = s5_.y_axis_filter.getAngularVelocity();

    // 每帧结束时更新 last_frame_timestamp
    s5_.last_frame_timestamp = d->initial.frame_timestamp;
}

void PowerRunePipeline::processStage6(DataDeque& data)
{
    if (data.empty()) return;
    PipelineData* d = data.front().get();

    s6_.coord_transform.updateCamOrientation(
        d->initial.cam_yaw, d->initial.cam_pitch, d->initial.cam_roll);
    s6_.coord_transform.updateCamPosition(
        d->initial.cam_x, d->initial.cam_y, d->initial.cam_z);

    VisualizationData vis_data;
    vis_data.detection.detections = d->stage3.detections;

    if (d->stage4.pose_valid) {
        vis_data.raw_pose.world_pos     = d->stage4.pr_world_posi;
        vis_data.raw_pose.world_euler   = d->stage4.pr_world_euler;
        vis_data.raw_pose.world_tvec    = d->stage4.combined_pose.tvec;
        vis_data.raw_pose.world_rot_mat = d->stage4.pr_world_rot_mat;
    }

    vis_data.filtered_pose.filtered_omega = d->stage5.filtered_omega;
    vis_data.filtered_pose.jump_a         = d->stage5.jump_a;
    vis_data.filtered_pose.flip           = d->stage5.flip;
    vis_data.filtered_pose.filtered_pos   = d->stage5.filtered_pos;
    vis_data.filtered_pose.filtered_R     = d->stage5.filtered_R;
    vis_data.filtered_pose.filter_predicted_R    = d->stage5.filter_predicted_R;
    vis_data.filtered_pose.target_rotation_counts = d->stage5.filtered_rotation_counts;

    if (d->stage4.pose_valid && !d->stage5.filtered_rotation_counts.empty()) {
        vis_data.filtered_target_points = TargetPositionCalculator::calculate(
            d->stage5.filtered_pos, d->stage5.filtered_R,
            d->stage5.filtered_rotation_counts);
    }
    if (d->stage5.fit_valid && d->stage5.predictor_lambda) {
        vis_data.roll_predictor.predictor_prediction = (*d->stage5.predictor_lambda)(0.3f);

        if (!d->stage5.filtered_rotation_counts.empty()) {
            d->stage6.predictor_target_lambda = TargetPositionCalculator::compose(
                std::move(d->stage5.predictor_lambda),
                d->stage5.filtered_rotation_counts);
                
            vis_data.predictor_target_points = (*d->stage6.predictor_target_lambda)(0.3f);
        }
    }

    vis_data.roll_predictor.fit_valid    = d->stage5.fit_valid;
    vis_data.roll_predictor.big_params   = d->stage5.big_params;
    vis_data.roll_predictor.small_params = d->stage5.small_params;
    vis_data.roll_predictor.direction    = d->stage5.direction;
    vis_data.roll_predictor.fit_method   = d->stage5.fit_method;
    vis_data.roll_predictor.correction_bias = d->stage5.correction_bias;
    vis_data.roll_predictor.fitted_curve = d->stage5.fitted_curve;
    vis_data.roll_predictor.raw_points   = d->stage5.raw_points;

    cv::Mat display = d->initial.frame.clone();
    s6_.visualizer.render(display, vis_data, s6_.coord_transform, s6_.pose_solver);

    d->stage6.display = std::move(display);
    d->stage6.detection_count = d->stage3.detections.size();
}


// ==================== 事件驱动调度器 ====================

void PowerRunePipeline::wakeScheduler()
{
    {
        std::lock_guard<std::mutex> lock(scheduler_mtx_);
        scheduler_should_check_ = true;
    }
    scheduler_cv_.notify_one();
}

void PowerRunePipeline::tryAdvanceStages()
{
    // 顺序调用各阶段内部自主 tryAdvance，各阶段自行管理输入/输出队列
    stage1_.tryAdvance();
    stage2_.tryAdvance();
    stage3_.tryAdvance();
    stage4_.tryAdvance();
    stage5_.tryAdvance();
    stage6_.tryAdvance();

    // 更新队列长度原子变量
    {
        std::lock_guard<std::mutex> lk(input_mtx_);
        queue_sizes_[0].store(static_cast<int>(input_queue_.size()));
    }
    queue_sizes_[1].store(static_cast<int>(inter_queues_[0].size()));
    queue_sizes_[2].store(static_cast<int>(inter_queues_[1].size()));
    queue_sizes_[3].store(static_cast<int>(inter_queues_[2].size()));
    queue_sizes_[4].store(static_cast<int>(inter_queues_[3].size()));
    queue_sizes_[5].store(static_cast<int>(inter_queues_[4].size()));
    {
        std::lock_guard<std::mutex> lk(output_mtx_);
        queue_sizes_[6].store(static_cast<int>(output_queue_.size()));
    }
}

void PowerRunePipeline::schedulerLoop()
{
    while (true) {
        {
            std::unique_lock<std::mutex> lock(scheduler_mtx_);
            scheduler_cv_.wait(lock, [this]() {
                return scheduler_should_check_ || scheduler_exit_.load();
            });
            if (scheduler_exit_.load()) return;
            scheduler_should_check_ = false;
        }

        // 推进各阶段；若处理极快导致 new data 在同一轮产生，
        // wakeScheduler() 已设好标志，wait() 不会阻塞，下一轮继续推进
        tryAdvanceStages();
    }
}

// ==================== 外部接口 ====================

void PowerRunePipeline::addFrame(cv::Mat frame,
                                const std::chrono::steady_clock::time_point& frame_timestamp,
                                const ExtraInputInfo& extra_info)
{
    auto data = std::make_unique<PipelineData>();
    data->initial.frame = std::move(frame);
    data->initial.frame_timestamp = frame_timestamp;
    data->initial.cam_yaw   = extra_info.cam_yaw;
    data->initial.cam_pitch = extra_info.cam_pitch;
    data->initial.cam_roll  = extra_info.cam_roll;
    data->initial.cam_x     = extra_info.cam_x;
    data->initial.cam_y     = extra_info.cam_y;
    data->initial.cam_z     = extra_info.cam_z;

    std::unique_lock<std::mutex> lock(input_mtx_);
    input_cv_.wait(lock, [this]() {
        return (int)input_queue_.size() < queue_max_sizes_[0];
    });
    input_queue_.push_back(std::move(data));

    // 唤醒调度器
    wakeScheduler();
}

PowerRunePipeline::ProcessResult
PowerRunePipeline::tryPopFrame(const std::chrono::steady_clock::time_point& timestamp)
{
    ProcessResult result;

    // 始终读取各队列长度原子变量
    result.always_valid_data.queue_input  = queue_sizes_[0].load();
    result.always_valid_data.queue_inter0 = queue_sizes_[1].load();
    result.always_valid_data.queue_inter1 = queue_sizes_[2].load();
    result.always_valid_data.queue_inter2 = queue_sizes_[3].load();
    result.always_valid_data.queue_inter3 = queue_sizes_[4].load();
    result.always_valid_data.queue_inter4 = queue_sizes_[5].load();
    result.always_valid_data.queue_output = queue_sizes_[6].load();

    std::lock_guard<std::mutex> lock(output_mtx_);
    if (output_queue_.empty()) return result;

    auto& front = output_queue_.front();
    float diff = std::chrono::duration<float>(
        timestamp - front->initial.frame_timestamp).count();
    if (diff >= max_delay_seconds_) {
        result.valid_data.display = std::move(front->stage6.display);
        result.valid_data.detection_count = front->stage6.detection_count;
        result.valid = true;
        output_queue_.pop_front(); // unique_ptr 自动释放
    }

    return result;
}
