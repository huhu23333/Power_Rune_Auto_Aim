#include "PowerRunePipeline.h"
#include <string>
#include <iostream>

// ==================== 硬编码模型路径 ====================
const std::string ONNX_MODEL_PATH = "Model/power_rune.onnx";

// ==================== 相机参数 ====================
static const CameraIntrinsics intrinsics{
    650, 650,
    960, 540,
    1920, 1080
};

static const DistortionCoefficients distortion{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

static const float conf_threshold = 0.5f;


// ==================== 构造 ====================

PowerRunePipeline::PowerRunePipeline(const std::array<int, NUM_QUEUES>& queue_max_sizes,
                                     float max_delay_seconds)
    : queue_max_sizes_(queue_max_sizes)
    , max_delay_seconds_(max_delay_seconds)
    , s2_(intrinsics, distortion)
    , s4_(intrinsics, distortion)
{
    // 初始化 YoloPoseInfer
    if (FILE* f = fopen(ONNX_MODEL_PATH.c_str(), "r")) {
        fclose(f);
    } else {
        std::cerr << "[ERROR] ONNX model not found: " << ONNX_MODEL_PATH << std::endl;
        throw "ONNX model not found";
    }
    std::string device = "GPU";
    float local_conf = 0.5f;
    s1_.infer_p = std::make_unique<YoloPoseInfer>(ONNX_MODEL_PATH, device);
    std::cout << "========================================" << std::endl;
    std::cout << "YOLO-pose Model" << std::endl;
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "    Model: " << ONNX_MODEL_PATH << std::endl;
    std::cout << "    Device: " << device << std::endl;
    std::cout << "    Confidence threshold: " << local_conf << std::endl;
    std::cout << "    Queue max sizes: ["
              << queue_max_sizes_[0] << ", "
              << queue_max_sizes_[1] << ", "
              << queue_max_sizes_[2] << ", "
              << queue_max_sizes_[3] << ", "
              << queue_max_sizes_[4] << "]" << std::endl;
    std::cout << "    Max delay: " << max_delay_seconds_ << "s" << std::endl;
    std::cout << "========================================" << std::endl;

    // ---- 阶段1：推理 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &input_queue_;
        cfg.output_queue = &inter_queues_[0];
        cfg.input_mtx    = &input_mtx_;
        cfg.input_cv     = &input_cv_;
        cfg.max_batch    = MAX_STAGE1_BATCH;
        cfg.output_max   = queue_max_sizes_[1];
        cfg.process_fn   = [this](DataDeque& data) { processStage1(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage1_.launch(cfg);
    }


    // ---- 阶段2：位姿解算 + 坐标转换 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[0];
        cfg.output_queue = &inter_queues_[1];
        cfg.max_batch    = 1;
        cfg.output_max   = queue_max_sizes_[2];
        cfg.process_fn   = [this](DataDeque& data) { processStage2(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage2_.launch(cfg);
    }


    // ---- 阶段3：滤波 + 预测 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[1];
        cfg.output_queue = &inter_queues_[2];
        cfg.max_batch    = 1;
        cfg.output_max   = queue_max_sizes_[3];
        cfg.process_fn   = [this](DataDeque& data) { processStage3(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage3_.launch(cfg);
    }


    // ---- 阶段4：可视化绘制 ----
    {
        PipelineStage<DataDeque>::Config cfg;
        cfg.input_queue  = &inter_queues_[2];
        cfg.output_queue = &output_queue_;
        cfg.output_mtx   = &output_mtx_;
        cfg.max_batch    = 1;
        cfg.output_max   = queue_max_sizes_[4];
        cfg.process_fn   = [this](DataDeque& data) { processStage4(data); };
        cfg.on_done      = [this]() { wakeScheduler(); };

        stage4_.launch(cfg);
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

    auto batch_results = s1_.infer_p->infer(frame_ptrs, conf_threshold);
    for (size_t i = 0; i < ptrs.size(); ++i)
        ptrs[i]->stage1.detections = std::move(batch_results[i]);
}

void PowerRunePipeline::processStage2(DataDeque& data)
{
    if (data.empty()) return;
    PipelineData* d = data.front().get();

    s2_.coord_transform.updateCamOrientation(
        d->initial.cam_yaw, d->initial.cam_pitch, d->initial.cam_roll);
    s2_.coord_transform.updateCamPosition(
        d->initial.cam_x, d->initial.cam_y, d->initial.cam_z);

    d->stage2.combined_pose =
        s2_.pose_solver.estimateCombinedPose(d->stage1.detections);
    d->stage2.rotation_counts = d->stage2.combined_pose.rotation_counts;

    if (d->stage2.combined_pose.valid()) {
        d->stage2.pose_valid = true;
        d->stage2.pr_world_posi =
            s2_.coord_transform.pnpTvecToWorldPosi(d->stage2.combined_pose.tvec);
        d->stage2.pr_world_euler =
            s2_.coord_transform.pnpRvecToWorldEuler(d->stage2.combined_pose.rvec);
        d->stage2.pr_world_rot_mat =
            CoordinateTransform::eulerToRotationMatrix(d->stage2.pr_world_euler);
    } else {
        d->stage2.pose_valid = false;
    }
}


void PowerRunePipeline::processStage3(DataDeque& data)
{
    if (data.empty()) return;
    PipelineData* d = data.front().get();

    // 计算帧间 dt（用于 RollPredictor 预测），每帧更新 last_frame_timestamp
    float inter_frame_dt = std::chrono::duration<float>(
        d->initial.frame_timestamp - s3_.last_frame_timestamp).count();

    if (d->stage2.pose_valid) {
        float time_diff = std::chrono::duration<float>(
            d->initial.frame_timestamp - s3_.last_valid_timestamp).count();
        bool is_continuous = time_diff < 0.1f; // pi/5/2.09 = 0.30063, 必须小于这个值

        // 当 RollPredictor 拟合有效 且 非连续帧时，使用 RollPredictor 的预测旋转矩阵
        cv::Mat roll_predictor_R;
        if ((!is_continuous) && s3_.roll_predictor.isValid()) {
            if (s3_.roll_predictor.computeRMSE() < 0.3f) {
                auto predicted = s3_.roll_predictor.predict_posi_and_R(inter_frame_dt);
                roll_predictor_R = predicted.second;
            }
        }

        s3_.y_axis_filter.update(
            d->stage2.pr_world_posi,
            d->stage2.pr_world_rot_mat,
            d->initial.frame_timestamp,
            is_continuous,
            roll_predictor_R);
        s3_.last_valid_timestamp = d->initial.frame_timestamp;

        d->stage3.filtered_omega = s3_.y_axis_filter.getAngularVelocity();
        d->stage3.jump_a         = s3_.y_axis_filter.getJumpA();
        d->stage3.flip           = s3_.y_axis_filter.getFlip();
        d->stage3.filtered_pos   = s3_.y_axis_filter.getPosition();
        d->stage3.filtered_R     = s3_.y_axis_filter.getRotation(true);
        d->stage3.filter_predicted_R = s3_.y_axis_filter.predictRotation(0.3f, true);
        d->stage3.filtered_rotation_counts = s3_.y_axis_filter.processRotationCounts(
            d->stage2.rotation_counts);

        if (d->stage3.filtered_omega > 0.0f) {
            s3_.roll_predictor.setDirection(1);
        } else if (d->stage3.filtered_omega < 0.0f) {
            s3_.roll_predictor.setDirection(-1);
        }

        cv::Vec3f filtered_posi = s3_.y_axis_filter.getPosition();
        cv::Vec3f filtered_euler = CoordinateTransform::rotationMatrixToEuler(
            s3_.y_axis_filter.getRotation(true));
        d->stage3.filtered_euler_roll = filtered_euler[2];
        cv::Mat filtered_y_axis_R = CoordinateTransform::eulerToRotationMatrix(
            filtered_euler[0], filtered_euler[1], 0.0f);
        s3_.roll_predictor.update(filtered_euler[2], d->initial.frame_timestamp,
                                  filtered_posi, filtered_y_axis_R);
    } else {
        float time_since_valid = std::chrono::duration<float>(
            d->initial.frame_timestamp - s3_.last_valid_timestamp).count();
        if (time_since_valid > 3.0f) {
            s3_.y_axis_filter.reset();
            s3_.roll_predictor.reset();
        } else {
            s3_.roll_predictor.updateWithoutData(d->initial.frame_timestamp);
        }
    }

    d->stage3.fit_valid    = s3_.roll_predictor.isValid();
    d->stage3.big_params   = s3_.roll_predictor.getBigParams();
    d->stage3.small_params = s3_.roll_predictor.getSmallParams();
    d->stage3.direction    = s3_.roll_predictor.getDirection();
    d->stage3.fit_method   = s3_.roll_predictor.getFitMethodName();
    d->stage3.correction_bias = s3_.roll_predictor.getCorrectionBias();

    if (s3_.roll_predictor.isValid()) {
        s3_.roll_predictor.getVisualizationPoints(
            d->stage3.fitted_curve, d->stage3.raw_points);
        d->stage3.predictor_lambda = s3_.roll_predictor.capturePredictor();
    }

    d->stage3.angular_velocity = s3_.y_axis_filter.getAngularVelocity();

    // 每帧结束时更新 last_frame_timestamp
    s3_.last_frame_timestamp = d->initial.frame_timestamp;
}

void PowerRunePipeline::processStage4(DataDeque& data)
{
    if (data.empty()) return;
    PipelineData* d = data.front().get();

    s4_.coord_transform.updateCamOrientation(
        d->initial.cam_yaw, d->initial.cam_pitch, d->initial.cam_roll);
    s4_.coord_transform.updateCamPosition(
        d->initial.cam_x, d->initial.cam_y, d->initial.cam_z);

    VisualizationData vis_data;
    vis_data.detection.detections = d->stage1.detections;

    if (d->stage2.pose_valid) {
        vis_data.raw_pose.world_pos     = d->stage2.pr_world_posi;
        vis_data.raw_pose.world_euler   = d->stage2.pr_world_euler;
        vis_data.raw_pose.world_tvec    = d->stage2.combined_pose.tvec;
        vis_data.raw_pose.world_rot_mat = d->stage2.pr_world_rot_mat;
    }

    vis_data.filtered_pose.filtered_omega = d->stage3.filtered_omega;
    vis_data.filtered_pose.jump_a         = d->stage3.jump_a;
    vis_data.filtered_pose.flip           = d->stage3.flip;
    vis_data.filtered_pose.filtered_pos   = d->stage3.filtered_pos;
    vis_data.filtered_pose.filtered_R     = d->stage3.filtered_R;
    vis_data.filtered_pose.filter_predicted_R    = d->stage3.filter_predicted_R;
    vis_data.filtered_pose.target_rotation_counts = d->stage3.filtered_rotation_counts;

    if (d->stage2.pose_valid && !d->stage3.filtered_rotation_counts.empty()) {
        vis_data.filtered_target_points = TargetPositionCalculator::calculate(
            d->stage3.filtered_pos, d->stage3.filtered_R,
            d->stage3.filtered_rotation_counts);
    }
    if (d->stage3.fit_valid && d->stage3.predictor_lambda) {
        vis_data.roll_predictor.predictor_prediction = (*d->stage3.predictor_lambda)(0.3f);

        if (!d->stage3.filtered_rotation_counts.empty()) {
            d->stage4.predictor_target_lambda = TargetPositionCalculator::compose(
                std::move(d->stage3.predictor_lambda),
                d->stage3.filtered_rotation_counts);
                
            vis_data.predictor_target_points = (*d->stage4.predictor_target_lambda)(0.3f);
        }
    }

    vis_data.roll_predictor.fit_valid    = d->stage3.fit_valid;
    vis_data.roll_predictor.big_params   = d->stage3.big_params;
    vis_data.roll_predictor.small_params = d->stage3.small_params;
    vis_data.roll_predictor.direction    = d->stage3.direction;
    vis_data.roll_predictor.fit_method   = d->stage3.fit_method;
    vis_data.roll_predictor.correction_bias = d->stage3.correction_bias;
    vis_data.roll_predictor.fitted_curve = d->stage3.fitted_curve;
    vis_data.roll_predictor.raw_points   = d->stage3.raw_points;

    cv::Mat display = d->initial.frame.clone();
    s4_.visualizer.render(display, vis_data, s4_.coord_transform, s4_.pose_solver);

    d->stage4.display = std::move(display);
    d->stage4.detection_count = d->stage1.detections.size();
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

    // 更新队列长度原子变量
    {
        std::lock_guard<std::mutex> lk(input_mtx_);
        queue_sizes_[0].store(static_cast<int>(input_queue_.size()));
    }
    queue_sizes_[1].store(static_cast<int>(inter_queues_[0].size()));
    queue_sizes_[2].store(static_cast<int>(inter_queues_[1].size()));
    queue_sizes_[3].store(static_cast<int>(inter_queues_[2].size()));
    {
        std::lock_guard<std::mutex> lk(output_mtx_);
        queue_sizes_[4].store(static_cast<int>(output_queue_.size()));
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
    result.always_valid_data.queue_output = queue_sizes_[4].load();

    std::lock_guard<std::mutex> lock(output_mtx_);
    if (output_queue_.empty()) return result;

    auto& front = output_queue_.front();
    float diff = std::chrono::duration<float>(
        timestamp - front->initial.frame_timestamp).count();
    if (diff >= max_delay_seconds_) {
        result.valid_data.display = std::move(front->stage4.display);
        result.valid_data.detection_count = front->stage4.detection_count;
        result.valid = true;
        output_queue_.pop_front(); // unique_ptr 自动释放
    }

    return result;
}
