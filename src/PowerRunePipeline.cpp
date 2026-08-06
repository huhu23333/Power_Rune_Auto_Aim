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


// ==================== 阶段1：推理 ====================

void PowerRunePipeline::Stage1::start(std::vector<PipelineData*>& d_list)
{
    if (!idle.load()) {
        throw std::runtime_error("Stage1::start: stage is not idle");
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        data_list = d_list;
        idle.store(false);
    }
    cv.notify_one();
}

bool PowerRunePipeline::Stage1::isIdle() const
{
    return idle.load();
}

void PowerRunePipeline::Stage1::run()
{
    while (true) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return !idle.load() || exit_flag; });
        if (exit_flag) return;

        std::vector<PipelineData*> local_data_list = data_list;
        lock.unlock();

        std::vector<cv::Mat> frames;
        frames.reserve(local_data_list.size());
        for (auto* d : local_data_list) {
            frames.push_back(d->initial.frame);
        }

        std::vector<std::vector<PoseDetection>> batch_results =
            infer_p->infer(frames, conf_threshold);

        for (size_t i = 0; i < local_data_list.size(); ++i) {
            local_data_list[i]->stage1.detections = batch_results[i];
        }

        idle.store(true);
    }
}


// ==================== 阶段2：位姿解算 + 坐标转换 ====================

void PowerRunePipeline::Stage2::start(PipelineData& d)
{
    if (!idle.load()) {
        throw std::runtime_error("Stage2::start: stage is not idle");
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        data = &d;
        idle.store(false);
    }
    cv.notify_one();
}

bool PowerRunePipeline::Stage2::isIdle() const
{
    return idle.load();
}

void PowerRunePipeline::Stage2::run()
{
    while (true) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return !idle.load() || exit_flag; });
        if (exit_flag) return;

        PipelineData* d = data;
        lock.unlock();

        coord_transform.updateCamOrientation(
            d->initial.cam_yaw, d->initial.cam_pitch, d->initial.cam_roll);
        coord_transform.updateCamPosition(
            d->initial.cam_x, d->initial.cam_y, d->initial.cam_z);

        d->stage2.combined_pose =
            pose_solver.estimateCombinedPose(d->stage1.detections);
        d->stage2.rotation_counts = d->stage2.combined_pose.rotation_counts;

        if (d->stage2.combined_pose.valid()) {
            d->stage2.pose_valid = true;
            d->stage2.pr_world_posi =
                coord_transform.pnpTvecToWorldPosi(d->stage2.combined_pose.tvec);
            d->stage2.pr_world_euler =
                coord_transform.pnpRvecToWorldEuler(d->stage2.combined_pose.rvec);
            d->stage2.pr_world_rot_mat =
                CoordinateTransform::eulerToRotationMatrix(d->stage2.pr_world_euler);
        } else {
            d->stage2.pose_valid = false;
        }

        idle.store(true);
    }
}


// ==================== 阶段3：滤波 + 预测 ====================

void PowerRunePipeline::Stage3::start(PipelineData& d)
{
    if (!idle.load()) {
        throw std::runtime_error("Stage3::start: stage is not idle");
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        data = &d;
        idle.store(false);
    }
    cv.notify_one();
}

bool PowerRunePipeline::Stage3::isIdle() const
{
    return idle.load();
}

void PowerRunePipeline::Stage3::run()
{
    while (true) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return !idle.load() || exit_flag; });
        if (exit_flag) return;

        PipelineData* d = data;
        lock.unlock();

        if (d->stage2.pose_valid) {
            float time_diff = std::chrono::duration<float>(
                d->initial.frame_timestamp - last_valid_timestamp).count();
            bool is_continuous = time_diff < 0.05f;
            y_axis_filter.update(
                d->stage2.pr_world_posi,
                d->stage2.pr_world_rot_mat,
                d->initial.frame_timestamp,
                is_continuous);
            last_valid_timestamp = d->initial.frame_timestamp;

            d->stage3.filtered_omega = y_axis_filter.getAngularVelocity();
            d->stage3.jump_a         = y_axis_filter.getJumpA();
            d->stage3.flip           = y_axis_filter.getFlip();
            d->stage3.filtered_pos   = y_axis_filter.getPosition();
            d->stage3.filtered_R     = y_axis_filter.getRotation(true);
            d->stage3.filter_predicted_R    = y_axis_filter.predictRotation(0.3f, true);
            d->stage3.filtered_rotation_counts = y_axis_filter.processRotationCounts(
                d->stage2.rotation_counts);

            if (d->stage3.filtered_omega > 0.0f) {
                roll_predictor.setDirection(1);
            } else if (d->stage3.filtered_omega < 0.0f) {
                roll_predictor.setDirection(-1);
            }

            cv::Vec3f filtered_posi = y_axis_filter.getPosition();
            cv::Vec3f filtered_euler = CoordinateTransform::rotationMatrixToEuler(
                y_axis_filter.getRotation(true));
            d->stage3.filtered_euler_roll = filtered_euler[2];
            cv::Mat filtered_y_axis_R = CoordinateTransform::eulerToRotationMatrix(filtered_euler[0], filtered_euler[1], 0.0f);
            roll_predictor.update(filtered_euler[2], d->initial.frame_timestamp, filtered_posi, filtered_y_axis_R);
        } else {
            float time_since_valid = std::chrono::duration<float>(
                d->initial.frame_timestamp - last_valid_timestamp).count();
            if (time_since_valid > 3.0f) {
                y_axis_filter.reset();
                roll_predictor.reset();
            } else {
                roll_predictor.updateWithoutData(d->initial.frame_timestamp);
            }
        }

        d->stage3.fit_valid    = roll_predictor.isValid();
        d->stage3.a_fitted     = roll_predictor.getA();
        d->stage3.omega_fitted = roll_predictor.getOmega();
        d->stage3.o_t_fitted   = roll_predictor.getO_t();
        d->stage3.direction    = roll_predictor.getDirection();

        if (roll_predictor.isValid()) {
            roll_predictor.getVisualizationPoints(
                d->stage3.fitted_curve,
                d->stage3.raw_points);
            d->stage3.predictor_prediction = roll_predictor.predict_posi_and_R(0.3f);
        }

        idle.store(true);
    }
}


// ==================== 阶段4：可视化绘制 ====================

void PowerRunePipeline::Stage4::start(PipelineData& d)
{
    if (!idle.load()) {
        throw std::runtime_error("Stage4::start: stage is not idle");
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        data = &d;
        idle.store(false);
    }
    cv.notify_one();
}

bool PowerRunePipeline::Stage4::isIdle() const
{
    return idle.load();
}

void PowerRunePipeline::Stage4::run()
{
    while (true) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return !idle.load() || exit_flag; });
        if (exit_flag) return;

        PipelineData* d = data;
        lock.unlock();

        coord_transform.updateCamOrientation(
            d->initial.cam_yaw, d->initial.cam_pitch, d->initial.cam_roll);
        coord_transform.updateCamPosition(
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
        vis_data.filtered_pose.cube_rotation_counts = d->stage3.filtered_rotation_counts;

        // 计算目标位置可视化点
        if (d->stage2.pose_valid && !d->stage3.filtered_rotation_counts.empty()) {
            vis_data.filtered_cube_points = TargetPositionCalculator::calculate(
                d->stage3.filtered_pos,
                d->stage3.filtered_R,
                d->stage3.filtered_rotation_counts);
        }
        if (d->stage3.fit_valid && !d->stage3.filtered_rotation_counts.empty()) {
            vis_data.predictor_cube_points = TargetPositionCalculator::calculate(
                d->stage3.predictor_prediction.first,
                d->stage3.predictor_prediction.second,
                d->stage3.filtered_rotation_counts);
        }

        vis_data.roll_predictor.fit_valid    = d->stage3.fit_valid;
        vis_data.roll_predictor.a_fitted     = d->stage3.a_fitted;
        vis_data.roll_predictor.omega_fitted = d->stage3.omega_fitted;
        vis_data.roll_predictor.o_t_fitted   = d->stage3.o_t_fitted;
        vis_data.roll_predictor.direction    = d->stage3.direction;
        vis_data.roll_predictor.fitted_curve = d->stage3.fitted_curve;
        vis_data.roll_predictor.raw_points   = d->stage3.raw_points;
        vis_data.roll_predictor.predictor_prediction = d->stage3.predictor_prediction;

        cv::Mat display = d->initial.frame.clone();
        visualizer.render(display, vis_data,
            coord_transform,
            pose_solver);

        d->stage4.display = std::move(display);
        d->stage4.detection_count = d->stage1.detections.size();

        idle.store(true);
    }
}


// ==================== 调度器线程（正序：阶段1→2→3→4） ====================

void PowerRunePipeline::schedulerLoop()
{
    while (!scheduler_exit_.load()) {
        bool any_work = false;

        // ---- 阶段1 ----
        if (stage1_.isIdle()) {
            // 将阶段1批量处理完的数据推入 inter_queues_[0]
            for (auto& d : stage1_batch_) {
                inter_queues_[0].push_back(std::move(d));
            }
            stage1_batch_.clear();

            // 尝试从输入队列取数据给阶段1（最多 MAX_STAGE1_BATCH 条）
            if (inter_queues_[0].size() < (size_t)max_queue_size_) {
                std::vector<std::unique_ptr<PipelineData>> batch;
                {
                    std::unique_lock<std::mutex> lk(input_mtx_);
                    size_t count = std::min(
                        input_queue_.size(),
                        (size_t)MAX_STAGE1_BATCH);
                    for (size_t i = 0; i < count; ++i) {
                        batch.push_back(std::move(input_queue_.front()));
                        input_queue_.pop_front();
                    }
                } // unlock
                if (!batch.empty()) {
                    input_cv_.notify_one();

                    // 构建原始指针列表传给 stage1
                    std::vector<PipelineData*> ptrs;
                    ptrs.reserve(batch.size());
                    for (auto& d : batch) {
                        ptrs.push_back(d.get());
                    }
                    stage1_batch_ = std::move(batch);
                    stage1_.start(ptrs);
                    any_work = true;
                }
            }
        }

        // ---- 阶段2 ----
        if (stage2_.isIdle()) {
            // 将阶段2处理中数据推入 inter_queues_[1]
            if (in_flight_[0]) {
                inter_queues_[1].push_back(std::move(in_flight_[0]));
            }

            // 尝试从 inter_queues_[0] 取数据给阶段2
            if (inter_queues_[1].size() < (size_t)max_queue_size_
                && !inter_queues_[0].empty()) {
                in_flight_[0] = std::move(inter_queues_[0].front());
                inter_queues_[0].pop_front();
                stage2_.start(*in_flight_[0]);
                any_work = true;
            }
        }

        // ---- 阶段3 ----
        if (stage3_.isIdle()) {
            // 将阶段3处理中数据推入 inter_queues_[2]
            if (in_flight_[1]) {
                inter_queues_[2].push_back(std::move(in_flight_[1]));
            }

            // 尝试从 inter_queues_[1] 取数据给阶段3
            if (inter_queues_[2].size() < (size_t)max_queue_size_
                && !inter_queues_[1].empty()) {
                in_flight_[1] = std::move(inter_queues_[1].front());
                inter_queues_[1].pop_front();
                stage3_.start(*in_flight_[1]);
                any_work = true;
            }
        }

        // ---- 阶段4 ----
        if (stage4_.isIdle()) {
            // 将阶段4处理中数据推入输出队列
            if (in_flight_[2]) {
                {
                    std::lock_guard<std::mutex> lk(output_mtx_);
                    output_queue_.push_back(std::move(in_flight_[2]));
                }
            }

            // 尝试从 inter_queues_[2] 取数据给阶段4
            {
                std::lock_guard<std::mutex> lk(output_mtx_);
                if (output_queue_.size() < (size_t)max_queue_size_
                    && !inter_queues_[2].empty()) {
                    in_flight_[2] = std::move(inter_queues_[2].front());
                    inter_queues_[2].pop_front();
                    stage4_.start(*in_flight_[2]);
                    any_work = true;
                }
            }
        }

        // 将各队列长度写入原子变量（在 sleep 前）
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

        // 避免忙等
        if (!any_work) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
}


// ==================== 构造 / 析构 ====================

PowerRunePipeline::PowerRunePipeline(int max_queue_size, float max_delay_seconds)
    : max_queue_size_(max_queue_size)
    , max_delay_seconds_(max_delay_seconds)
    , stage2_(intrinsics, distortion)
    , stage4_(intrinsics, distortion)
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
    stage1_.infer_p = std::make_unique<YoloPoseInfer>(ONNX_MODEL_PATH, device);
    std::cout << "========================================" << std::endl;
    std::cout << "YOLO-pose Model" << std::endl;
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "    Model: " << ONNX_MODEL_PATH << std::endl;
    std::cout << "    Device: " << device << std::endl;
    std::cout << "    Confidence threshold: " << local_conf << std::endl;
    std::cout << "    Max queue size: " << max_queue_size_ << std::endl;
    std::cout << "    Max delay: " << max_delay_seconds_ << "s" << std::endl;
    std::cout << "========================================" << std::endl;

    // 先启动各阶段工作线程
    stage1_.worker = std::thread(&Stage1::run, &stage1_);
    stage2_.worker = std::thread(&Stage2::run, &stage2_);
    stage3_.worker = std::thread(&Stage3::run, &stage3_);
    stage4_.worker = std::thread(&Stage4::run, &stage4_);

    // 阶段线程启动后再启动调度器
    scheduler_thread_ = std::thread(&PowerRunePipeline::schedulerLoop, this);
}

PowerRunePipeline::~PowerRunePipeline()
{
    // 通知调度器退出
    scheduler_exit_.store(true);

    // 通知所有阶段退出
    {
        std::lock_guard<std::mutex> lock(stage1_.mtx);
        stage1_.exit_flag = true;
    }
    {
        std::lock_guard<std::mutex> lock(stage2_.mtx);
        stage2_.exit_flag = true;
    }
    {
        std::lock_guard<std::mutex> lock(stage3_.mtx);
        stage3_.exit_flag = true;
    }
    {
        std::lock_guard<std::mutex> lock(stage4_.mtx);
        stage4_.exit_flag = true;
    }
    stage1_.cv.notify_one();
    stage2_.cv.notify_one();
    stage3_.cv.notify_one();
    stage4_.cv.notify_one();

    // 等待调度器退出
    if (scheduler_thread_.joinable()) scheduler_thread_.join();
    // 等待阶段线程退出
    if (stage1_.worker.joinable()) stage1_.worker.join();
    if (stage2_.worker.joinable()) stage2_.worker.join();
    if (stage3_.worker.joinable()) stage3_.worker.join();
    if (stage4_.worker.joinable()) stage4_.worker.join();

    // unique_ptr 自动清理所有队列和数据，无需手动 delete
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
        return input_queue_.size() < (size_t)max_queue_size_;
    });
    input_queue_.push_back(std::move(data));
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
