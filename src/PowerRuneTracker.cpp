#include "PowerRuneTracker.h"
#include <string>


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


// ==================== 阶段1：推理 start / isIdle / run ====================

void PowerRuneTracker::Stage1::start(std::vector<PipelineData*>& d_list)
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

bool PowerRuneTracker::Stage1::isIdle() const
{
    return idle.load();
}

void PowerRuneTracker::Stage1::run()
{
    while (true) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return !idle.load() || exit_flag; });
        if (exit_flag) return;

        std::vector<PipelineData*> local_data_list = data_list;
        lock.unlock();

        // 收集所有帧，调用批量推理
        std::vector<cv::Mat> frames;
        frames.reserve(local_data_list.size());
        for (auto* d : local_data_list) {
            frames.push_back(d->initial.frame);
        }

        std::vector<std::vector<PoseDetection>> batch_results =
            infer_p->infer(frames, conf_threshold);

        // 分发结果回各 PipelineData
        for (size_t i = 0; i < local_data_list.size(); ++i) {
            local_data_list[i]->stage1.detections = batch_results[i];
        }

        // 完成，回到空闲状态
        idle.store(true);
    }
}


// ==================== 阶段2：位姿解算 + 坐标转换 start / isIdle / run ====================

void PowerRuneTracker::Stage2::start(PipelineData& d)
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

bool PowerRuneTracker::Stage2::isIdle() const
{
    return idle.load();
}

void PowerRuneTracker::Stage2::run()
{
    while (true) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return !idle.load() || exit_flag; });
        if (exit_flag) return;

        PipelineData* d = data;
        lock.unlock();

        // 更新相机位姿
        coord_transform.updateCamOrientation(
            d->initial.cam_yaw, d->initial.cam_pitch, d->initial.cam_roll);
        coord_transform.updateCamPosition(
            d->initial.cam_x, d->initial.cam_y, d->initial.cam_z);

        // PnP 位姿解算
        d->stage2.combined_pose =
            pose_solver.estimateCombinedPose(d->stage1.detections);

        if (d->stage2.combined_pose.valid()) {
            d->stage2.pose_valid = true;

            // 多步连续转换: tvec → 世界位置
            d->stage2.pr_world_posi =
                coord_transform.pnpTvecToWorldPosi(d->stage2.combined_pose.tvec);
            // 多步连续转换: rvec → 世界欧拉角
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


// ==================== 阶段3：滤波 + 预测 start / isIdle / run ====================

void PowerRuneTracker::Stage3::start(PipelineData& d)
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

bool PowerRuneTracker::Stage3::isIdle() const
{
    return idle.load();
}

void PowerRuneTracker::Stage3::run()
{
    while (true) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return !idle.load() || exit_flag; });
        if (exit_flag) return;

        PipelineData* d = data;
        lock.unlock();

        if (d->stage2.pose_valid) {
            // Y轴滤波 (自动初始化 + 更新，dt 在 filter 内部自动计算)
            float time_diff = std::chrono::duration<float>(
                d->initial.frame_timestamp - last_valid_timestamp).count();
            bool is_continuous = time_diff < 0.05f;
            y_axis_filter.update(
                d->stage2.pr_world_posi,
                d->stage2.pr_world_rot_mat,
                d->initial.frame_timestamp,
                is_continuous);
            last_valid_timestamp = d->initial.frame_timestamp;

            // 读取滤波结果
            d->stage3.filtered_omega = y_axis_filter.getAngularVelocity();
            d->stage3.jump_a         = y_axis_filter.getJumpA();
            d->stage3.flip           = y_axis_filter.getFlip();
            d->stage3.filtered_pos   = y_axis_filter.getPosition();
            d->stage3.filtered_R     = y_axis_filter.getRotation(false);
            d->stage3.predicted_R    = y_axis_filter.predictRotation(0.3f, true);

            // 根据角速度设置 Roll 预测器方向
            if (d->stage3.filtered_omega > 0.0f) {
                roll_predictor.setDirection(1);
            } else if (d->stage3.filtered_omega < 0.0f) {
                roll_predictor.setDirection(-1);
            }

            // Roll 预测器: 输入 = rotationMatrixToEuler(filtered_R) 的 roll 分量(第三分量)
            cv::Vec3f filtered_euler = CoordinateTransform::rotationMatrixToEuler(
                y_axis_filter.getRotation(true));
            d->stage3.filtered_euler_roll = filtered_euler[2];
            roll_predictor.update(filtered_euler[2], d->initial.frame_timestamp);
        } else {
            // 无有效位姿时的处理
            float time_since_valid = std::chrono::duration<float>(
                d->initial.frame_timestamp - last_valid_timestamp).count();
            if (time_since_valid > 3.0f) {
                y_axis_filter.reset();
                roll_predictor.reset();
            } else {
                // 未超时：Roll 预测器仅做 o_t 时间推移，不重新拟合
                roll_predictor.updateWithoutData(d->initial.frame_timestamp);
            }
        }

        // 无论位姿是否有效，均填充 Roll 预测器可视化数据
        d->stage3.fit_valid    = roll_predictor.isValid();
        d->stage3.a_fitted     = roll_predictor.getA();
        d->stage3.omega_fitted = roll_predictor.getOmega();
        d->stage3.o_t_fitted   = roll_predictor.getO_t();
        d->stage3.direction    = roll_predictor.getDirection();

        // 填充 Roll 预测器可视化曲线数据
        if (roll_predictor.isValid()) {
            roll_predictor.getVisualizationPoints(
                d->stage3.fitted_curve,
                d->stage3.raw_points);
        }

        idle.store(true);
    }
}


// ==================== 阶段4：可视化绘制 start / isIdle / run ====================

void PowerRuneTracker::Stage4::start(PipelineData& d)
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

bool PowerRuneTracker::Stage4::isIdle() const
{
    return idle.load();
}

void PowerRuneTracker::Stage4::run()
{
    while (true) {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return !idle.load() || exit_flag; });
        if (exit_flag) return;

        PipelineData* d = data;
        lock.unlock();

        // 更新相机位姿
        coord_transform.updateCamOrientation(
            d->initial.cam_yaw, d->initial.cam_pitch, d->initial.cam_roll);
        coord_transform.updateCamPosition(
            d->initial.cam_x, d->initial.cam_y, d->initial.cam_z);

        // 将流水线数据打包为可视化所需结构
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
        vis_data.filtered_pose.predicted_R    = d->stage3.predicted_R;

        vis_data.roll_predictor.fit_valid    = d->stage3.fit_valid;
        vis_data.roll_predictor.a_fitted     = d->stage3.a_fitted;
        vis_data.roll_predictor.omega_fitted = d->stage3.omega_fitted;
        vis_data.roll_predictor.o_t_fitted   = d->stage3.o_t_fitted;
        vis_data.roll_predictor.direction    = d->stage3.direction;
        vis_data.roll_predictor.fitted_curve = d->stage3.fitted_curve;
        vis_data.roll_predictor.raw_points   = d->stage3.raw_points;

        // 绘制
        cv::Mat display = d->initial.frame.clone();
        visualizer.render(display, vis_data,
            coord_transform,
            pose_solver);

        d->stage4.display = display;
        d->stage4.detection_count = d->stage1.detections.size();

        idle.store(true);
    }
}


// ==================== PowerRuneTracker 构造 / 析构 ====================

PowerRuneTracker::PowerRuneTracker()
    : stage2_(intrinsics, distortion)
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
    std::cout << "========================================" << std::endl;

    // 启动各阶段工作线程
    stage1_.worker = std::thread(&Stage1::run, &stage1_);
    stage2_.worker = std::thread(&Stage2::run, &stage2_);
    stage3_.worker = std::thread(&Stage3::run, &stage3_);
    stage4_.worker = std::thread(&Stage4::run, &stage4_);
}

PowerRuneTracker::~PowerRuneTracker()
{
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

    if (stage1_.worker.joinable()) stage1_.worker.join();
    if (stage2_.worker.joinable()) stage2_.worker.join();
    if (stage3_.worker.joinable()) stage3_.worker.join();
    if (stage4_.worker.joinable()) stage4_.worker.join();
}


// ==================== 主流程 ====================

PowerRuneTracker::ProcessResult
PowerRuneTracker::process(const cv::Mat& frame,
                          const std::chrono::steady_clock::time_point& frame_timestamp)
{
    PipelineData data;

    // 填充初始数据
    data.initial.frame = frame;
    data.initial.frame_timestamp = frame_timestamp;
    // 相机位姿后续会作为参数传入（占位符）
    data.initial.cam_yaw   = 0.0f;
    data.initial.cam_pitch = 0.0f;
    data.initial.cam_roll  = 0.0f;
    data.initial.cam_x     = 0.0f;
    data.initial.cam_y     = 0.0f;
    data.initial.cam_z     = 0.0f;

    // 按阶段执行：start → 轮询等待空闲 → 下一阶段
    std::vector<PipelineData*> data_list{&data};
    stage1_.start(data_list);
    while (!stage1_.isIdle()) {}

    stage2_.start(data);
    while (!stage2_.isIdle()) {}

    stage3_.start(data);
    while (!stage3_.isIdle()) {}

    stage4_.start(data);
    while (!stage4_.isIdle()) {}

    ProcessResult result;
    result.display = data.stage4.display;
    result.detection_count = data.stage4.detection_count;
    return result;
}