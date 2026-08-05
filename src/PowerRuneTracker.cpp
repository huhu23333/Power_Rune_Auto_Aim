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


PowerRuneTracker::PowerRuneTracker()
    : inference_{}
    , pose_estimation_{PowerRunePoseSolver(intrinsics, distortion), CoordinateTransform()}
    , filter_predict_{}
    , visualization_{PowerRuneVisualizer(), CoordinateTransform(), PowerRunePoseSolver(intrinsics, distortion)}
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
    inference_.infer_p = std::make_unique<YoloPoseInfer>(ONNX_MODEL_PATH, device);
    std::cout << "========================================" << std::endl;
    std::cout << "YOLO-pose Model" << std::endl;
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "    Model: " << ONNX_MODEL_PATH << std::endl;
    std::cout << "    Device: " << device << std::endl;
    std::cout << "    Confidence threshold: " << local_conf << std::endl;
    std::cout << "========================================" << std::endl;
}


// ==================== 阶段1：推理 ====================
void PowerRuneTracker::stage1_inference(PipelineData& data)
{
    // 使用全局常量 conf_threshold
    std::vector<std::vector<PoseDetection>> batch_results =
        inference_.infer_p->infer({data.initial.frame}, conf_threshold);
    data.stage1.detections = batch_results.empty()
        ? std::vector<PoseDetection>()
        : batch_results[0];
}


// ==================== 阶段2：位姿解算 + 坐标转换 ====================
void PowerRuneTracker::stage2_pose_estimation(PipelineData& data)
{
    // 更新相机位姿
    pose_estimation_.coord_transform.updateCamOrientation(
        data.initial.cam_yaw, data.initial.cam_pitch, data.initial.cam_roll);
    pose_estimation_.coord_transform.updateCamPosition(
        data.initial.cam_x, data.initial.cam_y, data.initial.cam_z);

    // PnP 位姿解算
    data.stage2.combined_pose =
        pose_estimation_.pose_solver.estimateCombinedPose(data.stage1.detections);

    if (data.stage2.combined_pose.valid()) {
        data.stage2.pose_valid = true;

        // 多步连续转换: tvec → 世界位置
        data.stage2.pr_world_posi =
            pose_estimation_.coord_transform.pnpTvecToWorldPosi(data.stage2.combined_pose.tvec);
        // 多步连续转换: rvec → 世界欧拉角
        data.stage2.pr_world_euler =
            pose_estimation_.coord_transform.pnpRvecToWorldEuler(data.stage2.combined_pose.rvec);
        data.stage2.pr_world_rot_mat =
            CoordinateTransform::eulerToRotationMatrix(data.stage2.pr_world_euler);
    } else {
        data.stage2.pose_valid = false;
    }
}


// ==================== 阶段3：滤波 + 预测 ====================
void PowerRuneTracker::stage3_filter_predict(PipelineData& data)
{
    if (data.stage2.pose_valid) {
        // Y轴滤波 (自动初始化 + 更新，dt 在 filter 内部自动计算)
        float time_diff = std::chrono::duration<float>(
            data.initial.frame_timestamp - filter_predict_.last_valid_timestamp).count();
        bool is_continuous = time_diff < 0.05f;
        filter_predict_.y_axis_filter.update(
            data.stage2.pr_world_posi,
            data.stage2.pr_world_rot_mat,
            data.initial.frame_timestamp,
            is_continuous);
        filter_predict_.last_valid_timestamp = data.initial.frame_timestamp;

        // 读取滤波结果
        data.stage3.filtered_omega = filter_predict_.y_axis_filter.getAngularVelocity();
        data.stage3.jump_a         = filter_predict_.y_axis_filter.getJumpA();
        data.stage3.flip           = filter_predict_.y_axis_filter.getFlip();
        data.stage3.filtered_pos   = filter_predict_.y_axis_filter.getPosition();
        data.stage3.filtered_R     = filter_predict_.y_axis_filter.getRotation(false);
        data.stage3.predicted_R    = filter_predict_.y_axis_filter.predictRotation(0.3f, true);

        // 根据角速度设置 Roll 预测器方向
        if (data.stage3.filtered_omega > 0.0f) {
            filter_predict_.roll_predictor.setDirection(1);
        } else if (data.stage3.filtered_omega < 0.0f) {
            filter_predict_.roll_predictor.setDirection(-1);
        }

        // Roll 预测器: 输入 = rotationMatrixToEuler(filtered_R) 的 roll 分量(第三分量)
        cv::Vec3f filtered_euler = CoordinateTransform::rotationMatrixToEuler(
            filter_predict_.y_axis_filter.getRotation(true));
        data.stage3.filtered_euler_roll = filtered_euler[2];
        filter_predict_.roll_predictor.update(filtered_euler[2], data.initial.frame_timestamp);
    } else {
        // 无有效位姿时的处理
        float time_since_valid = std::chrono::duration<float>(
            data.initial.frame_timestamp - filter_predict_.last_valid_timestamp).count();
        if (time_since_valid > 3.0f) {
            filter_predict_.y_axis_filter.reset();
            filter_predict_.roll_predictor.reset();
        } else {
            // 未超时：Roll 预测器仅做 o_t 时间推移，不重新拟合
            filter_predict_.roll_predictor.updateWithoutData(data.initial.frame_timestamp);
        }
    }

    // 无论位姿是否有效，均填充 Roll 预测器可视化数据
    data.stage3.fit_valid    = filter_predict_.roll_predictor.isValid();
    data.stage3.a_fitted     = filter_predict_.roll_predictor.getA();
    data.stage3.omega_fitted = filter_predict_.roll_predictor.getOmega();
    data.stage3.o_t_fitted   = filter_predict_.roll_predictor.getO_t();
    data.stage3.direction    = filter_predict_.roll_predictor.getDirection();

    // 填充 Roll 预测器可视化曲线数据
    if (filter_predict_.roll_predictor.isValid()) {
        filter_predict_.roll_predictor.getVisualizationPoints(
            data.stage3.fitted_curve,
            data.stage3.raw_points);
    }
}


// ==================== 阶段4：可视化绘制 ====================
void PowerRuneTracker::stage4_visualization(PipelineData& data)
{
    // 更新相机位姿
    visualization_.coord_transform.updateCamOrientation(
        data.initial.cam_yaw, data.initial.cam_pitch, data.initial.cam_roll);
    visualization_.coord_transform.updateCamPosition(
        data.initial.cam_x, data.initial.cam_y, data.initial.cam_z);

    // 将流水线数据打包为可视化所需结构
    VisualizationData vis_data;
    vis_data.detection.detections = data.stage1.detections;

    if (data.stage2.pose_valid) {
        vis_data.raw_pose.world_pos     = data.stage2.pr_world_posi;
        vis_data.raw_pose.world_euler   = data.stage2.pr_world_euler;
        vis_data.raw_pose.world_tvec    = data.stage2.combined_pose.tvec;
        vis_data.raw_pose.world_rot_mat = data.stage2.pr_world_rot_mat;
    }

    vis_data.filtered_pose.filtered_omega = data.stage3.filtered_omega;
    vis_data.filtered_pose.jump_a         = data.stage3.jump_a;
    vis_data.filtered_pose.flip           = data.stage3.flip;
    vis_data.filtered_pose.filtered_pos   = data.stage3.filtered_pos;
    vis_data.filtered_pose.filtered_R     = data.stage3.filtered_R;
    vis_data.filtered_pose.predicted_R    = data.stage3.predicted_R;

    vis_data.roll_predictor.fit_valid    = data.stage3.fit_valid;
    vis_data.roll_predictor.a_fitted     = data.stage3.a_fitted;
    vis_data.roll_predictor.omega_fitted = data.stage3.omega_fitted;
    vis_data.roll_predictor.o_t_fitted   = data.stage3.o_t_fitted;
    vis_data.roll_predictor.direction    = data.stage3.direction;
    vis_data.roll_predictor.fitted_curve = data.stage3.fitted_curve;
    vis_data.roll_predictor.raw_points   = data.stage3.raw_points;

    // 绘制
    cv::Mat display = data.initial.frame.clone();
    visualization_.visualizer.render(display, vis_data,
        visualization_.coord_transform,
        visualization_.pose_solver);

    data.stage4.display = display;
    data.stage4.detection_count = data.stage1.detections.size();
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

    // 按阶段执行
    stage1_inference(data);
    stage2_pose_estimation(data);
    stage3_filter_predict(data);
    stage4_visualization(data);

    ProcessResult result;
    result.display = data.stage4.display;
    result.detection_count = data.stage4.detection_count;
    return result;
}