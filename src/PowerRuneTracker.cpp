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



PowerRuneTracker::PowerRuneTracker()
    : conf_threshold_(0.5)
    , pose_solver_(intrinsics, distortion)
    , coordinate_transform_()
    , y_axis_filter_()
    , visualizer_()
{
    // 初始化 YoloPoseInfer
    if (FILE* f = fopen(ONNX_MODEL_PATH.c_str(), "r")) {
        fclose(f);
    } else {
        std::cerr << "[ERROR] ONNX model not found: " << ONNX_MODEL_PATH << std::endl;
        throw "ONNX model not found";
    }
    std::string device = "GPU";
    float conf_threshold = 0.5f;
    infer_p_ = std::make_unique<YoloPoseInfer>(ONNX_MODEL_PATH, device);
    std::cout << "========================================" << std::endl;
    std::cout << "YOLO-pose Model" << std::endl;
    std::cout << "----------------------------------------" << std::endl;
    std::cout << "    Model: " << ONNX_MODEL_PATH << std::endl;
    std::cout << "    Device: " << device << std::endl;
    std::cout << "    Confidence threshold: " << conf_threshold << std::endl;
    std::cout << "========================================" << std::endl;


}

PowerRuneTracker::ProcessResult
PowerRuneTracker::process(const cv::Mat& frame,
                          const std::chrono::steady_clock::time_point& frame_timestamp)
{
    ProcessResult result;

    // 相机位姿后续会作为参数传入（占位符）
    struct CamOrientation
    {
        float yaw;
        float pitch;
        float roll;
    };
    struct CamPosition
    {
        float x;
        float y;
        float z;
    };
    CamOrientation cam_orientation({0.0f, 0.0f, 0.0f});
    CamPosition cam_position({0.0f, 0.0f, 0.0f});

    // 推理 (单帧batch推理)
    std::vector<std::vector<PoseDetection>> batch_results = infer_p_->infer({frame}, conf_threshold_);
    std::vector<PoseDetection> detections = batch_results.empty() ? std::vector<PoseDetection>() : batch_results[0];

    // 打包可视化数据
    VisualizationData vis_data;
    vis_data.detection.detections = detections;

    // 数据处理: 位姿解算 + 坐标转换 + 滤波 + 预测
    // 在用到coordinate_transform_的地方动态设置相机位姿
    coordinate_transform_1_.updateCamOrientation(cam_orientation.yaw, cam_orientation.pitch, cam_orientation.roll);
    coordinate_transform_1_.updateCamPosition(cam_position.x, cam_position.y, cam_position.z);
    CombinedPoseResult combined_pose = pose_solver_.estimateCombinedPose(detections);
    if (combined_pose.valid()) {
        // 多步连续转换: tvec → 世界位置
        cv::Vec3f pr_world_posi = coordinate_transform_1_.pnpTvecToWorldPosi(combined_pose.tvec);
        // 多步连续转换: rvec → 世界欧拉角
        cv::Vec3f pr_world_euler = coordinate_transform_1_.pnpRvecToWorldEuler(combined_pose.rvec);
        cv::Mat pr_world_rot_mat = CoordinateTransform::eulerToRotationMatrix(pr_world_euler);

        // 填充可视化数据
        vis_data.raw_pose.world_pos   = pr_world_posi;
        vis_data.raw_pose.world_euler = pr_world_euler;
        vis_data.raw_pose.world_tvec  = combined_pose.tvec;
        vis_data.raw_pose.world_rot_mat = pr_world_rot_mat;

        // Y轴滤波 (自动初始化 + 更新，dt 在 filter 内部自动计算)
        if (std::chrono::duration<float>(frame_timestamp - last_valid_timestamp_).count() < 0.05f) {
            y_axis_filter_.update(pr_world_posi, pr_world_rot_mat, frame_timestamp, true);
        } else {
            y_axis_filter_.update(pr_world_posi, pr_world_rot_mat, frame_timestamp, false);
        }
        last_valid_timestamp_ = frame_timestamp;

        // 填充可视化数据
        vis_data.filtered_pose.filtered_omega = y_axis_filter_.getAngularVelocity();
        vis_data.filtered_pose.jump_a         = y_axis_filter_.getJumpA();
        vis_data.filtered_pose.flip           = y_axis_filter_.getFlip();
        vis_data.filtered_pose.filtered_pos   = y_axis_filter_.getPosition();
        vis_data.filtered_pose.filtered_R     = y_axis_filter_.getRotation(false);
        vis_data.filtered_pose.predicted_R    = y_axis_filter_.predictRotation(0.3f, true);

        // Roll 预测器: 输入 = rotationMatrixToEuler(filtered_R) 的 roll 分量(第三分量)
        // 根据角速度设置预测器方向
        float angular_velocity = y_axis_filter_.getAngularVelocity();
        if (angular_velocity > 0.0f) {
            roll_predictor_.setDirection(1);
        } else if (angular_velocity < 0.0f) {
            roll_predictor_.setDirection(-1);
        }

        cv::Vec3f filtered_euler = CoordinateTransform::rotationMatrixToEuler(
            y_axis_filter_.getRotation(true));
        roll_predictor_.update(filtered_euler[2], frame_timestamp);
    } else {
        // 无有效位姿时的处理
        if (std::chrono::duration<float>(frame_timestamp - last_valid_timestamp_).count() > 3.0f) {
            y_axis_filter_.reset();
            roll_predictor_.reset();
        } else {
            // 未超时：Roll 预测器仅做 o_t 时间推移，不重新拟合
            roll_predictor_.updateWithoutData(frame_timestamp);
        }
    }

    // 无论位姿是否有效，均填充 Roll 预测器可视化数据
    vis_data.roll_predictor.fit_valid    = roll_predictor_.isValid();
    vis_data.roll_predictor.a_fitted     = roll_predictor_.getA();
    vis_data.roll_predictor.omega_fitted = roll_predictor_.getOmega();
    vis_data.roll_predictor.o_t_fitted   = roll_predictor_.getO_t();
    vis_data.roll_predictor.direction    = roll_predictor_.getDirection();

    // 填充 Roll 预测器可视化曲线数据
    if (roll_predictor_.isValid()) {
        roll_predictor_.getVisualizationPoints(
            vis_data.roll_predictor.fitted_curve,
            vis_data.roll_predictor.raw_points);
    }


    // 可视化绘制
    // 在用到coordinate_transform_的地方动态设置相机位姿
    coordinate_transform_2_.updateCamOrientation(cam_orientation.yaw, cam_orientation.pitch, cam_orientation.roll);
    coordinate_transform_2_.updateCamPosition(cam_position.x, cam_position.y, cam_position.z);
    cv::Mat display = frame.clone();
    visualizer_.render(display, vis_data,
                       coordinate_transform_2_,
                       pose_solver_);

    result.display = display;
    result.detection_count = detections.size();
    return result;
}