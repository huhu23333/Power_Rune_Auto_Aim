#include "PnPPentagonProjector.h"
#include "world_keypoints.hpp"
#include <cmath>
#include <stdexcept>

PnPPentagonProjector::PnPPentagonProjector(const CameraIntrinsics& intrinsics,
                                           const DistortionCoefficients& distortion)
    : intrinsics_(intrinsics)
    , distortion_(distortion)
    , pentagon_local_(generatePentagonPoints())
{
    camera_matrix_ = (cv::Mat_<float>(3, 3) <<
        intrinsics_.fx, 0.0f, intrinsics_.cx,
        0.0f, intrinsics_.fy, intrinsics_.cy,
        0.0f, 0.0f, 1.0f);

    dist_coeffs_ = (cv::Mat_<float>(5, 1) <<
        distortion_.k1, distortion_.k2, distortion_.p1,
        distortion_.p2, distortion_.k3);
}

std::vector<cv::Point3f> PnPPentagonProjector::generatePentagonPoints() {
    constexpr float PI = 3.14159265358979323846f;
    constexpr float radius = 0.6996f;
    constexpr float angle_step = 2.0f * PI / 5.0f;
    std::vector<cv::Point3f> pts;
    for (int i = 0; i < 5; ++i) {
        float angle = -PI / 2.0f + i * angle_step;
        pts.emplace_back(radius * std::cos(angle), radius * std::sin(angle), 0.0f);
    }
    return pts;
}

void PnPPentagonProjector::drawPentagon(cv::Mat& image,
                                        const PoseDetection& det,
                                        const cv::Scalar& color) const
{
    // 将关键点转为 Point2f 向量 (只取 x, y)
    std::vector<cv::Point2f> all_kpts_2d;
    all_kpts_2d.reserve(det.keypoints.size());
    for (const auto& kpt : det.keypoints) {
        all_kpts_2d.emplace_back(kpt.x, kpt.y);
    }

    auto extracted = power_rune_keypoints::extract_keypoints(det.class_id, all_kpts_2d);
    if (extracted.world_keypoints == nullptr ||
        extracted.world_keypoints->size() < 4 ||
        extracted.world_keypoints->size() != extracted.image_keypoints.size())
    {
        return;
    }

    cv::Mat rvec, tvec;
    bool pnp_ok = cv::solvePnP(
        *extracted.world_keypoints,
        extracted.image_keypoints,
        camera_matrix_, dist_coeffs_,
        rvec, tvec,
        false, cv::SOLVEPNP_IPPE);

    if (!pnp_ok) return;

    // 投影局部五边形到图像
    std::vector<cv::Point2f> projected_pentagon;
    cv::projectPoints(pentagon_local_, rvec, tvec,
                      camera_matrix_, dist_coeffs_,
                      projected_pentagon);

    // 绘制五边形边
    for (size_t j = 0; j < projected_pentagon.size(); ++j) {
        size_t next = (j + 1) % projected_pentagon.size();
        cv::line(image, projected_pentagon[j], projected_pentagon[next],
                 color, 2);
    }

    // 绘制物体中心点 (3D原点投影)
    std::vector<cv::Point3f> center_3d = {cv::Point3f(0, 0, 0)};
    std::vector<cv::Point2f> center_proj;
    cv::projectPoints(center_3d, rvec, tvec,
                      camera_matrix_, dist_coeffs_, center_proj);
    if (!center_proj.empty()) {
        cv::circle(image, center_proj[0], 5, color, -1);
    }
}