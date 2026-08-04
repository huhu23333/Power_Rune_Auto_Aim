// CoordinateTransform.cpp
#include "CoordinateTransform.h"

// 坐标系定义(CamFrame)：
// x：向右，y：向前，z：向上
// yaw：绕z轴 从上方看逆时针 x轴转向y轴，pitch：绕x轴 抬头 y轴转向z轴，roll：绕y轴 从画面看顺时针 z轴转向x轴

cv::Vec3f CoordinateTransform::pnpRvecToEuler(cv::Mat rvec) {
    // 此处获得的欧拉角为RestFrame中定义的坐标系的欧拉角，即：
    // x：向右，y：向前，z：向上
    // yaw：绕z轴 从上方看逆时针 x轴转向y轴，pitch：绕x轴 抬头 y轴转向z轴，roll：绕y轴 从画面看顺时针 z轴转向x轴
    if (rvec.empty()) return cv::Vec3f(0, 0, 0);
    cv::Mat rmat;
    cv::Rodrigues(rvec, rmat); // 从旋转向量得到旋转矩阵

    float pitch = std::asin(-rmat.at<double>(1, 2));
    const float epsilon = 1e-6;
    float yaw, roll;
    if (std::abs(std::cos(pitch)) > epsilon) {
        yaw = std::atan2(-rmat.at<double>(0, 2), rmat.at<double>(2, 2));
        roll = std::atan2(rmat.at<double>(1, 0), rmat.at<double>(1, 1));
    } else {
        roll = 0.0f;
        yaw = std::atan2(rmat.at<double>(2, 0), rmat.at<double>(0, 0));
    }
    return cv::Vec3f(yaw, pitch, roll);
}

cv::Vec3f CoordinateTransform::pnpTvecToPosi(cv::Mat tvec) {
    return cv::Vec3f(
        static_cast<float>(tvec.at<double>(0)),
        static_cast<float>(tvec.at<double>(1)),
        static_cast<float>(tvec.at<double>(2))
    );
}

cv::Mat CoordinateTransform::eulerToRotationMatrix(float yaw, float pitch, float roll) {
    float cy = std::cos(yaw);
    float sy = std::sin(yaw);
    float cp = std::cos(pitch);
    float sp = std::sin(pitch);
    float cr = std::cos(roll);
    float sr = std::sin(roll);

    return (cv::Mat_<float>(3, 3) <<
        cy * cr - sy * sp * sr, -sy * cp, cy * sr + sy * sp * cr,
        sy * cr + cy * sp * sr,  cy * cp, sy * sr - cy * sp * cr,
        -cp * sr,                sp,      cp * cr
    );
}

cv::Vec3f CoordinateTransform::rotationMatrixToEuler(cv::Mat R) {
    // 提取矩阵元素
    float M00 = R.at<float>(0, 0);
    float M01 = R.at<float>(0, 1);
    float M02 = R.at<float>(0, 2);
    float M10 = R.at<float>(1, 0);
    float M11 = R.at<float>(1, 1);
    float M12 = R.at<float>(1, 2);
    float M20 = R.at<float>(2, 0);
    float M21 = R.at<float>(2, 1);
    float M22 = R.at<float>(2, 2);

    float pitch = std::asin(std::max(-1.0f, std::min(1.0f, M21)));
    const float epsilon = 1e-6f;
    float yaw, roll;
    if (std::fabs(std::cos(pitch)) > epsilon) {
        yaw = std::atan2(-M01, M11);
        roll = std::atan2(-M20, M22);
    } else {
        roll = 0.0f;
        yaw = std::atan2(M10, M00);
    }
    return cv::Vec3f(yaw, pitch, roll);
}

void CoordinateTransform::updateCamOrientation(float yaw, float pitch, float roll) {
    camera_yaw = yaw;
    camera_pitch = pitch;
    camera_roll = roll;
}

void CoordinateTransform::updateCamPosition(float x, float y, float z) {
    camera_x = x;
    camera_y = y;
    camera_z = z;
}

cv::Vec3f CoordinateTransform::getCamOrientation() const {
    return cv::Vec3f(camera_yaw, camera_pitch, camera_roll);
}

cv::Vec3f CoordinateTransform::getCamPosition() const {
    return cv::Vec3f(camera_x, camera_y, camera_z);
}

cv::Vec3f CoordinateTransform::pnpToCam_posi(cv::Vec3f posi_pnp) {
    return cv::Vec3f(posi_pnp[0], posi_pnp[2], -posi_pnp[1]);
}

cv::Vec3f CoordinateTransform::camToPnp_posi(cv::Vec3f posi_cam) {
    return cv::Vec3f(posi_cam[0], -posi_cam[2], posi_cam[1]);
}

cv::Vec3f CoordinateTransform::camToWorld_posi(cv::Vec3f posi_cam) const {
    cv::Mat R = eulerToRotationMatrix(camera_yaw, camera_pitch, camera_roll);
    cv::Mat v = (cv::Mat_<float>(3, 1) << posi_cam[0], posi_cam[1], posi_cam[2]);
    cv::Mat v_rotated = R * v;
    return cv::Vec3f(
        v_rotated.at<float>(0, 0) + camera_x,
        v_rotated.at<float>(1, 0) + camera_y,
        v_rotated.at<float>(2, 0) + camera_z
    );
}

cv::Vec3f CoordinateTransform::worldToCam_posi(cv::Vec3f posi_world) const {
    cv::Mat R = eulerToRotationMatrix(camera_yaw, camera_pitch, camera_roll);
    cv::Mat v = (cv::Mat_<float>(3, 1) <<
        posi_world[0] - camera_x,
        posi_world[1] - camera_y,
        posi_world[2] - camera_z
    );
    cv::Mat v_rotated = R.t() * v;
    return cv::Vec3f(
        v_rotated.at<float>(0, 0),
        v_rotated.at<float>(1, 0),
        v_rotated.at<float>(2, 0)
    );
}

cv::Vec3f CoordinateTransform::camToWorld_euler(cv::Vec3f euler_cam) const {
    cv::Mat camRotationMatrix = eulerToRotationMatrix(camera_yaw, camera_pitch, camera_roll);
    cv::Mat objectRotationMatrix = eulerToRotationMatrix(euler_cam[0], euler_cam[1], euler_cam[2]);
    cv::Mat worldRotationMatrix = camRotationMatrix * objectRotationMatrix;
    return rotationMatrixToEuler(worldRotationMatrix);
}

cv::Vec3f CoordinateTransform::worldToCam_euler(cv::Vec3f euler_world) const {
    cv::Mat camRotationMatrix = eulerToRotationMatrix(camera_yaw, camera_pitch, camera_roll);
    cv::Mat camRotationMatrixInv = camRotationMatrix.t();
    cv::Mat objectRotationMatrix = eulerToRotationMatrix(euler_world[0], euler_world[1], euler_world[2]);
    cv::Mat camRotationResult = camRotationMatrixInv * objectRotationMatrix;
    return rotationMatrixToEuler(camRotationResult);
}

// ==================== 多步连续转换打包 ====================

cv::Vec3f CoordinateTransform::pnpTvecToCamPosi(cv::Mat tvec) {
    cv::Vec3f posi_pnp = pnpTvecToPosi(tvec);
    return pnpToCam_posi(posi_pnp);
}

cv::Vec3f CoordinateTransform::pnpTvecToWorldPosi(cv::Mat tvec) const {
    cv::Vec3f posi_pnp = pnpTvecToPosi(tvec);
    cv::Vec3f posi_cam = pnpToCam_posi(posi_pnp);
    return camToWorld_posi(posi_cam);
}

cv::Vec3f CoordinateTransform::pnpRvecToWorldEuler(cv::Mat rvec) const {
    cv::Vec3f euler_cam = pnpRvecToEuler(rvec);
    return camToWorld_euler(euler_cam);
}

cv::Vec3f CoordinateTransform::worldToPnp_posi(cv::Vec3f posi_world) const {
    cv::Vec3f posi_cam = worldToCam_posi(posi_world);
    return camToPnp_posi(posi_cam);
}
