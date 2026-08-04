// CoordinateTransform.h
#ifndef COORDINATE_TRANSFORM_H
#define COORDINATE_TRANSFORM_H

#include <opencv2/opencv.hpp>

class CoordinateTransform {
public:
    CoordinateTransform() : camera_yaw(0), camera_pitch(0), camera_roll(0), camera_x(0), camera_y(0), camera_z(0) {}
    ~CoordinateTransform() {}

    // 从PnP结果提取欧拉角和位置 (输入cv::Mat rvec/tvec, 输出cv::Vec3f)
    static cv::Vec3f pnpRvecToEuler(cv::Mat rvec);
    static cv::Vec3f pnpTvecToPosi(cv::Mat tvec);

    // 欧拉角与旋转矩阵互转
    static cv::Mat eulerToRotationMatrix(float yaw, float pitch, float roll);
    static cv::Mat eulerToRotationMatrix(cv::Vec3f euler) {
        return eulerToRotationMatrix(euler[0], euler[1], euler[2]);
    }
    static cv::Vec3f rotationMatrixToEuler(cv::Mat R);

    void updateCamOrientation(float yaw, float pitch, float roll);
    void updateCamPosition(float x, float y, float z);

    cv::Vec3f getCamOrientation() const;
    cv::Vec3f getCamPosition() const;

    // 坐标系转换 (单步)
    static cv::Vec3f pnpToCam_posi(cv::Vec3f posi_pnp);
    static cv::Vec3f camToPnp_posi(cv::Vec3f posi_cam);
    cv::Vec3f camToWorld_posi(cv::Vec3f posi_cam) const;
    cv::Vec3f worldToCam_posi(cv::Vec3f posi_world) const;
    cv::Vec3f camToWorld_euler(cv::Vec3f euler_cam) const;
    cv::Vec3f worldToCam_euler(cv::Vec3f euler_world) const;

    // 多步连续转换打包
    static cv::Vec3f pnpTvecToCamPosi(cv::Mat tvec);
    cv::Vec3f pnpTvecToWorldPosi(cv::Mat tvec) const;
    cv::Vec3f pnpRvecToWorldEuler(cv::Mat rvec) const;
    cv::Vec3f worldToPnp_posi(cv::Vec3f posi_world) const;

private:
    float camera_yaw;
    float camera_pitch;
    float camera_roll;
    float camera_x;
    float camera_y;
    float camera_z;
};

#endif // COORDINATE_TRANSFORM_H