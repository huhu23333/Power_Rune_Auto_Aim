#include "YAxisFilter.h"
#include <cmath>

// 辅助：将 OpenCV 3x3 浮点矩阵转为 Eigen 四元数
Eigen::Quaternionf YAxisFilter::matToQuaternion(const cv::Mat& R)
{
    // 假设 R 是 3x3 CV_32F 矩阵
    CV_Assert(R.type() == CV_32F && R.rows == 3 && R.cols == 3);
    Eigen::Matrix3f eigR;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            eigR(i, j) = R.at<float>(i, j);
    return Eigen::Quaternionf(eigR).normalized();
}

// 辅助：将 Eigen 四元数转为 OpenCV 3x3 浮点矩阵
cv::Mat YAxisFilter::quaternionToMat(const Eigen::Quaternionf& q)
{
    Eigen::Matrix3f eigR = q.normalized().toRotationMatrix();
    cv::Mat R(3, 3, CV_32F);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R.at<float>(i, j) = eigR(i, j);
    return R;
}

// 构造函数
YAxisFilter::YAxisFilter(float alpha_slow, float alpha_fast, float alpha_pos, float alpha_omega)
    : alpha_slow_(alpha_slow), alpha_fast_(alpha_fast), alpha_pos_(alpha_pos), alpha_omega_(alpha_omega)
{
    // 默认初始状态为单位四元数、零位置和零角速度，用户需调用 initialize() 设定真实初值
    q_est_ = Eigen::Quaternionf::Identity();
    p_est_ = cv::Vec3f(0.0f, 0.0f, 0.0f);
    omega_est_ = 0.0f;
}

// 初始化
void YAxisFilter::initialize(const cv::Vec3f& init_pos, const cv::Mat& init_rot)
{
    p_est_ = init_pos;
    q_est_ = matToQuaternion(init_rot);
    omega_est_ = 0.0f;
}

// 核心更新（带角速度预测-校正）
void YAxisFilter::update(const cv::Vec3f& obs_pos, const cv::Mat& obs_rot, float dt)
{
    // 0. 如果时间步长有效，先做预测：用当前角速度估计推进绕 Y 轴的旋转
    if (dt > 1e-6f) {
        Eigen::Matrix3f R_est = q_est_.toRotationMatrix();
        Eigen::Vector3f y_axis = R_est.col(1);  // 物体 Y 轴
        // 预测：绕 Y 轴旋转 omega_est * dt
        Eigen::AngleAxisf aa_pred(omega_est_ * dt, y_axis);
        q_est_ = Eigen::Quaternionf(aa_pred) * q_est_;
        q_est_.normalize();
    }

    // 1. 将观测旋转矩阵转为四元数
    Eigen::Quaternionf q_meas = matToQuaternion(obs_rot);

    // 2. 计算残差四元数（测量相对于预测后的估计）
    Eigen::Quaternionf dq = q_meas * q_est_.inverse();
    // 保证最短路径（w > 0）
    if (dq.w() < 0.0f) {
        dq.coeffs() = -dq.coeffs();  // 取反，保持 w>0
    }

    // 3. 提取三维轴角误差（假设小角度，直接取虚部*2）
    Eigen::Vector3f dtheta = 2.0f * dq.vec();  // 此时 dq 已是单位四元数

    // 4. 提取当前估计的物体 Y 轴在世界坐标系下的方向（旋转矩阵的第二列）
    Eigen::Matrix3f R_est = q_est_.toRotationMatrix();
    Eigen::Vector3f y_axis = R_est.col(1);  // 物体 Y 轴

    // 5. 分解误差为平行（绕轴自旋）和垂直（轴倾斜）分量
    float spin_scalar = dtheta.dot(y_axis);                  // 投影长度 (rad)
    Eigen::Vector3f dtheta_spin = spin_scalar * y_axis;      // 平行分量
    Eigen::Vector3f dtheta_tilt = dtheta - dtheta_spin;      // 垂直分量

    // 6. 角速度校正：spin_scalar 是预测后剩余的角误差，spin_scalar/dt 即角速度误差
    if (dt > 1e-6f) {
        omega_est_ += alpha_omega_ * spin_scalar / dt;
    }

    // 7. 分别应用不同增益到姿态修正
    Eigen::Vector3f dtheta_final = alpha_slow_ * dtheta_tilt + alpha_fast_ * dtheta_spin;

    // 8. 由最终误差构造修正四元数（采用角轴 -> 四元数）
    Eigen::Quaternionf q_corr;
    float norm = dtheta_final.norm();
    if (norm > 1e-6f) {
        Eigen::AngleAxisf aa(norm, dtheta_final / norm);
        q_corr = Eigen::Quaternionf(aa);
    } else {
        q_corr = Eigen::Quaternionf::Identity();
    }

    // 9. 更新姿态（左乘修正）
    q_est_ = q_corr * q_est_;
    q_est_.normalize();  // 防止数值漂移

    // 10. 更新位置（慢增益）
    p_est_ += alpha_pos_ * (obs_pos - p_est_);
}

// 获取滤波后的位置
cv::Vec3f YAxisFilter::getPosition() const
{
    return p_est_;
}

// 获取滤波后的姿态矩阵
cv::Mat YAxisFilter::getRotation() const
{
    return quaternionToMat(q_est_);
}

// 获取当前估计的绕 Y 轴角速度
float YAxisFilter::getAngularVelocity() const
{
    return omega_est_;
}

// 前向预测：基于当前滤波姿态和角速度，预测 delta_t 秒后的旋转矩阵
cv::Mat YAxisFilter::predictRotation(float delta_t) const
{
    Eigen::Matrix3f R_est = q_est_.toRotationMatrix();
    Eigen::Vector3f y_axis = R_est.col(1);  // 物体 Y 轴
    // 绕 Y 轴旋转 omega_est * delta_t
    Eigen::AngleAxisf aa_pred(omega_est_ * delta_t, y_axis);
    Eigen::Quaternionf q_pred = Eigen::Quaternionf(aa_pred) * q_est_;
    return quaternionToMat(q_pred);
}
