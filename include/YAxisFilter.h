#ifndef Y_AXIS_FILTER_H
#define Y_AXIS_FILTER_H

#include <opencv2/core.hpp>
#include <Eigen/Geometry>

/**
 * @brief 针对"绕物体自身 Y 轴快速旋转，位置及轴倾斜缓慢变化"的专用滤波器。
 * 
 * 输入：观测到的物体位置 (cv::Vec3f) 和姿态旋转矩阵 (cv::Mat, 3x3 float)
 * 输出：滤波后的位置和姿态矩阵。
 * 
 * 核心原理：将姿态误差分解为绕物体当前 Y 轴的旋转（快通道）和垂直方向的倾斜（慢通道），
 * 分别应用不同增益，从而实现位置和轴方向平滑、绕轴角度快速跟踪。
 * 
 * 绕 Y 轴旋转分量额外维护角速度状态 omega_est_，通过预测-校正实现对匀速/慢变转速
 * 的精确估计与跟踪。
 */
class YAxisFilter
{
public:
    /**
     * @brief 构造函数
     * @param alpha_slow   轴倾斜（垂直方向）的增益，推荐 0.01~0.05，越小越平滑
     * @param alpha_fast   绕轴自旋（平行方向）的增益，推荐 1.0，实现快速响应
     * @param alpha_pos    位置更新增益，推荐 0.01~0.05，越小越平滑
     * @param alpha_omega  角速度更新的增益，推荐 0.01~0.1，越小越平滑
     */
    YAxisFilter(float alpha_slow  = 0.1f,
                float alpha_fast  = 1.0f,
                float alpha_pos   = 0.1f,
                float alpha_omega = 0.05f);

    /**
     * @brief 初始化滤波器状态（初始位置和姿态）
     * @param init_pos  初始位置
     * @param init_rot  初始旋转矩阵（3x3 float），必须为正交归一化矩阵
     */
    void initialize(const cv::Vec3f& init_pos, const cv::Mat& init_rot);

    /**
     * @brief 核心更新函数，输入观测值和时间步长，更新内部状态
     * @param obs_pos  观测到的位置
     * @param obs_rot  观测到的姿态旋转矩阵（3x3 float）
     * @param dt       距离上一帧的时间间隔（秒），用于角速度积分预测
     */
    void update(const cv::Vec3f& obs_pos, const cv::Mat& obs_rot, float dt);

    /**
     * @brief 获取当前滤波后的位置
     */
    cv::Vec3f getPosition() const;

    /**
     * @brief 获取当前滤波后的姿态旋转矩阵（3x3 float）
     */
    cv::Mat getRotation() const;

    /**
     * @brief 获取当前估计的绕 Y 轴角速度（rad/s）
     */
    float getAngularVelocity() const;

    /**
     * @brief 利用当前滤波姿态矩阵和角速度进行前向预测
     * @param delta_t  预测时间（秒），>0 表示向未来预测
     * @return 预测时间后的姿态旋转矩阵（3x3 float），仅绕 Y 轴旋转
     */
    cv::Mat predictRotation(float delta_t) const;

private:
    // 辅助转换函数
    static Eigen::Quaternionf matToQuaternion(const cv::Mat& R);
    static cv::Mat quaternionToMat(const Eigen::Quaternionf& q);

    // 状态
    cv::Vec3f p_est_;                 // 滤波位置
    Eigen::Quaternionf q_est_;        // 滤波姿态（四元数）
    float omega_est_;                 // 绕 Y 轴角速度估计 (rad/s)

    // 增益参数
    float alpha_slow_;
    float alpha_fast_;
    float alpha_pos_;
    float alpha_omega_;
};

#endif // Y_AXIS_FILTER_H