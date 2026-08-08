#ifndef YOLOPOSEINFER_H
#define YOLOPOSEINFER_H

#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <vector>
#include <string>
#include <utility>

struct PoseDetection {
    cv::Rect2f rect;                 // 边界框 (x, y, width, height) 基于原图尺寸
    int class_id;                    // 类别ID (0~7)
    float confidence;                // 置信度 (0~1)
    std::vector<cv::Point3f> keypoints; // 关键点: (x, y, visibility) 基于原图尺寸
};

class YoloPoseInfer {
public:
    YoloPoseInfer(const std::string& model_path_xml,
                    const std::string& model_path_bin,
                    const std::string& device,
                    int max_batch = 4);

    YoloPoseInfer(const std::string& model_path_onnx,
                    const std::string& device,
                    int max_batch = 4);

    /// 主推理接口：接收原始帧的指针向量，避免外部拷贝 cv::Mat
    /// 内部仍会 resize 生成推理所需尺寸的新图像
    std::vector<std::vector<PoseDetection>> infer(const std::vector<const cv::Mat*>& imgs,
                                                   float conf_threshold = 0.5f);

private:
    ov::Core core;
    int max_batch_;
    // index i 对应 batch_size = i+1
    std::vector<ov::CompiledModel> compiled_models_;
    std::vector<ov::InferRequest> infer_requests_;

    int input_width = 640;
    int input_height = 640;
    int max_det = 300;
    int num_keypoints = 32;
    int output_dim = 6 + num_keypoints * 3;

    void init(const std::string& model_path_xml,
              const std::string& model_path_bin,
              const std::string& device,
              int max_batch);

    static std::pair<std::string, std::string> convertOnnxToIR(const std::string& onnx_path);

    std::vector<PoseDetection> postprocess(const float* data, int num_dets,
                                            int orig_w, int orig_h,
                                            float conf_threshold);

    /// 执行单次批量推理
    std::vector<std::vector<PoseDetection>> inferBatch(const std::vector<const cv::Mat*>& imgs,
                                                         int batch_idx,
                                                         float conf_threshold);
};

#endif // YOLOPOSEINFER_H
