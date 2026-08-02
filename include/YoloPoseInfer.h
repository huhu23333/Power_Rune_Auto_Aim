#ifndef YOLOPOSEINFER_H
#define YOLOPOSEINFER_H

#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <vector>
#include <string>
#include <utility>

struct PoseDetection {
    cv::Rect2f rect;                 // 边界框 (x, y, width, height) 基于原图尺寸
    int class_id;                    // 类别ID (0~13)
    float confidence;                // 置信度 (0~1)
    std::vector<cv::Point3f> keypoints; // 关键点: (x, y, visibility) 基于原图尺寸
};

class YoloPoseInfer {
public:
    YoloPoseInfer(const std::string& model_path_xml,
                    const std::string& model_path_bin,
                    const std::string& device);

    YoloPoseInfer(const std::string& model_path_onnx,
                    const std::string& device);

    std::vector<PoseDetection> infer(const cv::Mat& img, float conf_threshold = 0.5f);

private:
    ov::Core core;
    ov::CompiledModel compiled_model;
    ov::InferRequest infer_request;

    int input_width = 640;
    int input_height = 640;
    int max_det = 300;
    int num_keypoints = 32;
    int output_dim = 6 + num_keypoints * 3;

    void init(const std::string& model_path_xml,
              const std::string& model_path_bin,
              const std::string& device);

    static std::pair<std::string, std::string> convertOnnxToIR(const std::string& onnx_path);

    std::vector<PoseDetection> postprocess(const ov::Tensor& output_tensor,
                                            int orig_w, int orig_h,
                                            float conf_threshold);
};

#endif // YOLOPOSEINFER_H
