#include "YoloPoseInfer.h"
#include <iostream>
#include <cstdio>

void YoloPoseInfer::init(const std::string& model_path_xml,
                         const std::string& model_path_bin,
                         const std::string& device) {
    auto model = core.read_model(model_path_xml, model_path_bin);

    ov::preprocess::PrePostProcessor ppp(model);
    ppp.input().tensor()
        .set_element_type(ov::element::u8)
        .set_layout("NHWC")
        .set_color_format(ov::preprocess::ColorFormat::BGR);
    ppp.input().preprocess()
        .convert_element_type(ov::element::f32)
        .convert_color(ov::preprocess::ColorFormat::RGB)
        .scale({255.f, 255.f, 255.f});
    ppp.input().model().set_layout("NCHW");
    ppp.output().tensor().set_element_type(ov::element::f32);
    model = ppp.build();

    compiled_model = core.compile_model(model, device);
    infer_request = compiled_model.create_infer_request();

    std::cout << "[YoloPose] Model loaded. Input: " << compiled_model.input().get_shape()
              << ", Output: " << compiled_model.output().get_shape() << std::endl;
}

YoloPoseInfer::YoloPoseInfer(const std::string& model_path_xml,
                               const std::string& model_path_bin,
                               const std::string& device) {
    init(model_path_xml, model_path_bin, device);
}

YoloPoseInfer::YoloPoseInfer(const std::string& model_path_onnx,
                               const std::string& device) {
    // 检查 IR 文件是否已存在
    std::string base_path = model_path_onnx;
    size_t dot_pos = base_path.rfind(".onnx");
    if (dot_pos != std::string::npos)
        base_path = base_path.substr(0, dot_pos);
    std::string xml_path = base_path + ".xml";
    std::string bin_path = base_path + ".bin";

    bool need_convert = true;
    FILE* f_xml = fopen(xml_path.c_str(), "r");
    FILE* f_bin = fopen(bin_path.c_str(), "r");
    if (f_xml && f_bin) {
        need_convert = false;
        std::cout << "[INFO] IR files already exist, skipping conversion." << std::endl;
    }
    if (f_xml) fclose(f_xml);
    if (f_bin) fclose(f_bin);

    if (need_convert) {
        auto [xml, bin] = convertOnnxToIR(model_path_onnx);
        xml_path = xml;
        bin_path = bin;
    }

    init(xml_path, bin_path, device);
}

std::pair<std::string, std::string> YoloPoseInfer::convertOnnxToIR(const std::string& onnx_path) {
    ov::Core core;
    std::cout << "[INFO] Loading ONNX model: " << onnx_path << std::endl;
    auto model = core.read_model(onnx_path);

    std::string base_path = onnx_path;
    size_t dot_pos = base_path.rfind(".onnx");
    if (dot_pos != std::string::npos)
        base_path = base_path.substr(0, dot_pos);
    std::string xml_path = base_path + ".xml";
    std::string bin_path = base_path + ".bin";

    std::cout << "[INFO] Serializing model to IR format..." << std::endl;
    ov::serialize(model, xml_path, bin_path);
    std::cout << "[INFO] IR files generated: " << xml_path << ", " << bin_path << std::endl;

    return {xml_path, bin_path};
}

std::vector<PoseDetection> YoloPoseInfer::infer(const cv::Mat& img, float conf_threshold) {
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(input_width, input_height));

    ov::Tensor input_tensor(ov::element::u8,
                            {1, (size_t)input_height, (size_t)input_width, 3},
                            resized.data);
    infer_request.set_input_tensor(input_tensor);
    infer_request.infer();

    ov::Tensor output_tensor = infer_request.get_output_tensor();
    return postprocess(output_tensor, img.cols, img.rows, conf_threshold);
}

std::vector<PoseDetection> YoloPoseInfer::postprocess(const ov::Tensor& output_tensor,
                                                        int orig_w, int orig_h,
                                                        float conf_threshold) {
    std::vector<PoseDetection> detections;
    auto shape = output_tensor.get_shape();
    if (shape.size() != 3 || shape[0] != 1 || shape[2] != (size_t)output_dim)
    {
        std::cout << "here!" << std::endl;
        return detections;
    }

    float* data = output_tensor.data<float>();
    int num_dets = (int)shape[1];
    float scale_x = (float)orig_w / input_width;
    float scale_y = (float)orig_h / input_height;

    for (int i = 0; i < num_dets; ++i) {
        float* det = data + i * output_dim;
        float x1 = det[0], y1 = det[1], x2 = det[2], y2 = det[3];
        float confidence = det[4];
        int class_id = static_cast<int>(std::round(det[5]));

        if (confidence < conf_threshold || x2 <= x1 || y2 <= y1)
            continue;

        cv::Rect2f rect;
        rect.x = x1 * scale_x;
        rect.y = y1 * scale_y;
        rect.width = (x2 - x1) * scale_x;
        rect.height = (y2 - y1) * scale_y;

        std::vector<cv::Point3f> kpts;
        kpts.reserve(num_keypoints);
        for (int k = 0; k < num_keypoints; ++k) {
            float kx = det[6 + k*3 + 0] * scale_x;
            float ky = det[6 + k*3 + 1] * scale_y;
            float vis = det[6 + k*3 + 2];
            kpts.emplace_back(kx, ky, vis);
        }

        detections.push_back({rect, class_id, confidence, std::move(kpts)});
    }
    return detections;
}