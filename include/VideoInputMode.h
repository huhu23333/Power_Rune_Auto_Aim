#ifndef VIDEOINPUTMODE_H
#define VIDEOINPUTMODE_H

#include "IInputMode.h"
#include <chrono>
#include <string>

/**
 * @brief Video-file input mode.
 *
 * Reads frames sequentially from a video file.
 * When the video ends, it automatically loops back to the first frame.
 */
class VideoInputMode : public IInputMode {
public:
    /**
     * @param video_path  Path to the video file.
     * @throws std::runtime_error if the video cannot be opened.
     */
    explicit VideoInputMode(const std::string& video_path);

    bool getNextFrame(cv::Mat& frame,
                      std::chrono::steady_clock::time_point& timestamp) override;
    std::string getName() const override { return "Video"; }
    int getWaitKeyDelay() const override { return fps_ > 0 ? static_cast<int>(1000.0 / fps_) : 30; }

private:
    cv::VideoCapture cap_;
    double fps_;
    std::string video_path_;
    bool first_frame_ = true;
    std::chrono::steady_clock::time_point start_time_;
    int64_t frame_index_ = 0;

    void reOpenVideoFile();
};

#endif // VIDEOINPUTMODE_H