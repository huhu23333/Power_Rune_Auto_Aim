#include "VideoInputMode.h"
#include <iostream>
#include <stdexcept>

using namespace std;

VideoInputMode::VideoInputMode(const string& video_path)
    : video_path_(video_path) {
    cap_.open(video_path);
    if (!cap_.isOpened()) {
        throw runtime_error("Failed to open video file: " + video_path);
    }
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    if (fps_ <= 0.0) fps_ = 30.0;
    cout << "[VideoInputMode] Opened: " << video_path
         << " | FPS: " << fps_ << endl;
}

bool VideoInputMode::getNextFrame(cv::Mat& frame,
                                  std::chrono::steady_clock::time_point& timestamp) {
    if (!cap_.read(frame) || frame.empty()) {
        // Reached end of video — loop back to start
        cout << "[VideoInputMode] End of video reached, looping to start." << endl;
        cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
        // frame_index_ = 0;
        // Read the first frame after rewind
        if (!cap_.read(frame) || frame.empty()) {
            cerr << "[VideoInputMode] Failed to read frame after rewind, try reopen." << endl;
            reOpenVideoFile();

            if (!cap_.read(frame) || frame.empty()) {
                cerr << "[VideoInputMode] Failed" << endl;
                return false;
            }
        }
    }

    if (first_frame_) {
        start_time_ = std::chrono::steady_clock::now();
        first_frame_ = false;
    }

    // Calculate theoretical timestamp based on video FPS and frame index
    double frame_interval_sec = 1.0 / fps_;
    auto delta_ns = std::chrono::nanoseconds(
        static_cast<int64_t>(frame_index_ * frame_interval_sec * 1e9));
    timestamp = start_time_ + delta_ns;

    frame_index_++;
    return true;
}

void VideoInputMode::reOpenVideoFile() {
    cap_.release();

    cap_.open(video_path_);
    if (!cap_.isOpened()) {
        throw runtime_error("Failed to open video file: " + video_path_);
    }
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    if (fps_ <= 0.0) fps_ = 30.0;
    cout << "[VideoInputMode] Opened: " << video_path_
         << " | FPS: " << fps_ << endl;
}