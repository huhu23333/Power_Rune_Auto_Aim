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

bool VideoInputMode::getNextFrame(cv::Mat& frame) {
    if (!cap_.read(frame) || frame.empty()) {
        // Reached end of video — loop back to start
        cout << "[VideoInputMode] End of video reached, looping to start." << endl;
        cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
        // Read the first frame after rewind
        if (!cap_.read(frame) || frame.empty()) {
            cerr << "[VideoInputMode] Failed to read frame after rewind." << endl;
            return false;
        }
    }
    return true;
}