#ifndef IINPUTMODE_H
#define IINPUTMODE_H

#include <opencv2/opencv.hpp>
#include <chrono>
#include <string>

/**
 * @brief Extra info associated with a frame (e.g. camera pose).
 */
struct ExtraInputInfo {
    float cam_x     = 0.0f;
    float cam_y     = 0.0f;
    float cam_z     = 0.0f;
    float cam_yaw   = 0.0f;
    float cam_pitch = 0.0f;
    float cam_roll  = 0.0f;
};

/**
 * @brief Abstract interface for input sources.
 *
 * Each concrete implementation provides frames one-by-one
 * via getNextFrame(). Returns false when the source is exhausted
 * or the user requests to quit.
 */
class IInputMode {
public:
    virtual ~IInputMode() = default;

    /**
     * @brief Retrieve the next frame from the input source.
     * @param frame       [out] The captured frame (clone-safe).
     * @param timestamp   [out] The timestamp associated with this frame.
     * @param extra_info [out] Extra input info (position + Euler angles).
     * @return true       Frame was retrieved successfully.
     * @return false      No more frames available (source ended or user quit).
     */
    virtual bool getNextFrame(cv::Mat& frame,
                              std::chrono::steady_clock::time_point& timestamp,
                              ExtraInputInfo& extra_info) = 0;

    /**
     * @brief Human-readable name of this input mode (e.g. "Interactive", "Video").
     */
    virtual std::string getName() const = 0;

    /**
     * @brief Returns the recommended inter-frame delay in seconds
     *        (0 = no artificial delay).
     */
    virtual float getFrameDelay() const = 0;
};

#endif // IINPUTMODE_H