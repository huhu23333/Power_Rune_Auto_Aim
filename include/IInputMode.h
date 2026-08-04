#ifndef IINPUTMODE_H
#define IINPUTMODE_H

#include <opencv2/opencv.hpp>
#include <chrono>
#include <string>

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
     * @param frame      [out] The captured frame (clone-safe).
     * @param timestamp  [out] The timestamp associated with this frame.
     * @return true      Frame was retrieved successfully.
     * @return false     No more frames available (source ended or user quit).
     */
    virtual bool getNextFrame(cv::Mat& frame,
                              std::chrono::steady_clock::time_point& timestamp) = 0;

    /**
     * @brief Human-readable name of this input mode (e.g. "Interactive", "Video").
     */
    virtual std::string getName() const = 0;

    /**
     * @brief Returns the recommended waitKey delay in milliseconds
     *        between frames (0 = wait indefinitely).
     */
    virtual int getWaitKeyDelay() const = 0;
};

#endif // IINPUTMODE_H