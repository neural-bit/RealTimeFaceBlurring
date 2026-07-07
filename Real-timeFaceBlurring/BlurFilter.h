#pragma once

#include <cstdint>
#include <vector>

#include "Detection.h"


class BlurFilter
{
public:
    enum class Mode
    {
        Pixelate,
        BoxBlur
    };

    explicit BlurFilter(Mode mode = Mode::Pixelate, int pixelBlockSize = 12)
        : m_mode(mode), m_blockSize(pixelBlockSize) {}

    void apply(uint8_t* rgbData, int width, int height, int linesize, const std::vector<Detection>& detections) const;

    void setMode(Mode mode) { m_mode = mode; }
    void setBlockSize(int size) { m_blockSize = size; }

private:
    void pixelateRegion(uint8_t* rgbData, int width, int height, int linesize,
                         int x1, int y1, int x2, int y2) const;
    void boxBlurRegion(uint8_t* rgbData, int width, int height, int linesize,
                        int x1, int y1, int x2, int y2) const;

    Mode m_mode;
    int m_blockSize;
};
