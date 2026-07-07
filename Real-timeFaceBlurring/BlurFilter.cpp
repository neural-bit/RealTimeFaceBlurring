#include "BlurFilter.h"

#include <algorithm>
#include <cstring>

void BlurFilter::apply(uint8_t* rgbData, int width, int height, int linesize, const std::vector<Detection>& detections) const
{
    for (const auto& det : detections)
    {
        int x1 = std::clamp(static_cast<int>(det.x1), 0, width  - 1);
        int y1 = std::clamp(static_cast<int>(det.y1), 0, height - 1);
        int x2 = std::clamp(static_cast<int>(det.x2), 0, width  - 1);
        int y2 = std::clamp(static_cast<int>(det.y2), 0, height - 1);
        if (x2 <= x1 || y2 <= y1) continue;

        if (m_mode == Mode::Pixelate)
            pixelateRegion(rgbData, width, height, linesize, x1, y1, x2, y2);
        else
            boxBlurRegion(rgbData, width, height, linesize, x1, y1, x2, y2);
    }
}

void BlurFilter::pixelateRegion(uint8_t* rgbData, int, int, int linesize, int x1, int y1, int x2, int y2) const
{
    const int blockSize = std::max(2, m_blockSize);

    for (int by = y1; by < y2; by += blockSize)
    {
        const int blockH = std::min(blockSize, y2 - by);
        for (int bx = x1; bx < x2; bx += blockSize)
        {
            const int blockW = std::min(blockSize, x2 - bx);

            // Average the block's RGB values
            uint64_t sumR = 0, sumG = 0, sumB = 0;
            const int pixelCount = blockW * blockH;
            for (int y = 0; y < blockH; ++y)
            {
                uint8_t* row = rgbData + static_cast<size_t>(by + y) * linesize + static_cast<size_t>(bx) * 3;
                for (int x = 0; x < blockW; ++x)
                {
                    sumR += row[x * 3 + 0];
                    sumG += row[x * 3 + 1];
                    sumB += row[x * 3 + 2];
                }
            }
            const uint8_t avgR = static_cast<uint8_t>(sumR / pixelCount);
            const uint8_t avgG = static_cast<uint8_t>(sumG / pixelCount);
            const uint8_t avgB = static_cast<uint8_t>(sumB / pixelCount);

            // Write the flat average color back over the whole block
            for (int y = 0; y < blockH; ++y)
            {
                uint8_t* row = rgbData + static_cast<size_t>(by + y) * linesize + static_cast<size_t>(bx) * 3;
                for (int x = 0; x < blockW; ++x)
                {
                    row[x * 3 + 0] = avgR;
                    row[x * 3 + 1] = avgG;
                    row[x * 3 + 2] = avgB;
                }
            }
        }
    }
}

void BlurFilter::boxBlurRegion(uint8_t* rgbData, int width, int height, int linesize,
                                int x1, int y1, int x2, int y2) const
{
    const int radius = std::max(2, m_blockSize / 4);
    const int boxW = x2 - x1;
    const int boxH = y2 - y1;

    std::vector<uint8_t> tmp(static_cast<size_t>(boxW) * boxH * 3);
    for (int y = 0; y < boxH; ++y)
        std::memcpy(&tmp[static_cast<size_t>(y) * boxW * 3],
                    rgbData + static_cast<size_t>(y1 + y) * linesize + static_cast<size_t>(x1) * 3,
                    static_cast<size_t>(boxW) * 3);

    auto sampleClamped = [&](int x, int y, int c) -> int
    {
        x = std::clamp(x, 0, boxW - 1);
        y = std::clamp(y, 0, boxH - 1);
        return tmp[(static_cast<size_t>(y) * boxW + x) * 3 + c];
    };

    for (int y = 0; y < boxH; ++y)
    {
        uint8_t* outRow = rgbData + static_cast<size_t>(y1 + y) * linesize + static_cast<size_t>(x1) * 3;
        for (int x = 0; x < boxW; ++x)
        {
            for (int c = 0; c < 3; ++c)
            {
                int sum = 0, count = 0;
                for (int dy = -radius; dy <= radius; ++dy)
                    for (int dx = -radius; dx <= radius; ++dx)
                    {
                        sum += sampleClamped(x + dx, y + dy, c);
                        ++count;
                    }
                outRow[x * 3 + c] = static_cast<uint8_t>(sum / count);
            }
        }
    }
    (void)width; (void)height;
}
