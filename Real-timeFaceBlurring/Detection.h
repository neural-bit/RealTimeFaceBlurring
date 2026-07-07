#pragma once

struct Detection
{
    float x1 = 0.f;
    float y1 = 0.f;
    float x2 = 0.f;
    float y2 = 0.f;
    float confidence = 0.f;

    int width()  const { return static_cast<int>(x2 - x1); }
    int height() const { return static_cast<int>(y2 - y1); }
};
