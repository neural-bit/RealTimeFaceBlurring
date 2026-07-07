#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "Detection.h"


class FaceDetector
{
public:
    FaceDetector();
    ~FaceDetector();

    bool load(const std::string& modelPath, bool useCUDA = false);

    std::vector<Detection> detect(const uint8_t* rgbData, int srcWidth, int srcHeight,
                                   float confThreshold = 0.5f, float nmsThreshold = 0.45f);

    static constexpr int kInputSize = 640;

private:
    void preprocess(const uint8_t* rgbData, int srcWidth, int srcHeight,
                     float& scale, int& padX, int& padY);

    std::vector<Detection> decodeOutput(const float* output, const std::vector<int64_t>& outShape,
                                         float scale, int padX, int padY,
                                         int srcWidth, int srcHeight,
                                         float confThreshold);

    static std::vector<Detection> nms(std::vector<Detection> boxes, float iouThreshold);

    Ort::Env m_env{ ORT_LOGGING_LEVEL_WARNING, "FaceDetector" };
    std::unique_ptr<Ort::Session> m_session;
    Ort::MemoryInfo m_memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::string m_inputName;
    std::string m_outputName;

    std::vector<float> m_inputBuffer;
};
