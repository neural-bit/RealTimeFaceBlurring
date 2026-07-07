#include "FaceDetector.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <Windows.h>
#include <string>
static std::wstring toWide(const std::string& s)
{
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(len, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), len);
    return w;
}
#endif

FaceDetector::FaceDetector()
{
    m_inputBuffer.resize(static_cast<size_t>(3) * kInputSize * kInputSize, 0.0f);
}

FaceDetector::~FaceDetector() = default;

bool FaceDetector::load(const std::string& modelPath, bool useCUDA)
{
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(4);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (useCUDA)
    {
        try
        {
            OrtCUDAProviderOptions cudaOptions{};
            options.AppendExecutionProvider_CUDA(cudaOptions);
        }
        catch (const Ort::Exception& e)
        {
            std::fprintf(stderr, "FaceDetector: CUDA EP unavailable (%s), falling back to CPU\n", e.what());
        }
    }

    try
    {
#ifdef _WIN32
        std::wstring wPath = toWide(modelPath);
        m_session = std::make_unique<Ort::Session>(m_env, wPath.c_str(), options);
#else
        m_session = std::make_unique<Ort::Session>(m_env, modelPath.c_str(), options);
#endif
    }
    catch (const Ort::Exception& e)
    {
        std::fprintf(stderr, "FaceDetector: failed to load model '%s': %s\n", modelPath.c_str(), e.what());
        return false;
    }

    Ort::AllocatorWithDefaultOptions allocator;
    auto inputNameAlloc  = m_session->GetInputNameAllocated(0, allocator);
    auto outputNameAlloc = m_session->GetOutputNameAllocated(0, allocator);
    m_inputName  = inputNameAlloc.get();
    m_outputName = outputNameAlloc.get();

    return true;
}

void FaceDetector::preprocess(const uint8_t* rgbData, int srcWidth, int srcHeight, float& scale, int& padX, int& padY)
{
    scale = std::min(static_cast<float>(kInputSize) / srcWidth,
                      static_cast<float>(kInputSize) / srcHeight);
    const int scaledW = static_cast<int>(srcWidth * scale);
    const int scaledH = static_cast<int>(srcHeight * scale);
    padX = (kInputSize - scaledW) / 2;
    padY = (kInputSize - scaledH) / 2;

    constexpr float kPadValue = 114.0f / 255.0f;
    std::fill(m_inputBuffer.begin(), m_inputBuffer.end(), kPadValue);

    const int planeSize = kInputSize * kInputSize;
    float* rPlane = m_inputBuffer.data();
    float* gPlane = rPlane + planeSize;
    float* bPlane = gPlane + planeSize;

    for (int y = 0; y < scaledH; ++y)
    {
        const int srcY = std::min(srcHeight - 1, static_cast<int>(y / scale));
        const uint8_t* srcRow = rgbData + static_cast<size_t>(srcY) * srcWidth * 3;
        const int dstY = y + padY;
        for (int x = 0; x < scaledW; ++x)
        {
            const int srcX = std::min(srcWidth - 1, static_cast<int>(x / scale));
            const uint8_t* px = srcRow + static_cast<size_t>(srcX) * 3;
            const int dstX = x + padX;
            const int idx = dstY * kInputSize + dstX;

            rPlane[idx] = px[0] / 255.0f;
            gPlane[idx] = px[1] / 255.0f;
            bPlane[idx] = px[2] / 255.0f;
        }
    }
}

std::vector<Detection> FaceDetector::detect(const uint8_t* rgbData, int srcWidth, int srcHeight,
                                             float confThreshold, float nmsThreshold)
{
    float scale;
    int padX, padY;
    preprocess(rgbData, srcWidth, srcHeight, scale, padX, padY);

    const std::array<int64_t, 4> inputShape{ 1, 3, kInputSize, kInputSize };

    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        m_memoryInfo, m_inputBuffer.data(), m_inputBuffer.size(),
        inputShape.data(), inputShape.size());

    const char* inputNames[]  = { m_inputName.c_str() };
    const char* outputNames[] = { m_outputName.c_str() };

    auto outputTensors = m_session->Run(Ort::RunOptions{ nullptr },
                                         inputNames, &inputTensor, 1,
                                         outputNames, 1);

    const float* outData = outputTensors[0].GetTensorData<float>();
    auto outShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();

    auto raw = decodeOutput(outData, outShape, scale, padX, padY, srcWidth, srcHeight, confThreshold);
    return nms(std::move(raw), nmsThreshold);
}

std::vector<Detection> FaceDetector::decodeOutput(const float* output, const std::vector<int64_t>& outShape,
                                                    float scale, int padX, int padY,
                                                    int srcWidth, int srcHeight,
                                                    float confThreshold)
{

    std::vector<Detection> results;
    if (outShape.size() != 3) return results;

    const int64_t channels = outShape[1];
    const int64_t numAnchors = outShape[2];
    if (channels < 5) return results;

    for (int64_t i = 0; i < numAnchors; ++i)
    {
        const float conf = output[4 * numAnchors + i];
        if (conf < confThreshold) continue;

        const float cx = output[0 * numAnchors + i];
        const float cy = output[1 * numAnchors + i];
        const float w  = output[2 * numAnchors + i];
        const float h  = output[3 * numAnchors + i];

        float x1 = (cx - w / 2.0f - padX) / scale;
        float y1 = (cy - h / 2.0f - padY) / scale;
        float x2 = (cx + w / 2.0f - padX) / scale;
        float y2 = (cy + h / 2.0f - padY) / scale;

        x1 = std::clamp(x1, 0.0f, static_cast<float>(srcWidth  - 1));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(srcHeight - 1));
        x2 = std::clamp(x2, 0.0f, static_cast<float>(srcWidth  - 1));
        y2 = std::clamp(y2, 0.0f, static_cast<float>(srcHeight - 1));

        results.push_back(Detection{ x1, y1, x2, y2, conf });
    }
    return results;
}

std::vector<Detection> FaceDetector::nms(std::vector<Detection> boxes, float iouThreshold)
{
    std::sort(boxes.begin(), boxes.end(),
              [](const Detection& a, const Detection& b) { return a.confidence > b.confidence; });

    std::vector<Detection> kept;
    std::vector<bool> suppressed(boxes.size(), false);

    auto iou = [](const Detection& a, const Detection& b) -> float
    {
        const float ix1 = std::max(a.x1, b.x1);
        const float iy1 = std::max(a.y1, b.y1);
        const float ix2 = std::min(a.x2, b.x2);
        const float iy2 = std::min(a.y2, b.y2);
        const float iw = std::max(0.0f, ix2 - ix1);
        const float ih = std::max(0.0f, iy2 - iy1);
        const float interArea = iw * ih;
        const float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
        const float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
        const float unionArea = areaA + areaB - interArea;
        return unionArea > 0.0f ? interArea / unionArea : 0.0f;
    };

    for (size_t i = 0; i < boxes.size(); ++i)
    {
        if (suppressed[i]) continue;
        kept.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j)
        {
            if (suppressed[j]) continue;
            if (iou(boxes[i], boxes[j]) > iouThreshold)
                suppressed[j] = true;
        }
    }
    return kept;
}
