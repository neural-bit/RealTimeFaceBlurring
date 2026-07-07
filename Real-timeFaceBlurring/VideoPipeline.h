#pragma once

#include <QObject>
#include <QImage>
#include <QThread>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
#include <libavutil/avutil.h>
}

#include "FaceDetector.h"
#include "BlurFilter.h"

class VideoPipeline : public QObject
{
    Q_OBJECT
public:
    struct Config
    {
        std::string deviceName;
        std::string modelPath;
        bool useCUDA = false;
        BlurFilter::Mode blurMode = BlurFilter::Mode::Pixelate;
        int blurBlockSize = 12;
        float confThreshold = 0.5f;
        float nmsThreshold = 0.45f;
    };

    explicit VideoPipeline(QObject* parent = nullptr);
    ~VideoPipeline() override;

    void configure(const Config& cfg) { m_config = cfg; }

public slots:
    void start();
    void stop();

signals:
    void previewFrame(const QImage& image);
    void logMessage(const QString& message);
    void fpsUpdated(double fps);
    void finished();

private:
    void setupPipeline();
    void teardownPipeline();
    void runLoop();

    Config m_config;
    std::atomic<bool> m_stopRequested{ false };

    // FFmpeg
    AVFormatContext* m_inputCtx = nullptr;
    AVCodecContext* m_decCtx = nullptr;
    int m_videoStreamIndex = -1;

    // Colorspace conversion
    SwsContext* m_swsToRgb = nullptr;
    SwsContext* m_swsToYuv = nullptr;
    std::vector<uint8_t> m_rgbBuffer;
    int m_rgbLinesize = 0;
    int m_width = 0;
    int m_height = 0;

    FaceDetector m_detector;
    std::unique_ptr<BlurFilter> m_blurFilter;
};
