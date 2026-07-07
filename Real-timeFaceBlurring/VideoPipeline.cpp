#include "VideoPipeline.h"

#include <QElapsedTimer>
#include <chrono>

extern "C" {
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavdevice/avdevice.h>
}

VideoPipeline::VideoPipeline(QObject* parent) : QObject(parent)
{
    avdevice_register_all();
}

VideoPipeline::~VideoPipeline() { teardownPipeline(); }

void VideoPipeline::setupPipeline()
{
    const AVInputFormat* iformat = nullptr;
    iformat = av_find_input_format("dshow");
    if (!iformat)
    {
        throw std::runtime_error("Failed to use dshow");
    }

    std::string videoDevide = "video=" + m_config.deviceName;
    if (avformat_open_input(&m_inputCtx, videoDevide.c_str(), iformat, nullptr) != 0)
    {
        throw std::runtime_error("Failed to open input source");
    }

    if (avformat_find_stream_info(m_inputCtx, nullptr) < 0)
    {
        throw std::runtime_error("Failed to read stream info");
    }

    m_videoStreamIndex = av_find_best_stream(m_inputCtx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (m_videoStreamIndex < 0)
    {
        throw std::runtime_error("No video stream found");
    }

    AVStream* inStream = m_inputCtx->streams[m_videoStreamIndex];

    const AVCodec* decoder = avcodec_find_decoder(inStream->codecpar->codec_id);
    if (!decoder)
    {
        throw std::runtime_error("No decoder found for input codec");
    }

    m_decCtx = avcodec_alloc_context3(decoder);
    if (!m_decCtx || avcodec_parameters_to_context(m_decCtx, inStream->codecpar) < 0)
    {
        throw std::runtime_error("Failed to init decoder context");
    }

    if (avcodec_open2(m_decCtx, decoder, nullptr) < 0)
    {
        throw std::runtime_error("Failed to open decoder");
    }

    m_width = m_decCtx->width;
    m_height = m_decCtx->height;

    m_rgbLinesize = m_width * 3;
    m_rgbBuffer.resize(static_cast<size_t>(m_rgbLinesize) * m_height);

    if (!m_detector.load(m_config.modelPath, m_config.useCUDA))
    {
        throw std::runtime_error("Failed to load ONNX Runtime model");
    }

    m_blurFilter = std::make_unique<BlurFilter>(m_config.blurMode, m_config.blurBlockSize);

    AVRational frameRate = inStream->avg_frame_rate;
    if (frameRate.num <= 0 || frameRate.den <= 0)
        frameRate = AVRational{ 25, 1 };

}

void VideoPipeline::teardownPipeline()
{
    if (m_swsToRgb) 
    { 
        sws_freeContext(m_swsToRgb); 
        m_swsToRgb = nullptr; 
    }

    if (m_swsToYuv)
    {
        sws_freeContext(m_swsToYuv);
        m_swsToYuv = nullptr;
    }

    if (m_decCtx) avcodec_free_context(&m_decCtx);

    if (m_inputCtx) avformat_close_input(&m_inputCtx);

    m_videoStreamIndex = -1;

}

void VideoPipeline::start()
{
    m_stopRequested = false;
    setupPipeline();
    runLoop();
    teardownPipeline();
    emit finished();
}

void VideoPipeline::stop()
{
    m_stopRequested = true;
}

void VideoPipeline::runLoop()
{
    AVPacket* inPkt = av_packet_alloc();
    AVPacket* outPkt = av_packet_alloc();
    AVFrame* decFrame = av_frame_alloc();


    QElapsedTimer fpsTimer;
    fpsTimer.start();
    int framesSinceReport = 0;
    int64_t pts = 0;

    while (!m_stopRequested.load(std::memory_order_relaxed))
    {
        if (av_read_frame(m_inputCtx, inPkt) < 0) break; 

        if (inPkt->stream_index != m_videoStreamIndex)
        {
            av_packet_unref(inPkt);
            continue;
        }

        if (avcodec_send_packet(m_decCtx, inPkt) < 0)
        {
            throw std::runtime_error("Decoder rejected packet");
            av_packet_unref(inPkt);
            break;
        }
        av_packet_unref(inPkt);

        while (avcodec_receive_frame(m_decCtx, decFrame) == 0)
        {
            AVPixelFormat srcFmt = static_cast<AVPixelFormat>(decFrame->format);
            if (srcFmt == AV_PIX_FMT_YUVJ420P) 
            { 
                srcFmt = AV_PIX_FMT_YUV420P; 
                decFrame->color_range = AVCOL_RANGE_JPEG; 
            }
            else if (srcFmt == AV_PIX_FMT_YUVJ422P) 
            { 
                srcFmt = AV_PIX_FMT_YUV422P; 
                decFrame->color_range = AVCOL_RANGE_JPEG; 
            }
            else if (srcFmt == AV_PIX_FMT_YUVJ444P) 
            { 
                srcFmt = AV_PIX_FMT_YUV444P; 
                decFrame->color_range = AVCOL_RANGE_JPEG; 
            }

            // source pix fmt -> RGB24
            if (!m_swsToRgb)
            {
                m_swsToRgb = sws_getContext(m_width, m_height, srcFmt,
                    m_width, m_height, AV_PIX_FMT_RGB24,
                    SWS_BILINEAR, nullptr, nullptr, nullptr);
            }
            uint8_t* rgb = m_rgbBuffer.data();
            uint8_t* rgbPlanes[1] = { rgb };
            int      rgbLinesize[1] = { m_rgbLinesize };
            sws_scale(m_swsToRgb, decFrame->data, decFrame->linesize, 0, m_height, rgbPlanes, rgbLinesize);

            // ONNX Runtime face detection directly over the RGB buffer
            auto detections = m_detector.detect(rgb, m_width, m_height,
                m_config.confThreshold, m_config.nmsThreshold);

            // In-place blur strictly within each bounding box
            m_blurFilter->apply(rgb, m_width, m_height, m_rgbLinesize, detections);


            // Live preview
            QImage preview(rgb, m_width, m_height, m_rgbLinesize, QImage::Format_RGB888);
            emit previewFrame(preview.copy());

            ++framesSinceReport;
            if (fpsTimer.elapsed() >= 1000)
            {
                emit fpsUpdated(1000.0 * framesSinceReport / fpsTimer.elapsed());
                framesSinceReport = 0;
                fpsTimer.restart();
            }

            av_frame_unref(decFrame);
        }
    }

    av_frame_free(&decFrame);
    av_packet_free(&outPkt);
    av_packet_free(&inPkt);
}