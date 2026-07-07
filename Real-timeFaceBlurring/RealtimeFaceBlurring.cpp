#include "RealtimeFaceBlurring.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QPixmap>
#include <QPushButton>
#include <QSpinBox>
#include <QSplitter>
#include <QVBoxLayout>
#include <QMetaObject>
#include <QMediaDevices>
#include <QCameraDevice>
#include <QToolBar>
#include <QFrame>
#include <QSizePolicy>

#include "BlurFilter.h"

QWidget* RealtimeFaceBlurring::labeledWidget(const QString& labelText, QWidget* widget)
{
    auto* wrapper = new QWidget(this);
    auto* layout = new QHBoxLayout(wrapper);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(6);

    auto* label = new QLabel(labelText, wrapper);
    layout->addWidget(label);
    layout->addWidget(widget);

    return wrapper;
}

RealtimeFaceBlurring::RealtimeFaceBlurring(QWidget* parent) : QMainWindow(parent)
{
    ui.setupUi(this);

    setWindowTitle("Real-Time Face Blurring");
    setWindowState(Qt::WindowMaximized);

    auto* central = new QWidget(this);
    auto* rootLayout = new QVBoxLayout(central);

    // Configuration toolbar
    m_configToolBar = addToolBar(tr("Pipeline configuration"));
    m_configToolBar->setObjectName(QStringLiteral("configToolBar"));
    m_configToolBar->setMovable(false);
    m_configToolBar->setFloatable(false);
    m_configToolBar->setIconSize(QSize(18, 18));
    m_configToolBar->setToolButtonStyle(Qt::ToolButtonTextOnly);
    m_configToolBar->setStyleSheet(
        "QToolBar#configToolBar {"
        "  background: qlineargradient(x1:0, y1:0, x2:0, y2:1,"
        "              stop:0 #3a3f4b, stop:1 #2c2f38);"
        "  border: none;"
        "  border-bottom: 1px solid #1c1e24;"
        "  padding: 6px 10px;"
        "  spacing: 4px;"
        "}"
        "QToolBar#configToolBar QLabel {"
        "  color: #cfd3da;"
        "  font-weight: 600;"
        "  font-size: 11px;"
        "  padding-right: 2px;"
        "}"
        "QToolBar#configToolBar QComboBox,"
        "QToolBar#configToolBar QSpinBox,"
        "QToolBar#configToolBar QDoubleSpinBox {"
        "  background: #4a4f5c;"
        "  color: #f0f1f3;"
        "  border: 1px solid #5c6170;"
        "  border-radius: 4px;"
        "  padding: 3px 6px;"
        "  min-height: 20px;"
        "}"
        "QToolBar#configToolBar QComboBox:hover,"
        "QToolBar#configToolBar QSpinBox:hover,"
        "QToolBar#configToolBar QDoubleSpinBox:hover {"
        "  border: 1px solid #7aa2f7;"
        "}"
        "QToolBar#configToolBar QCheckBox {"
        "  color: #f0f1f3;"
        "  font-weight: 500;"
        "  spacing: 6px;"
        "}"
        "QToolBar#configToolBar QToolBar::separator {"
        "  background: #565b68;"
        "  width: 1px;"
        "  margin: 4px 10px;"
        "}"
    );

    cameraComboBox = new QComboBox(this);
    cameraComboBox->setMinimumWidth(160);
    const QList<QCameraDevice> cameras = QMediaDevices::videoInputs();
    for (const QCameraDevice& camera : cameras)
    {
        cameraComboBox->addItem(camera.description(), QVariant::fromValue(camera.id()));
    }
    m_configToolBar->addWidget(labeledWidget(tr("Camera"), cameraComboBox));
    m_configToolBar->addSeparator();

    m_blurModeCombo = new QComboBox(this);
    m_blurModeCombo->addItem(tr("Pixelate (fast)"), static_cast<int>(BlurFilter::Mode::Pixelate));
    m_blurModeCombo->addItem(tr("Box blur"), static_cast<int>(BlurFilter::Mode::BoxBlur));
    m_configToolBar->addWidget(labeledWidget(tr("Blur mode"), m_blurModeCombo));
    m_configToolBar->addSeparator();

    m_blockSizeSpin = new QSpinBox(this);
    m_blockSizeSpin->setRange(2, 64);
    m_blockSizeSpin->setValue(12);
    m_configToolBar->addWidget(labeledWidget(tr("Block size"), m_blockSizeSpin));
    m_configToolBar->addSeparator();

    m_confSpin = new QDoubleSpinBox(this);
    m_confSpin->setRange(0.05, 0.95);
    m_confSpin->setSingleStep(0.05);
    m_confSpin->setValue(0.5);
    m_configToolBar->addWidget(labeledWidget(tr("Confidence"), m_confSpin));
    m_configToolBar->addSeparator();

    m_cudaCheck = new QCheckBox(tr("Use CUDA"), this);
    m_cudaCheck->setToolTip(tr("Use CUDA execution provider (if available)"));
    m_configToolBar->addWidget(m_cudaCheck);

    // Controls 
    auto* controlsLayout = new QGridLayout();
    m_startButton = new QPushButton(tr("Start"), central);
    m_stopButton = new QPushButton(tr("Stop"), central);
    m_stopButton->setEnabled(false);
    m_fpsLabel = new QLabel(tr("FPS: -"), central);
    controlsLayout->addWidget(m_startButton, 0, 0);
    controlsLayout->addWidget(m_stopButton, 0, 1);
    controlsLayout->addWidget(m_fpsLabel, 0, 2);
    rootLayout->addLayout(controlsLayout);

    // Preview
    auto* splitter = new QSplitter(Qt::Vertical, central);
    m_previewLabel = new QLabel(tr("Preview will appear here once the pipeline starts."), splitter);
    m_previewLabel->setAlignment(Qt::AlignCenter);
    m_previewLabel->setMinimumHeight(400);
    m_previewLabel->setStyleSheet(QStringLiteral("background-color:#111; color:#888;"));


    splitter->addWidget(m_previewLabel);
    splitter->setStretchFactor(0, 4);
    splitter->setStretchFactor(1, 1);
    rootLayout->addWidget(splitter, 1);

    setCentralWidget(central);

    connect(m_startButton, &QPushButton::clicked, this, &RealtimeFaceBlurring::onStartClicked);
    connect(m_stopButton, &QPushButton::clicked, this, &RealtimeFaceBlurring::onStopClicked);

}

RealtimeFaceBlurring::~RealtimeFaceBlurring()
{
    if (m_workerThread.isRunning())
    {
        if (m_pipeline)
            QMetaObject::invokeMethod(m_pipeline, "stop", Qt::QueuedConnection);
        m_workerThread.quit();
        m_workerThread.wait(3000);
    }
}


void RealtimeFaceBlurring::onStartClicked()
{
    VideoPipeline::Config cfg;
    cfg.deviceName = cameraComboBox->currentText().toStdString();
    cfg.modelPath = "../models/model.onnx";
    cfg.useCUDA = m_cudaCheck->isChecked();
    cfg.blurMode = static_cast<BlurFilter::Mode>(m_blurModeCombo->currentData().toInt());
    cfg.blurBlockSize = m_blockSizeSpin->value();
    cfg.confThreshold = static_cast<float>(m_confSpin->value());

    m_pipeline = new VideoPipeline();
    m_pipeline->configure(cfg);
    m_pipeline->moveToThread(&m_workerThread);

    connect(&m_workerThread, &QThread::started, m_pipeline, &VideoPipeline::start);

    connect(m_pipeline, &VideoPipeline::previewFrame, this, [this](const QImage& img)
        {
            m_previewLabel->setPixmap(QPixmap::fromImage(img).scaled(m_previewLabel->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
        });


    connect(m_pipeline, &VideoPipeline::fpsUpdated, this, [this](double fps)
        {
            m_fpsLabel->setText(tr("FPS: %1").arg(fps, 0, 'f', 1));
        });

    connect(m_pipeline, &VideoPipeline::finished, this, &RealtimeFaceBlurring::onPipelineFinished);

    m_workerThread.start();
    setRunningState(true);
}

void RealtimeFaceBlurring::onStopClicked()
{
    if (m_pipeline)
        QMetaObject::invokeMethod(m_pipeline, "stop", Qt::DirectConnection);
}

void RealtimeFaceBlurring::onPipelineFinished()
{
    m_workerThread.quit();
    m_workerThread.wait();
    m_pipeline->deleteLater();
    m_pipeline = nullptr;
    setRunningState(false);
}

void RealtimeFaceBlurring::setRunningState(bool running)
{
    m_startButton->setEnabled(!running);
    m_stopButton->setEnabled(running);
}