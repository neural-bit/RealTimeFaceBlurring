#pragma once

#include <QtWidgets/QMainWindow>
#include "ui_RealtimeFaceBlurring.h"
#include <QMainWindow>
#include <QThread>
#include <memory>

#include "VideoPipeline.h"

QT_BEGIN_NAMESPACE
class QLineEdit;
class QPushButton;
class QLabel;
class QPlainTextEdit;
class QComboBox;
class QSpinBox;
class QCheckBox;
class QDoubleSpinBox;
class QToolBar;
class QWidget;
QT_END_NAMESPACE


class RealtimeFaceBlurring : public QMainWindow
{
    Q_OBJECT

public:
    RealtimeFaceBlurring(QWidget* parent = nullptr);
    ~RealtimeFaceBlurring();

private slots:
    void onStartClicked();
    void onStopClicked();
    void onPipelineFinished();

private:
    Ui::RealtimeFaceBlurringClass ui;

    void setRunningState(bool running);
    QWidget* labeledWidget(const QString& labelText, QWidget* widget);

    QToolBar* m_configToolBar = nullptr;
    QCheckBox* m_cameraCheck = nullptr;
    QComboBox* m_blurModeCombo = nullptr;
    QSpinBox* m_blockSizeSpin = nullptr;
    QDoubleSpinBox* m_confSpin = nullptr;
    QCheckBox* m_cudaCheck = nullptr;
    QPushButton* m_startButton = nullptr;
    QPushButton* m_stopButton = nullptr;
    QLabel* m_previewLabel = nullptr;
    QLabel* m_fpsLabel = nullptr;
    QComboBox* cameraComboBox;

    QThread m_workerThread;
    VideoPipeline* m_pipeline = nullptr;
};