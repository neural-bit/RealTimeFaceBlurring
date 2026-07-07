#include "RealtimeFaceBlurring.h"
#include <QtWidgets/QApplication>

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    app.setWindowIcon(QIcon(":/RealtimeFaceBlurring/camera.png"));
    RealtimeFaceBlurring window;
    window.show();
    return app.exec();
}
