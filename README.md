# Real-Time Face Blurring

A high-performance C++ desktop application built using **Qt** and **MSVC** for real-time face detection and privacy blurring. The application captures live feeds from connected video inputs via **FFmpeg**, passes frames through an ONNX-based face detection model, applies high-efficiency blurring filters (Pixelate or Box Blur), and outputs the results with low latency.

![Real-time Face Blurring](docs/gui.png)
---

## Features

*   **Live Camera Discovery:** Automatically detects and lists available hardware video inputs.
*   **FFmpeg-Powered Video Acquisition:** Utilizes FFmpeg for robust, low-latency, and high-compatibility frame grabbing across diverse camera feeds.
*   **Real-Time Processing Pipeline:** Executes frame capture, AI inference, and blurring in a dedicated background worker thread to keep the UI fully responsive.
*   **Adjustable Blur Modes:** Choose between ultra-fast **Pixelation** and traditional **Box Blur**.
*   **Granular Tuning:** Dynamically adjust the blurring intensity (`Block size`) and detection sensitivity (`Confidence`).
*   **Hardware Acceleration:** Optional toggle to enable **NVIDIA CUDA** execution for GPU-accelerated inference.
*   **Performance Metrics:** Real-time FPS counter displaying the pipeline's performance.

---

## Prerequisites

Before building the project, ensure you have the following installed on your Windows system:

1.  **IDE / Compiler:** Visual Studio (MSVC) with the "Desktop development with C++" workload.
2.  **Framework:** Qt 6 (or Qt 5) with the `Multimedia` (`QMediaDevices`/`QCameraDevice`) and `Widgets` modules.
3.  **Multimedia Library:** **FFmpeg** (shared development libraries and headers) for video acquisition.
4.  **ONNX Runtime:** Required for running the face detection model (`model.onnx`).
5.  **CUDA Toolkit & cuDNN (Optional):** If you intend to use GPU acceleration with the *Use CUDA* feature.

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.