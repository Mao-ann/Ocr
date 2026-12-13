# Ocr
## Android 客户端

在 Android Studio 中打开仓库根目录，选择 `ocrclient` 运行。应用支持从相册选择图片或调用系统相机拍照，确认后可设置识别模式和 RapidOCR 参数。本地模式使用随仓库提供的 ONNX 模型。动态决策当前选择本地后端。云端与混合后端的接入位置为 `ocrclient/src/main/java/cn/scut/ocr/Recognition.kt`。

使用 JDK 17、Android SDK 33、Android NDK 和 CMake 3.22.1 构建。Windows 下运行 `gradlew.bat :ocrclient:assembleDebug`，生成的 APK 位于 `ocrclient/build/outputs/apk/debug/`。

本地 OCR 流水线来自 [RapidOcrAndroidOnnx](https://github.com/RapidAI/RapidOcrAndroidOnnx)，使用 PP-OCRv3 检测与识别模型、文字方向分类模型和 ONNX Runtime。
