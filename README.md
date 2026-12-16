# Ocr
## Android 客户端（支持 P0 / P1 / P2 / P3 动态计算划分）

在 Android Studio 中打开仓库根目录，选择 `ocrclient` 运行，或直接双击 `build_ocr_apk.bat` 编译 Debug APK（通过虚拟盘符规避中文路径下的 NDK/CMake 编译问题）。生成的 APK 位于 `ocrclient/build/outputs/apk/debug/ocrclient-debug.apk`。

### 已实现功能
- **图片输入**：支持从相册选择图片或调用系统相机拍照。
- **四种计算划分模式**（全部统一使用 **PP-OCRv5 Mobile ONNX** 模型与一致预处理参数）：
  - **本地检测 (P0)**：手机端完成全部预处理、检测、裁剪、方向分类与识别。
  - **云端检测 (P1)**：原图上传至 FastAPI 云服务器（`/ocr/full`），服务端返回文字、文本框坐标与各阶段耗时。
  - **混合检测 (P2)**：手机端通过 JNI `detectAndCrop` 完成检测与文字区域裁剪，仅将裁剪后的文字块上传至云服务器（`/ocr/recognize`）完成识别。
  - **动态决策 (P3)**：结合实时网络探测（`/health` 测 RTT、`/net/upload` 测上行带宽）、图片规模与离线标定模型自动比较 P0/P1/P2 预计耗时并择优执行；支持防抖阈值以及断网/服务不可用时自动回退本地。
- **服务器配置与性能测量**：在识别设置页可展开服务器与网络设置（默认 `http://8.138.218.201:8000`，支持一键切换直连 8000 / 限速代理 N1 8001 / N2 8002 / N3 8003 与实时探测）；结果页展示分阶段耗时、传输字节数及 P3 决策依据，并自动追加记录至 `Android/data/cn.scut.ocr/files/ocr_experiment_log.csv`。

### 核心代码结构
- `ocrclient/src/main/java/cn/scut/ocr/HomeActivity.kt`、`ScanActivity.kt`：交互与输入、参数/服务器配置、结果与性能展示
- `ocrclient/src/main/java/cn/scut/ocr/Recognition.kt`：执行控制路由、`LocalBackend` / `CloudBackend` / `HybridBackend` 及异常回退
- `ocrclient/src/main/java/cn/scut/ocr/DynamicPartitioner.kt`：Part C 动态计算划分决策模块
- `ocrclient/src/main/java/cn/scut/ocr/RemoteOcrClient.kt`、`OcrConfig.kt`：远程通信与服务端点管理
- `ocrclient/src/main/java/cn/scut/ocr/MetricsLogger.kt`：实验指标 CSV 持久化
- `OcrLibrary/`：基于 [RapidOcrAndroidOnnx](https://github.com/RapidAI/RapidOcrAndroidOnnx) 升级为 PP-OCRv5 模型并新增 `detectAndCrop` JNI 接口

使用 JDK 17、Android SDK 33、Android NDK 和 CMake 3.22.1 构建。
