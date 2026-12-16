# 服务端部署、完整测试分析与终期答辩交付材料

本文档整理了**云服务器部署、全场景性能实验（Wi-Fi / 5G / N1–N3 / 跨设备 / Part C 动态划分）以及 6 分钟终期答辩演示**所需的全部核心素材，可直接整合进 Final Report 与答辩 PPT。

---

## 一、部署视图实景配置（Final Report 部署章节素材）

| 节点 | 硬件 / 系统配置 | 部署软件制品与运行参数 |
| :--- | :--- | :--- |
| **移动节点 1（主实验终端）** | Redmi K70 Pro (`Xiaomi 23117RK66C`, Snapdragon 8 Gen 3, arm64-v8a) | `ocrclient-debug.apk`（`cn.scut.ocr`）、ONNX Runtime Mobile (4 CPU threads)、PP-OCRv5 Mobile ONNX 模型 + `ppocrv5_dict.txt`、JNI `detectAndCrop`、OkHttp 4.10.0、P3 动态决策器与 CSV 日志器 |
| **移动节点 2（跨设备对比）** | HONOR ELP-AN00 (arm64-v8a) | 相同 PP-OCRv5 Mobile ONNX 模型与 4 CPU 线程配置 |
| **云服务器节点** | 阿里云 ECS 通用算力型 u1 (`4 vCPU`, `8 GiB RAM`, Ubuntu 22.04 LTS 64-bit, 华南广州地域, 公网 IP `8.138.218.201`) | FastAPI + Uvicorn (`systemd` 常驻 `ocr-server.service`)、ONNX Runtime CPU (`OCR_NUM_THREADS=4`)、与端侧完全一致的 PP-OCRv5 Mobile ONNX 模型、`net_proxy.py` 受控限速代理（8000 直连 / 8001 N1 / 8002 N2 / 8003 N3）、`server_metrics.csv` 日志记录器 |
| **网络链路** | 校园 Wi-Fi (`scut-student` Wi-Fi 6, 5 GHz)、中国电信 5G NR (`MOBILE[NR]`)、以及受控 TCP 限速代理 N1 (20 Mbps / +20 ms)、N2 (5 Mbps / +80 ms)、N3 (1 Mbps / +200 ms) | HTTP/1.1 Multipart (图片与裁剪块上传) + JSON (识别文本、文本框坐标与服务端阶段计时返回) |

---

## 二、Part C 动态计算划分：组件–连接器视图（Final Report 必需）

> 对应作业要求（Project Assignment 第 18 页）：*If Part C is finished, the component-and-connector structure of the system is required.*

```mermaid
flowchart LR
    subgraph Mobile["Android 客户端节点 (cn.scut.ocr)"]
        UI["交互与输入组件\nHomeActivity / ScanActivity"]
        Router["执行控制路由器\nRecognitionRouter"]
        DP["动态划分决策器 (Part C)\nDynamicPartitioner"]
        Local["本地 OCR 执行器 (P0)\nLocalBackend + OcrEngine JNI"]
        Hybrid["混合前端执行器 (P2)\nHybridBackend (detectAndCrop)"]
        CloudC["远程通信客户端 (P1/P2)\nRemoteOcrClient (OkHttp)"]
        Logger["客户端性能测量组件\nMetricsLogger (CSV)"]
    end

    subgraph Cloud["阿里云 ECS 节点 (8.138.218.201)"]
        Proxy["网络限速代理 (实验用)\nnet_proxy.py (8001-8003)"]
        API["REST API 组件\nFastAPI (app.py :8000)"]
        SrvOCR["服务端 OCR 执行器\nOcrEngineServer (ONNX CPU)"]
        SrvLog["服务端性能测量组件\nServerMetricsRecorder"]
    end

    UI -- "本地调用\n(Bitmap + Mode + OcrOptions)" --> Router
    Router -- "决策查询\n(W×H, S, URL)" --> DP
    DP -- "实时探测 HTTP\nGET /health, POST /net/upload" --> CloudC
    Router -- "P0 / 异常回退" --> Local
    Router -- "P1 全云端" --> CloudC
    Router -- "P2 混合前段\n(M1-M3 检裁)" --> Hybrid
    Hybrid -- "文字块 JPEG 列表" --> CloudC
    CloudC -- "HTTP Multipart\nPOST /ocr/full, /ocr/recognize" --> Proxy
    Proxy -- "TCP 转发" --> API
    CloudC -- "直连 HTTP :8000" --> API
    API -- "本地推理调用" --> SrvOCR
    API -- "JSON 响应\n(text + boxes + timings)" --> CloudC
    Router -- "写入端到端与阶段指标" --> Logger
    API -- "写入服务端阶段指标" --> SrvLog
```

**动态划分机制要点（对应代码 `DynamicPartitioner.kt` 与 `Recognition.kt`）**：
1. **决策输入**：Android `ConnectivityManager` 联网状态、实时 `/health` 往返时延 $R$、轻量 64 KB `/net/upload` 上行带宽估计 $B$、图片像素规模与文件大小 $S$、以及基于离线标定拟合的端/云耗时模型。
2. **防抖与缓存**：探测成功结果缓存 15 秒（切换服务器或探测失败立即失效，绝不缓存失败态）；仅当候选模式预计比上次模式快 $\ge 60\text{ ms}$ 且 $\ge 4\%$ 时才切换，避免临界点抖动。
3. **双层容错回退**：决策前断网/健康检查失败直接选 P0；执行中若远端 HTTP 超时或断连，自动捕获并无缝回退至 `LocalBackend`（P0）完成识别。

---

## 三、实验核心结论与 Insights（直接回答 RQ1 / RQ2 / RQ3）

完整数据表见 [cloud_p3_report_tables.md](file:///c:/Users/xqy/Desktop/软件体系架构/experiments/cloud_p3_results/cloud_p3_report_tables.md)，6 张 300-DPI 高清图位于 `experiments/cloud_p3_results/charts/`：

- [fig1_wifi_vs_5g_e2e.png](file:///c:/Users/xqy/Desktop/软件体系架构/experiments/cloud_p3_results/charts/fig1_wifi_vs_5g_e2e.png)：校园 Wi-Fi 与 5G 真实公网下 P0/P1/P2/P3 对比
- [fig2_network_crossover.png](file:///c:/Users/xqy/Desktop/软件体系架构/experiments/cloud_p3_results/charts/fig2_network_crossover.png)：5 档网络下的延迟拐点与 P3 最优包络线
- [fig3_stage_breakdown_I3.png](file:///c:/Users/xqy/Desktop/软件体系架构/experiments/cloud_p3_results/charts/fig3_stage_breakdown_I3.png)：大图 I3 的分阶段耗时堆积分解
- [fig4_upload_bytes_p1_vs_p2.png](file:///c:/Users/xqy/Desktop/软件体系架构/experiments/cloud_p3_results/charts/fig4_upload_bytes_p1_vs_p2.png)：P1 vs P2 上行传输量与减载率对比
- [fig5_p3_dynamic_evaluation.png](file:///c:/Users/xqy/Desktop/软件体系架构/experiments/cloud_p3_results/charts/fig5_p3_dynamic_evaluation.png)：Part C 全场景策略收益对比 + 预测 vs 实测误差图
- [fig6_cross_device_comparison.png](file:///c:/Users/xqy/Desktop/软件体系架构/experiments/cloud_p3_results/charts/fig6_cross_device_comparison.png)：跨终端对比（HONOR ELP-AN00 vs Redmi K70 Pro vs 阿里云 ECS）

### 核心 Insights（供 Final Report 讨论章节直接提炼）

1. **Insight 1 — 计算卸载收益存在明确的“网络×分辨率”拐点（回答 RQ1 & RQ2）**：
   - 在校园 Wi-Fi（RTT ~10–25 ms）和 N1（20 Mbps）下，P1 全云端在所有分辨率上全面领先 P0（加速比 **1.17×–1.36×**）；
   - 当网络退化至 N2（5 Mbps / 80 ms）时，小图 I1（58 KB）依然云端更快（`811 ms < 934 ms`），但中大图 I2/I3 上行传输膨胀，本地 P0 反超；
   - 在 N3（1 Mbps / 200 ms）弱网下，P1 大图 I3 端到端飙升至 **10.1 秒**（其中 73% 为纯网络传输），固定云端成为严重灾难。
2. **Insight 2 — 真实 Wi-Fi vs 5G 并非同等体验（回答 RQ2）**：
   - 在同一台阿里云广州节点下，中国电信 5G 直连的纯网络开销（`231–384 ms`）高于校园 Wi-Fi 6（`105–192 ms`）约 **120–190 ms**，且延迟波动（标准差）更大；这使 P1 在 5G 下相对本地的加速比从 Wi-Fi 的 `1.17×–1.34×` 收敛至 `1.10×–1.17×`，但仍优于本地执行。
3. **Insight 3 — 混合划分（P2）的数据减载价值与“本地检测瓶颈”权衡（回答 RQ1）**：
   - P2 将上传数据量大幅压减 **28.5%（I1）→ 56.0%（I2）→ 66.9%（I3）**；在 N3 弱网大图 I3 上，P2 将端到端延迟从 P1 的 `10,106 ms` 砍至 `5,742 ms`（提速 **43.2%**）。
   - 但由于大图阶段本地文本检测（M2）本身占总计算量的 **70%+**（在 Redmi K70 Pro 上需 ~2.5 s），因此在手机算力较强的旗舰机上，P2 在快网下略慢于 P1，在极弱网下又因仍需上传裁剪块而慢于 P0；**而在端侧算力较弱、网络中等或文本稀疏的大图场景中，P2 才会显现全局最优区间**——这正是软件体系架构中“划分点选择必须兼顾计算占比与中间数据膨胀率”的深刻启示。
4. **Insight 4 — 跨终端硬件算力会直接平移卸载拐点（跨设备发现）**：
   - 对比 HONOR ELP-AN00（I3 本地 `4458 ms`）与 Redmi K70 Pro（I3 本地 `3423 ms`），后者本地推理快约 **23%**；同一套云端服务器在不同手机上的最佳划分边界并不相同，说明动态划分器需要面向具体终端进行轻量离线标定。
5. **Insight 5 — 轻量级离线标定 + 实时探针即可取得近理想动态收益（回答 RQ3）**：
   - 全部 15 组场景（5 档网络 × 3 分辨率，150 次正式测试）中，P3 理论最优命中率达 **98.7%（148/150）**，预测平均绝对百分比误差 **MAPE = 7.99%**（中位误差 **5.98%**）。
   - 全场景平均延迟 **1781.4 ms**，比始终云端降低 **26.3%**、比始终混合降低 **18.3%**、比始终本地降低 **8.5%**，且将最坏延迟从 `10.1 s` 稳稳锁死在 `3.4 s`；服务端不可达时 **9/9 (100%)** 自动回退本地。
   - **误差来源分析**：① 5G 无线信道瞬时抖动使单次 64 KB 探针估计带宽与后续 862 KB 传输存在轻微偏差（导致 5G I3 有 2/10 次保守切向 P0）；② 离线模型仅以像素与字节数拟合，未提前知晓文字框数量，对文字极密集/极稀疏图片存在小幅残差。

---

## 四、6 分钟终期答辩现场演示 Checklist（12 月 23 日，提前彩排 ≥10 次）

### 演前检查（上台前 5 分钟）
- [ ] 确认阿里云 `ocr-server` 在线：手机端展开“服务器与网络设置”点一次 **测试连接并探测网络**，看到 `PP-OCRv5-mobile-onnx` 与绿色正常 RTT。
- [ ] **确认手机关闭 VPN / 梯子**，提前把 `perf_002_1600x1200.jpg` 与 `perf_003_3000x2250.jpg` 放在手机相册最前面（方便一键选取）。
- [ ] 手机投屏到答辩电脑（或用 `scrcpy` 有线投屏最稳，零延迟），确保评委能清楚看到界面与分阶段耗时卡片。
- [ ] **应急预案**：若答辩教室 Wi-Fi 拥堵，立刻切手机 5G；若现场彻底断网，正好顺势演示 P3 离线自动回退 P0！

### 6 分钟演示流程编排
1. **0:00 – 1:00｜项目背景与架构速览（PPT）**
   - 简述 OCR 五阶段管线、P0/P1/P2/P3 四种划分模式、端云统一 PP-OCRv5 与组件–连接器视图。
2. **1:00 – 2:30｜真机演示固定划分对比（P0 vs P1 vs P2）**
   - [ ] 打开 **读图 OCR**，从相册选取 `perf_002_1600x1200.jpg`（或现场拍一页 PPT）。
   - [ ] 先跑 **本地检测 (P0)**：展示红框标注、识别文字、本地耗时（~1.48 s）与 `传输 0 KB`。
   - [ ] 点“调整模式并重新识别”跑 **云端检测 (P1)**：展示阿里云公网加速效果（~1.13 s），指出分阶段明细（网络 ~105 ms + 服务端 ~1024 ms，上传 225.5 KB）。
   - [ ] 切 **混合检测 (P2)**：重点指出 **上传量从 225.5 KB 降至 99.3 KB（减载 56%）**，以及手机检裁 + 云端识别的耗时分工。
3. **2:30 – 4:15｜真机演示 Part C 动态计算划分（P3 高潮环节）**
   - [ ] 展开“服务器与网络设置”，选择 **直连 (8000)**，切 **动态决策 (P3)** 识别：现场向评委展示结果卡片中的 **决策依据行**（实时 RTT、上行带宽、预估 P0/P1/P2 耗时 → 自动选 `P1`）。
   - [ ] 一键切到 **N3 弱网 (8003, 1 Mbps / 200 ms)**，再次用 **动态决策 (P3)** 识别：评委肉眼可见预估 P1 飙升至 >3 s，P3 自动避坑切回 **`P0 本地`**！
   - [ ] 打开手机 **飞行模式（彻底断网）**，再次点 **动态决策 (P3)**：毫秒级判定离线并 **无缝回退本地 (P0)**，证明系统高可用性。
4. **4:15 – 5:30｜核心实验数据与 Insights 汇报（PPT 图表）**
   - 依次展示 `fig1`（Wi-Fi vs 5G）、`fig2`（5 档网络拐点与 P3 包络线）、`fig4`（P2 减载率）、`fig5`（P3 全场景均值最优 + 98.7% 命中率 + 7.99% MAPE）与 `fig6`（跨终端对比）。
5. **5:30 – 6:00｜总结与 Q&A**
   - 一句话收尾：端云统一模型 + 轻量离线标定 + 实时探针与容错回退，在不引入复杂历史状态的前提下实现了近最优的运行时动态计算划分。
