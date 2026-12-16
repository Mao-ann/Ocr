from __future__ import annotations

import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Configure Chinese font on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
CLOUD_CSV = ROOT / "experiments" / "ocr_cloud_benchmark.csv"
HONOR_SUMMARY_CSV = ROOT / "experiments" / "dataset_results" / "performance_summary.csv"
OUT_DIR = ROOT / "experiments" / "cloud_p3_results"
CHART_DIR = OUT_DIR / "charts"

PROFILE_ORDER = ["Local", "WiFi_Direct", "5G_Direct", "N1", "N2", "N3", "Unreachable"]
PROFILE_LABELS = {
    "Local": "本地 (Local)",
    "WiFi_Direct": "校园 Wi-Fi\n(直连云端)",
    "5G_Direct": "5G 蜂窝\n(直连云端)",
    "N1": "N1\n(20M/20ms)",
    "N2": "N2\n(5M/80ms)",
    "N3": "N3\n(1M/200ms)",
    "Unreachable": "服务不可达",
}
PROFILE_SHORT = {
    "WiFi_Direct": "Wi-Fi直连",
    "5G_Direct": "5G直连",
    "N1": "N1(20M)",
    "N2": "N2(5M)",
    "N3": "N3(1M)",
    "Unreachable": "服务不可达",
    "Local": "Local",
}
IMG_LABELS = {
    "I1": "I1 (720×540, 58KB)",
    "I2": "I2 (1600×1200, 225KB)",
    "I3": "I3 (3000×2250, 862KB)",
}
MODE_COLORS = {
    "P0": "#4C78A8",
    "P1": "#F58518",
    "P2": "#54A24B",
    "P3": "#E45756",
}


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def load_formal_rows(csv_path: Path) -> List[dict]:
    with csv_path.open("r", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("data_type") == "formal"]


def summarize_groups(rows: List[dict]) -> Dict[Tuple[str, str, str], dict]:
    grouped: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["network_profile"], r["requested_mode"], r["image_id"])].append(r)

    stats: Dict[Tuple[str, str, str], dict] = {}
    for key, rs in grouped.items():
        e2e = [float(r["end_to_end_ms"]) for r in rs]
        mob = [float(r["mobile_compute_ms"]) for r in rs]
        enc = [float(r["mobile_encode_ms"]) for r in rs]
        net = [float(r["network_ms"]) for r in rs]
        srv = [float(r["server_total_ms"]) for r in rs]
        up_kb = [float(r["upload_bytes"]) / 1024.0 for r in rs]
        dn_kb = [float(r["download_bytes"]) / 1024.0 for r in rs]
        eff_counts = Counter(r["effective_mode"] for r in rs)
        rtt_vals = [float(r["probe_rtt_ms"]) for r in rs if r.get("probe_rtt_ms")]
        bw_vals = [float(r["probe_bw_mbps"]) for r in rs if r.get("probe_bw_mbps")]

        mean_e2e = statistics.mean(e2e)
        other_ms = max(0.0, mean_e2e - statistics.mean(mob) - statistics.mean(enc) - statistics.mean(net) - statistics.mean(srv))

        stats[key] = {
            "profile": key[0],
            "req_mode": key[1],
            "image_id": key[2],
            "n": len(rs),
            "box_count": int(round(statistics.mean(float(r["box_count"]) for r in rs))),
            "mean": mean_e2e,
            "std": statistics.stdev(e2e) if len(e2e) > 1 else 0.0,
            "median": statistics.median(e2e),
            "p95": percentile(e2e, 95),
            "mobile_ms": statistics.mean(mob),
            "encode_ms": statistics.mean(enc),
            "network_ms": statistics.mean(net),
            "server_ms": statistics.mean(srv),
            "other_ms": other_ms,
            "upload_kb": statistics.mean(up_kb),
            "download_kb": statistics.mean(dn_kb),
            "eff_dist": "/".join(f"{k}:{v}" for k, v in eff_counts.most_common()),
            "top_eff": eff_counts.most_common(1)[0][0],
            "probe_rtt_ms": statistics.mean(rtt_vals) if rtt_vals else 0.0,
            "probe_bw_mbps": statistics.mean(bw_vals) if bw_vals else 0.0,
        }
    return stats


def write_summary_files(stats: Dict[Tuple[str, str, str], dict], rows: List[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    # 1. CSV summary
    csv_out = OUT_DIR / "cloud_p3_summary.csv"
    fields = [
        "profile", "req_mode", "eff_dist", "image_id", "n", "box_count",
        "mean", "std", "median", "p95", "mobile_ms", "encode_ms",
        "network_ms", "server_ms", "upload_kb", "download_kb",
        "probe_rtt_ms", "probe_bw_mbps", "speedup_vs_p0",
    ]
    p0_means = {img: stats[("Local", "P0", img)]["mean"] for img in ("I1", "I2", "I3") if ("Local", "P0", img) in stats}

    ordered_keys = sorted(
        stats.keys(),
        key=lambda k: (PROFILE_ORDER.index(k[0]) if k[0] in PROFILE_ORDER else 99, k[2], k[1]),
    )
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for k in ordered_keys:
            d = dict(stats[k])
            p0 = p0_means.get(d["image_id"], d["mean"])
            d["speedup_vs_p0"] = round(p0 / d["mean"], 3) if d["mean"] > 0 else 0.0
            row = {fn: (round(d[fn], 2) if isinstance(d[fn], float) else d[fn]) for fn in fields}
            writer.writerow(row)

    # 2. Evaluate P3 Oracle Hit Rate & Prediction Error across active network profiles
    active_profiles = [p for p in ["WiFi_Direct", "5G_Direct", "N1", "N2", "N3"] if any(k[0] == p for k in stats)]
    oracle_total = 0
    oracle_hits = 0
    p3_means, p0_all, p1_all, p2_all = [], [], [], []
    comparison_lines = []

    for prof in active_profiles:
        for img in ["I1", "I2", "I3"]:
            if ("Local", "P0", img) not in stats or (prof, "P3", img) not in stats:
                continue
            m0 = stats[("Local", "P0", img)]["mean"]
            m1 = stats[(prof, "P1", img)]["mean"]
            m2 = stats[(prof, "P2", img)]["mean"]
            m3 = stats[(prof, "P3", img)]["mean"]
            eff = stats[(prof, "P3", img)]["top_eff"]
            eff_dist = stats[(prof, "P3", img)]["eff_dist"]
            best_mode, best_val = min([("P0", m0), ("P1", m1), ("P2", m2)], key=lambda x: x[1])
            hit = eff == best_mode
            # Count per-run hits
            run_rs = [r for r in rows if r["network_profile"] == prof and r["requested_mode"] == "P3" and r["image_id"] == img]
            for r in run_rs:
                oracle_total += 1
                if r["effective_mode"] == best_mode:
                    oracle_hits += 1
            p0_all.append(m0)
            p1_all.append(m1)
            p2_all.append(m2)
            p3_means.append(m3)
            comparison_lines.append(
                f"| {PROFILE_SHORT.get(prof, prof)} | {img} | {m0:.1f} | {m1:.1f} | {m2:.1f} | **{m3:.1f}** | `{eff_dist}` | {best_mode} ({'命中' if hit else '次优'}) |"
            )

    # Prediction error on P3 runs with valid estimates
    abs_pct_errs = []
    for r in rows:
        if r["requested_mode"] != "P3" or r["network_profile"] == "Unreachable":
            continue
        eff = r["effective_mode"]
        est_col = {"P0": "est_local_ms", "P1": "est_cloud_ms", "P2": "est_hybrid_ms"}.get(eff)
        if est_col and r.get(est_col):
            est_val = float(r[est_col])
            act_val = float(r["end_to_end_ms"])
            if act_val > 0:
                abs_pct_errs.append(abs(est_val - act_val) / act_val * 100.0)

    mape = statistics.mean(abs_pct_errs) if abs_pct_errs else 0.0
    med_ape = statistics.median(abs_pct_errs) if abs_pct_errs else 0.0

    # 3. Markdown report summary
    md_out = OUT_DIR / "cloud_p3_report_tables.md"
    lines = [
        "# 阿里云真实部署实验与动态计算划分（P3）数据分析汇总",
        "",
        "## 1. 实验环境配置",
        "",
        "| 项目 | 配置详情 |",
        "| :--- | :--- |",
        "| 移动终端 | Redmi K70 Pro (`Xiaomi 23117RK66C`, Snapdragon 8 Gen 3, arm64-v8a, 4 推理线程) |",
        "| 对比移动终端（历史基线） | HONOR ELP-AN00 (arm64-v8a, 4 推理线程) |",
        "| 云端服务器 | 阿里云 ECS 通用算力型 u1 (`4 vCPU`, `8 GiB RAM`, Ubuntu 22.04, 华南广州, `8.138.218.201`, `OCR_NUM_THREADS=4`) |",
        "| OCR 模型与参数 | 端云统一 PP-OCRv5 Mobile ONNX (`det/rec/cls` + `ppocrv5_dict.txt`, `max_side_len=0`, `padding=50`, `do_angle=true`, `JPEG Q=90`) |",
        "| 网络场景 | 真实校园 Wi-Fi (`scut-student` Wi-Fi 6)、真实中国电信 5G NR、以及服务端受控限速代理 N1 (20M/20ms)、N2 (5M/80ms)、N3 (1M/200ms) 与服务端不可达回退 |",
        "| 重复规则 | 每组条件 2 次预热 + 10 次正式测试（统计均值、标准差、中位数与 P95） |",
        "",
        "## 2. 全场景端到端延迟与 P3 动态决策对比表",
        "",
        "| 网络场景 | 图片 | P0 本地 (ms) | P1 云端 (ms) | P2 混合 (ms) | **P3 动态 (ms)** | P3 实际选择分布 | 理论最优 |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        *comparison_lines,
        "",
        "### P3 动态划分核心指标汇总",
        "",
        f"- **全场景理论最优命中率**：`{oracle_hits}/{oracle_total}`（**{oracle_hits / max(1, oracle_total) * 100:.1f}%**）",
        f"- **全场景平均端到端延迟对比**：",
        f"  - 始终本地 (Always P0)：`{statistics.mean(p0_all):.1f} ms`（最坏 `{max(p0_all):.1f} ms`）",
        f"  - 始终云端 (Always P1)：`{statistics.mean(p1_all):.1f} ms`（最坏 `{max(p1_all):.1f} ms`）",
        f"  - 始终混合 (Always P2)：`{statistics.mean(p2_all):.1f} ms`（最坏 `{max(p2_all):.1f} ms`）",
        f"  - **动态划分 (P3 Auto)**：**`{statistics.mean(p3_means):.1f} ms`**（最坏 `{max(p3_means):.1f} ms`），相比始终云端降低 **{(1 - statistics.mean(p3_means)/statistics.mean(p1_all))*100:.1f}%**，相比始终混合降低 **{(1 - statistics.mean(p3_means)/statistics.mean(p2_all))*100:.1f}%**，相比始终本地降低 **{(1 - statistics.mean(p3_means)/statistics.mean(p0_all))*100:.1f}%**。",
        f"- **离线耗时模型预测误差**：平均绝对百分比误差 (MAPE) = **{mape:.2f}%**，中位误差 = **{med_ape:.2f}%**。",
        "",
        "## 3. 详细分阶段耗时与数据传输汇总表",
        "",
        "| 网络档位 | 请求模式 | 实际路径 | 图片 | N | 端到端均值 (ms) | 标准差 | P95 (ms) | 手机计算 (ms) | 纯网络 (ms) | 服务端 (ms) | 上传量 (KB) | 相对 P0 加速比 |",
        "| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ordered_keys:
        d = stats[k]
        p0 = p0_means.get(d["image_id"], d["mean"])
        sp = p0 / d["mean"] if d["mean"] > 0 else 0.0
        lines.append(
            f"| {PROFILE_SHORT.get(d['profile'], d['profile'])} | {d['req_mode']} | `{d['eff_dist']}` | {d['image_id']} | {d['n']} | "
            f"**{d['mean']:.1f}** | {d['std']:.1f} | {d['p95']:.1f} | {d['mobile_ms']:.1f} | "
            f"{d['network_ms']:.1f} | {d['server_ms']:.1f} | {d['upload_kb']:.1f} | {sp:.2f}× |"
        )

    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_fig1_wifi_vs_5g(stats: Dict[Tuple[str, str, str], dict]) -> None:
    profiles = [p for p in ["WiFi_Direct", "5G_Direct"] if any(k[0] == p for k in stats)]
    fig, axes = plt.subplots(1, len(profiles), figsize=(6.2 * len(profiles), 4.8), sharey=True)
    if len(profiles) == 1:
        axes = [axes]
    imgs = ["I1", "I2", "I3"]
    modes = ["P0", "P1", "P2", "P3"]
    x = np.arange(len(imgs))
    w = 0.19

    for ax, prof in zip(axes, profiles):
        for i, mode in enumerate(modes):
            means, stds = [], []
            for img in imgs:
                key = ("Local", "P0", img) if mode == "P0" else (prof, mode, img)
                means.append(stats[key]["mean"])
                stds.append(stats[key]["std"])
            bars = ax.bar(
                x + (i - 1.5) * w, means, width=w, yerr=stds, capsize=3,
                label=f"{mode} ({ {'P0':'本地','P1':'云端','P2':'混合','P3':'动态'}[mode] })",
                color=MODE_COLORS[mode], alpha=0.92, edgecolor="white"
            )
            for b, v, s in zip(bars, means, stds):
                ax.text(b.get_x() + b.get_width() / 2, v + s + 55, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["I1\n720×540", "I2\n1600×1200", "I3\n3000×2250"], fontsize=9.5)
        ax.set_title(f"真实公网：{PROFILE_SHORT[prof]}", fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(0, 4300)

    axes[0].set_ylabel("端到端延迟 (ms)", fontsize=11)
    axes[0].legend(loc="upper left", frameon=True, fontsize=9)
    fig.suptitle("真实阿里云部署：校园 Wi-Fi 与 5G 下各划分模式性能对比 (N=10)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHART_DIR / "fig1_wifi_vs_5g_e2e.png", dpi=300)
    plt.close(fig)


def plot_fig2_network_crossover(stats: Dict[Tuple[str, str, str], dict]) -> None:
    profiles = [p for p in ["WiFi_Direct", "5G_Direct", "N1", "N2", "N3"] if any(k[0] == p for k in stats)]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    x = np.arange(len(profiles))
    xlabels = [PROFILE_LABELS[p] for p in profiles]

    for ax, img in zip(axes, ["I1", "I2", "I3"]):
        p0_val = stats[("Local", "P0", img)]["mean"]
        ax.axhline(p0_val, color=MODE_COLORS["P0"], linestyle="--", linewidth=2.0, label="P0 本地基线")

        for mode, marker, ls, lw in [("P1", "o", "-", 2.0), ("P2", "s", "-.", 2.0), ("P3", "D", "-", 2.6)]:
            ys = [stats[(p, mode, img)]["mean"] for p in profiles]
            ax.plot(x, ys, marker=marker, linestyle=ls, linewidth=lw, markersize=6,
                    color=MODE_COLORS[mode], label=f"{mode} ({ {'P1':'云端','P2':'混合','P3':'动态'}[mode] })")
            for xi, yi in zip(x, ys):
                if mode == "P3":
                    ax.annotate(f"{yi:.0f}", (xi, yi), textcoords="offset points", xytext=(0, -14),
                                ha="center", fontsize=8, fontweight="bold", color=MODE_COLORS["P3"])

        ax.set_title(IMG_LABELS[img], fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.5)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin - (ymax - ymin) * 0.12, ymax * 1.04)
        ax.grid(True, linestyle="--", alpha=0.4)
        if img == "I1":
            ax.set_ylabel("端到端延迟 (ms)", fontsize=11)
            ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("不同网络条件下 P0 / P1 / P2 / P3 延迟演变与动态择优包络线", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHART_DIR / "fig2_network_crossover.png", dpi=300)
    plt.close(fig)


def plot_fig3_stage_breakdown(stats: Dict[Tuple[str, str, str], dict]) -> None:
    # Show I3 (3000x2250) breakdown across Local P0 and WiFi / 5G / N2 / N3 for P1 & P2
    items = [("Local", "P0", "P0\n本地")]
    for p in ["WiFi_Direct", "5G_Direct", "N2", "N3"]:
        if (p, "P1", "I3") in stats:
            short = PROFILE_SHORT[p]
            items.append((p, "P1", f"P1\n{short}"))
            items.append((p, "P2", f"P2\n{short}"))

    labels = [it[2] for it in items]
    mob = np.array([stats[(it[0], it[1], "I3")]["mobile_ms"] for it in items])
    enc = np.array([stats[(it[0], it[1], "I3")]["encode_ms"] for it in items])
    net = np.array([stats[(it[0], it[1], "I3")]["network_ms"] for it in items])
    srv = np.array([stats[(it[0], it[1], "I3")]["server_ms"] for it in items])
    oth = np.array([stats[(it[0], it[1], "I3")]["other_ms"] for it in items])

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    x = np.arange(len(items))
    w = 0.58
    ax.bar(x, mob, w, label="手机计算 (检测/裁剪/识别)", color="#4C78A8")
    ax.bar(x, enc, w, bottom=mob, label="手机图片编码", color="#72B7B2")
    ax.bar(x, net, w, bottom=mob + enc, label="纯网络传输 (上传+RTT+下载)", color="#E45756")
    ax.bar(x, srv, w, bottom=mob + enc + net, label="云服务器推理", color="#F58518")
    ax.bar(x, oth, w, bottom=mob + enc + net + srv, label="其他调度开销", color="#BAB0AC")

    totals = mob + enc + net + srv + oth
    for xi, tot in zip(x, totals):
        ax.text(xi, tot + 120, f"{tot:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("耗时 (ms)", fontsize=11)
    ax.set_title("大图 I3 (3000×2250, 30 框) 在各划分模式与网络下的阶段耗时分解", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(CHART_DIR / "fig3_stage_breakdown_I3.png", dpi=300)
    plt.close(fig)


def plot_fig4_upload_bytes(stats: Dict[Tuple[str, str, str], dict]) -> None:
    imgs = ["I1", "I2", "I3"]
    p1_kb = [stats[("WiFi_Direct", "P1", i)]["upload_kb"] for i in imgs]
    p2_kb = [stats[("WiFi_Direct", "P2", i)]["upload_kb"] for i in imgs]
    red = [(1.0 - b / a) * 100.0 for a, b in zip(p1_kb, p2_kb)]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(imgs))
    w = 0.32
    b1 = ax.bar(x - w / 2, p1_kb, w, label="P1 全云端（上传原图）", color=MODE_COLORS["P1"])
    b2 = ax.bar(x + w / 2, p2_kb, w, label="P2 混合模式（仅上传文字裁剪块）", color=MODE_COLORS["P2"])

    for bar, v in zip(b1, p1_kb):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 15, f"{v:.1f} KB", ha="center", va="bottom", fontsize=9)
    for bar, v, r in zip(b2, p2_kb, red):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 15, f"{v:.1f} KB\n(-{r:.1f}%)", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color="#2E7D32")

    ax.set_xticks(x)
    ax.set_xticklabels(["I1\n(720×540)", "I2\n(1600×1200)", "I3\n(3000×2250)"], fontsize=10)
    ax.set_ylabel("上行传输数据量 (KB)", fontsize=11)
    ax.set_title("P1 全云端 vs P2 混合模式上行传输量与减载率对比", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(p1_kb) * 1.18)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(CHART_DIR / "fig4_upload_bytes_p1_vs_p2.png", dpi=300)
    plt.close(fig)


def plot_fig5_p3_overall_and_prediction(stats: Dict[Tuple[str, str, str], dict], rows: List[dict]) -> None:
    active_profiles = [p for p in ["WiFi_Direct", "5G_Direct", "N1", "N2", "N3"] if any(k[0] == p for k in stats)]
    p0_v, p1_v, p2_v, p3_v = [], [], [], []
    for p in active_profiles:
        for img in ["I1", "I2", "I3"]:
            p0_v.append(stats[("Local", "P0", img)]["mean"])
            p1_v.append(stats[(p, "P1", img)]["mean"])
            p2_v.append(stats[(p, "P2", img)]["mean"])
            p3_v.append(stats[(p, "P3", img)]["mean"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Left: Strategy comparison (Mean & Worst-case)
    names = ["始终本地\n(Always P0)", "始终云端\n(Always P1)", "始终混合\n(Always P2)", "动态划分\n(P3 Auto)"]
    means = [statistics.mean(p0_v), statistics.mean(p1_v), statistics.mean(p2_v), statistics.mean(p3_v)]
    worsts = [max(p0_v), max(p1_v), max(p2_v), max(p3_v)]
    x = np.arange(len(names))
    w = 0.35
    b1 = ax1.bar(x - w / 2, means, w, label="全场景平均延迟", color=["#4C78A8", "#F58518", "#54A24B", "#E45756"], alpha=0.92)
    b2 = ax1.bar(x + w / 2, worsts, w, label="全场景最坏延迟", color=["#9ECAE9", "#FFBF79", "#88D27A", "#FF9D9A"], edgecolor="#444444", linewidth=0.7)
    for b, v in zip(b1, means):
        ax1.text(b.get_x() + b.get_width() / 2, v + 120, f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for b, v in zip(b2, worsts):
        ax1.text(b.get_x() + b.get_width() / 2, v + 120, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9.5)
    ax1.set_ylabel("端到端延迟 (ms)", fontsize=11)
    ax1.set_title(f"全场景策略收益对比 ({len(active_profiles)} 档网络 × 3 分辨率)", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, max(worsts) * 1.15)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Right: P3 Predicted vs Actual scatter
    est_x, act_y, col_c = [], [], []
    for r in rows:
        if r["requested_mode"] != "P3" or r["network_profile"] == "Unreachable":
            continue
        eff = r["effective_mode"]
        col = {"P0": "est_local_ms", "P1": "est_cloud_ms", "P2": "est_hybrid_ms"}.get(eff)
        if col and r.get(col):
            est_x.append(float(r[col]))
            act_y.append(float(r["end_to_end_ms"]))
            col_c.append(MODE_COLORS[eff])

    lim = max(est_x + act_y) * 1.08
    ax2.plot([0, lim], [0, lim], "k--", alpha=0.5, label="理想预测线 (y = x)")
    for mode in ["P0", "P1", "P2"]:
        xs = [e for e, c in zip(est_x, col_c) if c == MODE_COLORS[mode]]
        ys = [a for a, c in zip(act_y, col_c) if c == MODE_COLORS[mode]]
        if xs:
            ax2.scatter(xs, ys, color=MODE_COLORS[mode], alpha=0.72, s=36, label=f"P3 选中 {mode} (n={len(xs)})")
    mape = statistics.mean(abs(e - a) / a * 100.0 for e, a in zip(est_x, act_y))
    ax2.text(0.05, 0.85, f"MAPE = {mape:.2f}%", transform=ax2.transAxes,
             fontsize=10.5, fontweight="bold", bbox=dict(boxstyle="round", facecolor="#F6F8F5", edgecolor="#176555"))
    ax2.set_xlabel("离线标定模型预测耗时 (ms)", fontsize=10.5)
    ax2.set_ylabel("真机实测端到端耗时 (ms)", fontsize=10.5)
    ax2.set_title("P3 动态决策模型：预测耗时 vs 实测耗时", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(0, lim)
    ax2.set_ylim(0, lim)
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(CHART_DIR / "fig5_p3_dynamic_evaluation.png", dpi=300)
    plt.close(fig)


def plot_fig6_cross_device(stats: Dict[Tuple[str, str, str], dict]) -> None:
    if not HONOR_SUMMARY_CSV.exists():
        return
    honor_p0 = {}
    with HONOR_SUMMARY_CSV.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("mode") == "P0":
                img_name = r.get("image_id", "")
                if "perf_001" in img_name:
                    honor_p0["I1"] = float(r["e2e_mean_ms"])
                elif "perf_002" in img_name:
                    honor_p0["I2"] = float(r["e2e_mean_ms"])
                elif "perf_003" in img_name:
                    honor_p0["I3"] = float(r["e2e_mean_ms"])
    if len(honor_p0) < 3:
        return

    imgs = ["I1", "I2", "I3"]
    h_vals = [honor_p0[i] for i in imgs]
    r_vals = [stats[("Local", "P0", i)]["mean"] for i in imgs]
    c_vals = [stats[("WiFi_Direct", "P1", i)]["mean"] for i in imgs]

    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    x = np.arange(len(imgs))
    w = 0.25
    b1 = ax.bar(x - w, h_vals, w, label="HONOR ELP-AN00 (P0 本地)", color="#7A9CC6")
    b2 = ax.bar(x, r_vals, w, label="Redmi K70 Pro (P0 本地)", color="#2B5B84")
    b3 = ax.bar(x + w, c_vals, w, label="阿里云 4 vCPU ECS (P1 Wi-Fi直连)", color=MODE_COLORS["P1"])
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 60, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(["I1 (720×540)", "I2 (1600×1200)", "I3 (3000×2250)"], fontsize=10)
    ax.set_ylabel("端到端延迟 (ms)", fontsize=11)
    ax.set_title("跨终端算力对比：不同手机本地执行 (P0) vs 云端卸载 (P1)", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(h_vals) * 1.15)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(CHART_DIR / "fig6_cross_device_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    rows = load_formal_rows(CLOUD_CSV)
    stats = summarize_groups(rows)
    write_summary_files(stats, rows)
    plot_fig1_wifi_vs_5g(stats)
    plot_fig2_network_crossover(stats)
    plot_fig3_stage_breakdown(stats)
    plot_fig4_upload_bytes(stats)
    plot_fig5_p3_overall_and_prediction(stats, rows)
    plot_fig6_cross_device(stats)
    print(f"[DONE] Generated tables and 6 charts in: {OUT_DIR}")


if __name__ == "__main__":
    main()
