from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "experiments" / "raw_experiment_results.csv"
CLEAN_CSV = ROOT / "experiments" / "cleaned_p0_p1_results.csv"
SUMMARY_CSV = ROOT / "experiments" / "summary_table.csv"
SUMMARY_MD = ROOT / "experiments" / "summary_table.md"
CHART_DIR = ROOT / "experiments" / "charts"

# Configure Chinese font on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

IMAGES = [
    ("small_slide.jpg", "小图课件\n(1280×720, ~120KB, 7框)"),
    ("large_sparse.jpg", "大图稀疏\n(2400×3200, ~2.2MB, 3框)"),
    ("large_dense.jpg", "大图密集\n(2400×3200, ~2.2MB, 25框)"),
]

IMAGE_SHORT = {
    "small_slide.jpg": "小图课件 (120KB, 7框)",
    "large_sparse.jpg": "大图稀疏 (2.2MB, 3框)",
    "large_dense.jpg": "大图密集 (2.2MB, 25框)",
}

CONDITIONS = [
    ("P0", "Local", "P0 本地"),
    ("P1", "WiFi_LAN", "P1 局域网\n(WiFi_LAN)"),
    ("P1", "Mid_5M_60ms", "P1 中速网\n(5M/60ms)"),
    ("P1", "Weak_1.5M_150ms", "P1 弱网\n(1.5M/150ms)"),
]


def percentile(vals: List[float], p: float) -> float:
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, math.ceil(p / 100.0 * len(s)) - 1))
    return s[idx]


def clean_raw_csv() -> List[Dict[str, str]]:
    with RAW_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        all_rows = list(reader)

    # Keep only OK rows; for any group with > 10 runs (e.g. interrupted partial batch before full 10-run rerun),
    # keep the latest complete 10 contiguous runs.
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in all_rows:
        if r.get("status") != "OK":
            continue
        key = (r["mode"], r["network_tag"], r["image_name"])
        grouped[key].append(r)

    cleaned: List[Dict[str, str]] = []
    ordered_keys = []
    for mode, net, _ in CONDITIONS:
        for img, _ in IMAGES:
            if (mode, net, img) in grouped:
                ordered_keys.append((mode, net, img))

    for key in ordered_keys:
        rows = grouped[key]
        if len(rows) > 10:
            dropped = len(rows) - 10
            print(f"[Clean] Group {key}: found {len(rows)} rows -> dropped {dropped} interrupted rows, kept latest 10")
            rows = rows[-10:]
        cleaned.extend(rows)

    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    with CLEAN_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned)

    print(f"[Clean] Wrote {len(cleaned)} clean rows to {CLEAN_CSV}")
    return cleaned


def compute_summary(rows: List[Dict[str, str]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        grouped[(r["mode"], r["network_tag"], r["image_name"])].append(r)

    p0_means: Dict[str, float] = {}
    for img, _ in IMAGES:
        rs = grouped[("P0", "Local", img)]
        p0_means[img] = float(np.mean([float(r["end_to_end_ms"]) for r in rs]))

    summary_rows: List[Dict[str, object]] = []
    for mode, net, label in CONDITIONS:
        for img, _ in IMAGES:
            rs = grouped[(mode, net, img)]
            e2e = [float(r["end_to_end_ms"]) for r in rs]
            enc = [float(r["mobile_encode_ms"]) for r in rs]
            m_comp = [float(r["mobile_compute_ms"]) for r in rs]
            m_det = [float(r["mobile_det_ms"]) for r in rs]
            m_rec = [float(r["mobile_rec_ms"]) for r in rs]
            net_ms = [float(r["network_ms"]) for r in rs]
            srv = [float(r["server_total_ms"]) for r in rs]
            srv_dec = [float(r["server_decode_ms"]) for r in rs]
            srv_det = [float(r["server_det_ms"]) for r in rs]
            srv_rec = [float(r["server_rec_ms"]) for r in rs]
            up_kb = float(np.mean([int(r["upload_bytes"]) for r in rs])) / 1024.0
            down_b = float(np.mean([int(r["download_bytes"]) for r in rs]))
            boxes = int(rs[0]["box_count"])

            mean_e2e = float(np.mean(e2e))
            std_e2e = float(np.std(e2e, ddof=0))
            p95_e2e = percentile(e2e, 95.0)
            speedup = p0_means[img] / mean_e2e

            summary_rows.append(
                {
                    "mode": mode,
                    "network_tag": net,
                    "image_name": img,
                    "n": len(rs),
                    "boxes": boxes,
                    "e2e_mean_ms": round(mean_e2e, 2),
                    "e2e_std_ms": round(std_e2e, 2),
                    "e2e_p95_ms": round(p95_e2e, 2),
                    "mobile_compute_ms": round(float(np.mean(m_comp)), 2),
                    "mobile_det_ms": round(float(np.mean(m_det)), 2),
                    "mobile_rec_ms": round(float(np.mean(m_rec)), 2),
                    "mobile_encode_ms": round(float(np.mean(enc)), 2),
                    "network_ms": round(float(np.mean(net_ms)), 2),
                    "server_total_ms": round(float(np.mean(srv)), 2),
                    "server_decode_ms": round(float(np.mean(srv_dec)), 2),
                    "server_det_ms": round(float(np.mean(srv_det)), 2),
                    "server_rec_ms": round(float(np.mean(srv_rec)), 2),
                    "upload_kb": round(up_kb, 1),
                    "download_bytes": round(down_b, 0),
                    "speedup_vs_p0": round(speedup, 2),
                }
            )

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    md_lines = [
        "# P0 vs P1 实验性能统计汇总表（每组 N=10，预热 2 次）\n",
        "| 划分模式 | 网络条件 | 测试图片 | 框数 | 端到端均值 (ms) | 标准差 (ms) | P95 延迟 (ms) | 手机计算/编码 (ms) | 纯网络传输 (ms) | 服务端耗时 (ms) | 上传量 (KB) | 相对 P0 加速比 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary_rows:
        mob = s["mobile_compute_ms"] if s["mode"] == "P0" else s["mobile_encode_ms"]
        md_lines.append(
            f"| {s['mode']} | `{s['network_tag']}` | `{s['image_name']}` | {s['boxes']} | "
            f"**{s['e2e_mean_ms']:.1f}** | {s['e2e_std_ms']:.1f} | {s['e2e_p95_ms']:.1f} | "
            f"{mob:.1f} | {s['network_ms']:.1f} | {s['server_total_ms']:.1f} | "
            f"{s['upload_kb']:.1f} | {s['speedup_vs_p0']:.2f}× |"
        )
    SUMMARY_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Summary] Wrote {SUMMARY_CSV} and {SUMMARY_MD}")
    return summary_rows


def plot_charts(summary: List[Dict[str, object]]) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    lookup = {(s["mode"], s["network_tag"], s["image_name"]): s for s in summary}

    # Fig 1: Grouped bar chart of E2E latency (Mean +/- Std)
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=220)
    x = np.arange(len(IMAGES))
    width = 0.19
    colors = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444"]
    for i, (mode, net, label) in enumerate(CONDITIONS):
        means = [lookup[(mode, net, img)]["e2e_mean_ms"] for img, _ in IMAGES]
        stds = [lookup[(mode, net, img)]["e2e_std_ms"] for img, _ in IMAGES]
        bars = ax.bar(
            x + (i - 1.5) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=label.replace("\n", " "),
            color=colors[i],
            edgecolor="white",
            linewidth=0.6,
        )
        for b, m in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2,
                m + max(stds) * 0.2 + 120,
                f"{m:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in IMAGES], fontsize=10)
    ax.set_ylabel("端到端总延迟 (ms)", fontsize=11)
    ax.set_title("图 1：不同图片规模与网络条件下 P0（全本地）与 P1（全云端）端到端延迟对比", fontsize=12.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9.5, loc="upper left")
    ax.set_ylim(0, max(s["e2e_mean_ms"] for s in summary) * 1.15)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig1_e2e_comparison.png", dpi=220)
    plt.close(fig)

    # Fig 2: Stage breakdown stacked bar chart (3 subplots, one per image)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0), dpi=220)
    for ax, (img, img_lbl) in zip(axes, IMAGES):
        labels = [c[2] for c in CONDITIONS]
        y_pos = np.arange(len(CONDITIONS))
        m_det = np.array([lookup[(m, n, img)]["mobile_det_ms"] for m, n, _ in CONDITIONS])
        m_rec = np.array([lookup[(m, n, img)]["mobile_rec_ms"] for m, n, _ in CONDITIONS])
        m_oth = np.array([
            max(0.0, lookup[(m, n, img)]["mobile_compute_ms"] - lookup[(m, n, img)]["mobile_det_ms"] - lookup[(m, n, img)]["mobile_rec_ms"])
            if m == "P0" else 0.0
            for m, n, _ in CONDITIONS
        ])
        m_enc = np.array([lookup[(m, n, img)]["mobile_encode_ms"] for m, n, _ in CONDITIONS])
        net_t = np.array([lookup[(m, n, img)]["network_ms"] for m, n, _ in CONDITIONS])
        srv_t = np.array([lookup[(m, n, img)]["server_total_ms"] for m, n, _ in CONDITIONS])

        ax.bar(y_pos, m_det, width=0.52, label="手机文本检测", color="#1D4ED8")
        ax.bar(y_pos, m_rec, width=0.52, bottom=m_det, label="手机文字识别", color="#60A5FA")
        ax.bar(y_pos, m_oth, width=0.52, bottom=m_det + m_rec, label="手机裁剪/其他", color="#93C5FD")
        ax.bar(y_pos, m_enc, width=0.52, bottom=m_det + m_rec + m_oth, label="手机图片编码", color="#A855F7")
        ax.bar(y_pos, net_t, width=0.52, bottom=m_det + m_rec + m_oth + m_enc, label="纯网络传输", color="#F59E0B")
        ax.bar(y_pos, srv_t, width=0.52, bottom=m_det + m_rec + m_oth + m_enc + net_t, label="服务端全流程处理", color="#10B981")

        totals = m_det + m_rec + m_oth + m_enc + net_t + srv_t
        for xi, tot in zip(y_pos, totals):
            ax.text(xi, tot + max(totals) * 0.02, f"{tot:.0f}ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax.set_xticks(y_pos)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(IMAGE_SHORT[img], fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_ylim(0, max(totals) * 1.16)

    axes[0].set_ylabel("各阶段耗时构成 (ms)", fontsize=10.5)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=6, fontsize=9, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("图 2：P0（本地）与 P1（云端）在不同网络条件下的端到端延迟阶段构成拆解", fontsize=12.5, fontweight="bold", y=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(CHART_DIR / "fig2_stage_breakdown.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Network degradation crossover curves (P1 vs P0 baseline)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=220)
    net_order = [("WiFi_LAN", "高速局域网\n(WiFi_LAN)"), ("Mid_5M_60ms", "中速网\n(5Mbps/60ms)"), ("Weak_1.5M_150ms", "弱网\n(1.5Mbps/150ms)")]
    xn = np.arange(len(net_order))

    for ax, (img, _) in zip(axes, IMAGES):
        p0_val = lookup[("P0", "Local", img)]["e2e_mean_ms"]
        p1_vals = [lookup[("P1", n, img)]["e2e_mean_ms"] for n, _ in net_order]
        p1_p95 = [lookup[("P1", n, img)]["e2e_p95_ms"] for n, _ in net_order]

        ax.axhline(p0_val, color="#2563EB", linestyle="--", linewidth=2.2, label=f"P0 本地基线 ({p0_val:.0f} ms)")
        ax.plot(xn, p1_vals, marker="o", linewidth=2.4, markersize=7, color="#DC2626", label="P1 云端均值")
        ax.plot(xn, p1_p95, marker="^", linestyle=":", linewidth=1.6, markersize=6, color="#F97316", label="P1 云端 P95")

        for xi, v in zip(xn, p1_vals):
            ax.annotate(
                f"{v:.0f} ms",
                (xi, v),
                textcoords="offset points",
                xytext=(0, 13),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#B91C1C",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
            )

        ax.set_xlim(-0.35, 2.35)
        ax.set_xticks(xn)
        ax.set_xticklabels([lbl for _, lbl in net_order], fontsize=8.5)
        ax.set_title(IMAGE_SHORT[img], fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.2, loc="upper left")
        ax.set_ylim(0, max(max(p1_p95), p0_val) * 1.24)

    axes[0].set_ylabel("端到端延迟 (ms)", fontsize=10.5)
    fig.suptitle("图 3：网络带宽/时延恶化下 P1 云端延迟变化趋势与 P0 本地性能拐点", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig3_network_crossover.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Speedup ratio (P0 / P1) heatmap / bar chart showing when cloud wins vs loses
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=220)
    x = np.arange(len(IMAGES))
    width = 0.24
    net_styles = [
        ("WiFi_LAN", "高速局域网 (WiFi_LAN)", "#10B981"),
        ("Mid_5M_60ms", "中速网 (5Mbps / 60ms)", "#F59E0B"),
        ("Weak_1.5M_150ms", "弱网 (1.5Mbps / 150ms)", "#EF4444"),
    ]
    for i, (net, lbl, col) in enumerate(net_styles):
        ratios = [lookup[("P1", net, img)]["speedup_vs_p0"] for img, _ in IMAGES]
        bars = ax.bar(x + (i - 1) * width, ratios, width, label=lbl, color=col, edgecolor="white")
        for b, r in zip(bars, ratios):
            ax.text(
                b.get_x() + b.get_width() / 2,
                r + 0.08,
                f"{r:.2f}×",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
            )

    ax.axhline(1.0, color="#1E293B", linestyle="--", linewidth=1.8, label="盈亏平衡线 (1.0×，上方 P1 更优 / 下方 P0 更优)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in IMAGES], fontsize=10)
    ax.set_ylabel("相对 P0 本地执行的加速比 (T_P0 / T_P1)", fontsize=10.5)
    ax.set_title("图 4：不同网络与图片规模下 P1 全云端相对 P0 全本地的加速比 (>1 表示云端更优)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, 4.75)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "fig4_speedup_ratio.png", dpi=220)
    plt.close(fig)

    print(f"[Charts] Saved 4 charts into {CHART_DIR}")


def main() -> None:
    rows = clean_raw_csv()
    summary = compute_summary(rows)
    plot_charts(summary)
    print("\n" + SUMMARY_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
