from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_META = ROOT / "data" / "metadata.csv"
DATA_LABELS = ROOT / "data" / "labels.csv"
DEFAULT_INPUT = ROOT / "experiments" / "raw_all.csv"
DEFAULT_OUT_DIR = ROOT / "experiments" / "dataset_results"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NET_ORDER = ["Local", "LAN", "N1", "N2", "N3"]
NET_LABELS = {
    "Local": "本地 (Local)",
    "LAN": "局域网 (LAN)",
    "N1": "N1 (20M/20ms)",
    "N2": "N2 (5M/80ms)",
    "N3": "N3 (1M/200ms)",
}


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, math.ceil(p / 100.0 * len(s)) - 1))
    return s[idx]


def fnum(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    val = row.get(key, "")
    if val is None or val == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def norm_text(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").replace("\\n", ""))


def text_similarity(a: str, b: str) -> float:
    na, nb = norm_text(a), norm_text(b)
    if not na and not nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def load_metadata() -> Dict[str, Dict[str, str]]:
    meta: Dict[str, Dict[str, str]] = {}
    if not DATA_META.exists():
        return meta
    with DATA_META.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            meta[row["image_id"]] = row
    return meta


def load_labels() -> Dict[str, Dict[str, str]]:
    labels: Dict[str, Dict[str, str]] = {}
    if not DATA_LABELS.exists():
        return labels
    with DATA_LABELS.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            labels[row["image_id"]] = row
    return labels


def read_raw_rows(input_csv: Path) -> List[Dict[str, str]]:
    with input_csv.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def net_sort_key(net: str) -> Tuple[int, str]:
    try:
        return (NET_ORDER.index(net), net)
    except ValueError:
        return (99, net)


def summarize_performance(
    formal_rows: List[Dict[str, str]],
    meta: Dict[str, Dict[str, str]],
    out_dir: Path,
) -> List[Dict[str, object]]:
    perf_rows = [r for r in formal_rows if r.get("split") == "performance"]
    if not perf_rows:
        print("[Performance] No formal performance rows found.")
        return []

    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in perf_rows:
        grouped[(r["mode"], r["network_profile"], r["image_id"])].append(r)

    # Keep latest 10 formal runs per group if re-run
    for k, rs in list(grouped.items()):
        if len(rs) > 10:
            print(f"[Performance] Group {k}: {len(rs)} formal rows -> keeping latest 10")
            grouped[k] = rs[-10:]

    perf_ids = [
        img_id for img_id, m in meta.items() if m.get("split") == "performance"
    ] or sorted({r["image_id"] for r in perf_rows})

    p0_means: Dict[str, float] = {}
    p1_uploads: Dict[Tuple[str, str], float] = {}
    for img_id in perf_ids:
        if ("P0", "Local", img_id) in grouped:
            p0_means[img_id] = float(
                np.mean([fnum(r, "client_total_ms") for r in grouped[("P0", "Local", img_id)]])
            )
    for (mode, net, img_id), rs in grouped.items():
        if mode == "P1":
            p1_uploads[(net, img_id)] = float(np.mean([fnum(r, "upload_bytes") for r in rs]))

    ordered_keys = sorted(
        grouped.keys(),
        key=lambda k: (
            ["P0", "P1", "P2"].index(k[0]) if k[0] in ("P0", "P1", "P2") else 9,
            net_sort_key(k[1]),
            perf_ids.index(k[2]) if k[2] in perf_ids else 99,
        ),
    )

    summary: List[Dict[str, object]] = []
    for mode, net, img_id in ordered_keys:
        rs = grouped[(mode, net, img_id)]
        e2e = [fnum(r, "client_total_ms") for r in rs]
        mean_e2e = float(np.mean(e2e))
        std_e2e = float(np.std(e2e, ddof=0))
        med_e2e = float(np.median(e2e))
        p95_e2e = percentile(e2e, 95.0)

        up_bytes = float(np.mean([fnum(r, "upload_bytes") for r in rs]))
        down_bytes = float(np.mean([fnum(r, "download_bytes") for r in rs]))
        speedup = (p0_means[img_id] / mean_e2e) if (img_id in p0_means and mean_e2e > 0) else 0.0

        p1_up_ref = p1_uploads.get((net, img_id))
        if p1_up_ref is None:
            # fallback to any P1 upload size for same image
            for (_, iid), val in p1_uploads.items():
                if iid == img_id:
                    p1_up_ref = val
                    break
        reduction_pct = (
            (1.0 - up_bytes / p1_up_ref) * 100.0
            if (mode == "P2" and p1_up_ref and p1_up_ref > 0)
            else 0.0
        )

        summary.append(
            {
                "mode": mode,
                "network_profile": net,
                "image_id": img_id,
                "resolution": f"{rs[0].get('width', '')}x{rs[0].get('height', '')}",
                "n": len(rs),
                "boxes": int(round(float(np.mean([fnum(r, "text_box_count") for r in rs])))),
                "e2e_mean_ms": round(mean_e2e, 2),
                "e2e_std_ms": round(std_e2e, 2),
                "e2e_median_ms": round(med_e2e, 2),
                "e2e_p95_ms": round(p95_e2e, 2),
                "client_detect_ms": round(float(np.mean([fnum(r, "client_detect_ms") for r in rs])), 2),
                "client_crop_angle_ms": round(float(np.mean([fnum(r, "client_crop_angle_ms") for r in rs])), 2),
                "client_recognition_ms": round(float(np.mean([fnum(r, "client_recognition_ms") for r in rs])), 2),
                "client_encode_ms": round(float(np.mean([fnum(r, "client_encode_ms") for r in rs])), 2),
                "upload_ms": round(float(np.mean([fnum(r, "upload_ms") for r in rs])), 2),
                "download_ms": round(float(np.mean([fnum(r, "download_ms") for r in rs])), 2),
                "network_ms": round(float(np.mean([fnum(r, "network_ms") for r in rs])), 2),
                "server_total_ms": round(float(np.mean([fnum(r, "server_total_ms") for r in rs])), 2),
                "server_det_ms": round(float(np.mean([fnum(r, "server_det_ms") for r in rs])), 2),
                "server_rec_ms": round(float(np.mean([fnum(r, "server_rec_ms") for r in rs])), 2),
                "upload_kb": round(up_bytes / 1024.0, 2),
                "download_bytes": round(down_bytes, 0),
                "speedup_vs_p0": round(speedup, 2),
                "upload_reduction_vs_p1_pct": round(reduction_pct, 1),
            }
        )

    csv_path = out_dir / "performance_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    md_lines = [
        "# 主性能实验汇总表（P0 / P1 / P2 × data/performance）\n",
        "| 模式 | 网络档位 | 图片 ID | 分辨率 | N | 框数 | 端到端均值 (ms) | 标准差 (ms) | 中位数 (ms) | P95 (ms) | 纯网络 (ms) | 服务端 (ms) | 上传量 (KB) | 相对 P0 加速比 | P2 减载率 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary:
        red = f"{s['upload_reduction_vs_p1_pct']:.1f}%" if s["mode"] == "P2" else "-"
        spd = f"{s['speedup_vs_p0']:.2f}×" if s["speedup_vs_p0"] > 0 else "-"
        md_lines.append(
            f"| {s['mode']} | `{s['network_profile']}` | `{s['image_id']}` | {s['resolution']} | {s['n']} | {s['boxes']} | "
            f"**{s['e2e_mean_ms']:.1f}** | {s['e2e_std_ms']:.1f} | {s['e2e_median_ms']:.1f} | {s['e2e_p95_ms']:.1f} | "
            f"{s['network_ms']:.1f} | {s['server_total_ms']:.1f} | {s['upload_kb']:.1f} | {spd} | {red} |"
        )
    (out_dir / "performance_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Performance] Saved {csv_path} ({len(summary)} groups)")
    return summary


def summarize_generalization(
    formal_rows: List[Dict[str, str]],
    meta: Dict[str, Dict[str, str]],
    labels: Dict[str, Dict[str, str]],
    out_dir: Path,
) -> List[Dict[str, object]]:
    gen_rows = [r for r in formal_rows if r.get("split") == "generalization"]
    if not gen_rows:
        print("[Generalization] No formal generalization rows found.")
        return []

    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in gen_rows:
        grouped[(r["mode"], r["network_profile"], r["image_id"])].append(r)

    # Collect reference P0 text per image_id for equivalence check
    p0_text_by_img: Dict[str, str] = {}
    for (mode, _, img_id), rs in grouped.items():
        if mode == "P0" and rs:
            p0_text_by_img[img_id] = rs[-1].get("ocr_text", "")

    summary: List[Dict[str, object]] = []
    for (mode, net, img_id) in sorted(grouped.keys(), key=lambda k: (k[2], k[0], net_sort_key(k[1]))):
        rs = grouped[(mode, net, img_id)]
        e2e = [fnum(r, "client_total_ms") for r in rs]
        sample_text = rs[-1].get("ocr_text", "")
        sim_vs_p0 = text_similarity(p0_text_by_img[img_id], sample_text) if img_id in p0_text_by_img else -1.0
        gt = labels.get(img_id, {}).get("ground_truth", "")
        sim_vs_gt = text_similarity(gt, sample_text) if gt else -1.0
        m = meta.get(img_id, {})

        summary.append(
            {
                "image_id": img_id,
                "category": m.get("category", ""),
                "language": m.get("language", ""),
                "privacy_sensitive": m.get("privacy_sensitive", ""),
                "mode": mode,
                "network_profile": net,
                "n": len(rs),
                "boxes": int(round(float(np.mean([fnum(r, "text_box_count") for r in rs])))),
                "e2e_mean_ms": round(float(np.mean(e2e)), 2),
                "e2e_std_ms": round(float(np.std(e2e, ddof=0)), 2),
                "upload_kb": round(float(np.mean([fnum(r, "upload_bytes") for r in rs])) / 1024.0, 2),
                "sim_vs_p0": round(sim_vs_p0, 4) if sim_vs_p0 >= 0 else "",
                "sim_vs_gt": round(sim_vs_gt, 4) if sim_vs_gt >= 0 else "",
            }
        )

    csv_path = out_dir / "generalization_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    sensitive_ids = sorted({s["image_id"] for s in summary if s["privacy_sensitive"] == "yes"})
    md_lines = [
        "# 泛化验证汇总表（data/generalization）\n",
        f"> **隐私提示**：以下图片在 `metadata.csv` 中标记为 `privacy_sensitive=yes`，请勿直接将原图放入公开仓库、报告或答辩 PPT：{', '.join(f'`{i}`' for i in sensitive_ids) if sensitive_ids else '无'}\n",
        "| 图片 ID | 类型 | 语言 | 隐私 | 模式 | 网络 | N | 框数 | 端到端均值 (ms) | 上传量 (KB) | 与 P0 文本相似度 |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary:
        sim_str = f"{float(s['sim_vs_p0']) * 100:.1f}%" if s["sim_vs_p0"] != "" else "-"
        md_lines.append(
            f"| `{s['image_id']}` | {s['category']} | {s['language']} | {s['privacy_sensitive']} | "
            f"{s['mode']} | `{s['network_profile']}` | {s['n']} | {s['boxes']} | "
            f"**{s['e2e_mean_ms']:.1f}** | {s['upload_kb']:.1f} | {sim_str} |"
        )
    (out_dir / "generalization_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Generalization] Saved {csv_path} ({len(summary)} groups)")
    return summary


def plot_performance_charts(summary: List[Dict[str, object]], out_dir: Path) -> None:
    if not summary:
        return
    chart_dir = out_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)

    lookup = {(s["mode"], s["network_profile"], s["image_id"]): s for s in summary}
    perf_imgs = sorted({s["image_id"] for s in summary})
    img_labels = [
        f"{iid.split('_')[1]}\n({iid.split('_')[-1]})" if "_" in iid else iid
        for iid in perf_imgs
    ]
    remote_nets = sorted(
        {s["network_profile"] for s in summary if s["mode"] in ("P1", "P2")},
        key=net_sort_key,
    )

    # Fig 1: E2E comparison grouped by network (subplots per remote network)
    if remote_nets:
        fig, axes = plt.subplots(1, len(remote_nets), figsize=(5.0 * len(remote_nets), 4.8), dpi=220, sharey=True)
        if len(remote_nets) == 1:
            axes = [axes]
        x = np.arange(len(perf_imgs))
        width = 0.25
        mode_styles = [("P0", "#2563EB", "P0 本地"), ("P1", "#DC2626", "P1 全云端"), ("P2", "#10B981", "P2 混合")]

        for ax, net in zip(axes, remote_nets):
            for idx, (mode, col, lbl) in enumerate(mode_styles):
                means, stds = [], []
                for img in perf_imgs:
                    key = ("P0", "Local", img) if mode == "P0" else (mode, net, img)
                    item = lookup.get(key)
                    means.append(float(item["e2e_mean_ms"]) if item else 0.0)
                    stds.append(float(item["e2e_std_ms"]) if item else 0.0)
                if any(m > 0 for m in means):
                    bars = ax.bar(x + (idx - 1) * width, means, width, yerr=stds, capsize=3, label=lbl, color=col)
                    for b, m in zip(bars, means):
                        if m > 0:
                            ax.text(b.get_x() + b.get_width() / 2, m + 40, f"{m:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(img_labels, fontsize=9)
            ax.set_title(NET_LABELS.get(net, net), fontsize=11, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.legend(fontsize=8.5, loc="upper left")
        axes[0].set_ylabel("端到端总延迟 (ms)", fontsize=10.5)
        fig.suptitle("图 1：不同网络档位与图片分辨率下 P0 / P1 / P2 端到端延迟对比", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(chart_dir / "fig1_e2e_p0_p1_p2.png", dpi=220)
        plt.close(fig)

    # Fig 2: Stage breakdown for each image across available conditions
    conditions = sorted(
        {(s["mode"], s["network_profile"]) for s in summary},
        key=lambda c: (["P0", "P1", "P2"].index(c[0]) if c[0] in ("P0", "P1", "P2") else 9, net_sort_key(c[1])),
    )
    fig, axes = plt.subplots(1, len(perf_imgs), figsize=(4.8 * len(perf_imgs), 5.0), dpi=220)
    if len(perf_imgs) == 1:
        axes = [axes]
    for ax, img in zip(axes, perf_imgs):
        valid_c = [c for c in conditions if (c[0], c[1], img) in lookup]
        ypos = np.arange(len(valid_c))
        c_det = np.array([float(lookup[(m, n, img)]["client_detect_ms"]) for m, n in valid_c])
        c_crop = np.array([float(lookup[(m, n, img)]["client_crop_angle_ms"]) for m, n in valid_c])
        c_rec = np.array([float(lookup[(m, n, img)]["client_recognition_ms"]) for m, n in valid_c])
        c_enc = np.array([float(lookup[(m, n, img)]["client_encode_ms"]) for m, n in valid_c])
        net_t = np.array([float(lookup[(m, n, img)]["network_ms"]) for m, n in valid_c])
        srv_t = np.array([float(lookup[(m, n, img)]["server_total_ms"]) for m, n in valid_c])

        ax.bar(ypos, c_det, width=0.55, label="端侧检测", color="#1D4ED8")
        ax.bar(ypos, c_crop, width=0.55, bottom=c_det, label="端侧裁剪/方向", color="#60A5FA")
        ax.bar(ypos, c_rec, width=0.55, bottom=c_det + c_crop, label="端侧识别", color="#93C5FD")
        ax.bar(ypos, c_enc, width=0.55, bottom=c_det + c_crop + c_rec, label="端侧编码", color="#A855F7")
        ax.bar(ypos, net_t, width=0.55, bottom=c_det + c_crop + c_rec + c_enc, label="纯网络传输", color="#F59E0B")
        ax.bar(ypos, srv_t, width=0.55, bottom=c_det + c_crop + c_rec + c_enc + net_t, label="云端推理", color="#10B981")

        ax.set_xticks(ypos)
        ax.set_xticklabels([f"{m}\n{n}" for m, n in valid_c], fontsize=8)
        ax.set_title(img, fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("各阶段耗时 (ms)", fontsize=10.5)
    handles, labels_h = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_h, loc="upper center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("图 2：P0 / P1 / P2 各阶段延迟堆叠拆解", fontsize=12.5, fontweight="bold", y=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(chart_dir / "fig2_stage_breakdown.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Network degradation crossover curves (P0 vs P1 vs P2)
    if len(remote_nets) >= 2:
        fig, axes = plt.subplots(1, len(perf_imgs), figsize=(4.6 * len(perf_imgs), 4.4), dpi=220)
        if len(perf_imgs) == 1:
            axes = [axes]
        xn = np.arange(len(remote_nets))
        for ax, img in zip(axes, perf_imgs):
            if ("P0", "Local", img) in lookup:
                p0_v = float(lookup[("P0", "Local", img)]["e2e_mean_ms"])
                ax.axhline(p0_v, color="#2563EB", linestyle="--", linewidth=2.0, label=f"P0 本地 ({p0_v:.0f}ms)")
            for mode, col, mk, lbl in [("P1", "#DC2626", "o", "P1 全云端"), ("P2", "#10B981", "s", "P2 混合")]:
                pts = [float(lookup[(mode, n, img)]["e2e_mean_ms"]) if (mode, n, img) in lookup else np.nan for n in remote_nets]
                if not all(np.isnan(pts)):
                    ax.plot(xn, pts, marker=mk, linewidth=2.2, markersize=6, color=col, label=lbl)
            ax.set_xticks(xn)
            ax.set_xticklabels([NET_LABELS.get(n, n).replace(" ", "\n") for n in remote_nets], fontsize=8)
            ax.set_title(img, fontsize=10, fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=8, loc="upper left")
        axes[0].set_ylabel("端到端延迟 (ms)", fontsize=10.5)
        fig.suptitle("图 3：网络恶化趋势下 P0 / P1 / P2 性能拐点对比", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(chart_dir / "fig3_network_crossover.png", dpi=220)
        plt.close(fig)

    # Fig 4: Upload bytes comparison (P1 vs P2)
    p1_up = []
    p2_up = []
    for img in perf_imgs:
        v1 = [float(s["upload_kb"]) for s in summary if s["mode"] == "P1" and s["image_id"] == img]
        v2 = [float(s["upload_kb"]) for s in summary if s["mode"] == "P2" and s["image_id"] == img]
        p1_up.append(float(np.mean(v1)) if v1 else 0.0)
        p2_up.append(float(np.mean(v2)) if v2 else 0.0)
    if any(v > 0 for v in p1_up) or any(v > 0 for v in p2_up):
        fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=220)
        x = np.arange(len(perf_imgs))
        w = 0.34
        b1 = ax.bar(x - w / 2, p1_up, w, label="P1 上传原图 (KB)", color="#DC2626")
        b2 = ax.bar(x + w / 2, p2_up, w, label="P2 上传文字区域裁剪块 (KB)", color="#10B981")
        for bar, val in zip(b1, p1_up):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val:.1f} KB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        for idx, (bar, val) in enumerate(zip(b2, p2_up)):
            if val > 0:
                red = (1.0 - val / p1_up[idx]) * 100.0 if p1_up[idx] > 0 else 0.0
                lbl = f"{val:.1f} KB\n(-{red:.1f}%)" if p1_up[idx] > 0 else f"{val:.1f} KB"
                ax.text(bar.get_x() + bar.get_width() / 2, val + 12, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#047857")
        ax.set_xticks(x)
        ax.set_xticklabels(perf_imgs, fontsize=9.5)
        ax.set_ylabel("平均上传数据量 (KB)", fontsize=10.5)
        ax.set_title("图 4：P1 全云端与 P2 混合执行上传数据量对比（传输减载效果）", fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=9.5)
        fig.tight_layout()
        fig.savefig(chart_dir / "fig4_upload_bytes_p1_vs_p2.png", dpi=220)
        plt.close(fig)

    print(f"[Charts] Saved charts to {chart_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze P0/P1/P2 OCR experiment results on data/ dataset")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to raw experiment_results.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for summaries and charts")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input CSV not found: {args.input}")

    meta = load_metadata()
    labels = load_labels()
    all_rows = read_raw_rows(args.input)
    formal_rows = [
        r for r in all_rows
        if r.get("data_type") == "formal" and r.get("success", "").lower() == "true"
    ]
    warmup_count = sum(1 for r in all_rows if r.get("data_type") == "warmup")
    fail_count = sum(1 for r in all_rows if r.get("success", "").lower() != "true")
    print(f"[Load] Total rows={len(all_rows)} | formal OK={len(formal_rows)} | warmup={warmup_count} | failed={fail_count}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    perf_summary = summarize_performance(formal_rows, meta, args.out_dir)
    summarize_generalization(formal_rows, meta, labels, args.out_dir)
    plot_performance_charts(perf_summary, args.out_dir)


if __name__ == "__main__":
    main()
