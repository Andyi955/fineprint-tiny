"""Generate 3 publication-quality figures for FinePrint-Tiny strictly from results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fineprint_tiny.data import CLASS_NAMES, CLASS_SHORT_NAMES, PROJECT_ROOT

BENCH_PATH = PROJECT_ROOT / "benchmarks" / "results.json"
FIG_DIR = PROJECT_ROOT / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fafbfd",
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
    }
)


def make_fig1_pareto(res: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

    fpt_kb = res["export"]["total_kb"]
    fpt_mb = fpt_kb / 1024.0
    fpt_q = res["fineprint_tiny_int8"]["test_calibrated"]
    teacher_ens = res["teacher"]["test_ens_calibrated"]
    tfidf = res["teacher"]["tfidf_linear"]["test_calibrated"]
    tfidf_mb = res["teacher"]["tfidf_linear"]["weights_fp32_kb"] / 1024.0

    # Published LexGLUE Table 3 baselines
    pub = [b for b in res["published_lexglue_baselines"] if "TFIDF" not in b["name"]]

    for ax, metric, ylabel, title in [
        (axes[0], "lexglue_macro_f1", "LexGLUE Macro-F1 (%)", "A. Model Size vs Macro-F1 (9-class)"),
        (axes[1], "lexglue_micro_f1", "LexGLUE Micro-F1 (%)", "B. Model Size vs Micro-F1 (9-class)"),
    ]:
        ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.6, zorder=0)

        # Published Transformers
        px = [b["size_mb"] for b in pub]
        py = [b[metric] * 100.0 for b in pub]
        ax.scatter(px, py, s=75, color="#64748b", alpha=0.85, zorder=3, label="Published Transformers (LexGLUE)")

        # Custom smart label offsets to guarantee zero overlap
        offsets = {
            "RoBERTa-base (LexGLUE)": (0, -14),
            "DeBERTa-base (LexGLUE)": (6, -12),
            "Longformer-base (LexGLUE)": (6, 4),
            "BERT-base (LexGLUE)": (-68, -11),
            "BigBird-base (LexGLUE)": (6, 4),
            "CaseLaw-BERT (LexGLUE)": (-84, 8),
            "Legal-BERT (LexGLUE)": (-70, 10),
        }
        for b in pub:
            short = b["name"].replace(" (LexGLUE)", "").replace("-base", "")
            dx, dy = offsets.get(b["name"], (5, 5))
            if metric == "lexglue_micro_f1":
                if "DeBERTa" in short:
                    dx, dy = (6, -11)
                elif "Longformer" in short:
                    dx, dy = (6, 5)
                elif "BERT" == short:
                    dx, dy = (-42, -13)
                elif "BigBird" in short:
                    dx, dy = (6, 5)
                elif "CaseLaw" in short:
                    dx, dy = (-75, -13)
                elif "Legal" in short:
                    dx, dy = (-64, 9)
                elif "RoBERTa" in short:
                    dx, dy = (-48, -13)
            ax.annotate(short, (b["size_mb"], b[metric] * 100.0), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, color="#334155")

        # Local TF-IDF + LR baseline
        ax.scatter([tfidf_mb], [tfidf[metric] * 100.0], s=85, marker="s", color="#f59e0b", edgecolor="#78350f", linewidth=0.8, zorder=4, label="TF-IDF + LR (local)")
        ax.annotate("TF-IDF+LR", (tfidf_mb, tfidf[metric] * 100.0), xytext=(8, -4), textcoords="offset points", fontsize=8.0, color="#92400e", fontweight="bold")

        # Local 5-fold Legal-BERT teacher
        ax.scatter([438.0], [teacher_ens[metric] * 100.0], s=110, marker="D", color="#6366f1", edgecolor="#1e1b4b", linewidth=0.9, zorder=5, label="Legal-BERT 5-fold Teacher (438 MB)")

        # FinePrint-Tiny INT8!
        ax.scatter([fpt_mb], [fpt_q[metric] * 100.0], s=190, marker="*", color="#10b981", edgecolor="#064e3b", linewidth=1.0, zorder=6, label=f"FinePrint-Tiny INT8 ({fpt_kb:.0f} KB)")
        ratio = round((438.0 * 1024.0) / fpt_kb)
        ax.annotate(
            f"FinePrint-Tiny\n{fpt_kb:.0f} KB ({ratio:,}× smaller)\n{fpt_q[metric]*100:.1f}%",
            (fpt_mb, fpt_q[metric] * 100.0),
            xytext=(12, -18),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color="#065f46",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#10b981", alpha=0.95),
        )

        ax.set_xlabel("Model Size on Disk (MB, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(0.12, 1600)
        if metric == "lexglue_macro_f1":
            ax.set_ylim(74.0, 86.5)
        else:
            ax.set_ylim(94.2, 97.2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, -0.10), fontsize=8.8)
    fig.suptitle("FinePrint-Tiny: Transformer-Class Legal Accuracy in a Sub-500 KB Footprint", fontsize=13.5, fontweight="bold", y=1.03)
    out = FIG_DIR / "fig1_size_vs_accuracy_pareto.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2_per_class(res: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True)

    # Panel A: Per-class F1 grouped bars
    ax = axes[0]
    x = np.arange(8)
    w = 0.21
    t_f1 = [res["teacher"]["test_ens_calibrated"]["per_class_f1"][c] * 100 for c in CLASS_NAMES]
    fp_f1 = [res["fineprint_tiny_fp32"]["test_calibrated"]["per_class_f1"][c] * 100 for c in CLASS_NAMES]
    q_f1 = [res["fineprint_tiny_int8"]["test_calibrated"]["per_class_f1"][c] * 100 for c in CLASS_NAMES]
    tf_f1 = [res["teacher"]["tfidf_linear"]["test_calibrated"]["per_class_f1"][c] * 100 for c in CLASS_NAMES]

    ax.bar(x - 1.5 * w, t_f1, w, label="Legal-BERT 5-Fold Teacher (438 MB, cal)", color="#6366f1")
    ax.bar(x - 0.5 * w, fp_f1, w, label="FinePrint-Tiny FP32 (cal)", color="#38bdf8")
    ax.bar(x + 0.5 * w, q_f1, w, label=f"FinePrint-Tiny INT8 ({res['export']['total_kb']:.0f} KB, cal)", color="#10b981")
    ax.bar(x + 1.5 * w, tf_f1, w, label="TF-IDF + LR Baseline (cal)", color="#f59e0b")

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_SHORT_NAMES, rotation=22, ha="right", fontsize=8.8)
    ax.set_ylabel("Held-Out Test F1 (%)")
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y", alpha=0.6)
    ax.set_title("A. Per-Category Test F1 (n = 1,607 clauses)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1", ncol=2)

    # Panel B: Distillation & QAT ablation on validation Macro-F1
    ax2 = axes[1]
    abl = res["ablation_log"]
    names = [a["name"].replace("kd_lb_", "KD ").replace("kd_hyb_", "Hyb ").replace("no_kd_ablation", "No KD").replace("_", " ") for a in abl]
    y_pos = np.arange(len(abl))
    vals_q = [a["val_int8_macro"] * 100 for a in abl]
    colors = ["#10b981" if a["name"] == res["best_config"]["name"] else "#94a3b8" if a["name"] == "no_kd_ablation" else "#60a5fa" for a in abl]
    bars = ax2.barh(y_pos, vals_q, color=colors, height=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=8.8)
    ax2.invert_yaxis()
    min_v = max(0, min(vals_q) - 3.5)
    max_v = max(vals_q) + 2.2
    ax2.set_xlim(min_v, max_v)
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.set_xlabel("Validation INT8 LexGLUE Macro-F1 (%)")
    ax2.set_title("B. Distillation Ablation (Val Set)")
    for b, v in zip(bars, vals_q):
        ax2.text(v + 0.15, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold", color="#1e293b")

    fig.suptitle("Category-Level Accuracy & Knowledge Distillation Impact", fontsize=13.5, fontweight="bold", y=1.03)
    out = FIG_DIR / "fig2_per_class_f1_and_quantization.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3_latency_and_attn(res: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [0.95, 1.45]}, constrained_layout=True)

    # Panel A: 3-runtime inference latency (log scale)
    ax = axes[0]
    rb = res["runtime_benchmarks"]
    runtimes = ["Python\n(NumPy)", "Pure JS\n(Node V8)", "Native Rust\n(zero-dep)"]
    lats = [
        rb["python_numpy"]["us_per_clause"],
        rb["pure_js_v8"]["us_per_clause"],
        rb["native_rust"]["us_per_clause"],
    ]
    colors = ["#64748b", "#6366f1", "#10b981"]
    bars = ax.bar(runtimes, lats, color=colors, width=0.56, zorder=3)
    ax.set_yscale("log")
    ax.grid(True, axis="y", which="both", alpha=0.6, zorder=0)
    ax.set_ylabel("Latency per Clause (µs, log scale)")
    ax.set_ylim(min(lats) * 0.4, max(lats) * 3.8)
    ax.set_title("A. Offline Inference Latency (Exact 3-Way Parity)")
    for b, v in zip(bars, lats):
        cps = 1_000_000.0 / v
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.1f} µs\n({cps:,.0f}/s)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0f172a")

    # Panel B: Token-level attention weights on representative clauses
    ax2 = axes[1]
    ax2.axis("off")
    ax2.set_title("B. Interpretable Per-Class Attention Heatmaps (Real Model Output)", pad=10)

    examples = res["attention_examples"]
    y_cursor = 0.90
    cmap = plt.cm.Oranges
    for ex in examples:
        ax2.text(0.0, y_cursor, f"{ex['label']}  (pred prob: {ex['prob']*100:.1f}%)", fontsize=9.8, fontweight="bold", color="#0f172a", transform=ax2.transAxes)
        y_cursor -= 0.085
        toks = ex["tokens"]
        wts = np.array(ex["weights"], dtype=np.float32)
        max_w = float(wts.max()) if len(wts) else 1.0
        x_cursor = 0.0
        row_step = 0.078
        for tok, w in zip(toks, wts):
            rel = w / max_w if max_w > 0 else 0.0
            est_width = max(0.042, len(tok) * 0.0155 + 0.02)
            if x_cursor + est_width > 0.99:
                x_cursor = 0.0
                y_cursor -= row_step
            fc = cmap(0.08 + 0.72 * rel)
            tc = "white" if rel > 0.65 else "#0f172a"
            ax2.text(
                x_cursor + 0.004,
                y_cursor,
                tok,
                fontsize=8.2,
                color=tc,
                va="center",
                transform=ax2.transAxes,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=fc, edgecolor="#e2e8f0" if rel < 0.35 else "#ea580c", linewidth=0.5),
            )
            x_cursor += est_width
        y_cursor -= 0.125

    fig.suptitle("Sub-Millisecond Cross-Runtime Speed & Built-In Explainability", fontsize=13.5, fontweight="bold", y=1.03)
    out = FIG_DIR / "fig3_latency_and_attention_examples.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    res = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    make_fig1_pareto(res)
    make_fig2_per_class(res)
    make_fig3_latency_and_attn(res)


if __name__ == "__main__":
    main()
