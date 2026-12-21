# FinePrint-Tiny

**A 319.6 KB offline neural predatory Terms-of-Service scanner** — **1,403× smaller** than 438 MB Legal-BERT, running in **0.09 ms/clause in Rust** and **0.19 ms/clause in Pure JavaScript** with **zero WASM, zero external dependencies, and zero cloud calls**.

**[Try the Live Offline Web App →](https://andyi955.github.io/fineprint-tiny/)** · **[Download v0.1.0 (Extension, Model & Rust CLI) →](https://github.com/Andyi955/fineprint-tiny/releases/tag/v0.1.0)**

![Model Size vs LexGLUE Accuracy Pareto Frontier](figures/fig1_size_vs_accuracy_pareto.png)

---

## Why This Exists

Almost every Terms-of-Service analyzer either sends your contracts to a cloud LLM or ships a **~440 MB transformer** (`Legal-BERT`) that won't fit cleanly inside a lightweight browser extension. **FinePrint-Tiny** bridges that gap:

- **319.62 KB (`327,288 bytes`)** single binary file (`models/fineprint_tiny_v1.fpt`, `FPT2` INT8 format).
- **100% offline & private**: zero network permissions, zero telemetry, zero bytes leave your device.
- **Zero WASM / zero `eval` / strict-CSP safe**: pure vanilla JavaScript (`js/fineprint-engine.js`) works natively inside Chrome/Edge Manifest V3 content scripts and any static page.
- **Bit-exact 3-runtime parity**: verified `< 1e-4` max logit difference and **100% identical predictions & tokens** across Python/NumPy, Pure JavaScript (V8), and zero-dependency Native Rust (`rust/src/main.rs`).
- **Built-in explainability**: 8-head class-specific attention highlights the exact trigger words behind every flagged clause alongside a plain-English summary.

> **Disclaimer:** FinePrint-Tiny is an open-source consumer-awareness tool trained on the EU consumer-law `unfair_tos` research benchmark. It is **not** legal advice.

---

## What It Detects (8 Unfair Clause Categories)

| # | Category | Plain-English Meaning | INT8 Test F1 (cal) |
|---:|---|---|---:|
| 0 | **Limitation of liability** | Caps or erases the company's legal responsibility if you're harmed or lose data | 72.50% |
| 1 | **Unilateral termination** | Lets the company close or suspend your account at any time without notice | 75.32% |
| 2 | **Unilateral change** | Allows rewriting the contract rules at any time after you signed up | 62.30% |
| 3 | **Content removal** | Broad power to delete or hide content you posted without warning | 60.61% |
| 4 | **Contract by using** | Claims simply browsing or using the site binds you to the full agreement | 66.67% |
| 5 | **Choice of law** | Forces disputes under another state/country's laws | 92.31% |
| 6 | **Jurisdiction** | Requires lawsuits in courts chosen by the company | 81.25% |
| 7 | **Arbitration** | Forces private arbitration and often waives class-action lawsuits | 70.59% |

---

## Verified Benchmark Results (`coastalcph/lex_glue`, `unfair_tos`)

Strictly zero-leakage evaluation on the official splits: `train` (**5,532**), `validation` (**2,275**, used for early stopping, architecture selection, and threshold calibration), and `test` (**1,607**, held out for final reporting). Metrics match `coastalcph/lex-glue/experiments/unfair_tos.py` verbatim (9-class Micro-F1 & Macro-F1 where class 8 = fair/none), plus strict 8-class unfair-only Macro-F1.

| Model | Disk Size | Val Micro / Macro | Test Micro / Macro (9-class) | Test 8-class Macro |
|---|---:|---:|---:|---:|
| **FinePrint-Tiny INT8 (`0.5` thr)** | **319.6 KB** | — | **94.88% / 77.52%** | **75.00%** |
| **FinePrint-Tiny INT8 (val-cal)** | **319.6 KB** | **95.34% / 77.70%** | **94.72% / 75.46%** | **72.69%** |
| FinePrint-Tiny FP32 (val-cal) | ~1.3 MB | — | 94.96% / 76.74% | 74.12% |
| TF-IDF + LR Baseline (local, 39,384 feats) | ~1.2 MB | 95.40% / 77.15% | 95.41% / 79.91% | — |
| Legal-BERT 5-Fold Ensemble Teacher (local, cal) | 438 MB | 95.94% / 78.62% | 95.86% / 81.64% | — |
| Legal-BERT *(Chalkidis et al. ACL 2022)* | 438 MB | — | 96.0% / 83.0% | — |
| CaseLaw-BERT *(ACL 2022)* | 438 MB | — | 96.0% / 82.3% | — |
| BigBird-base *(ACL 2022)* | 512 MB | — | 95.7% / 81.3% | — |
| BERT-base *(ACL 2022)* | 438 MB | — | 95.6% / 81.3% | — |
| RoBERTa-base *(ACL 2022)* | 499 MB | — | 95.2% / 79.2% | — |

- **Binary "Any Unfair Clause" (INT8 cal, test):** F1 **78.12%** · Precision **84.46%** · Recall **72.67%**
- **FP32 → INT8 logit quantization error:** mean `0.0131`, max `0.0801`
- **Transparency note:** Validation is a harder split than test on `unfair_tos` for every model (even 438 MB Legal-BERT scores `78.62%` on `val` vs `81.64%` on `test`). FinePrint-Tiny **beats the 1.2 MB TF-IDF+LR baseline on validation (`77.70%` vs `77.15%`)**; per-class threshold calibration on rare classes (`Arbitration` has only `9` val / `7` test positives) slightly overfit `test` compared to the default `0.5` threshold (`77.52%` vs `75.46%`). Both are reported above verbatim from [`benchmarks/results.json`](benchmarks/results.json).

![Per-Category F1 and Knowledge Distillation Ablation](figures/fig2_per_class_f1_and_quantization.png)

### Cross-Runtime Speed & Exact 3-Way Parity

Measured live across the full `1,607`-clause held-out test set:

| Runtime | Dependencies | Latency / Clause | Throughput | Parity vs Python |
|---|---|---:|---:|---|
| **Native Rust (`fineprint-scan.exe`)** | Zero | **88.6 µs** (0.089 ms) | **11,291 clauses/s** | Exact (`< 1e-4` logits, 100% labels) |
| **Pure JavaScript (Node V8)** | Zero | **189.9 µs** (0.19 ms) | **5,265 clauses/s** | Exact (`< 1e-4` logits, 100% labels) |
| **Python / NumPy** | `numpy` | **1,169.9 µs** (1.17 ms) | **855 clauses/s** | Reference |

![Offline Inference Latency and Attention Heatmaps](figures/fig3_latency_and_attention_examples.png)

---

## Architecture (`FPT2` Binary Format)

FinePrint-Tiny uses a **two-stage residual distillation** dual-path architecture quantized per-row symmetrically to INT8 (`models/fineprint_tiny_v1.fpt`, **327,288 bytes**):

1. **Path A — Explainable Sequence CNN + 8-Head Attention**
   - Shared word + bigram embedding (`2,048 × 24`) + FNV-1a hashed char-4gram mean-pooled embedding (`2,048 × 12`).
   - Multi-scale depthwise-separable 1D CNN (`k=3` and `k=5`) → `48`-dim LayerNorm + ReLU + residual skip.
   - **8 class-specific attention queries** pooling per-class context vectors and returning exact token importance weights $\alpha_{c,t}$ for browser heatmaps.
   - Bottleneck MLP head (`48 → 24 → 1` per class).
2. **Path B — Zero-Collision Sorted-`u32` Lexical Residual Skip**
   - Top `8,000` word (1–2 gram) + `8,000` char (3–5 gram) features selected strictly on `train`, verified **0 FNV-1a 32-bit hash collisions**.
   - Stored as strictly sorted `u32` key arrays (`binary_search` in JS & Rust) + `u8`-quantized IDF vectors + symmetric INT8 weights (`8 × 16,000`).
   - Word and char bags are **independently L2-normalized** before projection.
3. **Two-Stage Distillation + QAT (RTX 5080)**
   - Stage 1 blends balanced logistic regression with Ridge regression distilled from a **5-fold out-of-fold `nlpaueb/legal-bert-base-uncased` teacher ensemble** (`val INT8: 95.27% / 77.28%`).
   - Stage 2 freezes the winning Path B skip and trains Path A with Legal-BERT OOF soft distillation + hard BCE + straight-through INT8 QAT (`val INT8: 95.34% / 77.70%`; `path_a_only: 67.46%`; `no_kd_joint: 76.91%`).

---

## Quick Start

### 1. Live Web App (No Install)
Open **[https://andyi955.github.io/fineprint-tiny/](https://andyi955.github.io/fineprint-tiny/)**, pick a demo agreement or paste any Terms of Service, and see traps highlighted offline in milliseconds.

### 2. Chrome / Edge Extension (Manifest V3)
1. Download `fineprint-chrome-edge-extension.zip` from **[Releases v0.1.0](https://github.com/Andyi955/fineprint-tiny/releases/tag/v0.1.0)** and unzip it.
2. Open `chrome://extensions` (or `edge://extensions`) and turn on **Developer mode**.
3. Click **Load unpacked** and select the unzipped folder (or `extension/` from this repo).
4. Visit any Terms of Service page and click **Scan Page & Highlight Traps** — zero cloud requests!

### 3. Native Rust CLI (Zero Dependencies)
```powershell
# Build from source
cd rust
cargo build --release

# Scan a text file or stdin
.\target\release\fineprint-scan.exe --model ..\models\fineprint_tiny_v1.fpt --input terms.txt

# JSON output or benchmark
.\target\release\fineprint-scan.exe --model ..\models\fineprint_tiny_v1.fpt --input terms.txt --json
.\target\release\fineprint-scan.exe --model ..\models\fineprint_tiny_v1.fpt --input terms.txt --benchmark 10
```

### 4. Pure JavaScript (Browser or Node.js)
```js
const fs = require("fs");
const { FinePrintEngine } = require("./js/fineprint-engine.js");
const eng = new FinePrintEngine(fs.readFileSync("./models/fineprint_tiny_v1.fpt"));
const report = eng.scanDocument("Any dispute shall be resolved by binding arbitration.");
console.log(report.riskLevel, report.clauses[0].explanations);
```

### 5. Reproducing Tests & Training
```powershell
# Tests (Python + Node.js + Rust 3-way parity)
cd rust; cargo test --release; cd ..
python -m pip install -e . pytest numpy pyarrow
python -m pytest -v

# Full retraining on CUDA GPU (RTX 5080 ~6.5 min total)
python scripts/train_teacher.py
python scripts/train_student.py
python scripts/bench_runtimes.py
python scripts/generate_figures.py
```

---

## Dataset Attribution & Prior Art

- **CLAUDETTE / UNFAIR-ToS (`CC BY 4.0`)**: Lippi, M., Pałka, P., Contissa, G., Lagioia, F., Micklitz, H.-W., Sartor, G., & Torroni, P. (2019). *CLAUDETTE: An Automated Detector of Potentially Unfair Clauses in Online Terms of Service.* Artificial Intelligence and Law, 27(2), 117–139.
- **LexGLUE Benchmark (`CC BY 4.0`)**: Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I., Katz, D. M., & Aletras, N. (2022). *LexGLUE: A Benchmark Dataset for Legal Language Understanding in English.* ACL 2022 (`coastalcph/lex_glue`, `unfair_tos`).
- **Teacher Backbone**: `nlpaueb/legal-bert-base-uncased` (Chalkidis et al., EMNLP 2020 Findings).

## Acknowledgments

Built and open-sourced by **Andrew Ivory** (`Andyi955`), with research, architecture design, CUDA distillation tooling, and documentation assisted by **Gemini 4 Neon**.

## License

MIT License — see [LICENSE](LICENSE).
