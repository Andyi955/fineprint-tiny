"""Measure real inference latency across Python/NumPy, Pure JS (Node.js), and Native Rust."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

from fineprint_tiny.data import PROJECT_ROOT, load_unfair_tos
from fineprint_tiny.quantize import NumpyFinePrintEngine

FPT_PATH = PROJECT_ROOT / "models" / "fineprint_tiny_v1.fpt"
JS_ENGINE = PROJECT_ROOT / "js" / "fineprint-engine.js"
RUST_BIN = PROJECT_ROOT / "rust" / "target" / "release" / "fineprint-scan.exe"
BENCH_PATH = PROJECT_ROOT / "benchmarks" / "results.json"


def main():
    splits = load_unfair_tos()
    te_x, _ = splits["test"]
    clean_lines = [t.replace("\n", " ").replace("\r", " ") for t in te_x]

    # 1. Python / NumPy latency (1 pass over 1,607 clauses)
    eng = NumpyFinePrintEngine(FPT_PATH)
    eng.predict_one(clean_lines[0])  # warmup
    t0 = time.perf_counter()
    for line in clean_lines:
        eng.predict_one(line)
    py_s = time.perf_counter() - t0
    py_us = (py_s * 1e6) / len(clean_lines)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_json = td_path / "test.json"
        in_txt = td_path / "test.txt"
        in_json.write_text(json.dumps(clean_lines), encoding="utf-8")
        in_txt.write_text("\n".join(clean_lines), encoding="utf-8")

        # 2. Pure JS (Node.js V8, 3 passes over 1,607 clauses)
        node_code = (
            "const fs = require('fs');"
            f"const fp = require({json.dumps(str(JS_ENGINE))});"
            f"const eng = new fp.FinePrintEngine(fs.readFileSync({json.dumps(str(FPT_PATH))}));"
            f"const lines = JSON.parse(fs.readFileSync({json.dumps(str(in_json))}, 'utf8'));"
            "eng.predict(lines[0]);"
            "const iters = 3;"
            "const t0 = performance.now();"
            "let acc = 0;"
            "for (let k = 0; k < iters; k++) { for (let i = 0; i < lines.length; i++) { acc += eng.predict(lines[i]).logits[0]; } }"
            "const ms = performance.now() - t0;"
            "const total = iters * lines.length;"
            "console.log(JSON.stringify({clauses: total, elapsed_ms: ms, us_per_clause: ms*1000/total, clauses_per_sec: total/(ms/1000), checksum: acc}));"
        )
        js_proc = subprocess.run(["node", "-e", node_code], capture_output=True, text=True, check=True)
        js_stats = json.loads(js_proc.stdout)

        # 3. Native Rust CLI (10 passes over 1,607 clauses)
        rs_proc = subprocess.run(
            [str(RUST_BIN), "--model", str(FPT_PATH), "--input", str(in_txt), "--benchmark", "10"],
            capture_output=True,
            text=True,
            check=True,
        )
        rs_stats = json.loads(rs_proc.stdout)

    # Also grab 3 real attention heatmap examples for fig3
    sample_specs = [
        ("Arbitration", 7, "Any dispute arising out of these terms shall be resolved exclusively by binding arbitration and you waive any right to participate in a class action."),
        ("Uni. Change", 2, "We reserve the right to modify or replace these terms at any time at our sole discretion without prior notice."),
        ("Liability", 0, "In no event shall the company be liable for any indirect, incidental, special, or consequential damages whatsoever."),
    ]
    attn_examples = []
    for label, cid, txt in sample_specs:
        r = eng.predict_one(txt)
        attn_examples.append(
            {
                "label": label,
                "class_id": cid,
                "text": txt,
                "prob": float(r["probs"][cid]),
                "tokens": r["tokens"],
                "weights": [float(w) for w in r["attn"][cid]],
            }
        )

    results = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    results["runtime_benchmarks"] = {
        "python_numpy": {
            "clauses": len(clean_lines),
            "elapsed_ms": round(py_s * 1000.0, 2),
            "us_per_clause": round(py_us, 2),
            "clauses_per_sec": round(len(clean_lines) / py_s, 1),
        },
        "pure_js_v8": {k: round(v, 2) if isinstance(v, float) else v for k, v in js_stats.items() if k != "checksum"},
        "native_rust": {k: round(v, 2) if isinstance(v, float) else v for k, v in rs_stats.items() if k != "checksum"},
    }
    results["attention_examples"] = attn_examples
    BENCH_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write compact meta.json for docs/index.html live stats bar
    meta = {
        "kb": results["export"]["total_kb"],
        "bytes": results["export"]["total_bytes"],
        "micro_f1": results["fineprint_tiny_int8"]["test_calibrated"]["lexglue_micro_f1"],
        "macro_f1": results["fineprint_tiny_int8"]["test_calibrated"]["lexglue_macro_f1"],
        "unfair8_macro_f1": results["fineprint_tiny_int8"]["test_calibrated"]["unfair8_macro_f1"],
        "js_us_per_clause": results["runtime_benchmarks"]["pure_js_v8"]["us_per_clause"],
        "rust_us_per_clause": results["runtime_benchmarks"]["native_rust"]["us_per_clause"],
    }
    (PROJECT_ROOT / "docs" / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Python/NumPy: {py_us:.1f} us/clause ({len(clean_lines)/py_s:.0f} clauses/s)")
    print(f"Pure JS (V8): {js_stats['us_per_clause']:.1f} us/clause ({js_stats['clauses_per_sec']:.0f} clauses/s)")
    print(f"Native Rust : {rs_stats['us_per_clause']:.1f} us/clause ({rs_stats['clauses_per_sec']:.0f} clauses/s)")


if __name__ == "__main__":
    main()
