"""Comprehensive unit, dataset, size, attention, and 3-way parity tests."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from fineprint_tiny.data import (
    CLASS_NAMES,
    EXPECTED_COUNTS,
    PROJECT_ROOT,
    compute_lexglue_metrics,
    load_unfair_tos,
)
from fineprint_tiny.quantize import NumpyFinePrintEngine
from fineprint_tiny.tokenizer import fnv1a_32, normalize_text, split_clauses, tokenize_words

FPT_PATH = PROJECT_ROOT / "models" / "fineprint_tiny_v1.fpt"
JS_ENGINE = PROJECT_ROOT / "js" / "fineprint-engine.js"
RUST_BIN = PROJECT_ROOT / "rust" / "target" / "release" / (
    "fineprint-scan.exe" if (PROJECT_ROOT / "rust" / "target" / "release" / "fineprint-scan.exe").exists() else "fineprint-scan"
)

ADVERSARIAL_CLAUSES = [
    "",
    "   ",
    "We\u2019re \u201cNOT\u201d liable for any indirect, incidental, or consequential damages whatsoever.",
    "By accessing or using our service, you agree to be bound by these Terms of Service.",
    "Any dispute arising out of these terms shall be resolved exclusively by binding arbitration and you waive your right to participate in a class action.",
    "We reserve the right to modify, suspend, or terminate your account at our sole discretion without prior notice.",
    "We may remove any user content that violates these guidelines at any time.",
    "These terms are governed by the laws of the State of Delaware, without regard to conflict of law provisions.",
    "All legal proceedings shall be brought exclusively in the courts located in Santa Clara County, California.",
    "Thank you for reading our open-source documentation. Contributions are welcome under the MIT License.",
    "Section 4.2 (a) " + "word " * 160 + "arbitration clause.",
]


def test_fnv1a_known_vectors():
    assert fnv1a_32("") == 2166136261
    assert fnv1a_32("a") == 0xE40C292C
    assert fnv1a_32("foobar") == 0xBF9CF968


def test_lexglue_metrics_exact_augmentation():
    # 2 fair rows (all zero) + 1 row class 0 + 1 row class 7
    yt = np.zeros((4, 8), dtype=np.int32)
    yt[2, 0] = 1
    yt[3, 7] = 1
    yp = yt.copy()
    m = compute_lexglue_metrics(yt, yp)
    assert m["lexglue_micro_f1"] == 1.0
    # Classes 1..6 have zero support -> zero_division=0, so 3 active out of 9
    assert abs(m["lexglue_macro_f1"] - (3.0 / 9.0)) < 1e-9
    assert abs(m["unfair8_macro_f1"] - (2.0 / 8.0)) < 1e-9
    assert m["fair_f1"] == 1.0


def test_clause_splitter_preserves_abbreviations():
    doc = (
        "Welcome to Acme Inc. terms of service. "
        "By using this website, you agree to these terms. "
        "See Art. 5 of the EU directive; arbitration applies."
    )
    clauses = split_clauses(doc)
    assert len(clauses) >= 3
    assert any("Acme Inc." in c for c in clauses)


def test_model_file_under_500kb():
    assert FPT_PATH.exists(), f"Missing {FPT_PATH}"
    size = FPT_PATH.stat().st_size
    assert 50_000 < size < 500_000, f"Unexpected model size: {size} bytes"


def test_attention_simplex_and_explanations():
    eng = NumpyFinePrintEngine(FPT_PATH)
    res = eng.predict_one(
        "Any dispute shall be resolved by binding arbitration and you waive any class action."
    )
    attn = res["attn"]
    assert attn.shape == (8, len(res["tokens"]))
    sums = attn.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-5)
    assert np.all(attn >= 0.0)
    assert res["labels"][7] == 1, f"Expected Arbitration flag, probs={res['probs']}"


def _collect_test_texts():
    texts = list(ADVERSARIAL_CLAUSES)
    parquet_test = PROJECT_ROOT / "data" / "unfair_tos_test.parquet"
    if parquet_test.exists():
        splits = load_unfair_tos()
        assert len(splits["train"][0]) == EXPECTED_COUNTS["train"]
        assert len(splits["validation"][0]) == EXPECTED_COUNTS["validation"]
        assert len(splits["test"][0]) == EXPECTED_COUNTS["test"]
        te_x, te_y = splits["test"]
        # Pick 20 unfair + 20 fair real clauses deterministically
        unfair_idx = [i for i in range(len(te_x)) if te_y[i].sum() > 0][:20]
        fair_idx = [i for i in range(len(te_x)) if te_y[i].sum() == 0][:20]
        for i in unfair_idx + fair_idx:
            texts.append(te_x[i].replace("\n", " ").replace("\r", " "))
    return texts


def test_three_way_exact_parity():
    assert JS_ENGINE.exists()
    assert RUST_BIN.exists(), f"Build Rust binary first: {RUST_BIN}"

    eng = NumpyFinePrintEngine(FPT_PATH)
    # Fix accidental unicode escape typo in constant if any
    texts = [t.replace("\u0000", " ") for t in _collect_test_texts()]
    # Normalize unicode quote in adversarial sample safely
    texts = [t.replace("{201d}", "") for t in texts]

    py_logits = []
    py_labels = []
    py_tokens = []
    for t in texts:
        r = eng.predict_one(t)
        py_logits.append(r["logits"])
        py_labels.append(r["labels"])
        py_tokens.append(r["tokens"])
    py_logits = np.stack(py_logits, axis=0)
    py_labels = np.stack(py_labels, axis=0)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_json = td_path / "inputs.json"
        in_txt = td_path / "inputs.txt"
        in_json.write_text(json.dumps(texts), encoding="utf-8")
        in_txt.write_text("\n".join(texts), encoding="utf-8")

        # 1. Pure JS (Node.js)
        node_script = (
            "const fs = require('fs');"
            f"const fp = require({json.dumps(str(JS_ENGINE))});"
            f"const buf = fs.readFileSync({json.dumps(str(FPT_PATH))});"
            "const eng = new fp.FinePrintEngine(buf);"
            f"const texts = JSON.parse(fs.readFileSync({json.dumps(str(in_json))}, 'utf8'));"
            "const out = texts.map(t => { const r = eng.predict(t); return {logits: r.logits, labels: r.labels, tokens: r.tokens}; });"
            "process.stdout.write(JSON.stringify(out));"
        )
        js_proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=True)
        js_out = json.loads(js_proc.stdout)
        js_logits = np.array([x["logits"] for x in js_out], dtype=np.float32)
        js_labels = np.array([x["labels"] for x in js_out], dtype=np.int32)
        for i, row in enumerate(js_out):
            assert row["tokens"] == py_tokens[i], f"JS token mismatch at row {i}"
        js_max_diff = float(np.max(np.abs(py_logits - js_logits)))
        assert js_max_diff < 1e-4, f"JS logit drift too large: {js_max_diff}"
        assert np.array_equal(py_labels, js_labels), "JS binary label mismatch!"

        # 2. Native Rust CLI
        rs_proc = subprocess.run(
            [str(RUST_BIN), "--model", str(FPT_PATH), "--input", str(in_txt), "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        rs_out = json.loads(rs_proc.stdout)
        rs_logits = np.array([x["logits"] for x in rs_out], dtype=np.float32)
        rs_labels = np.array([x["labels"] for x in rs_out], dtype=np.int32)
        for i, row in enumerate(rs_out):
            assert row["tokens"] == py_tokens[i], f"Rust token mismatch at row {i}"
        rs_max_diff = float(np.max(np.abs(py_logits - rs_logits)))
        assert rs_max_diff < 1e-4, f"Rust logit drift too large: {rs_max_diff}"
        assert np.array_equal(py_labels, rs_labels), "Rust binary label mismatch!"
