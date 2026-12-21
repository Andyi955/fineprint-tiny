"""Official LexGLUE unfair_tos (CC BY 4.0) dataset loader and exact metrics.

Dataset citation:
- Lippi et al. (2019), CLAUDETTE: An Automated Detector of Potentially Unfair
  Clauses in Online Terms of Service. Artificial Intelligence and Law 27, 117-139.
- Chalkidis et al. (2022), LexGLUE: A Benchmark Dataset for Legal Language
  Understanding in English. ACL 2022 (coastalcph/lex_glue, config: unfair_tos).
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

PARQUET_URLS: Dict[str, str] = {
    "train": (
        "https://huggingface.co/datasets/coastalcph/lex_glue/resolve/"
        "refs%2Fconvert%2Fparquet/unfair_tos/train/0000.parquet"
    ),
    "validation": (
        "https://huggingface.co/datasets/coastalcph/lex_glue/resolve/"
        "refs%2Fconvert%2Fparquet/unfair_tos/validation/0000.parquet"
    ),
    "test": (
        "https://huggingface.co/datasets/coastalcph/lex_glue/resolve/"
        "refs%2Fconvert%2Fparquet/unfair_tos/test/0000.parquet"
    ),
}

EXPECTED_COUNTS: Dict[str, int] = {
    "train": 5532,
    "validation": 2275,
    "test": 1607,
}

CLASS_NAMES: List[str] = [
    "Limitation of liability",
    "Unilateral termination",
    "Unilateral change",
    "Content removal",
    "Contract by using",
    "Choice of law",
    "Jurisdiction",
    "Arbitration",
]

CLASS_SHORT_NAMES: List[str] = [
    "Liability",
    "Termination",
    "Uni. Change",
    "Content Rem.",
    "Use = Agree",
    "Choice of Law",
    "Jurisdiction",
    "Arbitration",
]

PLAIN_ENGLISH: List[str] = [
    "Tries to cap or erase the company's legal responsibility if their service harms you or loses your data.",
    "Lets the company close or suspend your account at any time, sometimes without a reason or advance notice.",
    "Allows the company to rewrite these rules whenever it wants, even unilaterally after you signed up.",
    "Gives the company broad power to delete or hide content you posted, often without warning or appeal.",
    "Claims that simply visiting or using the site binds you to the full contract, even without clicking Agree.",
    "Forces disputes to be decided under a specific state or country's laws, which may weaken your local consumer rights.",
    "Requires any lawsuit to be filed in courts chosen by the company, often far from where you live.",
    "Forces you into private arbitration instead of public court — and often blocks class-action lawsuits.",
]


def download_unfair_tos(data_dir: Path | None = None, force: bool = False) -> Dict[str, Path]:
    """Download and cache the official CC BY 4.0 parquet splits."""
    out_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for split, url in PARQUET_URLS.items():
        path = out_dir / f"unfair_tos_{split}.parquet"
        if force or not path.exists() or path.stat().st_size < 1000:
            req = urllib.request.Request(url, headers={"User-Agent": "FinePrintTiny/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                path.write_bytes(resp.read())
        paths[split] = path
    return paths


def load_unfair_tos(
    data_dir: Path | None = None,
) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Return {split: (texts, y_multihot_uint8[N, 8])} and verify official counts."""
    import pyarrow.parquet as pq

    paths = download_unfair_tos(data_dir=data_dir)
    splits: Dict[str, Tuple[List[str], np.ndarray]] = {}
    for split, path in paths.items():
        table = pq.read_table(path)
        meta_raw = table.schema.metadata.get(b"huggingface") if table.schema.metadata else None
        if meta_raw:
            meta = json.loads(meta_raw)
            names = meta["info"]["features"]["labels"]["feature"]["names"]
            if names != CLASS_NAMES:
                raise ValueError(f"Unexpected class names in {split}: {names}")
        texts = table["text"].to_pylist()
        label_lists = table["labels"].to_pylist()
        if len(texts) != EXPECTED_COUNTS[split]:
            raise ValueError(
                f"Expected {EXPECTED_COUNTS[split]} rows for {split}, got {len(texts)}"
            )
        y = np.zeros((len(texts), len(CLASS_NAMES)), dtype=np.int32)
        for i, ls in enumerate(label_lists):
            for c in ls:
                y[i, int(c)] = 1
        splits[split] = (texts, y)
    return splits


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom > 0 else 0.0


def compute_lexglue_metrics(y_true_8: np.ndarray, y_pred_8: np.ndarray) -> Dict[str, object]:
    """Compute exact LexGLUE 9-class (col 8 = fair/none) + strict 8-class unfair metrics.

    Matches `coastalcph/lex-glue/experiments/unfair_tos.py:compute_metrics` verbatim.
    """
    yt8 = np.asarray(y_true_8, dtype=np.int32)
    yp8 = np.asarray(y_pred_8, dtype=np.int32)
    assert yt8.shape == yp8.shape and yt8.shape[1] == 8

    # Exact LexGLUE 9-column augmentation (column 8 = "none / fair")
    yt9 = np.zeros((yt8.shape[0], 9), dtype=np.int32)
    yt9[:, :-1] = yt8
    yt9[:, -1] = (np.sum(yt8, axis=1) == 0).astype(np.int32)

    yp9 = np.zeros((yp8.shape[0], 9), dtype=np.int32)
    yp9[:, :-1] = yp8
    yp9[:, -1] = (np.sum(yp8, axis=1) == 0).astype(np.int32)

    per_class_9 = [_binary_f1(yt9[:, c], yp9[:, c]) for c in range(9)]
    per_class_8 = per_class_9[:8]

    def micro(a: np.ndarray, b: np.ndarray) -> float:
        tp = int(np.sum((a == 1) & (b == 1)))
        fp = int(np.sum((a == 0) & (b == 1)))
        fn = int(np.sum((a == 1) & (b == 0)))
        denom = 2 * tp + fp + fn
        return float((2 * tp) / denom) if denom > 0 else 0.0

    # Binary "any unfair clause" precision/recall/F1
    yt_any = (np.sum(yt8, axis=1) > 0).astype(np.int32)
    yp_any = (np.sum(yp8, axis=1) > 0).astype(np.int32)
    any_tp = int(np.sum((yt_any == 1) & (yp_any == 1)))
    any_fp = int(np.sum((yt_any == 0) & (yp_any == 1)))
    any_fn = int(np.sum((yt_any == 1) & (yp_any == 0)))
    any_prec = any_tp / (any_tp + any_fp) if (any_tp + any_fp) > 0 else 0.0
    any_rec = any_tp / (any_tp + any_fn) if (any_tp + any_fn) > 0 else 0.0

    return {
        "lexglue_micro_f1": micro(yt9, yp9),
        "lexglue_macro_f1": float(np.mean(per_class_9)),
        "unfair8_micro_f1": micro(yt8, yp8),
        "unfair8_macro_f1": float(np.mean(per_class_8)),
        "any_unfair_f1": _binary_f1(yt_any, yp_any),
        "any_unfair_precision": float(any_prec),
        "any_unfair_recall": float(any_rec),
        "fair_f1": per_class_9[8],
        "per_class_f1": {CLASS_NAMES[c]: per_class_8[c] for c in range(8)},
        "per_class_support": {CLASS_NAMES[c]: int(np.sum(yt8[:, c])) for c in range(8)},
    }


def tune_thresholds(
    probs: np.ndarray,
    y_true: np.ndarray,
    grid: np.ndarray | None = None,
) -> np.ndarray:
    """Tune per-class probability thresholds strictly on validation set."""
    if grid is None:
        grid = np.linspace(0.15, 0.85, 71)
    best_thr = np.full(y_true.shape[1], 0.5, dtype=np.float32)
    for c in range(y_true.shape[1]):
        best_f1 = -1.0
        yt = y_true[:, c]
        pc = probs[:, c]
        for t in grid:
            f1 = _binary_f1(yt, (pc >= t).astype(np.int32))
            if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and abs(t - 0.5) < abs(best_thr[c] - 0.5)):
                best_f1 = f1
                best_thr[c] = float(t)
    return best_thr


if __name__ == "__main__":
    splits = load_unfair_tos()
    for name, (texts, y) in splits.items():
        print(f"{name:10s}: {len(texts):4d} rows, unfair={int((y.sum(axis=1)>0).sum()):4d}, counts={y.sum(axis=0).tolist()}")
