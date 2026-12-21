"""Train TF-IDF linear baseline and 5-fold OOF Legal-BERT teacher on RTX 5080.

Strictly zero leakage:
- All vocabulary fitting, model training, and 5-fold OOF generation happen ONLY on `train` (5,532).
- Hyperparameters and thresholds are selected ONLY on `validation` (2,275).
- `test` (1,607) logits are saved cleanly for the single final evaluation script.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from fineprint_tiny.data import (
    CLASS_NAMES,
    PROJECT_ROOT,
    compute_lexglue_metrics,
    load_unfair_tos,
    tune_thresholds,
)

MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
BENCH_DIR = PROJECT_ROOT / "benchmarks"


def make_multilabel_folds(y: np.ndarray, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Greedy balanced iterative stratification strictly inside train."""
    rng = np.random.default_rng(seed)
    n, c = y.shape
    folds = np.full(n, -1, dtype=np.int32)
    fold_cls = np.zeros((n_folds, c), dtype=np.int32)
    fold_cnt = np.zeros(n_folds, dtype=np.int32)

    # Order indices by rarest positive label first, then fair examples
    cls_counts = y.sum(axis=0)
    unassigned = np.ones(n, dtype=bool)
    order = []
    # Assign multi-label / rare-class rows first
    pos_indices = np.where(y.sum(axis=1) > 0)[0]
    rng.shuffle(pos_indices)
    pos_sorted = sorted(
        pos_indices.tolist(),
        key=lambda i: min(cls_counts[k] for k in range(c) if y[i, k] == 1),
    )
    for i in pos_sorted:
        rare_c = min((k for k in range(c) if y[i, k] == 1), key=lambda k: cls_counts[k])
        target_f = int(np.argmin(fold_cls[:, rare_c] + 1e-4 * fold_cnt))
        folds[i] = target_f
        fold_cls[target_f] += y[i]
        fold_cnt[target_f] += 1
        unassigned[i] = False

    rem = np.where(unassigned)[0]
    rng.shuffle(rem)
    for i in rem:
        target_f = int(np.argmin(fold_cnt))
        folds[i] = target_f
        fold_cnt[target_f] += 1

    assert np.all(folds >= 0)
    return folds


def run_tfidf_baseline(splits, folds: np.ndarray) -> dict:
    """Fit word(1-2)+char_wb(3-5) TF-IDF + LogisticRegression strictly on train."""
    t0 = time.time()
    tr_x, tr_y = splits["train"]
    va_x, va_y = splits["validation"]
    te_x, te_y = splits["test"]

    def make_vec():
        return FeatureUnion(
            [
                ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=40000)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=50000)),
            ]
        )

    # Full-train fit
    vec = make_vec()
    X_tr = vec.fit_transform(tr_x)
    X_va = vec.transform(va_x)
    X_te = vec.transform(te_x)

    # Tune C on validation Macro-F1 (no peeking at test)
    best_c, best_val_macro = 4.0, -1.0
    for c_val in [2.0, 4.0, 8.0, 12.0]:
        va_logits_tmp = np.zeros((len(va_x), 8), dtype=np.float32)
        for k in range(8):
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000)
            clf.fit(X_tr, tr_y[:, k])
            va_logits_tmp[:, k] = clf.decision_function(X_va)
        thr_tmp = tune_thresholds(expit(va_logits_tmp), va_y)
        m_tmp = compute_lexglue_metrics(va_y, (expit(va_logits_tmp) >= thr_tmp).astype(np.int32))
        if m_tmp["lexglue_macro_f1"] > best_val_macro:
            best_val_macro = m_tmp["lexglue_macro_f1"]
            best_c = c_val

    va_logits = np.zeros((len(va_x), 8), dtype=np.float32)
    te_logits = np.zeros((len(te_x), 8), dtype=np.float32)
    for k in range(8):
        clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000)
        clf.fit(X_tr, tr_y[:, k])
        va_logits[:, k] = clf.decision_function(X_va)
        te_logits[:, k] = clf.decision_function(X_te)

    # OOF TF-IDF logits strictly inside train
    tr_oof_logits = np.zeros((len(tr_x), 8), dtype=np.float32)
    for f in range(5):
        idx_tr = np.where(folds != f)[0]
        idx_ho = np.where(folds == f)[0]
        fv = make_vec()
        Xf_tr = fv.fit_transform([tr_x[i] for i in idx_tr])
        Xf_ho = fv.transform([tr_x[i] for i in idx_ho])
        for k in range(8):
            clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000)
            clf.fit(Xf_tr, tr_y[idx_tr, k])
            tr_oof_logits[idx_ho, k] = clf.decision_function(Xf_ho)

    # Measure serialized dense-ish vocab+coef size estimate (uncompressed linear baseline)
    n_feats = X_tr.shape[1]
    est_kb = (n_feats * 8 * 4) / 1024.0

    thr = tune_thresholds(expit(va_logits), va_y)
    val_m_05 = compute_lexglue_metrics(va_y, (expit(va_logits) >= 0.5).astype(np.int32))
    val_m_thr = compute_lexglue_metrics(va_y, (expit(va_logits) >= thr).astype(np.int32))
    te_m_05 = compute_lexglue_metrics(te_y, (expit(te_logits) >= 0.5).astype(np.int32))
    te_m_thr = compute_lexglue_metrics(te_y, (expit(te_logits) >= thr).astype(np.int32))

    print(
        f"[TF-IDF+LR C={best_c}] ({time.time()-t0:.1f}s, {n_feats} feats, ~{est_kb:.0f} KB weights) "
        f"val(0.5): u={val_m_05['lexglue_micro_f1']:.4f} m={val_m_05['lexglue_macro_f1']:.4f} | "
        f"val(cal): u={val_m_thr['lexglue_micro_f1']:.4f} m={val_m_thr['lexglue_macro_f1']:.4f} | "
        f"test(cal): u={te_m_thr['lexglue_micro_f1']:.4f} m={te_m_thr['lexglue_macro_f1']:.4f}",
        flush=True,
    )
    return {
        "best_C": best_c,
        "num_features": int(n_feats),
        "weights_fp32_kb": round(est_kb, 1),
        "thresholds": thr.tolist(),
        "val_05": val_m_05,
        "val_calibrated": val_m_thr,
        "test_05": te_m_05,
        "test_calibrated": te_m_thr,
        "tr_oof_logits": tr_oof_logits,
        "va_logits": va_logits,
        "te_logits": te_logits,
    }


class ClauseDataset(Dataset):
    def __init__(self, enc, labels=None):
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


@torch.no_grad()
def predict_logits(model, loader, device, amp_dtype) -> np.ndarray:
    model.eval()
    outs = []
    for batch in loader:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(input_ids=ids, attention_mask=mask).logits
        outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device: {device} | AMP dtype: {amp_dtype}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    splits = load_unfair_tos()
    tr_x, tr_y = splits["train"]
    va_x, va_y = splits["validation"]
    te_x, te_y = splits["test"]

    folds = make_multilabel_folds(tr_y, n_folds=5, seed=42)
    tfidf_res = run_tfidf_baseline(splits, folds)

    print(f"\nLoading tokenizer & tokenizing for {MODEL_NAME}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    max_len = 160
    enc_tr = tok(tr_x, padding=False, truncation=True, max_length=max_len)
    enc_va = tok(va_x, padding=True, truncation=True, max_length=max_len)
    enc_te = tok(te_x, padding=True, truncation=True, max_length=max_len)

    def collate_dynamic(batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        # Round up to multiple of 8 for tensor cores
        max_l = ((max_l + 7) // 8) * 8
        bs = len(batch)
        ids = torch.zeros((bs, max_l), dtype=torch.long)
        mask = torch.zeros((bs, max_l), dtype=torch.long)
        has_y = "labels" in batch[0]
        ys = torch.zeros((bs, 8), dtype=torch.float32) if has_y else None
        for i, item in enumerate(batch):
            L = len(item["input_ids"])
            ids[i, :L] = item["input_ids"]
            mask[i, :L] = item["attention_mask"]
            if has_y:
                ys[i] = item["labels"]
        out = {"input_ids": ids, "attention_mask": mask}
        if has_y:
            out["labels"] = ys
        return out

    va_loader = DataLoader(ClauseDataset(enc_va), batch_size=256, shuffle=False)
    te_loader = DataLoader(ClauseDataset(enc_te), batch_size=256, shuffle=False)

    tr_oof_logits = np.zeros((len(tr_x), 8), dtype=np.float32)
    va_fold_logits = np.zeros((5, len(va_x), 8), dtype=np.float32)
    te_fold_logits = np.zeros((5, len(te_x), 8), dtype=np.float32)
    fold_val_macros = []

    t_all = time.time()
    epochs = 6
    batch_size = 64
    lr = 4.0e-5

    for f in range(5):
        t_f = time.time()
        idx_tr = np.where(folds != f)[0]
        idx_ho = np.where(folds == f)[0]

        sub_tr_enc = {k: [v[i] for i in idx_tr] for k, v in enc_tr.items() if k in ("input_ids", "attention_mask")}
        sub_ho_enc = {k: [v[i] for i in idx_ho] for k, v in enc_tr.items() if k in ("input_ids", "attention_mask")}

        tr_loader = DataLoader(ClauseDataset(sub_tr_enc, tr_y[idx_tr]), batch_size=batch_size, shuffle=True, collate_fn=collate_dynamic)
        ho_loader = DataLoader(ClauseDataset(sub_ho_enc), batch_size=256, shuffle=False, collate_fn=collate_dynamic)

        # Mild class weighting prevents all-negative saddle point on rare classes
        pos_cnt = tr_y[idx_tr].sum(axis=0).astype(np.float32)
        neg_cnt = len(idx_tr) - pos_cnt
        pw = np.power(neg_cnt / np.maximum(pos_cnt, 1.0), 0.45).clip(1.0, 4.0)

        # Guard against rare unlucky init collapse
        for attempt in range(2):
            torch.manual_seed(100 + f + 1000 * attempt)
            np.random.seed(100 + f + 1000 * attempt)

            model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME,
                num_labels=8,
                problem_type="multi_label_classification",
                local_files_only=True,
                use_kernels=False,
            ).to(device)
            if hasattr(model, "set_use_kernels"):
                try:
                    model.set_use_kernels(False)
                except Exception:
                    pass

            opt = torch.optim.AdamW(model.parameters(), lr=lr * (0.75 if attempt else 1.0), weight_decay=0.01)
            total_steps = len(tr_loader) * epochs
            sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device))

            best_ho_macro = -1.0
            best_state = None
            for ep in range(epochs):
                model.train()
                for batch in tr_loader:
                    opt.zero_grad(set_to_none=True)
                    ids = batch["input_ids"].to(device, non_blocking=True)
                    mask = batch["attention_mask"].to(device, non_blocking=True)
                    yb = batch["labels"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        logits = model(input_ids=ids, attention_mask=mask).logits
                        loss = criterion(logits, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()

                ho_l = predict_logits(model, ho_loader, device, amp_dtype)
                ho_p = expit(ho_l)
                ho_m = compute_lexglue_metrics(tr_y[idx_ho], (ho_p >= 0.5).astype(np.int32))
                if ho_m["lexglue_macro_f1"] > best_ho_macro:
                    best_ho_macro = ho_m["lexglue_macro_f1"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if best_ho_macro >= 0.65:
                break
            print(f"  Fold {f} attempt {attempt} low macro={best_ho_macro:.4f}, retrying...", flush=True)
            del model, opt, sched, best_state

        model.load_state_dict(best_state)
        ho_l = predict_logits(model, ho_loader, device, amp_dtype)
        va_l = predict_logits(model, va_loader, device, amp_dtype)
        te_l = predict_logits(model, te_loader, device, amp_dtype)

        tr_oof_logits[idx_ho] = ho_l
        va_fold_logits[f] = va_l
        te_fold_logits[f] = te_l

        vm = compute_lexglue_metrics(va_y, (expit(va_l) >= 0.5).astype(np.int32))
        fold_val_macros.append(vm["lexglue_macro_f1"])
        print(
            f"  Fold {f}/4 ({time.time()-t_f:.1f}s): OOF m={best_ho_macro:.4f} | "
            f"val u={vm['lexglue_micro_f1']:.4f} m={vm['lexglue_macro_f1']:.4f}",
            flush=True,
        )
        del model, opt, sched, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    va_ens = va_fold_logits.mean(axis=0)
    te_ens = te_fold_logits.mean(axis=0)

    thr_ens = tune_thresholds(expit(va_ens), va_y)
    oof_m = compute_lexglue_metrics(tr_y, (expit(tr_oof_logits) >= 0.5).astype(np.int32))
    va_m05 = compute_lexglue_metrics(va_y, (expit(va_ens) >= 0.5).astype(np.int32))
    va_mcal = compute_lexglue_metrics(va_y, (expit(va_ens) >= thr_ens).astype(np.int32))
    te_m05 = compute_lexglue_metrics(te_y, (expit(te_ens) >= 0.5).astype(np.int32))
    te_mcal = compute_lexglue_metrics(te_y, (expit(te_ens) >= thr_ens).astype(np.int32))

    # Measure single Legal-BERT avg test score (0.5 thr) for fair comparison table
    single_te_u = []
    single_te_m = []
    for f in range(5):
        sm = compute_lexglue_metrics(te_y, (expit(te_fold_logits[f]) >= 0.5).astype(np.int32))
        single_te_u.append(sm["lexglue_micro_f1"])
        single_te_m.append(sm["lexglue_macro_f1"])

    print(
        f"\n[Legal-BERT 5-Fold Teacher] ({time.time()-t_all:.1f}s total)\n"
        f"  OOF train(0.5): u={oof_m['lexglue_micro_f1']:.4f} m={oof_m['lexglue_macro_f1']:.4f}\n"
        f"  Val ens(0.5):   u={va_m05['lexglue_micro_f1']:.4f} m={va_m05['lexglue_macro_f1']:.4f}\n"
        f"  Val ens(cal):   u={va_mcal['lexglue_micro_f1']:.4f} m={va_mcal['lexglue_macro_f1']:.4f}\n"
        f"  Test single avg(0.5): u={np.mean(single_te_u):.4f} m={np.mean(single_te_m):.4f}\n"
        f"  Test ens(0.5):  u={te_m05['lexglue_micro_f1']:.4f} m={te_m05['lexglue_macro_f1']:.4f}\n"
        f"  Test ens(cal):  u={te_mcal['lexglue_micro_f1']:.4f} m={te_mcal['lexglue_macro_f1']:.4f}",
        flush=True,
    )

    np.savez_compressed(
        CKPT_DIR / "teacher_oof_logits.npz",
        train_oof_logits=tr_oof_logits,
        val_logits=va_ens,
        test_logits=te_ens,
        val_fold_logits=va_fold_logits,
        test_fold_logits=te_fold_logits,
        tfidf_train_oof_logits=tfidf_res["tr_oof_logits"],
        tfidf_val_logits=tfidf_res["va_logits"],
        tfidf_test_logits=tfidf_res["te_logits"],
        folds=folds,
    )

    summary = {
        "teacher_model": MODEL_NAME,
        "teacher_size_mb": 438.0,
        "teacher_params_m": 109.5,
        "folds": 5,
        "oof_train_05": oof_m,
        "val_ens_05": va_m05,
        "val_ens_calibrated": va_mcal,
        "test_single_avg_05": {
            "lexglue_micro_f1": float(np.mean(single_te_u)),
            "lexglue_macro_f1": float(np.mean(single_te_m)),
        },
        "test_ens_05": te_m05,
        "test_ens_calibrated": te_mcal,
        "thresholds": thr_ens.tolist(),
        "tfidf_linear": {
            k: v
            for k, v in tfidf_res.items()
            if k not in ("tr_oof_logits", "va_logits", "te_logits")
        },
    }
    (BENCH_DIR / "teacher_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {CKPT_DIR / 'teacher_oof_logits.npz'} and {BENCH_DIR / 'teacher_results.json'}", flush=True)


if __name__ == "__main__":
    main()
