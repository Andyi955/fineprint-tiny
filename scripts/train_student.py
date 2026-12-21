"""Train, distill, QAT-finetune, quantize, and evaluate FinePrint-Tiny FPT2 (<380 KB INT8).

Two-Stage Residual Distillation (strictly zero leakage):
  - All vocab fitting, u32 lexical key pruning, IDF, Stage 1 Path B fitting, and Stage 2
    Path A+B residual distillation happen ONLY on `train` (5,532).
  - Hyperparameters, checkpoint selection, and per-class thresholds tuned ONLY on `validation` (2,275).
  - `test` (1,607) evaluated strictly ONCE at the end on the locked winning model.
"""

from __future__ import annotations

import copy
import json
import time
import warnings
from pathlib import Path
from typing import Dict, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge

from fineprint_tiny.data import (
    CLASS_NAMES,
    PROJECT_ROOT,
    compute_lexglue_metrics,
    load_unfair_tos,
    tune_thresholds,
)
from fineprint_tiny.model import FinePrintTiny
from fineprint_tiny.quantize import NumpyFinePrintEngine, export_fpt, quantize_idf_u8
from fineprint_tiny.tokenizer import FinePrintTokenizer

CKPT_DIR = PROJECT_ROOT / "checkpoints"
MODEL_DIR = PROJECT_ROOT / "models"
BENCH_DIR = PROJECT_ROOT / "benchmarks"


def build_dense_lex_tensor(enc: Dict[str, np.ndarray], lex_dim: int, device: torch.device) -> torch.Tensor:
    n = int(enc["num_samples"][0])
    mat = np.zeros((n, lex_dim), dtype=np.float32)
    mat[enc["lex_rows"], enc["lex_cols"]] = enc["lex_vals"]
    return torch.from_numpy(mat).to(device)


def build_sparse_lex_csr(enc: Dict[str, np.ndarray], lex_dim: int) -> sparse.csr_matrix:
    n = int(enc["num_samples"][0])
    return sparse.csr_matrix(
        (enc["lex_vals"], (enc["lex_rows"], enc["lex_cols"])),
        shape=(n, lex_dim),
        dtype=np.float32,
    )


def make_gpu_tensors(enc: Dict[str, np.ndarray], lex_dim: int, device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "word_ids": torch.from_numpy(enc["word_ids"]).to(device),
        "bigram_ids": torch.from_numpy(enc["bigram_ids"]).to(device),
        "char_ids": torch.from_numpy(enc["char_ids"]).to(device),
        "char_lens": torch.from_numpy(enc["char_lens"]).to(device),
        "seq_mask": torch.from_numpy(enc["seq_mask"]).to(device),
        "lex": build_dense_lex_tensor(enc, lex_dim, device),
    }


@torch.no_grad()
def forward_eval(model: FinePrintTiny, tensors: Dict[str, torch.Tensor], path_a_only: bool = False) -> np.ndarray:
    model.eval()
    logits = model(
        tensors["word_ids"],
        tensors["bigram_ids"],
        tensors["char_ids"],
        tensors["char_lens"],
        tensors["seq_mask"],
        tensors["lex"],
        path_a_only=path_a_only,
    )
    return logits.float().cpu().numpy()


def quantize_rows_np(w: np.ndarray) -> np.ndarray:
    sc = np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0
    return (np.clip(np.rint(w / sc[:, None]), -127.0, 127.0) * sc[:, None]).astype(np.float32)


def make_idf_dequant_tokenizer(tok: FinePrintTokenizer) -> FinePrintTokenizer:
    """Return a copy of tokenizer using the exact u8-quantized IDF vectors stored in FPT2."""
    iw_min, iw_s, iw_u8 = quantize_idf_u8(tok.idf_w)
    ic_min, ic_s, ic_u8 = quantize_idf_u8(tok.idf_c)
    iw_dq = (iw_min + iw_u8.astype(np.float32) * iw_s).astype(np.float32)
    ic_dq = (ic_min + ic_u8.astype(np.float32) * ic_s).astype(np.float32)
    return FinePrintTokenizer(
        vocab=tok.vocab,
        v_char=tok.v_char,
        max_len=tok.max_len,
        lex_w_keys=tok.lex_w_keys,
        lex_c_keys=tok.lex_c_keys,
        idf_w=iw_dq,
        idf_c=ic_dq,
    )


def fit_stage1_path_b(
    X_tr: sparse.csr_matrix,
    X_va: sparse.csr_matrix,
    tr_y: np.ndarray,
    va_y: np.ndarray,
    teacher_oof: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, dict, np.ndarray, np.ndarray]:
    """Fit Path B using balanced-LR + Ridge-distilled Legal-BERT OOF logits."""
    n_cls = tr_y.shape[1]
    dim = X_tr.shape[1]
    W_lr = np.zeros((n_cls, dim), dtype=np.float32)
    B_lr = np.zeros(n_cls, dtype=np.float32)
    for c in range(n_cls):
        clf = LogisticRegression(alpha=1.0 / 12.0, class_weight="balanced", max_iter=600)
        clf.fit(X_tr, tr_y[:, c])
        W_lr[c] = clf.coef_[0]
        B_lr[c] = clf.intercept_[0]

    best_score = -1.0
    best_w, best_b, best_info = W_lr.copy(), B_lr.copy(), {}
    for alpha_r in [0.4, 0.7, 1.0, 1.5, 2.5]:
        rdg = Ridge(alpha=alpha_r, solver="lsqr", max_iter=600).fit(X_tr, teacher_oof)
        W_kd = rdg.coef_.astype(np.float32)
        B_kd = rdg.intercept_.astype(np.float32)
        for lam in [0.0, 0.25, 0.35, 0.45, 0.50, 0.55]:
            Wc = lam * W_kd + (1.0 - lam) * W_lr
            Bc = lam * B_kd + (1.0 - lam) * B_lr
            Wq = quantize_rows_np(Wc)
            vpq = expit(X_va @ Wq.T + Bc)
            thr = tune_thresholds(vpq, va_y)
            m = compute_lexglue_metrics(va_y, (vpq >= thr).astype(np.int32))
            sc = m["lexglue_macro_f1"] + 0.25 * m["lexglue_micro_f1"]
            if sc > best_score:
                best_score = sc
                best_w, best_b = Wc.copy(), Bc.copy()
                best_info = {
                    "alpha_ridge": alpha_r,
                    "lambda_kd": lam,
                    "val_int8_micro": m["lexglue_micro_f1"],
                    "val_int8_macro": m["lexglue_macro_f1"],
                    "val_int8_8c_macro": m["unfair8_macro_f1"],
                }
    return best_w, best_b, best_info, W_lr, B_lr


def train_stage2_joint(
    cfg: dict,
    init_lex_w: np.ndarray,
    init_lex_b: np.ndarray,
    tr_t: Dict[str, torch.Tensor],
    va_t: Dict[str, torch.Tensor],
    tr_y: np.ndarray,
    va_y: np.ndarray,
    teacher_tr_logits: np.ndarray,
    device: torch.device,
    seed: int = 42,
    path_a_only: bool = False,
    use_kd: bool = True,
) -> Tuple[FinePrintTiny, float, np.ndarray, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = FinePrintTiny(
        v_word=cfg["v_word"],
        v_char=cfg["v_char"],
        d_word=cfg["d_word"],
        d_char=cfg["d_char"],
        d_hidden=cfg["d_hidden"],
        d_mlp=cfg["d_mlp"],
        k_lex_w=cfg["k_lex_w"],
        k_lex_c=cfg["k_lex_c"],
        num_classes=8,
        max_len=cfg["max_len"],
        dropout=cfg["dropout"],
        tok_dropout=cfg["tok_dropout"],
    ).to(device)

    with torch.no_grad():
        if not path_a_only:
            model.lex_w.copy_(torch.from_numpy(init_lex_w).to(device))
            model.lex_b.copy_(torch.from_numpy(init_lex_b).to(device))
        else:
            model.lex_w.zero_()
            model.lex_b.zero_()

    n = tr_y.shape[0]
    y_t = torch.from_numpy(tr_y.astype(np.float32)).to(device)
    t_logits = torch.from_numpy(teacher_tr_logits.astype(np.float32)).to(device)

    pos_cnt = tr_y.sum(axis=0).astype(np.float32)
    neg_cnt = n - pos_cnt
    pw = np.power(neg_cnt / np.maximum(pos_cnt, 1.0), cfg["pos_pow"]).clip(1.0, cfg["pos_cap"])
    pw_t = torch.from_numpy(pw).to(device)

    path_a_w = [model.conv3_w, model.conv5_w, model.pw_w, model.skip_w, model.attn_q, model.head_w1, model.head_w2]
    emb_p = [model.e_word, model.e_char]
    biases = [model.conv3_b, model.conv5_b, model.pw_b, model.skip_b, model.norm_gamma, model.norm_beta, model.head_b1, model.head_b2]

    param_groups = [
        {"params": emb_p, "lr": cfg["lr"], "weight_decay": cfg["wd_emb"]},
        {"params": path_a_w, "lr": cfg["lr"], "weight_decay": cfg["wd"]},
        {"params": biases, "lr": cfg["lr"], "weight_decay": 0.0},
    ]
    if not path_a_only:
        param_groups.append({"params": [model.lex_w], "lr": cfg["lr_lex"], "weight_decay": cfg["wd_lex"]})
        param_groups.append({"params": [model.lex_b], "lr": cfg["lr_lex"], "weight_decay": 0.0})

    opt = torch.optim.AdamW(param_groups)
    epochs = cfg["epochs"]
    qat_start = cfg["qat_start"]
    bs = cfg["batch_size"]
    alpha = cfg["alpha"] if use_kd else 1.0
    temp = cfg["temp"]
    kd_scale = temp * temp
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg["lr"] * 0.03)

    # Record epoch 0 (exact Stage 1 Path B init!) as safe baseline
    model.qat_enabled = True
    va0 = forward_eval(model, va_t, path_a_only=path_a_only)
    va0_p = expit(va0)
    m0 = compute_lexglue_metrics(va_y, (va0_p >= tune_thresholds(va0_p, va_y)).astype(np.int32))
    best_score = m0["lexglue_macro_f1"] + 0.25 * m0["lexglue_micro_f1"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_va_logits = va0
    best_va_metrics = m0

    for ep in range(epochs):
        model.qat_enabled = ep >= qat_start
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(
                tr_t["word_ids"][idx],
                tr_t["bigram_ids"][idx],
                tr_t["char_ids"][idx],
                tr_t["char_lens"][idx],
                tr_t["seq_mask"][idx],
                tr_t["lex"][idx],
                path_a_only=path_a_only,
            )
            l_hard = F.binary_cross_entropy_with_logits(logits, y_t[idx], pos_weight=pw_t)
            if alpha < 1.0:
                soft_t = torch.sigmoid(t_logits[idx] / temp)
                l_kd = F.binary_cross_entropy_with_logits(logits / temp, soft_t) * kd_scale
                loss = alpha * l_hard + (1.0 - alpha) * l_kd
            else:
                loss = l_hard
            # Gentle L2 keeping Path A head conservative unless it genuinely improves loss
            loss = loss + cfg.get("seq_reg", 0.0) * (model.head_w2 * model.head_w2).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Check validation QAT score every epoch after warmup
        prev_q = model.qat_enabled
        model.qat_enabled = True
        va_l = forward_eval(model, va_t, path_a_only=path_a_only)
        model.qat_enabled = prev_q
        va_p = expit(va_l)
        m = compute_lexglue_metrics(va_y, (va_p >= tune_thresholds(va_p, va_y)).astype(np.int32))
        sc = m["lexglue_macro_f1"] + 0.25 * m["lexglue_micro_f1"]
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_va_logits = va_l
            best_va_metrics = m

    model.load_state_dict(best_state)
    model.qat_enabled = False
    return model, best_score, best_va_logits, best_va_metrics


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training FinePrint-Tiny FPT2 on {device}", flush=True)

    splits = load_unfair_tos()
    tr_x, tr_y = splits["train"]
    va_x, va_y = splits["validation"]
    te_x, te_y = splits["test"]

    td = np.load(CKPT_DIR / "teacher_oof_logits.npz")
    teacher_oof = td["train_oof_logits"].astype(np.float32)

    v_word, v_char, max_len = 2048, 2048, 128
    k_lex_w, k_lex_c = 8000, 8000
    d_word, d_char, d_hidden, d_mlp = 24, 12, 48, 24

    t0 = time.time()
    print(f"Fitting FPT2 tokenizer (v_word={v_word}, k_lex={k_lex_w}+{k_lex_c}) strictly on train...", flush=True)
    tok_raw = FinePrintTokenizer.fit(
        tr_x,
        tr_y,
        v_word=v_word,
        v_char=v_char,
        max_len=max_len,
        k_lex_w=k_lex_w,
        k_lex_c=k_lex_c,
    )
    # Use exact u8-quantized IDF vectors during training so JS/Rust/Python match 100%!
    tokenizer = make_idf_dequant_tokenizer(tok_raw)
    assert len(set(tokenizer.lex_w_keys)) == tokenizer.k_lex_w, "Word hash collision!"
    assert len(set(tokenizer.lex_c_keys)) == tokenizer.k_lex_c, "Char hash collision!"
    print(f"  Zero collisions verified ({tokenizer.k_lex_w}w + {tokenizer.k_lex_c}c) in {time.time()-t0:.2f}s", flush=True)

    tr_enc = tokenizer.encode_batch(tr_x)
    va_enc = tokenizer.encode_batch(va_x)
    te_enc = tokenizer.encode_batch(te_x)

    X_tr_lex = build_sparse_lex_csr(tr_enc, tokenizer.lex_dim)
    X_va_lex = build_sparse_lex_csr(va_enc, tokenizer.lex_dim)

    # --- Stage 1: Distilled Path B ---
    t1 = time.time()
    init_w, init_b, s1_info, W_lr_hard, B_lr_hard = fit_stage1_path_b(X_tr_lex, X_va_lex, tr_y, va_y, teacher_oof)
    print(
        f"[Stage 1 Path B] ({time.time()-t1:.1f}s) Ridge a={s1_info['alpha_ridge']} lam={s1_info['lambda_kd']} | "
        f"val INT8: u={s1_info['val_int8_micro']:.4f} m={s1_info['val_int8_macro']:.4f} (8c={s1_info['val_int8_8c_macro']:.4f})",
        flush=True,
    )

    tr_t = make_gpu_tensors(tr_enc, tokenizer.lex_dim, device)
    va_t = make_gpu_tensors(va_enc, tokenizer.lex_dim, device)
    te_t = make_gpu_tensors(te_enc, tokenizer.lex_dim, device)

    base_arch = dict(
        v_word=tokenizer.v_word,
        v_char=v_char,
        d_word=d_word,
        d_char=d_char,
        d_hidden=d_hidden,
        d_mlp=d_mlp,
        k_lex_w=tokenizer.k_lex_w,
        k_lex_c=tokenizer.k_lex_c,
        max_len=max_len,
    )

    ablation_log = [
        {
            "name": "path_b_distilled_only",
            "val_int8_micro": s1_info["val_int8_micro"],
            "val_int8_macro": s1_info["val_int8_macro"],
            "val_int8_8c_macro": s1_info["val_int8_8c_macro"],
        }
    ]

    # Ablation: Path A (Sequence CNN + 8-head Attention) alone
    pa_cfg = {
        **base_arch,
        "name": "path_a_only",
        "alpha": 0.30,
        "temp": 2.0,
        "lr": 3.5e-3,
        "lr_lex": 0.0,
        "wd": 1e-3,
        "wd_emb": 5e-4,
        "wd_lex": 0.0,
        "pos_pow": 0.30,
        "pos_cap": 2.5,
        "dropout": 0.25,
        "tok_dropout": 0.10,
        "epochs": 26,
        "qat_start": 18,
        "batch_size": 64,
        "seq_reg": 0.0,
    }
    _, _, _, pa_m = train_stage2_joint(pa_cfg, init_w, init_b, tr_t, va_t, tr_y, va_y, teacher_oof, device, seed=42, path_a_only=True)
    print(f"[Ablation path_a_only] val INT8: u={pa_m['lexglue_micro_f1']:.4f} m={pa_m['lexglue_macro_f1']:.4f}", flush=True)
    ablation_log.append(
        {
            "name": "path_a_only",
            "val_int8_micro": pa_m["lexglue_micro_f1"],
            "val_int8_macro": pa_m["lexglue_macro_f1"],
            "val_int8_8c_macro": pa_m["unfair8_macro_f1"],
        }
    )

    # Ablation: No-KD (hard-LR Path B + hard-BCE Path A)
    nk_cfg = {
        **base_arch,
        "name": "no_kd_joint",
        "alpha": 1.0,
        "temp": 1.0,
        "lr": 1.5e-3,
        "lr_lex": 2e-5,
        "wd": 2e-3,
        "wd_emb": 1e-3,
        "wd_lex": 1e-5,
        "pos_pow": 0.30,
        "pos_cap": 2.5,
        "dropout": 0.30,
        "tok_dropout": 0.10,
        "epochs": 18,
        "qat_start": 12,
        "batch_size": 64,
        "seq_reg": 1e-3,
    }
    _, _, _, nk_m = train_stage2_joint(nk_cfg, W_lr_hard, B_lr_hard, tr_t, va_t, tr_y, va_y, teacher_oof, device, seed=42, use_kd=False)
    print(f"[Ablation no_kd_joint] val INT8: u={nk_m['lexglue_micro_f1']:.4f} m={nk_m['lexglue_macro_f1']:.4f}", flush=True)
    ablation_log.append(
        {
            "name": "no_kd_joint",
            "val_int8_micro": nk_m["lexglue_micro_f1"],
            "val_int8_macro": nk_m["lexglue_macro_f1"],
            "val_int8_8c_macro": nk_m["unfair8_macro_f1"],
        }
    )

    # --- Stage 2: Joint Residual Distillation Sweep ---
    sweep = [
        {"name": "res_a035_T15_lr15", "alpha": 0.35, "temp": 1.5, "lr": 1.5e-3, "lr_lex": 4e-5, "wd": 2e-3, "wd_emb": 1e-3, "wd_lex": 1e-5, "pos_pow": 0.25, "pos_cap": 2.5, "dropout": 0.30, "tok_dropout": 0.12, "epochs": 24, "qat_start": 16, "batch_size": 64, "seq_reg": 2e-3},
        {"name": "res_a025_T20_lr20", "alpha": 0.25, "temp": 2.0, "lr": 2.0e-3, "lr_lex": 5e-5, "wd": 2e-3, "wd_emb": 1e-3, "wd_lex": 1e-5, "pos_pow": 0.20, "pos_cap": 2.0, "dropout": 0.30, "tok_dropout": 0.12, "epochs": 24, "qat_start": 16, "batch_size": 64, "seq_reg": 1e-3},
        {"name": "res_a045_T15_lr10", "alpha": 0.45, "temp": 1.5, "lr": 1.0e-3, "lr_lex": 3e-5, "wd": 3e-3, "wd_emb": 1e-3, "wd_lex": 1e-5, "pos_pow": 0.35, "pos_cap": 3.0, "dropout": 0.30, "tok_dropout": 0.12, "epochs": 24, "qat_start": 16, "batch_size": 64, "seq_reg": 3e-3},
        {"name": "res_frozen_B_a030", "alpha": 0.30, "temp": 1.5, "lr": 2.0e-3, "lr_lex": 0.0,  "wd": 2e-3, "wd_emb": 1e-3, "wd_lex": 0.0,  "pos_pow": 0.30, "pos_cap": 2.5, "dropout": 0.30, "tok_dropout": 0.12, "epochs": 24, "qat_start": 16, "batch_size": 64, "seq_reg": 2e-3},
    ]

    best_cfg = None
    best_model = None
    best_sc = -1.0
    for scfg in sweep:
        cfg = {**base_arch, **scfg}
        m_s, _, _, vm = train_stage2_joint(cfg, init_w, init_b, tr_t, va_t, tr_y, va_y, teacher_oof, device, seed=42)
        sc = vm["lexglue_macro_f1"] + 0.25 * vm["lexglue_micro_f1"]
        print(f"[{cfg['name']:18s}] val INT8: u={vm['lexglue_micro_f1']:.4f} m={vm['lexglue_macro_f1']:.4f} (8c={vm['unfair8_macro_f1']:.4f})", flush=True)
        ablation_log.append(
            {
                "name": cfg["name"],
                "val_int8_micro": vm["lexglue_micro_f1"],
                "val_int8_macro": vm["lexglue_macro_f1"],
                "val_int8_8c_macro": vm["unfair8_macro_f1"],
            }
        )
        if sc > best_sc:
            best_sc = sc
            best_cfg = copy.deepcopy(cfg)
            best_model = copy.deepcopy(m_s)

    # Multi-seed polish on winning config (strictly val INT8!)
    print(f"\nWinning config: {best_cfg['name']} — running 5 seeds on RTX 5080...", flush=True)
    winner_model = best_model
    winner_thr = None
    winner_val_fp = None
    winner_val_q = None
    winner_sc = -1.0

    for seed in [42, 123, 314, 777, 2026]:
        m_s, _, va_l_fp, vm_fp = train_stage2_joint(best_cfg, init_w, init_b, tr_t, va_t, tr_y, va_y, teacher_oof, device, seed=seed)
        tmp_fpt = CKPT_DIR / f"fpt2_seed_{seed}.fpt"
        thr_tmp = tune_thresholds(expit(va_l_fp), va_y)
        export_fpt(m_s, tokenizer, thr_tmp, tmp_fpt)
        eng = NumpyFinePrintEngine(tmp_fpt)
        _, va_p_q, _ = eng.predict_batch(va_x)
        thr_q = tune_thresholds(va_p_q, va_y)
        vm_q = compute_lexglue_metrics(va_y, (va_p_q >= thr_q).astype(np.int32))
        sc = vm_q["lexglue_macro_f1"] + 0.25 * vm_q["lexglue_micro_f1"]
        print(f"  seed={seed:4d}: val INT8 u={vm_q['lexglue_micro_f1']:.4f} m={vm_q['lexglue_macro_f1']:.4f} (8c={vm_q['unfair8_macro_f1']:.4f})", flush=True)
        if sc > winner_sc:
            winner_sc = sc
            winner_model = copy.deepcopy(m_s)
            winner_thr = thr_q
            winner_val_fp = vm_fp
            winner_val_q = vm_q

    fpt_path = MODEL_DIR / "fineprint_tiny_v1.fpt"
    export_info = export_fpt(winner_model, tokenizer, winner_thr, fpt_path)
    print(f"\nExported FPT2 model: {fpt_path} ({export_info['total_bytes']:,} bytes = {export_info['total_kb']} KB)", flush=True)

    # === SINGLE FINAL EVALUATION ON HELD-OUT TEST SET (1,607 clauses) ===
    va_l_fp = forward_eval(winner_model, va_t)
    thr_fp = tune_thresholds(expit(va_l_fp), va_y)
    te_l_fp = forward_eval(winner_model, te_t)
    te_p_fp = expit(te_l_fp)
    te_m_fp_cal = compute_lexglue_metrics(te_y, (te_p_fp >= thr_fp).astype(np.int32))
    te_m_fp_05 = compute_lexglue_metrics(te_y, (te_p_fp >= 0.5).astype(np.int32))

    eng = NumpyFinePrintEngine(fpt_path)
    t_lat = time.perf_counter()
    te_l_q, te_p_q, te_pred_q = eng.predict_batch(te_x)
    py_ms = (time.perf_counter() - t_lat) * 1000.0
    te_m_q_cal = compute_lexglue_metrics(te_y, te_pred_q)
    te_m_q_05 = compute_lexglue_metrics(te_y, (te_p_q >= 0.5).astype(np.int32))

    d_max = float(np.max(np.abs(te_l_fp - te_l_q)))
    d_mean = float(np.mean(np.abs(te_l_fp - te_l_q)))

    teacher_summary = json.loads((BENCH_DIR / "teacher_results.json").read_text(encoding="utf-8"))
    results = {
        "model_name": "FinePrint-Tiny v0.1.0 (FPT2)",
        "dataset": "coastalcph/lex_glue (unfair_tos, CC BY 4.0)",
        "splits": {"train": len(tr_x), "validation": len(va_x), "test": len(te_x)},
        "architecture": {
            **base_arch,
            "param_count": winner_model.param_count(),
            "zero_hash_collisions": True,
        },
        "stage1_path_b": s1_info,
        "best_config": best_cfg,
        "ablation_log": ablation_log,
        "export": export_info,
        "thresholds_int8": [round(float(x), 4) for x in winner_thr.tolist()],
        "fp32_vs_int8_logit_diff": {"max": d_max, "mean": d_mean},
        "python_numpy_latency_ms_per_clause": round(py_ms / len(te_x), 4),
        "fineprint_tiny_fp32": {
            "val_calibrated": winner_val_fp,
            "test_05": te_m_fp_05,
            "test_calibrated": te_m_fp_cal,
        },
        "fineprint_tiny_int8": {
            "val_calibrated": winner_val_q,
            "test_05": te_m_q_05,
            "test_calibrated": te_m_q_cal,
        },
        "teacher": teacher_summary,
        "published_lexglue_baselines": [
            {"name": "TFIDF + SVM (LexGLUE)", "size_mb": 12.0, "lexglue_micro_f1": 0.954, "lexglue_macro_f1": 0.788, "note": "Chalkidis et al. ACL 2022 Table 3"},
            {"name": "RoBERTa-base (LexGLUE)", "size_mb": 499.0, "lexglue_micro_f1": 0.952, "lexglue_macro_f1": 0.792, "note": "Chalkidis et al. ACL 2022 Table 3"},
            {"name": "DeBERTa-base (LexGLUE)", "size_mb": 556.0, "lexglue_micro_f1": 0.955, "lexglue_macro_f1": 0.803, "note": "Chalkidis et al. ACL 2022 Table 3"},
            {"name": "Longformer-base (LexGLUE)", "size_mb": 597.0, "lexglue_micro_f1": 0.955, "lexglue_macro_f1": 0.809, "note": "Chalkidis et al. ACL 2022 Table 3"},
            {"name": "BERT-base (LexGLUE)", "size_mb": 438.0, "lexglue_micro_f1": 0.956, "lexglue_macro_f1": 0.813, "note": "Chalkidis et al. ACL 2022 Table 3"},
            {"name": "BigBird-base (LexGLUE)", "size_mb": 512.0, "lexglue_micro_f1": 0.957, "lexglue_macro_f1": 0.813, "note": "Chalkidis et al. ACL 2022 Table 3"},
            {"name": "CaseLaw-BERT (LexGLUE)", "size_mb": 438.0, "lexglue_micro_f1": 0.960, "lexglue_macro_f1": 0.823, "note": "Chalkidis et al. ACL 2022 Table 3"},
            {"name": "Legal-BERT (LexGLUE)", "size_mb": 438.0, "lexglue_micro_f1": 0.960, "lexglue_macro_f1": 0.830, "note": "Chalkidis et al. ACL 2022 Table 3"},
        ],
    }

    torch.save(winner_model.state_dict(), CKPT_DIR / "winner_fpt2_fp32.pt")
    (BENCH_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== FINAL LOCKED HELD-OUT TEST RESULTS (FPT2, 1,607 clauses) ===", flush=True)
    print(f"  File size:           {export_info['total_kb']:.2f} KB ({export_info['total_bytes']:,} bytes) — {438*1024/export_info['total_kb']:.0f}x smaller than Legal-BERT", flush=True)
    print(f"  FP32 vs INT8 delta:  mean={d_mean:.4f}, max={d_max:.4f}", flush=True)
    print(f"  Val INT8 cal:        u={winner_val_q['lexglue_micro_f1']:.4f} m={winner_val_q['lexglue_macro_f1']:.4f} (8c m={winner_val_q['unfair8_macro_f1']:.4f})", flush=True)
    print(f"  Test FP32 cal:       u={te_m_fp_cal['lexglue_micro_f1']:.4f} m={te_m_fp_cal['lexglue_macro_f1']:.4f} (8c m={te_m_fp_cal['unfair8_macro_f1']:.4f})", flush=True)
    print(f"  Test INT8 cal:       u={te_m_q_cal['lexglue_micro_f1']:.4f} m={te_m_q_cal['lexglue_macro_f1']:.4f} (8c m={te_m_q_cal['unfair8_macro_f1']:.4f})", flush=True)
    print(f"  Any-Unfair F1/P/R:   F1={te_m_q_cal['any_unfair_f1']:.4f} P={te_m_q_cal['any_unfair_precision']:.4f} R={te_m_q_cal['any_unfair_recall']:.4f}", flush=True)
    print("  Per-class INT8 Test F1:", flush=True)
    for cname in CLASS_NAMES:
        print(f"    {cname:26s}: {te_m_q_cal['per_class_f1'][cname]:.4f} (support={te_m_q_cal['per_class_support'][cname]})", flush=True)


if __name__ == "__main__":
    main()
