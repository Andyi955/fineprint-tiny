"""`FPT2` binary exporter and pure-NumPy INT8 reference inference engine.

Format (little-endian, strictly <500 KB uncompressed):
  Header (56 bytes, `<4sIIIIIIIIIIIII`):
    magic="FPT2", version=2, v_word, v_char, d_word, d_char, d_hidden,
    num_classes, max_len, d_mlp, k_lex_w, k_lex_c, vocab_bytes_len, flags
  vocab UTF-8 bytes (newline-separated Path A words, padded to 4-byte align)
  thresholds: f32[num_classes]
  lex_w_keys: u32[k_lex_w] (strictly sorted ascending)
  lex_c_keys: u32[k_lex_c] (strictly sorted ascending)
  idf_w_min: f32, idf_w_scale: f32, idf_w_u8: u8[k_lex_w] (padded to 4-byte align)
  idf_c_min: f32, idf_c_scale: f32, idf_c_u8: u8[k_lex_c] (padded to 4-byte align)
  Tensors (each q_mat = scales: f32[rows] followed by data: i8[rows * cols], pad4):
    e_word, e_char, conv3_w, conv3_b, conv5_w, conv5_b, pw_w, pw_b,
    skip_w, skip_b, norm_gamma, norm_beta, attn_q, head_w1, head_b1,
    head_w2, head_b2, lex_w, lex_b
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .data import CLASS_NAMES, PLAIN_ENGLISH
from .tokenizer import FinePrintTokenizer

MAGIC = b"FPT2"
VERSION = 2
HEADER_FMT = "<4sIIIIIIIIIIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 56 bytes


def _quantize_per_row(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(arr, dtype=np.float32)
    assert a.ndim == 2
    max_abs = np.max(np.abs(a), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(a / scales[:, None]), -127.0, 127.0).astype(np.int8)
    return scales, q


def _pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def quantize_idf_u8(idf: np.ndarray) -> Tuple[float, float, np.ndarray]:
    arr = np.asarray(idf, dtype=np.float32)
    idf_min = float(arr.min())
    idf_max = float(arr.max())
    idf_scale = (idf_max - idf_min) / 255.0 if idf_max > idf_min else 1.0
    idf_u8 = np.clip(np.rint((arr - idf_min) / idf_scale), 0.0, 255.0).astype(np.uint8)
    return idf_min, idf_scale, idf_u8


def export_fpt(
    model,
    tokenizer: FinePrintTokenizer,
    thresholds: np.ndarray,
    out_path: Path | str,
) -> Dict[str, Any]:
    """Export trained PyTorch FinePrintTiny model to compact `FPT2` binary."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}

    vocab_bytes = "\n".join(tokenizer.vocab).encode("utf-8")
    pad_len = (4 - (len(vocab_bytes) % 4)) % 4

    flags = 1
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        model.v_word,
        model.v_char,
        model.d_word,
        model.d_char,
        model.d_hidden,
        model.num_classes,
        model.max_len,
        model.d_mlp,
        tokenizer.k_lex_w,
        tokenizer.k_lex_c,
        len(vocab_bytes),
        flags,
    )

    buf = bytearray(header)
    buf.extend(vocab_bytes)
    buf.extend(b"\x00" * pad_len)

    thr = np.asarray(thresholds, dtype=np.float32)
    assert thr.shape == (model.num_classes,)
    buf.extend(thr.tobytes())

    # Sorted u32 zero-collision lexical hash keys
    buf.extend(np.asarray(tokenizer.lex_w_keys, dtype="<u4").tobytes())
    buf.extend(np.asarray(tokenizer.lex_c_keys, dtype="<u4").tobytes())

    # Quantized u8 IDF vectors
    iw_min, iw_scale, iw_u8 = quantize_idf_u8(tokenizer.idf_w)
    buf.extend(struct.pack("<ff", iw_min, iw_scale))
    buf.extend(iw_u8.tobytes())
    _pad4(buf)

    ic_min, ic_scale, ic_u8 = quantize_idf_u8(tokenizer.idf_c)
    buf.extend(struct.pack("<ff", ic_min, ic_scale))
    buf.extend(ic_u8.tobytes())
    _pad4(buf)

    sizes: Dict[str, int] = {"header_vocab_lexkeys_idf": len(buf)}

    def write_q(name: str, arr: np.ndarray) -> None:
        start = len(buf)
        scales, q = _quantize_per_row(arr)
        buf.extend(scales.tobytes())
        buf.extend(q.tobytes())
        _pad4(buf)
        sizes[name] = len(buf) - start

    def write_f32(name: str, arr: np.ndarray) -> None:
        start = len(buf)
        buf.extend(np.asarray(arr, dtype=np.float32).tobytes())
        sizes[name] = len(buf) - start

    write_q("e_word", sd["e_word"])
    write_q("e_char", sd["e_char"])
    write_q("conv3_w", sd["conv3_w"])
    write_f32("conv3_b", sd["conv3_b"])
    write_q("conv5_w", sd["conv5_w"])
    write_f32("conv5_b", sd["conv5_b"])
    write_q("pw_w", sd["pw_w"])
    write_f32("pw_b", sd["pw_b"])
    write_q("skip_w", sd["skip_w"])
    write_f32("skip_b", sd["skip_b"])
    write_f32("norm_gamma", sd["norm_gamma"])
    write_f32("norm_beta", sd["norm_beta"])
    write_q("attn_q", sd["attn_q"])
    write_q("head_w1", sd["head_w1"])
    write_f32("head_b1", sd["head_b1"])
    write_q("head_w2", sd["head_w2"])
    write_f32("head_b2", sd["head_b2"])
    write_q("lex_w", sd["lex_w"])
    write_f32("lex_b", sd["lex_b"])

    out_path.write_bytes(bytes(buf))
    return {
        "path": str(out_path),
        "format": "FPT2",
        "total_bytes": len(buf),
        "total_kb": round(len(buf) / 1024.0, 2),
        "section_bytes": sizes,
    }


class NumpyFinePrintEngine:
    """Pure-NumPy INT8 `FPT2` reference engine (matches Pure JS & Pure Rust exactly)."""

    def __init__(self, fpt_path: Path | str) -> None:
        raw = Path(fpt_path).read_bytes()
        off = 0
        (
            magic,
            version,
            vw,
            vc,
            dw,
            dc,
            dh,
            nc,
            max_len,
            d_mlp,
            kw,
            kc,
            vbytes_len,
            flags,
        ) = struct.unpack_from(HEADER_FMT, raw, off)
        off += HEADER_SIZE
        if magic != MAGIC or version != VERSION:
            raise ValueError(f"Invalid FPT2 header: magic={magic!r}, version={version}")

        self.v_word = vw
        self.v_char = vc
        self.d_word = dw
        self.d_char = dc
        self.d_in = dw + dc
        self.d_hidden = dh
        self.num_classes = nc
        self.max_len = max_len
        self.d_mlp = d_mlp
        self.k_lex_w = kw
        self.k_lex_c = kc
        self.lex_dim = kw + kc
        self.flags = flags

        vocab = raw[off : off + vbytes_len].decode("utf-8").split("\n")
        off += vbytes_len + ((4 - (vbytes_len % 4)) % 4)
        assert len(vocab) == vw

        self.thresholds = np.frombuffer(raw, dtype="<f4", count=nc, offset=off).copy()
        off += nc * 4

        lex_w_keys = np.frombuffer(raw, dtype="<u4", count=kw, offset=off).copy()
        off += kw * 4
        lex_c_keys = np.frombuffer(raw, dtype="<u4", count=kc, offset=off).copy()
        off += kc * 4

        iw_min, iw_scale = struct.unpack_from("<ff", raw, off)
        off += 8
        iw_u8 = np.frombuffer(raw, dtype=np.uint8, count=kw, offset=off)
        off += kw
        if off % 4:
            off += 4 - (off % 4)
        idf_w = (iw_min + iw_u8.astype(np.float32) * iw_scale).astype(np.float32)

        ic_min, ic_scale = struct.unpack_from("<ff", raw, off)
        off += 8
        ic_u8 = np.frombuffer(raw, dtype=np.uint8, count=kc, offset=off)
        off += kc
        if off % 4:
            off += 4 - (off % 4)
        idf_c = (ic_min + ic_u8.astype(np.float32) * ic_scale).astype(np.float32)

        self.tokenizer = FinePrintTokenizer(
            vocab=vocab,
            v_char=vc,
            max_len=max_len,
            lex_w_keys=lex_w_keys.tolist(),
            lex_c_keys=lex_c_keys.tolist(),
            idf_w=idf_w,
            idf_c=idf_c,
        )

        def read_q(rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
            nonlocal off
            scales = np.frombuffer(raw, dtype="<f4", count=rows, offset=off).copy()
            off += rows * 4
            q = np.frombuffer(raw, dtype=np.int8, count=rows * cols, offset=off).reshape(rows, cols).copy()
            off += rows * cols
            if off % 4:
                off += 4 - (off % 4)
            return scales, q

        def read_f32(count: int) -> np.ndarray:
            nonlocal off
            arr = np.frombuffer(raw, dtype="<f4", count=count, offset=off).copy()
            off += count * 4
            return arr

        def deq(pair: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
            s, q = pair
            return q.astype(np.float32) * s[:, None]

        self.e_word = deq(read_q(vw, dw))
        self.e_char = deq(read_q(vc, dc))
        self.conv3_w = deq(read_q(self.d_in, 3))
        self.conv3_b = read_f32(self.d_in)
        self.conv5_w = deq(read_q(self.d_in, 5))
        self.conv5_b = read_f32(self.d_in)
        self.pw_w = deq(read_q(dh, 2 * self.d_in))
        self.pw_b = read_f32(dh)
        self.skip_w = deq(read_q(dh, self.d_in))
        self.skip_b = read_f32(dh)
        self.norm_gamma = read_f32(dh)
        self.norm_beta = read_f32(dh)
        self.attn_q = deq(read_q(nc, dh))
        self.head_w1 = deq(read_q(d_mlp, dh))
        self.head_b1 = read_f32(d_mlp)
        self.head_w2 = deq(read_q(nc, d_mlp))
        self.head_b2 = read_f32(nc)
        self.lex_w = deq(read_q(nc, kw + kc))
        self.lex_b = read_f32(nc)
        assert off == len(raw), f"Unconsumed bytes: {off} vs {len(raw)}"

    def predict_one(self, text: str) -> Dict[str, Any]:
        tokens, wids, bids, cids, lex_map = self.tokenizer.encode_single(text, max_char_per_tok=1024)
        T = len(wids)
        nc = self.num_classes
        dh = self.d_hidden
        di = self.d_in

        if T == 0:
            logits = self.lex_b + self.head_b2 + (np.maximum(self.head_b1, 0.0) @ self.head_w2.T)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            labels = (probs >= self.thresholds).astype(np.int32)
            return {
                "tokens": [],
                "logits": logits.astype(np.float32),
                "probs": probs.astype(np.float32),
                "labels": labels,
                "attn": np.zeros((nc, 0), dtype=np.float32),
                "is_unfair": bool(labels.any()),
                "explanations": [],
            }

        x = np.zeros((T, di), dtype=np.float32)
        for t in range(T):
            wvec = self.e_word[wids[t]].copy()
            if bids[t] >= 2:
                wvec += self.e_word[bids[t]]
            x[t, : self.d_word] = wvec
            cb = cids[t]
            if cb:
                x[t, self.d_word :] = self.e_char[cb].mean(axis=0)

        c_cat = np.zeros((T, 2 * di), dtype=np.float32)
        for t in range(T):
            acc3 = self.conv3_b.copy()
            for k in range(3):
                src = t + k - 1
                if 0 <= src < T:
                    acc3 += x[src] * self.conv3_w[:, k]
            acc5 = self.conv5_b.copy()
            for k in range(5):
                src = t + k - 2
                if 0 <= src < T:
                    acc5 += x[src] * self.conv5_w[:, k]
            c_cat[t, :di] = acc3
            c_cat[t, di:] = acc5

        h = np.maximum(c_cat @ self.pw_w.T + self.pw_b + x @ self.skip_w.T + self.skip_b, 0.0)
        mean = h.mean(axis=1, keepdims=True)
        var = ((h - mean) ** 2).mean(axis=1, keepdims=True)
        h = ((h - mean) / np.sqrt(var + 1e-5)) * self.norm_gamma + self.norm_beta

        scale = 1.0 / math.sqrt(dh)
        scores = (self.attn_q @ h.T) * scale
        scores -= scores.max(axis=1, keepdims=True)
        exps = np.exp(scores)
        attn = exps / exps.sum(axis=1, keepdims=True)

        z = attn @ h
        mid = np.maximum(z @ self.head_w1.T + self.head_b1, 0.0)
        seq_logits = np.sum(mid * self.head_w2, axis=1) + self.head_b2

        lex_logits = self.lex_b.copy()
        for col, val in lex_map.items():
            lex_logits += self.lex_w[:, col] * val

        logits = (seq_logits + lex_logits).astype(np.float32)
        probs = (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)
        labels = (probs >= self.thresholds).astype(np.int32)

        explanations: List[Dict[str, Any]] = []
        for c in range(nc):
            if labels[c]:
                top_idx = np.argsort(-attn[c])[:5]
                explanations.append(
                    {
                        "class_id": c,
                        "name": CLASS_NAMES[c],
                        "prob": float(probs[c]),
                        "plain_english": PLAIN_ENGLISH[c],
                        "top_tokens": [(tokens[int(ti)], float(attn[c, int(ti)])) for ti in top_idx],
                    }
                )

        return {
            "tokens": tokens,
            "logits": logits,
            "probs": probs,
            "labels": labels,
            "attn": attn.astype(np.float32),
            "is_unfair": bool(labels.any()),
            "explanations": explanations,
        }

    def predict_batch(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(texts)
        logits = np.zeros((n, self.num_classes), dtype=np.float32)
        probs = np.zeros((n, self.num_classes), dtype=np.float32)
        labels = np.zeros((n, self.num_classes), dtype=np.int32)
        for i, t in enumerate(texts):
            res = self.predict_one(t)
            logits[i] = res["logits"]
            probs[i] = res["probs"]
            labels[i] = res["labels"]
        return logits, probs, labels
