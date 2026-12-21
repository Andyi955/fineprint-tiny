"""Deterministic 3-runtime tokenizer for FPT2 (Python / Pure JS / Pure Rust).

Bit-exact specification:
1. Normalize text:
   - Map curly quotes/apostrophes/dashes and common unicode punctuation to ASCII.
   - Lowercase ASCII (`A-Z` -> `a-z`).
   - Replace non-ASCII bytes/chars with space.
2. Tokenize contiguous runs of `[a-z0-9']+`, strip leading/trailing `'`,
   drop empty tokens, truncate to `max_len` tokens.
3. Path A (Sequence CNN + 8-head Attention):
   - `word_ids[t] = vocab.get(w, 1)` (0 = <PAD>, 1 = <UNK>).
   - `bigram_ids[t] = vocab.get(w + "_" + w_{t+1}, 0)` if `t + 1 < len(tokens)` else `0`.
   - Char 4-grams of `"<" + w + ">"` hashed with unsigned 32-bit FNV-1a mod `v_char`.
4. Path B (Zero-collision sorted u32-hash lexical skip, separate L2 norms):
   - Word features: `"W:" + w` and `"B:" + w + "_" + w_{t+1}`, FNV-1a u32, binary-search `lex_w_keys`.
   - Char features: `"C3:" + g`, `"C4:" + g`, `"C5:" + g` over `"<" + w + ">"`, FNV-1a u32, binary-search `lex_c_keys`.
   - Sublinear TF `(1 + ln(cnt)) * idf[idx]`, independently L2-normalized for word and char bags.
"""

from __future__ import annotations

import bisect
import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

FNV_OFFSET = 2166136261
FNV_PRIME = 16777619

_UNICODE_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2026": " ",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_ABBREV_SET = {
    "inc",
    "ltd",
    "llc",
    "corp",
    "co",
    "vs",
    "v",
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "no",
    "sec",
    "art",
    "par",
    "para",
    "ch",
    "fig",
    "al",
    "etc",
    "e.g",
    "i.e",
    "u.s",
    "u.k",
    "e.u",
}


def fnv1a_32(ascii_str: str) -> int:
    """Exact unsigned 32-bit FNV-1a hash over ASCII bytes."""
    h = FNV_OFFSET
    for b in ascii_str.encode("ascii"):
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h


def normalize_text(text: str) -> str:
    """Exact ASCII normalization shared across Python, JS, and Rust."""
    if not text:
        return ""
    s = text.translate(_UNICODE_MAP)
    out = []
    for ch in s:
        code = ord(ch)
        if 65 <= code <= 90:
            out.append(chr(code + 32))
        elif 32 <= code <= 126:
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def tokenize_words(text: str, max_len: int = 128) -> List[str]:
    """Extract normalized word tokens up to max_len."""
    norm = normalize_text(text)
    tokens: List[str] = []
    for m in _TOKEN_RE.finditer(norm):
        tok = m.group(0).strip("'")
        if tok:
            tokens.append(tok)
            if len(tokens) >= max_len:
                break
    return tokens


def char_4gram_buckets(word: str, v_char: int) -> List[int]:
    """Return FNV-1a 32-bit char-4gram buckets for `<word>` (Path A)."""
    padded = f"<{word}>"
    if len(padded) < 4:
        return [fnv1a_32(padded) % v_char]
    return [fnv1a_32(padded[i : i + 4]) % v_char for i in range(len(padded) - 3)]


def extract_lex_counts(tokens: Sequence[str]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Extract raw word(1-2) and char(3-5) feature counts from normalized tokens."""
    cw: Dict[str, int] = {}
    cc: Dict[str, int] = {}
    tlen = len(tokens)
    for t, w in enumerate(tokens):
        kw = "W:" + w
        cw[kw] = cw.get(kw, 0) + 1
        if t + 1 < tlen:
            kb = "B:" + w + "_" + tokens[t + 1]
            cw[kb] = cw.get(kb, 0) + 1
        p = "<" + w + ">"
        plen = len(p)
        for ng in (3, 4, 5):
            if plen >= ng:
                prefix = f"C{ng}:"
                for k in range(plen - ng + 1):
                    kc = prefix + p[k : k + ng]
                    cc[kc] = cc.get(kc, 0) + 1
    return cw, cc


def split_clauses(document: str, min_chars: int = 18) -> List[str]:
    """Split a full Terms-of-Service document into scannable sentences/clauses."""
    if not document or not document.strip():
        return []
    blocks = re.split(r"(?:\r?\n\s*)+|(?:\s*\u2022\s*)", document)
    clauses: List[str] = []
    for blk in blocks:
        blk = re.sub(r"\s+", " ", blk).strip()
        if not blk:
            continue
        start = 0
        n = len(blk)
        i = 0
        while i < n:
            ch = blk[i]
            if ch in ".!?;" and (i + 1 == n or blk[i + 1] == " "):
                cand = blk[start : i + 1].strip()
                is_abbrev = False
                if ch == ".":
                    last_word_m = re.search(r"([A-Za-z.]+)\.$", cand)
                    if last_word_m:
                        lw = last_word_m.group(1).lower().strip(".")
                        if lw in _ABBREV_SET or (len(lw) == 1 and lw.isalpha()):
                            is_abbrev = True
                        elif re.match(r"^\d+$", lw):
                            is_abbrev = True
                j = i + 1
                while j < n and blk[j] == " ":
                    j += 1
                next_ok = (j >= n) or blk[j].isupper() or blk[j] in '"\'(' or ch == ";"
                if not is_abbrev and next_ok and len(cand) >= min_chars:
                    clauses.append(cand)
                    start = j
                    i = j
                    continue
            i += 1
        rem = blk[start:].strip()
        if len(rem) >= min_chars:
            clauses.append(rem)
    return clauses


def _bsearch_u32(arr: List[int], key: int) -> int:
    idx = bisect.bisect_left(arr, key)
    if idx < len(arr) and arr[idx] == key:
        return idx
    return -1


class FinePrintTokenizer:
    """Dual-path FPT2 tokenizer: compact Path A vocab + zero-collision sorted u32 Path B."""

    def __init__(
        self,
        vocab: Sequence[str],
        v_char: int,
        max_len: int,
        lex_w_keys: Sequence[int],
        lex_c_keys: Sequence[int],
        idf_w: np.ndarray,
        idf_c: np.ndarray,
    ) -> None:
        self.vocab: List[str] = list(vocab)
        self.v_word: int = len(self.vocab)
        self.v_char: int = int(v_char)
        self.max_len: int = int(max_len)
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}

        self.lex_w_keys: List[int] = [int(x) for x in lex_w_keys]
        self.lex_c_keys: List[int] = [int(x) for x in lex_c_keys]
        self.k_lex_w: int = len(self.lex_w_keys)
        self.k_lex_c: int = len(self.lex_c_keys)
        self.lex_dim: int = self.k_lex_w + self.k_lex_c
        self.idf_w = np.asarray(idf_w, dtype=np.float32)
        self.idf_c = np.asarray(idf_c, dtype=np.float32)
        assert len(self.idf_w) == self.k_lex_w
        assert len(self.idf_c) == self.k_lex_c
        self._lex_w_map: Dict[int, int] = {k: i for i, k in enumerate(self.lex_w_keys)}
        self._lex_c_map: Dict[int, int] = {k: i for i, k in enumerate(self.lex_c_keys)}

    @classmethod
    def fit(
        cls,
        texts: Sequence[str],
        y_train: np.ndarray,
        v_word: int = 2048,
        v_char: int = 2048,
        max_len: int = 128,
        k_lex_w: int = 8000,
        k_lex_c: int = 8000,
        min_df_uni: int = 2,
        min_df_bi: int = 2,
        min_df_char: int = 3,
        max_bigrams: int = 700,
    ) -> "FinePrintTokenizer":
        """Fit Path A sequence vocab + zero-collision Path B lexical tables strictly on train."""
        from scipy import sparse
        from sklearn.linear_model import LogisticRegression

        n_docs = len(texts)
        y = np.asarray(y_train, dtype=np.int32)
        n_cls = y.shape[1]
        class_totals = np.maximum(y.sum(axis=0), 1).astype(np.float64)

        uni_df: Counter[str] = Counter()
        bi_df: Counter[str] = Counter()
        uni_cls: Dict[str, np.ndarray] = {}
        bi_cls: Dict[str, np.ndarray] = {}
        df_w: Counter[str] = Counter()
        df_c: Counter[str] = Counter()

        extracted: List[Tuple[Dict[str, int], Dict[str, int]]] = []
        for idx, text in enumerate(texts):
            toks = tokenize_words(text, max_len=max_len)
            row_y = y[idx]
            has_pos = bool(np.any(row_y))

            seen_u = set(toks)
            for u in seen_u:
                uni_df[u] += 1
                if has_pos:
                    if u not in uni_cls:
                        uni_cls[u] = np.zeros(n_cls, dtype=np.float64)
                    uni_cls[u] += row_y

            seen_b = {f"{toks[t]}_{toks[t + 1]}" for t in range(len(toks) - 1)}
            for bg in seen_b:
                bi_df[bg] += 1
                if has_pos:
                    if bg not in bi_cls:
                        bi_cls[bg] = np.zeros(n_cls, dtype=np.float64)
                    bi_cls[bg] += row_y

            cw, cc = extract_lex_counts(toks)
            extracted.append((cw, cc))
            for k in cw:
                df_w[k] += 1
            for k in cc:
                df_c[k] += 1

        # --- Path A Vocab ---
        def chi2_score(df_val: int, cls_hits: np.ndarray | None) -> float:
            if cls_hits is None:
                return 0.0
            best = 0.0
            for c in range(n_cls):
                tp = cls_hits[c]
                if tp <= 0:
                    continue
                fp = df_val - tp
                fn = class_totals[c] - tp
                tn = n_docs - tp - fp - fn
                denom = (tp + fp) * (fn + tn) * (tp + fn) * (fp + tn)
                if denom > 0:
                    sc = n_docs * ((tp * tn - fp * fn) ** 2) / denom
                    if sc > best:
                        best = sc
            return best

        uni_cands = [u for u, df in uni_df.items() if df >= min_df_uni]
        bi_cands = [b for b, df in bi_df.items() if df >= min_df_bi]
        bi_scored = sorted(
            bi_cands,
            key=lambda b: (chi2_score(bi_df[b], bi_cls.get(b)), bi_df[b]),
            reverse=True,
        )
        chosen_bi = bi_scored[: min(max_bigrams, len(bi_scored))]
        n_uni_budget = v_word - 2 - len(chosen_bi)
        uni_by_freq = sorted(uni_cands, key=lambda u: uni_df[u], reverse=True)
        n_freq = min(len(uni_by_freq), int(n_uni_budget * 0.65))
        rem_uni = sorted(
            uni_by_freq[n_freq:],
            key=lambda u: (chi2_score(uni_df[u], uni_cls.get(u)), uni_df[u]),
            reverse=True,
        )
        chosen_uni = uni_by_freq[:n_freq] + rem_uni[: max(0, n_uni_budget - n_freq)]
        vocab = (["<PAD>", "<UNK>"] + sorted(chosen_uni) + sorted(chosen_bi))[:v_word]

        # --- Path B Zero-Collision Pruned Lexical Keys (fit strictly on train!) ---
        full_vw = sorted([k for k, v in df_w.items() if v >= min_df_uni])
        full_vc = sorted([k for k, v in df_c.items() if v >= min_df_char])
        mw = {k: i for i, k in enumerate(full_vw)}
        mc = {k: i for i, k in enumerate(full_vc)}
        rw, cwi, vwv, rc, cci, vcv = [], [], [], [], [], []
        for i, (cw, cc) in enumerate(extracted):
            for k, cnt in cw.items():
                idx = mw.get(k)
                if idx is not None:
                    rw.append(i)
                    cwi.append(idx)
                    vwv.append(1.0 + math.log(cnt))
            for k, cnt in cc.items():
                idx = mc.get(k)
                if idx is not None:
                    rc.append(i)
                    cci.append(idx)
                    vcv.append(1.0 + math.log(cnt))
        idf_wf = np.array([math.log((1.0 + n_docs) / (1.0 + df_w[k])) + 1.0 for k in full_vw], dtype=np.float32)
        idf_cf = np.array([math.log((1.0 + n_docs) / (1.0 + df_c[k])) + 1.0 for k in full_vc], dtype=np.float32)

        def make_norm_csr(rows, cols, vals, dim, idf_arr):
            mat = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(n_docs, dim))
            mat = mat.multiply(idf_arr[None, :]).tocsr()
            norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
            norms[norms == 0] = 1.0
            return sparse.diags(1.0 / norms) @ mat

        X_full = sparse.hstack(
            [
                make_norm_csr(rw, cwi, vwv, len(full_vw), idf_wf),
                make_norm_csr(rc, cci, vcv, len(full_vc), idf_cf),
            ],
            format="csr",
        )
        W_full = np.zeros((n_cls, X_full.shape[1]), dtype=np.float32)
        for c in range(n_cls):
            clf = LogisticRegression(alpha=1.0 / 12.0, class_weight="balanced", max_iter=500)
            clf.fit(X_full, y[:, c])
            W_full[c] = clf.coef_[0]

        nw = len(full_vw)
        imp_w = np.max(np.abs(W_full[:, :nw]), axis=0)
        imp_c = np.max(np.abs(W_full[:, nw:]), axis=0)

        def select_collision_free(keys_list, df_counter, imp_arr, target_k):
            order = np.argsort(-imp_arr)
            seen_h = set()
            chosen = []
            for idx in order:
                s = keys_list[int(idx)]
                h = fnv1a_32(s)
                if h in seen_h:
                    continue
                seen_h.add(h)
                idf_v = math.log((1.0 + n_docs) / (1.0 + df_counter[s])) + 1.0
                chosen.append((h, idf_v))
                if len(chosen) >= target_k:
                    break
            chosen.sort(key=lambda pair: pair[0])
            return [p[0] for p in chosen], np.array([p[1] for p in chosen], dtype=np.float32)

        lex_w_keys, idf_w = select_collision_free(full_vw, df_w, imp_w, k_lex_w)
        lex_c_keys, idf_c = select_collision_free(full_vc, df_c, imp_c, k_lex_c)

        return cls(
            vocab=vocab,
            v_char=v_char,
            max_len=max_len,
            lex_w_keys=lex_w_keys,
            lex_c_keys=lex_c_keys,
            idf_w=idf_w,
            idf_c=idf_c,
        )

    def encode_single(
        self,
        text: str,
        max_char_per_tok: int = 16,
    ) -> Tuple[List[str], List[int], List[int], List[List[int]], Dict[int, float]]:
        """Encode one clause for Path A and Path B (separate L2 norms)."""
        tokens = tokenize_words(text, max_len=self.max_len)
        word_ids: List[int] = []
        bigram_ids: List[int] = []
        char_ids: List[List[int]] = []

        tlen = len(tokens)
        for t, w in enumerate(tokens):
            word_ids.append(self.token_to_id.get(w, 1))
            bid = 0
            if t + 1 < tlen:
                bid = self.token_to_id.get(f"{w}_{tokens[t + 1]}", 0)
            bigram_ids.append(bid)
            char_ids.append(char_4gram_buckets(w, self.v_char)[:max_char_per_tok])

        cw_raw, cc_raw = extract_lex_counts(tokens)
        lex_map: Dict[int, float] = {}

        w_vals: List[Tuple[int, float]] = []
        w_nsq = 0.0
        for k, cnt in cw_raw.items():
            idx = self._lex_w_map.get(fnv1a_32(k))
            if idx is not None:
                v = (1.0 + math.log(cnt)) * float(self.idf_w[idx])
                w_vals.append((idx, v))
                w_nsq += v * v
        if w_nsq > 0.0:
            inv = 1.0 / math.sqrt(w_nsq)
            for idx, v in w_vals:
                lex_map[idx] = v * inv

        c_vals: List[Tuple[int, float]] = []
        c_nsq = 0.0
        off = self.k_lex_w
        for k, cnt in cc_raw.items():
            idx = self._lex_c_map.get(fnv1a_32(k))
            if idx is not None:
                v = (1.0 + math.log(cnt)) * float(self.idf_c[idx])
                c_vals.append((off + idx, v))
                c_nsq += v * v
        if c_nsq > 0.0:
            inv = 1.0 / math.sqrt(c_nsq)
            for idx, v in c_vals:
                lex_map[idx] = v * inv

        return tokens, word_ids, bigram_ids, char_ids, lex_map

    def encode_batch(
        self,
        texts: Sequence[str],
        max_char_per_tok: int = 16,
    ) -> Dict[str, np.ndarray]:
        """Encode a list of texts into padded numpy arrays for PyTorch training/eval."""
        n = len(texts)
        T = self.max_len
        word_ids = np.zeros((n, T), dtype=np.int64)
        bigram_ids = np.zeros((n, T), dtype=np.int64)
        char_ids = np.zeros((n, T, max_char_per_tok), dtype=np.int64)
        char_lens = np.zeros((n, T), dtype=np.float32)
        seq_mask = np.zeros((n, T), dtype=np.float32)

        lex_rows: List[int] = []
        lex_cols: List[int] = []
        lex_vals: List[float] = []

        for i, text in enumerate(texts):
            _, wids, bids, cids, lmap = self.encode_single(text, max_char_per_tok=max_char_per_tok)
            L = len(wids)
            for t in range(L):
                word_ids[i, t] = wids[t]
                bigram_ids[i, t] = bids[t]
                seq_mask[i, t] = 1.0
                cb = cids[t]
                char_lens[i, t] = float(len(cb))
                for j, b in enumerate(cb):
                    char_ids[i, t, j] = b
            for col, val in lmap.items():
                lex_rows.append(i)
                lex_cols.append(col)
                lex_vals.append(val)

        return {
            "word_ids": word_ids,
            "bigram_ids": bigram_ids,
            "char_ids": char_ids,
            "char_lens": char_lens,
            "seq_mask": seq_mask,
            "lex_rows": np.asarray(lex_rows, dtype=np.int64),
            "lex_cols": np.asarray(lex_cols, dtype=np.int64),
            "lex_vals": np.asarray(lex_vals, dtype=np.float32),
            "num_samples": np.asarray([n], dtype=np.int64),
        }
