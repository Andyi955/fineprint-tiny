"""FinePrint-Tiny FPT2 dual-path neural architecture with INT8 QAT support.

Path A (Sequence + Explainable 8-Head Attention):
  - Compact word + bigram embedding (v_word=2048, d_word=24)
  - FNV-1a hashed char-4gram mean-pooled embedding (v_char=2048, d_char=12)
  - Multi-scale depthwise-separable 1D CNN (k=3, k=5) -> d_hidden=48 + LayerNorm + ReLU + residual
  - 8-head class-specific attention pooling returning per-token weights alpha[c, t]
  - Shared bottleneck + class-specific readout (48 -> 24 -> 1 per class)

Path B (Zero-Collision Sorted-u32 Lexical Residual Skip):
  - Independently L2-normalized word(1-2) + char(3-5) bags (k_lex_w=8000, k_lex_c=8000)
  - Direct INT8 linear projection (16,000 -> 8 logits)

Total INT8 binary (.fpt) footprint: ~325 KB (<500 KB uncompressed, ~1,350x smaller than Legal-BERT).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quant_per_row_int8(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-row INT8 fake quantization with straight-through estimator."""
    orig_shape = w.shape
    w2 = w.reshape(orig_shape[0], -1)
    max_abs = w2.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(w2 / scale), -127.0, 127.0)
    w_q = (q * scale).reshape(orig_shape)
    return w + (w_q - w).detach()


class FinePrintTiny(nn.Module):
    """Dual-path interpretable sub-500 KB multi-label clause classifier (FPT2)."""

    def __init__(
        self,
        v_word: int = 2048,
        v_char: int = 2048,
        d_word: int = 24,
        d_char: int = 12,
        d_hidden: int = 48,
        d_mlp: int = 24,
        k_lex_w: int = 8000,
        k_lex_c: int = 8000,
        num_classes: int = 8,
        max_len: int = 128,
        dropout: float = 0.25,
        tok_dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.v_word = v_word
        self.v_char = v_char
        self.d_word = d_word
        self.d_char = d_char
        self.d_in = d_word + d_char
        self.d_hidden = d_hidden
        self.d_mlp = d_mlp
        self.k_lex_w = k_lex_w
        self.k_lex_c = k_lex_c
        self.lex_dim = k_lex_w + k_lex_c
        self.num_classes = num_classes
        self.max_len = max_len
        self.tok_dropout = tok_dropout
        self.qat_enabled = False

        # Path A: Sequence embeddings
        self.e_word = nn.Parameter(torch.empty(v_word, d_word))
        self.e_char = nn.Parameter(torch.empty(v_char, d_char))
        nn.init.normal_(self.e_word, mean=0.0, std=0.08)
        nn.init.normal_(self.e_char, mean=0.0, std=0.08)
        with torch.no_grad():
            self.e_word[0].zero_()

        # Multi-scale depthwise convolutions
        d_in = self.d_in
        self.conv3_w = nn.Parameter(torch.empty(d_in, 3))
        self.conv3_b = nn.Parameter(torch.zeros(d_in))
        self.conv5_w = nn.Parameter(torch.empty(d_in, 5))
        self.conv5_b = nn.Parameter(torch.zeros(d_in))
        nn.init.kaiming_uniform_(self.conv3_w, a=1.0)
        nn.init.kaiming_uniform_(self.conv5_w, a=1.0)

        # Pointwise projection (2*d_in -> d_hidden) and residual skip (d_in -> d_hidden)
        self.pw_w = nn.Parameter(torch.empty(d_hidden, 2 * d_in))
        self.pw_b = nn.Parameter(torch.zeros(d_hidden))
        self.skip_w = nn.Parameter(torch.empty(d_hidden, d_in))
        self.skip_b = nn.Parameter(torch.zeros(d_hidden))
        nn.init.xavier_uniform_(self.pw_w)
        nn.init.xavier_uniform_(self.skip_w)

        # LayerNorm over d_hidden
        self.norm_gamma = nn.Parameter(torch.ones(d_hidden))
        self.norm_beta = nn.Parameter(torch.zeros(d_hidden))

        # 8-head class-specific attention queries [num_classes, d_hidden]
        self.attn_q = nn.Parameter(torch.empty(num_classes, d_hidden))
        nn.init.normal_(self.attn_q, mean=0.0, std=0.15)

        # Per-class readout MLP (shared d_hidden -> d_mlp, class-specific d_mlp -> 1)
        self.head_w1 = nn.Parameter(torch.empty(d_mlp, d_hidden))
        self.head_b1 = nn.Parameter(torch.zeros(d_mlp))
        self.head_w2 = nn.Parameter(torch.empty(num_classes, d_mlp))
        self.head_b2 = nn.Parameter(torch.zeros(num_classes))
        nn.init.xavier_uniform_(self.head_w1)
        nn.init.normal_(self.head_w2, mean=0.0, std=0.01)

        # Path B: Zero-collision lexical residual skip [num_classes, k_lex_w + k_lex_c]
        self.lex_w = nn.Parameter(torch.zeros(num_classes, self.lex_dim))
        self.lex_b = nn.Parameter(torch.full((num_classes,), -2.2))

        self.drop = nn.Dropout(dropout)

    def _q(self, w: torch.Tensor) -> torch.Tensor:
        return fake_quant_per_row_int8(w) if self.qat_enabled else w

    def forward(
        self,
        word_ids: torch.Tensor,
        bigram_ids: torch.Tensor,
        char_ids: torch.Tensor,
        char_lens: torch.Tensor,
        seq_mask: torch.Tensor,
        lex_feats: torch.Tensor,
        return_attn: bool = False,
        path_a_only: bool = False,
    ):
        B, T = word_ids.shape
        e_word_w = self._q(self.e_word)
        e_char_w = self._q(self.e_char)

        ew = F.embedding(word_ids, e_word_w)
        bi_mask = (bigram_ids >= 2).unsqueeze(-1).to(ew.dtype)
        eb = F.embedding(bigram_ids, e_word_w) * bi_mask
        w_emb = ew + eb

        K = char_ids.shape[2]
        c_pos_mask = (
            torch.arange(K, device=char_ids.device).view(1, 1, K) < char_lens.unsqueeze(-1)
        ).to(e_char_w.dtype)
        ec = F.embedding(char_ids, e_char_w) * c_pos_mask.unsqueeze(-1)
        denom = char_lens.clamp(min=1.0).unsqueeze(-1).to(e_char_w.dtype)
        c_emb = ec.sum(dim=2) / denom

        x = torch.cat([w_emb, c_emb], dim=-1) * seq_mask.unsqueeze(-1)
        if self.training and self.tok_dropout > 0.0:
            keep = (torch.rand((B, T, 1), device=x.device) >= self.tok_dropout).to(x.dtype)
            x = x * keep / (1.0 - self.tok_dropout)

        xt = x.transpose(1, 2)
        c3_w = self._q(self.conv3_w).unsqueeze(1)
        c5_w = self._q(self.conv5_w).unsqueeze(1)
        c3 = F.conv1d(xt, c3_w, self.conv3_b, padding=1, groups=self.d_in)
        c5 = F.conv1d(xt, c5_w, self.conv5_b, padding=2, groups=self.d_in)
        c_cat = torch.cat([c3, c5], dim=1).transpose(1, 2)

        pw = F.linear(c_cat, self._q(self.pw_w), self.pw_b)
        sk = F.linear(x, self._q(self.skip_w), self.skip_b)
        h = F.relu(pw + sk)

        mean = h.mean(dim=-1, keepdim=True)
        var = ((h - mean) ** 2).mean(dim=-1, keepdim=True)
        h = ((h - mean) / torch.sqrt(var + 1e-5)) * self.norm_gamma + self.norm_beta
        h = h * seq_mask.unsqueeze(-1)

        scale = 1.0 / (self.d_hidden ** 0.5)
        scores = torch.einsum("bth,ch->bct", h, self._q(self.attn_q)) * scale
        pad_mask = (seq_mask < 0.5).unsqueeze(1)
        all_pad = pad_mask.all(dim=-1, keepdim=True)
        scores = scores.masked_fill(pad_mask & ~all_pad, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * (~all_pad).to(attn.dtype)

        z = torch.einsum("bct,bth->bch", attn, h)
        if self.training:
            z = self.drop(z)

        mid = F.relu(F.linear(z, self._q(self.head_w1), self.head_b1))
        w2 = self._q(self.head_w2)
        seq_logits = (mid * w2.unsqueeze(0)).sum(dim=-1) + self.head_b2.unsqueeze(0)

        if path_a_only:
            logits = seq_logits
        else:
            lex_w = self._q(self.lex_w)
            lex_logits = F.linear(lex_feats, lex_w, self.lex_b)
            logits = seq_logits + lex_logits

        if return_attn:
            return logits, attn
        return logits

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
