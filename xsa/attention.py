from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

AttentionReturn = Union[Tuple[Tensor, Optional[Tensor]], Tuple[Tensor, Optional[Tensor], Dict[str, Any]]]


def _to_batch_first(x: Tensor, batch_first: bool) -> Tensor:
    if x.dim() != 3:
        raise ValueError(
            "Expected 3D tensor: [B, T, C] when batch_first=True or [T, B, C] when batch_first=False"
        )
    return x if batch_first else x.transpose(0, 1)


def _from_batch_first(x: Tensor, batch_first: bool) -> Tensor:
    return x if batch_first else x.transpose(0, 1)


def _expand_attn_mask(
    attn_mask: Tensor,
    *,
    batch_size: int,
    num_heads: int,
    tgt_len: int,
    src_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    if attn_mask.dim() == 2:
        if attn_mask.shape != (tgt_len, src_len):
            raise ValueError(
                f"2D attn_mask must have shape {(tgt_len, src_len)}, got {tuple(attn_mask.shape)}"
            )
        mask = attn_mask.unsqueeze(0).unsqueeze(0)
    elif attn_mask.dim() == 3:
        if attn_mask.shape == (batch_size * num_heads, tgt_len, src_len):
            mask = attn_mask.view(batch_size, num_heads, tgt_len, src_len)
        elif attn_mask.shape == (batch_size, tgt_len, src_len):
            mask = attn_mask.unsqueeze(1)
        else:
            raise ValueError(
                "3D attn_mask must be [B*H, T, S] or [B, T, S], "
                f"got {tuple(attn_mask.shape)}"
            )
    else:
        raise ValueError("attn_mask must have rank 2 or 3")

    mask = mask.to(device=device)
    if mask.dtype == torch.bool:
        additive = torch.zeros(mask.shape, dtype=dtype, device=device)
        additive.masked_fill_(mask, torch.finfo(dtype).min)
        return additive

    return mask.to(dtype=dtype)


def _merge_masks(
    *,
    attn_mask: Optional[Tensor],
    key_padding_mask: Optional[Tensor],
    batch_size: int,
    num_heads: int,
    tgt_len: int,
    src_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[Tensor]:
    merged: Optional[Tensor] = None

    if attn_mask is not None:
        merged = _expand_attn_mask(
            attn_mask,
            batch_size=batch_size,
            num_heads=num_heads,
            tgt_len=tgt_len,
            src_len=src_len,
            dtype=dtype,
            device=device,
        )

    if key_padding_mask is None:
        return merged

    if key_padding_mask.shape != (batch_size, src_len):
        raise ValueError(
            f"key_padding_mask must have shape {(batch_size, src_len)}, got {tuple(key_padding_mask.shape)}"
        )

    pad = key_padding_mask.to(device=device)
    if pad.dtype != torch.bool:
        pad = pad != 0

    pad_bias = torch.zeros((batch_size, 1, 1, src_len), dtype=dtype, device=device)
    pad_bias.masked_fill_(pad[:, None, None, :], torch.finfo(dtype).min)

    return pad_bias if merged is None else merged + pad_bias


class MultiheadSelfAttention(nn.Module):
    """Multi-head attention with optional Exclusive Self-Attention projection."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = True,
        use_xsa: bool = False,
        xsa_eps: float = 1e-6,
    ) -> None:
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.use_xsa = use_xsa
        self.xsa_eps = xsa_eps

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def _project(self, x: Tensor) -> Tensor:
        return x.view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def _apply_xsa(self, y: Tensor, v_proj: Tensor) -> Tuple[Tensor, Tensor]:
        y_pre = y
        if not self.use_xsa:
            return y, y_pre

        v_norm = F.normalize(v_proj, dim=-1, eps=self.xsa_eps)
        y_post = y - (y * v_norm).sum(dim=-1, keepdim=True) * v_norm
        return y_post, y_pre

    def _compute_attention_with_weights(
        self,
        *,
        q_proj: Tensor,
        k_proj: Tensor,
        v_proj: Tensor,
        merged_mask: Optional[Tensor],
        is_causal: bool,
    ) -> Tuple[Tensor, Tensor]:
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) * scale

        if merged_mask is not None:
            scores = scores + merged_mask
        if is_causal:
            tgt_len = scores.size(-2)
            src_len = scores.size(-1)
            causal_mask = torch.ones((tgt_len, src_len), dtype=torch.bool, device=scores.device).triu(1)
            scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)

        attn_probs = torch.softmax(scores, dim=-1)
        attn_probs = F.dropout(attn_probs, p=self.dropout, training=self.training)
        y = torch.matmul(attn_probs, v_proj)

        return y, attn_probs

    def _compute_attention_sdpa(
        self,
        *,
        q_proj: Tensor,
        k_proj: Tensor,
        v_proj: Tensor,
        merged_mask: Optional[Tensor],
        is_causal: bool,
    ) -> Tensor:
        sdpa_mask = merged_mask
        sdpa_is_causal = is_causal

        if is_causal and merged_mask is not None:
            tgt_len = q_proj.size(-2)
            src_len = k_proj.size(-2)
            causal_mask = torch.ones((tgt_len, src_len), dtype=torch.bool, device=q_proj.device).triu(1)
            causal_bias = torch.zeros((1, 1, tgt_len, src_len), dtype=q_proj.dtype, device=q_proj.device)
            causal_bias.masked_fill_(causal_mask, torch.finfo(q_proj.dtype).min)
            sdpa_mask = merged_mask + causal_bias
            sdpa_is_causal = False

        return F.scaled_dot_product_attention(
            q_proj,
            k_proj,
            v_proj,
            attn_mask=sdpa_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=sdpa_is_causal,
        )

    def forward(
        self,
        query: Tensor,
        key: Optional[Tensor] = None,
        value: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = False,
        attn_mask: Optional[Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
        return_aux: bool = False,
    ) -> AttentionReturn:
        if key is None:
            key = query
        if value is None:
            value = key

        is_self_attention = query is key and key is value

        q = _to_batch_first(query, self.batch_first)
        k = _to_batch_first(key, self.batch_first)
        v = _to_batch_first(value, self.batch_first)

        batch_size, tgt_len, _ = q.shape
        _, src_len, _ = k.shape

        if self.use_xsa:
            if not is_self_attention:
                raise ValueError("XSA requires self-attention: query, key, and value must match")
            if tgt_len != src_len:
                raise ValueError("XSA requires equal target/source sequence length")

        q_proj = self._project(self.q_proj(q))
        k_proj = self._project(self.k_proj(k))
        v_proj = self._project(self.v_proj(v))

        merged_mask = _merge_masks(
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            batch_size=batch_size,
            num_heads=self.num_heads,
            tgt_len=tgt_len,
            src_len=src_len,
            dtype=q_proj.dtype,
            device=q_proj.device,
        )

        attn_probs: Optional[Tensor] = None

        if need_weights or return_aux:
            y, attn_probs = self._compute_attention_with_weights(
                q_proj=q_proj,
                k_proj=k_proj,
                v_proj=v_proj,
                merged_mask=merged_mask,
                is_causal=is_causal,
            )
        else:
            y = self._compute_attention_sdpa(
                q_proj=q_proj,
                k_proj=k_proj,
                v_proj=v_proj,
                merged_mask=merged_mask,
                is_causal=is_causal,
            )

        y, y_pre = self._apply_xsa(y, v_proj)

        y_merged = y.transpose(1, 2).contiguous().view(batch_size, tgt_len, self.embed_dim)
        attn_output = self.out_proj(y_merged)
        attn_output = _from_batch_first(attn_output, self.batch_first)

        weights: Optional[Tensor] = None
        if need_weights:
            if attn_probs is None:
                raise RuntimeError("Attention probabilities are missing while need_weights=True")
            weights = attn_probs.mean(dim=1) if average_attn_weights else attn_probs

        if return_aux:
            if attn_probs is None:
                raise RuntimeError("Attention probabilities are missing while return_aux=True")

            aux = {
                "attn_probs": attn_probs,
                "value": v_proj.transpose(1, 2).contiguous(),
                "attn_output_pre_xsa": y_pre.transpose(1, 2).contiguous(),
                "attn_output_post_xsa": y.transpose(1, 2).contiguous(),
            }
            return attn_output, weights, aux

        return attn_output, weights

