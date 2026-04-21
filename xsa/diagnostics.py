from __future__ import annotations

from typing import Any, Dict, List

import torch
from torch.nn import functional as F

from .data import get_batch


def _mean_pairwise_value_cos(value: torch.Tensor) -> float:
    _, seq_len, _, _ = value.shape
    if seq_len < 2:
        return 0.0

    value = F.normalize(value, dim=-1, eps=1e-6)
    value = value.permute(0, 2, 1, 3).contiguous()

    sim = torch.matmul(value, value.transpose(-1, -2))
    upper = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=sim.device), diagonal=1)
    return sim[..., upper].mean().item()


def _mean_diagonal_attention(attn_probs: torch.Tensor) -> float:
    diagonal = attn_probs.diagonal(dim1=-2, dim2=-1)
    return diagonal.mean().item()


def _mean_output_self_cos(output: torch.Tensor, value: torch.Tensor) -> float:
    output = F.normalize(output, dim=-1, eps=1e-6)
    value = F.normalize(value, dim=-1, eps=1e-6)
    return (output * value).sum(dim=-1).mean().item()


def analyze_model(
    *,
    model: Any,
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    num_batches: int,
    use_pre_xsa_output: bool,
) -> Dict[str, List[float]]:
    model.eval()
    n_layer = model.config.n_layer

    value_pairwise = torch.zeros(n_layer, dtype=torch.float64)
    diagonal_attention = torch.zeros(n_layer, dtype=torch.float64)
    output_self = torch.zeros(n_layer, dtype=torch.float64)

    with torch.no_grad():
        for _ in range(num_batches):
            x, _ = get_batch(data=data, batch_size=batch_size, block_size=block_size, device=device)
            _, _, layer_aux = model(x, targets=None, collect_diagnostics=True)

            for layer_idx, aux in enumerate(layer_aux):
                value = aux["value"]
                attn_probs = aux["attn_probs"]
                output = aux["attn_output_pre_xsa"] if use_pre_xsa_output else aux["attn_output_post_xsa"]

                value_pairwise[layer_idx] += _mean_pairwise_value_cos(value)
                diagonal_attention[layer_idx] += _mean_diagonal_attention(attn_probs)
                output_self[layer_idx] += _mean_output_self_cos(output, value)

    denom = float(num_batches)
    return {
        "value_pairwise_cos": (value_pairwise / denom).tolist(),
        "diagonal_attention": (diagonal_attention / denom).tolist(),
        "output_self_value_cos": (output_self / denom).tolist(),
    }
