from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.request import urlretrieve

import torch

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_text_corpus(dataset: str, data_dir: str, text_path: Optional[str] = None) -> str:
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    if dataset == "shakespeare":
        target = root / "tiny_shakespeare.txt"
        if not target.exists():
            print(f"Downloading Tiny Shakespeare corpus to {target} ...")
            urlretrieve(TINY_SHAKESPEARE_URL, target)
        return target.read_text(encoding="utf-8")

    if dataset == "textfile":
        if text_path is None:
            raise ValueError("text_path is required when dataset='textfile'")
        return Path(text_path).read_text(encoding="utf-8")

    raise ValueError(f"Unsupported dataset: {dataset}")


def build_char_vocab(text: str) -> Tuple[Dict[str, int], List[str]]:
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = chars
    return stoi, itos


def encode_text(text: str, stoi: Dict[str, int]) -> torch.Tensor:
    unknown = sorted(set(ch for ch in text if ch not in stoi))
    if unknown:
        preview = "".join(unknown[:20])
        raise ValueError(f"Found {len(unknown)} unknown characters not in vocabulary, e.g. {preview!r}")

    return torch.tensor([stoi[ch] for ch in text], dtype=torch.long)


def decode_tokens(tokens: torch.Tensor, itos: List[str]) -> str:
    return "".join(itos[t] for t in tokens.tolist())


def prepare_char_data(
    *,
    dataset: str,
    data_dir: str,
    text_path: Optional[str] = None,
    train_frac: float = 0.9,
    stoi: Optional[Dict[str, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int], List[str], str]:
    text = load_text_corpus(dataset=dataset, data_dir=data_dir, text_path=text_path)

    if stoi is None:
        stoi, itos = build_char_vocab(text)
    else:
        itos = [""] * len(stoi)
        for ch, idx in stoi.items():
            itos[idx] = ch

    data = encode_text(text, stoi)
    split_idx = int(train_frac * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    return train_data, val_data, stoi, itos, text


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if data.numel() <= block_size + 1:
        raise ValueError(
            f"Dataset length {data.numel()} is too short for block_size={block_size}."
        )

    max_start = data.size(0) - block_size - 1
    starts = torch.randint(0, max_start + 1, (batch_size,))
    offsets = torch.arange(block_size)

    x = data[starts[:, None] + offsets[None, :]]
    y = data[starts[:, None] + offsets[None, :] + 1]
    return x.to(device), y.to(device)
