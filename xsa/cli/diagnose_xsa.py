from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import torch

from ..data import encode_text, load_text_corpus
from ..diagnostics import analyze_model
from ..model import GPT, GPTConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Layer-wise SA/XSA diagnostics")

    parser.add_argument("--checkpoints", type=str, nargs="+", required=True)
    parser.add_argument("--labels", type=str, nargs="*", default=None)

    parser.add_argument("--dataset", choices=["shakespeare", "textfile"], default="shakespeare")
    parser.add_argument("--text-path", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--train-frac", type=float, default=0.9)
    parser.add_argument("--split", choices=["train", "val"], default="val")

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-batches", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--output-kind", choices=["post", "pre"], default="post")

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out-dir", type=str, default="out")
    parser.add_argument("--plot-name", type=str, default="layer_diagnostics.png")
    parser.add_argument("--json-name", type=str, default="layer_diagnostics.json")

    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_labels(checkpoints: List[str], labels: List[str] | None) -> List[str]:
    if not labels:
        return [Path(path).stem for path in checkpoints]
    if len(labels) != len(checkpoints):
        raise ValueError("Number of labels must match number of checkpoints")
    return labels


def split_data(data: torch.Tensor, train_frac: float, split: str) -> torch.Tensor:
    split_index = int(train_frac * len(data))
    return data[:split_index] if split == "train" else data[split_index:]


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device) -> Tuple[GPT, Dict]:
    payload = torch.load(checkpoint_path, map_location=device)
    config = GPTConfig(**payload["model_config"])

    model = GPT(config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    return model, payload


def plot_metrics(metrics_by_label: Dict[str, Dict[str, List[float]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for label, metrics in metrics_by_label.items():
        layers = list(range(1, len(metrics["value_pairwise_cos"]) + 1))
        axes[0].plot(layers, metrics["value_pairwise_cos"], marker="o", label=label)
        axes[1].plot(layers, metrics["diagonal_attention"], marker="o", label=label)
        axes[2].plot(layers, metrics["output_self_value_cos"], marker="o", label=label)

    axes[0].set_title("(a) Avg Pairwise Cos(V)")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Cosine Similarity")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("(b) Avg Diagonal Attention a_i,i")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Attention Probability")
    axes[1].grid(alpha=0.3)

    axes[2].set_title("(c) Avg Cos(Output, Self Value)")
    axes[2].set_xlabel("Layer")
    axes[2].set_ylabel("Cosine Similarity")
    axes[2].grid(alpha=0.3)

    for axis in axes:
        axis.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_text_corpus(dataset=args.dataset, data_dir=args.data_dir, text_path=args.text_path)
    labels = resolve_labels(args.checkpoints, args.labels)

    metrics_by_label: Dict[str, Dict[str, List[float]]] = {}

    for checkpoint_path, label in zip(args.checkpoints, labels):
        model, payload = load_model_from_checkpoint(checkpoint_path, device)

        stoi = payload.get("stoi")
        if stoi is None:
            raise ValueError(f"Checkpoint missing vocabulary mapping: {checkpoint_path}")

        data = encode_text(corpus, stoi)
        train_frac = float(payload.get("train_args", {}).get("train_frac", args.train_frac))
        split_tokens = split_data(data, train_frac=train_frac, split=args.split)

        block_size = args.block_size if args.block_size is not None else model.config.block_size
        if split_tokens.numel() <= block_size + 1:
            raise ValueError(f"Split too small for block_size={block_size} in {checkpoint_path}")

        metrics_by_label[label] = analyze_model(
            model=model,
            data=split_tokens,
            batch_size=args.batch_size,
            block_size=block_size,
            device=device,
            num_batches=args.num_batches,
            use_pre_xsa_output=(args.output_kind == "pre"),
        )

    plot_path = out_dir / args.plot_name
    metrics_path = out_dir / args.json_name

    plot_metrics(metrics_by_label, plot_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_by_label, f, indent=2)

    print(f"Saved diagnostic plot: {plot_path}")
    print(f"Saved diagnostic metrics: {metrics_path}")

    for label, metrics in metrics_by_label.items():
        print(f"\n{label}:")
        for name, values in metrics.items():
            rendered = ", ".join(f"{value:.4f}" for value in values)
            print(f"  {name}: [{rendered}]")


if __name__ == "__main__":
    main()
