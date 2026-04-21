from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import torch

from ..data import get_batch, prepare_char_data
from ..model import GPT, GPTConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def estimate_loss(
    *,
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    eval_iters: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    losses_by_split: Dict[str, float] = {}

    with torch.no_grad():
        for split, data in (("train", train_data), ("val", val_data)):
            losses: List[float] = []
            for _ in range(eval_iters):
                xb, yb = get_batch(
                    data=data,
                    batch_size=batch_size,
                    block_size=block_size,
                    device=device,
                )
                _, loss = model(xb, yb)
                losses.append(float(loss.item()))
            losses_by_split[split] = sum(losses) / len(losses)

    model.train()
    return losses_by_split


def train_one(
    *,
    label: str,
    use_xsa: bool,
    args: argparse.Namespace,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    vocab_size: int,
    stoi: Dict[str, int],
    itos: List[str],
    device: torch.device,
    out_dir: Path,
) -> Tuple[Dict[str, List[float]], Path]:
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        bias=not args.no_bias,
        use_xsa=use_xsa,
    )

    model = GPT(config).to(device)
    optimizer = model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.learning_rate,
        betas=(args.beta1, args.beta2),
    )

    history: Dict[str, List[float]] = {"iter": [], "train_loss": [], "val_loss": []}

    print(f"\n=== Training {label.upper()} (use_xsa={use_xsa}) ===")
    start = time.time()

    for step in range(args.max_iters + 1):
        evaluate_now = (step % args.eval_interval == 0) or (step == args.max_iters)
        if evaluate_now:
            losses = estimate_loss(
                model=model,
                train_data=train_data,
                val_data=val_data,
                batch_size=args.batch_size,
                block_size=args.block_size,
                eval_iters=args.eval_iters,
                device=device,
            )
            history["iter"].append(step)
            history["train_loss"].append(losses["train"])
            history["val_loss"].append(losses["val"])
            print(
                f"step {step:5d} | train {losses['train']:.4f} | "
                f"val {losses['val']:.4f} | elapsed {(time.time() - start):.1f}s"
            )

        if step == args.max_iters:
            break

        xb, yb = get_batch(
            data=train_data,
            batch_size=args.batch_size,
            block_size=args.block_size,
            device=device,
        )
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    checkpoint_path = out_dir / f"{label}_model.pt"
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": asdict(config),
        "stoi": stoi,
        "itos": itos,
        "train_args": vars(args),
        "history": history,
        "label": label,
    }
    torch.save(payload, checkpoint_path)

    with (out_dir / f"{label}_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return history, checkpoint_path


def plot_histories(histories: Dict[str, Dict[str, List[float]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for label, history in histories.items():
        axes[0].plot(history["iter"], history["train_loss"], marker="o", label=label.upper())
        axes[1].plot(history["iter"], history["val_loss"], marker="o", label=label.upper())

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Cross-Entropy")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Loss")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Cross-Entropy")
    axes[1].grid(alpha=0.3)

    for axis in axes:
        axis.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SA and XSA GPT models and compare losses")

    parser.add_argument("--dataset", choices=["shakespeare", "textfile"], default="shakespeare")
    parser.add_argument("--text-path", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="out")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=1337)

    parser.add_argument("--train-frac", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)

    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--no-bias", action="store_true")

    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--max-iters", type=int, default=1200)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=50)

    parser.add_argument("--modes", nargs="+", choices=["sa", "xsa"], default=["sa", "xsa"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data, val_data, stoi, itos, _ = prepare_char_data(
        dataset=args.dataset,
        data_dir=args.data_dir,
        text_path=args.text_path,
        train_frac=args.train_frac,
    )

    if args.block_size >= min(train_data.numel(), val_data.numel()) - 1:
        raise ValueError("block_size is too large for the selected dataset split")

    vocab_size = len(itos)
    print(f"Device: {device}")
    print(
        f"Train tokens: {train_data.numel():,} | "
        f"Val tokens: {val_data.numel():,} | "
        f"Vocab size: {vocab_size}"
    )

    mode_to_flag = {"sa": False, "xsa": True}
    histories: Dict[str, Dict[str, List[float]]] = {}
    checkpoints: Dict[str, str] = {}

    for mode in args.modes:
        history, checkpoint = train_one(
            label=mode,
            use_xsa=mode_to_flag[mode],
            args=args,
            train_data=train_data,
            val_data=val_data,
            vocab_size=vocab_size,
            stoi=stoi,
            itos=itos,
            device=device,
            out_dir=out_dir,
        )
        histories[mode] = history
        checkpoints[mode] = str(checkpoint)

    loss_plot = out_dir / "sa_vs_xsa_loss.png"
    plot_histories(histories, loss_plot)

    with (out_dir / "checkpoints.json").open("w", encoding="utf-8") as f:
        json.dump(checkpoints, f, indent=2)

    print("\nSaved artifacts:")
    print(f"- Loss plot: {loss_plot}")
    for mode, path in checkpoints.items():
        print(f"- {mode.upper()} checkpoint: {path}")


if __name__ == "__main__":
    main()
