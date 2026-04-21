from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_history(path: Path) -> Dict[str, List[float]]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def align_histories(
    sa: Dict[str, List[float]],
    xsa: Dict[str, List[float]],
) -> Tuple[List[int], List[float], List[float], List[float], List[float]]:
    sa_map = {
        int(step): (float(train), float(val))
        for step, train, val in zip(sa["iter"], sa["train_loss"], sa["val_loss"])
    }
    xsa_map = {
        int(step): (float(train), float(val))
        for step, train, val in zip(xsa["iter"], xsa["train_loss"], xsa["val_loss"])
    }

    common_steps = sorted(set(sa_map).intersection(xsa_map))
    if not common_steps:
        raise ValueError("No shared evaluation steps between SA and XSA history files")

    sa_train = [sa_map[step][0] for step in common_steps]
    sa_val = [sa_map[step][1] for step in common_steps]
    xsa_train = [xsa_map[step][0] for step in common_steps]
    xsa_val = [xsa_map[step][1] for step in common_steps]

    return common_steps, sa_train, sa_val, xsa_train, xsa_val


def save_val_gain_plot(
    steps: List[int],
    sa_val: List[float],
    xsa_val: List[float],
    out_path: Path,
) -> None:
    absolute_gain = [sa_loss - xsa_loss for sa_loss, xsa_loss in zip(sa_val, xsa_val)]
    relative_gain = [(gain / sa_loss) * 100.0 for gain, sa_loss in zip(absolute_gain, sa_val)]

    fig, axis_left = plt.subplots(figsize=(8, 4.5))
    axis_left.plot(steps, absolute_gain, marker="o", color="#1f77b4", label="Val Loss Gap (SA - XSA)")
    axis_left.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
    axis_left.set_xlabel("Iteration")
    axis_left.set_ylabel("Absolute Gap")
    axis_left.grid(alpha=0.3)

    axis_right = axis_left.twinx()
    axis_right.plot(steps, relative_gain, marker="s", color="#ff7f0e", label="Relative Gain (%)")
    axis_right.set_ylabel("Relative Gain (%)")

    left_lines, left_labels = axis_left.get_legend_handles_labels()
    right_lines, right_labels = axis_right.get_legend_handles_labels()
    axis_left.legend(left_lines + right_lines, left_labels + right_labels, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_generalization_plot(
    steps: List[int],
    sa_train: List[float],
    sa_val: List[float],
    xsa_train: List[float],
    xsa_val: List[float],
    out_path: Path,
) -> None:
    sa_gap = [val - train for train, val in zip(sa_train, sa_val)]
    xsa_gap = [val - train for train, val in zip(xsa_train, xsa_val)]

    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(steps, sa_gap, marker="o", label="SA Generalization Gap")
    axis.plot(steps, xsa_gap, marker="o", label="XSA Generalization Gap")
    axis.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Val Loss - Train Loss")
    axis.set_title("Generalization Gap Over Training")
    axis.grid(alpha=0.3)
    axis.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_final_bar_plot(
    sa_train: List[float],
    sa_val: List[float],
    xsa_train: List[float],
    xsa_val: List[float],
    out_path: Path,
) -> None:
    labels = ["Train", "Validation"]
    sa_final = [sa_train[-1], sa_val[-1]]
    xsa_final = [xsa_train[-1], xsa_val[-1]]

    positions = [0, 1]
    width = 0.36

    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar([position - width / 2 for position in positions], sa_final, width=width, label="SA")
    axis.bar([position + width / 2 for position in positions], xsa_final, width=width, label="XSA")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Cross-Entropy Loss")
    axis.set_title("Final Loss Comparison")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create additional SA vs XSA plots from saved history files")
    parser.add_argument("--sa-history", type=str, default="out/sa_history.json")
    parser.add_argument("--xsa-history", type=str, default="out/xsa_history.json")
    parser.add_argument("--out-dir", type=str, default="out")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sa_history = load_history(Path(args.sa_history))
    xsa_history = load_history(Path(args.xsa_history))

    steps, sa_train, sa_val, xsa_train, xsa_val = align_histories(sa_history, xsa_history)

    val_gain_path = out_dir / "val_gain_over_time.png"
    generalization_path = out_dir / "generalization_gap.png"
    final_bars_path = out_dir / "final_loss_bars.png"

    save_val_gain_plot(steps, sa_val, xsa_val, val_gain_path)
    save_generalization_plot(steps, sa_train, sa_val, xsa_train, xsa_val, generalization_path)
    save_final_bar_plot(sa_train, sa_val, xsa_train, xsa_val, final_bars_path)

    summary = {
        "final": {
            "sa_train": sa_train[-1],
            "sa_val": sa_val[-1],
            "xsa_train": xsa_train[-1],
            "xsa_val": xsa_val[-1],
            "absolute_val_gain": sa_val[-1] - xsa_val[-1],
            "relative_val_gain_percent": ((sa_val[-1] - xsa_val[-1]) / sa_val[-1]) * 100.0,
        },
        "artifacts": {
            "val_gain_over_time": str(val_gain_path),
            "generalization_gap": str(generalization_path),
            "final_loss_bars": str(final_bars_path),
        },
    }

    summary_path = out_dir / "extra_graph_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Saved: {val_gain_path}")
    print(f"Saved: {generalization_path}")
    print(f"Saved: {final_bars_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
