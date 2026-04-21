# Exclusive Self-Attention (XSA) in PyTorch

This repository is a clean PyTorch implementation of the paper **Exclusive Self Attention** (Shuangfei Zhai, Apple, arXiv:2603.09078, 2026), with end-to-end training and diagnostics.

- Paper: https://arxiv.org/abs/2603.09078
- PDF: https://arxiv.org/pdf/2603.09078

## What The Paper Is About

The paper studies a known behavior in standard self-attention: the output for token `i` often stays overly aligned with that same token's value vector `v_i`.
The XSA idea is to explicitly remove this self-value direction from the attention output:

```math
z_i = y_i - \frac{y_i^\top v_i}{\|v_i\|^2} v_i
```

Intuition: this pushes attention to rely more on contextual information from other tokens, instead of echoing its own value vector.

## Implementation Technique In This Repo

This project implements two matched model variants for fair comparison:

- `SA` baseline (`use_xsa=False`)
- `XSA` variant (`use_xsa=True`)

Both use the same GPT-style causal character language model and training setup:

- Architecture: `n_layer=6`, `n_head=6`, `n_embd=384`, `block_size=128`, `dropout=0.2`
- Dataset: Tiny Shakespeare, character-level
- Data split: `train_frac=0.9`
- Model/training code lives in:
  - `xsa/attention.py`
  - `xsa/model.py`
  - `xsa/cli/train_compare.py`
  - `xsa/diagnostics.py`

## Paper Screenshot

![XSA paper screenshot](docs/assets/paper/image.png)

## Results

From the saved run (`out/extra_graph_summary.json`):

| Metric | SA | XSA |
|---|---:|---:|
| Train loss | 1.6153 | 1.5763 |
| Validation loss | 1.8004 | 1.7614 |
| Validation gain (SA - XSA) | 0.0389 | 2.16% relative |

XSA achieves lower train and validation loss in this reproduction.

### Key Result Plots

![SA vs XSA loss](docs/assets/results/sa_vs_xsa_loss.png)
![Layer diagnostics](docs/assets/results/layer_diagnostics.png)
![Validation gain over time](docs/assets/results/val_gain_over_time.png)
![Generalization gap](docs/assets/results/generalization_gap.png)
![Final loss bars](docs/assets/results/final_loss_bars.png)

## Quick Start

```bash
pip install -r requirements.txt
python train_compare.py --dataset shakespeare --out-dir out --max-iters 1200
python diagnose_xsa.py --checkpoints out/sa_model.pt out/xsa_model.pt --labels SA XSA --dataset shakespeare --out-dir out
python plot_extra_graphs.py --out-dir out
```

Module-form equivalents:

```bash
python -m xsa.cli.train_compare --dataset shakespeare --out-dir out --max-iters 1200
python -m xsa.cli.diagnose_xsa --checkpoints out/sa_model.pt out/xsa_model.pt --labels SA XSA --dataset shakespeare --out-dir out
python -m xsa.cli.plot_extra_graphs --out-dir out
```

## Citation

```bibtex
@article{zhai2026xsa,
  title={Exclusive Self Attention},
  author={Zhai, Shuangfei},
  journal={arXiv preprint arXiv:2603.09078},
  year={2026}
}
```
