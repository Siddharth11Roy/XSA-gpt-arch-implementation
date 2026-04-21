# Implementation

We built a small and clear PyTorch project to test a new attention idea called XSA. In normal self-attention, the output often looks too similar to the same token’s own value vector, so XSA removes that self-direction part to make attention learn more useful context from other tokens.

## Model and Dataset Used

- Model: GPT-style causal character language model built from scratch in PyTorch.
- Distillation/pretrained import: none.
- Variants: SA baseline and XSA variant using a `use_xsa` switch.
- Architecture in the saved run: `n_layer=6`, `n_head=6`, `n_embd=384`, `block_size=128`, `dropout=0.2`, `bias=True`.
- Dataset: Tiny Shakespeare, character-level, `train_frac=0.9`, vocab size `65`.

```python
from xsa.model import GPT, GPTConfig

sa_cfg = GPTConfig(vocab_size=65, block_size=128, n_layer=6, n_head=6, n_embd=384, dropout=0.2, bias=True, use_xsa=False)
xsa_cfg = GPTConfig(vocab_size=65, block_size=128, n_layer=6, n_head=6, n_embd=384, dropout=0.2, bias=True, use_xsa=True)

sa_model = GPT(sa_cfg)
xsa_model = GPT(xsa_cfg)
```

- We made a reusable attention module that supports both normal self-attention (SA) and Exclusive Self-Attention (XSA).

  ```python
  import torch
  from xsa.attention import MultiheadSelfAttention

  sa = MultiheadSelfAttention(embed_dim=384, num_heads=6, dropout=0.2, batch_first=True, use_xsa=False)
  xsa = MultiheadSelfAttention(embed_dim=384, num_heads=6, dropout=0.2, batch_first=True, use_xsa=True)

  x = torch.randn(2, 128, 384)
  y_sa, _ = sa(x, x, x, is_causal=True)
  y_xsa, _ = xsa(x, x, x, is_causal=True)
  ```

- We added this into a GPT-style language model, with a simple switch so we can run SA and XSA versions for fair comparison.

  ```python
  from xsa.model import GPT, GPTConfig

  sa_cfg = GPTConfig(vocab_size=65, block_size=128, n_layer=6, n_head=6, n_embd=384, use_xsa=False)
  xsa_cfg = GPTConfig(vocab_size=65, block_size=128, n_layer=6, n_head=6, n_embd=384, use_xsa=True)

  sa_model = GPT(sa_cfg)
  xsa_model = GPT(xsa_cfg)
  ```

- We created a training script that trains both models on the same dataset and saves side-by-side loss plots.

  ```python
  mode_map = {"sa": False, "xsa": True}
  histories = {}

  for mode in ["sa", "xsa"]:
      history, _ = train_one(
          label=mode,
          use_xsa=mode_map[mode],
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

  plot_histories(histories, out_dir / "sa_vs_xsa_loss.png")
  ```

- We created a diagnostics script that measures layer-wise behavior (value similarity, diagonal attention, and output-vs-self-value cosine).

  ```python
  from xsa.diagnostics import analyze_model

  metrics = analyze_model(
      model=model,
      data=split_tokens,
      batch_size=16,
      block_size=model.config.block_size,
      device=device,
      num_batches=50,
      use_pre_xsa_output=False,
  )

  print(metrics["value_pairwise_cos"])
  print(metrics["diagonal_attention"])
  print(metrics["output_self_value_cos"])
  ```

- We ran training successfully and saw XSA get better final validation loss than SA, showing the method is working in practice.

  ```python
  import json

  with open("out/sa_history.json", "r", encoding="utf-8") as f:
      sa = json.load(f)

  with open("out/xsa_history.json", "r", encoding="utf-8") as f:
      xsa = json.load(f)

  sa_final = sa["val_loss"][-1]
  xsa_final = xsa["val_loss"][-1]
  print({"sa_val": sa_final, "xsa_val": xsa_final, "improvement": sa_final - xsa_final})
  ```

## Extra Graphs Added Without Retraining

```bash
python diagnose_xsa.py --checkpoints out/sa_model.pt out/xsa_model.pt --labels SA XSA --dataset shakespeare --out-dir out
python plot_extra_graphs.py --out-dir out
```

- `out/layer_diagnostics.png`
- `out/val_gain_over_time.png`
- `out/generalization_gap.png`
- `out/final_loss_bars.png`
