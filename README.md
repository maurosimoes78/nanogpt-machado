# nanogpt-machado

[![CI](https://github.com/maurosimoes78/nanogpt-machado/actions/workflows/ci.yml/badge.svg)](https://github.com/maurosimoes78/nanogpt-machado/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A small character-level GPT, written from scratch in PyTorch and trained on the
public-domain works of **Machado de Assis** (1839–1908). It follows the spirit of
[nanoGPT](https://github.com/karpathy/nanoGPT) — one readable model file, one training
loop — but is my own implementation, organised as a small, tested library.

The goal is educational: watch a ~10.8M-parameter Transformer go from random characters
to fluent-looking 19th-century Brazilian Portuguese in about 16 minutes on a consumer GPU.

## Results

Trained with the `gpu` preset (6 layers, 6 heads, 384-dim embeddings, 256-character
context, 10.79M parameters) for 5,000 steps of 64 × 256 characters on one NVIDIA RTX 5060 Ti.

| metric | value |
|---|---|
| corpus | 2,143,058 characters, 118 distinct (90% train / 10% validation) |
| initial loss (step 0) | 4.88 nats/char (uniform over 118 symbols would be ln 118 = 4.77) |
| best validation loss | **1.205** nats/char (step 3,750) ≈ 1.74 bits/char |
| final train / validation loss | 0.940 / 1.208 |
| wall time | 984 s (16.4 min), including evaluations and sampling |

![Loss curve](results/loss_curve.png)

The validation loss flattens after ~3,500 steps while the training loss keeps falling:
with only 2 MB of text, the model starts memorising. The checkpoint kept is the one with
the best validation loss. Raw numbers: [`results/metrics.csv`](results/metrics.csv),
[`results/summary.json`](results/summary.json).

### Samples during training

Same prompt (`CAPITULO I`), same seed, temperature 0.8, top-k 40. Full set every 500
steps in [`results/samples.md`](results/samples.md).

**Step 0** (val loss 4.88) — random characters:

```text
,[Vp,i1Míz&ANû((T&4I’x''óóLLÚ4WLzÊ4ÚôUîÊLfézèí(KÈ477bA)",ÚÉ,ÈKDmbR_*1F’L3A;;;bb[M’&Gc(
```

**Step 500** (val loss 1.68) — words, punctuation and line lengths appear, spelling does not:

```text
--Nem todo, disse o exilio da mais da mais. Quas como outra, com a mesa a
das dissescençoras, a cairrada, mas ellas de eguardade, suspanha as felacias
```

**Step 1,500** (val loss 1.29) — real vocabulary, period orthography (`fallo`, `cousas`),
place names from the corpus (Cattete):

```text
--Perdido nas cousas do contrario do pedido de ser esse amor da baroneza;
fallo-se, com o diabo de Plani em cima do Cattete; por diante que não se
viesse a ella nem tanto alguma cousa, mas a revelação era outra cousa que juiz a
```

**Step 5,000** (val loss 1.21) — dialogue, first-person narration and Capitu:

```text
--Perdôe-me; não é justiça para ir lá mais. Vá lá, mas eu não vou fallar;
deixe-me estar nas materias, disse-me ella, no fim de alguns segundos me
vieram a ella nem a achei natural; mas, emfim, se eu tivesse de recordar
a tia Capitú mesmo, e eu levo a mão afflicta; e não sei se como os
visse a vista. Minha mãe era me
```

The text is locally grammatical and stylistically on target, but has no global meaning —
which is what a 10M-parameter character model trained on 2 MB should produce.

## Corpus

All texts are Portuguese editions from [Project Gutenberg](https://www.gutenberg.org/ebooks/author/7781),
public domain in Brazil and in the United States. The corpus is **not** stored in this
repository; `nanogpt-machado download` fetches it, removes the Project Gutenberg header and
license footer, and normalises whitespace.

| Gutenberg ID | Work | First published |
|---|---|---|
| [53101](https://www.gutenberg.org/ebooks/53101) | A Mão e a Luva | 1874 |
| [54829](https://www.gutenberg.org/ebooks/54829) | Memórias Póstumas de Brás Cubas | 1881 |
| [57001](https://www.gutenberg.org/ebooks/57001) | Papéis Avulsos | 1882 |
| [55682](https://www.gutenberg.org/ebooks/55682) | Quincas Borba | 1891 |
| [55752](https://www.gutenberg.org/ebooks/55752) | Dom Casmurro | 1899 |
| [56737](https://www.gutenberg.org/ebooks/56737) | Esaú e Jacó | 1904 |

The editions keep the pre-reform orthography (`elle`, `cousa`, `annos`), which the model
reproduces faithfully.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch                                     # pick the build for your CUDA version
pip install -e ".[dev]"

nanogpt-machado download                       # -> data/machado.txt (~2.1 MB)
nanogpt-machado train --config gpu --out runs/gpu
nanogpt-machado sample --checkpoint runs/gpu/ckpt.pt --temperature 0.8 --top-k 40
nanogpt-machado report --run runs/gpu --out results   # loss curve + samples.md
```

Presets (`--config`) ship with the package; a path to your own JSON file works as well:

| preset | layers × heads × dim | context | params | intended for |
|---|---|---|---|---|
| `tiny` | 2 × 2 × 32 | 32 | ~30K | tests and smoke runs |
| `cpu` | 4 × 4 × 128 | 128 | ~0.8M | a laptop CPU or a modest GPU |
| `gpu` | 6 × 6 × 384 | 256 | 10.8M | a GPU with ≥ 6 GB (peak `torch.cuda.max_memory_allocated` measured at 4.0 GB) |

`sample` options: `--temperature 0` is greedy decoding; `--top-k` restricts sampling to
the k most likely characters; `--seed` makes the output reproducible.

Checkpoints (`runs/`) and the corpus (`data/`) are git-ignored.

## Design

```
src/nanogpt_machado/
├── config.py      ModelConfig / TrainConfig / ExperimentConfig + ConfigFactory
├── model.py       CausalSelfAttention, FeedForward, Block, GPT + ModelFactory
├── data.py        CharTokenizer, TokenSplits (random windows, train/val)
├── corpus.py      Gutenberg download + cleaning (TextFetcher)
├── sampling.py    SamplingStrategy: Greedy / Temperature / TopK + generate()
├── training.py    Trainer (template) / LanguageModelTrainer, cosine LR schedule
├── callbacks.py   console, CSV metrics, samples, best checkpoint, summary
├── checkpoint.py  save / load model + tokenizer + config
├── report.py      loss curve (matplotlib) and samples.md
└── cli.py         argparse commands; the composition root
```

Design patterns, named in the code where they appear:

- **Factory** — `ConfigFactory` turns a preset name, a JSON file or a dict into a
  validated, immutable `ExperimentConfig`; `ModelFactory` is the single place a seeded
  `GPT` is built.
- **Strategy** — decoding rules (`GreedySampling`, `TemperatureSampling`, `TopKSampling`)
  are interchangeable objects behind `SamplingStrategy`; `generate()` does not know which
  one it uses. Network access in `corpus.py` is also a strategy (`TextFetcher`), so the
  cleaning pipeline is tested offline.
- **Template Method** — `Trainer.fit()` fixes the loop (schedule LR → evaluate → notify →
  step); `LanguageModelTrainer` fills in `set_learning_rate()`, `training_step()` and `evaluate()`.
- **Observer** — logging, sampling, checkpointing and the summary are `TrainingCallback`s;
  adding one does not touch the loop.

Model details: pre-LayerNorm blocks, GELU MLP (4×), learned positional embeddings,
weight tying between the token embedding and the output head, GPT-2-style init with
residual projections scaled by 1/√(2·n_layer), AdamW (decay on matrices only), linear
warm-up + cosine decay, gradient clipping at 1.0. Attention is written out explicitly
(scores, mask, softmax) instead of calling a fused kernel, to keep it readable.

## Tests

```bash
pytest
```

39 tests, CPU only, about 10–15 seconds. Among them:

- **causal mask** — changing tokens from position t on leaves the logits before t
  unchanged, and the mask buffer is lower-triangular;
- **shapes** — logits are (B, T, vocab), the loss is a scalar, sequences longer than the
  context are rejected;
- **overfitting one mini-batch** — 300 steps drive the loss on a fixed batch below 0.05;
- **determinism** (on CPU; CUDA kernels and TF32 are not bit-exact) — two runs with the same seed produce identical step losses, identical
  weights and identical samples; a different seed changes the run;
- the sampling strategies, the LR schedule, the Gutenberg cleaning, the config factory, and
  an end-to-end `train → sample → report` run through the CLI.

CI (GitHub Actions) runs `ruff` and `pytest` on Python 3.10 and 3.12 with CPU-only PyTorch.

## License

MIT — see [LICENSE](LICENSE). The Machado de Assis texts are in the public domain; the
Project Gutenberg license applies to their distribution from gutenberg.org.
