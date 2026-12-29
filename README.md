# esme-pretrain

![License](https://img.shields.io/github/license/adamthuvesen/esme-pretrain) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

**Esme-214M-Base** is a 214M-parameter language model trained from scratch
in PyTorch on 10.2B FineWeb-Edu tokens using a single NVIDIA B200.

This repository implements the full pretraining pipeline, from raw text and
tokenizer training to checkpoint evaluation and export for
[posttraining](https://github.com/adamthuvesen/esme-posttrain) and
[serving](https://github.com/adamthuvesen/llm-infer).

## Architecture

Esme is a dense, decoder-only Transformer. Its narrow layers leave room for
a deeper network within the parameter budget.

- **Backbone** — 30 layers, 768 hidden dimensions and a 1,024-token context window.
- **Grouped-query attention** — 12 query heads share 4 key/value heads per layer.
- **Positional encoding** — rotary position embeddings (RoPE) applied to queries and keys.
- **Normalization** — RMSNorm before attention and feed-forward layers, plus
  per-head normalization of queries and keys.
- **Feed-forward** — SwiGLU with 2,048 hidden units.
- **Tied embeddings** — sharing the input embedding matrix with the output
  projection saves 25.2M parameters.
- **Tokenizer** — byte-level BPE with a 32,768-token vocabulary.

[Model implementation](src/esme_pretrain/modeling/backbone.py) ·
[Design decisions](docs/architecture.md)

## Pretraining

Esme completed one pass through the training split of FineWeb-Edu’s
`sample-10BT` subset in **26,015 optimizer steps**.

- **Data** — a hash of each document ID reserves 1% of documents for validation.
- **Batch size** — 393,216 tokens per optimizer step.
- **Optimization** — fused AdamW with a peak learning rate of `6e-4` and
  a warmup-stable-decay schedule.
- **Regularization** — training adds a z-loss penalty weighted by `1e-4`
  to the cross-entropy loss. Validation excludes this penalty.
- **Runtime** — bfloat16 mixed precision, `torch.compile` and gradient accumulation.

On a fixed set of 10M validation tokens, the final checkpoint reached a
cross-entropy loss of **2.7756** and **0.9005 bits per byte**.

[Training curves](docs/experiments.md#training-telemetry) ·
[Pretraining run card](docs/run-cards/pretrain-214m-b200.md#accepted-result)

## Training throughput benchmark

A follow-up benchmark compared the original and optimized training pipelines
on the same B200. Each variant ran 10 warmup steps and 40 measured steps
at the original batch size.

| Metric | Before | After |
| --- | ---: | ---: |
| Median throughput (tokens/s) | 266,478 | **418,466** |
| Estimated model FLOPs utilization | 18.6% | **29.1%** |
| Peak allocated GPU memory | 40.7 GiB | **27.3 GiB** |

Two changes produced the **1.57× throughput increase**.

- **Training loop (1.21×)** — fewer host synchronizations, native grouped-query
  attention and a compiled loss.
- **Data pipeline (1.30×)** — shuffled, pretokenized shards replaced on-the-fly
  tokenization.

[Benchmark methodology](docs/run-cards/throughput-bench-b200.md#design) ·
[Raw results](docs/results/throughput-bench-b200.json)

## Evaluation

Esme, Cerebras-GPT-256M and Pythia-160M ran on identical inputs with
deterministic FP32 forward passes.

### Zero-shot accuracy

The seven tasks cover reasoning, commonsense knowledge and language understanding.

| Task | Esme-214M-Base | Cerebras-GPT-256M | Pythia-160M |
| --- | ---: | ---: | ---: |
| ARC-Challenge | **24.4%** | 16.9% | 19.5% |
| ARC-Easy | **58.1%** | 41.0% | 43.6% |
| HellaSwag | **32.5%** | 27.4% | 28.4% |
| LAMBADA | 30.7% | 29.4% | **35.4%** |
| OpenBookQA | **20.6%** | 15.8% | 15.0% |
| PIQA | **65.9%** | 61.4% | 62.3% |
| WinoGrande | **53.1%** | 51.3% | 51.3% |
| **Mean accuracy** | **40.8%** | 34.7% | 36.5% |

### Language modeling

Bits per byte measures how well models with different tokenizers predict
the same text. Lower is better.

| Dataset | Esme-214M-Base | Cerebras-GPT-256M | Pythia-160M |
| --- | ---: | ---: | ---: |
| FineWeb-Edu validation | **0.901** | 1.065 | 1.017 |
| Pile test | 1.283 | 0.955 | **0.902** |

Each sample contained 500 documents. Esme predicted FineWeb-Edu text most
accurately, while Pythia performed best on the Pile and LAMBADA. Differences
in training data and compute budgets limit conclusions about architecture alone.

[Evaluation methodology](docs/experiments.md#baseline-comparison) ·
[Configuration](configs/baseline_eval.json)

## Quickstart

Run from the repository root with Python 3.14+, uv and Make.

```bash
make install
uv run esme-pretrain pretrain-214m-b200 \
  --config configs/pretrain_214m_b200.json --dry-run --json
```

The dry run prints the configuration and compute budget without downloading
the corpus or launching a GPU job.

## Documentation

- [Architecture](docs/architecture.md) — model design and implementation decisions.
- [Experiments and commands](docs/experiments.md) — training telemetry, evaluation and reproducibility.
- [Scaling study](docs/run-cards/scaling-study-b200.md) — learning-rate sweeps and the loss prediction protocol.
- [Retrospective](docs/retrospective.md) — lessons from pretraining, posttraining and serving Esme.
