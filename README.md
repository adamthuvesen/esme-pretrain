# esme-pretrain

![License](https://img.shields.io/github/license/adamthuvesen/esme-pretrain) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

**Esme-214M-Base** is a 214M-parameter language model trained from scratch
in PyTorch on 10.2B FineWeb-Edu tokens. This repository takes raw text
through tokenizer training, pretraining and evaluation, then exports the
checkpoint for [posttraining](https://github.com/adamthuvesen/esme-posttrain)
and [serving](https://github.com/adamthuvesen/llm-infer).

## Model and training

### Architecture

Esme uses a deep, narrow Transformer to fit 30 layers into 214M parameters.

- **Decoder** — [30 layers](src/esme_pretrain/modeling/backbone.py), 768 hidden
  dimensions and a 1,024-token context window.
- **Grouped-query attention** — 12 query heads share four key/value heads per layer.
- **Tokenizer** — byte-level BPE with a 32,768-token vocabulary. The input
  embeddings and output projection share weights.

### Pretraining on one B200

Esme made one pass through the training split of FineWeb-Edu’s `sample-10BT` subset.

- **Data** — a hash of each FineWeb-Edu document ID reserves 1% of documents
  for validation. The training stream follows dataset order.
- **Schedule** — 26,015 steps of 393,216 tokens each, with learning-rate
  warmup, a stable phase and decay. Training used bfloat16 and fused AdamW.
- **Validation** — the [final checkpoint](docs/run-cards/pretrain-214m-b200.md#accepted-result)
  reached a cross-entropy loss of **2.7756** on 10M fixed validation tokens.
- **Throughput** — in a [follow-up benchmark](docs/run-cards/throughput-bench-b200.md#result)
  on the same B200, an optimized loop and pretokenized shards raised median
  training-step throughput **1.57×**, from 266,478 to 418,466 tokens/sec.

## Esme leads on 6 of 7 zero-shot tasks

Pythia led on LAMBADA, which tests word prediction in fiction.

| Zero-shot accuracy ↑ | Esme-214M-Base | Cerebras-GPT-256M | Pythia-160M |
| --- | ---: | ---: | ---: |
| ARC-Challenge | **24.4%** | 16.9% | 19.5% |
| ARC-Easy | **58.1%** | 41.0% | 43.6% |
| HellaSwag | **32.5%** | 27.4% | 28.4% |
| LAMBADA | 30.7% | 29.4% | **35.4%** |
| OpenBookQA | **20.6%** | 15.8% | 15.0% |
| PIQA | **65.9%** | 61.4% | 62.3% |
| WinoGrande | **53.1%** | 51.3% | 51.3% |
| **Mean accuracy** | **40.8%** | 34.7% | 36.5% |

### Text prediction by domain

Lower bits per byte means better prediction on the same text.

- **FineWeb-Edu validation** — Esme led at **0.901** bits/byte, followed by
  Pythia at 1.017 and Cerebras at 1.065.
- **Pile test** — Pythia led at **0.902** bits/byte, followed by Cerebras
  at 0.955 and Esme at 1.283.

The [evaluation](configs/baseline_eval.json) used the same inputs
for all three models and 500 documents per text slice. Training data and
compute budgets differed, so these results cannot isolate the effect of
the architecture.

[Evaluation method and baseline checks](docs/experiments.md#baseline-comparison)

## Inspect the training plan

Run from the repository root with Python 3.14, uv and Make. The dry run
prints the configuration and budget without downloading data or starting a GPU job.

```bash
make install
uv run esme-pretrain pretrain-214m-b200 \
  --config configs/pretrain_214m_b200.json --dry-run --json
```

[Training curves](docs/experiments.md#training-telemetry) ·
[Architecture](docs/architecture.md) ·
[Experiments and commands](docs/experiments.md#commands)
