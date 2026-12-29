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

## Where Esme leads and where it trails

The comparison covers seven zero-shot tasks and two text samples from different domains.

- **Zero-shot accuracy** — Esme led on six of seven tasks. Pythia led on
  LAMBADA, which tests word prediction in fiction.
- **Text prediction** — Esme used the fewest bits per byte on FineWeb-Edu.
  Pythia used the fewest on the Pile.

| Measure | Esme-214M-Base | Cerebras-GPT-256M | Pythia-160M |
| --- | ---: | ---: | ---: |
| Mean zero-shot accuracy ↑ | **40.8%** | 34.7% | 36.5% |
| LAMBADA accuracy ↑ | 30.7% | 29.4% | **35.4%** |
| FineWeb-Edu validation, bits/byte ↓ | **0.901** | 1.065 | 1.017 |
| Pile test, bits/byte ↓ | 1.283 | 0.955 | **0.902** |

The [evaluation](configs/baseline_eval.json) used the same inputs
for all three models and 500 documents per text slice. Training data and
compute budgets differed, so these results cannot isolate the effect of
the architecture.

[See all seven scores and the evaluation method](docs/experiments.md#baseline-comparison)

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
