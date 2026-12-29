# esme-pretrain

**Esme-214M-Base** is a 214M-parameter language model trained from scratch
in PyTorch on 10.2B FineWeb-Edu tokens. This repository takes raw text
through tokenizer training, pretraining and evaluation, then exports the
checkpoint for [posttraining](https://github.com/adamthuvesen/esme-posttrain)
and [serving](https://github.com/adamthuvesen/llm-infer).

## Model and training

Esme uses a [30-layer decoder](src/esme_pretrain/modeling/backbone.py)
with a hidden width of 768 and a 1,024-token context window. Each layer
groups 12 query heads around four key/value heads. The input embeddings
and output projection share weights across a 32,768-token vocabulary.

The pipeline reserves 1% of documents for validation by hashing document
IDs. A byte-level BPE tokenizer converts the remaining text into training
sequences. The [original run](docs/run-cards/pretrain-214m-b200.md#accepted-result)
processed 393,216 tokens per step for 26,015 steps on one B200, using
bfloat16 and fused AdamW with a warmup, stable phase and learning-rate
decay. The final checkpoint reached **2.7756 cross-entropy loss** on a
fixed set of 10M validation tokens.

In a [follow-up benchmark](docs/run-cards/throughput-bench-b200.md#result)
on the same B200, an optimized training loop and pretokenized shards raised
median training-step throughput **1.57×**, from 266,478 to 418,466 tokens/sec.

## Where Esme leads and where it trails

Esme scored highest on six of seven zero-shot tasks. Pythia led on LAMBADA,
a fiction task. The ranking also changed with the text used to measure
prediction quality.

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

With Python 3.14, uv and Make, run from the repository root. The dry run
prints the resolved configuration and budget without fetching the corpus
or launching a GPU job.

```bash
make install
uv run esme-pretrain pretrain-214m-b200 \
  --config configs/pretrain_214m_b200.json --dry-run --json
```

[Training curves](docs/experiments.md#training-telemetry) ·
[Architecture](docs/architecture.md) ·
[Experiments and commands](docs/experiments.md#commands)
