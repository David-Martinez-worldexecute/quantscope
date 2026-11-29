# QuantScope

[![ci](https://github.com/David-Martinez-worldexecute/quantscope/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/David-Martinez-worldexecute/quantscope/actions/workflows/ci.yml)

**Measure what a quantization mode costs in accuracy — then prove it later.**

## In fifteen seconds

- **What it measures.** The accuracy cost of a weight format, on the same questions, with every
  single prediction stored so someone else can re-check it instead of trusting a table.
- **One result.** Eighteen layers of ternary weights cost **7.7 to 9.0 accuracy points**
  on 1,337 questions (33.96% → 24.98–26.25%), and the loss barely depends on the group
  size. The same weights tell a second, sharper story: the correct option's
  log-likelihood drops by up to **1.7 nat** between group sizes, with group 64 best and
  group 32 worst, while accuracy cannot separate them at all (p = 0.69–0.94). Both
  numbers are published because neither alone is honest — see
  [the real-model page](docs/real-model-qwen3-0.6b.md).
- **One command.** `python -m quantscope.cli reproduce` recomputes all **810** published numbers —
  including the 600-question, four-format real-model run, its bootstrap and paired intervals, and
  the CPU timing and held-weight rows — from the
  evidence files in this repository, and fails if any of them stops following from the bytes beside
  it.
- **What it costs.** The same four formats on one CPU: payload falls from 2274 MiB to 725 MiB, but
  only the real INT8 kernel actually runs faster (585 ms prefill against 1027 ms). The 4- and 2-bit
  rows are simulated in float32, so they pay the accuracy price without collecting the speed prize —
  [the cost page](docs/cost-of-each-format.md) says which number is measured and which is analytic.
- **Try it.** `pip install quantscope`, then `quantscope demo --out runs/demo` prints a table in a
  few seconds on CPU; `quantscope run --model <dir>` runs the same pipeline on a model directory in
  the documented toy format, and `quantscope verify --run <dir>` re-checks what it recorded.

QuantScope runs the same multiple-choice questions through several weight formats of the same
model, records every prediction together with the four choice logits, and writes a manifest that
a separate `verify` command can re-check against the recorded bytes. It is a measurement tool,
not a leaderboard: it reports pairwise flips and a delta in percentage points, and refuses to
guess when the sample count does not match what was asked for.

**Start here:** [What this project is, and what I think it means](docs/what-this-is.md) — why it
exists, the five figures, four claims about AI that the measurements support, and the places where
I think the argument breaks.

> **Correction in progress (2026-11-26).** The layer-ablation scorer truncated 48.3% of
> prompts and follows the option's position, not its content. The four-format table below is
> unaffected; its 30.5% baseline sits against a 29.7% constant-answer baseline that its
> interval contains. Depth and granularity claims are marked withdrawn in
> [the real-model page](docs/real-model-qwen3-0.6b.md).

## Install

```bash
pip install quantscope
```

Python 3.10+. The core needs `numpy` only and runs offline on CPU.

## Quickstart

One command builds a tiny deterministic model, evaluates three weight modes and prints a table:

```bash
quantscope demo --out runs/demo
```

Then run the same pipeline against any model directory in the documented toy format, verify the
run, and rebuild a self-contained HTML report:

```bash
quantscope run --model runs/demo/model --data data/sample_questions.jsonl \
    --n 20 --modes fp32,int4,ternary --out runs/example
quantscope verify --run runs/example
quantscope report --run runs/example
```

`verify` re-derives every prediction from the stored logits and re-checks the summary
arithmetic, the file hashes and the `complete` flag. It prints `PASS` or lists the mismatches,
and its exit code is the verdict.

## What it looks like

Every number below is read from `docs/evidence/`; the accuracy pictures come from
`ff_evidence.json`, the cost picture from `bench_qwen3_0.6b.json`, and CI fails if a checked-in
figure drifts from either file.

![Ternary weights on MNIST: where the 4.62 pp goes, split into the cost of ternarizing at all and the part that label-column isolation wins back.](docs/img/fig-mnist-ternary-cost.svg)

![The same four weight formats on CIFAR-10 with 20,000 and with all 50,000 training images.](docs/img/fig-cifar-two-training-sets.svg)

![Share of the FP32-to-ternary accuracy gap that label-column isolation recovers, on MNIST and on CIFAR-10 at both training-set sizes.](docs/img/fig-label-isolation-recovery.svg)

![Payload in MiB and prefill latency for the four weight formats on one CPU: the bytes fall with every bit removed, but only the real INT8 kernel also gets faster.](docs/img/fig-cpu-cost.svg)

![Accuracy against payload for the four formats: INT8's loss clears its interval, the INT4 and ternary intervals still contain zero, and INT4 keeps FP32-level accuracy at about a third of the payload.](docs/img/fig-accuracy-vs-payload.svg)

The scatter puts the two halves of the story in one frame: INT4 holds FP32-level
accuracy at about a third of the payload, ternary gives up four points and — in this
implementation — buys no speed, and on 600 questions only the INT8 loss is larger than
its own noise, so the middle two formats still cannot be ranked against each other.

The cost picture is the newer half: [docs/cost-of-each-format.md](docs/cost-of-each-format.md)
has the numbers, the measurement protocol and the sentence that says which rows are simulated in
float32 and therefore cannot be faster.

## Results

The tool is the deliverable; the numbers below come from a separate controlled study that ships
in `docs/forward-forward-ternary.md`, with per-item evidence in
`docs/evidence/ff_controlled_evidence.json` (four-way ablation) and
`docs/evidence/ff_evidence.json` (mechanism follow-ups and the depth sweep).
`docs/cifar-10-two-training-sets.md` puts the two CIFAR-10 training-set sizes side by side, with
the recomputed gaps from `docs/evidence/cifar_compare.json`.

| weight format | MNIST test accuracy (mean ± std over 3 seeds) |
| --- | --- |
| FP32 | 94.14% ± 0.18 |
| all-ternary | 89.52% ± 0.48 |
| first layer FP32, second ternary | 93.57% ± 0.19 |
| first ternary, second layer FP32 | 90.43% ± 0.27 |

Same initialization per seed (verified by state hash), 12 training units, 120,000 per-item
predictions, independently re-audited. The study is about a small forward-forward network on
MNIST, not about a language model.

### Real model: Qwen3-0.6B, 600 multiple-choice questions

Measured once, on CPU, in float32, with the same prompt protocol this repository documents
(one template, A/B/C/D single-token logits, no generated reasoning). The interval is a
bootstrap over the 600 per-question outcomes, so it can be recomputed rather than trusted:

| weight format | correct | accuracy | 95% interval | delta vs FP32 | 95% interval on the paired delta |
| --- | --- | --- | --- | --- | --- |
| FP32 | 183 / 600 | 30.50% | 26.83–34.17% | — | — |
| INT8 dynamic (PyTorch) | 136 / 600 | 22.67% | 19.33–25.83% | −7.83 pp | −11.33 to −4.50 pp |
| INT4 RTN, group 64 | 177 / 600 | 29.50% | 25.83–33.33% | −1.00 pp | −5.33 to +3.50 pp |
| ternary (1.58-bit) | 160 / 600 | 26.67% | 23.17–30.33% | −3.83 pp | −9.50 to +2.00 pp |

Read it as one run on one 600-item slice, not as a benchmark ranking. What it does support is
narrow: PyTorch's dynamic INT8 lost 7.83 pp and its paired interval excludes zero, so that loss
is established here; INT4 (−1.00 pp) and ternary (−3.83 pp) both have intervals that contain
zero, so neither loss is shown on this set. The earlier 171-question version of this table had
every interval crossing zero — tripling the sample established one loss and left two open, and
that reversal is reported rather than smoothed over.

Counting the letters each format chose makes one row sharper. Ternary answered **D** on
599 of 600 questions, so its 26.67% is the score of one constant, not a reading of the
questions: always answering C would earn 29.67% on the same set. INT8, at 22.67%, also
lands below that constant. The counts, and the proof that packing the weights changes no
answer, are in [the real-model page](docs/real-model-qwen3-0.6b.md#what-each-format-actually-chose).

Two further runs narrow what that collapse is. Sweeping prefixes one layer at a time puts
the first collapse at **18 quantised layers** and a stable one from 23, while the earlier
four-layer grid stepped from 16 to 20 and landed on neither rung — the granularity decides
what you can see. And a real 4-bit container (bitsandbytes NF4, on the GPU) holds **4.5x
fewer bytes** and keeps answering, spreading its 12 answers over several letters. Formats of
similar size therefore did very different things here, which is why the collapse is reported
as a property of that quantiser rather than of low bit-width in general. Both receipts are in
[the cost page](docs/cost-of-each-format.md#a-real-4-bit-container-on-the-gpu) and
[the real-model page](docs/real-model-qwen3-0.6b.md#one-layer-at-a-time-not-four-at-a-time).

The eighteen-layer condition can also be opened one class at a time. Putting the k, v, gate or down projection back to float32 lets the answers spread out again (20 correct of 60 in the best case), while putting q, o, up or the whole first layer back changes nothing: the answers stay on one letter. The last quantised layer counts, the first does not, and every projection kind loses about the same share of its weights to zero (31.1% to 31.7%), so what differs is where the error travels, not which tensor was rounded hardest. The table is on [the real-model page](docs/real-model-qwen3-0.6b.md#which-weights-carry-it).

These numbers were produced by the laboratory harness that shares this protocol, not by this
package's `run` command: v0.1.0 loads only the documented toy format. The per-item evidence,
the manifest hash and the independent re-check script live in `docs/real-model-qwen3-0.6b.md`.

### Real model: Qwen3.5-0.8B, what a load and a forward pass cost

Measured once on CPU, in bfloat16, from the public `Qwen/Qwen3.5-0.8B` snapshot — same weights,
same revision, both files re-hashed before loading:

| measurement | value |
| --- | --- |
| loading the checkpoint (2 files, 1.75 GB) | 95.64 s |
| peak working set before load / after load / after one forward | 0.38 / 3.42 / 3.49 GiB |
| prefill latency, 64 tokens (3 runs, median) | 0.61 / 0.31 / 0.38 s → 0.38 s |
| logits | `[1, 64, 248320]`, all finite |

This is an engineering probe, not a quality measurement: there is no generation loop, the input is
random token ids, and two optional kernels (`causal_conv1d`, `flash-linear-attention`) are missing,
so the reference PyTorch path — the slow one — is what ran. Details, the architecture census and the
five things this number cannot tell you are in `docs/real-model-qwen3.5-0.8b.md`; the path-free
evidence file is `docs/evidence/qwen35_forward.json`.


## Reproduce

Two commands, no GPU, no downloads:

```bash
python -m quantscope.cli reproduce   # recompute all 810 published numbers from the evidence bundle
python -m quantscope.cli demo --out runs/demo && python -m quantscope.cli verify --run runs/demo/run
```

`reproduce` re-derives every percentage in the README and in the linked study from the numbers stored
next to it (`docs/evidence/ff_evidence.json`) and fails loudly on a single mismatch; it never reads a
model, a dataset or the network. See `docs/reproduce.md` for what each check means, the pinned
environment, and the per-stage commands.
The repository ships no model weights and no third-party benchmark items; `data/sample_questions.jsonl`
contains 20 questions written for this repository.

## Limits

- Accuracy on a multiple-choice set is the only thing measured. Throughput, latency, memory and
  perplexity are out of scope.
- The `demo` model is a synthetic toy used to demonstrate the pipeline. Its numbers say nothing
  about real language models.
- v0.1.0 loads the documented toy format. Loading Hugging Face checkpoints is the next release and
  will be recorded in `docs/reproduce.md` with its own evidence, not announced here in advance.
- A run is only comparable to another run with the same protocol id, the same question file hash
  and the same sample count; the manifest records all three so a mismatch is visible.

## License

MIT. See `LICENSE`.
