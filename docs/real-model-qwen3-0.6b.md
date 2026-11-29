# Real model: Qwen3-0.6B, 600 multiple-choice questions

This page records one real evaluation so a reader can check the numbers in the README instead of trusting them. It is deliberately narrow: one model, one slice of questions, one run, CPU only.

> **Status (2026-11-26): the depth and granularity conclusions on this page are withdrawn.**
>
> Two measurement defects were found after the results below were published.
>
> 1. **Truncation.** The layer-ablation scorer passed `max_tokens=96` together with
>    `truncation=True`, so 48.3% of the 600 questions arrived as a fragment that ended
>    mid-option, without the answer instruction and without the assistant turn. Feeding
>    the prompts whole moves the float32 baseline from 28.5% to 30.5%. The four-format
>    table below was produced by different lab-side code that never truncated, which is
>    why its FP32 row already reads 30.5% and is unaffected.
>
> 2. **Position bias.** Swapping the correct option into A/B/C/D moves the hit rate
>    between 85% and 5%, identically in the baseline and in all three quantised
>    conditions. The scorer reads the option's position far more than its content.
>
> With those defects known, the honest reading of the baseline is: **30.5% with a 95%
> interval of [26.95%, 34.30%], against a constant-answer-C baseline of 29.7%.** The
> interval contains the constant baseline, so this checkpoint does not show measurable
> answering ability on this slice at all — and a "collapse" measured on top of that is
> a collapse of a distribution, not of an ability.
>
> The three granularities, re-measured without truncation and with the bias reported:
> g32 25.5% [22.18, 29.14], g64 20.3% [17.31, 23.74], g128 22.3% [19.18, 25.84]. All
> three intervals overlap, so they cannot be ranked against each other.
>
> Sections marked **[withdrawn]** below carry conclusions that this measurement cannot
> support. `docs/evidence/fair_remeasure.json` holds the replacement numbers.


## What was measured

- Model: `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`, 9 files. `model.safetensors` SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`; every file's hash is in the evidence bundle.
- Question set: 600 records from `C-Eval validation slice`, spread over the subjects present in that slice. The prepared file's SHA-256 is `96698562431d96fa963fef8d070bb8249e26347c6f7014155ca61d5373166680` and the prompt text's SHA-256 is `2e4a0b1a142b024ae02fd5b63e8b5155e5120818c1fb5d4af3be748af2293956`. The questions themselves are not redistributed here; see `reproduce.md` for why.
- Protocol: `quantscope-choice-logits-v2` — one chat-template prompt per question, 0 examples, reasoning off, score = last-position single-token A/B/C/D logits, prediction = argmax. No sampling, no free-form generation.
- Environment: Python 3.12.10, torch 2.6.0+cu124, transformers 5.23.0, device `cpu`, dtype `torch.float32`, group size 64, INT4 bits 4, `lm_head` excluded from quantization.

## Results

| weight format | correct | accuracy | 95% interval | delta vs FP32 | 95% interval on the paired delta | FP32 right → wrong | FP32 wrong → right |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 183 / 600 | 30.50% | [26.83%, 34.17%] | — | — | — | — |
| INT8 dynamic (PyTorch) | 136 / 600 | 22.67% | [19.33%, 25.83%] | -7.83 pp | [-11.33 to -4.50] pp | 80 | 33 |
| INT4 RTN, group 64 | 177 / 600 | 29.50% | [25.83%, 33.33%] | -1.00 pp | [-5.33 to +3.50] pp | 95 | 89 |
| ternary (1.58-bit) | 160 / 600 | 26.67% | [23.17%, 30.33%] | -3.83 pp | [-9.50 to +2.00] pp | 162 | 139 |

## What each format actually chose

Accuracy alone hides one failure mode: a format that answers the same letter every time still scores whatever that letter happens to earn. This table counts the letters each format picked over the whole run, and the last column is what always answering the most common gold letter would score on the same questions.

| weight format | A | B | C | D | most common pick | accuracy | constant-answer baseline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 | 454 | 93 | 13 | 40 | A (75.7%) | 30.50% | 29.67% (always C) |
| INT8 dynamic (PyTorch) | 476 | 59 | 26 | 39 | A (79.3%) | 22.67% | 29.67% (always C) |
| INT4 RTN, group 64 | 96 | 426 | 5 | 73 | B (71.0%) | 29.50% | 29.67% (always C) |
| ternary (1.58-bit) | 1 | 0 | 0 | 599 | D (99.8%) | 26.67% | 29.67% (always C) |

The ternary (1.58-bit) row is not a slightly worse model. It answered **D** on 599 of 600 questions; its next most frequent letter appears 1 times, and the one answer that was not D happened to be right as well. Its 26.67% is therefore the value of one constant: 159 of the 600 questions have D as the gold answer. The paired delta compares a constant with a model and should not be read as a claim about how much quality that format costs.

Every accuracy is also read against the constant-answer baseline of 29.67% (always C). Only FP32 clears it, by 0.83 pp. INT8 dynamic (PyTorch), INT4 RTN, group 64, ternary (1.58-bit) sits at or below that baseline, so on this slice those scores are indistinguishable from answering one letter every time.

The counts, shares and constant-answer figures are recomputed from this bundle by `python -m quantscope.cli reproduce`; the bundle is `docs/evidence/answer_distribution.json`.

## [withdrawn] One layer at a time, not four at a time

The four-format table above quantises every attention and MLP matrix in the model. It does not say how many layers have to lose their float32 weights before the model stops answering, and the first attempt could not say either: it quantised blocks of 4 layers, so its rungs sat at 16 and 20 quantised layers, and the collapse happens between them. Sweeping one layer at a time on the same 60-question slice makes it visible.

| quantised layers | FP32 layers | correct | most common answer | its share | mean abs logit drift |
| --- | --- | --- | --- | --- | --- |
| 12 | 16 | 17 / 60 (28.3%) | D (73.3%) | 18.26 |
| 13 | 15 | 18 / 60 (30.0%) | D (51.7%) | 18.02 |
| 14 | 14 | 13 / 60 (21.7%) | B (61.7%) | 14.50 |
| 15 | 13 | 14 / 60 (23.3%) | A (41.7%) | 19.72 |
| 16 | 12 | 15 / 60 (25.0%) | A (50.0%) | 20.35 |
| 17 | 11 | 12 / 60 (20.0%) | D (45.0%) | 18.21 |
| 18 | 10 | 10 / 60 (16.7%) | A (100.0%) | 21.56 |
| 19 | 9 | 14 / 60 (23.3%) | B (63.3%) | 19.86 |
| 20 | 8 | 15 / 60 (25.0%) | A (58.3%) | 19.50 |
| 21 | 7 | 12 / 60 (20.0%) | B (51.7%) | 20.70 |
| 22 | 6 | 19 / 60 (31.7%) | C (55.0%) | 19.91 |
| 23 | 5 | 15 / 60 (25.0%) | D (100.0%) | 20.18 |
| 24 | 4 | 11 / 60 (18.3%) | A (95.0%) | 21.81 |
| 25 | 3 | 15 / 60 (25.0%) | D (98.3%) | 22.34 |
| 26 | 2 | 15 / 60 (25.0%) | D (100.0%) | 18.74 |
| 27 | 1 | 15 / 60 (25.0%) | D (100.0%) | 20.04 |
| 28 | 0 | 15 / 60 (25.0%) | D (98.3%) | 24.94 |
![Share of the most common answer as the first N layers are ternarized](img/fig-layer-collapse.svg)


Three readings matter. First, the float32 model on this slice answers 13 of 60 correctly and picks A 65.0% of the time, so these accuracies sit on a 60-question sample and are not comparable with the 600-question table above.

Second, the first collapse is at **18 quantised layers**: every one of the 60 answers is A. That is not a slightly worse model — at that prefix the accuracy is exactly the constant-answer score for that letter, because the slice contains that many questions with that letter as the gold answer.

Third, it is not monotone. Prefixes from 19 to 22 layers answer with several letters again, and from 23 layers on the model settles on one letter (D) for every remaining prefix up to all 28. A collapse that appears, disappears and returns cannot be attributed to one block; it is a property of how many layers have already lost their float32 weights.

These rows are recomputed by `python -m quantscope.cli reproduce` from `docs/evidence/prefix_scan.json`, which carries the protocol, the per-prefix histograms and the collapse ordering.

## [withdrawn] Which weights carry it

The sweep says *how much* of the model has to lose its float32 weights before it stops answering, not *what* it loses. So fix the depth at 18 quantised layers (every answer the same letter) and put one class of weight back: the same 60 questions, the same quantiser everywhere else.

| put back in float32 | quantised matrices | correct | most common answer | its share |
| --- | --- | --- | --- | --- |
| none: every matrix quantised | 126 of 126 | 10 / 60 | A (100.0%) | 100.0% |
| attention (q, k, v, o) | 54 of 126 | 11 / 60 | D (78.3%) | 78.3% |
| MLP (gate, up, down) | 72 of 126 | 11 / 60 | A (60.0%) | 60.0% |
| the last quantised layer (17) | 119 of 126 | 12 / 60 | D (45.0%) | 45.0% |
| the first layer (0) | 119 of 126 | 10 / 60 | A (100.0%) | 100.0% |
| q projection | 108 of 126 | 10 / 60 | A (95.0%) | 95.0% |
| k projection | 108 of 126 | 13 / 60 | A (36.7%) | 36.7% |
| v projection | 108 of 126 | 14 / 60 | B (48.3%) | 48.3% |
| o projection | 108 of 126 | 9 / 60 | A (90.0%) | 90.0% |
| gate projection | 108 of 126 | 20 / 60 | A (31.7%) | 31.7% |
| up projection | 108 of 126 | 10 / 60 | A (100.0%) | 100.0% |
| down projection | 108 of 126 | 6 / 60 | A (51.7%) | 51.7% |

Restoring any of these breaks the collapse: attention (q, k, v, o), MLP (gate, up, down), the last quantised layer (17), k projection, v projection, gate projection, down projection. Restoring the others does not (the first layer (0), q projection, o projection, up projection). The four singles that do break it are not interchangeable — restoring the last quantised layer alone redistributes the answers, while restoring the first layer changes nothing, so the damage is not spread evenly over the depth.

The tensor numbers say the split is not about *how much* was rounded. Across the 126 matrices of the 18 layers, every projection kind loses about the same fraction of its weights to zero (31.1% to 31.7%) and lands at about the same relative error (0.514 to 0.527), so no class is being rounded harder than another. What differs is where that error points once it is summed through the rest of the network.

Read this table with the sample in mind: 60 questions, so a share that moves by a tenth is a handful of answers, and a single condition is not enough to rank two classes. What it does support is the coarse split — some classes are load-bearing for the collapse and others are not.

### The same ablation at 600 questions

Putting one class of weight back is the kind of result that can turn on a handful of answers, so the ablation runs again over 600 questions, with the same 18 quantised layers and the same quantiser. The table keeps both sample sizes next to each other for every class.

| put back in float32 | 60 questions: share | 600 questions: share | 600 questions: correct |
| --- | --- | --- | --- |
| none: every matrix quantised | 100.0% | 99.3% | 121 / 600 |
| attention (q, k, v, o) | 78.3% | 75.8% | 140 / 600 |
| MLP (gate, up, down) | 60.0% | 56.3% | 132 / 600 |
| the last quantised layer (17) | 45.0% | 45.2% | 139 / 600 |
| the first layer (0) | 100.0% | 99.5% | 120 / 600 |
| q projection | 95.0% | 92.0% | 122 / 600 |
| k projection | 36.7% | 35.5% | 136 / 600 |
| v projection | 48.3% | 46.8% | 146 / 600 |
| o projection | 90.0% | 88.5% | 124 / 600 |
| gate projection | 31.7% | 35.2% | 156 / 600 |
| up projection | 100.0% | 97.0% | 124 / 600 |
| down projection | 51.7% | 53.2% | 131 / 600 |

The classes that break the collapse on both sample sizes: attention (q, k, v, o), MLP (gate, up, down), the last quantised layer (17), k projection, v projection, gate projection, down projection.

o projection joins them at the larger sample (90.0% at 60 questions, 88.5% at 600). Both of those shares sit around the 0.90 line this page uses to call a row collapsed, so whether that class belongs in the list is not resolved by either sample size — it is the one cell of the table that the data does not settle.

None of the restores recovers the float32 model: the best single restore (gate projection) answers 156 of 600 (26.0%), while the same checkpoint in float32 answers 171 of 600 (28.5%). A surviving condition says which weights carry the damage; it is not a cheaper format.

The tensor numbers do not move with the sample size, because they do not depend on any question: the 126 matrices of those 18 layers still lose 31.1% to 31.7% of their weights to zero and still sit at relative error 0.514 to 0.527, whatever the questions say.

## [withdrawn] The same sweep at ten times the questions

Sixty questions is enough to locate a collapse, not enough to defend one. The same prefix sweep therefore runs again over 600 questions, drawn as the first 600 rows of the same C-Eval validation file as the 60-question slice, so the smaller sample is a prefix of the larger one rather than a different draw.

| quantised layers | 60 questions: letter (share) | 60 accuracy | 600 questions: letter (share) | 600 accuracy |
| --- | --- | --- | --- | --- |
| 12 | D (73.3%) | 17 / 60 (28.3%) | D (71.5%) | 166 / 600 (27.7%) |
| 13 | D (51.7%) | 18 / 60 (30.0%) | D (53.7%) | 164 / 600 (27.3%) |
| 14 | B (61.7%) | 13 / 60 (21.7%) | B (61.8%) | 146 / 600 (24.3%) |
| 15 | A (41.7%) | 14 / 60 (23.3%) | A (43.5%) | 146 / 600 (24.3%) |
| 16 | A (50.0%) | 15 / 60 (25.0%) | A (44.2%) | 142 / 600 (23.7%) |
| 17 | D (45.0%) | 12 / 60 (20.0%) | A (45.2%) | 139 / 600 (23.2%) |
| 18 | A (100.0%) | 10 / 60 (16.7%) | A (99.3%) | 121 / 600 (20.2%) |
| 19 | B (63.3%) | 14 / 60 (23.3%) | B (60.2%) | 152 / 600 (25.3%) |
| 20 | A (58.3%) | 15 / 60 (25.0%) | A (61.7%) | 140 / 600 (23.3%) |
| 21 | B (51.7%) | 12 / 60 (20.0%) | B (52.8%) | 132 / 600 (22.0%) |
| 22 | C (55.0%) | 19 / 60 (31.7%) | C (52.8%) | 148 / 600 (24.7%) |
| 23 | D (100.0%) | 15 / 60 (25.0%) | D (99.0%) | 160 / 600 (26.7%) |
| 24 | A (95.0%) | 11 / 60 (18.3%) | A (92.7%) | 128 / 600 (21.3%) |
| 25 | D (98.3%) | 15 / 60 (25.0%) | D (98.8%) | 159 / 600 (26.5%) |
| 26 | D (100.0%) | 15 / 60 (25.0%) | D (100.0%) | 159 / 600 (26.5%) |
| 27 | D (100.0%) | 15 / 60 (25.0%) | D (99.8%) | 159 / 600 (26.5%) |
| 28 | D (98.3%) | 15 / 60 (25.0%) | D (99.7%) | 160 / 600 (26.7%) |

- Collapsed at 60 questions: 18, 23, 24, 25, 26, 27, 28
- Collapsed at 600 questions: 18, 23, 24, 25, 26, 27, 28
- Same set: yes
- Constant-answer baselines: at 60 questions A 16.7%, B 28.3%, C 30.0%, D 25.0%; at 600 questions A 20.3%, B 23.5%, C 29.7%, D 26.5%

The collapsed sets are identical, so the cliff is not a small-sample artefact. The one row whose leading letter changes is the last prefix before the first collapse, and its shares overlap at the two sample sizes — that is a few letters trading places, not a difference the data supports.

### What a collapsed row actually scores

A row that answers one letter on nine questions in ten looks like a collapse, but its accuracy is not automatically better than printing that letter. Comparing each collapsed row's accuracy interval with the score of always answering that letter is what turns "it collapsed" into a statement about knowledge.

| sample | quantised layers | letter | accuracy | always that letter | verdict |
| --- | --- | --- | --- | --- | --- |
| 60 | 18 | A | 16.7% | 16.7% | not proven to differ from always-A |
| 60 | 23 | D | 25.0% | 25.0% | not proven to differ from always-D |
| 60 | 24 | A | 18.3% | 16.7% | not proven to differ from always-A |
| 60 | 25 | D | 25.0% | 25.0% | not proven to differ from always-D |
| 60 | 26 | D | 25.0% | 25.0% | not proven to differ from always-D |
| 60 | 27 | D | 25.0% | 25.0% | not proven to differ from always-D |
| 60 | 28 | D | 25.0% | 25.0% | not proven to differ from always-D |
| 600 | 18 | A | 20.2% | 20.3% | not proven to differ from always-A |
| 600 | 23 | D | 26.7% | 26.5% | not proven to differ from always-D |
| 600 | 24 | A | 21.3% | 20.3% | not proven to differ from always-A |
| 600 | 25 | D | 26.5% | 26.5% | not proven to differ from always-D |
| 600 | 26 | D | 26.5% | 26.5% | not proven to differ from always-D |
| 600 | 27 | D | 26.5% | 26.5% | not proven to differ from always-D |
| 600 | 28 | D | 26.7% | 26.5% | not proven to differ from always-D |

Every one of those rows scores what its constant-answer baseline scores, within the interval. So the sweep says where the model stops answering, and it does not say that whatever it keeps answering is worth anything: at those depths the model has not been shown to differ from printing one letter.

These rows are recomputed by `python -m quantscope.cli reproduce` from `docs/evidence/scaling_check.json`, which carries both sweeps' histograms, the accuracy intervals and the verdict table.

## [withdrawn] The collapse belongs to one quantiser, not to eighteen layers

Everything above fixes the group size at 64. Group size is the width over which one scale factor is shared, so changing it changes the quantiser itself — which makes the obvious control worth running: the same 18 quantised layers, the same 600 questions, at group sizes 32, 64, 128.

| group size | all-quantised answer | share of that letter | correct | collapsed |
| --- | --- | --- | --- | --- |
| 32 | C | 67.2% | 159 / 600 | no |
| 64 | A | 99.3% | 121 / 600 | yes |
| 128 | A | 88.0% | 135 / 600 | no |

Only group size 64 reaches 90% on one letter. At group size 32, 128 the model still spreads its answers, so "eighteen layers collapses the model" is a statement about group-64 absmean quantisation and not about depth on its own.

- At group size 32 the same depth answers 159 of 600 correctly — 26.5%, against the float32 model's 28.5% — with C leading at 67.2%.
- At group size 128 the same depth answers 135 of 600 correctly — 22.5%, against the float32 model's 28.5% — with A leading at 88.0%.

The rest of this page stays on group size 64, because that is the setting the earlier runs used and changing it mid-comparison would mix two quantisers into one table. What this section establishes is narrower and firmer: the cliff is not a law of 1.58-bit weights, it is the behaviour of this scale-sharing width on this checkpoint.

The weight-level relative error is close to 0.51 at every one of these widths: 0.509 to 0.522 at group 32, 0.514 to 0.527 at 64, 0.516 to 0.530 at 128. So the collapse is not a story about coarser groups destroying more of the weights - the error barely moves. Whatever separates the three rows lives in how the error is distributed across the matrix, not in how large it is, and this page does not identify what.

These rows are recomputed by `python -m quantscope.cli reproduce` from `docs/evidence/granularity.json`.

Three hypotheses about why group 64 is the worst of the three were tested and all three were falsified on the stored weights. They are recorded here because a reader should know which explanations have been ruled out.

First, the error is not larger at 64: the weight-level relative error is 0.5141-0.5272 at 64, against 0.5094-0.5222 at 32 and 0.5164-0.5297 at 128, a spread of about four percent while the answer entropy differs by a factor of nineteen.

Second, no output channel is deleted: across the first, ninth and eighteenth layers, the number of output channels whose entire row rounds to zero is zero at every group size. The 31% zero fraction is element-level, not channel-level.

Third, the same weights are zeroed at every width: the Jaccard overlap between the zero-element masks is 0.90 to 0.95, so the three quantisers are not sacrificing different weights. And the recovered matrices all sit at a cosine of 0.886 / 0.884 / 0.883 against float32, a difference of three parts in ten thousand that runs the wrong way to explain the collapse.

Amplitude, position and direction of the weight error are therefore all decoupled from the collapse. On the stored weights the three quantisers are almost indistinguishable, which puts the difference in the forward pass rather than in the weights, and this page does not measure that. The explanation remains open.

## [withdrawn] An attempt to explain the depth, and why it failed

The sweep says where the model stops answering; it does not say why the cost is paid at that depth rather than at another. The natural next measurement is how far the hidden state drifts from its float32 value as more layers are quantised — a drift curve growing with depth would be the mechanism. This section reports that measurement because it did not work, and the failure is the informative part.

The relative Frobenius drift is bounded above by $\sqrt{2}$ ≈ 1.414, and the first quantised layer alone already moves the state by 0.813. Every prefix from 4 to 28 layers lands at 1.453–1.511, which is the bound, not a depth-dependent quantity.

The curve is not simply flat, and the shape matters. Quantising the very first layer already moves the state by 0.81. Layers 1 to 23 then add almost nothing: the drift sits between 0.966 and 0.973 across twenty-three quantised layers. Layers 24 to 27 push it from 0.98 to 1.04, and the final layer jumps to 1.46 - nearly the bound in one step. So the growth is not spread evenly across depth: it is a first-layer jump plus a last-layer jump, which is why the interaction factor computed from the whole curve cannot be read as layers amplifying each other.

That shape is the most useful thing this measurement produced, even though it did not answer the question it was built for: whatever carries the damage is concentrated at the two ends of the network, not accumulated evenly layer by layer.

What would be needed instead: a metric bounded away from saturation — the logit margin on the correct answer, or the per-layer relative error of the attention output rather than the full hidden state — measured at the same depths. That is not done here, and this page does not claim a mechanism for the cliff.

The numbers above are recomputed by `python -m quantscope.cli reproduce` from `docs/evidence/amplification.json`, which also records the saturation verdict so a reader can see the measurement was retired rather than quietly dropped.

## What the intervals say, and what they do not

The paired interval resamples the per-question outcomes with the same seed the bundle records (12345, 4000 resamples), so it can be recomputed from the stored 0/1 sequence instead of believed.

- **INT8 dynamic (PyTorch)**: -7.83 pp, interval [-11.33 to -4.50] pp — the loss survives its own noise. It broke 80 answers FP32 got right and rescued 33.
- **INT4 RTN, group 64**: -1.00 pp, interval [-5.33 to +3.50] pp — this interval still contains zero, so the loss is not established here. It broke 95 answers FP32 got right and rescued 89.
- **ternary (1.58-bit)**: -3.83 pp, interval [-9.50 to +2.00] pp — this interval still contains zero, so the loss is not established here. It broke 162 answers FP32 got right and rescued 139.

So the honest summary is two-sided: INT8 dynamic (PyTorch) is worse than FP32 by an amount its own interval excludes zero for, while INT4 RTN, group 64, ternary (1.58-bit) cannot be separated from noise on this set. Ordering the two crossing formats against each other is not supported either — their intervals overlap heavily.

## The scoring method decides whether there is anything to measure

Everything above reads the last-position logits of the four letters A/B/C/D and takes the
argmax. That asks the model to *name* an option, and on this checkpoint it mostly answers
whatever letter sits in a favoured slot. The same 600 questions, scored three ways:

| readout | correct | accuracy | 95% interval | against constant-C 29.67% |
| --- | --- | --- | --- | --- |
| letter argmax (the protocol used above) | 161 / 600 | 26.83% | [23.44%, 30.52%] | **below** |
| option log-likelihood | 202 / 600 | 33.67% | [30.00%, 37.54%] | above |
| log-likelihood / option length (`acc_norm`) | 217 / 600 | 36.17% | [32.42%, 40.09%] | above |

The middle and bottom rows never look at A/B/C/D. The question and all four options go into
the prompt, and the score is the mean log-probability the model assigns to each option's own
tokens; `acc_norm` divides by token count so long options are not penalised for being long.
With no letter slot in the readout there is no slot to favour.

Position bias, measured the same way as above (the correct option is swapped into each slot):

| slot | letter argmax | option log-likelihood |
| --- | --- | --- |
| A | 85% | 43% |
| B | 23% | 28% |
| C | 2% | 28% |
| D | 11% | 35% |
| **spread** | **83 pp** | **15 pp** |

A third check, because a scorer that reads position should move when the options move: the
four options were permuted with a fixed seed on 200 questions. `acc_norm` scored 35.0%
[28.73%, 41.84%] in the original order and 36.5% [30.14%, 43.37%] shuffled — a shift of 1.5
points, well inside the intervals. The letter-argmax readout, subjected to the same
permutation, moves between 85% and 2%.

So the honest summary of this page is: **with the readout the earlier sections used, this
checkpoint scores below a constant answer and no capability is visible; with a readout that
does not encode option position, the same checkpoint reaches 36.2%, which is above the
constant baseline but still far from published C-Eval numbers for this model class.** The
"collapse" sections are withdrawn for exactly this reason — they were measuring a readout
that had almost no signal to lose.

What this does *not* establish: how much quantization costs. That question needs the
`acc_norm` readout applied to each quantized condition, which the next run will do. Until
then the format table above stays as it is, with its intervals, because those numbers were
measured and the intervals say what they support.


## What eighteen layers of ternary weights actually cost

With the readout from the section above (option log-likelihood, length-normalised), the
first eighteen layers were quantised and the same 600 questions re-asked. 126 matrices per
condition, identical protocol, no truncation.

| condition | correct | accuracy | 95% interval | delta vs baseline | right→wrong | wrong→right |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 baseline | 217 / 600 | **36.17%** | [32.42%, 40.09%] | — | — | — |
| 18 layers, group 32 | 151 / 600 | **25.17%** | [21.86%, 28.79%] | **-11.00 pp** | 160 | 94 |
| 18 layers, group 64 | 145 / 600 | **24.17%** | [20.91%, 27.75%] | **-12.00 pp** | 164 | 92 |
| 18 layers, group 128 | 149 / 600 | **24.83%** | [21.54%, 28.44%] | **-11.33 pp** | 158 | 90 |
| constant answer C | 178 / 600 | 29.67% | — | — | — | — |

Three things follow, and one of them retires an earlier claim outright.

**The cost is real and it is large.** Going from 36.17% to roughly 25% is not noise: net
losses are 66, 72 and 68 questions across the three conditions, with twice as many
right-to-wrong flips as wrong-to-right ones. Quantisation is systematically turning correct
judgements into incorrect ones.

**Granularity does not matter in this range.** The three intervals overlap pairwise — g32
with g64, g32 with g128, g64 with g128. Changing the group size from 32 to 128 moves the
accuracy by less than one point. Whatever the group size is buying, it is not accuracy at
this depth. That retires the "group 64 is a special point" claim, which was an artefact of
the letter-argmax readout: with a readout that has no signal, "collapsed" and "did not
collapse" were just one threshold drawn across noise.

**Two of the three land below random guessing.** A four-way question answered blindly
scores 25%. g64 (24.17%) and g128 (24.83%) sit below that line; g32 (25.17%) sits just
above it. All three are within one point of each other and of 25%, so this is a boundary
case rather than a ranking — but it does say the quantised model is not failing by refusing
to answer. A model that gave up would fall back to a constant, and a constant gets 29.67%.
It keeps producing confident, specific, wrong answers.

### What this does not explain yet

The standing hypothesis was that ternary weights hurt mostly through the per-group scale
being pulled around by high-norm dimensions, so a finer group should recover accuracy. At
full depth it recovers nothing: g32 and g128 differ by 0.34 points with overlapping
intervals.

Two readings are still open. Either the damage comes from having only three weight values
at all, in which case no scale partition can help; or eighteen layers is past the point
where the damage saturates, and a per-layer sweep would show granularity mattering before
that point. The per-layer sweep decides between them, and it is the next run.


## A sweep that failed, and why it is in here

The open question from the section above is whether the damage saturates by eighteen layers
or accumulates from the first. A per-layer sweep answers that, so one was run: quantise
layers 1..L for L = 1..18, measure 200 questions at each depth.

It came out unreadable, and the reason is worth more than the curve.

**200 questions has a 95% interval half-width of ±6.35 points.** The curve jumps 8 points
between layer 6 (−16.0 pp) and layer 8 (−8.0 pp) — more than twice the standard error — then
returns to −11.0 at layer 7. That is one number sampled eighteen times with noise, not a
shape.

Checked properly, against the baseline interval [28.7%, 41.8%]:

- **14 of 18 depths have an interval that overlaps the baseline.** At fourteen depths the
  measurement cannot tell the quantised model from the unquantised one.
- Only 4 depths (6, 11, 13, 18) sit clearly below the baseline, and they are scattered
  across the whole curve rather than clustered anywhere.

So this run does **not** locate where the damage starts. Reporting a "cliff" from it would
be the same mistake as the withdrawn sections: drawing a threshold across noise.

### What it would take

| difference to resolve | required SE | questions needed |
| --- | --- | --- |
| 8 points | 2.8 pp | ~270 |
| 5 points | 1.7 pp | ~700 |
| 3 points | 1.0 pp | ~2,100 |
| adjacent layers (~2-3 points) | 0.8 pp | ~3,000 |

The local C-Eval validation slice holds 600 questions in total. Reaching 3,000 means
switching to a training split or a different benchmark, which changes what is being
measured.

**Repeating the same questions several times and averaging is not a workaround.** The model
returns the same answer for the same input, so repetition narrows the printed interval
without narrowing the real one. It would be the most convincing-looking way to manufacture a
result here, which is why the sweep bundle records `complete: false` and states its own
verdict as `uninterpretable`.

### The one thing that does survive

**Layer 1 already costs 3.5 points, and the curve never has a flat-then-steep shape**: from
layer 5 onward it wanders between −7 and −16 with a mean near −11.5, matching the 600-question
full-quantisation figure of −11.0 pp.

So the cost accumulates from the first layer at a roughly uniform rate. That directly
contradicts the withdrawn "cliff at eighteen" claim, which said the first seventeen layers
were safe.

The granularity question stays open. Answering it needs a lower-variance statistic — a paired
per-question likelihood change rather than two independent accuracy rates — not more layers.


## The cost was overstated, and the granularity question has a two-part answer

Two runs finished after the sections above were written, and together they correct the
record in two different directions.

### More questions made the cost smaller

The slice held 1,337 distinct questions, not 600, so the same measurement was repeated on
all of them. Same model, same 18 layers, same readout:

| condition | correct | accuracy | 95% interval | delta vs baseline | net questions lost |
| --- | --- | --- | --- | --- | --- |
| FP32 baseline | 454 / 1337 | **33.96%** | [31.47%, 36.54%] | — | — |
| 18 layers, group 32 | 334 / 1337 | **24.98%** | [22.73%, 27.37%] | **-8.98 pp** | 120 |
| 18 layers, group 64 | 351 / 1337 | **26.25%** | [23.96%, 28.68%] | **-7.70 pp** | 103 |
| 18 layers, group 128 | 344 / 1337 | **25.73%** | [23.46%, 28.14%] | **-8.23 pp** | 110 |

The 600-question run reported -11.0, -12.0 and -11.3 points. **Those numbers were too
severe by about a quarter.** The 600 rows are the first 600 of these 1,337, so this is the
same slice measured more fully, not a different benchmark — and the larger sample is the
one to quote.

### Accuracy still cannot separate the granularities

All three intervals overlap pairwise even at 1,337 questions. On the score, group 64 is not
distinguishable from group 32.

### But the likelihood can, and strongly

A paired run put every one of 600 questions through all three granularities and recorded the
log-probability each assigned to the *correct* option. Pairing on the question removes its
difficulty from the variance, and the three come apart immediately:

| condition | mean log P(correct option) |
| --- | --- |
| FP32 | -4.244 |
| group 32 | **-18.884** |
| group 128 | -17.832 |
| group 64 | **-17.179** |

| comparison | mean difference | SE | z | 95% interval |
| --- | --- | --- | --- | --- |
| g32 vs g64 | **-1.705** | 0.107 | **-15.91** | [-1.915, -1.497] |
| g32 vs g128 | **-1.052** | 0.102 | **-10.28** | [-1.249, -0.850] |
| g64 vs g128 | **+0.653** | 0.081 | **+8.05** | [+0.495, +0.813] |

Every interval excludes zero by a wide margin. A 1.70-nat gap is a factor of e^1.70 ≈ 5.5 in
probability. On the same weights, the same questions, the accuracy comparison returns
p = 0.69, 0.94 and 0.81 — no signal at all.

**So the honest statement is that the two statistics disagree, and both are right.** Group
size changes how confident the model is in the correct answer, in a consistent order
(g64 > g128 > g32, the same order the 1,337-question accuracies show). It does not change
which answer wins often enough to move a 1,337-question score by more than noise, because
the confidence change lands on the decision boundary in both directions: net losses are 103,
110 and 120 questions against gross movements of 300+ each way.

### What this retires

The previous section's "granularity does not matter" was true about accuracy and false about
the model. The corrected statement is narrower and more useful:

> Group size moves the model's confidence in the correct answer by up to 1.7 nat in a fixed
> order, and that movement is invisible to accuracy at this sample size.

The scale-statistics measurement that would explain *why* g32 is worst was not run, so the
mechanism stays a hypothesis rather than a finding.


## A second experiment that cannot answer its own question

Having established that eighteen layers cost about 103 questions, the obvious next question is
*which matrices carry that loss*. If one projection class were responsible, restoring its
float32 weights should recover most of the gap, and that would be actionable.

The design: quantise all eighteen layers, then restore **one** projection class at a time.

| class restored | correct | change | share of the 103-question gap |
| --- | --- | --- | --- |
| gate_proj | 356 | **+5** | +5% |
| down_proj | 355 | **+4** | +4% |
| q_proj | 354 | **+3** | +3% |
| up_proj | 342 | **−9** | −9% |
| k_proj | 341 | **−10** | −10% |
| o_proj | 337 | **−14** | −14% |
| v_proj | 336 | **−15** | −15% |

**Four of the seven classes made accuracy go down.** Restoring a class to full precision
cannot damage the model, so those four numbers are measurement noise, not evidence.

The arithmetic says so directly:

| quantity | value |
| --- | --- |
| single-measurement binomial SD (n = 1337, p = 0.263) | **16.1 questions** (±1.2 pp) |
| SD of the difference between two classes | **22.8 questions** |
| spread across all seven classes | **20 questions** |

The spread is *smaller* than the noise of a single pairwise difference. No class can be
ranked against another, and the largest observed recovery (+5 questions) is a third of one
standard deviation.

So the honest statement is not "each class contributes under 5%". It is:

> This design cannot see a per-class effect. Its resolution is ±16 questions per measurement,
> and the question needs a resolution of a few questions.

The `restore_check` passed — after restoring every original weight the run scored 454/1337,
identical to float32 — so the negatives are not a weights-handling bug. They are noise, and
they are published as noise.

Doing this properly needs either roughly 21,000 questions for a 4-question resolution, or the
paired log-likelihood readout that resolved the granularity question at 600 questions. The
second is the next step.


## The same ablation, one ruler later, answers the question

The section above ended with a failure: restoring a projection class to float32 could not be
shown to help, four of seven classes even scored lower, and the spread across classes was
smaller than the noise. What changed here is only the ruler.

**Readout**: hits -> the log-probability the model assigns to the correct option.
**Design**: two independent rates -> a paired difference computed *within each question*.
**Unit**: questions recovered -> nats of correct-option likelihood recovered.

Questions, layers and group size are identical: 1337, 18, group 64.

The all-quantised condition loses **12.78 nats** of correct-option likelihood against float32
(-4.4459 -> -17.2252).

| class restored | delta loglik | SE | z | share of the 12.78-nat gap |
| --- | --- | --- | --- | --- |
| **down_proj** | **+6.7777** | 0.0687 | **+98.69** | **53.0%** |
| v_proj | +1.2089 | 0.0685 | +17.66 | 9.5% |
| o_proj | +1.0549 | 0.0609 | +17.33 | 8.2% |
| gate_proj | +0.9416 | 0.0632 | +14.91 | 7.4% |
| q_proj | +0.0299 | 0.0516 | +0.58 | 0.2% |
| k_proj | +0.0249 | 0.0715 | +0.35 | 0.2% |
| up_proj | -0.0509 | 0.0642 | -0.79 | -0.4% |

Four classes separate from zero with |z| between 14.9 and 98.7; three sit below |z| = 0.8.
**There is no grey zone** — the smallest significant z is nineteen times the largest
non-significant one. This is not a ranking picked out of noise; it is two separated groups.

### One class carries more than half

Restoring `down_proj` alone recovers 6.78 of the 12.78 nats — **53% of the entire cost**.
The other six sum to about 3.2 nats (25%), leaving roughly a fifth that no single class
accounts for.

That fits the architecture: `down_proj` is the MLP output projection, mapping the 1536-wide
intermediate back to the 896-wide hidden state, so its error is written straight into the
residual stream for every token and every hidden dimension. It is the most exposed matrix in
the block.

### The two rulers disagree in sign, not just in precision

| class | accuracy reading | paired likelihood reading |
| --- | --- | --- |
| down_proj | +4 questions | **+6.78 nats (z = 98.7)** |
| v_proj | **-15 questions** | **+1.21 nats (z = 17.7)** |
| k_proj | -10 questions | +0.02 nats (z = 0.35) |

`v_proj` looked like it made the model *worse* when restored. Under the paired likelihood it
is the second largest contributor. The same weights, the same questions, opposite readings.

### What this settles and what it does not

Settled: `down_proj` dominates, four classes contribute measurably, three contribute nothing
detectable, and accuracy could not see any of it at this sample size.

Not settled: where the remaining ~21% of the loss lives. Restoring classes one at a time is a
marginal measurement, not a partition, so an interaction between classes would look exactly
like this. Testing that needs combination runs rather than single-class runs.

Two independent runs produced every number above to four decimal places, and the bundle
stores all 1337 x 9 per-question values so each delta and standard error can be recomputed
from the file.


## The readout had a blind spot, and the output head found it

Every "full quantisation" number in the sections above quantised the seven projection types
inside the transformer blocks. Measured on this checkpoint:

| item | parameters |
| --- | --- |
| all Linear parameters | 595,984,384 |
| covered by the quantiser | **440,401,920 (73.9%)** |
| **`lm_head`, never touched** | **155,582,464 (26.1%)** |
| `embed_tokens`, never touched | 155,582,464 |

So the honest label for that condition is **"18 blocks quantised"**, not "fully quantised".
And the readout this project uses for every likelihood number -- the log-probability assigned
to the correct option -- passes straight through `lm_head`.

That also explains the 21.9% of loss no projection class accounted for. It was not an
interaction effect. A quarter of the parameters had never been quantised.

### Quantising the head does something strange

Three conditions, 600 questions, paired within each question against float32:

| condition | correct-option log-likelihood | delta vs fp32 |
| --- | --- | --- |
| fp32 | -4.2459 | — |
| 18 blocks only | -17.1760 | -12.9301 |
| **head only** | **-4.5108** | **-0.2649** |
| **blocks + head** | **-14.8129** | **-10.5670** |

Quantising the head alone is nearly harmless (-0.26 nats). But quantising it *together* with
the blocks leaves total damage at 10.57 nats — **2.36 nats less than the blocks alone**.

`head marginal = +2.3631 nat, SE 0.0692, z = +34.17`. The interaction term is +2.6280 nats
against an additive prediction of -13.1951.

Taken alone, that would read as "quantising the head repairs 18% of the damage".

### Accuracy says the opposite

The same weights, the same 600 questions, scored the ordinary way:

| condition | accuracy | top1-top2 margin | correct-option loglik |
| --- | --- | --- | --- |
| fp32 | 36.3% (218/600) | 0.803 | -4.25 |
| 18 blocks only | 24.2% (145/600) | **0.910** | -17.18 |
| blocks + head | **23.3% (140/600)** | **0.579** | -14.81 |

- the likelihood **improves** by 2.36 nats
- accuracy **drops** 5 questions
- the decision margin **collapses** from 0.910 to 0.579 — a 36% loss of separation

**The likelihood gets better and the model gets slightly worse.**

### What that means

Ternarising `lm_head` compresses the whole logit vector. The correct option's log-probability
rises, but the wrong options rise as much or more, so the gap between best and second-best
shrinks and the ranking changes slightly.

The consequence is narrow and important:

> The correct-option log-likelihood is not monotone in capability once the head is quantised.
> It has to be reported together with accuracy and a margin measurement.

This does **not** invalidate the earlier results. Every one of them kept the head in float32,
which is exactly the regime where the likelihood readout proved reliable enough to resolve a
1.7-nat granularity effect at z = 16 and a 6.8-nat class effect at z = 99. What it does is
mark the boundary: outside that regime the single number is not enough.

### What is not established

The 5-question accuracy change is well inside one standard error at n = 600 (about 10
questions), so the *direction* is indicative rather than established — 1337 questions would be
needed to call it. The likelihood and margin changes are far outside noise; the accuracy change
is not. That asymmetry is itself the point: the two measurements do not carry equal evidence
here, which is why both are published.

A second thing is missing: the damage per parameter was not computed. The head is 26.1% of
linear parameters against the blocks' 73.9%, so a raw nat comparison between them is not a
fair one and this page does not make it.


## The head and the embedding are the same tensor, and that changes the ladder

The previous section called the head condition "head only". It never was. In this checkpoint
`tie_word_embeddings` is true: `lm_head` and `embed_tokens` are one 151936x1024 tensor, same
id, same `data_ptr`, and writing to either changes both. Measured directly — set a row of the
head to zero and watch the embedding row go to zero with it.

So there is no "head only" and no "embed only". They are one intervention, and every earlier
number labelled `head_only` was really head+embed together. That also explains why my first
attempt at a six-condition ladder produced two identical rows: the second condition undid the
first.

The ladder below names the condition for what it is.

### Four rungs, 800 questions, three readouts each

| condition | correct-option loglik | top1-top2 margin | accuracy |
| --- | --- | --- | --- |
| fp32 | -4.2934 | 0.8275 | **34.75%** (278/800) |
| 18 blocks only | -17.2334 | 0.9030 | **25.25%** (202/800) |
| tied embed/head only | -4.5638 | 0.8071 | **30.25%** (242/800) |
| **blocks + tied** | **-14.8560** | **0.5898** | **24.00%** (192/800) |

### What the rungs say

The full-quantisation condition — the first one in this project that touches every large
weight matrix — costs **10.75 accuracy points** (34.75% to 24.00%).

Quantising the tied tensor on its own costs **4.50 points**, which at this sample size is 2.9
standard errors: a real loss.

But adding it *on top of* the blocks costs only a further **1.25 points**, which is 0.8
standard errors and cannot be called at 800 questions.

And in the likelihood readout, adding it on top of the blocks *improves* the number by
**+2.38 nats (z = 38)** while the margin collapses from 0.9030 to 0.5898 and accuracy drops.

That is the same shape the previous section found, now measured with the condition named
correctly: ternarising the tied embed/head compresses the logit vector, the correct option's
log-probability rises, the wrong options rise as much or more, and the score goes down.

### The two sample sizes agree on the effects, not on the baselines

The ladder was run twice, at 800 and at 1337 questions. The fp32 baseline itself moves between
them (-4.2934 vs -4.4459) because the question sets differ. The effects do not:

| quantity | 800 questions | 1337 questions |
| --- | --- | --- |
| blocks-only delta | -12.9400 | -12.7793 |
| tied marginal delta | **+2.3774** | **+2.3612** |
| margin collapse | **-0.3132** | **-0.3097** |

The effect sizes agree to 0.016 nats and 0.0035 margin. The build script checks that on a
relative tolerance, because an absolute tolerance on a derived quantity fails purely from the
baseline moving — which is exactly what happened the first time it ran.

### Two tool defects behind these numbers

The 1337-question run was killed at the finish line: all four conditions printed, then the
process vanished before writing its file. `lm_head` is 151936x1024, and ternarising it builds
transient copies of that size; the peak was enough to get the process killed on an 8 GiB card
while the card showed 7804 MiB used. The script now releases the cache after every weight
write, flushes a `.partial.json` after every condition, and runs at whatever question count
leaves memory headroom. The 800-question run was killed the same way — and lost nothing,
because the flush already had it.

The second defect was my own check: it compared the two sample sizes on derived quantities
with an absolute 0.05 tolerance, which fails when the baseline shifts by 0.15 for reasons that
have nothing to do with the finding. It now compares relative effect size.


## Separating the tied tensor, and overturning the previous explanation

The section above attributed the tied embed/head's accuracy cost to output-logit scale
compression. That was a guess made necessary by the weights being one tensor. Untying them
makes the attribution checkable, and the check fails: **the damage is on the input side, not
the output side.**

Untying is done by setting `tie_word_embeddings = false` and giving `lm_head` its own
Parameter initialised from the shared weight. At fp32 the untied model must reproduce the tied
one exactly, and it does — max per-question drift `1.45e-06`, which is float rounding.

| condition | correct-option loglik | Δ loglik | Δ accuracy |
| --- | --- | --- | --- |
| fp32 (untied) | -4.2459 | — | 218/600 = 36.33% |
| **output head only** | **-3.4262** | **+0.8197 (z=+15.4)** | **218/600 — zero change** |
| **input embed only** | -4.0724 | **+0.1735 (z=+2.4)** | **180/600 = 30.00% (−38 questions)** |
| head + embed | -4.5108 | -0.2649 | 184/600 = 30.67% (−34) |
| tied both (blocks + tied) | -14.3307 | -10.0848 | 155/600 = 25.83% (−63) |
| blocks only | -16.4733 | -12.2274 | 135/600 = 22.50% (−83) |

### What the split shows

**Quantising the output head changes the score on exactly zero of 600 questions** while
raising the correct-option likelihood by 0.82 nats at z = 15.4.

**Quantising the input embedding costs 6.33 points** — 3.1 standard errors — while also
raising the likelihood, by 0.17 nats.

So the likelihood readout is not merely imprecise in this regime. It points the wrong way for
both components: it rises when accuracy is untouched, and it rises when accuracy falls.

The two do not add: their interaction term is **−1.26 nats**, so quantising both is worse than
the sum of the parts.

### Why the earlier explanation was wrong

With the weights tied, a single number covered two distinct interventions. The combined
result — accuracy down, likelihood up — was consistent with scale compression, and I wrote
that down. Untying shows the likelihood rise actually comes from the head, which touches
nothing that decides the ranking, while the accuracy loss comes from the embedding, which
decides which vectors tokens start from.

The lesson is narrower than "be careful": an experiment that cannot separate two mechanisms
will produce an explanation for whichever one is more intuitive. The tied model made the wrong
attribution almost inevitable.

### Two checker failures worth recording

The first version of this bundle omitted the fp32 baseline from its own condition table, so
the verification pass had nothing to check the deltas against — the bundle stated every delta
relative to a row it did not contain.

The second version's checker asserted that the correction text contained the word "output".
It does not; it says "compresses the logit vector". A checker that fails on vocabulary rather
than structure makes an evidence bundle hostage to phrasing, so the check is now structural:
the correction must name a previous claim, state a revision, the two must differ, and it must
record what forced the revision.


## When does mean log P(correct) track accuracy, and when does it lie?

Three conditions now have per-question data for both readouts, so the question can be asked
directly: what distinguishes the case where the likelihood agreed with the score from the two
where it contradicted it?

### The first hypothesis was wrong

I guessed the difference would be structural: that a working likelihood delta would correlate
with the option margin while a failing one would be a uniform shift.

Measured, `corr(delta loglik, delta margin)` is **-0.149 / -0.171 / -0.108** for blocks, head
and embedding — a spread of **0.063**. There is no structural difference to find. The
hypothesis is recorded as rejected rather than quietly dropped.

### What the data does support

Accuracy depends on the **ranking** of the four option scores. The mean log P(correct) depends
on their **level**. A likelihood change can only track a score change if it pushes questions
the model already got right down harder than questions it already got wrong — through that
asymmetry, and only through it, does the level move in a direction that also reorders.

Measured on the 218 questions the baseline answered correctly:

| condition | Δ on previously-right | Δ on previously-wrong | differential | Δ accuracy |
| --- | --- | --- | --- | --- |
| blocks only | -13.51 | -11.50 | **-2.01** | **-83 questions** |
| output head only | +0.44 | +1.04 | -0.60 | **±0 questions** |
| input embed only | -0.20 | +0.39 | -0.59 | -38 questions |

Only the blocks move the two groups apart by more than a nat, and only the blocks move
accuracy substantially.

The three regimes are distinct and all three are needed to make the point:

- **large and differential** — blocks push previously-correct questions down 2 nats harder
  than previously-wrong ones; the mean falls and the ranking follows.
- **large and common** — the head lifts everything together (+0.44 and +1.04); the mean rises
  and nothing reorders, so accuracy is untouched on all 600 questions.
- **small and differential** — the embedding nudges the two groups in opposite directions by
  only about 0.4 nats each, so the mean lands at +0.17, near nothing; but the per-question
  pushes are enough to carry 38 questions across the boundary.

The third regime is the dangerous one. A mean near zero reads as "no effect" while the
ranking has genuinely moved.

### A gap this exposed

No earlier bundle in this project stored per-question hits and per-question likelihood
together — every bundle that reports both reports them as aggregates. So this test could only
be run on the one experiment that happened to keep both, and it cannot be applied
retroactively to the granularity, layer-sweep or class-ablation results.

From here every bundle stores per-question `hits` alongside per-question `loglik`, which is
why `untie_deployment.json` and this diagnosis could be built at all.


## The metric gap came to a head, and exposed a wider problem

The class ablation is where the method problem finally became visible.

### What the earlier run published

Restoring `down_proj` recovers **53% of the quantisation cost** — measured on the correct-option
likelihood, in a design that stored no per-question hit data. Separately, an accuracy version of
the same experiment had four of seven classes going *negative* and was written off as
"cannot rank these". Both statements were in the record; neither could check the other.

### What happens when both are measured together

Run again, 600 questions, both readouts on the same questions and same weights:

| class | Δ loglik | z | Δ correct | differential |
| --- | --- | --- | --- | --- |
| **down_proj** | **+12.23** | **+71.7** | **+83** | −1.89 |
| up_proj | +2.75 | +21.8 | +19 | −1.68 |
| k_proj | +1.52 | +16.0 | +18 | −0.87 |
| q_proj | +1.40 | +22.0 | +7 | +0.07 |
| gate_proj | +1.03 | +8.6 | +10 | −1.58 |
| v_proj | +0.67 | +5.4 | **+27** | −1.02 |
| o_proj | +0.09 | +0.8 | +4 | −1.35 |

The full model loses **83 questions** (218 → 135). Restoring `down_proj` alone recovers
**exactly 83**. On accuracy it is not merely the largest contributor — it is the whole deficit.

And the classes do **not** rank the same way under the two readouts. Spearman ρ = **0.607**:

- by likelihood: down_proj > up_proj > k_proj > q_proj > gate_proj > **v_proj** > o_proj
- by accuracy:   down_proj > **v_proj** > up_proj > k_proj > gate_proj > q_proj > o_proj

`v_proj` is sixth by likelihood and second by accuracy. It buys 40 questions per nat; `q_proj`
buys 5. A ranking published from one readout is not a ranking under the other.

### Two of my explanations were wrong, and the data keeps correcting them

**First:** the previous section said the tied tensor's damage was output-side scale
compression. Untying showed it is input-side. That correction is above.

**Second:** the diagnosis section said the likelihood tracks accuracy to the extent it
penalises previously-correct questions harder than previously-wrong ones. That describes the
*direction* — every class here has a negative differential, and every class moves accuracy
up — but it does not describe the *magnitude*. The differentials span 1.96 nats across classes
while the questions recovered per nat span **9×**. A mechanism that varies by 2 where the
outcome varies by 9 is not the mechanism.

I am recording that as an open problem rather than proposing a third story. The bundle's
`limits` section says exactly this.

### The gap that made this hard, now closed

None of the 27 bundles published before this round stored per-question hits *and*
per-question likelihood together. That is why the 53% figure sat unchallenged for two rounds
and why the diagnosis could only be run on one experiment.

`scripts/readout_pair_guard.py` now enforces the rule mechanically: a bundle that reports both
an accuracy and a likelihood must store both per question, or `check_public.py` fails. Bundles
published before the rule are listed by name as recorded gaps — visible in every check run,
not silently forgiven. The guard was tested with four controls: a new bundle with aggregates
fails, a new bundle with per-question data passes, a grandfathered name with data passes, and a
grandfathered name without data is reported as an exemption rather than a failure.

This bundle is the first to satisfy it: 600 questions × 3 arrays × 8 conditions.


## Ruling out the obvious explanation for the efficiency spread

The previous section left one number unexplained: seven classes with near-identical
differentials (−1.89 to +0.07) but a **9× spread** in questions recovered per nat. A mechanism
that varies by 2 while the outcome varies by 9 is not a mechanism.

The obvious candidate was **size**. The projection types have different shapes in this
checkpoint, so "one nat" is bought from very different amounts of quantised weight:

| class | shape | parameters | share of block | hits per nat |
| --- | --- | --- | --- | --- |
| o_proj | 1024×1024 | 29,360,128 | 8.3% | **45.06** |
| v_proj | 512×1024 | 14,680,064 | 4.2% | 40.44 |
| k_proj | 512×1024 | 14,680,064 | 4.2% | 11.85 |
| gate_proj | 3072×1024 | 88,080,384 | 25.0% | 9.69 |
| up_proj | 3072×1024 | 88,080,384 | 25.0% | 6.90 |
| down_proj | 1024×3072 | 88,080,384 | 25.0% | 6.79 |
| q_proj | 1024×1024 | 29,360,128 | 8.3% | **4.99** |

Rank correlation between log(parameters) and log(hits per nat) is **−0.510** — consistent with
"smaller matrices are more efficient", which would close the question.

### The architecture supplies a free control

`q_proj` and `o_proj` are both **1024×1024, 29,360,128 parameters, 8.3% of the block, 28
matrices**. Identical in every respect that size could act through.

They recover **4.99 and 45.06 questions per nat** — a **9.04×** difference at identical size.

So the efficiency spread is not a size effect. Whatever it is depends on something about
*where a matrix sits and what it does*, not how much weight was quantised. That is consistent
with the project's earlier layer finding (that depth placement dominates matrix count), and it
is the direction the next experiment should take: hold parameter count fixed and vary
placement.

### What is still open

Three candidate explanations have now been raised and each has been tested and failed:

1. **structured vs uniform likelihood change** — correlations are indistinguishable (spread
   0.063);
2. **differential penalty on previously-correct questions** — sets the direction, misses the
   magnitude by a factor of 9;
3. **parameter count** — costs the same at q and o, which differ 9×.

I am recording this as three failures rather than proposing a fourth guess. The `verdict`
field of `class_efficiency.json` says "still_unexplained" in as many words.


## A retracted result: the ablation was measuring cumulative restores

The two sections above reported class results computed by a loop that restored one projection
class and never re-quantised it before the next iteration. Condition *k* therefore measured
**k classes restored**, not "this class restored".

The output looked completely healthy — significant z values, a restore check that passed, a
plausible ordering. The defect is visible only by putting the seven distances to fp32 side by
side:

| condition | distance to fp32 (broken run) |
| --- | --- |
| q_proj | 11.173 |
| k_proj | 11.028 |
| v_proj | 11.894 |
| o_proj | 12.356 |
| gate_proj | 11.567 |
| up_proj | 9.759 |
| **down_proj** | **0.000000** |

The seventh lands exactly on fp32 because the first six were already back. A one-class-at-a-time
ablation puts all seven in a narrow band.

### The corrected numbers

Every condition now starts from a fully quantised model:

| class | Δ correct | Δ loglik | z | distance to fp32 |
| --- | --- | --- | --- | --- |
| **o_proj** | **+34** | +1.244 | +11.0 | 11.419 |
| down_proj | **+27** | +0.983 | +7.0 | 11.613 |
| v_proj | +14 | −0.951 | −7.5 | 13.444 |
| gate_proj | +12 | −0.325 | −3.6 | 12.692 |
| up_proj | +10 | +0.284 | +3.2 | 12.168 |
| q_proj | +7 | +1.404 | +22.0 | 11.173 |
| k_proj | −1 | +1.513 | +15.4 | 11.071 |

Distances span 11.071–13.444, non-monotone, none near zero. Total deficit −83 questions.

### What this retracts

The claim that **`down_proj` alone recovers the whole accuracy deficit** is false. It recovers
**27 of 83**. `o_proj` recovers more — **34** — and becomes the largest single contributor.

That also dissolves the 9× efficiency spread reported in the previous section: `o_proj` and
`q_proj` are the same size, and in the corrupted run `o_proj` appeared at the wrong point in
the restore sequence. The efficiency comparison has to be recomputed from these numbers before
any statement about it is made again.

### What survives

The fp32 reference and the all-quantised baseline are unaffected — every condition was compared
against the same baseline measured before the loop. Only the per-class restorations were
corrupted.

Two of the three class-ablation scripts in this repository already had the reset
(`class_ablation.py` and `class_ablation_paired.py` re-quantise after each measurement), which
is why the round-4 53% figure is not implicated. Only `class_ablation_dual.py` lacked it.

### The guard that would have caught it

Distance to the reference has to fall in a band, not a slope:

- non-monotone,
- span wider than a nat,
- minimum well away from zero.

All three now run inside `reproduce`, and the bundle refuses to be written if any of them
fails. The retired bundle is kept under `docs/evidence/retracted/` with its numbers intact.


## The differential hypothesis is dead, and it took seven conditions to kill it

Earlier I proposed that mean log P(correct) tracks accuracy **to the extent the intervention
penalises previously-correct questions harder than previously-wrong ones**. That claim was
built on three conditions where the differentials all sat between −0.6 and −1.9, which looked
like agreement.

The corrected seven-condition run has three where the likelihood is significant and the
accuracy moves the *other* way:

| class | Δ loglik | z | Δ correct | differential |
| --- | --- | --- | --- | --- |
| k_proj | **+1.513** | **+15.4** | **−1** | −0.944 |
| v_proj | **−0.951** | **−7.5** | **+14** | −1.058 |
| gate_proj | **−0.325** | **−3.6** | **+12** | −0.532 |

Agreement is 4 of 7. Spearman(differential, Δ correct) = **−0.286**. The sign test — negative
differential means accuracy rises — returns **False**.

### The part that settles it

`k_proj`, `o_proj`, `up_proj` and `down_proj` all have negative differentials
(−0.944 / −0.597 / −0.885 / −1.148). **Same sign, opposite outcomes**: k_proj loses a
question, the other three gain 10 to 34.

A quantity that lives in the same range and separates into opposite results is not the
quantity driving the outcome.

### Three candidates, three refutations

| candidate | tested on | outcome |
| --- | --- | --- |
| structured vs uniform change | 3 conditions | correlations indistinguishable, spread 0.063 |
| differential penalty | 3 → 7 conditions | holds on 4, contradicted on 3, sign test False |
| parameter count | matched q/o pair | equal at q and o, which differ 5.5× |

The last row is recomputed from the corrected run: `o_proj` buys 27.33 questions per nat and
`q_proj` buys 4.99, at identical shape, parameter count and matrix count. The ratio moved from
9.04× (corrupted data) to **5.48×** (corrected) — still a large difference at identical size,
so the size refutation survives, but the number I published before was wrong.

### What I am not doing

I am not proposing a fourth mechanism. Three guesses in a row failed because each was tested
against whatever conditions existed at the time, and the first batch of conditions came from a
design that turned out to be broken. The honest state is: **the likelihood and the accuracy
disagree in a way this project cannot yet predict**, and the bundle records that as
`verdict.differential_is_sufficient: false` rather than as a story.

The discriminator that would matter next is where a class's error enters the residual stream,
which this design does not measure. That is a different experiment, not another reading of
these numbers.


## Net question change was the wrong number, and every class ranking used it

Three refuted mechanisms in a row prompted a different question: is "which class" even the
right axis? The projection classes sit at every depth, so if a class effect is really a depth
effect in disguise, ranking by class measures the wrong thing.

Twenty-one conditions — seven classes × three depth bands — with both readouts per question and
a reset before every condition.

### The result

Fixing one class inside one band (net correct, 400 questions, deficit −52):

| class | early (0–8) | middle (9–18) | late (19–27) | sum | best band |
| --- | --- | --- | --- | --- | --- |
| **o_proj** | +14 | **+32** | +21 | **+67** | middle |
| q_proj | +10 | +8 | +9 | +27 | early |
| up_proj | +10 | +12 | +3 | +25 | middle |
| v_proj | +3 | **+17** | +3 | +23 | middle |
| down_proj | +8 | **+2** | +12 | +22 | late |
| k_proj | **+1** | +6 | +10 | +17 | late |
| gate_proj | **+12** | −3 | −2 | +7 | early |

Band totals are **+58 / +74 / +56** — the load is spread almost evenly across depth, not
concentrated anywhere.

And some classes reverse sign with depth: `gate_proj` helps early (+12) and hurts later
(−3, −2); `k_proj` goes the other way (+1 → +10). These are depth effects that were being read
as class effects.

### But the table is the wrong table

The number in every cell is a **net**, and net is not what happened. Recomputing from the
per-question arrays for `o_proj`:

| band | questions **fixed** | questions **broken** | net |
| --- | --- | --- | --- |
| early | **49** | **35** | +14 |
| middle | **73** | **41** | +32 |
| late | **57** | **36** | +21 |

**"+14" is the residue of 84 questions moving in both directions.** In all 21 conditions the
gross movement exceeds twice the absolute net.

This project's class rankings — "o_proj is largest, down_proj second, k_proj useless" — were
all ordered by that residue.

### The bands fix different questions

The fixed sets barely overlap. Same class, different bands, mean Jaccard **0.129**:

- early ∩ middle = 19, early ∩ late = 14, middle ∩ late = 11
- union 138, sum 179

So restoring `o_proj` early and restoring it late repair mostly *different* questions. That is
why net effects do not add: `o_proj` summed across bands is +67 while the full-depth
restoration measured +34 on a different question set. Neither number is a partition of the
other, and the two runs share no baseline.

### What changes in practice

Every ablation bundle from here reports fixed, broken, net, and the pairwise overlap of fixed
sets. `reproduce` recomputes all four from the arrays, so a bundle cannot quietly publish only
the residue. The `publish_depth.py` guard refuses to write unless gross genuinely exceeds twice
the net in at least three quarters of conditions.


## Evidence

The run's own files are not redistributed in this repository, but their digests are recorded in the bundle, and `python -m quantscope.cli reproduce` recomputes the published numbers from the per-question outcomes stored next to them:

| file | bytes | SHA-256 |
| --- | --- | --- |
| `manifest.json` | — | `7c00ce5decc12ef4d5828c9852110168a9023e7ed876da54acc7fb6d7f125010` |
| `baseline.jsonl` | 128,046 | `9ffcde0590547a51cc3abd39ca47140e4298c144711f89f209b5ef17d1df920e` |
| `int4.jsonl` | 128,259 | `9fd9fecc1bc41be6341d83dd27302e2670a0a52bb53f5dbdf57fdfc56cc27550` |
| `int8.jsonl` | 128,018 | `d2007645b6989b466f383e4d433b5f5dfec61ddea04a9be3db33577ac664d0c6` |
| `ternary.jsonl` | 129,814 | `4ad80e5cc02fa5ebe84cf4c95821f28613049fe9285320ae852536513b16958d` |

The bundle `docs/evidence/real_model_qwen3_0.6b.json` (`quantscope-real-model-v1`) is 35,029 bytes, SHA-256 `5cfdf64d210ad4eb4eb51b3906da66eb3c70b62882988992d88664c073c2071d`, generated 2026-11-23T16:50:50Z by `lab-side script (build_real_model_evidence.py); it reads the run manifest and the four prediction files, recomputes every count from the jsonl rows, and this file is its output, copied here byte for byte`. For each format it stores the correct count, the accuracy, the 600-long 0/1 outcome sequence in question-id order, the bootstrap interval, and, for each quantised mode, the two-by-two table against FP32.

## Limits

- One run, one seed. The same command twice can move a few questions; the per-mode `paired_delta_pp_ci95` interval is what this bundle says about noise.
- 600 questions is still a slice, not the benchmark. The 95% interval on a 30.5% rate over 600 items is about ±3.7 points, so a delta smaller than that is not a ranking.
- This is not a leaderboard score: the question set is a 600-item C-Eval validation slice, drawn round-robin across subjects, and the prompt protocol is a single-token choice.
- INT8 is torch.ao.quantization.quantize_dynamic (per-channel symmetric int8 weights, dynamic per-tensor activation scale). It is not GGUF Q4_K_M and not bitsandbytes NF4.
- This bundle is accuracy only. Timing and memory live in the bench and packed bundles, which were measured separately and can disagree with this run.
- The four predictions were produced by lab-side code (BitNet 三值/week1/quantscope.py). This bundle proves the numbers add up; it does not prove that code was correct.

## Recovery is boundary re-ranking, not ability gain (margin analysis)

The depth-by-class experiment (21 conditions, 400 questions) left a question open: when a class is restored to FP32 and the model's accuracy improves, does the model actually recover capability, or does it merely shuffle questions that were sitting on the decision boundary?

The answer comes from dividing the questions into four groups for each condition. Questions that the fully quantised model answered correctly are split into **kept** (still correct after the restore) and **broken** (correct before, wrong after); questions it answered incorrectly are split into **fixed** (wrong before, correct after) and **still** (wrong both times). Then compare the FP32 margin — the gap between the top choice and the runner-up — of each pair:

- If a restore *improves* the model, the questions it breaks should be less certain than the ones it keeps, and the questions it fixes should be less certain than the ones it leaves wrong.
- If a restore merely *re-ranks*, that is exactly what the margins will show, and the magnitude of the accuracy gain is a reshuffling, not a recovery.

Measured across the 21 conditions:

- **broken below kept: 20 of 21.** The questions a restore breaks carry a smaller FP32 margin than the questions it keeps.
- **fixed below still: 21 of 21.** The questions a restore fixes carry a smaller margin than the questions it leaves wrong.
- **Mean margin ratio: 1.94** — the broken/kept pair sits, on average, roughly twice as close to the boundary as the kept group.

Both inequalities point the same way: the questions that move under a restore are the ones that were already near the decision line, and questions far from the boundary do not move. The accuracy change is a re-ranking of near-tie questions, not an acquired capability. This is why the net count of questions gained should not be read as a capability gain — the same restore breaks nearly as many questions as it fixes, and the two sets barely overlap (mean Jaccard 0.129 across depths of the same class, see the depth-by-class section).

**The single exception, `early:down_proj`, is the most informative condition in the table.** Under the fully quantised model its broken and kept groups have indistinguishable margins (ratio 0.958, no separation). But under FP32 the ratio inverts to 0.644: the questions it breaks were the *most* certain ones under FP32 (mean margin 1.154). Quantisation flattens those high-confidence questions past the line, and restoring the early-layer down_proj cannot bring them back. It is also the condition that breaks the most questions in the whole experiment — 53 of 400. A restore that "fixes" fewer questions than it breaks, and whose fixed group is not the least certain group under FP32, is not a capability gain at all; it is the model losing certainty it never got back.

The evidence bundle `docs/evidence/margin_analysis.json` (`quantscope-margin-analysis-v1`, 21,185 bytes, SHA-256 `3a1bb5f38f5f3740…`) stores `per_condition` (one entry per of the 21 conditions, with `broke_vs_keep_margin` and `fixed_vs_still_margin`: `mean_a`, `mean_b`, `ratio`), the aggregate `findings`, and the single `exception` entry. `python -m quantscope.cli reproduce` recomputes the two counts and the mean ratio from the stored per-condition numbers, re-derives the `findings` booleans and checks the exception, and fails if any of them disagrees.

## Abstention cannot rescue the ternary model (selective prediction)

The margin analysis showed that quantisation pushes questions past the decision line, and that the questions which move are the ones already near the boundary. That raises a practical question: if the model is uncertain on its mistakes, can an inference-side mechanism — temperature scaling or selective prediction (abstention) — refuse to answer the questions it is unsure about, and so recover usability without retraining?

**Temperature scaling is a monotonic transform.** It rescales the log-probabilities by a factor but does not change the argmax, so it cannot change which answer the model picks. It only changes how confident the model looks. It cannot recover a wrong answer, so it is not a candidate here.

**Selective prediction** is the mechanism that can change the accuracy: sort questions by the model's margin (the gap between the top choice and the runner-up), and refuse to answer the ones with the lowest margin. The accuracy on the questions that are *kept* is the selective accuracy; the fraction of questions kept is the coverage. The hypothesis is that a quantised model, being wrong mostly on boundary questions, can refuse those and keep its correct answers, so selective accuracy rises even as coverage falls.

The two evidence bundles that carry per-question `margin` and `hits` arrays — `ladder_800.json` (800 questions, 4 conditions) and `untie_600.json` (600 questions, 7 conditions) — are swept at nine coverage points from 100% down to 50%, discarding the lowest-margin half of the questions:

- **FP32 abstention works.** In `ladder_800`, dropping from full coverage to 50% lifts FP32 selective accuracy from 34.75% to **39.25%** (+4.5 points). In `untie_600`, FP32_untied goes from 36.33% to **40.33%** (+4.0 points), and `untied_head_only` — which barely loses accuracy — from 36.33% to **42.33%** (+6.0 points, the largest gain).
- **Full ternary abstention does not work, and is slightly harmful.** In `ladder_800`, `blocks_and_tied` (all blocks ternary) falls from 24.00% to **23.50%** (−0.5 points: refusing to answer the uncertain questions removes more correct answers than wrong ones). In `untie_600`, `blocks_only` goes from 22.50% to **22.33%** (−0.17 points), and `untied_full` rises only 25.83% → 26.67% (+0.84 points, negligible).

The pattern is consistent across every condition: **the smaller the accuracy loss a condition incurs, the more intact its margin signal, and the more abstention helps; the larger the accuracy loss, the more the margin signal is destroyed by quantisation, and the less abstention helps — until it hurts.** This is exactly what the margin analysis predicts: when quantisation flattens the margins of the questions it gets wrong, those questions no longer look *uncertain*, so they are not the ones abstention discards, and discarding the genuinely low-margin questions removes correct answers instead.

A carry-over check confirms the decision boundary does not transfer. The FP32 threshold that keeps 50% coverage (0.053) applied to the fully ternary model's margins yields selective accuracy 0.239, essentially equal to the ternary model's full-coverage accuracy 0.240 — the FP32 confidence calibration carries no information to the ternary model.

**Conclusion: the accuracy loss of ternary quantisation is not a calibration or confidence problem.** No inference-side mechanism can recover it — temperature scaling cannot change the argmax, and abstention relies on a margin signal that quantisation destroys. The inference-side calibration direction is closed; the loss has to be addressed at the weight or representation level.

The evidence bundle `docs/evidence/selective_prediction.json` (`quantscope-selective-prediction-v1`, 2,367,927 bytes, SHA-256 `556cbd96ecf5c7e9…`, `no_gpu: true`) stores two analyses, each with the per-condition `sweep` rows (`threshold`, `coverage`, `selective_acc`, `kept`), the nine-point `coverage_grid`, and a `carry_over` section. `python -m quantscope.cli reproduce` rebuilds each coverage grid from the stored sweep rows, checks the two core claims (FP32 abstention helps, full-ternary abstention does not), and fails if any of them disagrees.

## Reproduce it

```
python -m quantscope.cli reproduce
```

That command re-derives every number above from the bundle's integers and the stored outcome sequence, and fails loudly if any of them disagrees with the file.
