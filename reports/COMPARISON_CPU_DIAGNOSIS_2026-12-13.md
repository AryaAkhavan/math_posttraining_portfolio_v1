# CPU-only diagnosis of the controlled comparison

Date: 2026-12-13

Status: exploratory post-hoc analysis of preserved development artifacts

This diagnosis did not train a model, generate a completion, inspect the
official test split, change a checkpoint, or revise the frozen comparison.
Manual error labels describe saved outputs and were not used for tuning. The
prespecified one-seed comparison remains the result reported in v5.

## Established facts

### The 43 original-correct/shared-SFT-wrong questions

All 43 shared-SFT responses were parseable and none truncated. Their primary
failure modes are therefore semantic rather than parser failures. A manual,
mutually exclusive classification of every case gives:

| Primary observed error | Count |
|---|---:|
| Wrong relation, equation, or joint constraint | 24 |
| Omitted or double-counted entity, quantity, or unit | 12 |
| Answered the wrong quantity or added an unjustified step | 5 |
| Arithmetic after a correct or nearly correct setup | 2 |

Representative four-endpoint comparisons illustrate the labels:

| Case | Original | Shared SFT | GRPO | Continued SFT | Observation |
|---|---:|---:|---:|---:|---|
| knitting outfit | 48 ✓ | 25.5 ✗ | 25.5 ✗ | 25.5 ✗ | omitted the sweater and one sock |
| two bodyguards | 2,240 ✓ | 1,120 ✗ | 1,120 ✗ | 2,240 ✓ | counted only one guard |
| “10 more” glasses | 110 ✓ | 60 ✗ | 60 ✗ | 110 ✓ | treated “10 more” as 10 total |
| equal-mix shipment | 240 ✓ | 750 ✗ | 750 ✗ | 240 ✓ | added separate capacity maxima instead of enforcing a shared equal-quantity constraint |
| balloon maximum | 1,400 ✓ | 1,250 ✗ | 1,400 ✓ | 850 ✗ | shared SFT reached 1,400, then invented a descent before answering |
| Broadway tickets | 32 ✓ | 40 ✗ | 40 ✗ | 32 ✓ | arithmetic error after forming the relevant revenue equation |
| stickers | 189 ✓ | 219 ✗ | 214 ✗ | 189 ✓ | arithmetic error after writing a nearly correct sum |

On these 43 questions, GRPO was correct on 7 and continued SFT on 15; four
were repaired by both and 25 by neither. Thus the continuations recovered some
different failures, but neither restored most of the original model's lost
answers. The complete ID-level annotation is in
`reports/evidence/comparison_error_taxonomy.json`.

### The 33 GRPO/continued-SFT disagreements

GRPO won 16, continued SFT won 17, and the remaining 223 validation questions
were ties. Relative to their shared-SFT starting point:

| Transition among the 33 disagreements | GRPO | Continued SFT |
|---|---:|---:|
| Repaired a shared-SFT error | 4 | 15 |
| Preserved a shared-SFT-correct answer | 12 | 2 |
| Introduced a new error from a shared-SFT-correct answer | 2 | 12 |

Continued SFT repaired examples involving omitted multiplicities, part-whole
equations, equal-mixture capacity, profit direction, percentage-of-remainder
reasoning, and plain arithmetic. It also introduced errors such as combining
rates by multiplication, omitting a ticket cost, interpreting “one-third
longer” as one-third as long, summing only two of five scores, reversing debt
flows, and double-counting restaurant items.

GRPO repaired four shared-SFT failures involving state changes, maximum
elevation, and percentage adjustment. Its two new errors were concrete: one
response ended with the invalid symbolic answer `x+142` after deriving 142,
and one treated 800 cents as 800 dollars rather than 8. These observations
explain which saved predictions moved; they do not establish a general error
profile from 33 post-hoc cases.

### SFT target and label audit

The CPU audit reconstructed every one of the 7,217 continued-SFT rows from the
frozen source data and the installed tokenizer behavior.

| Check | Result |
|---|---:|
| Prompt-construction mismatches | 0 / 7,217 |
| Target-construction mismatches | 0 / 7,217 |
| Fixed-order payload mismatches | 0 / 7,217 |
| Chat-template prompt-prefix mismatches | 0 / 7,217 |
| Missing completion EOS | 0 / 7,217 |
| Completion truncations | 0 / 7,217 |
| Fully masked examples | 0 / 7,217 |
| Longest prompt-plus-target sequence | 524 tokens of a 1,536-token limit |

`sft_completion` removes GSM8K calculator annotations, retains the worked
explanation, and appends the exact gold answer in one boxed marker. SFT, GRPO,
and evaluation call the same question-only prompt builder. For conversational
prompt-completion data, the pinned TRL 1.20 path applies the Qwen chat template
to the prompt and full conversation and masks their common token prefix. The
audit reproduced that boundary exactly. Qwen's `<|im_end|>` EOS was present in
every target; the one supervised token after it is the chat template's newline.
The tokenizer's padding and EOS IDs are distinct, and the collator's attention
mask plus `-100` labels exclude padding from loss.

Assistant-content targets had median 83 tokens (mean 92.27, p95 174, maximum
343); supervised completions, including EOS and the template newline, had
median 85. The first 2,048 main-SFT targets had median 84. In contrast, saved
original-model responses had median 292 generated tokens and 120/256 contained
code fences. Shared-SFT responses had median 75 tokens and no code fences,
closely resembling the target style; GRPO and continued-SFT medians were 77.5
and 80.5. This is clear evidence of a style shift and target imitation. It is
not evidence that length itself caused correctness to fall.

### Exact continued-SFT example count

The historical run summary reported `526 × 16 = 8,416` examples. That assumes
every optimizer update contains 16 examples. With 7,217 rows, the first epoch
actually has 451 full updates followed by one update containing a single row.
The next 74 updates contain 1,184 rows. Therefore:

```
7,217 + 74 × 16 = 8,401 examples
8,416 nominal - 8,401 actual = 15-example overcount
8,401 / 7,217 = 1.1640570874 epochs
```

The reconciled epoch agrees exactly with the Trainer metric. Current
machine-readable reporting now records 8,401 as the actual count and retains
8,416 as the historical summary field. The raw run summary, checkpoint,
ledger, frozen configuration, v5 report, and PDF remain unchanged.

## Confirmed defects versus hypotheses

Confirmed defect: example-consumption reporting used nominal accumulated batch
size across an epoch-boundary flush and overcounted by 15. The reporting helper
and future SFT summary path now handle partial accumulation explicitly. A
misleading source comment about Qwen padding and EOS IDs was also corrected;
the collator behavior itself was already correct.

No defect was found in target construction, prompt consistency,
completion-only masking, EOS retention, or truncation. The earlier
`warmup_ratio` startup failure remains preserved, but the successful retry used
the frozen, supported `warmup_steps=0` configuration and is unaffected.

Plausible modeling explanations are:

1. The adapter strongly imitated the short cleaned-GSM8K rationale style and
   abandoned much of the original model's longer scaffold, which may have
   reduced robustness on multi-entity and constraint problems.
2. The `2e-4` main-SFT learning rate and 128 updates may have moved the adapter
   too far from a strong original policy, independent of the target style.
3. Both mechanisms may interact: rapid style acquisition can be a visible
   marker of a broader representation shift rather than the direct cause.

The fixed-64 trajectory—60/64 correct before SFT and 54/64 by update 32 while
median output length fell from 290 to 82.5—supports an early joint change, but
does not separate these explanations.

## Unresolved questions and proposed experiment

One seed cannot establish a stable algorithm ranking or causal error taxonomy.
The diagnosis also does not show whether a lower learning rate would preserve
reasoning while learning the same targets, whether different rationale targets
would help at the same update magnitude, or whether response length is merely
correlated with another policy change.

One prespecified 2×2 SFT diagnostic would separate the two leading factors:
hold the 2,048 IDs, order, LoRA configuration, one-epoch boundary, prompt,
decoder, and 256-ID development endpoint fixed; cross the current cleaned
worked-solution target with an answer-only boxed target, and cross learning
rates `2e-4` and `2e-5`. Reuse the historical current-target/`2e-4` cell and run
the other three arms. Before execution, freeze aggregate accuracy, target
negative log-likelihood, format validity, and output-length summaries as the
analysis—not individual validation-answer inspection. A learning-rate main
effect would support excessive update magnitude; a target-type effect or
interaction would support target-content imitation. Because answer-only is an
extreme target ablation, a null result would not rule out other rationale
styles.

Measured main-SFT allocation was 572 GPU-seconds per 2,048-example arm. Three
new arms therefore project to 1,716 GPU-seconds. Endpoint allocations ranged
from 848 seconds for the SFT-like policy to 1,959 seconds for the longer
original policy, giving 2,544–5,877 seconds for three endpoints. The total
estimate is 4,260–7,593 one-L40S GPU-seconds (1.18–2.11 GPU-hours), excluding
failed allocations. This experiment is proposed only; it was not launched.

## Evidence files

- `reports/evidence/comparison_cpu_diagnosis.json`: reproducible tokenizer,
  target, style, transition, and example-count audit.
- `reports/evidence/comparison_error_taxonomy.json`: complete manual ID lists
  and representative observations.
- `scripts/diagnose_comparison.py`: CPU-only reconstruction entry point.
