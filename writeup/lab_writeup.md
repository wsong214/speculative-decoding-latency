# Lab writeup: when speculative decoding helps

I did this as a semester experiment while learning inference, not as a product demo. The question I wanted to answer is practical: with a small draft model and a slightly larger target model, when does speculative decoding reduce decode latency, and when do rejected draft tokens make it slower than running the target alone?

These tables were filled from `raw_runs.csv` after the Modal Tesla T4 rerun. GPU used: Tesla T4. The speculative path is Hugging Face assisted generation.

## Setup

- Draft: `Qwen/Qwen2.5-0.5B-Instruct`
- Target: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: one GPU, float16. The Modal path requests a T4.
- Baseline: target-only greedy decoding
- Speculative path: Hugging Face assisted generation, constant draft length, greedy verification
- Draft lengths: 2, 4, 8
- Prompts: 20 factual, 20 reasoning, 20 short code, plus an awkward high-entropy code group in `prompts/`
- Metrics: acceptance rate, time to first token, decode tokens/sec, total time, and whether speculative output matches target-only greedy output

## Method notes

Speculative decoding can cut latency only when the draft is cheap and often right. Each verify step can commit several tokens, but a rejected token throws away draft work. A longer draft helps when acceptance stays high. It hurts when the draft and target disagree, because the target still has to check the extra tokens.

I forced greedy decoding because Qwen's default generation config samples.

The awkward case is `awkward-01`: invent unique hash-like function names and use each once. That group is reported last.

## Correctness check

Status: measured on the GPU run. The table below is the 24-row sample in `results/correctness.csv`. The full sweep has 9 mismatches out of 195 speculative comparisons; those rows are named under Limits.

| prompt_id | draft_length | match |
| --- | --- | --- |
| factual-01 | 2 | True |
| factual-01 | 4 | True |
| factual-01 | 8 | True |
| factual-02 | 2 | True |
| factual-02 | 4 | True |
| factual-02 | 8 | True |
| reasoning-01 | 2 | True |
| reasoning-01 | 4 | True |
| reasoning-01 | 8 | True |
| reasoning-02 | 2 | True |
| reasoning-02 | 4 | True |
| reasoning-02 | 8 | True |
| code-01 | 2 | True |
| code-01 | 4 | True |
| code-01 | 8 | True |
| code-02 | 2 | True |
| code-02 | 4 | True |
| code-02 | 8 | False |
| awkward-01 | 2 | True |
| awkward-01 | 4 | True |
| awkward-01 | 8 | True |
| awkward-02 | 2 | True |
| awkward-02 | 4 | True |
| awkward-02 | 8 | True |


## Results

Decode tokens/sec and total time are group means from the rerun `results/summary.csv`. Speculative decode means skip empty `decode_tokens_per_s` cells. Factual speculative draft 8 uses 18 of 20 decode rates.

### Factual prompts

Decode tokens/sec:

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  | 0.0371 | 31.2265 | 1.0000 |
| speculative | 2 | 0.8041 | 0.0965 | 31.0877 | 1.0000 |
| speculative | 4 | 0.6984 | 0.1500 | 34.2079 | 1.0000 |
| speculative | 8 | 0.6206 | 0.2571 | 41.6789 | 0.9500 |

Total time:

| method | draft_length | total_s |
| --- | --- | --- |
| target_greedy |  | 0.5625 |
| speculative | 2 | 0.6522 |
| speculative | 4 | 0.6920 |
| speculative | 8 | 0.8480 |

### Reasoning prompts

Decode tokens/sec:

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  | 0.0357 | 32.3116 | 1.0000 |
| speculative | 2 | 0.8261 | 0.0927 | 29.3456 | 0.9500 |
| speculative | 4 | 0.7455 | 0.1430 | 29.0368 | 0.9500 |
| speculative | 8 | 0.6183 | 0.2458 | 26.3554 | 0.9500 |

Total time:

| method | draft_length | total_s |
| --- | --- | --- |
| target_greedy |  | 1.9580 |
| speculative | 2 | 2.2205 |
| speculative | 4 | 2.3286 |
| speculative | 8 | 2.7709 |

### Code prompts

Decode tokens/sec:

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  | 0.0350 | 32.4894 | 1.0000 |
| speculative | 2 | 0.8399 | 0.0917 | 29.6446 | 0.9500 |
| speculative | 4 | 0.7511 | 0.1434 | 29.0812 | 1.0000 |
| speculative | 8 | 0.6387 | 0.2445 | 27.1184 | 0.9000 |

Total time:

| method | draft_length | total_s |
| --- | --- | --- |
| target_greedy |  | 1.9746 |
| speculative | 2 | 2.2235 |
| speculative | 4 | 2.3413 |
| speculative | 8 | 2.7026 |

### Awkward case, reported last

Decode tokens/sec:

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  | 0.0347 | 32.7464 | 1.0000 |
| speculative | 2 | 0.6180 | 0.0917 | 24.9360 | 1.0000 |
| speculative | 4 | 0.4521 | 0.1448 | 20.4096 | 0.8000 |
| speculative | 8 | 0.3258 | 0.2469 | 15.7134 | 0.8000 |

Total time:

| method | draft_length | total_s |
| --- | --- | --- |
| target_greedy |  | 1.9588 |
| speculative | 2 | 2.6499 |
| speculative | 4 | 3.3212 |
| speculative | 8 | 4.6351 |

## Run metadata

```
{
  "finished_at_utc": "2026-12-30T01:28:54.401129+00:00",
  "gpu_name": "Tesla T4",
  "dtype": "float16",
  "backend": "hf_assisted",
  "backend_note": "Default backend: Hugging Face assisted generation.",
  "target_model": "Qwen/Qwen2.5-1.5B-Instruct",
  "draft_model": "Qwen/Qwen2.5-0.5B-Instruct",
  "draft_lengths": [
    2,
    4,
    8
  ],
  "max_new_tokens": 64,
  "n_rows": 260,
  "cuda_available": true
}
```

## Conclusion

On the Tesla T4 rerun with `Qwen/Qwen2.5-0.5B-Instruct` drafting for `Qwen/Qwen2.5-1.5B-Instruct` under Hugging Face assisted generation, speculation helped decode speed only on factual drafts 4 and 8, and total time was slower in every group. Factual draft 4 reached about 34.21 decode tokens/sec and factual draft 8 about 41.68, against 31.23 for target-only; factual draft 2 was slightly slower at about 31.09. Reasoning, code, and the awkward prompts were slower on decode tokens/sec at every draft length. Mean total time was higher for speculation in every group and draft length, including those two factual cases, so a higher decode rate did not make the request finish sooner.

Decode tokens/sec ignores time to first token. Speculative decoding spends extra time proposing tokens before the target verifies them. If that proposal cost is larger than the later decode gain, total time still rises. Rejected drafts make this worse, which matches the awkward group, where acceptance fell from about 0.62 to 0.33 and decode speed fell with it. That is a reading of the current CSV. This writeup does not claim a measured draft-versus-verify split.

## Limits

`factual-01` and `factual-05` at draft 8 have empty decode rates. Both finished in one assisted round, so `total_s` is almost `ttft_s` (`factual-01`: ttft 0.331631 s, total 0.333033 s, 8 new tokens; `factual-05`: ttft 0.246136 s, total 0.246776 s, 9 new tokens). The factual draft-8 decode mean uses the other 18 rates.

9 of 195 greedy comparisons did not match target-only output: `factual-20` draft 8; `reasoning-08` drafts 2, 4, and 8; `code-02` draft 8; `code-11` drafts 2 and 8; `awkward-03` drafts 4 and 8.
