# Lab writeup: when speculative decoding helps

I did this as a semester experiment while learning inference, not as a product demo. The question I wanted to answer is practical: with a small draft model and a slightly larger target model, when does speculative decoding reduce decode latency, and when do rejected draft tokens make it slower than running the target alone?

These tables were filled from `raw_runs.csv` after a real GPU run. GPU used: Tesla T4.

## Setup

- Draft: `Qwen/Qwen2.5-0.5B-Instruct`
- Target: `Qwen/Qwen2.5-1.5B-Instruct`
- Device: one GPU, float16. The Modal path requests a T4.
- Baseline: target-only greedy decoding
- Speculative path: Hugging Face assisted generation, constant draft length, greedy verification
- Draft lengths: 2, 4, 8
- Prompts: 20 factual, 20 reasoning, 20 short code, plus an awkward high-entropy code group in `prompts/`
- Metrics: acceptance rate, time to first token, decode tokens/sec, and whether speculative output matches target-only greedy output

## Method notes

Speculative decoding can cut latency only when the draft is cheap and often right. Each verify step can commit several tokens, but a rejected token throws away draft work. A longer draft helps when acceptance stays high. It hurts when the draft and target disagree, because the target still has to check the extra tokens.

I forced greedy decoding because Qwen's default generation config samples.

The awkward case is `awkward-01`: invent unique hash-like function names and use each once. That group is reported last.

## Correctness check

Status: measured on the GPU run.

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

### Factual prompts

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  | 0.0371 | 31.2265 | 1.0000 |
| speculative | 2 | 0.8041 | 0.0965 | 31.0877 | 1.0000 |
| speculative | 4 | 0.6984 | 0.1500 | 34.2079 | 1.0000 |
| speculative | 8 | 0.6206 | 0.2571 | 41.6789 | 0.9500 |

### Reasoning prompts

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  | 0.0357 | 32.3116 | 1.0000 |
| speculative | 2 | 0.8261 | 0.0927 | 29.3456 | 0.9500 |
| speculative | 4 | 0.7455 | 0.1430 | 29.0368 | 0.9500 |
| speculative | 8 | 0.6183 | 0.2458 | 26.3554 | 0.9500 |

### Code prompts

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  | 0.0350 | 32.4894 | 1.0000 |
| speculative | 2 | 0.8399 | 0.0917 | 29.6446 | 0.9500 |
| speculative | 4 | 0.7511 | 0.1434 | 29.0812 | 1.0000 |
| speculative | 8 | 0.6387 | 0.2445 | 27.1184 | 0.9000 |

### Awkward case, reported last

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  | 0.0347 | 32.7464 | 1.0000 |
| speculative | 2 | 0.6180 | 0.0917 | 24.9360 | 1.0000 |
| speculative | 4 | 0.4521 | 0.1448 | 20.4096 | 0.8000 |
| speculative | 8 | 0.3258 | 0.2469 | 15.7134 | 0.8000 |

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

## Reading the measured table

- Speculation reduced decode latency on a group when speculative decode tokens/sec beat target-only greedy decoding.
- Rejected drafts made speculation slower when decode tokens/sec fell below the baseline, especially at longer draft lengths with lower acceptance.
- TTFT stays separate from decode rate, because the first token still waits on a draft-and-verify round.
