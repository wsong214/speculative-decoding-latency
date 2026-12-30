# Lab writeup: when speculative decoding helps

I did this as a semester experiment while learning inference, not as a product demo. The question I wanted to answer is practical: with a small draft model and a slightly larger target model, when does speculative decoding reduce decode latency, and when do rejected draft tokens make it slower than running the target alone?

GPU numbers are not measured yet. No GPU run has finished, so every results table below is empty. I am leaving the cells blank rather than filling them with guessed rates or latencies.

## Setup

- Draft: `Qwen/Qwen2.5-0.5B-Instruct`
- Target: `Qwen/Qwen2.5-1.5B-Instruct`
- Device planned: one GPU, float16. The Modal path requests a T4. Colab T4 is the other run path.
- Baseline: target-only greedy decoding
- Speculative path: Hugging Face assisted generation, constant draft length, greedy verification
- Draft lengths: 2, 4, 8
- Prompts: 20 factual, 20 reasoning, 20 short code, plus an awkward high-entropy code group in `prompts/`
- Metrics: acceptance rate, time to first token, decode tokens/sec, and whether speculative output matches target-only greedy output

vLLM speculative decoding is only in scope if it actually starts on the T4. The run metadata will record which backend ran.

## Method notes I already know without a GPU run

Speculative decoding can cut latency only when the draft is cheap and often right. Each verify step can commit several tokens, but a rejected token throws away draft work. A longer draft helps when acceptance stays high. It hurts when the draft and target disagree, because the target still has to check the extra tokens.

I forced greedy decoding because Qwen's default generation config samples. Sampling would mix two questions: whether speculation is faster, and whether two random draws happened to look alike.

The awkward case is `awkward-01`: invent unique hash-like function names and use each once. I expect the 0.5B draft to match the 1.5B target less often there than on short factual answers. I will report that case after the other groups, and only after a real run.

## Correctness check

Status: not run yet.

Hugging Face assisted greedy decoding is designed to keep the target model's tokens and discard rejected drafts. I still need the check, because this backend does not give me a written guarantee on every GPU. float16 argmax ties could still produce a mismatch.

| prompt_id | draft_length | match |
| --- | --- | --- |
|  |  |  |

## Results

Status: not measured yet. No GPU run has finished, so these cells stay empty.

### Factual prompts

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  |  |  |  |
| speculative | 2 |  |  |  |  |
| speculative | 4 |  |  |  |  |
| speculative | 8 |  |  |  |  |

### Reasoning prompts

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  |  |  |  |
| speculative | 2 |  |  |  |  |
| speculative | 4 |  |  |  |  |
| speculative | 8 |  |  |  |  |

### Code prompts

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  |  |  |  |
| speculative | 2 |  |  |  |  |
| speculative | 4 |  |  |  |  |
| speculative | 8 |  |  |  |  |

### Awkward case, reported last

Status: not measured yet. I will fill this only after the GPU run, including `awkward-01`.

| method | draft_length | acceptance_rate | ttft_s | decode_tokens_per_s | match_rate |
| --- | --- | --- | --- | --- | --- |
| target_greedy |  |  |  |  |  |
| speculative | 2 |  |  |  |  |
| speculative | 4 |  |  |  |  |
| speculative | 8 |  |  |  |  |

## What I will conclude after the run

I will answer the lab question from the measured table only:

- Speculation reduced decode latency on a group when speculative decode tokens/sec beat target-only greedy decoding.
- Rejected drafts made speculation slower when decode tokens/sec fell below the baseline, especially at longer draft lengths with lower acceptance.
- I will keep TTFT separate from decode rate, because the first token still waits on a draft-and-verify round.

Until those measurements exist, I do not have a result to claim.
