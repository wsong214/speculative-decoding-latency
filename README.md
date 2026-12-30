# Speculative decoding latency lab

This is a semester experiment from a course on inference. I wanted to see, with two small public models, when a draft model actually makes greedy decoding faster, and when rejected draft tokens make it slower than running the target alone.

GPU numbers are not measured yet. No GPU run has finished, so the tables in the writeup are blank on purpose.

## Question

With draft model `Qwen/Qwen2.5-0.5B-Instruct` and target model `Qwen/Qwen2.5-1.5B-Instruct`, when does speculative decoding reduce decode latency, and when do rejected draft tokens make it slower than target-only greedy decoding?

Both checkpoints are ungated. The pair is small enough for one Colab T4 in float16.

## What the experiment does

- Baseline: target-only greedy decoding.
- Speculative: the draft proposes a short run of tokens, the target verifies them, and rejected tokens are discarded.
- Default backend: Hugging Face assisted generation (`assistant_model`). The draft length is held constant. The default confidence cutoff is turned off so a requested length of 2, 4, or 8 is the length the draft actually tries.
- vLLM speculative decoding is optional. The runner probes it only if asked, uses the recorded sweep from Hugging Face unless that probe is extended later, and writes which backend ran into `results/run_meta.json`.
- Draft lengths: 2, 4, and 8.
- Prompt groups, stored in `prompts/`: 20 short factual questions, 20 multi-step reasoning questions, 20 short code prompts, plus a small awkward group. The awkward case is high-entropy code, where I expect speculation to help little. That case is discussed in the writeup only after a real run.

Qwen's published `generation_config.json` turns sampling on. Every timed call in this repo overrides that and forces greedy decoding, with repetition penalty set back to 1.0.

## How to run it

### Modal GPU

The Modal function requests a **T4**. Modal offers T4, and both Qwen2.5 checkpoints fit on one T4 in float16. The recorded CSV stores the GPU name that actually ran.

Install:

```bash
pip install -r requirements.txt
pip install modal
```

Auth:

```bash
modal token new
```

If you already have a token, `modal token set --token-id ... --token-secret ...` also works. Do not paste the secret into the writeup.

The Modal function attaches the Modal secret `huggingface-secret`. The code reads the first match among `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, and `HUGGINGFACE_TOKEN`, then copies that value into `HF_TOKEN` for Hugging Face downloads. It never prints the token.

Exact command, from the repo root:

```bash
modal run modal_lab.py
```

That one command runs the correctness check, the full sweep (baseline, draft lengths 2/4/8, factual/reasoning/code plus the awkward group), writes the CSVs, and redraws the chart. The local entrypoint copies those files back to `results/` and `figures/`.

`python scripts/run_on_modal.py` is the same launch path. If Modal auth is missing, it exits and says GPU numbers are still not measured.

This is an ephemeral `modal run`. It does not deploy a public app.

After a real run finishes:

```bash
python scripts/fill_writeup_from_csv.py
```

That script fills the writeup only from `results/raw_runs.csv`. If the CSV is missing, it refuses.

### Colab T4

1. Upload this folder, or copy it from Drive.
2. Open `notebooks/speculative_decoding_lab.ipynb`.
3. Runtime -> Change runtime type -> T4 GPU.
4. Run all.

From a GPU machine with this repo as the working directory:

```bash
pip install -r requirements.txt
python scripts/check_correctness.py
python scripts/run_experiment.py
python scripts/plot_from_csv.py
```

On Modal, `modal run modal_lab.py` writes the same files.

`scripts/run_experiment.py` writes:

- `results/raw_runs.csv` — one row per prompt and method
- `results/summary.csv` — means by group, method, and draft length
- `results/run_meta.json` — GPU name, backend, models

`scripts/plot_from_csv.py` redraws `figures/decode_latency.png` from the raw CSV. If the CSV is missing, the script exits with an error and does not plot fake data.

If no CUDA GPU is visible, the experiment and the correctness check stop. They do not invent timings.

## How to read the results table

After a real run, open `results/summary.csv` or the table printed by `scripts/plot_from_csv.py`.

| Column | Meaning |
| --- | --- |
| `group` | `factual`, `reasoning`, `code`, or `awkward` |
| `method` | `target_greedy` or `speculative` |
| `draft_length` | blank for the baseline; otherwise 2, 4, or 8 |
| `acceptance_rate` | accepted draft tokens divided by proposed draft tokens |
| `ttft_s` | seconds from the start of `generate()` to the first new token |
| `decode_tokens_per_s` | tokens after the first one, divided by time after TTFT |
| `match_rate` | fraction of speculative runs whose token ids equal target-only greedy |

Read one group at a time. Compare each speculative row with the target-only row for the same group. If speculative decode tokens/sec is higher, speculation reduced decode latency on that group at that draft length. If it is lower, rejected drafts and extra draft work made the run slower than the target alone. Acceptance rate is the first place to look when a longer draft loses: more rejected tokens means more wasted draft steps and more discarded verify work.

Time to first token can move differently from decode tokens/sec. Speculative decoding still has to draft and verify before the first committed token, so TTFT can get worse even when later decode rate improves.

`match_rate` is a correctness check, not a speed metric. Greedy speculative decoding is supposed to follow the target model. Hugging Face assisted generation is built that way, but float16 and library details mean this repo does not treat a match as guaranteed until the check is run. `scripts/check_correctness.py` compares a few prompts and writes `results/correctness.csv`.

The awkward group is last on purpose. High-entropy code is the case where the draft is more likely to guess wrong.

## Correctness

The small check lives in `scripts/check_correctness.py`. It runs target-only greedy decoding and speculative greedy decoding on two prompts from each group, at draft lengths 2, 4, and 8, and records whether the token ids match. If the backend cannot guarantee a match, the script says so and still writes the comparison CSV.

## What this repo is not

One GPU, no UI, no training of a draft model, and no custom kernels. Llama and other gated checkpoints are out of scope.

## Lab writeup

`writeup/lab_writeup.md` is the short report. Result cells stay empty until a GPU run finishes.
