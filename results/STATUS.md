# Measurement status

The Modal Tesla T4 rerun finished. `results/raw_runs.csv`, `results/summary.csv`, `results/correctness.csv`, `results/run_meta.json`, and `writeup/lab_writeup.md` are from that rerun: float16, Hugging Face assisted generation, draft `Qwen/Qwen2.5-0.5B-Instruct`, target `Qwen/Qwen2.5-1.5B-Instruct`. `run_meta.json` records `finished_at_utc` `2026-12-30T01:28:54.401129+00:00` and 260 rows.

On decode tokens/sec, speculation helped only factual drafts 4 and 8. Mean total time was slower for speculation in every group and draft length.

`factual-01` and `factual-05` at draft 8 have empty decode rates. 9 of 195 greedy comparisons did not match target-only output.

`results/raw_runs_run1.csv` is the first GPU run. `results/recomputed_summary.csv` is the first run: a repair table of run-1 group means after the two broken factual draft-8 decode rates. Do not use `recomputed_summary.csv` as the rerun summary. The rerun summary is `results/summary.csv`.
