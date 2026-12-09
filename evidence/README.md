# Earlier Colab notebooks (Google Drive, owner: first author)

These notebooks were run in Google Colab before the final study. They are listed here so that what they do and do not
support is on record. Links are added once the notebooks are restored from the author's Drive trash and shared.

| Notebook | Created (Drive) | What it ran | What it supports |
|---|---|---|---|
| `Auditable_Supply_Chain_Phase1A_SelfContained.ipynb` | 8 Oct 2026 | USGS and GDACS collection from the public APIs, 2020-01-01 to 2026-08-31, with SHA-256 manifests | The USGS count used in the paper (3,115 earthquakes of magnitude 5.5 or more). Its GDACS step did not paginate (499 records); the paper's GDACS data (73,480 raw, 7,695 kept) come from `src/collect_hazards.py`, which pages through all results. Its GDELT DOC-API step did not finish (rate limits); the paper uses GDELT daily event files (`src/collect_gdelt.py`). |
| `Auditable_Supply_Chain_GPU_Experiment.ipynb` | 25 Sep 2026 | One-prompt smoke test of Qwen2.5-7B-Instruct (4-bit) on a T4 GPU | Nothing in the paper. |
| `ICSC_2027_Semantic_Audit_Benchmark.ipynb` | 25-26 Sep 2026 | Qwen2.5-7B-Instruct on 540 packets x 3 configurations (1,620 outputs) | Nothing in the paper. It belongs to an earlier version of the project that included language-model front ends; the ICSC 2027 paper reports no language-model results. |

The reproduction of every result in the paper is the separate, public notebook linked in the main README.
