# Reproducibility package

**Paper:** *Auditable Causal AI for Multi-Tier Supply-Chain Disruption Management: Counterfactual Evaluation Reveals an Exposure Bottleneck*. Accepted at the 21st IEEE International Conference on Semantic Computing (ICSC 2027), 1–3 February 2027.

This repository holds the code, configuration, processed data, frozen system outputs and result tables behind every number in the paper.

## 0. First step

The two largest record files are stored compressed (GitHub limits files to 100 MB). Unpack them once:

```
gunzip -k outputs/records_ref_test.jsonl.gz outputs/records_ref_val.jsonl.gz
```

`src/repro_check.py` does this for you if you skip it.

## Independent reproduction in Google Colab (9 December 2026)

Every experiment in the paper was re-run from this public repository in Google Colab, on Google's machine (AMD EPYC, 2 CPU cores, no GPU), under the first author's Google account. The executed notebook, with every output, is public:

**https://colab.research.google.com/drive/1KhG0nNyyP9LAI6jJgX3rgmnn3w8Ubxuf**

The notebook is `notebooks/reproduce_paper.ipynb` in this repository; anyone can open it with the Colab button below and run it again (about 2 hours, no account or key needed).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yhola/auditable-causal-supply-chain/blob/main/notebooks/reproduce_paper.ipynb)

What that run showed:

- Dataset counts match the paper (17,325 events, 25,427 evidence items, 250 nodes, 4,865 cases, 93/34/42 material cases).
- The clean-room check passed all six steps: 12 unit tests; models refitted from the training split; 1,500 re-run decisions identical; every table rebuilt with zero difference; simulator truth re-generated with zero cost difference.
- **148 of 148 numbers printed in the paper match the recomputed values.**
- 26 of 28 results files are identical to the published ones. Two differ, and the notebook's last cell lists every differing value:
  - `table_netsize.csv` differs only in the `latency_ms` column (wall-clock time, which changes on every machine).
  - `retrieval_eval_ref.json` differs in three values: noisy-evidence recall@1 is 0.71119 instead of 0.71133 (one of 6,911 claims ranked differently, a near-tie that flips with floating-point differences between CPU types), noisy MRR differs by 0.00007 and one mean similarity by 0.00000003. The value printed in the paper (0.711) is unchanged.

Three earlier Colab notebooks from September and October 2026 (data collection and language-model tests from an earlier version of this project) are described in `evidence/README.md`.

## Where and when each result was produced

`results/RUN_LOG.md` lists, for every results file, the command that produced it, the run it belongs to (original benchmark, camera-ready analysis or clean-room check), its date, its SHA-256 checksum and the computing environment. Everything ran on CPU; no GPU, Colab or LLM was used.

## 1. What you can check, and how long it takes

| Check | Command | Time on 2 CPUs | What it shows |
|---|---|---|---|
| Quick check of Table VI | `python src/sens_verify.py` | under 1 minute | Table VI, its bootstrap intervals, Holm p-values and case counts are recomputed from the case-level file alone |
| Full clean-room check | `python src/repro_check.py` | about 20 minutes | Six checks, listed below; prints `ALL PASS` or the failing step |
| Unit tests only | `python -m pytest -q tests` | under 1 minute | 12 tests of the simulator and the evidence audit |

`repro_check.py` runs these steps:

- **R1.** Runs the unit tests.
- **R2.** Rebuilds every results table from the frozen test records and the stored simulator truth, then compares each cell with the shipped tables.
- **R3.** Refits all models from the training split only. No saved model file is used, and none is shipped.
- **R4.** Runs systems A, B and E with the refitted models on a fixed 100-case test sample (1,500 decisions) and compares each decision with the frozen records.
- **R5.** Re-simulates ground truth for 12 test cases, six of them material, and compares the cost of every action.
- **R6.** Rebuilds the stress-test inputs and Table VI, runs the case-level verifier and re-simulates four scenario-C truth files.

The last run on 13 October 2026 gave `ALL PASS`. Its report is `results/repro_report.json`. Rebuilt tables matched with a maximum difference of 0.0. All 1,500 sampled decisions matched. Re-simulated costs matched to 0.0 cost units.

## 2. Setup

Python 3.13 was used. Package versions are pinned in `requirements.txt`.

```
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=1        # needed for reproducible parallel runs
```

Steps R3 and R4 download the sentence-embedding model `sentence-transformers/all-MiniLM-L6-v2` (revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, about 90 MB) from Hugging Face the first time. After that, `HF_HUB_OFFLINE=1` can be set.

## 3. Where each result in the paper comes from

| Paper item | Results file | Produced by |
|---|---|---|
| Table II (locked test), Section VII-A statistics | `results/table_main_pooled.csv`, `results/tests.json` | `src/analyse.py main ref`, `src/final_report.py` |
| Table III (ablation) | `results/table_main_pooled.csv` (ablation rows) | same |
| Table IV (causal estimation against do() truth) | `results/causal_eval_ref.json`, `results/causal_units_ref.csv` | `src/causal_eval.py` |
| Table VI (stress conditions) | `results/table_sensitivity.csv`, `results/table_sensitivity_ranks.csv` | `src/sens_eval.py table` |
| Fig. 3, Fig. 4 (by evidence condition) | `results/table_by_condition.csv` | `src/final_report.py` |
| Fig. 5 (effect estimates) | `results/causal_units_ref.csv` | `src/causal_eval.py`, `src/final_report.py` |
| Oracle diagnostic (Section VII-A) | `results/oracle_diagnostic.csv`, `results/oracle_diagnostic_cases.csv` (30-replication check: `*_r30.csv`) | `src/oracle_diag.py` |
| Out-of-distribution and network size (VII-E) | `results/table_ood.csv`, `results/table_netsize.csv` | `src/ood.py`, `src/netsize.py`, `src/final_report.py` |
| Grounding ladder (Section VII-D, Table V, added for the camera-ready version) | `results/grounding_eval_ref.json`, `results/grounding_cases_ref.csv` | `src/grounding_eval.py` (about 15 minutes; refit the models first with `RB.fit('ref')`) |
| Retrieval and confidence gate (VII-G) | `results/retrieval_eval_ref.json`, `results/risk_coverage.csv`, `results/tau_ref.json` | `src/retrieval_eval.py`, `src/analyse.py` |
| Frozen-reference scores before the disclosed re-scoring | `results/scores_ref_test_frozen_reference.csv` | kept unchanged |
| Data counts (Section III) | `manifests/*.json*` | `src/collect_*.py`, `src/build_events.py` |

The benchmark is the 4,865 cases listed in `data/processed/CASE_ref.csv`. The folder `data/processed/cases/ref/` also holds 442 leftover truth files (337 GDACS, 105 USGS) from the hazard shortlist that was rebuilt during validation (see `documentation_validation_log.md`, step 7). They are not in the case list, and no script reads them: every experiment loads its cases through `load_split()` in `src/run_benchmark.py`, which reads only the cases listed in `CASE_ref.csv`. They are kept so the folder matches the original run exactly.

Case-level scores are in `results/scores_ref_test.csv`, with one row per case, evidence condition and system. Ground truth for each case is in `data/processed/cases/<network>/<case_id>.json`. It is written only by the simulator.

## 4. Folder guide

| Folder | Contents |
|---|---|
| `src/` | All code. `twin.py` is the SimPy digital twin, `cases.py` the hidden truth, `systems.py` systems A, B and E, `causal.py` the DoWhy models, `optimiser.py` the OR-Tools MILP |
| `config/` | Every setting and threshold, frozen before the test run |
| `manifests/` | Raw-file manifests with MD5 and SHA-256 hashes, and `freeze_hashes.txt` |
| `data/raw/`, `data/interim/` | Public USGS, GDACS, UN Comtrade and Natural Earth extracts. GDELT daily files are listed in the manifest and can be re-downloaded with `src/collect_gdelt.py` |
| `data/processed/` | EVENT and EVIDENCE tables, the case lists, the 126-, 250- and 500-node networks, the stress-test networks and all truth files |
| `outputs/` | Frozen system records (`records_*.jsonl`) and the confidence calibration file |
| `outputs/sens_4x_archive/` | Superseded first stress-test run; see Section 6 |
| `results/` | Every table and test result used in the paper |
| `figures/` | The figures as printed |
| `tests/` | Unit tests |
| `documentation_validation_log.md` | Every design change made on validation data before the freeze, plus the post-freeze steps |

## 5. Re-running everything from scratch

This takes several hours. It is not needed to check the paper, because `repro_check.py` already re-derives the models, decisions and truth.

```
python src/collect_hazards.py; python src/collect_gdelt.py 2; python src/collect_comtrade_geo.py
python src/build_network.py ref; python src/build_network.py small 0.5; python src/build_network.py large 2.0
python src/build_events.py; python src/cases.py shortlist ref hazard,news; python src/cases.py run ref all 0 1
python -c "import sys; sys.path.insert(0,'src'); import run_benchmark as RB; RB.fit('ref')"
python src/run_parallel.py ref val 0 1; python src/run_parallel.py ref test 0 1
cp outputs/records_ref_val_w0.jsonl outputs/records_ref_val.jsonl; cp outputs/records_ref_test_w0.jsonl outputs/records_ref_test.jsonl
python src/analyse.py main ref; python src/causal_eval.py; python src/retrieval_eval.py
python src/oracle_diag.py; python src/oracle_diag.py 30                       # oracle diagnostic (3 and 30 planning reps)
for g in cat geo; do python src/ood.py fit $g; python src/ood.py run $g 0 1; done   # out-of-distribution splits
for t in small large; do python src/cases.py run $t all 0 1; python src/netsize.py $t 0 1
  cp outputs/records_${t}_test_w0.jsonl outputs/records_${t}_test.jsonl; done        # network-size transfer
python src/final_report.py
python src/make_scenarios.py; sh src/sensitivity.sh
python src/sens_eval.py keys; for t in sensBase sensA sensB sensC; do python src/sens_eval.py fill $t; done
python src/sens_eval.py table
```

GDELT, USGS and GDACS may have changed since collection. The shipped manifests record the hash of every file that was used.

## 6. Disclosed post-freeze steps and one correction

- **Re-scoring.** The post-hoc oracle diagnostic found an action 260,787 cost units cheaper in one test case (C-GDELT-008648). All systems were then re-scored against the best observed action. The original scores are kept in `results/scores_ref_test_frozen_reference.csv` and give the same ranking. The paper reports both.
- **Stress-test correction.** In a first run of scenarios B and C, the backorder-cost change was applied twice: once by an environment variable and once by `sim_override.json`. Those runs used 4x backorder cost instead of 2x. The variable was removed and B and C were re-run at 2x. The paper reports only the 2x runs. The 4x outputs are kept in `outputs/sens_4x_archive/` for transparency. The baseline and scenario A were not affected.
- **Simulator fix.** Scenario A exposed a crash in stock reallocation when no donor warehouse remained. The index arrays are now integer. That code path never ran in the main benchmark, so its results are unchanged.

## 7. Scope

- The network, capacities and costs are synthetic. They are calibrated with public trade and geography data.
- Ground truth comes from a stylised hidden hazard model inside the simulator. Every system is scored against it.
- No company data, human participants or real-time stream was used.
- Language-model front ends are outside the scope of this paper, so their code and prompts are not included.

## 8. Licence and citation

Code is released under the MIT licence (`LICENSE`). The public source data keep their own terms: USGS (public domain), GDACS, GDELT, UN Comtrade and Natural Earth (public domain).

If you use this work, please cite the ICSC 2027 paper (full reference to be added after publication in IEEE Xplore).
