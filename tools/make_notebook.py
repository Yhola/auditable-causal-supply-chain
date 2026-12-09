"""Generates notebooks/reproduce_paper.ipynb (run: python tools/make_notebook.py)."""
import json
from pathlib import Path

REPO = "https://github.com/Yhola/auditable-causal-supply-chain"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md(f"""
# Reproduce every result in the paper

**Paper:** *Auditable Causal AI for Multi-Tier Supply-Chain Disruption Management: Counterfactual Evaluation Reveals an Exposure Bottleneck* (IEEE ICSC 2027).
**Code and data:** {REPO}

This notebook downloads the public repository, shows the dataset, re-runs every experiment in the paper from the
committed data and code, and then compares

1. every regenerated results file with the published one, and
2. every number printed in the paper with the regenerated value.

It needs **no GPU** (all experiments run on CPU) and no account or key. **Runtime → Run all.** Part A takes about
1 to 1.5 hours on a free Colab CPU machine; Part B (out-of-distribution and network-size runs) adds about 1 hour and is optional.

Nothing here is copied from earlier runs: models are refitted from the training split, the systems are re-run and the
simulator re-generates ground truth where stated. Every cell keeps its output, so a saved copy of this notebook is a record of the run.
""")
md("## 0. The machine this run used")
code("""
!date -u
!echo "CPU cores: $(nproc)"; grep -m1 "model name" /proc/cpuinfo; free -g | head -2
!nvidia-smi -L 2>/dev/null || echo "No GPU attached (none is needed)"
""")
md("## 1. Download the public repository")
code(f"""
!rm -rf /content/repo && git clone -q {REPO} /content/repo
%cd /content/repo
!git log -1 --format="Repository commit %H, committed %ci"
!gunzip -kf outputs/records_ref_test.jsonl.gz outputs/records_ref_val.jsonl.gz
!cp -r results results_published && echo "Published results saved to results_published/ for comparison at the end."
""")
md("""
## 2. Install the exact package versions

The paper's code needs Python 3.13 and the versions pinned in `requirements.txt`. To avoid touching Colab's own
Python, they are installed into a separate environment with `uv` (about 3 to 5 minutes).
""")
code("""
!pip -q install uv
!uv venv -q --managed-python -p 3.13 /content/venv
!uv pip install -q -p /content/venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
PY = "/content/venv/bin/python"
import os; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["TOKENIZERS_PARALLELISM"] = "false"
!{PY} --version
!{PY} -c "import numpy, pandas, sklearn, dowhy, ortools, simpy; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scikit-learn', sklearn.__version__, '| dowhy', dowhy.__version__, '| ortools', ortools.__version__)"
""")
md("""
## 3. The dataset

Everything below is read from files in the public repository. The paper's counts are printed next to the counts in the files.
""")
code("""
import pandas as pd, json, glob, collections
E = pd.read_csv("data/processed/EVENT.csv"); V = pd.read_csv("data/processed/EVIDENCE.csv")
N = pd.read_csv("data/processed/network_ref/nodes.csv"); C = pd.read_csv("data/processed/CASE_ref.csv")
mat = collections.Counter()
for cid, split in zip(C.case_id, C.split):            # the 4,865 benchmark cases listed in CASE_ref.csv
    mat[split] += int(json.load(open(f"data/processed/cases/ref/{cid}.json"))["material"])
check = pd.DataFrame([
    ("events (EVENT table)", len(E), 17325), ("evidence items (EVIDENCE table)", len(V), 25427),
    ("network nodes", len(N), 250), ("benchmark cases", len(C), 4865),
    ("train / validation / test cases", "/".join(str((C.split == s).sum()) for s in ("train", "val", "test")), "2779/945/1141"),
    ("material cases train / val / test", f"{mat['train']}/{mat['val']}/{mat['test']}", "93/34/42")],
    columns=["item", "in the files", "printed in the paper"])
check["match"] = check["in the files"].astype(str) == check["printed in the paper"].astype(str)
display(check)
print("Events by source:"); display(E.verification_sources.str.split(";").str[0].value_counts().to_frame("events"))
print("Network nodes by type:"); display(N.type.value_counts().to_frame("nodes"))
print("Three example evidence items:"); display(V.sample(3, random_state=1)[["evidence_id", "event_id", "source", "title"]])
""")
md("""
# Part A: re-run the experiments

## 4. Unit tests (simulator conservation, every mitigation lever, evidence audit)
""")
code("!{PY} -m pytest -q tests")
md("""
## 5. Clean-room check: refit models, re-run decisions, rebuild tables, re-simulate truth (about 25 minutes)

`src/repro_check.py` runs six steps and prints PASS or FAIL for each:
R1 unit tests; R3 refits every model from the training split; R4 re-runs systems A, B and E on 100 test cases
(1,500 decisions) and compares each decision; R2 re-scores all frozen test records against the simulator truth and
rebuilds Tables II and III, Fig. 3 and Fig. 4; R5 re-simulates ground truth for 12 test cases; R6 rebuilds the
stress-test inputs and Table VI and re-simulates four stress-test truth files.
""")
code("!{PY} -W ignore src/repro_check.py results_published")
md("## 6. Causal effect estimation against do() truth (Table IV, Fig. 5)")
code("!{PY} -W ignore src/causal_eval.py > /dev/null && echo done && cat results/causal_eval_ref.json | head -40")
md("## 7. Evidence retrieval (Section VII-G)")
code("!{PY} -W ignore src/retrieval_eval.py | head -30")
md("""## 8. Oracle diagnostic: the same decision layer given true exposure (Section VII-A)

The plans this diagnostic chooses were already simulated in the original run, and their simulated costs are stored in the case truth files, so this step re-plans and re-scores but does not re-simulate them.""")
code("!{PY} -W ignore src/oracle_diag.py")
md("## 9. Grounding ladder: where event-to-network mapping fails (Table V)")
code("!{PY} -W ignore src/grounding_eval.py | tail -60")
md("## 10. Rebuild the figures from the regenerated results")
code("""
!{PY} -W ignore src/final_report.py > /dev/null && {PY} -W ignore src/fig_static.py > /dev/null && echo "figures rebuilt"
from IPython.display import Image, display
for f, cap in [("fig_network.png", "Fig. 1  Network"), ("fig_regret.png", "Fig. 3  Regret by evidence condition"),
               ("fig_robustness.png", "Fig. 4  Macro-F1 and false alarms by condition"), ("fig_causal.png", "Fig. 5  Effect estimates vs do() truth")]:
    print(cap); display(Image(f"figures/{f}", width=520))
""")
md("""
# Part B (optional, about 1 hour): out-of-distribution and network-size runs

These retrain without cyber events or without the Americas, and apply the frozen models to the 126- and 500-node
networks (Section VII-E). Skip to Section 12 if you only need Part A.
""")
code("""
!for g in cat geo; do {PY} -W ignore src/ood.py fit $g > /dev/null && {PY} -W ignore src/ood.py run $g 0 1 > /dev/null && echo "OOD $g done"; done
!for t in small large; do {PY} -W ignore src/netsize.py $t 0 1 > /dev/null && cp outputs/records_${t}_test_w0.jsonl outputs/records_${t}_test.jsonl && echo "network $t done"; done
!{PY} -W ignore src/final_report.py > /dev/null && echo "tables rebuilt"
""")
md("""
## 12. Compare every regenerated file with the published results

`rebuilt` means the file was produced again in this notebook. `IDENTICAL` means every value equals the published
file (relative tolerance 1e-9).
""")
code("!{PY} tools/compare_results.py results_published")
md("## 13. Compare every number printed in the paper with this run")
code("""
!{PY} src/paper_check.py > /tmp/pc.txt; tail -1 /tmp/pc.txt
pc = pd.read_csv("results/paper_check.csv"); display(pc)
""")
md("""
## How to keep a record of this run

**File → Save a copy in Drive** (or **File → Download → .ipynb**). The saved notebook keeps every output above,
including the machine details in Section 0 and the repository commit in Section 1.
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                  "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).resolve().parents[1] / "notebooks" / "reproduce_paper.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("written", out, len(cells), "cells")
