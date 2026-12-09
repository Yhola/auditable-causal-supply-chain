"""OOD experiments: retrain learned components without a category / a region, evaluate on that held-out group.
python src/ood.py fit <cat|geo> ; python src/ood.py run <cat|geo> <worker> <n>"""
import sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_benchmark as RB

GROUPS = {"cat": lambda r: r["category"] == "cyber_operational",
          "geo": lambda r: float(r["lon"]) < -30}          # Americas
if __name__ == "__main__":
    cmd, g = sys.argv[1], sys.argv[2]
    if cmd == "fit":
        RB.fit("ref", exclude=GROUPS[g], suffix=f"_ood_{g}")
    else:
        w, n = int(sys.argv[3]), int(sys.argv[4])
        for ms, os_ in ((f"_ood_{g}", f"_ood_{g}"), ("", f"_id_{g}")):
            m = RB.load_models("ref", ms)
            RB.run_split("ref", "test", m, systems=("B", "E"), suffix=f"{os_}_w{w}",
                         case_filter=lambda r: GROUPS[g](r) and zlib.crc32(r.name.encode()) % n == w)
