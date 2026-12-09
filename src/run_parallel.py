"""Run run_benchmark.run_split for one worker shard: python src/run_parallel.py <tag> <split> <worker> <nworkers> [models_suffix] [out_suffix]"""
import sys, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_benchmark as RB
tag, split, w, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
ms = sys.argv[5] if len(sys.argv) > 5 else ""; os_ = sys.argv[6] if len(sys.argv) > 6 else ""
m = RB.load_models(tag, ms)
RB.run_split(tag, split, m, suffix=f"{os_}_w{w}", case_filter=lambda r: zlib.crc32(r.name.encode()) % n == w)
