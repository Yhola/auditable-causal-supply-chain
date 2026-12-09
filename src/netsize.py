"""Network-size transfer: reference-trained models applied (no retraining) to the 126- and 500-node networks.
python src/netsize.py <small|large> <worker> <n>"""
import sys, zlib, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_benchmark as RB
from twin import Network
from features import NodeStatic

tag, w, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = RB.load_models("ref"); net = Network(tag); ns = NodeStatic(net)
ml, E = m["ml"], m["E"]
for obj in (ml, ml.exp, E, E.exp, E.prop, E.eff):
    obj.net = net; obj.ns = ns
RB.run_split(tag, "test", {"ml": ml, "E": E}, systems=("A", "B", "E"), suffix=f"_w{w}",
             case_filter=lambda r: zlib.crc32(r.name.encode()) % n == w)
