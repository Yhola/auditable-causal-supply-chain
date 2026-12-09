"""Hidden ground-truth generator: real public event -> network disruption (simulator side only).

Systems never import this module. Each event is mapped to node capacity losses and edge delays
with case-seeded randomness, using hazard-specific attenuation with distance and node-type
susceptibility. Parameters are stylised assumptions (config/hazard_truth.json), not fitted
damage functions; they are documented as such in the paper.
"""
import json, math
from pathlib import Path
import numpy as np
from twin import Disruption

ROOT = Path(__file__).resolve().parents[1]
H = json.loads((ROOT / "config/hazard_truth.json").read_text())


def _dist(net, lat, lon):
    p1 = np.radians(lat); p2 = np.radians(net.lat); dl = np.radians(net.lon - lon)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def intensity(ev):
    """Scalar 0..1 hazard intensity from the structured source fields."""
    c, st = ev["category"], ev.get("subtype")
    mag = ev.get("magnitude")
    if c == "natural_hazard" and st == "EQ" and mag is not None:
        return float(np.clip((float(mag) - 5.0) / 3.0, 0, 1))
    if c == "natural_hazard" and ev.get("alert") in ("Green", "Orange", "Red"):
        a = {"Green": 0.25, "Orange": 0.6, "Red": 0.9}.get(ev.get("alert"), 0.3)
        return a
    # news-derived: coverage breadth as a proxy for scale
    ns = float(ev.get("num_sources") or 1)
    return float(np.clip(0.25 + 0.15 * math.log2(ns + 1), 0, 1))


def generate(net, ev, seed):
    rng = np.random.default_rng(seed)
    d = _dist(net, ev["lat"], ev["lon"])
    c, st = ev["category"], ev.get("subtype")
    key = st if c == "natural_hazard" else c
    P = H[key]; I = intensity(ev)
    radius = P["radius_km"][0] + I * (P["radius_km"][1] - P["radius_km"][0])
    if c == "natural_hazard" and st == "EQ":
        m_eff = float(ev["magnitude"]) if ev.get("magnitude") is not None else 5.0 + 3.0 * I
        radius = 10 ** (0.5 * m_eff - 1.6) * H["EQ"]["radius_mult"]
    nl, ed = {}, {}
    sus = np.array([P["susceptibility"].get(t, 0.0) for t in net.type])
    if P.get("mode") == "nearest":
        # localised event (strike, fire, cyber): at most one node of the eligible types near the location
        elig = np.where((sus > 0) & (d <= radius))[0]
        if len(elig) and rng.random() < P["match_prob"]:
            w = sus[elig] * np.exp(-d[elig] / max(radius / 2, 1))
            i = int(rng.choice(elig, p=w / w.sum()))
            sev = float(np.clip(rng.uniform(*P["severity"]) * (0.6 + 0.4 * I), 0.05, 1.0))
            dur = float(np.clip(rng.lognormal(math.log(P["duration_days"][0] + I * (P["duration_days"][1] - P["duration_days"][0])), 0.35), 1, 150))
            nl[net.ids[i]] = [round(sev, 3), int(rng.integers(0, 2)), int(round(dur)), int(rng.integers(*P["recovery_days"]))]
    else:
        p_hit = np.exp(-(d / max(radius, 1)) ** 2) * sus
        hit = np.where(rng.random(net.nN) < p_hit)[0]
        for i in hit:
            base = I * sus[i] * math.exp(-(d[i] / radius) ** 2 / 2)
            sev = float(np.clip(base + rng.normal(0, 0.12), 0.05, 1.0))
            if sev < 0.08:
                continue
            mu = P["duration_days"][0] + I * (P["duration_days"][1] - P["duration_days"][0])
            dur = float(np.clip(rng.lognormal(math.log(mu), 0.4), 1, 150))
            nl[net.ids[i]] = [round(sev, 3), int(rng.integers(0, 3)), int(round(dur)), int(rng.integers(*P["recovery_days"]))]
    if P.get("edge_delay"):
        lo, hi = P["edge_delay"]["days"]
        near = set(np.where(d <= radius * P["edge_delay"]["radius_mult"])[0])
        if near and rng.random() < P["edge_delay"]["prob"]:
            xd = int(rng.integers(lo, hi + 1)); du = int(rng.integers(*P["edge_delay"]["duration"]))
            for e in range(net.nE):
                if net.src[e] in near or net.dst[e] in near:
                    ed[e] = [int(max(1, round(xd * (0.5 + 0.5 * I)))), 0, du]
    return Disruption(nl, ed), {"radius_km": float(radius), "intensity": I}
