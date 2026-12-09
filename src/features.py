"""Shared feature construction (system side: uses only presented evidence frame + public network data)."""
import math
import numpy as np, pandas as pd

CATS = ["natural_hazard", "port_disruption", "logistics_transport", "supplier_factory", "cyber_operational"]
SUBS = ["EQ", "TC", "FL", "VO", "WF"]
TYPES = ["T3", "T2", "T1", "PLANT", "PORT_EXP", "PORT_IMP", "WH", "DC", "MARKET"]
ALERT = {"Green": 0.25, "Orange": 0.6, "Red": 0.9}


def dist_km(net, lat, lon):
    p1 = np.radians(lat); p2 = np.radians(net.lat); dl = np.radians(net.lon - lon)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def frame_intensity(f):
    """System-side intensity proxy from the extracted frame (mirrors public scales, not the truth model)."""
    if f.get("subtype") == "EQ" and f.get("magnitude") is not None:
        return float(np.clip((float(f["magnitude"]) - 5.0) / 3.0, 0, 1))
    if f.get("alert") in ALERT:
        return ALERT[f["alert"]]
    return float(np.clip(0.25 + 0.15 * math.log2(f.get("n_domains", 1) + 1), 0, 1))


def event_vec(f):
    v = {f"cat_{c}": float(f.get("category") == c) for c in CATS}
    v.update({f"sub_{s}": float(f.get("subtype") == s) for s in SUBS})
    v["magnitude"] = float(f["magnitude"]) if f.get("magnitude") is not None else -1.0
    v["alert"] = ALERT.get(f.get("alert"), 0.0)
    v["n_domains"] = float(f.get("n_domains", 1))
    v["intensity"] = frame_intensity(f)
    v["status_normal"] = float(f.get("status") == "normal"); v["status_severe"] = float(f.get("status") == "severe")
    v["has_loc"] = float("lat" in f)
    return v


class NodeStatic:
    """Public network attributes per node (what a firm knows about its own network)."""

    def __init__(self, net):
        self.net = net
        n = net
        self.alt_any = np.zeros(n.nN)
        for e in range(n.nE):
            if n.alt_src[e] >= 0:
                self.alt_any[n.src[e]] = 1
        self.flow_share = n.dem / n.D
        self.bc = n.N.betweenness.to_numpy()
        self.spare = n.N.spare.to_numpy(); self.cover = n.cover
        # downstream cover (days) along the cheapest buffer path to markets, and flow shares F[n, d]
        order = {t: i for i, t in enumerate(TYPES)}
        topo = sorted(range(n.nN), key=lambda i: order[n.type[i]])
        self.F = np.zeros((n.nN, n.nN))
        out_share = {}
        for e in range(n.nE):
            out_share.setdefault(int(n.src[e]), []).append((int(n.dst[e]), n.share[e] if n.is_prod[n.src[e]] else
                                                            (n.rate[e] / max(n.rate[n.src == n.src[e]].sum(), 1e-9))))
        for i in topo[::-1]:
            self.F[i, i] = 1.0
            for d, s in out_share.get(i, []):
                self.F[i] += s * self.F[d]
        self.down_cover = np.zeros(n.nN)
        for i in topo[::-1]:
            ch = n.children[i]
            self.down_cover[i] = (n.cover[i] if n.type[i] in ("T2", "T1", "PLANT", "WH", "DC") else 0) + (
                min(self.down_cover[c] for c in ch) if ch else 0)

    def node_frame(self, ev, lat, lon, max_km=1500):
        n = self.net
        d = dist_km(n, lat, lon)
        idx = np.where(d <= max_km)[0]
        rows = pd.DataFrame({"node": idx, "dist_km": d[idx], "log_dist": np.log1p(d[idx])})
        for t in TYPES:
            rows[f"type_{t}"] = (n.type[idx] == t).astype(float)
        rows["cover"] = self.cover[idx]; rows["spare"] = self.spare[idx]; rows["alt"] = self.alt_any[idx]
        rows["flow_share"] = self.flow_share[idx]; rows["betweenness"] = self.bc[idx]; rows["down_cover"] = self.down_cover[idx]
        rank = np.argsort(np.argsort(d[idx])) if len(idx) else np.array([])
        rows["dist_rank"] = rank
        for k, v in ev.items():
            rows[k] = v
        return rows
