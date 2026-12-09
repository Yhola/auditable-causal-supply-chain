"""Phase 3: SimPy digital twin of the multi-tier network (daily resolution).

SimPy schedules the event structure (mitigation activation, qualification delay, window end) and
the daily material-flow tick. Each tick advances vectorised numpy state for R common-random-number
replications at once, so competing actions see identical demand and transport noise.

Flow: T3 -> T2 -> T1 -> PLANT (Leontief: one unit of every input slot per unit of output)
-> export port (throughput-limited queue) -> sea lane -> import port (queue) -> WH -> DC
(order-up-to) -> MARKET (Poisson demand, backorders served first).

Disruption truth is a Disruption object (node capacity losses with recovery ramps, edge delays).
Mitigation levers: alternate qualified supplier, port diversion, air expedite, inter-WH stock
reallocation, production shift to other plants.
"""
from dataclasses import dataclass, field
from pathlib import Path
import json, math
import numpy as np, pandas as pd, simpy

ROOT = Path(__file__).resolve().parents[1]
SIMCFG = json.loads((ROOT / "config/simulation.json").read_text())
# Stress-test backorder cost comes ONLY from network_<tag>/sim_override.json (see Network). An environment
# multiplier used in a first run was applied on top of the override and doubled the intended change; it was removed.
PROD = ("T3", "T2", "T1", "PLANT")
LEVERS = ("alt", "divert", "expedite", "realloc", "shift")


@dataclass
class Disruption:
    """Hidden truth. node_loss: {node_id: [severity, start_offset, duration, recovery_days]};
    edge_delay: {edge_index: [extra_days, start_offset, duration]}."""
    node_loss: dict = field(default_factory=dict)
    edge_delay: dict = field(default_factory=dict)

    def to_json(self):
        return {"node_loss": self.node_loss, "edge_delay": {str(k): v for k, v in self.edge_delay.items()}}

    @staticmethod
    def from_json(d):
        return Disruption({k: list(v) for k, v in d["node_loss"].items()},
                          {int(k): list(v) for k, v in d["edge_delay"].items()})


@dataclass(frozen=True)
class Action:
    alt: tuple = ()
    divert: tuple = ()
    expedite: tuple = ()
    realloc: tuple = ()
    shift: tuple = ()

    def key(self):
        return ";".join(f"{f}:" + ",".join(sorted(getattr(self, f))) for f in LEVERS if getattr(self, f)) or "hold"

    def is_hold(self):
        return not any(getattr(self, f) for f in LEVERS)

    def levers(self):
        return [(f, x) for f in LEVERS for x in getattr(self, f)]

    @staticmethod
    def from_levers(lv):
        d = {f: set() for f in LEVERS}
        for f, x in lv:
            d[f].add(x)
        return Action(**{k: tuple(sorted(v)) for k, v in d.items()})

    @staticmethod
    def from_key(k):
        if k == "hold":
            return Action()
        d = {}
        for part in k.split(";"):
            f, xs = part.split(":"); d[f] = tuple(sorted(xs.split(",")))
        return Action(**d)


class Network:
    def __init__(self, tag="ref"):
        d = ROOT / "data/processed" / f"network_{tag}"
        self.tag = tag
        self.N = pd.read_csv(d / "nodes.csv", index_col=0)
        ov = d / "sim_override.json"                      # stress-test scenarios only (absent for the main study)
        self.override = json.loads(ov.read_text()) if ov.exists() else {}
        self.bo_cost = SIMCFG["backorder_cost"] * self.override.get("backorder_mult", 1.0)
        self.E = pd.read_csv(d / "edges.csv")
        N, E = self.N, self.E
        self.ids = list(N.index); self.ix = {n: i for i, n in enumerate(self.ids)}
        self.type = N.type.to_numpy(); self.nN = len(N)
        self.src = E.src.map(self.ix).to_numpy(); self.dst = E.dst.map(self.ix).to_numpy(); self.nE = len(E)
        self.lead = E.lead_days.to_numpy().astype(int); self.rate = E.rate.to_numpy()
        self.mode = E["mode"].to_numpy()
        self.dem = N.demand.to_numpy(); self.cap = N.capacity.to_numpy(); self.cover = N.cover_days.to_numpy()
        self.lat, self.lon = N.lat.to_numpy(), N.lon.to_numpy()
        self.is_prod = np.isin(self.type, PROD)
        sup = np.where(self.mode == "supply")[0]
        self.sup = sup[np.argsort(self.dst[sup], kind="stable")]
        self.sup_pos = {int(e): k for k, e in enumerate(self.sup)}       # edge -> slot column
        self.sup_cons = self.dst[self.sup]
        self.cons, self.cons_start = np.unique(self.sup_cons, return_index=True)
        out_tot = np.zeros(self.nN); np.add.at(out_tot, self.src, self.rate)
        self.share = np.where(out_tot[self.src] > 0, self.rate / np.maximum(out_tot[self.src], 1e-12), 0.0)
        self.pout = np.where(self.is_prod[self.src])[0]                   # edges carrying producer output
        self.pout_sup = np.array([self.sup_pos.get(int(e), -1) for e in self.pout])
        self.pe = np.where(self.type == "PORT_EXP")[0]; self.pi = np.where(self.type == "PORT_IMP")[0]
        self.wh = np.where(self.type == "WH")[0]; self.dc = np.where(self.type == "DC")[0]
        self.mk = np.where(self.type == "MARKET")[0]; self.plants = np.where(self.type == "PLANT")[0]
        self.D = self.dem[self.mk].sum()
        sea = {(int(a), int(b)): e for e, (a, b) in enumerate(zip(self.src, self.dst)) if self.mode[e] == "sea"}
        self.sea_e = np.array([[sea[(int(p), int(i))] for i in self.pi] for p in self.pe])   # [nPE, nPI]
        r = self.rate[self.sea_e]; rs = r.sum(1, keepdims=True)
        self.sea_share = np.where(rs > 0, r / np.maximum(rs, 1e-12), 0.0)                   # regional allocation
        iw = [e for e in range(self.nE) if self.type[self.src[e]] == "PORT_IMP"]
        self.iw_e = np.array(iw); self.iw_port = np.searchsorted(self.pi, self.src[self.iw_e])
        tot = np.zeros(len(self.pi)); np.add.at(tot, self.iw_port, self.rate[self.iw_e])
        self.iw_share = np.where(tot[self.iw_port] > 0, self.rate[self.iw_e] / np.maximum(tot[self.iw_port], 1e-12), 0)
        wd = [e for e in range(self.nE) if self.type[self.src[e]] == "WH"]
        self.wd_e = np.array(wd); self.wd_wh = self.src[self.wd_e]; self.wd_dc = self.dst[self.wd_e]
        dm = [e for e in range(self.nE) if self.type[self.src[e]] == "DC"]
        self.dm_e = np.array(dm); self.dm_mk = np.searchsorted(self.mk, self.dst[self.dm_e])
        self.mk_dc = np.zeros(len(self.mk), dtype=int)
        self.mk_dc[self.dm_mk] = np.searchsorted(self.dc, self.src[self.dm_e])
        self.alt_src = np.array([self.ix[a] if isinstance(a, str) else -1 for a in E.alt_src])
        self.alt_port = {self.ix[n]: self.ix[a] for n, a in N.alt_port.dropna().items()}
        self.upstream = {}
        for p in self.plants:
            tree, fr = {int(p)}, [int(p)]
            while fr:
                nx_ = []
                for x in fr:
                    for e in self.sup[self.sup_cons == x]:
                        if self.src[e] not in tree:
                            tree.add(int(self.src[e])); nx_.append(int(self.src[e]))
                fr = nx_
            self.upstream[int(p)] = np.array(sorted(tree))
        # downstream reachability (for causal paths)
        self.children = {i: [] for i in range(self.nN)}
        for a, b in zip(self.src, self.dst):
            self.children[int(a)].append(int(b))

    def km(self, a, b):
        p1, p2 = math.radians(self.lat[a]), math.radians(self.lat[b]); dl = math.radians(self.lon[b] - self.lon[a])
        h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 6371 * 2 * math.asin(min(1, math.sqrt(h)))

    def road_lead(self, a, b):
        return 1 + math.ceil(self.km(a, b) / SIMCFG["road_km_per_day"])


class Twin:
    def __init__(self, net, dis, act, seeds, exec_delay=0):
        self.n, self.dis, self.act = net, dis, act
        C = SIMCFG
        self.T = C["warmup_days"] + C["horizon_days"]; self.t0 = C["warmup_days"]
        self.seeds = list(seeds); self.R = len(self.seeds)
        self.t_act = self.t0 + C["detection_lag_days"] + exec_delay

    # ------------------------------------------------------------------ setup
    def _profiles(self):
        n, T = self.n, self.T
        capm = np.ones((T, n.nN)); delay = np.zeros((T, n.nE), dtype=int)
        for nid, (s, st, du, rc) in self.dis.node_loss.items():
            i = n.ix[nid]; a = self.t0 + int(st); b = min(T, a + int(du))
            capm[a:b, i] *= (1 - s)
            rc = int(max(1, rc))
            for k in range(rc):
                if b + k < T:
                    capm[b + k, i] *= 1 - s * (1 - (k + 1) / (rc + 1))
        for e, (x, st, du) in self.dis.edge_delay.items():
            a = self.t0 + int(st); b = min(T, a + int(du))
            delay[a:b, int(e)] = np.maximum(delay[a:b, int(e)], int(x))
        return capm, delay

    def _init(self):
        n, R, T = self.n, self.R, self.T
        self.L = SIMCFG["pipeline_slots"]; L = self.L
        self.capm, self.edelay = self._profiles()
        rngs = [np.random.default_rng(s) for s in self.seeds]
        self.jit = np.stack([(g.random((T, n.nE)) < SIMCFG["jitter_prob"]) for g in rngs]).astype(np.int8)
        self.dmd = np.stack([g.poisson(n.dem[n.mk], (T, len(n.mk))) for g in rngs]).astype(float)
        self.pipe_s = np.zeros((R, len(n.sup), L))      # arrivals into input slots
        self.pipe_n = np.zeros((R, n.nN, L))            # arrivals into port queues / WH / DC stock
        self.pipe_div = np.zeros((R, n.nN, L))          # cargo of import port p arriving at its alternate
        for k, e in enumerate(n.sup):
            self.pipe_s[:, k, :n.lead[e]] = n.rate[e]
        for e in range(n.nE):
            if n.mode[e] != "supply":
                self.pipe_n[:, n.dst[e], :n.lead[e]] += n.rate[e]
        self.inv_in = np.tile(n.rate[n.sup] * n.cover[n.sup_cons], (R, 1))
        self.backlog = np.zeros((R, n.nN)); self.queue = np.zeros((R, n.nN)); self.div_q = np.zeros((R, n.nN))
        self.inv = np.zeros((R, n.nN))
        self.inv[:, n.wh] = n.dem[n.wh] * n.cover[n.wh]; self.inv[:, n.dc] = n.dem[n.dc] * n.cover[n.dc]
        self.bo = np.zeros((R, len(n.mk)))
        self.cost = {k: np.zeros(R) for k in ("backorder", "holding") + LEVERS}
        self.fixed_paid = set()
        self.ontime = np.zeros(R); self.demand = np.zeros(R); self.served = np.zeros(R)
        self.bo_ts = np.zeros((R, T)); self.thru = np.zeros((R, n.nN)); self.thru_ts = np.zeros((T, n.nN))
        self.fg_created = np.zeros(R)
        self.fg0 = self._fg_stock()
        self.active = dict.fromkeys(LEVERS, False)
        self.ar = np.arange(R)

    def _fg_stock(self):
        n = self.n
        plant_port = np.isin(n.dst, n.pe) & (n.type[n.src] == "PLANT")
        return (self.pipe_n.sum((1, 2)) + self.pipe_div.sum((1, 2)) + self.queue.sum(1) + self.div_q.sum(1)
                + self.inv.sum(1))

    # ------------------------------------------------------------------ simpy processes
    def run(self):
        self._init()
        env = simpy.Environment()
        env.process(self._mitigation(env)); env.process(self._tick(env))
        env.run(until=self.T)
        return self._results()

    def _pay_fixed(self, lever, x):
        if (lever, x) not in self.fixed_paid:
            self.fixed_paid.add((lever, x)); self.cost[lever] += SIMCFG["levers"][f"{lever}_fixed"]

    def _mitigation(self, env):
        lv = SIMCFG["levers"]
        if self.act.is_hold():
            return
        yield env.timeout(self.t_act)
        for f in ("divert", "expedite", "shift"):
            self.active[f] = bool(getattr(self.act, f))
            for x in getattr(self.act, f):
                self._pay_fixed(f, x)
        if self.act.realloc:
            self._realloc()
        for x in self.act.alt:
            self._pay_fixed("alt", x)
        yield env.timeout(lv["alt_qualification_days"])
        self.active["alt"] = bool(self.act.alt)
        yield env.timeout(max(1, lv["window_days"] - lv["alt_qualification_days"]))
        for k in self.active:
            self.active[k] = False

    def _tick(self, env):
        while True:
            self._step(int(env.now)); yield env.timeout(1)

    def _realloc(self):
        n, lv = self.n, SIMCFG["levers"]
        tgt = np.array([n.ix[w] for w in self.act.realloc], dtype=int)
        donors = np.array([w for w in n.wh if w not in tgt], dtype=int)
        excess = np.maximum(0, self.inv[:, donors] - lv["realloc_keep_cover"] * n.dem[donors])
        pool = lv["realloc_fraction"] * excess.sum(1)
        move = np.minimum(pool, lv["realloc_days"] * n.dem[tgt].sum())
        frac = np.where(excess.sum(1) > 0, move / np.maximum(excess.sum(1), 1e-12), 0)
        self.inv[:, donors] -= excess * frac[:, None]
        w = n.dem[tgt] / n.dem[tgt].sum()
        tt = (self.t_act + lv["realloc_lead_days"]) % self.L
        self.pipe_n[:, tgt, tt] += move[:, None] * w[None, :]
        for x in self.act.realloc:
            self._pay_fixed("realloc", x)
        self.cost["realloc"] += lv["realloc_unit"] * move

    # ------------------------------------------------------------------ daily flow
    def _step(self, t):
        n, R, L, C, lv, ar = self.n, self.R, self.L, SIMCFG, SIMCFG["levers"], self.ar
        s = t % L; cap = n.cap * self.capm[t]; post = t >= self.t0
        # 1 arrivals
        self.inv_in += self.pipe_s[:, :, s]; self.pipe_s[:, :, s] = 0
        a = self.pipe_n[:, :, s].copy(); self.pipe_n[:, :, s] = 0
        ports = np.isin(n.type, ("PORT_EXP", "PORT_IMP"))
        self.queue[:, ports] += a[:, ports]; self.inv[:, ~ports] += a[:, ~ports]
        self.div_q += self.pipe_div[:, :, s]; self.pipe_div[:, :, s] = 0
        # 2 production
        tgt = n.dem.copy()
        if self.active["shift"]:
            sp = {n.ix[p] for p in self.act.shift}
            for p in n.plants:
                if int(p) not in sp:
                    tgt[n.upstream[int(p)]] = n.dem[n.upstream[int(p)]] * (1 + lv["shift_uplift"])
        need = tgt[None, :] + self.backlog
        inmin = np.full((R, n.nN), np.inf)
        inmin[:, n.cons] = np.minimum.reduceat(self.inv_in, n.cons_start, axis=1)
        out = np.where(n.is_prod[None, :], np.maximum(0, np.minimum(np.minimum(cap[None, :], need), inmin)), 0.0)
        self.backlog = np.where(n.is_prod[None, :],
                                np.minimum(need - out, lv["backlog_cap_days"] * n.dem[None, :]), 0.0)
        if self.active["shift"]:
            extra = np.maximum(0, out[:, n.plants] - n.dem[n.plants][None, :] - 0).sum(1)
            self.cost["shift"] += lv["shift_unit"] * extra
        self.inv_in -= out[:, n.sup_cons]
        self.fg_created += out[:, n.plants].sum(1)
        # 3 ship producer output
        ship = out[:, n.src[n.pout]] * n.share[n.pout]
        lead = n.lead[n.pout][None, :] + self.edelay[t, n.pout][None, :] + self.jit[:, t, n.pout]
        tt = (t + lead) % L
        issup = n.pout_sup >= 0
        cols = n.pout_sup[issup]
        self.pipe_s[ar[:, None], cols[None, :], tt[:, issup]] += ship[:, issup]
        pp = np.where(~issup)[0]                                       # plant -> export port
        dst = n.dst[n.pout[pp]].copy(); ld = tt[:, pp]
        if self.active["divert"]:
            for p in self.act.divert:
                pi_ = n.ix[p]
                if n.type[pi_] != "PORT_EXP":
                    continue
                for j, k in enumerate(pp):
                    if dst[j] == pi_:
                        a2 = n.alt_port[pi_]
                        tl = (t + n.road_lead(n.src[n.pout[k]], a2) + self.edelay[t, n.pout[k]]) % L
                        fr = 1.0 - self.capm[t, pi_]          # observed share of port capacity currently lost
                        self.pipe_div[ar, pi_, tl] += fr * ship[:, k]; ship[:, k] *= (1 - fr)
        np.add.at(self.pipe_n, (ar[:, None], dst[None, :], ld), ship[:, pp])
        # 3b alternate qualified suppliers fill the shortfall on edges of activated nodes
        if self.active["alt"]:
            for nid in self.act.alt:
                i = n.ix[nid]
                for k in np.where((n.src[n.pout] == i) & issup)[0]:
                    e = n.pout[k]; a_ = n.alt_src[e]
                    if a_ < 0:
                        continue
                    short = np.maximum(0, n.rate[e] - ship[:, k])
                    f = np.minimum(short, np.maximum(0, cap[a_] - out[:, a_]) * lv["alt_spare_fraction"])
                    out[:, a_] += f
                    ta = (t + n.lead[e] + lv["alt_extra_lead"]) % L
                    self.pipe_s[ar, n.pout_sup[k], ta] += f
                    self.cost["alt"] += lv["alt_unit"] * f
        # 4 export ports: air uplift, throughput-limited processing, sea split by destination demand
        q = self.queue[:, n.pe]
        if self.active["expedite"]:
            ws = np.array([n.ix[w] for w in self.act.expedite]); tot = q.sum(1)
            take = np.minimum(lv["air_daily_fraction"] * n.dem[ws].sum(), lv["air_max_queue_fraction"] * tot)
            q = q * (1 - np.where(tot > 0, take / np.maximum(tot, 1e-12), 0))[:, None]
            self.pipe_n[:, ws, (t + lv["air_lead_days"]) % L] += take[:, None] * (n.dem[ws] / n.dem[ws].sum())[None, :]
            self.cost["expedite"] += lv["air_unit"] * take
        proc = np.minimum(q, cap[n.pe][None, :]); self.queue[:, n.pe] = q - proc
        vol = proc[:, :, None] * n.sea_share[None, :, :]                         # [R, nPE, nPI]
        # cargo diverted from export port p is loaded at its alternate (spare capacity) on p's lanes
        if self.div_q[:, n.pe].any():
            spare_e = np.maximum(0, cap[n.pe][None, :] - proc)
            for k, p in enumerate(n.pe):
                if not self.div_q[:, p].any():
                    continue
                ka = np.searchsorted(n.pe, n.alt_port[int(p)])
                g = np.minimum(self.div_q[:, p], spare_e[:, ka]); spare_e[:, ka] -= g; self.div_q[:, p] -= g
                vol[:, k, :] += g[:, None] * n.sea_share[k][None, :]
                self.cost["divert"] += lv["divert_unit"] * g
        e = n.sea_e
        lead = n.lead[e][None] + self.edelay[t, e][None] + self.jit[:, t, :][:, e]
        dest = np.broadcast_to(n.pi[None, None, :], vol.shape).copy()
        divmask = np.zeros(len(n.pi), dtype=bool)
        if self.active["divert"]:
            for p in self.act.divert:
                if n.type[n.ix[p]] == "PORT_IMP":
                    divmask[np.searchsorted(n.pi, n.ix[p])] = True
        rr = np.broadcast_to(ar[:, None, None], vol.shape)
        if divmask.any():
            fr = np.where(divmask, 1.0 - self.capm[t, n.pi], 0.0)     # observed lost share at destination port
            dv = vol * fr[None, None, :]; vol = vol - dv
            np.add.at(self.pipe_div, (rr.ravel(), dest.ravel(), ((t + lead + lv["divert_extra_lead"]) % L).ravel()), dv.ravel())
            self.cost["divert"] += lv["divert_unit"] * dv.sum((1, 2))
        np.add.at(self.pipe_n, (rr.ravel(), dest.ravel(), ((t + lead) % L).ravel()), vol.ravel())
        # 5 import ports -> WHs; diverted cargo uses alternate port's spare capacity
        pr = np.minimum(self.queue[:, n.pi], cap[n.pi][None, :]); self.queue[:, n.pi] -= pr
        spare = np.maximum(0, cap[n.pi][None, :] - pr)
        f = pr[:, n.iw_port] * n.iw_share[None, :]
        ie = n.iw_e
        lead = n.lead[ie][None] + self.edelay[t, ie][None] + self.jit[:, t, ie]
        np.add.at(self.pipe_n, (ar[:, None], n.dst[ie][None, :], (t + lead) % L), f)
        if self.div_q[:, n.pi].any():
            for j, p in enumerate(n.pi):
                if not self.div_q[:, p].any():
                    continue
                a2 = n.alt_port[int(p)]; ja = np.searchsorted(n.pi, a2)
                g = np.minimum(self.div_q[:, p], spare[:, ja]); spare[:, ja] -= g; self.div_q[:, p] -= g
                for k in np.where(n.iw_port == j)[0]:
                    w = n.dst[ie[k]]
                    self.pipe_n[:, w, (t + n.road_lead(a2, w)) % L] += g * n.iw_share[k]
        # 6 WH -> DC order-up-to, limited by WH throughput
        we = n.wd_e
        pip = self.pipe_n[:, n.wd_dc, :].sum(2)
        S = n.dem[n.wd_dc] * (n.lead[we] + 1 + C["dc_safety_days"])
        order = np.maximum(0, S[None, :] - self.inv[:, n.wd_dc] - pip)
        sh = np.minimum(np.minimum(order, self.inv[:, n.wd_wh]), cap[n.wd_wh][None, :])
        self.inv[:, n.wd_wh] -= sh
        lead = n.lead[we][None] + self.edelay[t, we][None] + self.jit[:, t, we]
        np.add.at(self.pipe_n, (ar[:, None], n.wd_dc[None, :], (t + lead) % L), sh)
        # 7 DCs serve markets: backorders first, DC throughput limit
        dmd = self.dmd[:, t, :]
        req = self.bo + dmd
        tot = np.zeros((R, len(n.dc))); np.add.at(tot, (ar[:, None], n.mk_dc[None, :]), req)
        avail = np.minimum(self.inv[:, n.dc], C["dc_throughput_mult"] * cap[n.dc][None, :])
        give = np.minimum(avail, tot)
        frac = np.where(tot > 0, give / np.maximum(tot, 1e-12), 0)
        served_m = req * frac[:, n.mk_dc]
        ontime_m = np.minimum(dmd, np.maximum(0, served_m - self.bo))
        self.inv[:, n.dc] -= give
        self.bo = req - served_m
        # 8 outcomes (post warm-up)
        if post:
            prev = self.thru.mean(0)
            tb = self.bo.sum(1); self.bo_ts[:, t] = tb
            self.cost["backorder"] += n.bo_cost * tb
            self.cost["holding"] += C["holding_cost"] * (self.inv.sum(1) + self.queue.sum(1))
            self.ontime += ontime_m.sum(1); self.demand += dmd.sum(1); self.served += served_m.sum(1)
            self.thru[:, n.is_prod] += out[:, n.is_prod]
            self.thru[:, n.pe] += proc; self.thru[:, n.pi] += pr
            self.thru[:, n.wd_wh] += sh; self.thru[:, n.dc] += give
            self.thru[:, n.mk] += ontime_m
            self.thru_ts[t] = self.thru.mean(0) - prev
        self.served_total = getattr(self, "served_total", np.zeros(R)) + served_m.sum(1)

    def _results(self):
        n, C = self.n, SIMCFG
        thr = C["recovery_threshold_frac"] * n.D
        post = self.bo_ts[:, self.t0:]
        above = post > thr
        last = np.where(above.any(1), above.shape[1] - np.argmax(above[:, ::-1], axis=1), 0)
        mit = sum(self.cost[k] for k in LEVERS)
        total = self.cost["backorder"] + self.cost["holding"] + mit
        fg_end = self._fg_stock()
        balance = self.fg0 + self.fg_created - self.served_total - fg_end
        return {"total_cost": total, "backorder_cost": self.cost["backorder"], "holding_cost": self.cost["holding"],
                "mitigation_cost": mit, **{f"cost_{k}": self.cost[k] for k in LEVERS},
                "fill_rate": self.ontime / np.maximum(self.demand, 1), "ttr_days": last.astype(float),
                "backorder_unit_days": self.cost["backorder"] / self.n.bo_cost,
                "thru": self.thru, "thru_ts": self.thru_ts[self.t0:], "balance_residual": balance}


def simulate(net, dis, act, seeds, exec_delay=0):
    return Twin(net, dis, act, seeds, exec_delay).run()
