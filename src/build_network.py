"""Phase 2: 250-node semi-synthetic multi-tier electronics (HS85) network.

Public calibration only: supplier/plant countries sampled in proportion to 2023 HS85 export
value (UN Comtrade), market countries in proportion to 2023 HS85 import value, locations from
Natural Earth populated places, ports from Natural Earth 10m ports. Relationships, capacities,
inventories and costs are synthetic. This is NOT a company network.
"""
import io, json, math, zipfile, sys
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx, shapefile

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config/network.json").read_text())
EXCL = {"HKG", "W00", None}   # Hong Kong is an entrepot (re-export) hub, not a production base
FIX = {"S19": "TWN"}
SANCTION = {"PRK", "CUB", "IRN", "SYR", "RUS", "BLR", "VEN"}  # excluded as node locations           # Comtrade 'Other Asia, nes' = Taiwan


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2); dl = np.radians(lon2 - lon1); dp = p2 - p1
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def read_shp(name):
    z = zipfile.ZipFile(ROOT / f"data/raw/geo/{name}.zip"); b = name
    r = shapefile.Reader(shp=io.BytesIO(z.read(b + ".shp")), dbf=io.BytesIO(z.read(b + ".dbf")), encoding="utf-8",
                         encodingErrors="replace")
    f = [x[0] for x in r.fields[1:]]
    rows = []
    for sr in r.iterShapeRecords():
        d = dict(zip(f, sr.record)); d["lon"], d["lat"] = sr.shape.points[0]; rows.append(d)
    return pd.DataFrame(rows)


def build(n_scale=1.0, seed=None):
    seed = CFG["seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    w = pd.read_csv(ROOT / "data/interim/comtrade_hs85_world.csv")
    w["iso3"] = w.iso3.replace(FIX)
    w = w[(w.year == 2023) & (~w.iso3.isin(EXCL)) & w.iso3.notna()]
    exp = w[w.flow == "X"].set_index("iso3").value_usd.sort_values(ascending=False).head(CFG["n_supplier_countries"])
    imp = w[w.flow == "M"].set_index("iso3").value_usd.sort_values(ascending=False).head(CFG["n_market_countries"])
    cities = read_shp("ne_10m_populated_places_simple")
    cities = cities[(cities.pop_max > 150000) & (~cities.adm0_a3.isin(SANCTION))].copy()
    ports = read_shp("ne_10m_ports"); ports = ports[ports.name.isin(CFG["major_ports"])].copy()
    ports = ports.drop_duplicates(subset=["name", "lat"])
    ports = ports[~((ports.name == "Manzanillo") & (ports.lon > -90))]   # drop Manzanillo (Cuba/Panama)
    cl = cities[["lat", "lon", "adm0_a3"]].to_numpy()
    ports["iso3"] = [cities.adm0_a3.iloc[int(np.argmin(hav(p.lat, p.lon, cl[:, 0].astype(float), cl[:, 1].astype(float))))]
                     for p in ports.itertuples()]
    cnt = {k: max(1, int(round(v * n_scale))) for k, v in CFG["counts"].items()}

    def sample_cities(weights, n, used):
        ctry = rng.choice(weights.index, size=n, p=(weights / weights.sum()).to_numpy())
        out = []
        for c in ctry:
            cc = cities[(cities.adm0_a3 == c) & (~cities.index.isin(used))].sort_values("pop_max", ascending=False).head(12)
            if cc.empty:
                cc = cities[cities.adm0_a3 == c].head(12)
            pick = cc.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
            used.add(pick.name); out.append(pick)
        return out

    nodes, used = [], set()

    def add(tier, rows):
        for i, r in enumerate(rows):
            nodes.append({"node_id": f"{tier}_{i:03d}", "type": tier, "name": r["name"], "iso3": r["adm0_a3"] if "adm0_a3" in r else r["iso3"],
                          "lat": float(r["lat"]), "lon": float(r["lon"])})

    for t in ("T3", "T2", "T1", "PLANT"):
        add(t, sample_cities(exp, cnt[t], used))
    plants = [n for n in nodes if n["type"] == "PLANT"]
    from sklearn.cluster import KMeans
    from scipy.optimize import linear_sum_assignment
    pl = ports.copy(); PL = pl[["lat", "lon"]].to_numpy()

    def nearest_ports(lat, lon, exclude):
        d = hav(lat, lon, PL[:, 0], PL[:, 1])
        return [pl.index[j] for j in np.argsort(d) if pl.index[j] not in exclude]

    # export ports: nearest major port of each plant; remaining slots = next-nearest ports (diversion capacity)
    chosen = []
    for p in plants:
        q = nearest_ports(p["lat"], p["lon"], [])[0]
        if q not in chosen:
            chosen.append(q)
    k = 0
    while len(chosen) < cnt["PORT_EXP"]:
        p = plants[k % len(plants)]; k += 1
        q = nearest_ports(p["lat"], p["lon"], chosen)[0]
        chosen.append(q)
    add("PORT_EXP", [ports.loc[i] for i in chosen[:cnt["PORT_EXP"]]])
    mk = sample_cities(imp, cnt["MARKET"], used)
    M = np.array([[float(m["lat"]), float(m["lon"])] for m in mk])
    # DCs: demand-region centres (k-means over market cities), sited at the largest city near each centre
    km = KMeans(cnt["DC"], n_init=10, random_state=seed).fit(M)
    big = cities[cities.adm0_a3.isin(imp.index)].sort_values("pop_max", ascending=False)
    dcs = []
    for c in km.cluster_centers_:
        d = hav(c[0], c[1], big.lat.to_numpy(), big.lon.to_numpy())
        cand = big[(d < 300) & (~big.index.isin(used))]
        pick = cand.iloc[0] if len(cand) else big[~big.index.isin(used)].iloc[int(np.argmin(d[~big.index.isin(used)]))]
        used.add(pick.name); dcs.append(pick)
    # import ports: k-means over DC sites (k = number of import ports), nearest major port to each centre
    D2 = np.array([[float(x["lat"]), float(x["lon"])] for x in dcs])
    km2 = KMeans(cnt["PORT_IMP"], n_init=10, random_state=seed).fit(D2)
    imp_ports = []
    for c in km2.cluster_centers_:
        imp_ports.append(nearest_ports(c[0], c[1], chosen + imp_ports)[0])
    add("PORT_IMP", [ports.loc[i] for i in imp_ports])
    # warehouses: one per DC by optimal assignment to cities near the DC's import port
    IP = ports.loc[imp_ports][["lat", "lon"]].to_numpy()
    dc_port = [int(np.argmin(hav(x[0], x[1], IP[:, 0], IP[:, 1]))) for x in D2]
    whs = []
    for j, x in enumerate(dcs):
        pp = IP[dc_port[j]]
        d = hav(pp[0], pp[1], big.lat.to_numpy(), big.lon.to_numpy())
        cand = big[(~big.index.isin(used))].assign(d=d[~big.index.isin(used)]).sort_values("d")
        pick = cand.iloc[0]; used.add(pick.name); whs.append(pick)
    add("WH", whs)
    add("DC", dcs)
    add("MARKET", mk)
    N = pd.DataFrame(nodes).set_index("node_id")
    N["idx"] = np.arange(len(N))
    return N, rng


def edges(N, rng):
    C = CFG; E = []
    by = {t: N[N.type == t] for t in N.type.unique()}

    def dist(a, b):
        return float(hav(N.loc[a].lat, N.loc[a].lon, N.loc[b].lat, N.loc[b].lon))

    def lead(a, b, mode):
        d = dist(a, b)
        if mode == "sea":
            return int(math.ceil(C["sea_detour_factor"] * d / C["sea_km_per_day"])) + C["port_handling_days"]
        cross = N.loc[a].iso3 != N.loc[b].iso3
        if cross and d > 1500:   # long cross-border upstream links move by sea/air consolidation
            return int(math.ceil(d / C["sea_km_per_day"])) + 4
        return 1 + int(math.ceil(d / C["road_km_per_day"])) + (2 if cross else 0)

    def pick(cands, target, k, prox):
        d = np.array([dist(target, c) for c in cands])
        w = np.exp(-d / prox); w /= w.sum()
        return list(rng.choice(cands, size=k, replace=False, p=w))

    # Plant <- 4 T1 (each T1 serves one plant), T1 <- 2 T2 slots, T2 <- 2 T3 slots
    t1 = list(by["T1"].index); rng.shuffle(t1)
    per = C["t1_per_plant"]
    for i, p in enumerate(by["PLANT"].index):
        for s, t in enumerate(t1[i * per:(i + 1) * per]):
            E.append((t, p, s, "supply"))
    for t in by["T1"].index:
        for s, u in enumerate(pick(list(by["T2"].index), t, C["inputs_per_supplier"], C["prox_km"])):
            E.append((u, t, s, "supply"))
    for t in by["T2"].index:
        for s, u in enumerate(pick(list(by["T3"].index), t, C["inputs_per_supplier"], C["prox_km"])):
            E.append((u, t, s, "supply"))
    # repair: every T2/T3 supplier must serve at least one customer
    for tier, cust in (("T2", "T1"), ("T3", "T2")):
        for u in by[tier].index:
            if any(e[0] == u for e in E):
                continue
            cnt = pd.Series([e[0] for e in E if e[0] in by[tier].index]).value_counts()
            cands = [k for k, e in enumerate(E) if e[1] in by[cust].index and cnt.get(e[0], 0) > 1]
            k = min(cands, key=lambda k: dist(u, E[k][1]))
            E[k] = (u, E[k][1], E[k][2], "supply")
    ep = list(by["PORT_EXP"].index); ip = list(by["PORT_IMP"].index)
    for p in by["PLANT"].index:
        e = min(ep, key=lambda q: dist(p, q)); E.append((p, e, 0, "road"))
    for a in ep:
        for b in ip:
            E.append((a, b, 0, "sea"))
    wh = list(by["WH"].index); dc = list(by["DC"].index)
    for w_ in wh:
        b = min(ip, key=lambda q: dist(w_, q)); E.append((b, w_, 0, "road"))
    for w_, d_ in zip(wh, dc):
        E.append((w_, d_, 0, "road"))
    for m in by["MARKET"].index:
        d_ = min(dc, key=lambda q: dist(m, q)); E.append((d_, m, 0, "road"))
    Ed = pd.DataFrame(E, columns=["src", "dst", "slot", "mode"])
    Ed["dist_km"] = [dist(a, b) for a, b in zip(Ed.src, Ed.dst)]
    Ed["lead_days"] = [lead(a, b, "sea" if m == "sea" else "road") for a, b, m in zip(Ed.src, Ed.dst, Ed["mode"])]
    # ensure every WH/DC used: a WH with no DC gets the nearest DC's second link? (validated below)
    return Ed


def calibrate(N, Ed, rng):
    C = CFG
    m = N[N.type == "MARKET"].copy()
    imp = pd.read_csv(ROOT / "data/interim/comtrade_hs85_world.csv"); imp["iso3"] = imp.iso3.replace(FIX)
    iv = imp[(imp.year == 2023) & (imp.flow == "M")].groupby("iso3").value_usd.sum()
    share = m.iso3.map(iv).fillna(iv.median()); share = share / share.groupby(m.iso3).transform("count")
    m["demand"] = C["total_daily_demand"] * share / share.sum()
    N["demand"] = 0.0; N.loc[m.index, "demand"] = m.demand
    # propagate demand upward through distribution
    dist_e = Ed[Ed["mode"] != "supply"]
    for t in ("DC", "WH", "PORT_IMP"):
        for n in N[N.type == t].index:
            kids = dist_e[dist_e.src == n].dst
            N.loc[n, "demand"] = N.loc[kids, "demand"].sum()
    D = N[N.type == "MARKET"].demand.sum()
    cw = rng.uniform(0.7, 1.3, (N.type == "PLANT").sum()); cw /= cw.sum()
    N.loc[N.type == "PLANT", "demand"] = D * cw
    for n in N[N.type == "PORT_EXP"].index:
        N.loc[n, "demand"] = N.loc[Ed[(Ed.dst == n)].src, "demand"].sum()
    sup = Ed[Ed["mode"] == "supply"]
    for t in ("T1", "T2", "T3"):
        for n in N[N.type == t].index:
            N.loc[n, "demand"] = N.loc[sup[sup.src == n].dst, "demand"].sum()
    N["spare"] = rng.uniform(*C["spare_range"], len(N))
    N["capacity"] = N.demand * (1 + N.spare)
    for t in ("PORT_EXP", "PORT_IMP", "WH", "DC"):   # idle hubs keep throughput capacity (diversion targets)
        k = N.type == t; base = N.loc[k & (N.demand > 0), "demand"].median()
        N.loc[k, "capacity"] = np.maximum(N.loc[k, "demand"], 0.5 * base) * (1 + N.loc[k, "spare"]) + 0.5 * base * (N.loc[k, "demand"] > 0)
    N["cover_days"] = 0.0
    for t, rg in C["cover_days"].items():
        k = N.type == t; N.loc[k, "cover_days"] = rng.uniform(*rg, k.sum())
    N["recovery_days"] = rng.uniform(*C["recovery_days"], len(N)).round()
    # edge planned rates
    Ed["rate"] = 0.0
    for i, e in Ed.iterrows():
        if e["mode"] == "supply" or e["mode"] == "road" and N.loc[e.src].type == "PLANT":
            Ed.loc[i, "rate"] = N.loc[e.dst].demand if e["mode"] == "supply" else N.loc[e.src].demand
        elif e["mode"] == "sea":
            Ed.loc[i, "rate"] = 0.0
        else:
            Ed.loc[i, "rate"] = N.loc[e.dst].demand
    # regional sourcing: min-distance transportation LP from export ports to import ports
    from scipy.optimize import linprog
    pe = N[N.type == "PORT_EXP"].index; pi = N[N.type == "PORT_IMP"].index
    sup_v = N.loc[pe, "demand"].to_numpy(); dem_v = N.loc[pi, "demand"].to_numpy()
    sea = Ed[Ed["mode"] == "sea"].set_index(["src", "dst"])
    cost = np.array([[sea.loc[(a, b), "dist_km"] for b in pi] for a in pe]).ravel()
    A_eq, b_eq = [], []
    for k in range(len(pe)):
        row = np.zeros(len(pe) * len(pi)); row[k * len(pi):(k + 1) * len(pi)] = 1; A_eq.append(row); b_eq.append(sup_v[k])
    for j in range(len(pi)):
        row = np.zeros(len(pe) * len(pi)); row[j::len(pi)] = 1; A_eq.append(row); b_eq.append(dem_v[j])
    # each lane carries at most 60% of an import port's demand: forces dual sourcing of every region
    ub = np.tile(0.6 * dem_v, len(pe))
    lp = linprog(cost, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=list(zip(np.zeros_like(ub), ub)), method="highs")
    assert lp.status == 0, lp.message
    x = lp.x.reshape(len(pe), len(pi))
    for k, a in enumerate(pe):
        for j, b in enumerate(pi):
            Ed.loc[(Ed.src == a) & (Ed.dst == b), "rate"] = x[k, j]
    # alternate qualified suppliers (different country, same tier) for a share of supply edges
    Ed["alt_src"] = None
    for i, e in Ed[Ed["mode"] == "supply"].iterrows():
        if rng.random() < C["alt_prob"]:
            tier = N.loc[e.src].type
            c = N[(N.type == tier) & (N.iso3 != N.loc[e.src].iso3)].index
            Ed.loc[i, "alt_src"] = rng.choice(c)
    # alternate ports (diversion): nearest other port of same type
    N["alt_port"] = None
    for t in ("PORT_EXP", "PORT_IMP"):
        P = N[N.type == t]
        for n in P.index:
            d = hav(N.loc[n].lat, N.loc[n].lon, P.lat.to_numpy(), P.lon.to_numpy()); d[P.index.get_loc(n)] = 1e9
            N.loc[n, "alt_port"] = P.index[int(np.argmin(d))]
    G = nx.DiGraph()
    for n, r in N.iterrows():
        G.add_node(n, **{k: r[k] for k in ("type", "iso3", "lat", "lon")})
    for e in Ed.itertuples():
        G.add_edge(e.src, e.dst, mode=e.mode, lead=e.lead_days, rate=e.rate)
    bc = nx.betweenness_centrality(G, normalized=True)
    N["betweenness"] = N.index.map(bc)
    N["flow_share"] = N.demand / D
    return N, Ed, G


def validate(N, Ed, G):
    rep = {"nodes": len(N), "edges": len(Ed), "by_type": N.type.value_counts().to_dict(),
           "weakly_connected": nx.is_weakly_connected(G), "orphans": [n for n in G if G.degree(n) == 0],
           "acyclic": nx.is_directed_acyclic_graph(G)}
    mk = N[N.type == "MARKET"].index; src = N[N.type == "T3"].index
    rep["t3_reaching_market"] = int(sum(any(nx.has_path(G, s, m) for m in mk[:5]) for s in src))
    order = ["T3", "T2", "T1", "PLANT", "PORT_EXP", "PORT_IMP", "WH", "DC", "MARKET"]
    rk = {t: i for i, t in enumerate(order)}
    rep["tier_order_ok"] = bool(all(rk[N.loc[a].type] < rk[N.loc[b].type] for a, b in G.edges))
    rep["unused_supply_nodes"] = [n for n in N[N.type.isin(["T3", "T2", "T1"])].index if G.out_degree(n) == 0]
    rep["empty_wh_dc"] = [n for n in N[N.type.isin(["WH", "DC"])].index if G.out_degree(n) == 0]
    rep["demand_total"] = float(N[N.type == "MARKET"].demand.sum())
    rep["plant_total"] = float(N[N.type == "PLANT"].demand.sum())
    rep["alt_edges"] = int(Ed.alt_src.notna().sum())
    rep["countries_supply"] = N[N.type.isin(["T3", "T2", "T1", "PLANT"])].iso3.value_counts().to_dict()
    rep["countries_market"] = N[N.type == "MARKET"].iso3.value_counts().to_dict()
    rep["lead_days_by_mode"] = Ed.groupby("mode").lead_days.describe()[["min", "mean", "max"]].round(1).to_dict("index")
    return rep


def make(tag="ref", n_scale=1.0, seed=None):
    N, rng = build(n_scale, seed)
    Ed = edges(N, rng)
    # drop WH/DC without customers is not allowed: reassign so every WH and DC is used
    for t, child in (("DC", "MARKET"), ("WH", "DC")):
        for n in N[N.type == t].index:
            if not ((Ed.src == n) & (Ed["mode"] == "road")).any():
                # take the farthest child of the busiest node of the same type and reassign
                cnt = Ed[Ed.src.isin(N[N.type == t].index) & (Ed.dst.map(N.type) == child)].src.value_counts()
                donor = cnt.index[0]
                kids = Ed[(Ed.src == donor) & (Ed.dst.map(N.type) == child)]
                k = kids.index[np.argmin([hav(N.loc[n].lat, N.loc[n].lon, N.loc[d].lat, N.loc[d].lon) for d in kids.dst])]
                Ed.loc[k, "src"] = n
                Ed.loc[k, "dist_km"] = float(hav(N.loc[n].lat, N.loc[n].lon, N.loc[Ed.loc[k, "dst"]].lat, N.loc[Ed.loc[k, "dst"]].lon))
                Ed.loc[k, "lead_days"] = 1 + int(math.ceil(Ed.loc[k, "dist_km"] / CFG["road_km_per_day"]))
    # import port with no WH: give it the nearest WH's link
    for n in N[N.type == "PORT_IMP"].index:
        if not ((Ed.src == n) & (Ed["mode"] == "road")).any():
            whs = Ed[(Ed["mode"] == "road") & (Ed.dst.map(N.type) == "WH")]
            k = whs.index[np.argmin([hav(N.loc[n].lat, N.loc[n].lon, N.loc[d].lat, N.loc[d].lon) for d in whs.dst])]
            # only reassign if donor port keeps another WH
            donor = Ed.loc[k, "src"]
            if (whs.src == donor).sum() > 1:
                Ed.loc[k, "src"] = n
                Ed.loc[k, "dist_km"] = float(hav(N.loc[n].lat, N.loc[n].lon, N.loc[Ed.loc[k, "dst"]].lat, N.loc[Ed.loc[k, "dst"]].lon))
                Ed.loc[k, "lead_days"] = 1 + int(math.ceil(Ed.loc[k, "dist_km"] / CFG["road_km_per_day"]))
    # import ports that still serve nobody receive no sea flow (rate 0) and act as diversion capacity only
    N, Ed, G = calibrate(N, Ed, rng)
    rep = validate(N, Ed, G)
    out = ROOT / "data/processed" / f"network_{tag}"; out.mkdir(parents=True, exist_ok=True)
    N.to_csv(out / "nodes.csv"); Ed.to_csv(out / "edges.csv", index=False)
    (out / "validation.json").write_text(json.dumps(rep, indent=1, default=str))
    return N, Ed, G, rep


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "ref"; sc = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    N, Ed, G, rep = make(tag, sc)
    print(json.dumps(rep, indent=1, default=str))
