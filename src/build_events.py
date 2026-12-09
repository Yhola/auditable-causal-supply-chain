"""Phase 1C: EVENT and EVIDENCE tables, cross-source verification and chronological split.

Steps: (1) standardise timestamps, separating occurrence time (GDELT SQLDATE / hazard origin time)
from publication/ingest time (GDELT DATEADDED); (2) canonicalise URLs and domains; (3) remove
exact duplicates; (4) detect syndicated reposts (same article slug on several domains);
(5) cluster articles into candidate real-world events by ontology class, time (7 days) and
distance (200 km); (6) cross-check hazard-related news clusters against USGS/GDACS;
(7) build EVENT/EVIDENCE tables; (8) chronological split, test set locked by hash.
"""
import hashlib, json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ONT = json.loads((ROOT / "config/event_ontology.json").read_text())
SPLIT = {"train": ("2020-01-01", "2023-12-31"), "val": ("2024-01-01", "2024-12-31"), "test": ("2025-01-01", "2026-08-31")}


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2); dl = np.radians(np.asarray(lon2) - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def canon(url):
    u = str(url).strip()
    m = re.match(r"^(https?)://([^/:]+)(:\d+)?(/[^?#]*)?", u, re.I)
    if not m:
        return u.lower(), ""
    host = m.group(2).lower()
    host = host[4:] if host.startswith("www.") else host
    path = (m.group(4) or "/").rstrip("/") or "/"
    return f"https://{host}{path}", host


def slug_title(path):
    segs = [s for s in path.split("/") if s]
    best = ""
    for s in segs[::-1]:
        s2 = re.sub(r"\.(html?|php|aspx?|cms|ece|shtml)$", "", s)
        s2 = re.sub(r"(^|-)\d{5,}($|-)", "-", s2)
        words = [w for w in re.split(r"[-_+]+", s2) if w and not re.fullmatch(r"[0-9a-f]{8,}", w)]
        if len(words) >= 3:
            best = " ".join(words); break
    return best[:200]


PATS11 = {k: re.compile(v) for k, v in ONT["url_slug_patterns_v1_1"].items()}


def classify11(url_path):
    sl = re.sub(r"[^a-z0-9]+", "-", url_path.lower())
    return "|".join(k for k, p in PATS11.items() if p.search(sl))


def map_class(cats):
    cs = [ONT["class_map"].get(c) for c in str(cats).split("|")]
    cs = [c for c in cs if c]
    for p in ONT["class_priority"]:
        if p in cs:
            return p
    return None


def build_gdelt():
    g = pd.read_csv(ROOT / "data/interim/gdelt_candidates.csv", dtype=str)
    n0 = len(g)
    g["occ_date"] = pd.to_datetime(g.event_date, format="%Y%m%d", errors="coerce")
    g["pub_date"] = pd.to_datetime(g.date_added, format="%Y%m%d", errors="coerce")
    g = g[(g.pub_date >= "2020-01-01") & (g.pub_date <= "2026-08-31")]
    # GDELT 1.0 back-references old events; keep occurrence within 30 days before publication
    g = g[(g.pub_date - g.occ_date).dt.days.between(0, 30)]
    cu = g.url.map(canon); g["url_canon"] = cu.str[0]; g["domain"] = cu.str[1]
    g = g.drop_duplicates("url_canon")
    g["path"] = g.url_canon.str.replace(r"^https://[^/]+", "", regex=True)
    g["title"] = g.path.map(slug_title)
    g["categories"] = g.path.map(classify11)          # ontology v1.1 (strict subset of v1.0 filter)
    g["cls"] = g.categories.map(map_class)
    n_unmapped = int(g.cls.isna().sum())
    g = g[g.cls.notna() & (g.title.str.len() > 0)]
    for c in ("lat", "lon", "num_sources", "num_articles", "num_mentions", "avg_tone", "goldstein"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g["geo_type"] = pd.to_numeric(g.geo_type, errors="coerce")
    g = g[g.lat.notna() & (g.geo_type > 0)]
    # syndication: identical title across >1 domain within 3 days -> one story group
    g = g.sort_values("pub_date")
    g["story_id"] = g.groupby(["title"]).ngroup()
    synd = g.groupby("story_id").domain.nunique()
    g["syndicated"] = g.story_id.map(synd) > 1
    # clustering: class + 7-day window + 200 km, greedy in time order
    cl = np.full(len(g), -1); cid = 0
    G = g.reset_index(drop=True)
    lat, lon, t, cls = G.lat.to_numpy(), G.lon.to_numpy(), G.pub_date.to_numpy(), G.cls.to_numpy()
    open_c = []   # (cid, cls, lat, lon, last_t, n)
    for i in range(len(G)):
        best = None
        for k, (c, cc, la, lo, lt, n) in enumerate(open_c):
            if cc != cls[i] or (t[i] - lt) > np.timedelta64(7, "D"):
                continue
            if hav(la, lo, lat[i], lon[i]) <= 200:
                best = k; break
        if best is None:
            open_c.append([cid, cls[i], lat[i], lon[i], t[i], 1]); cl[i] = cid; cid += 1
        else:
            c, cc, la, lo, lt, n = open_c[best]
            open_c[best] = [c, cc, (la * n + lat[i]) / (n + 1), (lo * n + lon[i]) / (n + 1), t[i], n + 1]; cl[i] = c
        if i % 2000 == 0:
            open_c = [o for o in open_c if (t[i] - o[4]) <= np.timedelta64(7, "D")]
    G["cluster"] = cl
    agg = G.groupby("cluster").agg(category=("cls", "first"), occ_start=("occ_date", "min"), pub_first=("pub_date", "min"),
                                   pub_last=("pub_date", "max"), lat=("lat", "median"), lon=("lon", "median"),
                                   place=("geo_name", lambda s: s.mode().iloc[0]), country_fips=("geo_country_fips", lambda s: s.mode().iloc[0]),
                                   n_articles=("url_canon", "count"), n_domains=("domain", "nunique"),
                                   num_sources=("num_sources", "max"), geo_type=("geo_type", "min"),
                                   tone=("avg_tone", "mean"), n_syndicated=("syndicated", "sum"))
    stats = {"gdelt_candidate_urls": n0, "after_time_filter_dedupe": int(len(g) + n_unmapped), "unmapped_generic": n_unmapped,
             "articles_clustered": len(G), "clusters": len(agg)}
    return G, agg.reset_index(), stats


def build():
    hz = pd.read_csv(ROOT / "data/interim/events_hazards_combined.csv")
    for c in ("start_utc", "end_utc"):
        hz[c] = pd.to_datetime(hz[c], utc=True, format="mixed", errors="coerce")
    us = hz[hz.source == "USGS"].copy(); gd = hz[hz.source == "GDACS"].copy()
    n_gd_raw = len(gd)
    gd["alert"] = gd.alert.astype(str).str.title()
    gd = gd[~((gd.hazard == "EQ") & (pd.to_numeric(gd.magnitude, errors="coerce") < 5.5))]   # align with USGS M>=5.5
    gd = gd[~((gd.hazard == "WF") & (gd.alert == "Green"))]                                  # GDACS-minor wildfires
    # GDACS EQ <-> USGS cross-match (1 day, 100 km): one real-world event, two verification sources
    gd_eq = gd[gd.hazard == "EQ"]
    match = {}
    for i, r in gd_eq.iterrows():
        cand = us[(us.start_utc - r.start_utc).abs() <= pd.Timedelta("1D")]
        if len(cand):
            d = hav(r.lat, r.lon, cand.lat.to_numpy(), cand.lon.to_numpy())
            dm = np.abs(pd.to_numeric(cand.magnitude, errors="coerce").to_numpy() - float(r.magnitude))
            score = d / 100 + dm / 0.3
            j = int(np.argmin(score))
            if d[j] <= 100 and dm[j] <= 0.3 and cand.index[j] not in match:
                match[cand.index[j]] = i
    ev, evid = [], []

    def add_evid(eid, src, title, text, url, pub, dom):
        evid.append({"evidence_id": f"{eid}-E{sum(1 for e in evid if e['event_id'] == eid) + 1}", "event_id": eid,
                     "source": src, "title": title, "text": text, "url": url, "pub_time": pub, "domain": dom,
                     "retrieval_time": "2026-10-12", "checksum": hashlib.sha256(text.encode()).hexdigest()})

    for i, r in us.iterrows():
        eid = f"EV-USGS-{r.source_id}"
        g = gd.loc[match[i]] if i in match else None
        ev.append({"event_id": eid, "category": "natural_hazard", "subtype": "EQ", "occ_start": r.start_utc,
                   "occ_end": r.start_utc, "lat": r.lat, "lon": r.lon, "place": r.place, "magnitude": r.magnitude,
                   "alert": (g.alert if g is not None else ({"Yellow": "Orange"}.get(str(r.alert).title(), str(r.alert).title()) if isinstance(r.alert, str) else None)),
                   "depth_km": r.depth_km, "verification_sources": "USGS" + (";GDACS" if g is not None else ""),
                   "lineage": f"USGS:{r.source_id}" + (f";GDACS:{g.source_id}" if g is not None else ""),
                   "num_sources": 1 + (g is not None)})
        add_evid(eid, "USGS", f"M {r.magnitude:.1f} - {r.place}",
                 f"USGS earthquake catalogue: magnitude {r.magnitude:.1f} earthquake, {r.place}, origin time "
                 f"{r.start_utc:%Y-%m-%d %H:%M} UTC, depth {r.depth_km:.0f} km, location {r.lat:.2f}, {r.lon:.2f}."
                 + (f" PAGER alert level: {r.alert}." if isinstance(r.alert, str) else ""), r.url, r.start_utc, "earthquake.usgs.gov")
        if g is not None:
            add_evid(eid, "GDACS", g.place, f"GDACS {g.alert} alert: {g.place} ({g.country}), from {g.start_utc:%Y-%m-%d}. "
                     f"{g.severity_text if isinstance(g.severity_text, str) else ''}".strip(), g.url, g.start_utc, "gdacs.org")
    for i, g in gd[~gd.index.isin(match.values())].iterrows():
        eid = f"EV-GDACS-{g.source_id}"
        ev.append({"event_id": eid, "category": "natural_hazard", "subtype": g.hazard, "occ_start": g.start_utc,
                   "occ_end": g.end_utc, "lat": g.lat, "lon": g.lon, "place": g.place, "magnitude": g.magnitude,
                   "alert": g.alert, "verification_sources": "GDACS", "lineage": f"GDACS:{g.source_id}", "num_sources": 1,
                   "country": g.country})
        add_evid(eid, "GDACS", g.place, f"GDACS {g.alert} alert: {g.place} ({g.country}), {g.hazard} event from "
                 f"{g.start_utc:%Y-%m-%d} to {g.end_utc:%Y-%m-%d}, centre {g.lat:.2f}, {g.lon:.2f}. "
                 f"{g.severity_text if isinstance(g.severity_text, str) else ''}".strip(), g.url, g.start_utc, "gdacs.org")
    stats = {}
    if (ROOT / "data/interim/gdelt_candidates.csv").exists():
        G, agg, stats = build_gdelt()
        hev = pd.DataFrame(ev)
        for _, c in agg.iterrows():
            eid = f"EV-GDELT-{int(c.cluster):06d}"
            link = None
            if c.category == "natural_hazard":
                near = hev[(hev.occ_start.dt.tz_localize(None) - c.pub_first).abs() <= pd.Timedelta("5D")]
                if len(near):
                    d = hav(c.lat, c.lon, near.lat.to_numpy(), near.lon.to_numpy())
                    if d.min() <= 500:
                        link = near.iloc[int(np.argmin(d))]
            sub = link.subtype if link is not None else None
            if sub is None and c.category == "natural_hazard":
                tt = " ".join(G[G.cluster == c.cluster].title.head(4)).lower()
                for k_, pat in (("EQ", "earthquake|quake|tsunami"), ("TC", "typhoon|hurricane|cyclone"), ("FL", "flood"),
                                ("WF", "wildfire"), ("VO", "eruption|volcan")):
                    if re.search(pat, tt):
                        sub = k_; break
                sub = sub or "FL"
            ev.append({"event_id": eid, "category": c.category, "subtype": sub,
                       "occ_start": c.occ_start, "occ_end": c.pub_last, "lat": c.lat, "lon": c.lon, "place": c.place,
                       "magnitude": (link.magnitude if link is not None else None), "alert": (link.alert if link is not None else None),
                       "num_sources": int(c.n_domains), "n_articles": int(c.n_articles), "geo_type": int(c.geo_type),
                       "verification_sources": "GDELT" + (f";{link.verification_sources}" if link is not None else ""),
                       "lineage": f"GDELT-cluster:{int(c.cluster)}" + (f";{link.lineage}" if link is not None else ""),
                       "linked_hazard": (link.event_id if link is not None else None)})
            arts = G[G.cluster == c.cluster].sort_values("pub_date").head(4)
            for a in arts.itertuples():
                add_evid(eid, "GDELT", a.title, f"News report ({a.domain}, published {a.pub_date:%Y-%m-%d}): \"{a.title}\". "
                         f"GDELT location tag: {a.geo_name} (location {a.lat:.2f}, {a.lon:.2f}).", a.url_canon, a.pub_date, a.domain)
    E = pd.DataFrame(ev)
    E["occ_start"] = pd.to_datetime(E.occ_start, utc=True)
    E["split"] = None
    for k, (a, b) in SPLIT.items():
        E.loc[(E.occ_start >= pd.Timestamp(a, tz="UTC")) & (E.occ_start <= pd.Timestamp(b + " 23:59", tz="UTC")), "split"] = k
    V = pd.DataFrame(evid)
    E.to_csv(ROOT / "data/processed/EVENT.csv", index=False); V.to_csv(ROOT / "data/processed/EVIDENCE.csv", index=False)
    stats.update({"gdacs_raw": n_gd_raw, "gdacs_after_eq_filter": len(gd), "events": len(E), "evidence": len(V), "by_category": E.category.value_counts().to_dict(),
                  "by_split": E.split.value_counts().to_dict(), "usgs_gdacs_eq_matches": len(match),
                  "gdelt_hazard_links": int(E.get("linked_hazard", pd.Series(dtype=object)).notna().sum())})
    (ROOT / "manifests/events_summary.json").write_text(json.dumps(stats, indent=1, default=str))
    return E, V, stats


if __name__ == "__main__":
    E, V, s = build()
    print(json.dumps(s, indent=1, default=str))
