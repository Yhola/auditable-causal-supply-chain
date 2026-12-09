"""Phase 1A: USGS (M>=5.5) and GDACS (EQ, TC, FL, VO, WF) hazard collection.

Raw responses are written once (immutable), hashed with SHA-256 and listed in a JSONL
manifest with retrieval timestamps. Interim CSVs are derived from raw files only.
"""
import hashlib, json, sys, time, datetime as dt
from pathlib import Path
import requests, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"; INTERIM = ROOT / "data/interim"; MAN = ROOT / "manifests"
START, END = dt.date(2020, 1, 1), dt.date(2026, 8, 31)
S = requests.Session(); S.headers["User-Agent"] = "acsc-research/1.0"


def months():
    d = START
    while d <= END:
        nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield d, min(nxt - dt.timedelta(days=1), END)
        d = nxt


def get(url, params, tries=6):
    for k in range(tries):
        try:
            r = S.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code == 204:
                return b'{"features": []}'
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    raise RuntimeError(f"failed {url} {params}")


def save(path, content, source, params, man):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)
    rec = {"file": str(path.relative_to(ROOT)), "source": source, "params": params,
           "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
           "retrieved_utc": dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).isoformat()}
    man.write(json.dumps(rec) + "\n")


def usgs(man):
    rows = []
    for a, b in months():
        p = {"format": "geojson", "starttime": a.isoformat(), "endtime": (b + dt.timedelta(days=1)).isoformat(),
             "minmagnitude": 5.5, "orderby": "time-asc"}
        f = RAW / "usgs" / f"usgs_{a:%Y%m}.geojson"
        c = f.read_bytes() if f.exists() else get("https://earthquake.usgs.gov/fdsnws/event/1/query", p)
        save(f, c, "USGS FDSN", p, man)
        for ft in json.loads(c)["features"]:
            pr = ft["properties"]; lon, lat, depth = ft["geometry"]["coordinates"]
            rows.append({"source": "USGS", "source_id": ft["id"], "hazard": "EQ", "magnitude": pr["mag"],
                         "start_utc": pd.to_datetime(pr["time"], unit="ms", utc=True), "end_utc": pd.NaT,
                         "lat": lat, "lon": lon, "depth_km": depth, "place": pr.get("place"),
                         "alert": pr.get("alert"), "tsunami": pr.get("tsunami"), "sig": pr.get("sig"),
                         "url": pr.get("url"), "raw_file": f.name})
    return pd.DataFrame(rows)


def gdacs(man):
    rows = []
    for a, b in months():
        page = 1
        while True:
            p = {"fromDate": a.isoformat(), "toDate": b.isoformat(), "eventlist": "EQ;TC;FL;VO;WF",
                 "alertlevel": "green;orange;red", "pagenumber": page}
            f = RAW / "gdacs" / f"gdacs_{a:%Y%m}_p{page}.json"
            c = f.read_bytes() if f.exists() else get(
                "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH", p)
            save(f, c, "GDACS API", p, man)
            feats = json.loads(c).get("features", []) if c.strip() else []
            for ft in feats:
                pr = ft["properties"]; g = ft["geometry"]["coordinates"]
                sev = pr.get("severitydata") or {}
                rows.append({"source": "GDACS", "source_id": f'{pr["eventtype"]}{pr["eventid"]}',
                             "hazard": pr["eventtype"], "magnitude": sev.get("severity"),
                             "severity_text": sev.get("severitytext"), "alert": pr.get("alertlevel"),
                             "alertscore": pr.get("alertscore"),
                             "start_utc": pd.to_datetime(pr["fromdate"], utc=True),
                             "end_utc": pd.to_datetime(pr["todate"], utc=True),
                             "lat": g[1], "lon": g[0], "place": pr.get("name"), "country": pr.get("country"),
                             "iso3": pr.get("iso3"), "url": pr["url"]["report"], "raw_file": f.name})
            if len(feats) < 100:
                break
            page += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    INTERIM.mkdir(parents=True, exist_ok=True); MAN.mkdir(exist_ok=True)
    with open(MAN / "phase1a_manifest.jsonl", "w") as man:
        u = usgs(man).drop_duplicates("source_id")
        g = gdacs(man)
        # GDACS episodes repeat an event; keep first-seen row per event, keep latest end date
        g = g.sort_values("start_utc").groupby("source_id", as_index=False).agg(
            {**{c: "first" for c in g.columns if c not in ("source_id", "end_utc")}, "end_utc": "max"})
        g = g[(g.start_utc.dt.date >= START) & (g.start_utc.dt.date <= END)]
    u.to_csv(INTERIM / "events_usgs.csv", index=False); g.to_csv(INTERIM / "events_gdacs.csv", index=False)
    comb = pd.concat([u, g], ignore_index=True)
    comb.to_csv(INTERIM / "events_hazards_combined.csv", index=False)
    summ = {"usgs": len(u), "gdacs": len(g), "gdacs_by_type": g.hazard.value_counts().to_dict(),
            "combined": len(comb), "dup_ids": int(comb.source_id.duplicated().sum()),
            "missing_start": int(comb.start_utc.isna().sum()), "missing_lat": int(comb.lat.isna().sum())}
    (MAN / "phase1a_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))
