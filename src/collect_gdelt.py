"""Phase 1B: GDELT 1.0 daily event exports (2020-01-01..2026-08-31), free HTTPS files.

Replaces the BigQuery GKG design (cost) and the DOC API (HTTP 429). Each daily zip is
downloaded, verified against GDELT's published MD5 list, SHA-256 hashed into the manifest,
filtered in memory with a controlled URL-slug ontology, then discarded (only the hash and the
filtered rows are retained). One row per source URL is kept (first event with ActionGeo).
"""
import hashlib, io, json, re, sys, zipfile, datetime as dt
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import requests, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/gdelt_filtered"; OUT.mkdir(parents=True, exist_ok=True)
ONT = json.loads((ROOT / "config/event_ontology.json").read_text())
PATS = {k: re.compile(v) for k, v in ONT["url_slug_patterns"].items()}
COLS = {0: "gdelt_event_id", 1: "event_date", 26: "cameo_code", 28: "cameo_root", 30: "goldstein",
        31: "num_mentions", 32: "num_sources", 33: "num_articles", 34: "avg_tone", 49: "geo_type",
        50: "geo_name", 51: "geo_country_fips", 53: "lat", 54: "lon", 56: "date_added", 57: "url"}


def slug(url):
    u = url.lower().split("?")[0]
    u = re.sub(r"^https?://[^/]+", "", u)
    return re.sub(r"[^a-z0-9]+", "-", u)


def classify(s):
    hits = [k for k, p in PATS.items() if p.search(s)]
    return hits


def day(d, md5):
    name = f"{d:%Y%m%d}.export.CSV.zip"; part = OUT / f"{d:%Y%m%d}.csv"
    if part.exists() and (OUT / f"{d:%Y%m%d}.meta.json").exists():
        return json.loads((OUT / f"{d:%Y%m%d}.meta.json").read_text())
    for k in range(5):
        try:
            r = requests.get(f"https://data.gdeltproject.org/events/{name}", timeout=120)
            if r.status_code == 200:
                break
        except requests.RequestException:
            pass
    else:
        return {"file": name, "status": "download_failed"}
    b = r.content
    meta = {"file": name, "sha256": hashlib.sha256(b).hexdigest(), "md5": hashlib.md5(b).hexdigest(),
            "md5_published": md5.get(name), "bytes": len(b),
            "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    meta["md5_ok"] = meta["md5"] == meta["md5_published"]
    rows, seen, n = [], set(), 0
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        for line in io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8", errors="replace"):
            n += 1
            f = line.rstrip("\n").split("\t")
            if len(f) < 58:
                continue
            url = f[57]
            if url in seen:
                continue
            cats = classify(slug(url))
            if not cats:
                continue
            seen.add(url)
            rec = {v: f[k] for k, v in COLS.items()}; rec["categories"] = "|".join(cats)
            rows.append(rec)
    pd.DataFrame(rows, columns=list(COLS.values()) + ["categories"]).to_csv(part, index=False)
    meta.update({"rows_total": n, "rows_kept": len(rows), "status": "ok"})
    (OUT / f"{d:%Y%m%d}.meta.json").write_text(json.dumps(meta))
    return meta


if __name__ == "__main__":
    md5 = {}
    for ln in requests.get("https://data.gdeltproject.org/events/md5sums", timeout=60).text.splitlines():
        p = ln.split()
        if len(p) == 2:
            md5[p[1]] = p[0]
    a, b = dt.date(2020, 1, 1), dt.date(2026, 8, 31)
    days = [a + dt.timedelta(i) for i in range((b - a).days + 1)]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex:
        metas = list(ex.map(partial(day, md5=md5), days, chunksize=4))
    with open(ROOT / "manifests/gdelt_manifest.jsonl", "w") as fh:
        for m in metas:
            fh.write(json.dumps(m) + "\n")
    parts = [pd.read_csv(p, dtype=str) for p in sorted(OUT.glob("*.csv"))]
    allr = pd.concat(parts, ignore_index=True).drop_duplicates("url")
    allr.to_csv(ROOT / "data/interim/gdelt_candidates.csv", index=False)
    print(json.dumps({"days": len(days), "ok": sum(m.get("status") == "ok" for m in metas),
                      "md5_ok": sum(bool(m.get("md5_ok")) for m in metas),
                      "rows_scanned": sum(m.get("rows_total", 0) for m in metas),
                      "candidates": len(allr),
                      "by_cat": allr.categories.str.split("|").explode().value_counts().to_dict()}, indent=1))
