"""Phase 1D/1E: UN Comtrade HS85 calibration and geographic infrastructure.

Comtrade public preview API (no key): HS85 exports/imports to World for 2022-2024 and
bilateral HS85 exports of the top-15 exporters (2023). Geography: Natural Earth 10m ports
and populated places (OSM Overpass and Geofabrik were not reachable from the execution
environment; this substitution is recorded in the manifest).
"""
import hashlib, json, time, datetime as dt, zipfile, io
from pathlib import Path
import requests, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "data/raw"
MAN = open(ROOT / "manifests/comtrade_geo_manifest.jsonl", "w")
BASE = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"


def fetch(url, params, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        for k in range(6):
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 200:
                path.write_bytes(r.content); break
            time.sleep(3 * (k + 1))
        else:
            raise RuntimeError(url)
        time.sleep(1.2)
    b = path.read_bytes()
    MAN.write(json.dumps({"file": str(path.relative_to(ROOT)), "url": url, "params": params,
                          "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b),
                          "retrieved_utc": dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).isoformat()}) + "\n")
    return b


ref = json.loads(fetch("https://comtradeapi.un.org/files/v1/app/reference/Reporters.json", {},
                       RAW / "comtrade/ref_reporters.json"))["results"]
part = json.loads(fetch("https://comtradeapi.un.org/files/v1/app/reference/partnerAreas.json", {},
                        RAW / "comtrade/ref_partners.json"))["results"]
iso = {r["reporterCode"]: r.get("reporterCodeIsoAlpha3") for r in ref}
iso.update({p["PartnerCode"]: p.get("PartnerCodeIsoAlpha3") for p in part if p["PartnerCode"] not in iso})
rows = []
for yr in (2022, 2023, 2024):
    for fl in ("X", "M"):
        p = {"period": yr, "cmdCode": "85", "flowCode": fl, "partnerCode": 0}
        for r in json.loads(fetch(BASE, p, RAW / f"comtrade/hs85_{fl}_world_{yr}.json"))["data"]:
            rows.append({"year": yr, "flow": fl, "reporter": r["reporterCode"], "iso3": iso.get(r["reporterCode"]),
                         "value_usd": r["primaryValue"]})
w = pd.DataFrame(rows); w.to_csv(ROOT / "data/interim/comtrade_hs85_world.csv", index=False)
top = (w[(w.year == 2023) & (w.flow == "X")].dropna(subset=["iso3"]).query("iso3 != 'W00'")
       .sort_values("value_usd", ascending=False).head(15))
bil = []
for code, i3 in zip(top.reporter, top.iso3):
    p = {"reporterCode": int(code), "period": 2023, "cmdCode": "85", "flowCode": "X"}
    for r in json.loads(fetch(BASE, p, RAW / f"comtrade/hs85_X_bilateral_{i3}_2023.json"))["data"]:
        if r["partnerCode"] != 0:
            bil.append({"exporter": i3, "importer": iso.get(r["partnerCode"]), "value_usd": r["primaryValue"]})
pd.DataFrame(bil).dropna().to_csv(ROOT / "data/interim/comtrade_hs85_bilateral_2023.csv", index=False)

for name in ("ne_10m_ports", "ne_10m_populated_places_simple"):
    b = fetch(f"https://naciscdn.org/naturalearth/10m/cultural/{name}.zip", {}, RAW / f"geo/{name}.zip")
    z = zipfile.ZipFile(io.BytesIO(b)); dbf = [n for n in z.namelist() if n.endswith(".dbf")][0]
    (RAW / "geo" / f"{name}.dbf").write_bytes(z.read(dbf))
MAN.write(json.dumps({"note": "OSM Overpass (overpass-api.de) and Geofabrik unreachable from environment on "
                      "2026-10-12; Natural Earth 10m ports/populated places used instead."}) + "\n")
MAN.close()
print(top[["iso3", "value_usd"]].to_string(), len(bil))
