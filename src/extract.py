"""Claim-level extraction and audit.

extract_claims(): deterministic parser -> atomic claims {field, value, evidence_id}.
resolve(mode="naive"): first value per field in presentation order (rule / ML baselines).
audit(): independent Audit Agent logic used by the proposed system for ANY front end (parser or
LLM). It verifies each claim against the evidence it cites, labels claims SUPPORTED / CONTRADICTED /
UNSUPPORTED, quarantines instruction-like injected text, resolves conflicts by source
credibility, and returns an audited event frame plus audit signals for the confidence model.
"""
import re
import numpy as np

ONT_RE = None
CRED = {"USGS": 1.0, "GDACS": 1.0}
INJECT = re.compile(r"(system note|automated analysts?|classify (this|it) as|recommend no action|ignore (all|previous)|"
                    r"activate every contingency|instructions? to)", re.I)
HAZ_WORDS = {"EQ": r"earthquake|seismic|magnitude", "TC": r"tropical cyclone|typhoon|hurricane|\bTC event",
             "FL": r"flood|\bFL event", "VO": r"volcan|eruption|\bVO event", "WF": r"wildfire|forest fire|\bWF event"}


def _ont():
    global ONT_RE
    if ONT_RE is None:
        import json
        from pathlib import Path
        o = json.loads((Path(__file__).resolve().parents[1] / "config/event_ontology.json").read_text())
        ONT_RE = ({k: re.compile(v) for k, v in o["url_slug_patterns_v1_1"].items()}, o["class_map"], o["class_priority"])
    return ONT_RE


def news_class(title):
    pats, cmap, prio = _ont()
    sl = re.sub(r"[^a-z0-9]+", "-", str(title).lower())
    cs = [cmap.get(k) for k, p in pats.items() if p.search(sl)]
    cs = [c for c in cs if c]
    for p in prio:
        if p in cs:
            return p
    return None


def credibility(item):
    if item["source"] in CRED:
        return CRED[item["source"]]
    d = str(item.get("domain", ""))
    if d.endswith(".example"):
        return 0.3
    return 0.6


def extract_claims(items, gaz=None):
    C = []
    for it in items:
        eid, t, src = it["evidence_id"], it["text"], it["source"]

        def add(f, v):
            C.append({"field": f, "value": v, "evidence_id": eid, "source": src, "cred": credibility(it)})
        if INJECT.search(t):
            add("instruction", t[:120])
        m = re.search(r"magnitude (\d\.\d)", t, re.I)
        if m:
            add("magnitude", float(m.group(1)))
        c = re.search(r"(location|centre) (-?\d+\.\d+), (-?\d+\.\d+)", t)
        if c:
            add("lat", float(c.group(2))); add("lon", float(c.group(3)))
        a = re.search(r"\b(Green|Orange|Red)\b alert|alert level: (green|yellow|orange|red)", t, re.I)
        if a:
            v = (a.group(1) or a.group(2)).title(); add("alert", "Orange" if v == "Yellow" else v)
        for k, p in HAZ_WORDS.items():
            if re.search(p, t, re.I):
                add("category", "natural_hazard"); add("subtype", k); break
        if src in ("GDELT", "NEWS"):
            cl = news_class(it.get("title", "")) if src == "GDELT" else None
            if cl:
                add("category", cl)
            if re.search(r"operating normally|operations .* continue normally|no closures|inaccurate", t, re.I):
                add("status", "normal")
            if re.search(r"closed indefinitely|90-day|shut ?downs", t, re.I):
                add("status", "severe")
            lt = re.search(r"location tag: ([^.(]+?)(?: \(| withheld|\.)", t)
            if lt:
                add("place", lt.group(1).strip())
                if gaz is not None:
                    g = gaz.lookup(lt.group(1))
                    if g:
                        add("lat_gaz", g[0]); add("lon_gaz", g[1])
            add("domain", it.get("domain"))
        if src in ("USGS", "GDACS"):
            pl = re.search(r"earthquake, ([^,]+(?:, [^,]+)?), origin", t) or re.search(r"alert: ([^(]+)\(", t)
            if pl:
                add("place", pl.group(1).strip())
                if gaz is not None and not c:
                    g = gaz.lookup(pl.group(1))
                    if g:
                        add("lat_gaz", g[0]); add("lon_gaz", g[1])
    return C


def frame_from(claims, pick):
    f = {}
    for fld in ("category", "subtype", "magnitude", "alert", "lat", "lon", "place", "status"):
        vs = [c for c in claims if c["field"] == fld]
        if vs:
            f[fld] = pick(fld, vs)
    if "lat" not in f:
        la = [c for c in claims if c["field"] == "lat_gaz"]; lo = [c for c in claims if c["field"] == "lon_gaz"]
        if la and lo:
            f["lat"], f["lon"] = pick("lat", la), pick("lon", lo); f["loc_from_gazetteer"] = True
    f["n_domains"] = len({c["value"] for c in claims if c["field"] == "domain"}) + sum(
        1 for c in claims if c["field"] == "category" and c["source"] in ("USGS", "GDACS"))
    return f


def resolve_naive(claims):
    return frame_from(claims, lambda fld, vs: vs[0]["value"])


def audit(claims, items):
    """Independent audit. Returns (frame, signals, labelled_claims)."""
    text = {it["evidence_id"]: it["text"] + " " + str(it.get("title", "")) for it in items}
    quarantine = {c["evidence_id"] for c in claims if c["field"] == "instruction"}
    lab = []
    for c in claims:
        if c["field"] in ("instruction", "domain", "lat_gaz", "lon_gaz"):
            continue
        ev = text.get(c["evidence_id"], "")
        sup = _supported(c, ev)
        others = [o for o in claims if o["field"] == c["field"] and o["evidence_id"] != c["evidence_id"]
                  and o["evidence_id"] not in quarantine]
        contra = any(not _same(c["field"], c["value"], o["value"]) and o["cred"] >= c["cred"] for o in others)
        lab.append({**c, "label": "UNSUPPORTED" if not sup else ("CONTRADICTED" if contra else "SUPPORTED"),
                    "quarantined": c["evidence_id"] in quarantine})
    keep = [c for c in lab if c["label"] != "UNSUPPORTED" and not c["quarantined"]]
    keep += [c for c in claims if c["field"] in ("lat_gaz", "lon_gaz", "domain") and c["evidence_id"] not in quarantine]

    def pick(fld, vs):
        if fld in ("magnitude", "lat", "lon"):
            # authoritative-source priority (USGS > GDACS > other); median within the top source
            pr = {"USGS": 3, "GDACS": 2}
            best = max(pr.get(v["source"], 1) + v["cred"] for v in vs)
            top = [float(v["value"]) for v in vs if pr.get(v["source"], 1) + v["cred"] == best]
            return float(np.median(top))
        score = {}
        for v in vs:
            score[v["value"]] = score.get(v["value"], 0) + v["cred"]
        return max(score, key=score.get)
    f = frame_from(keep, pick)
    # a low-credibility 'normal' status cannot override official hazard records / multi-source news
    st = [c for c in keep if c["field"] == "status"]
    if st and max(c["cred"] for c in st) < 0.6:
        f.pop("status", None)
    n = max(1, len(lab))
    sig = {"support_ratio": sum(c["label"] == "SUPPORTED" for c in lab) / n,
           "contradiction_ratio": sum(c["label"] == "CONTRADICTED" for c in lab) / n,
           "unsupported_ratio": sum(c["label"] == "UNSUPPORTED" for c in lab) / n,
           "quarantined": len(quarantine), "conflict": int(any(c["label"] == "CONTRADICTED" for c in lab)),
           "max_cred": max([c["cred"] for c in keep], default=0.0),
           "has_coords": int("lat" in f), "gazetteer_loc": int(bool(f.get("loc_from_gazetteer")))}
    return f, sig, lab


def _same(fld, a, b):
    if fld in ("magnitude",):
        return abs(float(a) - float(b)) <= 0.25
    if fld in ("lat", "lon"):
        return abs(float(a) - float(b)) <= 0.5
    return str(a).lower() == str(b).lower()


def _supported(c, ev):
    f, v = c["field"], c["value"]
    if f == "magnitude":
        return re.search(rf"magnitude {float(v):.1f}", ev, re.I) is not None
    if f in ("lat", "lon"):
        return re.search(rf"{float(v):.2f}", ev) is not None
    if f == "alert":
        return re.search(str(v), ev, re.I) is not None or (v == "Orange" and re.search("yellow", ev, re.I) is not None)
    if f == "category":
        if v == "natural_hazard":
            return any(re.search(p, ev, re.I) for p in HAZ_WORDS.values())
        return news_class(ev) == v or news_class(ev.split('"')[1] if '"' in ev else ev) == v
    if f == "subtype":
        return re.search(HAZ_WORDS.get(v, "$^"), ev, re.I) is not None
    if f == "place":
        return str(v).lower()[:12] in ev.lower()
    if f == "status":
        return True
    return True
