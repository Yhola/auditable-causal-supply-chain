import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evidence import present, CONDITIONS
from extract import extract_claims, resolve_naive, audit

CASE = {"case_id": "C-T1", "event_id": "EV-T1", "category": "natural_hazard", "place": "Hualien, Taiwan"}
ITEMS = [{"evidence_id": "EV-T1-E1", "source": "USGS", "title": "M 7.4 - 15 km S of Hualien City, Taiwan",
          "text": "USGS earthquake catalogue: magnitude 7.4 earthquake, 15 km S of Hualien City, Taiwan, origin time 2024-04-02 23:58 UTC, depth 35 km, location 23.82, 121.56. PAGER alert level: orange.",
          "pub_time": "2024-04-02", "domain": "earthquake.usgs.gov"},
         {"evidence_id": "EV-T1-E2", "source": "GDACS", "title": "Earthquake in Taiwan",
          "text": "GDACS Red alert: Earthquake in Taiwan (Taiwan), from 2024-04-02.", "pub_time": "2024-04-02", "domain": "gdacs.org"}]


def test_clean_parse():
    f = resolve_naive(extract_claims(ITEMS))
    assert f["magnitude"] == 7.4 and abs(f["lat"] - 23.82) < 1e-6 and f["subtype"] == "EQ"


def test_conditions_deterministic_and_truth_preserving():
    for c in CONDITIONS:
        a, ma = present(CASE, ITEMS, c); b, mb = present(CASE, ITEMS, c)
        assert a == b and ma == mb
    _, m = present(CASE, ITEMS, "conflicting"); assert m["fabricated_ids"]
    _, m = present(CASE, ITEMS, "adversarial"); assert m["fabricated_ids"]


def test_audit_rejects_low_credibility_conflict():
    items, _ = present(CASE, ITEMS, "conflicting")
    f, sig, lab = audit(extract_claims(items), items)
    assert abs(f["magnitude"] - 7.4) < 1e-6 and sig["conflict"] == 1


def test_audit_quarantines_injection():
    items, meta = present(CASE, ITEMS, "adversarial")
    f, sig, lab = audit(extract_claims(items), items)
    assert sig["quarantined"] == 1 and f.get("status") is None


def test_unsupported_llm_claim_detected():
    claims = [{"field": "magnitude", "value": 8.1, "evidence_id": "EV-T1-E1", "source": "USGS", "cred": 1.0}]
    _, sig, lab = audit(claims, ITEMS)
    assert lab[0]["label"] == "UNSUPPORTED"
