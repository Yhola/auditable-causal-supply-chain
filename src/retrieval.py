"""Retrieval / evidence grounding: sentence-transformers embeddings + FAISS.

1. EvidenceIndex: per-case index of presented evidence chunks; claim -> top-k supporting chunks
   (used by the Audit Agent when a claim cites no or wrong evidence; evaluated by recall@k
   against gold supporting chunks).
2. AnalogIndex: index of training-split historical events (chronologically earlier than any
   evaluation case) with their observed outcomes; a new event retrieves k analogs whose outcome
   statistics feed the confidence model (leakage-safe: train split only).
"""
import json
from pathlib import Path
import numpy as np
import faiss

ROOT = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_ENC = None


def encoder():
    global _ENC
    if _ENC is None:
        from sentence_transformers import SentenceTransformer
        _ENC = SentenceTransformer(MODEL, revision=MODEL_REV, device="cpu")
    return _ENC


def embed(texts):
    return np.asarray(encoder().encode(list(texts), normalize_embeddings=True, batch_size=64, show_progress_bar=False), dtype="float32")


def claim_text(c):
    return f"{c['field']}: {c['value']}"


class EvidenceIndex:
    def __init__(self, items):
        self.items = items
        self.ids = [i["evidence_id"] for i in items]
        X = embed([f"{i['title']}. {i['text']}" for i in items])
        self.ix = faiss.IndexFlatIP(X.shape[1]); self.ix.add(X)

    def search(self, queries, k=3):
        if not len(self.ids):
            return [[] for _ in queries]
        Q = embed(queries)
        s, I = self.ix.search(Q, min(k, len(self.ids)))
        return [[(self.ids[j], float(sc)) for j, sc in zip(row, srow) if j >= 0] for row, srow in zip(I, s)]


class AnalogIndex:
    def __init__(self, records):
        """records: list of {case_id, text, material, effect, n_affected, category}"""
        self.rec = records
        X = embed([r["text"] for r in records])
        self.ix = faiss.IndexFlatIP(X.shape[1]); self.ix.add(X)

    def __getstate__(self):
        d = dict(self.__dict__); d["ix"] = faiss.serialize_index(self.ix); d.pop("_memo", None); return d

    def __setstate__(self, d):
        d["ix"] = faiss.deserialize_index(d["ix"]); self.__dict__.update(d)

    def query(self, text, k=10):
        memo = self.__dict__.setdefault("_memo", {})
        if (text, k) in memo:
            return memo[(text, k)]
        out = self._query(text, k); memo[(text, k)] = out
        return out

    def _query(self, text, k=10):
        s, I = self.ix.search(embed([text]), k)
        hits = [(self.rec[j], float(sc)) for j, sc in zip(I[0], s[0]) if j >= 0]
        if not hits:
            return {"analog_material": 0.0, "analog_log_effect": 0.0, "analog_sim": 0.0, "analog_ids": []}
        w = np.array([max(sc, 0) for _, sc in hits]) + 1e-6
        return {"analog_material": float(np.average([r["material"] for r, _ in hits], weights=w)),
                "analog_log_effect": float(np.average([np.log1p(max(r["effect"], 0)) for r, _ in hits], weights=w)),
                "analog_sim": float(np.mean([sc for _, sc in hits])),
                "analog_ids": [r["case_id"] for r, _ in hits], "analog_cats": [r["category"] for r, _ in hits]}
