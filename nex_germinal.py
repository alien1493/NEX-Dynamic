"""
Germinal — semina fatti nella GPS e misura hit-rate CPT.

ChatGPT risponde alle parafrasi perche' il fatto e' nei pesi.
NEX deve rispondere perche' il fatto e' in GPS e CPT lo inietta.

Questo modulo e' il protocollo misurabile:
1. pianta N fatti (testo + stato h)
2. interroga con parafrasi, non con la frase identica
3. conta retrieval@k, iniezione CPT, presenza della risposta nel prompt

La fluenza del motore 3M e' un gap separato: qui si misura se la
conoscenza esterna e' raggiungibile, che e' la tesi NEX.
"""

from __future__ import annotations

import json
import os

from nex_cpt import format_cpt_prompt
from nex_gps_lex import fold

DEFAULT_FACTS = os.path.join(os.path.dirname(__file__), "data", "germinal_facts.json")


def load_facts(path=None):
    path = path or DEFAULT_FACTS
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _contains(haystack, needle):
    return fold(needle) in fold(haystack or "")


def seed_facts(nex, facts, reset=True):
    """Pianta i fatti in GPS. Ritorna quanti slot nuovi."""
    if reset:
        nex.reset_state()
    planted = 0
    for item in facts:
        fact = (item.get("fact") or "").strip()
        if not fact:
            continue
        if nex.store_fact(fact, tag=item.get("id") or fact[:40]):
            planted += 1
    return planted


def _hit_at_k(memories, fact_text, k):
    for mem in memories[:k]:
        if _contains(mem.get("context"), fact_text) or _contains(fact_text, mem.get("context")):
            return True
        # match sullo stesso fatto anche se compresso in "Domanda/Risposta"
        if fact_text and _contains(mem.get("context"), fact_text[:24]):
            return True
    return False


def score_query(nex, item, query, top_k=3, mode="hybrid"):
    memories = nex.retrieve(query_text=query, top_k=top_k, mode=mode)
    fact = item["fact"]
    grounded, used = format_cpt_prompt(query, memories)
    must = item.get("must_contain") or []
    return {
        "id": item.get("id"),
        "query": query,
        "mode": mode,
        "n_memories": len(memories),
        "top_sim": float(memories[0]["sim"]) if memories else 0.0,
        "top_lex": float(memories[0].get("lex_sim") or 0.0) if memories else 0.0,
        "top_vec": float(memories[0].get("vec_sim") or 0.0) if memories else 0.0,
        "top_context": (memories[0].get("context") or "")[:120] if memories else "",
        "hit@1": _hit_at_k(memories, fact, 1),
        "hit@3": _hit_at_k(memories, fact, 3),
        "cpt_used": bool(used),
        "cpt_has_fact": _contains(grounded, fact),
        "cpt_has_answer": all(_contains(grounded, m) for m in must) if must else False,
        "grounded_prompt": grounded,
    }


def evaluate(nex, facts=None, top_k=3, modes=("vector", "hybrid")):
    facts = facts if facts is not None else load_facts()
    rows = []
    for item in facts:
        for query in item.get("queries") or []:
            for mode in modes:
                rows.append(score_query(nex, item, query, top_k=top_k, mode=mode))
    return summarize(rows, modes=modes)


def summarize(rows, modes=("vector", "hybrid")):
    def _avg(mode, key):
        subset = [r for r in rows if r["mode"] == mode]
        if not subset:
            return 0.0
        return sum(1.0 if r[key] else 0.0 for r in subset) / len(subset)

    metrics = {}
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode]
        metrics[mode] = {
            "n": len(subset),
            "hit@1": _avg(mode, "hit@1"),
            "hit@3": _avg(mode, "hit@3"),
            "cpt_used": _avg(mode, "cpt_used"),
            "cpt_has_fact": _avg(mode, "cpt_has_fact"),
            "cpt_has_answer": _avg(mode, "cpt_has_answer"),
        }
    return {"metrics": metrics, "rows": rows}


def format_report(result):
    lines = ["Germinal CPT hit-rate (parafrasi, non frase identica)", "=" * 56]
    for mode, m in result["metrics"].items():
        lines.append(
            f"  {mode:8s}  n={m['n']:3d}  "
            f"hit@1={m['hit@1']:.0%}  hit@3={m['hit@3']:.0%}  "
            f"cpt_fact={m['cpt_has_fact']:.0%}  "
            f"cpt_answer={m['cpt_has_answer']:.0%}"
        )
    lines.append("=" * 56)
    return "\n".join(lines)
