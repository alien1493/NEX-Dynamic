"""
Speech CPT aperto — conoscenza da corpus, non da GPS.

ChatGPT risponde alle domande coperte dal training anche senza un documento
recuperato. NEX a pesi casuali no: senza fatto in GPS, generate() era rumore.

Questo modulo e' il verso duale della GPS:
- GPS = ricordi episodici piantati a runtime, su disco
- SpeechMemory = coppie Contesto/Domanda/Risposta compilate dal corpus SFT

Se hybrid+copia non trovano nulla, NEX legge la speech compilata e emette
la risposta in celle UTF-8. Se manca anche quella, su una domanda di fatto
si astiene ("Non ho questo fatto in memoria") invece di inventare rumore.

Non e' fluenza da 100B pesi. E' il passo misurabile: win-rate su domande
che la GPS non copre, con un corpus italiano in formato CPT.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

from nex_copy import emit_cells
from nex_cpt import format_alpaca
from nex_gps_lex import STOPWORDS, fold, lexical_score, tokens

DEFAULT_OPEN_QA = os.path.join(os.path.dirname(__file__), "data", "open_qa_it.json")
ABSTAIN_TEXT = "Non ho questo fatto in memoria."
MIN_LEX = 0.28
MIN_OVERLAP = 1

# Nomi comuni che da soli non devono agganciare un altro fatto (leak Germinal).
GENERIC_NOUNS = frozenset({
    "fiume", "citta", "capitale", "vulcano", "isola", "opera", "statua",
    "montagna", "catena", "tipo", "terra", "stato", "scienza", "canto",
    "spedizione", "invenzione", "ingredienti", "monumento", "fisico",
    "compositore", "radio", "pila", "repubblica", "penisola", "nord",
})

KNOWLEDGE_PREFIXES = (
    "chi ", "che ", "cos", "qual", "dove", "dov'", "quand", "perch",
    "come ", "quanti", "quante", "dimmi", "spiega", "a cosa",
)


def is_knowledge_query(text):
    """True se il prompt chiede un fatto, non un saluto o un comando."""
    raw = (text or "").strip()
    if not raw:
        return False
    folded = fold(raw)
    if raw.endswith("?"):
        return True
    return any(folded.startswith(p) or folded.startswith(p.strip())
               for p in KNOWLEDGE_PREFIXES)


def is_abstain(text):
    t = fold(text)
    return "non ho questo fatto" in t or (
        "non ho" in t and "memoria" in t
    )


def gold_hit(text, gold):
    gold = (gold or "").strip()
    if not gold:
        return False
    return fold(gold) in fold(text or "")


def load_open_qa(path=None):
    path = path or DEFAULT_OPEN_QA
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return {"items": data, "unknown": []}
    return {
        "items": data.get("items") or [],
        "unknown": data.get("unknown") or [],
    }


def open_to_sft(data=None):
    """Solo il campo train: le parafrasi restano held-out per il win-rate."""
    payload = data if isinstance(data, dict) else load_open_qa(data)
    rows = []
    for item in payload.get("items") or []:
        train = item.get("train") or {}
        inst = (train.get("instruction") or "").strip()
        out = (train.get("output") or "").strip()
        if not inst or not out:
            continue
        rows.append({
            "instruction": inst,
            "input": (train.get("input") or "").strip(),
            "output": out,
            "id": item.get("id"),
        })
    return rows


def load_open_sft(path=None):
    return open_to_sft(load_open_qa(path))


def iter_open_queries(item):
    queries = item.get("queries") or []
    answers = item.get("answers") or []
    fallback = (item.get("train") or {}).get("output") or ""
    for i, query in enumerate(queries):
        gold = answers[i].strip() if i < len(answers) and (answers[i] or "").strip() else fallback
        yield i, query, gold


def _overlap_tokens(query, doc):
    return set(tokens(query)) & set(tokens(doc))


def _specific_overlap(overlap):
    return {t for t in overlap if t not in GENERIC_NOUNS and t not in STOPWORDS}


class SpeechMemory:
    """
    Tabella speech compilata dal corpus CPT (knowledge-in-SFT).

    Non vive nella GPS: e' l'artefatto di training, interrogabile quando
    il disco episodico e' vuoto o non copre la domanda.
    """

    def __init__(self, rows=None, min_lex=MIN_LEX, min_overlap=MIN_OVERLAP):
        self.rows = list(rows or [])
        self.min_lex = float(min_lex)
        self.min_overlap = int(min_overlap)

    def __len__(self):
        return len(self.rows)

    @classmethod
    def from_examples(cls, examples, **kwargs):
        mem = cls(**kwargs)
        mem.compile(examples)
        return mem

    def compile(self, examples):
        self.rows = []
        for ex in examples or []:
            inst = (ex.get("instruction") or "").strip()
            out = (ex.get("output") or "").strip()
            if not inst or not out:
                continue
            inp = (ex.get("input") or "").strip()
            index = inst if not inp else f"{inst} {inp}"
            self.rows.append({
                "instruction": inst,
                "input": inp,
                "output": out,
                "index": index,
                "id": ex.get("id"),
            })
        return len(self.rows)

    def retrieve(self, query, min_lex=None, min_overlap=None):
        query = (query or "").strip()
        if not query or not self.rows:
            return None
        floor = self.min_lex if min_lex is None else float(min_lex)
        need = self.min_overlap if min_overlap is None else int(min_overlap)
        best = None
        best_lex = -1.0
        for row in self.rows:
            lex = lexical_score(query, row["index"])
            if lex > best_lex:
                best_lex = lex
                best = row
        if best is None or best_lex < floor:
            return None
        overlap = _overlap_tokens(query, best["index"])
        specific = _specific_overlap(overlap)
        if len(overlap) < need or not specific:
            return None
        hit = dict(best)
        hit["lex_sim"] = float(best_lex)
        hit["overlap"] = sorted(overlap)
        hit["specific"] = sorted(specific)
        return hit

    def answer(self, query, min_lex=None, min_overlap=None):
        hit = self.retrieve(query, min_lex=min_lex, min_overlap=min_overlap)
        if not hit:
            return ""
        return hit["output"]

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"rows": self.rows}, f, ensure_ascii=False, indent=2)

    def load(self, path):
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        self.rows = payload.get("rows") or []
        return len(self.rows)


def open_reply(query, speech, min_lex=None, min_overlap=None, abstain=True):
    """Risposta grounded dal corpus, oppure astensione, oppure vuoto."""
    text = speech.answer(query, min_lex=min_lex, min_overlap=min_overlap) if speech else ""
    if text:
        return emit_cells(text)
    if abstain and is_knowledge_query(query):
        return emit_cells(ABSTAIN_TEXT)
    return ""


def pairwise_outcome(open_text, neural_text, gold):
    o = gold_hit(open_text, gold)
    n = gold_hit(neural_text, gold)
    if o and not n:
        return "win"
    if n and not o:
        return "lose"
    if o and n:
        return "tie"
    return "miss"


def score_open_query(nex, query, gold, copy="auto", open_speech="auto"):
    opened = nex.generate(
        query,
        max_tokens=80,
        temperature=0.0,
        use_memory=True,
        ground=True,
        copy=copy,
        open_speech=open_speech,
        continue_state=False,
        stop_on_newline=True,
    )
    neural = nex.generate(
        query,
        max_tokens=80,
        temperature=0.0,
        use_memory=False,
        ground=False,
        copy=False,
        open_speech=False,
        continue_state=False,
        stop_on_newline=True,
    )
    return {
        "query": query,
        "gold": gold,
        "open_output": opened,
        "neural_output": neural,
        "open_hit": gold_hit(opened, gold),
        "neural_hit": gold_hit(neural, gold),
        "outcome": pairwise_outcome(opened, neural, gold),
        "abstain": is_abstain(opened),
    }


def evaluate_open_winrate(nex, data=None, copy="auto", open_speech="auto"):
    payload = data if isinstance(data, dict) else load_open_qa(data)
    rows = []
    for item in payload.get("items") or []:
        for _, query, gold in iter_open_queries(item):
            row = score_open_query(
                nex, query, gold, copy=copy, open_speech=open_speech,
            )
            row["id"] = item.get("id")
            rows.append(row)

    unknown_rows = []
    for item in payload.get("unknown") or []:
        query = item.get("query") or ""
        out = nex.generate(
            query,
            max_tokens=40,
            temperature=0.0,
            use_memory=True,
            copy=copy,
            open_speech=open_speech,
            continue_state=False,
            stop_on_newline=True,
        )
        unknown_rows.append({
            "id": item.get("id"),
            "query": query,
            "output": out,
            "abstain": is_abstain(out),
        })

    n = len(rows) or 1
    wins = sum(1 for r in rows if r["outcome"] == "win")
    loses = sum(1 for r in rows if r["outcome"] == "lose")
    ties = sum(1 for r in rows if r["outcome"] == "tie")
    decided = wins + loses
    metrics = {
        "n": len(rows),
        "open_hit": sum(1.0 if r["open_hit"] else 0.0 for r in rows) / n,
        "neural_hit": sum(1.0 if r["neural_hit"] else 0.0 for r in rows) / n,
        "win_rate": wins / n,
        "lose_rate": loses / n,
        "tie_rate": ties / n,
        "win_rate_decided": (wins / decided) if decided else 0.0,
        "unknown_n": len(unknown_rows),
        "abstain_unknown": (
            sum(1.0 if r["abstain"] else 0.0 for r in unknown_rows) / len(unknown_rows)
            if unknown_rows else 1.0
        ),
    }
    return {"metrics": metrics, "rows": rows, "unknown": unknown_rows}


def format_open_report(result):
    m = result["metrics"]
    lines = [
        "Open-speech win-rate (GPS vuota, corpus CPT compilato)",
        "=" * 56,
        (
            f"  n={m['n']:3d}  open_hit={m['open_hit']:.0%}  "
            f"neural_hit={m['neural_hit']:.0%}  "
            f"win={m['win_rate']:.0%}  "
            f"decided={m['win_rate_decided']:.0%}"
        ),
        (
            f"  unknown n={m['unknown_n']:3d}  "
            f"abstain={m['abstain_unknown']:.0%}"
        ),
        "=" * 56,
    ]
    misses = [r for r in result["rows"] if not r["open_hit"]]
    if misses:
        lines.append("Miss open:")
        for row in misses[:8]:
            lines.append(f"  [{row['id']}] {row['query']}")
            lines.append(
                f"      gold={row['gold']!r}  out={row['open_output']!r}"
            )
    leaks = [r for r in result["unknown"] if not r["abstain"]]
    if leaks:
        lines.append("Unknown non-astensione:")
        for row in leaks[:4]:
            lines.append(f"  [{row['id']}] {row['output']!r}")
    return "\n".join(lines)


def fit_engine_on_cpt(engine, examples, steps=24, lr=1e-3, device=None):
    """
    SFT nativo: next-byte su stringhe CPT `Domanda: … / Risposta: …`.

    Non usa HuggingFace. Su CPU, pochi esempi corti: serve a misurare
    che il motore puo' assorbire il formato, non a eguagliare ChatGPT.
    """
    device = device or next(engine.parameters()).device
    texts = [
        format_alpaca(ex.get("instruction", ""), ex.get("input", ""), ex.get("output", ""))
        for ex in (examples or [])
    ]
    texts = [t for t in texts if len(t.encode("utf-8")) >= 4]
    if not texts:
        return float("nan")

    engine.train()
    opt = torch.optim.Adam(
        filter(lambda p: p.requires_grad, engine.parameters()), lr=lr
    )
    last = 0.0
    for _ in range(max(1, int(steps))):
        total = 0.0
        n = 0
        for text in texts:
            data = list(text.encode("utf-8", errors="ignore"))
            if len(data) < 2:
                continue
            opt.zero_grad()
            h, table = None, None
            acc = None
            for i in range(len(data) - 1):
                x = torch.tensor([data[i]], dtype=torch.long, device=device)
                target = torch.tensor([data[i + 1]], dtype=torch.long, device=device)
                h, table = engine.forward_step(x, h, table, None)
                logits = engine.predict(h)
                step_loss = F.cross_entropy(logits, target)
                acc = step_loss if acc is None else acc + step_loss
            if acc is None:
                continue
            loss = acc / (len(data) - 1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(engine.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
            n += 1
        last = total / max(n, 1)
    engine.eval()
    return last
