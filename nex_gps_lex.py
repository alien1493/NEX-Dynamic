"""
GPS lessicale — recupero nativo NEX senza sentence-transformer.

Il motore 3M non e' un embedder semantico: a pesi casuali (e spesso
anche dopo TBPTT sui byte) "Roma e la capitale d'Italia" e
"Qual e la capitale d'Italia?" non stanno vicini nello stato h.

ChatGPT risolve con i pesi. NEX deve risolvere con la GPS: i testi
dei ricordi sono gia' su disco. Questo modulo misura overlap di parole
e trigrammi di caratteri (italiano, senza dipendenze extra).
"""

from __future__ import annotations

import re
import unicodedata

# Articoli, clitici, interrogativi: se restano, ogni domanda matcha ogni fatto.
STOPWORDS = frozenset({
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una",
    "di", "a", "da", "in", "con", "su", "per", "tra", "fra",
    "e", "ed", "o", "od", "ma", "se", "che", "chi", "cui",
    "cosa", "come", "dove", "quando", "quale", "quali", "qual",
    "del", "della", "dei", "degli", "delle", "dello", "dell",
    "al", "allo", "alla", "ai", "agli", "alle",
    "nel", "nello", "nella", "nei", "negli", "nelle",
    "questo", "questa", "questi", "queste", "quello", "quella",
    "sono", "sei", "siamo", "siete", "ha", "hai", "hanno", "ho",
    "si", "no", "non", "piu", "anche", "qui", "li", "la",
    "mi", "ti", "ci", "vi", "ne", "suo", "sua", "sue", "suoi",
    "the", "is", "of", "and", "to", "a", "in", "it",
    "what", "who", "where", "when", "which", "how",
})

WORD_RE = re.compile(r"[a-z0-9]+")


def fold(text):
    """Minuscolo senza accenti: perche/perché, e/è, citta/città."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower()


def tokens(text, drop_stop=True):
    words = WORD_RE.findall(fold(text))
    out = [w for w in words if len(w) >= 2]
    if drop_stop:
        out = [w for w in out if w not in STOPWORDS]
    return out


def char_ngrams(text, n=3):
    compact = re.sub(r"[^a-z0-9]+", "", fold(text))
    if not compact:
        return set()
    if len(compact) < n:
        return {compact}
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _coverage(query_set, doc_set):
    if not query_set:
        return 0.0
    return len(query_set & doc_set) / len(query_set)


def lexical_score(query, doc):
    """
    0..1. Copertura dei termini della query nel documento, piu' trigrammi.

    Usa recall sulla query (non Jaccard simmetrico): una domanda corta
    deve trovare un fatto lungo, non viceversa.
    """
    q_words = set(tokens(query))
    d_words = set(tokens(doc))
    word_cov = _coverage(q_words, d_words)

    q_ng = char_ngrams(query)
    d_ng = char_ngrams(doc)
    ng_cov = _coverage(q_ng, d_ng)

    if q_words:
        return 0.7 * word_cov + 0.3 * ng_cov
    return ng_cov


def hybrid_score(lex, vec, lex_weight=0.7):
    """Combina lessico [0,1] e coseno vettoriale (clippato a [0,1])."""
    lex = max(0.0, min(1.0, float(lex)))
    vec = max(0.0, min(1.0, float(vec)))
    w = max(0.0, min(1.0, float(lex_weight)))
    return w * lex + (1.0 - w) * vec
