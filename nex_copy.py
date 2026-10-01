"""
Copia cellulare dal CPT — il motore piccolo non inventa il fatto, lo legge.

ChatGPT copia dal contesto con l'attenzione sui pesi. NEX copia dal testo
GPS gia' recuperato: Knowledge-in-GPS, speech in caratteri UTF-8 completi.

Senza checkpoint la generazione neurale e' rumore. Questo modulo chiude
il buco misurabile: se hybrid ha trovato il fatto, generate() emette la
risposta (span nominale se e' sicuro, altrimenti il fatto intero).
"""

from __future__ import annotations

import re

from nex_cpt import MIN_SIM, select_memories
from nex_gps_lex import STOPWORDS, fold, lexical_score, tokens

WORD_SPAN_RE = re.compile(
    r"[0-9A-Za-zÀ-ÿ]+(?:['’-][0-9A-Za-zÀ-ÿ]+)*"
)

# Preposizioni che restano dentro un nome proprio ("Leonardo da Vinci").
NAME_GLUE = frozenset({"da", "de", "del", "della", "dello", "di", "van", "von"})

WHO_MARKERS = (
    "chi ", "chi e", "chi ha", "autore", "padre del", "padre della",
)
WHICH_MARKERS = (
    "qual ", "qual e", "quale ", "quali ", "capitale", "fiume",
    "vulcano", "cattedrale", "citta",
)
WHERE_MARKERS = ("dove ", "dov'e", "dov e", "dove scorre", "dove si trova")


def emit_cells(text):
    """Fa passare il testo copiato nello speech cellulare UTF-8."""
    from nex_generate import Utf8CellDecoder

    dec = Utf8CellDecoder()
    pieces = []
    for b in (text or "").encode("utf-8", errors="ignore"):
        cell = dec.feed(b)
        if cell:
            pieces.append(cell)
    leftover = dec.flush()
    if leftover:
        pieces.append(leftover)
    return "".join(pieces)


def _iter_words(text):
    for match in WORD_SPAN_RE.finditer(text or ""):
        yield match.start(), match.end(), match.group()


def leading_name(context):
    """Soggetto nominale in testa al fatto: 'Roma', 'Dante Alighieri', 'Il Tevere'."""
    words = list(_iter_words(context))
    i = 0
    while i < len(words) and fold(words[i][2]) in STOPWORDS:
        i += 1
    if i >= len(words):
        return ""
    if not words[i][2][:1].isupper():
        return ""
    j = i + 1
    while j < len(words):
        token = words[j][2]
        folded = fold(token)
        if token[:1].isupper():
            j += 1
            continue
        if folded in NAME_GLUE and (j + 1) < len(words) and words[j + 1][2][:1].isupper():
            j += 1
            continue
        break
    return context[words[i][0]:words[j - 1][1]].strip()


def _question_kind(query):
    q = fold(query) + " "
    if any(m in q for m in WHERE_MARKERS) or q.startswith("dove") or q.startswith("dov"):
        return "where"
    if any(m in q for m in WHO_MARKERS) or q.startswith("chi"):
        return "who"
    if any(m in q for m in WHICH_MARKERS):
        return "which"
    return "open"


def _novel_capitalized(query, context):
    qset = set(tokens(query))
    found = []
    for start, end, word in _iter_words(context):
        if not word[:1].isupper():
            continue
        word_toks = set(tokens(word))
        if not word_toks or word_toks & qset:
            continue
        found.append(context[start:end])
    return found


def _exclusive_name(name, query):
    """True se il soggetto ha almeno un termine che la domanda non contiene."""
    name_toks = set(tokens(name))
    if not name_toks:
        return False
    return bool(name_toks - set(tokens(query)))


def copy_from_context(query, context, min_lex=0.15):
    """
    Estrae la risposta dal fatto GPS.

    - Chi/quale + soggetto nominale non presente nella domanda → nome.
    - Dove + toponimo nuovo in coda → luogo.
    - Altrimenti il fatto intero (risposta grounded, non rumore).
    """
    context = " ".join((context or "").split())
    query = (query or "").strip()
    if not context:
        return ""
    if not query:
        return context

    kind = _question_kind(query)
    name = leading_name(context)
    rest_start = context.find(name) + len(name) if name else 0
    rest = context[rest_start:]
    lex_rest = lexical_score(query, rest) if rest.strip() else 0.0

    if name and _exclusive_name(name, query) and lex_rest >= min_lex:
        if kind in ("who", "which"):
            return name

    if kind == "where":
        places = _novel_capitalized(query, context)
        if places:
            return places[-1]

    if kind in ("who", "which"):
        names = _novel_capitalized(query, context)
        if names:
            return names[0]

    return context


def copy_from_memories(query, memories, min_sim=MIN_SIM, max_memories=3,
                       min_lex=0.2):
    """Usa il ricordo CPT piu' rilevante come sorgente di copia."""
    useful = select_memories(memories, min_sim=min_sim, max_memories=max_memories)
    if not useful:
        return ""
    best = useful[0]
    ctx = best.get("context") or ""
    lex = best.get("lex_sim")
    if lex is None:
        lex = lexical_score(query, ctx)
    if float(lex) < min_lex:
        return ""
    return copy_from_context(query, ctx)


def sft_example(query, fact, answer=None):
    """Esempio Alpaca: il motore deve copiare la risposta dopo Risposta:."""
    gold = (answer or "").strip() or copy_from_context(query, fact)
    return {
        "instruction": (query or "").strip(),
        "input": (fact or "").strip(),
        "output": gold,
    }
