"""
CPT — Continual Prompt Training (meccanismo nativo NEX).

ChatGPT tiene la conoscenza nei pesi. NEX tiene un motore piccolo e
recupera i ricordi GPS al momento del bisogno, poi li inietta nel prompt
nel formato gia' usato in training (Contesto / Domanda / Risposta).

Questo modulo e' puro (niente torch) cosi' il grounding e' testabile
anche senza checkpoint ne' GPU.
"""

MIN_SIM = 0.12
MAX_SNIPPET = 400
MAX_MEMORIES = 3


def _snippet(text, max_chars=MAX_SNIPPET):
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def select_memories(memories, min_sim=MIN_SIM, max_memories=MAX_MEMORIES):
    """Filtra ricordi troppo deboli o vuoti e tiene i top per similarita'."""
    useful = [
        m for m in memories
        if float(m.get("sim", 0.0)) >= min_sim
        and (m.get("context") or "").strip()
    ]
    useful.sort(key=lambda m: float(m.get("sim", 0.0)), reverse=True)
    return useful[:max_memories]


def format_cpt_prompt(prompt, memories, min_sim=MIN_SIM,
                      max_snippet=MAX_SNIPPET, max_memories=MAX_MEMORIES):
    """
    Costruisce il prompt grounded.

    Ritorna (prompt_finale, usato_grounding).
    Se non ci sono ricordi utili, il prompt resta invariato.
    """
    prompt = (prompt or "").strip()
    useful = select_memories(memories, min_sim=min_sim, max_memories=max_memories)
    if not useful or not prompt:
        return prompt, False

    contesto = " | ".join(_snippet(m["context"], max_snippet) for m in useful)
    grounded = f"Contesto: {contesto}\nDomanda: {prompt}\nRisposta:"
    return grounded, True


def format_turn(user_text, assistant_text=""):
    """Serializza un turno per la memoria GPS (stesso schema del corpus)."""
    user_text = (user_text or "").strip()
    assistant_text = (assistant_text or "").strip()
    if assistant_text:
        return f"Domanda: {user_text}\nRisposta: {assistant_text}"
    return user_text


def format_alpaca(instruction, input_text="", output=""):
    """
    Esempio Alpaca/Unsloth → prompt CPT NEX.
    Se output e' dato, il testo include la risposta (per SFT).
    """
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()
    output = (output or "").strip()
    if input_text:
        body = f"Contesto: {input_text}\nDomanda: {instruction}\nRisposta:"
    else:
        body = f"Domanda: {instruction}\nRisposta:"
    if output:
        return f"{body} {output}"
    return body
