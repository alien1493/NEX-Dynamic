"""
Generazione NEX: sampling stile ChatGPT + speech cellulare UTF-8.

Il motore predice byte. ChatGPT emette token/caratteri validi.
Qui ogni "cella" e' un carattere UTF-8 completo: niente dump [195]
e niente sequenze interrotte a meta' codepoint.
"""

import torch
import torch.nn.functional as F


def apply_top_k(logits, k):
    """Mantiene solo i k byte piu' probabili."""
    if k is None or k <= 0 or k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, k)
    cutoff = values[..., -1, None]
    return logits.masked_fill(logits < cutoff, float("-inf"))


def apply_top_p(logits, p):
    """Nucleus sampling: tiene il nucleo di probabilita' cumulativa p."""
    if p is None or p <= 0.0 or p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Tieni almeno il primo token
    mask = cumulative - sorted_probs > p
    sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
    return sorted_logits.scatter(-1, sorted_idx, sorted_logits)


def sample_byte(logits, temperature=0.8, top_k=0, top_p=0.9):
    """
    Campiona un byte dai logits [1, vocab] o [vocab].
    temperature=0 → greedy. top_p=0.9 e' il default ChatGPT-like.
    """
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    if temperature is None or temperature <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())

    logits = logits / temperature
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1).item())


class Utf8CellDecoder:
    """
    Speech cellulare: accumula byte e rilascia solo caratteri UTF-8 completi.

    Un byte di continuazione senza start, o una sequenza interrotta,
    non viene emesso come garbage — resta in buffer o viene scartato.
    """

    def __init__(self):
        self._buf = bytearray()

    def feed(self, raw_byte):
        """Aggiunge un byte. Ritorna il carattere se la cella e' completa, else ''."""
        if raw_byte is None:
            return ""
        b = int(raw_byte) & 0xFF
        if b == 0:
            return ""
        self._buf.append(b)
        try:
            text = self._buf.decode("utf-8")
            self._buf.clear()
            return text
        except UnicodeDecodeError:
            # Sequenza incompleta: aspetta altri byte (max 4)
            if len(self._buf) >= 4:
                self._buf.clear()
            return ""

    def flush(self):
        leftover = bytes(self._buf).decode("utf-8", errors="ignore")
        self._buf.clear()
        return leftover
