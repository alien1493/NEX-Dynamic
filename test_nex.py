import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn.functional as F
import os
from nex_dynamic import DynamicNex

CHECKPOINT  = "nex_italian_checkpoint.pt"
MEMORY_PATH = "nex_italian_memory"
MAX_TOKENS  = 200
TEMPERATURE = 0.7

# ----------------------------------------------------------------
# Carica modello
# ----------------------------------------------------------------
print("="*55)
print("   NEX-Dynamic — TEST ITALIANO")
print("="*55)

nex = DynamicNex(memory_path=MEMORY_PATH, bottleneck=8192, h=256)

if not os.path.exists(CHECKPOINT):
    print("[!] Checkpoint non trovato!")
    sys.exit(1)

nex.engine.load_state_dict(torch.load(CHECKPOINT, map_location=nex.device))
nex.engine.eval()
print(f"[+] Checkpoint caricato: {CHECKPOINT}")
print(f"[+] Dimensione: {os.path.getsize(CHECKPOINT)/1024**2:.1f} MB\n")

# ----------------------------------------------------------------
# Funzione di generazione con decodifica UTF-8 corretta
# ----------------------------------------------------------------
def genera(prompt, max_tokens=MAX_TOKENS, temperature=TEMPERATURE):
    """Genera testo a partire dal prompt, con decodifica UTF-8 corretta."""
    nex.h_state = None
    nex.table   = None

    prompt_bytes = list(prompt.encode('utf-8', errors='ignore'))
    h     = None
    table = None

    with torch.no_grad():
        # Processa il prompt
        for b in prompt_bytes:
            x = torch.tensor([b], dtype=torch.long).to(nex.device)
            memory_ctx = nex._expand(h) if h is not None and len(nex.memory.vectors) > 0 else None
            h, table = nex.engine.forward_step(x, h, table, memory_ctx)

        # Genera la risposta
        byte_buffer = bytearray()
        curr_byte   = prompt_bytes[-1]

        for _ in range(max_tokens):
            x = torch.tensor([curr_byte], dtype=torch.long).to(nex.device)
            memory_ctx = nex._expand(h) if len(nex.memory.vectors) > 0 else None
            h, table = nex.engine.forward_step(x, h, table, memory_ctx)

            logits = nex.engine.predict(h)

            if temperature == 0.0:
                next_byte = torch.argmax(logits, dim=-1).item()
            else:
                probs     = F.softmax(logits / temperature, dim=-1)
                next_byte = torch.multinomial(probs, 1).item()

            if next_byte == 0:
                continue
            if next_byte == 10:   # newline — fine risposta
                break

            byte_buffer.append(next_byte)
            curr_byte = next_byte

    # Decodifica l'intera sequenza di byte come UTF-8
    return byte_buffer.decode('utf-8', errors='replace')

# ----------------------------------------------------------------
# TEST 1 — Completamento semplice
# ----------------------------------------------------------------
print("─"*55)
print("TEST 1: Completamento di frase")
print("─"*55)
prompts_completamento = [
    "La capitale d'Italia e'",
    "Il sole e'",
    "Roma e' una",
    "L'acqua e'",
]
for p in prompts_completamento:
    risposta = genera(p, max_tokens=80, temperature=0.6)
    print(f"  INPUT : {p}")
    print(f"  OUTPUT: {risposta}")
    print()

# ----------------------------------------------------------------
# TEST 2 — Domande dirette
# ----------------------------------------------------------------
print("─"*55)
print("TEST 2: Domande")
print("─"*55)
domande = [
    "Cos'e' Wikipedia?",
    "Chi e' Leonardo da Vinci?",
    "Dove si trova Milano?",
]
for d in domande:
    risposta = genera(d, max_tokens=150, temperature=0.7)
    print(f"  DOMANDA : {d}")
    print(f"  RISPOSTA: {risposta}")
    print()

# ----------------------------------------------------------------
# TEST 3 — Temperatura bassa (piu' deterministico)
# ----------------------------------------------------------------
print("─"*55)
print("TEST 3: Temperatura bassa (T=0.3) — piu' preciso")
print("─"*55)
p = "L'Italia e' un paese"
r = genera(p, max_tokens=120, temperature=0.3)
print(f"  INPUT : {p}")
print(f"  OUTPUT: {r}\n")

# ----------------------------------------------------------------
# TEST 4 — Temperatura alta (piu' creativo)
# ----------------------------------------------------------------
print("─"*55)
print("TEST 4: Temperatura alta (T=1.0) — piu' creativo")
print("─"*55)
p = "Ciao, come stai?"
r = genera(p, max_tokens=120, temperature=1.0)
print(f"  INPUT : {p}")
print(f"  OUTPUT: {r}\n")

# ----------------------------------------------------------------
# Statistiche finali
# ----------------------------------------------------------------
print("─"*55)
nex.stats()
