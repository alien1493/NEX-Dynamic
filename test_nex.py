import sys
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import os
from nex_dynamic import DynamicNex

CHECKPOINT  = "nex_italian_checkpoint.pt"
GGUF_PATH   = "nex_italian.gguf"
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

if os.path.exists(CHECKPOINT):
    import torch
    nex.engine.load_state_dict(torch.load(CHECKPOINT, map_location=nex.device))
    nex.engine.eval()
    print(f"[+] Checkpoint caricato: {CHECKPOINT}")
    print(f"[+] Dimensione: {os.path.getsize(CHECKPOINT)/1024**2:.1f} MB\n")
elif os.path.exists(GGUF_PATH):
    nex = DynamicNex.load_gguf(GGUF_PATH, memory_path=MEMORY_PATH)
    print(f"[+] GGUF caricato: {GGUF_PATH}\n")
else:
    print("[!] Checkpoint/GGUF non trovato — salto i test di generazione.")
    print("    Per il test del motore addestrato: python train_italian.py")
    print("    Per i test core (GPS/CPT/UTF-8/GGUF):  python -m unittest test_nex_core")
    sys.exit(0)

def genera(prompt, max_tokens=MAX_TOKENS, temperature=TEMPERATURE):
    """Genera testo con API unificata (UTF-8 + CPT + GPS una volta)."""
    nex.reset_state()
    return nex.generate(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        continue_state=False,
    )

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
