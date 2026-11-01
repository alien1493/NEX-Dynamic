import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import os
from nex_dynamic import DynamicNex

CHECKPOINT  = "nex_italian_checkpoint.pt"
GGUF_PATH   = "nex_italian.gguf"
MEMORY_PATH = "nex_italian_memory"

print("="*55)
print("   NEX-Dynamic ITALIANO")
print("="*55)

if os.path.exists(CHECKPOINT):
    nex = DynamicNex(memory_path=MEMORY_PATH, bottleneck=8192, h=256)
    nex.engine.load_state_dict(torch.load(CHECKPOINT, map_location=nex.device))
    print(f"[+] Modello italiano caricato: {CHECKPOINT}")
elif os.path.exists(GGUF_PATH):
    nex = DynamicNex.load_gguf(GGUF_PATH, memory_path=MEMORY_PATH)
else:
    nex = DynamicNex(memory_path=MEMORY_PATH, bottleneck=8192, h=256)
    print("[!] Checkpoint/GGUF non trovato. Esegui: python train_italian.py")
    print("    poi: python nex_gguf.py export nex_italian_checkpoint.pt nex_italian.gguf")

compiled = nex.compile_speech()
print(f"[+] Speech CPT aperta: {compiled} esempi (fuori dalla GPS)")

nex.stats()

print("\n" + "="*55)
print("   TERMINALE  —  digita 'exit' per uscire")
print("   'stats'    —  mostra memoria GPS")
print("   'salva'    —  salva memoria su disco")
print("="*55)

while True:
    try:
        user_input = input("\n\033[92m> TU: \033[0m")
        cmd = user_input.strip().lower()

        if cmd == 'exit':
            nex.save_memory()
            break
        elif cmd == 'stats':
            nex.stats()
        elif cmd == 'salva':
            nex.save_memory()
        else:
            risposta = nex.chat(user_input, max_tokens=150, temperature=0.7)
            nex.remember_turn(user_input, risposta)

    except KeyboardInterrupt:
        nex.save_memory()
        break
