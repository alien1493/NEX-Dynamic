import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import os
from nex_dynamic import DynamicNex

CHECKPOINT  = "nex_italian_checkpoint.pt"
MEMORY_PATH = "nex_italian_memory"

print("="*55)
print("   NEX-Dynamic ITALIANO")
print("="*55)

nex = DynamicNex(memory_path=MEMORY_PATH, bottleneck=8192, h=256)

if os.path.exists(CHECKPOINT):
    nex.engine.load_state_dict(torch.load(CHECKPOINT, map_location=nex.device))
    print(f"[+] Modello italiano caricato: {CHECKPOINT}")
else:
    print("[!] Checkpoint non trovato. Esegui prima: python train_italian.py")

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
            nex.chat(user_input, max_tokens=150, temperature=0.7)
            nex.process(user_input)
            nex.compress(tag=f"dialogo: {user_input[:30]}", context=user_input)

    except KeyboardInterrupt:
        nex.save_memory()
        break
