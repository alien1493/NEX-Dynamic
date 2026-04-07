import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from nex_dynamic import DynamicNex

if __name__ == "__main__":
    print("="*55)
    print("   NEX-DYNAMIC  —  Motore piccolo + Memoria infinita")
    print("="*55)

    nex = DynamicNex(memory_path="nex_memory_store", bottleneck=8192)
    nex.stats()

    # --- FASE 1: training base ---
    knowledge = (
        "Ciao sono NEX Dynamic. Ho un motore piccolo ma una memoria infinita. "
        "Imparo dal contesto e salvo i ricordi importanti. "
        "Ogni volta che parlo aggiorno la mia memoria. "
    )
    nex.train_on_text(knowledge, epochs=15)

    # --- FASE 2: processa e salva ricordi ---
    print("\n[*] Salvo i primi ricordi nella memoria GPS...")
    nex.process(knowledge)
    nex.compress(tag="conoscenza_base", context=knowledge)

    extra = "La memoria mi permette di ricordare tutto senza riaddestrare il motore."
    nex.process(extra)
    nex.compress(tag="memoria_infinita", context=extra)

    nex.save_memory()
    nex.stats()

    # --- FASE 3: terminale interattivo ---
    print("\n" + "="*55)
    print("   TERMINALE INTERATTIVO  —  digita 'exit' per uscire")
    print("   'stats'  = mostra statistiche memoria")
    print("   'salva'  = salva memoria su disco")
    print("="*55)

    while True:
        try:
            user_input = input("\n\033[92m> YOU: \033[0m")
            cmd = user_input.strip().lower()

            if cmd == 'exit':
                nex.save_memory()
                break
            elif cmd == 'stats':
                nex.stats()
            elif cmd == 'salva':
                nex.save_memory()
            else:
                # Genera risposta
                nex.chat(user_input)
                # Aggiorna stato e salva ricordo
                nex.process(user_input)
                nex.compress(tag=f"dialogo: {user_input[:30]}", context=user_input)

        except KeyboardInterrupt:
            nex.save_memory()
            break
