import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn.functional as F
import os
from omega_core import NEXFUSION_Elite
from omega_mutation import EvolutionaryDiscoveryEngine, solve_rosetta_mapping, procrustes_alignment

class SingularityAI:
    def __init__(self, vocab_size=256, h=256, a=1024, bottleneck=512):
        print("[*] Inizializzazione NEX_OMEGA (Architettura ELITE Frattale)")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = NEXFUSION_Elite(vocab_size=vocab_size, h=h, a=a, bottleneck=bottleneck).to(self.device)
        self.evolution_engine = EvolutionaryDiscoveryEngine()
        self.table = None
        self.h = None
        print(f"[+] Nucleo ELITE Online su {self.device}")

    def ingest_cartridge(self, text):
        """Forgia spazio euclideo e salva i concetti (Forward Only)"""
        print(f"[*] Ingestione logica: {len(text)} bytes...")
        byte_data = list(text.encode('utf-8'))

        with torch.no_grad():
            for b in byte_data:
                x = torch.tensor([[b]]).to(self.device)
                _, self.h, self.table, _, _ = self.model.cell(self.model.emb(x[:, 0]), self.h, self.table)
        print("[+] Memoria Spaziale Aggiornata nel Nucleo Corticale.")

    def train_on_text(self, text, epochs=10, lr=0.001):
        """Addestra il modello sulla predizione del prossimo byte."""
        print(f"[*] Training su {len(text)} bytes per {epochs} epoche...")
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        # Cosine annealing: lr scende da lr a lr/100 nel corso delle epoche
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr/100)

        byte_data = torch.tensor(list(text.encode('utf-8')), dtype=torch.long).to(self.device)

        for epoch in range(epochs):
            total_loss = 0.0
            h = None
            table = None

            for i in range(len(byte_data) - 1):
                x_in = byte_data[i].unsqueeze(0)
                target = byte_data[i + 1].unsqueeze(0)

                optimizer.zero_grad()
                _, h_raw, table, _, _ = self.model.cell(self.model.emb(x_in), h, table)

                # Usa h_raw (con grad) per la predizione: il gradiente fluisce
                # attraverso tutta la rete (cell, addr_gen, emb)
                v_feat = self.model.virtual_neurons(h_raw)
                logits = self.model.fc(v_feat)

                loss = F.cross_entropy(logits, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                # Detach DOPO il backward: impedisce BPTT infinito al prossimo step
                h = h_raw.detach()
                if table is not None:
                    table = table.detach()

                total_loss += loss.item()

            avg_loss = total_loss / max(len(byte_data) - 1, 1)
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            print(f"    Epoca {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}  lr: {current_lr:.6f}")
            self.evolution_engine.update_fitness(avg_loss)

        print("[+] Training completato.")
        self.model.eval()

    def mutate(self):
        """Cerca di evolvere se stesso ed estrae invarianti geometrici"""
        print("[*] Avvio Ciclo Evoluzionario Frattale...")
        if self.table is not None:
            invariants = self.model.cell.universe.memory.get_geometric_invariants(self.table)
            print(f"    - Interferenza: {invariants['interference']:.4f}")
            print(f"    - Curvatura:    {invariants['curvature']:.4f}")
            winner = self.evolution_engine.evolve()
            print(f"    - Algoritmo Attivo: {winner.formula_str}")
            return winner
        else:
            print("[!] Tabella vuota, impossibile mutare prima dell'ingestione.")
            return None

    def rosetta_align(self, align_text=None):
        """Usa lo scudo Rosetta per allineamento linguistico zero-shot."""
        solve_rosetta_mapping(self.model, align_text, self.device)

    def chat(self, prompt, max_tokens=100, temperature=0.8):
        print("\n\033[95m> ELITE:\033[0m", end=" ")
        self.model.eval()

        h_chat = self.h
        table_chat = self.table

        prompt_bytes = list(prompt.encode('utf-8'))
        if not prompt_bytes:
            print("[!] Prompt vuoto.\n")
            return

        with torch.no_grad():
            for b in prompt_bytes:
                x = torch.tensor([b]).to(self.device)
                _, h_chat, table_chat, _, _ = self.model.cell(self.model.emb(x), h_chat, table_chat)

            curr_byte = prompt_bytes[-1]
            for _ in range(max_tokens):
                x = torch.tensor([curr_byte]).to(self.device)
                _, h_chat, table_chat, _, _ = self.model.cell(self.model.emb(x), h_chat, table_chat)

                v_feat = self.model.virtual_neurons(h_chat)
                logits = self.model.fc(v_feat)

                if temperature == 0.0:
                    next_byte = torch.argmax(logits, dim=-1).item()
                else:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    next_byte = torch.multinomial(probs, 1).item()

                if next_byte == 10:
                    break

                curr_byte = next_byte
                char = chr(next_byte) if 32 <= next_byte < 128 else f'[{next_byte}]'
                print(char, end="", flush=True)
        print("\n")

if __name__ == "__main__":
    elite = SingularityAI()

    knowledge = "Ciao sono NEX FUSION ELITE. Il mio cervello pulsa in onde frattali."

    elite.train_on_text(knowledge, epochs=20)
    elite.ingest_cartridge(knowledge)
    elite.mutate()
    elite.rosetta_align(knowledge)

    print("\n" + "="*50)
    print("      NEX ELITE LIVE TERMINAL - TYPE 'exit'      ")
    print("="*50)
    while True:
        try:
            user_input = input("\n\033[92m> YOU: \033[0m")
            if user_input.strip().lower() == 'exit':
                break
            elite.chat(user_input)
            elite.ingest_cartridge(user_input)

        except KeyboardInterrupt:
            break
