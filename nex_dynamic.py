import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn.functional as F
from nex_memory import GPSMemory
from nex_engine import NexEngine

class DynamicNex:
    """
    Sistema completo: Motore + GPS + Memoria esterna.

    Ciclo di vita per ogni input:
    1. ESPANSIONE  - il GPS cerca ricordi rilevanti per il contesto
    2. ELABORAZIONE - il motore elabora usando i ricordi come contesto
    3. COMPRESSIONE - quello che ha imparato viene salvato nella memoria
    """

    def __init__(self, device=None, memory_path="nex_memory_store",
                 vocab_size=256, h=256, bottleneck=8192, top_k=3):
        self.device   = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.top_k    = top_k

        # Motore piccolo — sempre in VRAM
        self.engine = NexEngine(vocab_size=vocab_size, h=h, bottleneck=bottleneck).to(self.device)

        # Memoria GPS — su disco/RAM, non occupa VRAM
        self.memory = GPSMemory(dim=h, path=memory_path)

        # Stato interno persistente tra i messaggi
        self.h_state = None
        self.table   = None

        total, trainable, bufs = self.engine.param_count()
        print(f"[NEX-Dynamic] Motore: {trainable:,} param addestr. | {bufs:,} buffer fissi")
        print(f"[NEX-Dynamic] Memoria GPS: {len(self.memory.vectors)} ricordi su disco")
        print(f"[NEX-Dynamic] Device: {self.device}")

    # ------------------------------------------------------------------
    # ESPANSIONE: recupera contesto dalla memoria GPS
    # ------------------------------------------------------------------

    def _expand(self, query_h):
        """
        Dato lo stato interno attuale, il GPS cerca i ricordi piu' rilevanti.
        Ritorna un vettore contesto da fondere con h.
        """
        results = self.memory.navigate(query_h, top_k=self.top_k)
        if not results:
            return None

        # Combina i ricordi pesati per similarita'
        vecs  = torch.stack([r["vector"] for r in results]).to(self.device)
        sims  = torch.tensor([r["sim"] for r in results]).to(self.device)
        weights = F.softmax(sims * 5.0, dim=0).unsqueeze(-1)  # *5 per rendere piu' selettivo
        context = (weights * vecs).sum(dim=0, keepdim=True)
        return context

    # ------------------------------------------------------------------
    # ELABORAZIONE: processa il testo con contesto GPS
    # ------------------------------------------------------------------

    def process(self, text, use_memory=True):
        """
        Elabora il testo aggiornando lo stato interno.
        Se use_memory=True, usa il GPS per recuperare contesto rilevante.
        """
        byte_data = list(text.encode('utf-8', errors='ignore'))
        if not byte_data:
            return

        with torch.no_grad():
            for b in byte_data:
                x = torch.tensor([b]).to(self.device)

                # ESPANSIONE: cerca contesto rilevante nella memoria
                memory_ctx = None
                if use_memory and self.h_state is not None:
                    memory_ctx = self._expand(self.h_state)

                # Elaborazione con contesto
                self.h_state, self.table = self.engine.forward_step(
                    x, self.h_state, self.table, memory_context=memory_ctx
                )

    # ------------------------------------------------------------------
    # COMPRESSIONE: salva il ricordo corrente nella memoria GPS
    # ------------------------------------------------------------------

    def compress(self, tag="", context=""):
        """
        Salva lo stato interno attuale come ricordo nella memoria GPS.
        Chiamare dopo aver processato un testo importante.
        """
        if self.h_state is None:
            print("[!] Nessuno stato da comprimere.")
            return
        self.memory.compress_and_store(self.h_state.squeeze(0), tag=tag, context=context)

    def save_memory(self):
        self.memory.save()
        print(f"[GPS] Memoria salvata su disco ({len(self.memory.vectors)} ricordi).")

    # ------------------------------------------------------------------
    # TRAINING sul testo
    # ------------------------------------------------------------------

    def train_on_text(self, text, epochs=10, lr=0.001):
        """Addestra il motore sulla predizione del prossimo byte."""
        print(f"[*] Training su {len(text)} bytes per {epochs} epoche...")
        self.engine.train()
        opt = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.engine.parameters()), lr=lr
        )
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr/100)

        # Dati in RAM come bytes — non occupa VRAM
        data_bytes = list(text.encode('utf-8', errors='ignore'))
        n = len(data_bytes)

        for epoch in range(epochs):
            h=None; table=None; total_loss=0.

            for i in range(n - 1):
                opt.zero_grad()

                # Solo il byte corrente va in GPU
                x_in   = torch.tensor([data_bytes[i]],   dtype=torch.long).to(self.device)
                target = torch.tensor([data_bytes[i+1]], dtype=torch.long).to(self.device)

                # Recupera contesto GPS se disponibile
                memory_ctx = None
                if h is not None and len(self.memory.vectors) > 0:
                    memory_ctx = self._expand(h)

                h, table = self.engine.forward_step(x_in, h, table, memory_ctx)
                logits   = self.engine.predict(h)

                import torch.nn.functional as F
                loss = F.cross_entropy(logits, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.engine.parameters(), 1.0)
                opt.step()

                h = h.detach()
                if table is not None: table = table.detach()
                if not torch.isnan(loss): total_loss += loss.item()

            sch.step()
            avg = total_loss / max(n-1, 1)
            print(f"    Epoca {epoch+1}/{epochs} - Loss: {avg:.4f}  lr: {sch.get_last_lr()[0]:.6f}")

        print("[+] Training completato.")
        self.engine.eval()

    # ------------------------------------------------------------------
    # CHAT
    # ------------------------------------------------------------------

    def chat(self, prompt, max_tokens=100, temperature=0.8):
        print("\n\033[95m> NEX-Dynamic:\033[0m", end=" ")
        self.engine.eval()

        # Copia stato per non modificare quello persistente
        h_chat    = self.h_state
        table_chat = self.table

        prompt_bytes = list(prompt.encode('utf-8', errors='ignore'))
        if not prompt_bytes:
            print("[!] Prompt vuoto.\n"); return

        with torch.no_grad():
            for b in prompt_bytes:
                x = torch.tensor([b]).to(self.device)
                memory_ctx = self._expand(h_chat) if h_chat is not None else None
                h_chat, table_chat = self.engine.forward_step(x, h_chat, table_chat, memory_ctx)

            curr_byte = prompt_bytes[-1]
            for _ in range(max_tokens):
                x = torch.tensor([curr_byte]).to(self.device)
                memory_ctx = self._expand(h_chat)
                h_chat, table_chat = self.engine.forward_step(x, h_chat, table_chat, memory_ctx)

                logits = self.engine.predict(h_chat)

                if temperature == 0.0:
                    next_byte = torch.argmax(logits, dim=-1).item()
                else:
                    probs     = torch.softmax(logits / temperature, dim=-1)
                    next_byte = torch.multinomial(probs, 1).item()

                if next_byte == 10: break
                curr_byte = next_byte
                char = chr(next_byte) if 32 <= next_byte < 128 else f'[{next_byte}]'
                print(char, end="", flush=True)
        print("\n")

    def stats(self):
        print()
        print("="*50)
        print("  NEX-Dynamic Stats")
        print("="*50)
        total, trainable, bufs = self.engine.param_count()
        print(f"  Param addestr.  : {trainable:,}")
        print(f"  Buffer fissi    : {bufs:,}")
        print(f"  VRAM motore     : {(trainable+bufs)*4/1024**2:.1f} MB")
        self.memory.stats()
        print("="*50)
