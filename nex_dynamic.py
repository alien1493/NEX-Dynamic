import sys
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import torch
import torch.nn.functional as F
from nex_memory import GPSMemory
from nex_engine import NexEngine
from nex_cpt import format_cpt_prompt, format_turn
from nex_copy import copy_from_memories, emit_cells
from nex_generate import sample_byte, Utf8CellDecoder
from nex_open import ABSTAIN_TEXT, SpeechMemory, is_knowledge_query, load_open_sft

class DynamicNex:
    """
    Sistema completo: Motore + GPS + Memoria esterna.

    Ciclo di vita per ogni input:
    1. ESPANSIONE  - il GPS cerca ricordi rilevanti per il contesto
    2. CPT / COPIA - se c'e' un fatto utile, lo emette (knowledge-in-GPS)
    3. SPEECH APERTA - se la GPS manca, legge il corpus CPT compilato
    4. ELABORAZIONE - fallback neurale (saluti) o astensione (domande)
    5. COMPRESSIONE - quello che ha imparato viene salvato nella memoria
    """

    def __init__(self, device=None, memory_path="nex_memory_store",
                 vocab_size=256, emb_dim=128, h=256, k=128, a=1024,
                 bottleneck=8192, top_k=3):
        self.device   = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.top_k    = top_k

        # Motore piccolo — sempre in VRAM
        self.engine = NexEngine(
            vocab_size=vocab_size, emb_dim=emb_dim, h=h, k=k, a=a,
            bottleneck=bottleneck,
        ).to(self.device)

        # Memoria GPS — su disco/RAM, non occupa VRAM
        self.memory = GPSMemory(dim=h, path=memory_path)

        # Stato interno persistente tra i messaggi
        self.h_state = None
        self.table   = None

        # Speech CPT (corpus SFT) — non e' GPS: knowledge compilata a train-time
        self.speech = SpeechMemory()

        total, trainable, bufs = self.engine.param_count()
        print(f"[NEX-Dynamic] Motore: {trainable:,} param addestr. | {bufs:,} buffer fissi")
        print(f"[NEX-Dynamic] Memoria GPS: {len(self.memory)} ricordi su disco")
        print(f"[NEX-Dynamic] Device: {self.device}")

    # ------------------------------------------------------------------
    # ESPANSIONE: recupera contesto dalla memoria GPS
    # ------------------------------------------------------------------

    def _blend_vectors(self, results):
        """Fonde i vettori GPS pesati per similarita' in un unico contesto."""
        if not results:
            return None
        vecs = torch.stack([r["vector"] for r in results]).to(self.device)
        sims = torch.tensor([r["sim"] for r in results], device=self.device)
        weights = F.softmax(sims * 5.0, dim=0).unsqueeze(-1)
        return (weights * vecs).sum(dim=0, keepdim=True)

    def _expand(self, query_h):
        """
        Dato lo stato interno attuale, il GPS cerca i ricordi piu' rilevanti.
        Ritorna un vettore contesto da fondere con h.
        Consultare UNA volta per sequenza, non ad ogni byte.
        """
        results = self.memory.navigate(query_h, top_k=self.top_k)
        return self._blend_vectors(results)

    def retrieve(self, query_h=None, query_text=None, top_k=None, mode="hybrid"):
        """
        Recupera i ricordi GPS (testo + vettore) per CPT.

        mode:
          hybrid — lessico sui testi GPS + coseno di h (default; parafrasi)
          lex    — solo overlap di parole/trigrammi
          vector — solo stato h del motore (cieco sulle parafrasi a pesi casuali)
        """
        k = top_k or self.top_k
        text = (query_text or "").strip()
        if query_h is None and text:
            query_h = self.encode_query(text)
        elif query_h is None:
            query_h = self.h_state

        if mode == "lex":
            return self.memory.navigate_text(text, top_k=k)
        if mode == "hybrid" and text:
            return self.memory.navigate_hybrid(text, query_vector=query_h, top_k=k)
        if query_h is None:
            return []
        return self.memory.navigate(query_h, top_k=k)

    def store_fact(self, fact, tag=""):
        """Germinal: pianta un fatto in GPS (testo + stato h), senza sporcare il turno."""
        fact = (fact or "").strip()
        if not fact:
            return False
        prev_h, prev_table = self.h_state, self.table
        self.h_state, self.table = None, None
        self.process(fact, use_memory=False)
        added = False
        if self.h_state is not None:
            added = bool(self.memory.compress_and_store(
                self.h_state.squeeze(0),
                tag=tag or fact[:40],
                context=fact,
            ))
        self.h_state, self.table = prev_h, prev_table
        return added

    def encode_query(self, text):
        """Codifica un testo in uno stato h senza toccare h_state persistente."""
        byte_data = list((text or "").encode("utf-8", errors="ignore"))
        if not byte_data:
            return None
        h, table = None, None
        with torch.no_grad():
            for b in byte_data:
                x = torch.tensor([b], dtype=torch.long, device=self.device)
                h, table = self.engine.forward_step(x, h, table, None)
        return h

    def reset_state(self):
        self.h_state = None
        self.table = None

    def compile_speech(self, examples=None, path=None):
        """Compila il corpus CPT aperto in SpeechMemory (fuori dalla GPS)."""
        rows = examples if examples is not None else load_open_sft(path)
        return self.speech.compile(rows)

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

        # ESPANSIONE una volta sola: il GPS non deve saltare ad ogni byte
        memory_ctx = None
        if use_memory and self.h_state is not None and len(self.memory) > 0:
            memory_ctx = self._expand(self.h_state)

        with torch.no_grad():
            for b in byte_data:
                x = torch.tensor([b], dtype=torch.long, device=self.device)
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
        print(f"[GPS] Memoria salvata su disco ({len(self.memory)} ricordi).")

    def save_gguf(self, path, ftype="f16", include_memory=True):
        """Esporta motore + GPS in un file GGUF (eseguibile solo da NEX, non da llama.cpp)."""
        from nex_gguf import export_gguf
        info = export_gguf(
            path, self.engine, memory=self.memory, ftype=ftype,
            include_memory=include_memory,
        )
        print(f"[GGUF] Scritto {path} ({info['ftype']}, gps={info['gps_count']})")
        return info

    @classmethod
    def load_gguf(cls, path, device=None, memory_path="nex_memory_store"):
        """Ricostruisce DynamicNex da un GGUF NEX."""
        from nex_gguf import import_gguf, apply_gps
        packed = import_gguf(path, device=device)
        cfg = packed["config"]
        nex = cls(
            device=device or packed["engine"].emb.weight.device,
            memory_path=memory_path,
            vocab_size=cfg["vocab_size"],
            emb_dim=cfg["emb_dim"],
            h=cfg["h"],
            k=cfg["k"],
            a=cfg["a"],
            bottleneck=cfg["bottleneck"],
        )
        nex.engine.load_state_dict(packed["engine"].state_dict())
        nex.engine.eval()
        apply_gps(nex.memory, packed["gps"])
        print(f"[GGUF] Caricato {path} — arch={packed['architecture']} gps={len(nex.memory)}")
        return nex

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
            memory_ctx = None

            for i in range(n - 1):
                opt.zero_grad()

                # Solo il byte corrente va in GPU
                x_in   = torch.tensor([data_bytes[i]],   dtype=torch.long).to(self.device)
                target = torch.tensor([data_bytes[i+1]], dtype=torch.long).to(self.device)

                # GPS una volta ogni 32 byte: evita retrieval instabile ad ogni step
                if h is not None and len(self.memory) > 0 and i % 32 == 0:
                    memory_ctx = self._expand(h)

                h, table = self.engine.forward_step(x_in, h, table, memory_ctx)
                logits   = self.engine.predict(h)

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

    def generate(self, prompt, max_tokens=150, temperature=0.8,
                 top_p=0.9, top_k=0, use_memory=True, ground=True,
                 copy="auto", open_speech="auto", stop_on_newline=True,
                 continue_state=True):
        """
        Genera testo e lo restituisce come stringa UTF-8.

        - GPS consultato UNA volta sul prompt (non ad ogni byte)
        - ground=True inietta i testi recuperati in formato CPT
        - copy='auto': se CPT ha un ricordo utile, copia la risposta dal testo GPS
          (meccanismo nativo: knowledge-in-GPS). False = solo motore neurale.
        - open_speech='auto': se la GPS non copre, legge il corpus CPT compilato
          (knowledge-in-SFT). Su una domanda di fatto senza hit: astensione,
          non rumore. False = spegne speech e astensione.
        - speech cellulare: emette solo caratteri UTF-8 completi
        - top_p default 0.9 (nucleus, stile ChatGPT)
        """
        self.engine.eval()
        prompt = prompt or ""
        if not prompt.strip():
            return ""

        memories = []
        memory_ctx = None
        if use_memory and len(self.memory) > 0:
            memories = self.retrieve(query_text=prompt)
            memory_ctx = self._blend_vectors(memories)

        if copy in (True, "auto") and memories:
            copied = copy_from_memories(prompt, memories)
            if copied:
                return emit_cells(copied)

        if open_speech in (True, "auto") and len(self.speech) > 0:
            opened = self.speech.answer(prompt)
            if opened:
                return emit_cells(opened)

        if open_speech in (True, "auto") and is_knowledge_query(prompt):
            return emit_cells(ABSTAIN_TEXT)

        grounded = prompt
        if ground and memories:
            grounded, _ = format_cpt_prompt(prompt, memories)

        h = self.h_state if continue_state else None
        table = self.table if continue_state else None
        prompt_bytes = list(grounded.encode("utf-8", errors="ignore"))
        if not prompt_bytes:
            return ""

        cells = Utf8CellDecoder()
        pieces = []

        with torch.no_grad():
            for b in prompt_bytes:
                x = torch.tensor([b], dtype=torch.long, device=self.device)
                h, table = self.engine.forward_step(x, h, table, memory_ctx)

            curr_byte = prompt_bytes[-1]
            for _ in range(max_tokens):
                x = torch.tensor([curr_byte], dtype=torch.long, device=self.device)
                h, table = self.engine.forward_step(x, h, table, memory_ctx)
                logits = self.engine.predict(h)
                next_byte = sample_byte(
                    logits, temperature=temperature, top_k=top_k, top_p=top_p
                )
                if next_byte == 0:
                    continue
                if stop_on_newline and next_byte == 10:
                    break
                cell = cells.feed(next_byte)
                if cell:
                    pieces.append(cell)
                curr_byte = next_byte

        leftover = cells.flush()
        if leftover:
            pieces.append(leftover)
        return "".join(pieces)

    def remember_turn(self, user_text, assistant_text="", persist=False):
        """Salva il turno (domanda + risposta) nella memoria GPS — CPT continuo."""
        if not (user_text or "").strip():
            return
        self.process(user_text, use_memory=True)
        if assistant_text:
            self.process(assistant_text, use_memory=False)
        self.compress(
            tag=f"dialogo: {user_text.strip()[:40]}",
            context=format_turn(user_text, assistant_text),
        )
        if persist:
            self.save_memory()

    def chat(self, prompt, max_tokens=100, temperature=0.8, **kwargs):
        print("\n\033[95m> NEX-Dynamic:\033[0m", end=" ", flush=True)
        text = self.generate(
            prompt, max_tokens=max_tokens, temperature=temperature, **kwargs
        )
        print(text)
        print()
        return text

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
