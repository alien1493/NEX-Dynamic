import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn.functional as F
import time
import os
import random
from datasets import load_dataset
from nex_dynamic import DynamicNex

# ================================================================
# CONFIGURAZIONE
# ================================================================
MAX_CHARS_WIKI  = 50_000_000   # ~50MB Wikipedia
MAX_CHARS_CONV  = 10_000_000   # ~10MB dialoghi/istruzioni
EPOCHS          = 10
SEQ_LEN         = 128          # lunghezza totale sequenza per batch
TBPTT_LEN       = 16           # backward ogni 16 step: 8 backward/batch invece di 1 enorme
BATCH_SIZE      = 32           # batch paralleli
LR              = 0.00003      # LR basso per stabilita'
CHECKPOINT      = "nex_italian_checkpoint.pt"
MEMORY_PATH     = "nex_italian_memory"

# ================================================================
# RACCOLTA TESTO — Wikipedia italiana
# ================================================================
def load_wikipedia_it(max_chars):
    print("[*] Scarico Wikipedia italiano...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.it", split="train", streaming=True)
    texts = []; total = 0
    for article in ds:
        t = article["text"].strip()
        if len(t) < 100: continue
        texts.append(t)
        total += len(t)
        if total >= max_chars: break
    print(f"[+] Wikipedia: {len(texts):,} articoli, {total/1024**2:.1f} MB")
    return "\n\n".join(texts)

# ================================================================
# RACCOLTA TESTO — Dialoghi (opus en-it)
# ================================================================
def load_opus_it(max_chars):
    print("[*] Scarico dialoghi opus en-it...")
    ds = load_dataset("Helsinki-NLP/opus-100", "en-it", split="train", streaming=True)
    texts = []; total = 0
    for row in ds:
        t = row["translation"].get("it", "").strip()
        if len(t) < 5: continue
        texts.append(t)
        total += len(t)
        if total >= max_chars: break
    print(f"[+] Opus: {len(texts):,} frasi, {total/1024**2:.1f} MB")
    return "\n".join(texts)

# ================================================================
# RACCOLTA TESTO — Istruzioni/risposte (camoscio)
# ================================================================
def load_camoscio_it(max_chars):
    print("[*] Scarico istruzioni camoscio...")
    ds = load_dataset("teelinsan/camoscio", split="train", streaming=True)
    texts = []; total = 0
    for row in ds:
        instr  = row.get("instruction", "").strip()
        inp    = row.get("input", "").strip()
        output = row.get("output", "").strip()
        t = f"Domanda: {instr}"
        if inp: t += f" {inp}"
        t += f"\nRisposta: {output}"
        texts.append(t)
        total += len(t)
        if total >= max_chars: break
    print(f"[+] Camoscio: {len(texts):,} esempi, {total/1024**2:.1f} MB")
    return "\n\n".join(texts)

# ================================================================
# RACCOLTA TESTO — Domande/risposte (squad_it)
# ================================================================
def load_squad_it(max_chars):
    print("[*] Scarico SQuAD italiano...")
    ds = load_dataset("crux82/squad_it", split="train", streaming=True)
    texts = []; total = 0
    for row in ds:
        ctx  = row.get("context", "").strip()
        q    = row.get("question", "").strip()
        ans  = row.get("answers", {})
        a    = ans.get("text", [""])[0].strip() if ans else ""
        if not q or not a: continue
        t = f"Contesto: {ctx[:300]}\nDomanda: {q}\nRisposta: {a}"
        texts.append(t)
        total += len(t)
        if total >= max_chars: break
    print(f"[+] SQuAD-IT: {len(texts):,} esempi, {total/1024**2:.1f} MB")
    return "\n\n".join(texts)

# ================================================================
# RACCOLTA TESTO — Libri (opus_books en-it)
# ================================================================
def load_books_it(max_chars):
    print("[*] Scarico brani di libri italiani...")
    ds = load_dataset("opus_books", "en-it", split="train", streaming=True)
    texts = []; total = 0
    for row in ds:
        t = row.get("translation", {}).get("it", "").strip()
        if len(t) < 20: continue
        texts.append(t)
        total += len(t)
        if total >= max_chars: break
    print(f"[+] Libri: {len(texts):,} brani, {total/1024**2:.1f} MB")
    return "\n".join(texts)

# ================================================================
# ASSEMBLA TUTTO IL TESTO
# ================================================================
print("="*60)
print("  NEX-Dynamic — Training Italiano Completo")
print("="*60)

per_source = MAX_CHARS_CONV // 4

wiki_text  = load_wikipedia_it(MAX_CHARS_WIKI)
opus_text  = load_opus_it(per_source)
cam_text   = load_camoscio_it(per_source)
squad_text = load_squad_it(per_source)
book_text  = load_books_it(per_source)

full_text = "\n\n".join([wiki_text, opus_text, cam_text, squad_text, book_text])
print(f"\n[+] Testo totale: {len(full_text)/1024**2:.1f} MB")
print(f"    Wikipedia:  {len(wiki_text)/1024**2:.1f} MB")
print(f"    Dialoghi:   {len(opus_text)/1024**2:.1f} MB")
print(f"    Istruzioni: {len(cam_text)/1024**2:.1f} MB")
print(f"    Domande:    {len(squad_text)/1024**2:.1f} MB")
print(f"    Libri:      {len(book_text)/1024**2:.1f} MB")

# ================================================================
# INIZIALIZZA MODELLO
# ================================================================
print("\n[*] Inizializzazione NEX-Dynamic...")
nex = DynamicNex(memory_path=MEMORY_PATH, bottleneck=8192, h=256, top_k=3)

if os.path.exists(CHECKPOINT):
    print(f"[*] Carico checkpoint: {CHECKPOINT}")
    nex.engine.load_state_dict(torch.load(CHECKPOINT, map_location=nex.device))
    print("[+] Checkpoint caricato — riprendo da dove ero.")

nex.stats()

# ================================================================
# PREPARA DATI IN RAM (bytes — non VRAM)
# ================================================================
data_bytes = list(full_text.encode('utf-8', errors='ignore'))
n_bytes    = len(data_bytes)
print(f"\n[+] Dati in RAM: {n_bytes/1024**2:.1f} MB — VRAM libera per il modello")

# Calcola numero di batch
# Ogni batch: BATCH_SIZE sequenze di SEQ_LEN+1 byte (input + target)
stride     = SEQ_LEN + 1
n_chunks   = n_bytes // stride          # numero di chunk disponibili
n_batches  = n_chunks // BATCH_SIZE     # numero di batch per epoca
print(f"[+] Batch: {BATCH_SIZE} x {SEQ_LEN} — {n_batches:,} batch/epoca (invece di {n_bytes:,} step/epoca)")
print(f"[+] LR: {LR} (stabile per neuroni spiking)")

# Pre-calcola indici di tutti i chunk (start di ogni sequenza)
all_starts = list(range(0, n_chunks * stride, stride))

# ================================================================
# TRAINING BATCHED
# ================================================================
opt = torch.optim.Adam(
    filter(lambda p: p.requires_grad, nex.engine.parameters()), lr=LR
)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR/100)

nex.engine.train()
t_start = time.time()
nan_count = 0

print(f"\n[*] Avvio training — {EPOCHS} epoche, {n_batches:,} batch/epoca")

for epoch in range(EPOCHS):
    total_loss = 0.
    steps      = 0
    t_ep       = time.time()
    nan_count  = 0

    # Mescola i chunk all'inizio di ogni epoca
    random.shuffle(all_starts)

    for batch_idx in range(n_batches):
        # Seleziona BATCH_SIZE chunk consecutivi dall'indice corrente
        chunk_starts = all_starts[batch_idx * BATCH_SIZE : (batch_idx + 1) * BATCH_SIZE]

        # Costruisce il batch: [BATCH_SIZE, SEQ_LEN+1]
        batch = []
        for s in chunk_starts:
            seq = data_bytes[s : s + stride]
            batch.append(seq)

        # Converte in tensore sul device — solo SEQ_LEN*BATCH_SIZE byte alla volta
        batch_t = torch.tensor(batch, dtype=torch.long).to(nex.device)  # [B, SEQ_LEN+1]
        x_seq   = batch_t[:, :-1]   # [B, SEQ_LEN] — input
        y_seq   = batch_t[:, 1:]    # [B, SEQ_LEN] — target (next byte)

        opt.zero_grad()

        # Forward: processa la sequenza step-by-step mantenendo stato h
        # h: [B, h_dim], table: None (resettato per ogni batch)
        h        = None
        loss_sum = 0.0
        got_nan  = False
        n_chunks = SEQ_LEN // TBPTT_LEN

        # TBPTT: ogni chunk ha il proprio grafo di computazione separato.
        # Gli embedding vengono calcolati PER CHUNK cosi' ogni backward()
        # trova solo il grafo del suo chunk (non quello dei chunk precedenti).
        for chunk_idx in range(n_chunks):
            cs = chunk_idx * TBPTT_LEN          # chunk start
            ce = cs + TBPTT_LEN                 # chunk end

            # Embedding solo per i 16 step di questo chunk
            x_chunk    = x_seq[:, cs:ce]                    # [B, 16]
            embeds     = nex.engine.emb(x_chunk)            # [B, 16, emb_dim]
            chunk_loss = torch.tensor(0.0, device=nex.device)

            for t in range(TBPTT_LEN):
                x_emb = embeds[:, t, :]   # [B, emb_dim]
                # Tabella DISABILITATA: evita torch.cat crescente (era causa 5GB VRAM)
                _, h, _, _, _ = nex.engine.cell(x_emb, h, None)
                logits = nex.engine.predict(h)              # [B, 256]
                chunk_loss = chunk_loss + F.cross_entropy(logits, y_seq[:, cs + t])

            chunk_loss = chunk_loss / TBPTT_LEN

            if torch.isnan(chunk_loss) or torch.isinf(chunk_loss):
                got_nan = True
                break

            chunk_loss.backward()                           # libera grafo di questo chunk
            torch.nn.utils.clip_grad_norm_(nex.engine.parameters(), 1.0)
            opt.step()
            opt.zero_grad()

            loss_sum += chunk_loss.item()
            h = h.detach()   # stacca h: il chunk successivo parte da qui senza grafo

        if got_nan:
            nan_count += 1
            h = None
            opt.zero_grad()
            if nan_count % 10 == 0:
                print(f"  [!] {nan_count} batch NaN saltati", flush=True)
            continue

        loss = loss_sum / n_chunks

        total_loss += loss
        steps += 1

        # Log ogni 100 batch
        if steps % 100 == 0:
            avg     = total_loss / steps
            elapsed = time.time() - t_ep
            pct     = batch_idx / n_batches * 100
            eta     = (elapsed / max(pct / 100, 1e-6)) * (1 - pct / 100) / 60
            vram_mb = torch.cuda.memory_reserved() / 1024**2 if nex.device.type == 'cuda' else 0
            print(f"  Ep{epoch+1} [{pct:5.1f}%] loss={avg:.4f}  eta={eta:.0f}min  vram={vram_mb:.0f}MB  nan={nan_count}", flush=True)

        # Checkpoint ogni 2000 batch
        if steps % 2000 == 0:
            torch.save(nex.engine.state_dict(), CHECKPOINT)
            nex.engine.eval()
            with torch.no_grad():
                snippet = full_text[max(0, batch_idx * stride - 200) : batch_idx * stride]
                nex.process(snippet)
                nex.compress(tag=f"ep{epoch+1}_step{steps}", context=snippet[:100])
            nex.save_memory()
            nex.engine.train()
            print(f"  [*] Checkpoint salvato ({steps:,} batch)")

    avg_loss = total_loss / max(steps, 1)
    elapsed  = (time.time() - t_ep) / 60
    print(f"\n  Epoca {epoch+1}/{EPOCHS} — loss={avg_loss:.4f}  tempo={elapsed:.1f}min  nan_saltati={nan_count}")
    sch.step()

    torch.save(nex.engine.state_dict(), CHECKPOINT)
    print(f"  [+] Checkpoint salvato: {CHECKPOINT}")

# ================================================================
# FINE
# ================================================================
total_time = (time.time() - t_start) / 60
print(f"\n[+] Training completato in {total_time:.1f} minuti")

nex.engine.eval()
nex.stats()
nex.save_memory()
print("\n[OK] Usa il modello con: python NexDynamic_IT.py")
