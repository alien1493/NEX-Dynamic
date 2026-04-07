# NEX-Dynamic — Architettura Originale

**Autore:** alien1493
**Data prima implementazione:** 2026-04-07
**Versione:** 1.0

---

## Concetto

NEX-Dynamic e' un'architettura neurale originale basata su un principio diverso dai transformer classici:

> Un motore piccolo (~3M parametri) con una memoria esterna GPS infinita su disco,
> invece di un modello grande che contiene tutta la conoscenza nei pesi.

---

## Componenti principali

### 1. NexEngine (motore)
- ~3M parametri addestrabili
- Basato su GRU modificato con neuroni spiking (SpikeFunction)
- VRAM: ~20MB in inferenza, ~150MB in training
- File: `nex_engine.py`, `omega_core.py`

### 2. GPSMemory (memoria esterna)
- Vettori compressi salvati su disco come file .npy
- Recupero per similarita' coseno (come un GPS trova la posizione piu' vicina)
- Capacita' illimitata — cresce senza limiti su disco
- Non occupa VRAM
- File: `nex_memory.py`

### 3. Ciclo Espansione/Compressione
- **ESPANSIONE**: prima di elaborare, il GPS recupera i ricordi piu' rilevanti
- **ELABORAZIONE**: il motore processa con il contesto recuperato
- **COMPRESSIONE**: dopo l'elaborazione, salva il nuovo ricordo nel GPS
- File: `nex_dynamic.py`

### 4. FractalFixed (neuroni virtuali)
- 8192 neuroni virtuali implementati con Random Fourier Features
- Omega fisso (non addestrabile) — costa quasi zero VRAM
- Proiezione sinusoidale: `sin(x @ omega + bias)`
- File: `nex_engine.py`

### 5. TopologicalAddressTable
- Memoria associativa differenziabile
- Indirizzamento per contenuto tramite cosine similarity
- File: `omega_core.py`

---

## Confronto con architetture esistenti

| Caratteristica | Transformer classico | NEX-Dynamic |
|---|---|---|
| Parametri | 1B+ per buone prestazioni | 3M |
| VRAM inferenza | 2-20 GB | 20 MB |
| Memoria esterna | No (conoscenza nei pesi) | Si' (GPS infinito) |
| Apprendimento continuo | No (catastrophic forgetting) | Si' |
| Peso su disco | 2-20 GB | 12 MB |

---

## Training italiano

Corpus da 57.3 MB:
- Wikipedia italiano: 47.7 MB
- Dialoghi opus en-it: 2.4 MB
- Istruzioni camoscio: 2.4 MB
- Domande SQuAD-IT: 2.4 MB
- Libri opus_books: 2.4 MB

Tecnica: TBPTT (Truncated Backpropagation Through Time) con chunk da 16 step,
batch size 32, sequence length 128, LR 3e-5.
