# NEX-Dynamic

**Architettura neurale originale — Motore piccolo + Memoria GPS esterna infinita**

Autore: alien1493
Data prima implementazione: 2026-04-07

---

## Cos'e' NEX-Dynamic

NEX-Dynamic e' un'architettura neurale originale basata su un principio diverso dai transformer classici:

> Un motore piccolo (~3M parametri) con una memoria esterna GPS infinita su disco,
> invece di un modello grande che contiene tutta la conoscenza nei pesi.

Come il cervello umano: un motore compatto che recupera i ricordi rilevanti dal disco quando serve, elabora, poi salva il nuovo ricordo. La conoscenza cresce all'infinito senza riaddestrare il motore.

---

## Caratteristiche

- **3M parametri** addestrabili (vs 1B+ dei transformer classici)
- **~20MB VRAM** in inferenza (vs 2-20GB di GPT/LLaMA)
- **Memoria GPS esterna infinita** su disco — cresce senza limiti
- **Apprendimento continuo** senza catastrophic forgetting
- **Espansione/compressione dinamica** — piu' neuroni quando serve, poi torna a riposo
- Peso checkpoint su disco: **~12MB**

---

## Confronto

| Modello | Parametri | VRAM inferenza | Memoria esterna |
|---|---|---|---|
| **NEX-Dynamic** | **3M** | **~20MB** | **Si' (infinita)** |
| Gemini Nano | 1,800M | ~1.5GB | No |
| Llama 3.2 1B | 1,000M | ~2GB | No |
| GPT-2 small | 117M | ~500MB | No |

---

## Componenti

| File | Descrizione |
|---|---|
| `omega_core.py` | Architettura core: GRU, neuroni spiking, memoria associativa |
| `nex_engine.py` | Motore base NexEngine + FractalFixed (neuroni virtuali) |
| `nex_memory.py` | Sistema memoria GPS su disco (matrice + dedup + testi) |
| `nex_cpt.py` | CPT: i ricordi GPS diventano contesto di prompt |
| `nex_generate.py` | Nucleus sampling + speech cellulare UTF-8 |
| `nex_dynamic.py` | Sistema completo: espansione / elaborazione / compressione / `generate()` |
| `nex_gguf.py` | Export/import GGUF (contenitore; runtime resta NEX) |
| `train_italian.py` | Training TBPTT su corpus italiano (57MB) |
| `NexDynamic_IT.py` | Interfaccia conversazionale italiana |
| `test_nex.py` | Test di generazione (richiede checkpoint) |
| `test_nex_core.py` | Test misurabili GPS / CPT / UTF-8 (senza checkpoint) |

---

## Avvio rapido

```bash
# Installa dipendenze
pip install -r requirements.txt

# Test core (GPS, CPT, UTF-8) — non serve il checkpoint
python -m unittest test_nex_core

# Addestra su italiano
python train_italian.py

# Testa la generazione
python test_nex.py

# Chat interattiva
python NexDynamic_IT.py

# Esporta i pesi in GGUF (dopo il training)
python nex_gguf.py export nex_italian_checkpoint.pt nex_italian.gguf --ftype f16
python nex_gguf.py inspect nex_italian.gguf
```

---

## Architettura

### Ciclo di vita per ogni input
1. **ESPANSIONE** - il GPS cerca i ricordi piu' rilevanti *una volta* per sequenza
2. **CPT** - i testi recuperati vengono iniettati come `Contesto: … / Domanda: … / Risposta:`
3. **ELABORAZIONE** - il motore processa usando vettore GPS + prompt grounded
4. **SPEECH CELLULARE** - `generate()` emette caratteri UTF-8 completi (niente dump `[195]`)
5. **COMPRESSIONE** - `remember_turn()` salva domanda e risposta nella memoria GPS

### FractalFixed (neuroni virtuali)
Proiezione sinusoidale con omega fisso (Random Fourier Features):
```
output = sin(x @ omega + bias)
```
8192 neuroni virtuali con costo VRAM quasi zero.

### GPSMemory
Vettori compressi salvati su disco. Recupero per cosine similarity.

---

## Training italiano

Corpus da 57.3MB:
- Wikipedia italiano: 47.7MB
- Dialoghi opus en-it: 2.4MB
- Istruzioni camoscio: 2.4MB
- Domande SQuAD-IT: 2.4MB
- Libri opus_books: 2.4MB

Tecnica: TBPTT (chunk 16 step), batch 32, seq 128, LR 3e-5.

---

## Gap vs ChatGPT (misura onesta)

NEX non e' ancora al livello di ChatGPT. I meccanismi nativi per chiudere il gap
sono CPT + GPS + speech cellulare, non un transformer piu' grande.

| Capacita' | ChatGPT | NEX oggi |
|---|---|---|
| Recupero fatti dal contesto | pesi + window | GPS + CPT (testato in `test_nex_core`) |
| Output valido (UTF-8/token) | tokenizer | speech cellulare UTF-8 |
| Multi-turno | history testuale | `remember_turn()` nella GPS |
| Fluenza / istruzioni | ~100B+ pesi | motore 3M, serve checkpoint addestrato |

Prossimo passo misurabile: addestrare il checkpoint e valutare hit-rate CPT
su un set di fatti (stesso formato `Contesto/Domanda/Risposta` del corpus).

---

## GGUF

NEX puo' scrivere e rileggere un file `.gguf` valido (magic `GGUF`, F32 / F16 / Q8_0).
**llama.cpp, LM Studio e Ollama non lo eseguono**: l'architettura `nex-dynamic`
non e' un transformer. Il runtime resta Python:

```python
from nex_dynamic import DynamicNex
nex = DynamicNex.load_gguf("nex_italian.gguf")
print(nex.generate("Ciao"))
```
