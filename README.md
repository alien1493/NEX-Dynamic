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
| `nex_memory.py` | Sistema memoria GPS su disco (matrice + dedup + GPS ibrido) |
| `nex_gps_lex.py` | Recupero lessicale (parole + trigrammi, niente transformer) |
| `nex_germinal.py` | Semina fatti e hit-rate CPT su parafrasi |
| `nex_cpt.py` | CPT: i ricordi GPS diventano contesto di prompt |
| `nex_copy.py` | Copia cellulare: generate() emette la risposta dal testo GPS |
| `nex_open.py` | Speech CPT aperta: corpus SFT quando la GPS e' vuota + astensione |
| `nex_generate.py` | Nucleus sampling + speech cellulare UTF-8 |
| `nex_dynamic.py` | Sistema completo: espansione / elaborazione / compressione / `generate()` |
| `nex_hf.py` | Cartella HuggingFace (config + tokenizer byte + pesi) |
| `nex_fast.py` | FastLanguageModel / LoRA / SFT (API Unsloth, runtime NEX) |
| `train_unsloth.py` | Script SFT Alpaca + LoRA + export GGUF |
| `train_italian.py` | Training TBPTT su corpus italiano (57MB) |
| `NexDynamic_IT.py` | Interfaccia conversazionale italiana |
| `test_nex.py` | Test di generazione (richiede checkpoint) |
| `test_nex_core.py` | Test misurabili GPS / CPT / UTF-8 / Germinal / open-speech |
| `eval_cpt_hitrate.py` | Hit-rate CPT su parafrasi (`data/germinal_facts.json`) |
| `eval_generation_hitrate.py` | Hit-rate di **generazione** (copia dal CPT, stessi fatti) |
| `eval_open_winrate.py` | Win-rate su domande **non** in GPS (`data/open_qa_it.json`) |
| `train_cpt_copy.py` | SFT Contesto/Domanda/Risposta sui fatti Germinal |
| `train_open_cpt.py` | SFT nativo sul corpus italiano aperto (fuori dalla GPS) |

---

## Avvio rapido

```bash
# Installa dipendenze
pip install -r requirements.txt

# Test core (GPS, CPT, UTF-8, Germinal, open-speech) — non serve il checkpoint
python -m unittest test_nex_core

# Hit-rate CPT su parafrasi (fatti seminati, no checkpoint)
python eval_cpt_hitrate.py

# Hit-rate di generazione: generate() deve copiare la risposta dal GPS
python eval_generation_hitrate.py

# Win-rate aperto: GPS vuota, corpus CPT compilato vs motore neurale
python eval_open_winrate.py

# SFT sul formato Contesto/Domanda/Risposta (copia CPT)
python train_cpt_copy.py --smoke

# SFT nativo sul corpus italiano aperto (non piantato in GPS)
python train_open_cpt.py --smoke

# Addestra su italiano
python train_italian.py

# Testa la generazione
python test_nex.py

# Chat interattiva
python NexDynamic_IT.py

# Esporta i pesi in GGUF (dopo il training)
python nex_gguf.py export nex_italian_checkpoint.pt nex_italian.gguf --ftype f16
python nex_gguf.py inspect nex_italian.gguf

# Addestra come Unsloth (Alpaca + LoRA) — NON usa il pacchetto unsloth
python train_unsloth.py --smoke
python train_unsloth.py --model nex-hf --max-steps 100 --lora-r 16
```

---

## Architettura

### Ciclo di vita per ogni input
1. **ESPANSIONE** - il GPS cerca i ricordi piu' rilevanti *una volta* per sequenza
2. **CPT** - i testi recuperati vengono iniettati come `Contesto: … / Domanda: … / Risposta:`
3. **ELABORAZIONE** - il motore processa usando vettore GPS + prompt grounded
4. **COPIA CELLULARE** - se il ricordo e' utile, `generate()` emette lo span/fatto GPS (UTF-8)
5. **SPEECH APERTA** - se la GPS non copre, `SpeechMemory` legge il corpus CPT compilato
6. **ASTENSIONE** - domanda di fatto senza hit GPS/corpus: `Non ho questo fatto in memoria.`
7. **SPEECH NEURALE** - fallback: nucleus sampling a byte (saluti / non-domande)
8. **COMPRESSIONE** - `remember_turn()` salva domanda e risposta nella memoria GPS

### FractalFixed (neuroni virtuali)
Proiezione sinusoidale con omega fisso (Random Fourier Features):
```
output = sin(x @ omega + bias)
```
8192 neuroni virtuali con costo VRAM quasi zero.

### GPSMemory
Vettori compressi salvati su disco. Recupero **ibrido**: cosine sullo stato h
del motore **piu'** overlap lessicale sui testi (parole + trigrammi). Il motore
3M non e' un sentence-transformer: senza il lessico le parafrasi non trovano
il fatto. I testi GPS restano cittadini di prima classe per il CPT.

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
| Recupero per parafrasi | pesi semantici | GPS ibrido lessico+vettore (`eval_cpt_hitrate.py`) |
| Copia della risposta dal contesto | attenzione sui pesi | copia cellulare GPS (`eval_generation_hitrate.py`) |
| Output valido (UTF-8/token) | tokenizer | speech cellulare UTF-8 |
| Multi-turno | history testuale | `remember_turn()` nella GPS |
| Domande non in GPS (training) | ~100B+ pesi | SpeechMemory CPT (`eval_open_winrate.py`) |
| Fatto sconosciuto | spesso allucina | astensione misurata (non rumore) |
| Fluenza lunga / ragionamento | pesi + CoT | motore 3M: SFT nativo avviato (`train_open_cpt.py`), non ancora al livello ChatGPT |

Prossimo passo misurabile: SFT italiano a scala sul 3M e win-rate su
risposte *generative* (piu' di uno span), non solo copia dal corpus compilato.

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

---

## Training stile Unsloth

Unsloth ufficiale (`from unsloth import FastLanguageModel`) addestra solo
Llama / Mistral / Qwen / Gemma. **NEX non e' un transformer**: quel pacchetto
rifiuta `nex-dynamic`.

Lo script `train_unsloth.py` replica la stessa API e lo stesso dataset Alpaca
(`instruction`, `input`, `output`) sul motore NEX, con LoRA e export HF/GGUF:

```python
from nex_fast import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained("nex-hf", max_seq_length=128)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16)

# oppure: python train_unsloth.py --model nex-hf --data tuo.jsonl
```

Cartella HuggingFace (`nex-hf/`): `config.json` + tokenizer a byte + `pytorch_model.bin`.
Creala con `python nex_hf.py nex-hf --gguf nex_italian.gguf`.
