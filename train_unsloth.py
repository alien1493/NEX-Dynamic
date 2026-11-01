#!/usr/bin/env python3
"""
Addestramento NEX con API Unsloth (Alpaca + LoRA + export GGUF/HF).

Unsloth ufficiale NON supporta nex-dynamic. Questo script e' il sostituto
nativo: stessi campi dataset (instruction/input/output), LoRA, max_seq_length.

Esempio:
  python train_unsloth.py --model nex-hf --max-steps 50 --lora-r 16
  python train_unsloth.py --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


SMOKE_DATA = [
    {"instruction": "Chi sei?", "input": "", "output": "Sono NEX-Dynamic, motore piccolo con memoria GPS."},
    {"instruction": "Qual e la capitale d'Italia?", "input": "", "output": "Roma."},
    {"instruction": "Cos'e NEX?", "input": "", "output": "Un motore da 3 milioni di parametri con memoria esterna infinita."},
    {"instruction": "Completa", "input": "Il sole e", "output": "una stella."},
    {"instruction": "Rispondi in italiano", "input": "Come stai?", "output": "Sto bene, pronto ad imparare."},
]


def _load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _load_dataset(args):
    if args.smoke or not args.data:
        print("[NEX] Dataset built-in (smoke Alpaca italiano).")
        return SMOKE_DATA
    if args.data.endswith(".jsonl"):
        return _load_jsonl(args.data)
    if args.data.endswith(".json"):
        with open(args.data, encoding="utf-8") as f:
            raw = json.load(f)
        return raw if isinstance(raw, list) else raw.get("data", [])
    # HuggingFace datasets, stesso formato Unsloth
    from datasets import load_dataset
    ds = load_dataset(args.data, split=args.split)
    rows = []
    for row in ds:
        rows.append({
            "instruction": row.get("instruction", row.get("prompt", "")),
            "input": row.get("input", ""),
            "output": row.get("output", row.get("response", row.get("completion", ""))),
        })
        if args.max_samples and len(rows) >= args.max_samples:
            break
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="SFT NEX stile Unsloth (LoRA + Alpaca).")
    p.add_argument("--model", default="nex-hf", help="Cartella HF, .gguf, o nome")
    p.add_argument("--data", default="", help="jsonl/json Alpaca oppure dataset HF")
    p.add_argument("--split", default="train")
    p.add_argument("--max-seq", type=int, default=128)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--output", default="nex-lora")
    p.add_argument("--gguf-out", default="nex_italian.gguf")
    p.add_argument("--full-finetune", action="store_true", help="Senza LoRA, tutti i pesi")
    p.add_argument("--smoke", action="store_true", help="3 step su 5 esempi, per verifica")
    args = p.parse_args(argv)

    try:
        import unsloth  # noqa: F401
        print("[!] Pacchetto unsloth trovato, ma non supporta nex-dynamic. Uso nex_fast.")
    except ImportError:
        pass

    from nex_fast import FastLanguageModel, NexSFTTrainer
    from nex_hf import export_from_source

    if args.model == "nex-hf" and not os.path.isdir("nex-hf"):
        src = "nex_italian.gguf" if os.path.isfile("nex_italian.gguf") else None
        print("[NEX] Creo cartella HuggingFace nex-hf/ ...")
        export_from_source("nex-hf", gguf_path=src, max_seq_length=args.max_seq)

    if args.smoke:
        args.max_steps = 3
        args.lora_r = 8

    model, tokenizer = FastLanguageModel.from_pretrained(
        args.model, max_seq_length=args.max_seq,
    )
    if not args.full_finetune:
        model = FastLanguageModel.get_peft_model(
            model, r=args.lora_r, lora_alpha=args.lora_alpha,
        )

    data = _load_dataset(args)
    trainer = NexSFTTrainer(
        model, tokenizer, data,
        max_seq_length=args.max_seq,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    trainer.train(max_steps=args.max_steps)
    model.save_pretrained(args.output, merge=True)
    if args.gguf_out:
        model.save_gguf(args.gguf_out, ftype="f16")
    print("[OK] Training NEX (API Unsloth) completato.")
    print(f"     HF:   {args.output}")
    if args.gguf_out:
        print(f"     GGUF: {args.gguf_out}")


if __name__ == "__main__":
    main()
