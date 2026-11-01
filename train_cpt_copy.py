#!/usr/bin/env python3
"""
SFT NEX sul formato Contesto / Domanda / Risposta (copia dal CPT).

Insegna al motore a emettere la risposta dopo `Risposta:`, sugli stessi
fatti Germinal usati per l'eval di generazione.

  python train_cpt_copy.py --smoke
  python train_cpt_copy.py --max-steps 40 --h 32 --bottleneck 64
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main(argv=None):
    p = argparse.ArgumentParser(description="SFT copia CPT (Germinal).")
    p.add_argument("--facts", default="", help="JSON fatti Germinal")
    p.add_argument("--data", default="", help="jsonl Alpaca extra (opzionale)")
    p.add_argument("--h", type=int, default=32)
    p.add_argument("--bottleneck", type=int, default=64)
    p.add_argument("--max-seq", type=int, default=192)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-steps", type=int, default=24)
    p.add_argument("--output", default="", help="Cartella HF (vuoto = non salvare)")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    if args.smoke:
        args.max_steps = 3
        args.h = 32
        args.bottleneck = 64

    from nex_engine import NexEngine
    from nex_fast import FastLanguageModel, NexSFTTrainer
    from nex_germinal import facts_to_sft, load_facts
    from nex_hf import save_hf

    data = facts_to_sft(load_facts(args.facts or None))
    if args.data:
        with open(args.data, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    print(f"[NEX] Esempi SFT copia CPT: {len(data)}")

    tmp = tempfile.mkdtemp(prefix="nex_cpt_sft_")
    folder = os.path.join(tmp, "nex-hf")
    engine = NexEngine(h=args.h, bottleneck=args.bottleneck, a=128, k=32)
    save_hf(folder, engine, max_seq_length=args.max_seq)

    model, tok = FastLanguageModel.from_pretrained(folder, max_seq_length=args.max_seq)
    model = FastLanguageModel.get_peft_model(model, r=8, lora_alpha=16)
    trainer = NexSFTTrainer(
        model, tok, data,
        max_seq_length=args.max_seq,
        lr=args.lr,
    )
    loss = trainer.train(max_steps=args.max_steps)
    print(f"[NEX] SFT copia CPT loss={loss:.4f}")
    if args.output:
        model.save_pretrained(args.output, merge=True)
        print(f"[NEX] Salvato {args.output}")
    if loss != loss:
        print("[!] loss NaN", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
