#!/usr/bin/env python3
"""
SFT NEX sul corpus italiano aperto (Contesto / Domanda / Risposta).

I fatti Germinal restano nella GPS. Questo corpus NON viene piantato
in memoria: e' knowledge-in-SFT, lo stesso asse su cui ChatGPT risponde
senza retrieve.

  python train_open_cpt.py --smoke
  python train_open_cpt.py --max-steps 24 --h 32 --bottleneck 64
"""

from __future__ import annotations

import argparse
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main(argv=None):
    p = argparse.ArgumentParser(description="SFT corpus aperto CPT (no GPS).")
    p.add_argument("--data", default="", help="JSON open QA")
    p.add_argument("--h", type=int, default=32)
    p.add_argument("--bottleneck", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-steps", type=int, default=16)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    if args.smoke:
        args.max_steps = 2
        args.h = 32
        args.bottleneck = 64

    from nex_engine import NexEngine
    from nex_open import fit_engine_on_cpt, load_open_sft

    data = load_open_sft(args.data or None)
    print(f"[NEX] Esempi SFT aperti (solo train): {len(data)}")

    engine = NexEngine(h=args.h, bottleneck=args.bottleneck, a=128, k=32)
    loss = fit_engine_on_cpt(
        engine, data, steps=args.max_steps, lr=args.lr,
    )
    print(f"[NEX] SFT open CPT loss={loss:.4f}")
    if loss != loss:
        print("[!] loss NaN", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
