#!/usr/bin/env python3
"""
Misura hit-rate di generazione su fatti Germinal (parafrasi).

Il retrieve CPT mette il fatto nel prompt. Questo script misura se
generate() emette la risposta (copia cellulare dal GPS), non rumore.

  python eval_generation_hitrate.py
  python eval_generation_hitrate.py --json
  python eval_generation_hitrate.py --copy false   # baseline neurale (atteso ~0)
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _copy_flag(raw):
    text = str(raw).strip().lower()
    if text in ("false", "0", "no", "off", "neural"):
        return False
    if text in ("true", "1", "yes", "on"):
        return True
    return "auto"


def main(argv=None):
    p = argparse.ArgumentParser(description="Hit-rate generazione Germinal.")
    p.add_argument("--facts", default="", help="JSON fatti (default: data/germinal_facts.json)")
    p.add_argument("--h", type=int, default=32)
    p.add_argument("--bottleneck", type=int, default=64)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--copy", default="auto",
                   help="auto|true|false — false = solo motore neurale")
    p.add_argument("--min-hit", type=float, default=0.8,
                   help="Soglia minima hit generazione (exit 1 se sotto).")
    p.add_argument("--json", action="store_true", dest="as_json")
    args = p.parse_args(argv)

    import torch
    from nex_dynamic import DynamicNex
    from nex_germinal import (
        evaluate_generation, format_generation_report, load_facts, seed_facts,
    )

    copy = _copy_flag(args.copy)
    facts = load_facts(args.facts or None)
    tmp = tempfile.mkdtemp(prefix="nex_genhit_")
    nex = DynamicNex(
        device=torch.device("cpu"),
        memory_path=tmp,
        h=args.h,
        bottleneck=args.bottleneck,
        top_k=args.top_k,
    )
    planted = seed_facts(nex, facts)
    result = evaluate_generation(nex, facts=facts, copy=copy, temperature=0.0)
    result["planted"] = planted
    result["copy"] = copy

    if args.as_json:
        slim = {
            "planted": planted,
            "copy": copy,
            "metrics": result["metrics"],
            "rows": [
                {k: v for k, v in row.items() if k != "copied_span"}
                for row in result["rows"]
            ],
        }
        print(json.dumps(slim, ensure_ascii=False, indent=2))
    else:
        print(f"[Germinal] Fatti piantati: {planted}/{len(facts)}  copy={copy!r}")
        print(format_generation_report(result))
        print()
        print("Gap vs ChatGPT: la copia GPS chiude il retrieve→speech.")
        print("La fluenza aperta (risposte non extractive, senza fatto in GPS)")
        print("resta sul checkpoint 3M / SFT Contesto-Domanda-Risposta.")

    hit = result["metrics"].get("hit", 0.0)
    # Senza copia il motore a pesi casuali deve fallire: non alzare la soglia.
    threshold = args.min_hit if copy else 0.0
    if hit < threshold:
        print(f"[!] generation hit {hit:.0%} < soglia {threshold:.0%}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
