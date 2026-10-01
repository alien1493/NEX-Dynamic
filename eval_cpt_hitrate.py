#!/usr/bin/env python3
"""
Misura hit-rate CPT su fatti Germinal (parafrasi).

Non serve checkpoint: il lessico GPS recupera il testo, CPT lo inietta.
La generazione 3M resta un gap separato — questo script misura il recupero.

  python eval_cpt_hitrate.py
  python eval_cpt_hitrate.py --json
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


def main(argv=None):
    p = argparse.ArgumentParser(description="Hit-rate CPT Germinal (parafrasi).")
    p.add_argument("--facts", default="", help="JSON fatti (default: data/germinal_facts.json)")
    p.add_argument("--h", type=int, default=32)
    p.add_argument("--bottleneck", type=int, default=64)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--json", action="store_true", dest="as_json")
    p.add_argument("--min-hybrid-hit1", type=float, default=0.8,
                   help="Soglia minima hit@1 hybrid (exit 1 se sotto).")
    args = p.parse_args(argv)

    import torch
    from nex_dynamic import DynamicNex
    from nex_germinal import evaluate, format_report, load_facts, seed_facts

    facts = load_facts(args.facts or None)
    tmp = tempfile.mkdtemp(prefix="nex_germinal_")
    nex = DynamicNex(
        device=torch.device("cpu"),
        memory_path=tmp,
        h=args.h,
        bottleneck=args.bottleneck,
        top_k=args.top_k,
    )
    planted = seed_facts(nex, facts)
    result = evaluate(nex, facts=facts, top_k=args.top_k)
    result["planted"] = planted

    if args.as_json:
        slim = {
            "planted": planted,
            "metrics": result["metrics"],
            "rows": [
                {k: v for k, v in row.items() if k != "grounded_prompt"}
                for row in result["rows"]
            ],
        }
        print(json.dumps(slim, ensure_ascii=False, indent=2))
    else:
        print(f"[Germinal] Fatti piantati: {planted}/{len(facts)}")
        print(format_report(result))
        print()
        print("Gap vs ChatGPT: hybrid deve recuperare parafrasi; vector (solo h)")
        print("resta debole a pesi casuali. generate() copia dal GPS:")
        print("  python eval_generation_hitrate.py")

    hybrid_hit1 = result["metrics"].get("hybrid", {}).get("hit@1", 0.0)
    if hybrid_hit1 < args.min_hybrid_hit1:
        print(f"[!] hybrid hit@1 {hybrid_hit1:.0%} < soglia {args.min_hybrid_hit1:.0%}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
