#!/usr/bin/env python3
"""
Win-rate di generazione aperta: GPS vuota, corpus CPT compilato.

ChatGPT risponde da pesi. NEX deve rispondere dal corpus SFT compilato
in SpeechMemory, e astenersi se il fatto non c'e'. Il motore neurale a
pesi casuali e' la baseline (atteso ~0).

  python eval_open_winrate.py
  python eval_open_winrate.py --json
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
    p = argparse.ArgumentParser(description="Win-rate open-speech (GPS vuota).")
    p.add_argument("--data", default="", help="JSON open QA (default: data/open_qa_it.json)")
    p.add_argument("--h", type=int, default=32)
    p.add_argument("--bottleneck", type=int, default=64)
    p.add_argument("--min-open-hit", type=float, default=0.8)
    p.add_argument("--min-win", type=float, default=0.8)
    p.add_argument("--min-abstain", type=float, default=1.0)
    p.add_argument("--json", action="store_true", dest="as_json")
    args = p.parse_args(argv)

    import torch
    from nex_dynamic import DynamicNex
    from nex_open import (
        evaluate_open_winrate,
        format_open_report,
        load_open_qa,
        load_open_sft,
    )

    payload = load_open_qa(args.data or None)
    tmp = tempfile.mkdtemp(prefix="nex_openwin_")
    nex = DynamicNex(
        device=torch.device("cpu"),
        memory_path=tmp,
        h=args.h,
        bottleneck=args.bottleneck,
        top_k=3,
    )
    compiled = nex.compile_speech(load_open_sft(args.data or None))
    result = evaluate_open_winrate(nex, data=payload)
    result["compiled"] = compiled
    result["gps"] = len(nex.memory)

    if args.as_json:
        slim = {
            "compiled": compiled,
            "gps": result["gps"],
            "metrics": result["metrics"],
            "rows": [
                {k: v for k, v in row.items() if k != "neural_output"}
                for row in result["rows"]
            ],
            "unknown": result["unknown"],
        }
        print(json.dumps(slim, ensure_ascii=False, indent=2))
    else:
        print(f"[Open] Esempi compilati: {compiled}  GPS={len(nex.memory)}")
        print(format_open_report(result))
        print()
        print("Gap vs ChatGPT: il corpus CPT copre le parafrasi tenute fuori")
        print("dalla GPS. La fluenza lunga (paragrafi, ragionamento) resta sul")
        print("motore 3M / SFT italiano a scala.")

    m = result["metrics"]
    ok = (
        m["open_hit"] >= args.min_open_hit
        and m["win_rate"] >= args.min_win
        and m["abstain_unknown"] >= args.min_abstain
        and result["gps"] == 0
    )
    if not ok:
        print(
            f"[!] open_hit={m['open_hit']:.0%} win={m['win_rate']:.0%} "
            f"abstain={m['abstain_unknown']:.0%} gps={result['gps']}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
