"""
Formato HuggingFace per NEX (cartella stile Unsloth: config + tokenizer + pesi).

Unsloth ufficiale (`from unsloth import FastLanguageModel`) NON carica
nex-dynamic: accetta solo Llama/Mistral/Qwen/Gemma. Per addestrare usa
`from nex_fast import FastLanguageModel` e `python train_unsloth.py`.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from nex_engine import NexEngine
from nex_gguf import engine_config, infer_engine_config

CONFIG_NAME = "config.json"
TOKENIZER_NAME = "tokenizer.json"
WEIGHTS_NAME = "pytorch_model.bin"


class NexByteTokenizer:
    """Tokenizer a byte (vocab 256), allineato al motore NEX."""

    def __init__(self, max_length=128):
        self.vocab_size = 256
        self.pad_token_id = 0
        self.eos_token_id = 10  # newline, stesso stop della generazione
        self.bos_token_id = None
        self.max_length = max_length
        self.padding_side = "right"

    def encode(self, text, add_eos=False, max_length=None, truncation=True):
        ids = list((text or "").encode("utf-8", errors="ignore"))
        if add_eos:
            ids.append(self.eos_token_id)
        limit = max_length or self.max_length
        if truncation and limit and len(ids) > limit:
            ids = ids[:limit]
        return ids

    def decode(self, ids, skip_special_tokens=True):
        raw = []
        for i in ids:
            b = int(i) & 0xFF
            if skip_special_tokens and b == self.pad_token_id:
                continue
            raw.append(b)
        return bytes(raw).decode("utf-8", errors="replace")

    def __call__(self, text, max_length=None, truncation=True, padding="max_length",
                 return_tensors="pt"):
        ids = self.encode(text, max_length=max_length, truncation=truncation)
        length = max_length or self.max_length
        if padding == "max_length" and length:
            ids = ids + [self.pad_token_id] * max(0, length - len(ids))
            ids = ids[:length]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def save_pretrained(self, folder):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, TOKENIZER_NAME), "w", encoding="utf-8") as f:
            json.dump({
                "model": "bytes",
                "vocab_size": self.vocab_size,
                "pad_token_id": self.pad_token_id,
                "eos_token_id": self.eos_token_id,
                "max_length": self.max_length,
            }, f, indent=2)
        with open(os.path.join(folder, "tokenizer_config.json"), "w", encoding="utf-8") as f:
            json.dump({
                "tokenizer_class": "NexByteTokenizer",
                "model_max_length": self.max_length,
                "pad_token": "<pad>",
                "eos_token": "\\n",
            }, f, indent=2)

    @classmethod
    def from_pretrained(cls, folder):
        path = os.path.join(folder, TOKENIZER_NAME)
        max_length = 128
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                meta = json.load(f)
            max_length = int(meta.get("max_length", 128))
        return cls(max_length=max_length)


def config_dict(engine, max_seq_length=128):
    cfg = engine_config(engine)
    cfg.update({
        "model_type": "nex-dynamic",
        "architectures": ["NexForCausalLM"],
        "max_seq_length": int(max_seq_length),
        "torch_dtype": "float16",
        "unsloth": False,
        "train_entry": "python train_unsloth.py --model ./nex-hf",
        "note": "Unsloth ufficiale non supporta questa architettura. Usa nex_fast.FastLanguageModel.",
    })
    return cfg


def save_hf(folder, engine, max_seq_length=128, dtype="float16"):
    os.makedirs(folder, exist_ok=True)
    cfg = config_dict(engine, max_seq_length=max_seq_length)
    with open(os.path.join(folder, CONFIG_NAME), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    NexByteTokenizer(max_length=max_seq_length).save_pretrained(folder)
    state = {k: v.detach().cpu() for k, v in engine.state_dict().items()}
    if dtype == "float16":
        state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
        cfg["torch_dtype"] = "float16"
        with open(os.path.join(folder, CONFIG_NAME), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    torch.save(state, os.path.join(folder, WEIGHTS_NAME))
    return folder


def load_hf(folder, device=None):
    device = device or torch.device("cpu")
    with open(os.path.join(folder, CONFIG_NAME), encoding="utf-8") as f:
        cfg = json.load(f)
    engine = NexEngine(
        vocab_size=int(cfg.get("vocab_size", 256)),
        emb_dim=int(cfg.get("emb_dim", 128)),
        h=int(cfg.get("h", 256)),
        k=int(cfg.get("k", 128)),
        a=int(cfg.get("a", 1024)),
        bottleneck=int(cfg.get("bottleneck", 8192)),
    )
    weights = os.path.join(folder, WEIGHTS_NAME)
    if not os.path.exists(weights):
        raise FileNotFoundError(f"Mancano i pesi: {weights}")
    try:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(weights, map_location="cpu")
    # float16 → float32 per training CPU stabile
    state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
    engine.load_state_dict(state)
    engine.to(device)
    tokenizer = NexByteTokenizer.from_pretrained(folder)
    tokenizer.max_length = int(cfg.get("max_seq_length", tokenizer.max_length))
    return engine, tokenizer, cfg


def export_from_source(out_dir, gguf_path=None, pt_path=None, max_seq_length=128):
    if gguf_path:
        from nex_gguf import import_gguf
        packed = import_gguf(gguf_path, device="cpu")
        engine = packed["engine"]
    elif pt_path:
        try:
            raw = torch.load(pt_path, map_location="cpu", weights_only=True)
        except TypeError:
            raw = torch.load(pt_path, map_location="cpu")
        state = raw["engine"] if isinstance(raw, dict) and "engine" in raw else raw
        engine = NexEngine(**infer_engine_config(state))
        engine.load_state_dict(state)
    else:
        engine = NexEngine()
    return save_hf(out_dir, engine, max_seq_length=max_seq_length)


def _cli(argv=None):
    p = argparse.ArgumentParser(description="Esporta NEX in cartella HuggingFace (per train_unsloth.py).")
    p.add_argument("out", nargs="?", default="nex-hf")
    p.add_argument("--gguf", default=None)
    p.add_argument("--pt", default=None)
    p.add_argument("--max-seq", type=int, default=128)
    args = p.parse_args(argv)
    path = export_from_source(args.out, gguf_path=args.gguf, pt_path=args.pt,
                              max_seq_length=args.max_seq)
    print(f"[HF] Scritto {path}")


if __name__ == "__main__":
    _cli()
