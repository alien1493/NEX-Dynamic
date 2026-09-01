"""
Export / import NEX in GGUF.

GGUF e' il contenitore di llama.cpp. NEX non e' un transformer: llama.cpp,
LM Studio e Ollama NON possono eseguire questo file. Serve il runtime NEX
(`DynamicNex.load_gguf`). Il file e' comunque un GGUF valido (magic GGUF,
ispezionabile con gguf-dump).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

try:
    from gguf import (
        GGMLQuantizationType,
        GGUFReader,
        GGUFWriter,
        LlamaFileType,
        dequantize,
        quantize,
    )
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Manca il pacchetto gguf. Installa con: pip install gguf"
    ) from exc

ARCH = "nex-dynamic"
GPS_TENSOR = "gps.vectors"

FTYPE_MAP = {
    "f32": LlamaFileType.ALL_F32,
    "f16": LlamaFileType.MOSTLY_F16,
    "q8_0": LlamaFileType.MOSTLY_Q8_0,
}


def infer_engine_config(state):
    """Ricostruisce vocab/h/k/a/bottleneck dagli shape di un state_dict."""
    emb = state["emb.weight"]
    vocab_size, emb_dim = int(emb.shape[0]), int(emb.shape[1])
    h = int(state["cell.threshold"].shape[0])
    k = int(state["cell.compress.weight"].shape[0])
    a = int(state["cell.universe.addr_gen.2.weight"].shape[0])
    bottleneck = int(state["virtual_neurons.bias"].shape[0])
    return {
        "vocab_size": vocab_size,
        "emb_dim": emb_dim,
        "h": h,
        "k": k,
        "a": a,
        "bottleneck": bottleneck,
    }


def engine_config(engine):
    return {
        "vocab_size": int(getattr(engine, "vocab_size", engine.emb.num_embeddings)),
        "emb_dim": int(getattr(engine, "emb_dim", engine.emb.embedding_dim)),
        "h": int(engine.h),
        "k": int(getattr(engine, "k", engine.cell.compress.out_features)),
        "a": int(getattr(engine, "a", engine.cell.universe.A)),
        "bottleneck": int(getattr(engine, "bottleneck", engine.fc.in_features)),
    }


def _field(reader, key, default=None):
    if key not in reader.fields:
        return default
    return reader.fields[key].contents()


def _can_q8(arr):
    return arr.ndim >= 2 and arr.shape[-1] % 32 == 0 and arr.size >= 32


def _prepare_tensor(arr, ftype):
    arr = np.ascontiguousarray(arr)
    if ftype == "f32":
        return arr.astype(np.float32, copy=False), None
    if ftype == "f16":
        return arr.astype(np.float16, copy=False), None
    if ftype == "q8_0":
        if _can_q8(arr):
            q = quantize(arr.astype(np.float32, copy=False), GGMLQuantizationType.Q8_0)
            return q, GGMLQuantizationType.Q8_0
        return arr.astype(np.float16, copy=False), None
    raise ValueError(f"ftype non supportato: {ftype}")


def _tensor_to_float32(tensor):
    data = np.array(tensor.data)
    qtype = tensor.tensor_type
    if qtype in (GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16):
        return np.array(data, dtype=np.float32)
    return np.array(dequantize(data, qtype), dtype=np.float32)


def export_gguf(path, engine, memory=None, ftype="f16", name="NEX-Dynamic",
                include_memory=True):
    """Scrive motore (+ GPS opzionale) in un file GGUF."""
    ftype = ftype.lower().replace("-", "_")
    if ftype not in FTYPE_MAP:
        raise ValueError(f"ftype deve essere uno di {sorted(FTYPE_MAP)}")

    cfg = engine_config(engine)
    writer = GGUFWriter(path, ARCH)
    writer.add_name(name)
    writer.add_description(
        "NEX-Dynamic: motore 3M + memoria GPS. Runtime: python DynamicNex.load_gguf "
        "(llama.cpp non esegue questa architettura)."
    )
    writer.add_file_type(FTYPE_MAP[ftype])
    writer.add_vocab_size(cfg["vocab_size"])
    writer.add_embedding_length(cfg["emb_dim"])
    writer.add_block_count(1)
    writer.add_tokenizer_model("bytes")
    writer.add_uint32("nex.vocab_size", cfg["vocab_size"])
    writer.add_uint32("nex.emb_dim", cfg["emb_dim"])
    writer.add_uint32("nex.h", cfg["h"])
    writer.add_uint32("nex.k", cfg["k"])
    writer.add_uint32("nex.a", cfg["a"])
    writer.add_uint32("nex.bottleneck", cfg["bottleneck"])
    writer.add_string("nex.runtime", "nex_dynamic")

    for tname, tensor in engine.state_dict().items():
        arr = tensor.detach().cpu().float().numpy()
        payload, raw_dtype = _prepare_tensor(arr, ftype)
        writer.add_tensor(tname, payload, raw_dtype=raw_dtype)

    gps_count = 0
    if include_memory and memory is not None and len(memory) > 0:
        gps_count = len(memory)
        writer.add_uint32("nex.gps.count", gps_count)
        writer.add_uint32("nex.gps.dim", int(memory.dim))
        writer.add_array("nex.gps.tags", list(memory.tags))
        writer.add_array("nex.gps.contexts", list(memory.contexts))
        mat = memory.matrix.detach().cpu().float().numpy()
        payload, raw_dtype = _prepare_tensor(mat, "f32" if ftype == "f32" else "f16")
        writer.add_tensor(GPS_TENSOR, payload, raw_dtype=raw_dtype)
    else:
        writer.add_uint32("nex.gps.count", 0)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return {"path": path, "ftype": ftype, "config": cfg, "gps_count": gps_count}


def read_gguf_meta(path):
    reader = GGUFReader(path)
    cfg = {
        "architecture": _field(reader, "general.architecture"),
        "name": _field(reader, "general.name"),
        "vocab_size": int(_field(reader, "nex.vocab_size", _field(reader, "llama.vocab_size", 256))),
        "emb_dim": int(_field(reader, "nex.emb_dim", 128)),
        "h": int(_field(reader, "nex.h", 256)),
        "k": int(_field(reader, "nex.k", 128)),
        "a": int(_field(reader, "nex.a", 1024)),
        "bottleneck": int(_field(reader, "nex.bottleneck", 8192)),
        "gps_count": int(_field(reader, "nex.gps.count", 0)),
        "tensors": [(t.name, tuple(int(x) for x in t.shape[::-1]), str(t.tensor_type))
                    for t in reader.tensors],
    }
    return cfg


def import_gguf(path, device=None):
    """
    Carica un GGUF NEX.
    Ritorna dict: engine, config, gps (None se assente).
    """
    from nex_engine import NexEngine

    device = device or torch.device("cpu")
    reader = GGUFReader(path)
    arch = _field(reader, "general.architecture")
    if arch not in (ARCH, "nex_dynamic", None):
        # Accetta comunque se i tensori NEX ci sono
        names = {t.name for t in reader.tensors}
        if "emb.weight" not in names:
            raise ValueError(f"GGUF architecture={arch!r} non e' NEX-Dynamic")

    cfg = {
        "vocab_size": int(_field(reader, "nex.vocab_size", 256)),
        "emb_dim": int(_field(reader, "nex.emb_dim", 128)),
        "h": int(_field(reader, "nex.h", 256)),
        "k": int(_field(reader, "nex.k", 128)),
        "a": int(_field(reader, "nex.a", 1024)),
        "bottleneck": int(_field(reader, "nex.bottleneck", 8192)),
    }
    engine = NexEngine(**cfg)
    state = engine.state_dict()
    gps_matrix = None
    gps_tags = list(_field(reader, "nex.gps.tags", []) or [])
    gps_contexts = list(_field(reader, "nex.gps.contexts", []) or [])

    for tensor in reader.tensors:
        arr = _tensor_to_float32(tensor)
        if tensor.name == GPS_TENSOR:
            gps_matrix = torch.from_numpy(np.ascontiguousarray(arr))
            continue
        if tensor.name not in state:
            continue
        target = state[tensor.name]
        if tuple(arr.shape) != tuple(target.shape):
            # ggml a volte inverte: prova il transpose se 2D e match inverso
            if arr.ndim == 2 and tuple(arr.shape[::-1]) == tuple(target.shape):
                arr = arr.T
            else:
                raise ValueError(
                    f"Shape mismatch {tensor.name}: gguf {arr.shape} vs model {tuple(target.shape)}"
                )
        state[tensor.name] = torch.from_numpy(np.ascontiguousarray(arr)).to(target.dtype)

    engine.load_state_dict(state)
    engine.to(device)
    engine.eval()

    gps = None
    if gps_matrix is not None and gps_matrix.numel() > 0:
        gps = {
            "matrix": gps_matrix.float(),
            "tags": gps_tags,
            "contexts": gps_contexts,
            "dim": int(_field(reader, "nex.gps.dim", gps_matrix.shape[-1])),
        }
    return {"engine": engine, "config": cfg, "gps": gps, "architecture": arch}


def apply_gps(memory, gps):
    if gps is None or memory is None:
        return
    mat = gps["matrix"]
    if mat.dim() == 1:
        mat = mat.view(1, -1)
    memory.matrix = mat.cpu()
    memory.dim = int(gps.get("dim", mat.size(-1)))
    n = mat.size(0)
    tags = list(gps.get("tags") or [])
    contexts = list(gps.get("contexts") or [])
    memory.tags = (tags + [""] * n)[:n]
    memory.contexts = (contexts + [""] * n)[:n]


def export_checkpoint(pt_path, gguf_path, ftype="f16"):
    """Converte un .pt NEX (state_dict) in GGUF."""
    from nex_engine import NexEngine

    try:
        raw = torch.load(pt_path, map_location="cpu", weights_only=True)
    except TypeError:
        raw = torch.load(pt_path, map_location="cpu")
    state = raw["engine"] if isinstance(raw, dict) and "engine" in raw else raw
    cfg = infer_engine_config(state)
    engine = NexEngine(**cfg)
    engine.load_state_dict(state)
    return export_gguf(gguf_path, engine, ftype=ftype)


def _cli(argv=None):
    p = argparse.ArgumentParser(
        description="Esporta/importa NEX-Dynamic in GGUF (runtime NEX, non llama.cpp)."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("export", help="checkpoint.pt → modello.gguf")
    e.add_argument("checkpoint")
    e.add_argument("gguf")
    e.add_argument("--ftype", default="f16", choices=sorted(FTYPE_MAP))

    i = sub.add_parser("import", help="modello.gguf → checkpoint.pt")
    i.add_argument("gguf")
    i.add_argument("--out", required=True)

    s = sub.add_parser("inspect", help="mostra metadati GGUF")
    s.add_argument("gguf")

    args = p.parse_args(argv)
    if args.cmd == "export":
        info = export_checkpoint(args.checkpoint, args.gguf, ftype=args.ftype)
        print(json.dumps({"ok": True, **{k: info[k] for k in ("path", "ftype", "gps_count")},
                          "config": info["config"]}, indent=2))
    elif args.cmd == "import":
        packed = import_gguf(args.gguf)
        torch.save(packed["engine"].state_dict(), args.out)
        print(json.dumps({"ok": True, "out": args.out, "config": packed["config"]}, indent=2))
    elif args.cmd == "inspect":
        print(json.dumps(read_gguf_meta(args.gguf), indent=2, default=str))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    _cli()
