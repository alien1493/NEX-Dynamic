"""
FastLanguageModel — API copiata da Unsloth, runtime NEX.

Unsloth ufficiale non addestra NEX. Questo modulo espone la stessa forma
(from_pretrained, get_peft_model, for_training, for_inference, SFT)
sul motore nex-dynamic + LoRA + dataset Alpaca.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from nex_cpt import format_alpaca
from nex_engine import NexEngine
from nex_hf import NexByteTokenizer, load_hf, save_hf


DEFAULT_LORA_TARGETS = "all-linear"


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=16):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.zeros(r, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale

    def merged_weight(self):
        return self.base.weight + (self.lora_B @ self.lora_A) * self.scale


def _apply_lora(module, r, alpha):
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha))
        else:
            _apply_lora(child, r, alpha)


def _merge_lora(module):
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            with torch.no_grad():
                child.base.weight.copy_(child.merged_weight())
            setattr(module, name, child.base)
        else:
            _merge_lora(child)


def lora_param_count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class FastLanguageModel:
    """Drop-in parziale di unsloth.FastLanguageModel per NEX."""

    def __init__(self, engine, tokenizer, folder=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.folder = folder
        self.max_seq_length = tokenizer.max_length
        self._lora = False

    @classmethod
    def from_pretrained(cls, model_name="nex-hf", max_seq_length=128,
                        load_in_4bit=False, device=None, **kwargs):
        if load_in_4bit:
            print("[NEX] load_in_4bit ignorato: il motore e' gia' ~3M parametri.")
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model_name.endswith(".gguf") or (
            os.path.isfile(model_name) and model_name.endswith(".gguf")
        ):
            from nex_gguf import import_gguf
            packed = import_gguf(model_name, device=device)
            engine = packed["engine"]
            tokenizer = NexByteTokenizer(max_length=max_seq_length)
        elif os.path.isdir(model_name):
            engine, tokenizer, _ = load_hf(model_name, device=device)
            tokenizer.max_length = max_seq_length
        else:
            engine = NexEngine().to(device)
            tokenizer = NexByteTokenizer(max_length=max_seq_length)
            print(f"[NEX] '{model_name}' non e' una cartella HF: motore nuovo (pesi casuali).")
        engine.train()
        return cls(engine, tokenizer, folder=model_name), tokenizer

    @staticmethod
    def get_peft_model(model, r=16, lora_alpha=16, target_modules=DEFAULT_LORA_TARGETS,
                       lora_dropout=0, bias="none", use_gradient_checkpointing=False,
                       random_state=3407, **kwargs):
        torch.manual_seed(random_state)
        if not isinstance(model, FastLanguageModel):
            raise TypeError("Passa il modello restituito da FastLanguageModel.from_pretrained")
        if target_modules not in (DEFAULT_LORA_TARGETS, "all-linear", None):
            print(f"[NEX] target_modules={target_modules!r} → applico all-linear")
        _apply_lora(model.engine, r=r, alpha=lora_alpha)
        model._lora = True
        n = lora_param_count(model.engine)
        print(f"[NEX] LoRA r={r} alpha={lora_alpha} — {n:,} param addestrabili")
        return model

    @staticmethod
    def for_training(model):
        model.engine.train()
        return model

    @staticmethod
    def for_inference(model):
        model.engine.eval()
        return model

    def parameters(self):
        return (p for p in self.engine.parameters() if p.requires_grad)

    def save_pretrained(self, folder, merge=False):
        if merge and self._lora:
            _merge_lora(self.engine)
            self._lora = False
        save_hf(folder, self.engine, max_seq_length=self.max_seq_length)
        print(f"[NEX] Salvato HF in {folder}")
        return folder

    def save_gguf(self, path, ftype="f16"):
        from nex_gguf import export_gguf
        if self._lora:
            _merge_lora(self.engine)
            self._lora = False
        export_gguf(path, self.engine, ftype=ftype, include_memory=False)
        print(f"[NEX] Salvato GGUF in {path}")
        return path


def collate_alpaca(examples, tokenizer, max_length=None):
    """examples: dict instruction/input/output oppure testo gia' formattato."""
    max_length = max_length or tokenizer.max_length
    rows = []
    if isinstance(examples, dict) and "instruction" in examples:
        n = len(examples["instruction"])
        for i in range(n):
            text = format_alpaca(
                examples["instruction"][i],
                examples.get("input", [""] * n)[i],
                examples.get("output", [""] * n)[i],
            )
            rows.append(tokenizer.encode(text, add_eos=True, max_length=max_length))
    else:
        for ex in examples:
            if isinstance(ex, str):
                text = ex
            else:
                text = format_alpaca(
                    ex.get("instruction", ex.get("prompt", "")),
                    ex.get("input", ""),
                    ex.get("output", ex.get("response", "")),
                )
            rows.append(tokenizer.encode(text, add_eos=True, max_length=max_length))
    B = len(rows)
    T = max(len(r) for r in rows) if rows else 1
    T = min(max(T, 2), max_length)
    batch = torch.full((B, T), tokenizer.pad_token_id, dtype=torch.long)
    for i, r in enumerate(rows):
        seq = r[:T]
        batch[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    return batch


def sft_step(engine, input_ids, tbptt_len=16):
    """Un passo SFT. input_ids [B,T], predice il byte successivo. Mask sui pad=0."""
    engine.train()
    B, T = input_ids.shape
    h = None
    losses = []
    for t in range(T - 1):
        target = input_ids[:, t + 1]
        mask = target != 0
        h, _ = engine.forward_step(input_ids[:, t], h, None, None)
        logits = engine.predict(h)
        if mask.any():
            loss_t = F.cross_entropy(logits, target, reduction="none")
            losses.append((loss_t * mask.float()).sum() / mask.float().sum().clamp(min=1.0))
        if tbptt_len and (t + 1) % tbptt_len == 0 and h is not None:
            h = h.detach()
    if not losses:
        return torch.zeros((), device=input_ids.device, requires_grad=True)
    return torch.stack(losses).mean()


class NexSFTTrainer:
    """SFT minimale (stesso ruolo di trl.SFTTrainer negli script Unsloth)."""

    def __init__(self, model, tokenizer, train_dataset, max_seq_length=128,
                 batch_size=1, lr=2e-4, tbptt_len=16):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = list(train_dataset)
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.tbptt_len = tbptt_len
        params = [p for p in model.engine.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=lr)

    def train(self, max_steps=None, epochs=1):
        FastLanguageModel.for_training(self.model)
        n = len(self.train_dataset)
        steps = 0
        last = 0.0
        epoch_budget = epochs if max_steps is None else 10 ** 9
        for _ in range(epoch_budget):
            for i in range(0, n, self.batch_size):
                chunk = self.train_dataset[i:i + self.batch_size]
                batch = collate_alpaca(chunk, self.tokenizer, self.max_seq_length)
                batch = batch.to(next(self.model.engine.parameters()).device)
                self.opt.zero_grad()
                loss = sft_step(self.model.engine, batch, tbptt_len=self.tbptt_len)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.engine.parameters() if p.requires_grad], 1.0
                )
                self.opt.step()
                last = float(loss.detach())
                steps += 1
                if steps % 10 == 0 or steps == 1:
                    print(f"  step {steps}  loss={last:.4f}")
                if max_steps is not None and steps >= max_steps:
                    print(f"[NEX] SFT stop a {steps} step, loss={last:.4f}")
                    return last
        print(f"[NEX] SFT fine, {steps} step, loss={last:.4f}")
        return last
