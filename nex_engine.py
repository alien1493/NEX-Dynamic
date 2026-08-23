import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
import torch.nn.functional as F
from omega_core import GatedNEXCell

class FractalFixed(nn.Module):
    """
    Neuroni virtuali con omega FISSO (Random Fourier Features).
    Costa pochissima VRAM perche' omega non e' addestrabile.
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.register_buffer('omega', torch.randn(in_features, out_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return torch.sin(x @ self.omega + self.bias)


class NexEngine(nn.Module):
    """
    Motore base ~1M parametri.
    Piccolo, veloce, sempre in VRAM.
    Puo' ricevere contesto extra dalla memoria GPS (espansione dinamica).
    """
    def __init__(self, vocab_size=256, emb_dim=128, h=256, k=128,
                 a=1024, bottleneck=8192):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.h   = h
        self.k   = k
        self.a   = a
        self.bottleneck = bottleneck
        self.emb = nn.Embedding(vocab_size, emb_dim)

        # Cella GRU + memoria associativa (da omega_core)
        self.cell = GatedNEXCell(emb_dim, h, k, addr_dim=a)

        # Neuroni virtuali fissi (leggeri)
        self.virtual_neurons = FractalFixed(h, bottleneck)

        # Layer di output
        self.fc = nn.Linear(bottleneck, vocab_size)

        # Layer di fusione contesto GPS: fonde h con il contesto recuperato
        # dalla memoria prima di passare ai neuroni virtuali
        self.context_gate = nn.Sequential(
            nn.Linear(h + h, h),
            nn.Sigmoid()
        )

    def forward_step(self, byte_idx, h_state, table, memory_context=None):
        """
        Un singolo step di elaborazione.
        memory_context: vettore dalla memoria GPS (opzionale)
        """
        x = self.emb(byte_idx)
        _, h_new, table, _, _ = self.cell(x, h_state, table)

        # Se abbiamo contesto dalla memoria GPS, lo fondiamo con h
        if memory_context is not None:
            mc = memory_context.to(h_new.device)
            # Gate: decide quanto del contesto GPS usare
            gate_input = torch.cat([h_new, mc], dim=-1)
            gate       = self.context_gate(gate_input)
            h_new      = gate * h_new + (1 - gate) * mc

        return h_new, table

    def predict(self, h_state):
        """Dato lo stato interno, predice il prossimo byte."""
        v = self.virtual_neurons(h_state)
        return self.fc(v)

    def forward_sequence(self, input_ids, memory_context=None):
        """
        Sequenza batched stile causal LM.
        input_ids: [B, T] → logits [B, T, vocab]
        logits[:, t] predice il byte successivo a input_ids[:, t].
        """
        h = None
        table = None
        logits = []
        for t in range(input_ids.size(1)):
            h, table = self.forward_step(input_ids[:, t], h, table, memory_context)
            logits.append(self.predict(h))
        return torch.stack(logits, dim=1)

    def param_count(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        buffers   = sum(b.numel() for b in self.buffers())
        return total, trainable, buffers
