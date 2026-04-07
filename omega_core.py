import torch
import torch.nn as nn
import torch.nn.functional as F

class SpikeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return (input > 0.0).float()
    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input = grad_input * 0.3 * torch.exp(-torch.abs(input) * 2.0)
        return grad_input

spike = SpikeFunction.apply

class TopologicalAddressTable(nn.Module):
    def __init__(self, addr_dim=4096, content_dim=256, max_entries=500):
        super().__init__()
        self.addr_dim = addr_dim
        self.content_dim = content_dim
        self.max_entries = max_entries

    def write(self, address, content, table):
        entry = torch.cat([address, content], dim=-1).unsqueeze(1)
        if table is None:
            return entry
        table = torch.cat([table, entry], dim=1)
        # FIX: evita crescita illimitata della memoria
        if table.size(1) > self.max_entries:
            table = table[:, -self.max_entries:, :]
        return table

    def read(self, query_address, table, temperature=0.1):
        if table is None:
            return torch.zeros(query_address.size(0), self.content_dim).to(query_address.device)
        stored_addrs = table[:, :, :self.addr_dim]
        stored_contents = table[:, :, self.addr_dim:]
        sim = F.cosine_similarity(query_address.unsqueeze(1), stored_addrs, dim=-1)
        weights = F.softmax(sim / temperature, dim=-1).unsqueeze(-1)
        return torch.sum(weights * stored_contents, dim=1)

    def get_geometric_invariants(self, table):
        if table is None or table.size(1) < 2:
            return {"entropy": torch.tensor(0.0), "curvature": torch.tensor(0.0), "interference": torch.tensor(0.0)}
        stored_addrs = table[:, :, :self.addr_dim]
        norm_addrs = F.normalize(stored_addrs, p=2, dim=-1)
        variance = torch.var(norm_addrs, dim=1)
        entropy = torch.mean(torch.sum(variance, dim=-1))
        sim_matrix = torch.bmm(norm_addrs, norm_addrs.transpose(1, 2))
        interference = torch.mean(sim_matrix)
        curvature = torch.std(1.0 - sim_matrix)
        return {"entropy": entropy, "curvature": curvature, "interference": interference}

class NEX_Universe_Engine(nn.Module):
    def __init__(self, input_dim, hidden_dim, addr_dim=4096, K=16, top_k=None):
        super().__init__()
        self.H = hidden_dim
        self.A = addr_dim
        self.noise_sigma = 0.0
        self.addr_gen = nn.Sequential(
            nn.Linear(input_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, addr_dim),
            nn.Tanh()
        )
        self.memory = TopologicalAddressTable(addr_dim, hidden_dim)

    def forward(self, x, h, table, write_idx=None, filled=None, noise_sigma=None):
        combined = torch.cat([x, h], dim=-1)
        address = self.addr_gen(combined)
        new_table = self.memory.write(address, h, table)
        context = self.memory.read(address, table)
        return address, context, new_table, write_idx, filled

class GatedNEXCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, addr_dim=512, K=256, top_k=1):
        super().__init__()
        self.H = hidden_dim
        self.A = addr_dim
        self.w_h = nn.Linear(input_dim + hidden_dim, hidden_dim * 3)
        self.compress = nn.Linear(hidden_dim, latent_dim)
        self.decompress = nn.Linear(latent_dim, hidden_dim)
        self.threshold = nn.Parameter(torch.ones(hidden_dim))
        self.universe = NEX_Universe_Engine(input_dim, hidden_dim, addr_dim=addr_dim, K=K, top_k=top_k)

    def forward(self, x, h, table, write_idx=None, filled=None, **kwargs):
        if h is None:
            h = torch.zeros(x.size(0), self.H).to(x.device)
        gate_input = torch.cat([x, h], dim=-1)
        gates = self.w_h(gate_input)
        reset, update, cand = gates.chunk(3, dim=-1)
        r, z, c = torch.sigmoid(reset), torch.sigmoid(update), torch.tanh(cand)
        V = (z * h) + ((1 - z) * c)
        S = spike(V - self.threshold)
        lat = self.compress(S)
        addr, context, next_table, write_idx, filled = self.universe(x, h, table, write_idx=write_idx, filled=filled, noise_sigma=kwargs.get('noise_sigma'))
        gamma = torch.clamp(z + 0.25 * S, 0.0, 1.0)
        h_next = (1 - gamma) * h + gamma * self.decompress(lat) + 0.1 * context
        return S, h_next, next_table, write_idx, filled

class FractalWeightLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # FIX: omega deve essere (in_features, out_features) per una proiezione corretta
        # Il vecchio (out_features, 1) sommava tutto l'input perdendo ogni informazione spaziale
        self.omega = nn.Parameter(torch.randn(in_features, out_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        # FIX: proiezione lineare completa prima del sin, non somma scalare
        return torch.sin(x @ self.omega + self.bias)

class NEXFUSION_Elite(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, h=256, k=128, a=1024, K=256, bottleneck=512):
        # FIX: bottleneck default ridotto da 1.000.000 a 512
        # Con bottleneck=1M venivano usati solo i primi 256 feature → 999.744 neuroni sprecati
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.cell = GatedNEXCell(emb_dim, h, k, addr_dim=a, K=K)
        self.virtual_neurons = FractalWeightLayer(h, bottleneck)
        # FIX: fc ora usa tutti i bottleneck feature, non un sottoinsieme hardcoded di 256
        self.fc = nn.Linear(bottleneck, vocab_size)

    def forward(self, x, **kwargs):
        h = None; table = None; write_idx = None; filled = None
        for t in range(x.size(1)):
            s, h, table, write_idx, filled = self.cell(self.emb(x[:, t]), h, table, write_idx=write_idx, filled=filled, **kwargs)
        v_features = self.virtual_neurons(h)
        # FIX: rimosso [:, :256] — ora usa tutte le feature
        return self.fc(v_features)
