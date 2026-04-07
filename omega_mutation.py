import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn.functional as F
import numpy as np

def procrustes_alignment(teacher_v, student_v):
    M = student_v.t() @ teacher_v
    U, S, V = torch.svd(M)
    Rotation_Matrix = U @ V.t()
    return Rotation_Matrix

class SymbolicAlgorithm:
    def __init__(self, formula_str):
        self.formula_str = formula_str

    def apply(self, params, grads, invariants):
        interf = invariants.get('interference', torch.tensor(0.0))
        curv = invariants.get('curvature', torch.tensor(0.0))

        with torch.no_grad():
            for p in params:
                if p.grad is None: continue
                grad = p.grad

                if "dynamic_manifold_scaling" in self.formula_str:
                    if not hasattr(p, 'alien_velocity'):
                        p.alien_velocity = torch.zeros_like(grad)
                    beta = 0.85
                    p.alien_velocity.mul_(beta).add_(grad, alpha=1 - beta)
                    curv_factor = 1.0 + torch.log1p(torch.abs(curv))
                    alien_lr = 0.05 * (torch.exp(interf)) / curv_factor
                    update = p.alien_velocity * alien_lr
                elif "adam" in self.formula_str:
                    update = grad * 0.001
                else:
                    update = grad * 0.001
                p.data -= update

class EvolutionaryDiscoveryEngine:
    def __init__(self, population_size=5):
        self.population = [
            SymbolicAlgorithm("dynamic_manifold_scaling"),
            SymbolicAlgorithm("topological_momentum"),
            SymbolicAlgorithm("curvature_adaptive_grad"),
            SymbolicAlgorithm("entropy_regularized_delta"),
            SymbolicAlgorithm("stochastic_universe_projection")
        ]
        self.fitness = [0.0] * len(self.population)
        self.current_idx = 0

    def update_fitness(self, loss):
        """Aggiorna il fitness dell'algoritmo corrente in base alla loss."""
        self.fitness[self.current_idx] = -float(loss)

    def evolve(self):
        best_idx = int(np.argmax(self.fitness))
        self.current_idx = best_idx
        winner = self.population[best_idx]
        return winner

def solve_rosetta_mapping(model, text_data, device):
    print("[**] OPERAZIONE: ROSETTA STONE ANALYTIC MAPPING (ELITE)")
    if text_data is None:
        text_data = "ciao come stai io sono l intelligenza d elite"

    target_bytes = torch.tensor(list(text_data.encode('utf-8'))).to(device)
    model.eval()
    X_list = []

    with torch.no_grad():
        h = None; table = None; write_idx = None; filled = None
        for b in target_bytes:
            x = torch.tensor([[b]]).to(device)
            emb_x = model.emb(x[:, 0])
            _, h, table, write_idx, filled = model.cell(emb_x, h, table, write_idx=write_idx, filled=filled)
            v_features = model.virtual_neurons(h)
            X_list.append(v_features.clone())

    X = torch.cat(X_list, dim=0)
    Y = F.one_hot(target_bytes, num_classes=256).float()
    print("[*] Risoluzione del sistema lineare per Elite...")
    XTX = X.t() @ X
    eye = torch.eye(XTX.size(0)).to(device) * 1e-4
    W_t = torch.linalg.solve(XTX + eye, X.t() @ Y)
    W = W_t.t()

    with torch.no_grad():
        model.fc.weight.copy_(W)
        model.fc.bias.zero_()
    print("[OK] Allineamento Rosetta (Elite) completato.")
