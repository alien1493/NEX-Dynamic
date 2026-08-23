import sys
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import torch
import torch.nn.functional as F
import numpy as np
import os
import json

DEDUP_THRESHOLD = 0.995


class MemorySlot:
    """Un singolo ricordo: vettore + metadati"""
    def __init__(self, vector, tag="", context=""):
        self.vector  = vector        # tensore float32 normalizzato
        self.tag     = tag           # etichetta testuale
        self.context = context       # testo originale che ha generato il ricordo


class GPSMemory:
    """
    Memoria esterna con GPS topologico.

    Funzionamento:
    - Ogni ricordo ha coordinate nello spazio vettoriale
    - Concetti simili stanno vicini (similarita' coseno)
    - La memoria cresce su disco senza toccare la VRAM
    - Il GPS trova i ricordi piu' rilevanti per il contesto corrente
    - I testi (context) sono cittadini di prima classe: servono al CPT
    """

    def __init__(self, dim=256, path="nex_memory_store",
                 dedup_threshold=DEDUP_THRESHOLD):
        self.dim      = dim
        self.path     = path
        self.dedup_threshold = dedup_threshold
        self.matrix   = None  # (N, dim) CPU — matmul unico invece di lista
        self.tags     = []
        self.contexts = []
        os.makedirs(path, exist_ok=True)
        self._load()

    # ------------------------------------------------------------------
    # Vista compatibile: .vectors come lista di tensori
    # ------------------------------------------------------------------

    @property
    def vectors(self):
        if self.matrix is None:
            return []
        return [self.matrix[i] for i in range(self.matrix.size(0))]

    def __len__(self):
        return 0 if self.matrix is None else int(self.matrix.size(0))

    # ------------------------------------------------------------------
    # Salvataggio e caricamento su disco
    # ------------------------------------------------------------------

    def _load(self):
        vpath = os.path.join(self.path, "vectors.npy")
        mpath = os.path.join(self.path, "meta.json")
        if os.path.exists(vpath) and os.path.exists(mpath):
            arr = np.load(vpath)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            self.matrix = torch.tensor(arr, dtype=torch.float32)
            with open(mpath, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            self.tags     = list(meta.get("tags", []))
            self.contexts = list(meta.get("contexts", []))
            n = len(self)
            self.tags = self.tags[:n]
            self.contexts = self.contexts[:n]
            while len(self.tags) < n:
                self.tags.append("")
            while len(self.contexts) < n:
                self.contexts.append("")
            print(f"[GPS] Caricati {n} ricordi da disco.")
        else:
            print("[GPS] Memoria vuota — nessun ricordo salvato.")

    def save(self):
        if self.matrix is None or len(self) == 0:
            return
        arr = self.matrix.detach().cpu().numpy()
        np.save(os.path.join(self.path, "vectors.npy"), arr)
        with open(os.path.join(self.path, "meta.json"), 'w', encoding='utf-8') as f:
            json.dump({"tags": self.tags, "contexts": self.contexts}, f, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Scrittura di un nuovo ricordo
    # ------------------------------------------------------------------

    def write(self, vector, tag="", context=""):
        """
        Salva un nuovo ricordo. Se esiste gia' un vicino quasi identico
        (coseno >= dedup_threshold) aggiorna tag/testo e non cresce.
        Ritorna True se e' stato aggiunto un slot nuovo.
        """
        v = F.normalize(vector.detach().cpu().float().view(1, -1), dim=-1)
        if v.size(-1) != self.dim:
            # Adatta: taglia o pad per non rompere la matrice
            if v.size(-1) > self.dim:
                v = F.normalize(v[:, :self.dim], dim=-1)
            else:
                pad = torch.zeros(1, self.dim)
                pad[:, :v.size(-1)] = v
                v = F.normalize(pad, dim=-1)

        if self.matrix is not None and len(self) > 0:
            sims = (self.matrix @ v.t()).squeeze(-1)
            best = int(torch.argmax(sims).item())
            if float(sims[best].item()) >= self.dedup_threshold:
                if tag:
                    self.tags[best] = tag
                if context:
                    self.contexts[best] = context
                self.matrix[best] = v.squeeze(0)
                return False

        if self.matrix is None:
            self.matrix = v
        else:
            self.matrix = torch.cat([self.matrix, v], dim=0)
        self.tags.append(tag)
        self.contexts.append(context)
        return True

    # ------------------------------------------------------------------
    # GPS: trova i ricordi piu' rilevanti
    # ------------------------------------------------------------------

    def navigate(self, query_vector, top_k=5, min_sim=None):
        """
        GPS: dato un vettore query, restituisce i top_k ricordi piu' vicini.
        Ritorna: lista di {sim, tag, context, vector, index}
        """
        if self.matrix is None or len(self) == 0:
            return []

        q = F.normalize(query_vector.detach().cpu().float().view(1, -1), dim=-1)
        if q.size(-1) != self.dim:
            if q.size(-1) > self.dim:
                q = F.normalize(q[:, :self.dim], dim=-1)
            else:
                pad = torch.zeros(1, self.dim)
                pad[:, :q.size(-1)] = q
                q = F.normalize(pad, dim=-1)

        sims = (self.matrix @ q.t()).squeeze(-1)
        k = min(top_k, len(self))
        topk_vals, topk_idx = torch.topk(sims, k)

        results = []
        for sim, idx in zip(topk_vals.tolist(), topk_idx.tolist()):
            if min_sim is not None and sim < min_sim:
                continue
            results.append({
                "sim":     sim,
                "tag":     self.tags[idx],
                "context": self.contexts[idx],
                "vector":  self.matrix[idx],
                "index":   idx,
            })
        return results

    # ------------------------------------------------------------------
    # Compressione: salva quello che il motore ha imparato
    # ------------------------------------------------------------------

    def compress_and_store(self, hidden_state, tag="", context=""):
        """
        Dopo che il motore ha elaborato un contesto,
        comprime lo stato interno e lo salva come ricordo.
        """
        added = self.write(hidden_state, tag=tag, context=context)
        verb = "Ricordo salvato" if added else "Ricordo aggiornato (dedup)"
        print(f"[GPS] {verb}: '{tag[:40]}' ({len(self)} totali)")
        return added

    def stats(self):
        print(f"[GPS] Ricordi totali : {len(self)}")
        if self.matrix is not None and len(self) > 0:
            print(f"[GPS] Dim vettori    : {self.matrix.size(1)}")
            if len(self) > 1:
                sims = self.matrix @ self.matrix.t()
                mask = ~torch.eye(len(self), dtype=torch.bool)
                avg_sim = sims[mask].mean().item()
                print(f"[GPS] Similarita' media tra ricordi: {avg_sim:.4f}")
                print(f"      (0=tutti diversi, 1=tutti uguali)")
