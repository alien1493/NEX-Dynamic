import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import torch
import torch.nn.functional as F
import numpy as np
import os
import json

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
    """

    def __init__(self, dim=256, path="nex_memory_store"):
        self.dim      = dim
        self.path     = path
        self.vectors  = []   # lista di tensori (in RAM, non VRAM)
        self.tags     = []
        self.contexts = []
        os.makedirs(path, exist_ok=True)
        self._load()

    # ------------------------------------------------------------------
    # Salvataggio e caricamento su disco
    # ------------------------------------------------------------------

    def _load(self):
        vpath = os.path.join(self.path, "vectors.npy")
        mpath = os.path.join(self.path, "meta.json")
        if os.path.exists(vpath) and os.path.exists(mpath):
            arr = np.load(vpath)
            self.vectors = [torch.tensor(arr[i]) for i in range(len(arr))]
            with open(mpath, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            self.tags     = meta.get("tags", [])
            self.contexts = meta.get("contexts", [])
            print(f"[GPS] Caricati {len(self.vectors)} ricordi da disco.")
        else:
            print("[GPS] Memoria vuota — nessun ricordo salvato.")

    def save(self):
        if not self.vectors:
            return
        arr = np.stack([v.numpy() for v in self.vectors])
        np.save(os.path.join(self.path, "vectors.npy"), arr)
        with open(os.path.join(self.path, "meta.json"), 'w', encoding='utf-8') as f:
            json.dump({"tags": self.tags, "contexts": self.contexts}, f, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Scrittura di un nuovo ricordo
    # ------------------------------------------------------------------

    def write(self, vector, tag="", context=""):
        """Salva un nuovo ricordo nella memoria."""
        v = F.normalize(vector.detach().cpu().float().view(1, -1), dim=-1).squeeze(0)
        self.vectors.append(v)
        self.tags.append(tag)
        self.contexts.append(context)

    # ------------------------------------------------------------------
    # GPS: trova i ricordi piu' rilevanti
    # ------------------------------------------------------------------

    def navigate(self, query_vector, top_k=5):
        """
        GPS: dato un vettore query, restituisce i top_k ricordi piu' vicini.
        Ritorna: lista di (similarita', tag, context, vector)
        """
        if not self.vectors:
            return []

        q = F.normalize(query_vector.detach().cpu().float().view(1, -1), dim=-1)
        # Matrice di tutti i ricordi
        M = torch.stack(self.vectors)  # (N, dim)
        # Similarita' coseno con tutti i ricordi
        sims = (M @ q.t()).squeeze(-1)  # (N,)

        k = min(top_k, len(self.vectors))
        topk_vals, topk_idx = torch.topk(sims, k)

        results = []
        for sim, idx in zip(topk_vals.tolist(), topk_idx.tolist()):
            results.append({
                "sim":     sim,
                "tag":     self.tags[idx],
                "context": self.contexts[idx],
                "vector":  self.vectors[idx]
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
        self.write(hidden_state, tag=tag, context=context)
        print(f"[GPS] Ricordo salvato: '{tag[:40]}' ({len(self.vectors)} totali)")

    def stats(self):
        print(f"[GPS] Ricordi totali : {len(self.vectors)}")
        if self.vectors:
            M = torch.stack(self.vectors)
            print(f"[GPS] Dim vettori    : {M.shape[1]}")
            # Densita' media - quant'e' "affollata" la mappa
            if len(self.vectors) > 1:
                sims = M @ M.t()
                # Escludi diagonale
                mask = ~torch.eye(len(self.vectors), dtype=torch.bool)
                avg_sim = sims[mask].mean().item()
                print(f"[GPS] Similarita' media tra ricordi: {avg_sim:.4f}")
                print(f"      (0=tutti diversi, 1=tutti uguali)")
