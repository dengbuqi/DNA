"""E4: DNA v18 = local unsupervised feature layer (SoftHebb) + existing DNA cell ensemble.

Controlled comparison: identical DNA code + identical local delta rule, only the input changes.
  control : 784 raw pixels  -> DNA 640 cells (should reproduce ~91.7%, the linear ceiling)
  v18     : 2000 SoftHebb features -> same DNA cells

Nothing here uses backprop through more than one layer: SoftHebb is a local Hebbian rule,
the DNA cells are the existing local delta rule, and the feature layer is never asked to
minimize a downstream loss.
"""
import json
import sys
import time

import torch

sys.path.insert(0, "/mnt/e/DNA/exp")
from common import load_mnist
from dna_v15 import Brain
from e1_softhebb import SoftHebbLayer, featurize

DEV = "cuda"


def run_dna(f_tr, ytr, f_te, yte, tag, epochs=12, cells=16, lr=0.005, bs=64):
    model = Brain(in_features=f_tr.shape[1], out_features=10, cells_per_class=cells,
                  max_cells_per_class=cells, lr=lr, base_cost=0.5,
                  wta_k=999, wta_anneal_start=5, wta_anneal_end=20).to(DEV)
    t0 = time.time()
    best = 0.0
    n = f_tr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            model.phase1_update(f_tr[idx], ytr[idx])
            model.update_energy(f_tr[idx], ytr[idx])
        model.structural_update()
        correct = 0
        with torch.no_grad():
            for i in range(0, f_te.shape[0], 256):
                s = model(f_te[i:i + 256])
                correct += (s.argmax(1) == yte[i:i + 256]).sum().item()
        acc = 100.0 * correct / f_te.shape[0]
        best = max(best, acc)
        print(f"  [{tag}] ep{ep+1} acc={acc:.2f}% cells={model.get_n_cells()}")
    print(f"RESULT {tag}: best={best:.2f}%  cells={model.get_n_cells()}  {time.time()-t0:.1f}s")
    return best


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--cells", type=int, default=16)
    ap.add_argument("--scale", default="minmax", choices=["std", "minmax"])
    ap.add_argument("--skip_control", action="store_true")
    args = ap.parse_args()

    xtr, ytr, xte, yte = load_mnist(DEV)
    out = {}

    # --- control: raw pixels ---
    if not args.skip_control:
        out["control_pixels"] = run_dna(xtr, ytr, xte, yte, "control-784px",
                                        epochs=args.epochs, lr=args.lr, cells=args.cells)

    # --- v18: SoftHebb features (1 layer, unsupervised, local) ---
    t0 = time.time()
    L = SoftHebbLayer(784, 2000, t_inv=12.0, lr=0.05, bn=False)
    n, bs = xtr.shape[0], 256
    for i in range(0, n, bs):
        L.forward(xtr[i:i + bs], learn=True)
    f_tr = featurize([L], xtr)
    f_te = featurize([L], xte)
    if args.scale == "std":
        mu, sd = f_tr.mean(0, keepdim=True), f_tr.std(0, keepdim=True) + 1e-6
        f_tr, f_te = (f_tr - mu) / sd, (f_te - mu) / sd
    else:
        lo = f_tr.min(0, keepdim=True).values
        hi = f_tr.max(0, keepdim=True).values.clamp(min=1e-6)
        f_tr = (f_tr - lo) / (hi - lo)
        f_te = ((f_te - lo) / (hi - lo)).clamp(0, 1)
    print(f"SoftHebb features: {f_tr.shape}, scale={args.scale}, {time.time()-t0:.1f}s")

    out["v18_softhebb_dna"] = run_dna(f_tr, ytr, f_te, yte, "v18-softhebb+DNA",
                                      epochs=args.epochs, lr=args.lr, cells=args.cells)

    with open("/mnt/e/DNA/exp/results_v18.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
