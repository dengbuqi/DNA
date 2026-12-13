"""E2: Mono-Forward (arXiv:2501.09238) — layer-wise local cross-entropy, gradients cut between layers.

Layer i:  z_i = W_i a_{i-1}          a_i = L2norm(relu(z_i))      G_i = a_i M_i^T
Loss  :  CE(softmax(G_i), y)         updated: W_i, M_i only (no gradient crosses layers)

Prediction: (a) FF-style: sum G_i over layers; (b) BP-style: last layer G_L only.
Ablation: --nonorm removes inter-layer L2 normalization (v2 argues it discards label info).
"""
import argparse
import json
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/mnt/e/DNA/exp")
from common import load_mnist

DEV = "cuda"


class MFLayer(nn.Module):
    def __init__(self, d_in, d_out, n_cls=10, bias=True):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=bias)
        self.proj = nn.Linear(d_out, n_cls, bias=False)

    def forward(self, h):
        z = self.lin(h)
        a = F.relu(z)
        if self.norm:
            a = F.normalize(a, dim=1)
        return a, self.proj(a)


def train_mf(xtr, ytr, dims, epochs, lr, norm=True, bs=256, weight_decay=0.0):
    layers = []
    h = xtr
    for li, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        L = MFLayer(d_in, d_out).to(DEV)
        L.norm = norm
        opt = torch.optim.Adam(L.parameters(), lr=lr, weight_decay=weight_decay)
        n = h.shape[0]
        t0 = time.time()
        for ep in range(epochs):
            perm = torch.randperm(n, device=DEV)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                a, G = L(h[idx])
                loss = F.cross_entropy(G, ytr[idx])
                opt.zero_grad()
                loss.backward()          # backward confined to this layer
                opt.step()
        with torch.no_grad():
            outs = []
            for i in range(0, n, 4096):
                outs.append(L(h[i:i + 4096])[0])
            h = torch.cat(outs).detach()  # <-- gradient cut
        print(f"  layer{li+1} {d_in}->{d_out} ep={epochs} lr={lr} norm={norm} {time.time()-t0:5.1f}s")
        layers.append(L)
    return layers


@torch.no_grad()
def predict(layers, x, mode="sum", bs=4096):
    total, last = 0.0, None
    h = x
    for L in layers:
        a, G = L(h)
        total = total + G
        last = G
        h = a
    return total if mode == "sum" else last


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", default="784,2000,2000,10")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--norm", type=int, default=1)
    ap.add_argument("--wd", type=float, default=0.0)
    args = ap.parse_args()
    dims = [int(d) for d in args.dims.split(",")]

    xtr, ytr, xte, yte = load_mnist(DEV)
    t0 = time.time()
    layers = train_mf(xtr, ytr, dims, args.epochs, args.lr, norm=bool(args.norm), weight_decay=args.wd)
    res = {}
    for mode in ("sum", "last"):
        correct = 0
        for i in range(0, xte.shape[0], 2048):
            G = predict(layers, xte[i:i + 2048], mode)
            correct += (G.argmax(1) == yte[i:i + 2048]).sum().item()
        res[mode] = 100.0 * correct / xte.shape[0]
    print(f"RESULT dims={args.dims} ep={args.epochs} lr={args.lr} norm={args.norm} wd={args.wd} "
          f"FFpred={res['sum']:.2f}% BPpred={res['last']:.2f}%  total {time.time()-t0:.1f}s")
    with open("/mnt/e/DNA/exp/results_mf.jsonl", "a") as f:
        f.write(json.dumps(dict(dims=args.dims, epochs=args.epochs, lr=args.lr, norm=args.norm,
                                wd=args.wd, ff_pred=res["sum"], bp_pred=res["last"],
                                sec=round(time.time() - t0, 1))) + "\n")
