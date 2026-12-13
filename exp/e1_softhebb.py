"""E1: SoftHebb (faithful to NeuromorphicComputing/SoftHebb reference implementation).

Per Hebbian layer (p=2, i.e. effective weight = stored weight):
    pre  = x @ W.T
    wta  = softmax(t_inv * pre)                       # soft WTA, no labels
    dW   = wta.T @ x - (sum(wta * pre, 0))[:, None] * W
    dW  /= max|dW|                                    # reference normalizes before lr
    W   += lr * dW
    out  = relu(pre - mean(pre))                      # Triangle block, fed to next layer

Readout: one linear layer on the frozen features (delta rule / SGD, no hidden BP).
No conv, no pooling -> "full-image" version comparable to DNA's receptive fields.
"""
import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/e/DNA/exp")
from common import load_mnist, train_linear_readout

DEV = "cuda"


class SoftHebbLayer:
    def __init__(self, d_in, d_out, t_inv=12.0, lr=0.05, device=DEV, bn=True):
        # reference init: uniform, scaled by 1/sqrt(fan_in)
        self.W = (torch.rand(d_out, d_in, device=device) * 2 - 1) / (d_in ** 0.5)
        self.t_inv, self.lr, self.bn = t_inv, lr, bn
        self.d_out = d_out

    def forward(self, x, learn=False):
        if self.bn:
            x = (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-5)
        pre = x @ self.W.t()
        wta = F.softmax(self.t_inv * pre, dim=1)
        if learn:
            self.plasticity(x, pre, wta)
        return F.relu(pre - pre.mean(dim=1, keepdim=True))

    @torch.no_grad()
    def plasticity(self, x, pre, wta):
        dW = wta.t() @ x
        dW = dW - (wta * pre).sum(dim=0).unsqueeze(1) * self.W
        nc = dW.abs().max()
        if nc > 0:
            dW = dW / (nc + 1e-30)
        self.W += self.lr * dW
        # radius-based adaptive step (reference: lr tied to convergence)
        r = dW.norm()
        self.lr = self.lr / (1.0 + 0.001 * r.item())


def train(x, n_layers, width, t_inv, lr, epochs, bs=256, verbose=True):
    layers, h = [], x
    for li in range(n_layers):
        L = SoftHebbLayer(h.shape[1], width, t_inv=t_inv, lr=lr)
        t0 = time.time()
        n = h.shape[0]
        for ep in range(epochs):
            perm = torch.randperm(n, device=DEV)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                L.forward(h[idx], learn=True)
        with torch.no_grad():
            h = torch.cat([L.forward(h[i:i + 4096]) for i in range(0, n, 4096)])
        if verbose:
            print(f"  layer{li+1} {width} t_inv={t_inv} lr={lr} ep={epochs} {time.time()-t0:5.1f}s "
                  f"|W|={L.W.norm(dim=1).mean():.3f} dead={(h.std(0)<1e-6).sum().item()}")
        layers.append(L)
    return layers, h


@torch.no_grad()
def featurize(layers, x, bs=4096):
    h = x
    for L in layers:
        h = torch.cat([L.forward(h[i:i + bs]) for i in range(0, h.shape[0], bs)])
    return h


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--width", type=int, default=2000)
    ap.add_argument("--t_inv", type=float, default=12.0)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--readout_epochs", type=int, default=100)
    args = ap.parse_args()

    xtr, ytr, xte, yte = load_mnist(DEV)
    t0 = time.time()
    layers, f_tr = train(xtr, args.layers, args.width, args.t_inv, args.lr, args.epochs)
    f_te = featurize(layers, xte)
    acc, _ = train_linear_readout(f_tr, ytr, f_te, yte, epochs=args.readout_epochs, lr=0.05)
    print(f"RESULT layers={args.layers} width={args.width} t_inv={args.t_inv} lr={args.lr} "
          f"ep={args.epochs} -> acc={acc:.2f}%  total {time.time()-t0:.1f}s")
    with open("/mnt/e/DNA/exp/results_softhebb.jsonl", "a") as f:
        f.write(json.dumps(dict(layers=args.layers, width=args.width, t_inv=args.t_inv, lr=args.lr,
                                epochs=args.epochs, acc=acc, sec=round(time.time() - t0, 1),
                                impl="ref_faithful_mlp")) + "\n")
