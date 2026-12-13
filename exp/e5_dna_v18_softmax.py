"""E5: DNA v18 — local Hebbian feature layer + per-class cell ensemble with inter-class softmax.

Difference from v13-v16 (one line of maths): the class score is a *softmax over classes*
instead of the independent mean of sigmoid cells.  Every cell still only sees
    (its own class's error signal, its own pre-activation, the incoming feature vector)
so nothing is backpropagated into the feature layer.

Also runs the ablation "same features, mean-of-sigmoid vote" (v16 readout) to isolate
how much the readout, not the features, costs.
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/e/DNA/exp")
from common import load_mnist
from e1_softhebb import SoftHebbLayer, featurize

DEV = "cuda"


class ClassEnsemble:
    def __init__(self, d_in, n_cls=10, cells=16, lr=0.01):
        self.W = torch.randn(n_cls, cells, d_in, device=DEV) * (d_in ** -0.5)
        self.b = torch.zeros(n_cls, cells, device=DEV)
        self.lr = lr
        self.n_cls, self.cells = n_cls, cells

    def logits(self, x):
        pre = torch.einsum("bd,ocd->boc", x, self.W) + self.b.unsqueeze(0)
        return pre.mean(dim=2), pre

    @torch.no_grad()
    def update(self, x, y, softmax=True):
        logits, pre = self.logits(x)
        target = F.one_hot(y, self.n_cls).float()
        if softmax:
            err = (F.softmax(logits, dim=1) - target) / self.cells   # [B, C]
            sign = -1.0
        else:  # legacy v16 rule: independent sigmoid per class cell, mean vote
            out = torch.sigmoid(pre).mean(dim=2)
            err = (target - out) * 1.0
            sign = 1.0
        g = err.t() @ x / x.shape[0]                                  # [C, D]
        self.W += sign * self.lr * g.unsqueeze(1)                     # every cell in class c
        self.b += sign * self.lr * err.mean(dim=0).unsqueeze(1)

    @torch.no_grad()
    def predict(self, x):
        return self.logits(x)[0].argmax(1)


def eval_acc(model, f_te, yte, bs=512):
    correct = 0
    for i in range(0, f_te.shape[0], bs):
        correct += (model.predict(f_te[i:i + bs]) == yte[i:i + bs]).sum().item()
    return 100.0 * correct / f_te.shape[0]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--cells", type=int, default=16)
    ap.add_argument("--mode", default="softmax", choices=["softmax", "vote"])
    ap.add_argument("--input", default="features", choices=["features", "pixels"])
    args = ap.parse_args()

    xtr, ytr, xte, yte = load_mnist(DEV)
    t0 = time.time()
    if args.input == "pixels":
        f_tr, f_te = xtr, xte
    else:
        L = SoftHebbLayer(784, 2000, t_inv=12.0, lr=0.05, bn=False)
        for i in range(0, xtr.shape[0], 256):
            L.forward(xtr[i:i + 256], learn=True)
        f_tr, f_te = featurize([L], xtr), featurize([L], xte)
        lo = f_tr.min(0, keepdim=True).values
        hi = f_tr.max(0, keepdim=True).values.clamp(min=1e-6)
        f_tr, f_te = (f_tr - lo) / (hi - lo), ((f_te - lo) / (hi - lo)).clamp(0, 1)
    print(f"input={args.input} features {tuple(f_tr.shape)} in {time.time()-t0:.1f}s")

    m = ClassEnsemble(f_tr.shape[1], cells=args.cells, lr=args.lr)
    best = 0.0
    n, bs = f_tr.shape[0], 128
    for ep in range(args.epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            m.update(f_tr[idx], ytr[idx], softmax=(args.mode == "softmax"))
        acc = eval_acc(m, f_te, yte)
        best = max(best, acc)
        if (ep + 1) % 5 == 0:
            print(f"  ep{ep+1} acc={acc:.2f}%")
    print(f"RESULT v18 input={args.input} mode={args.mode} cells={args.cells} lr={args.lr} "
          f"-> best={best:.2f}% ({time.time()-t0:.0f}s)")
    with open("/mnt/e/DNA/exp/results_v18_softmax.jsonl", "a") as f:
        f.write(json.dumps(dict(input=args.input, mode=args.mode, cells=args.cells, lr=args.lr,
                                epochs=args.epochs, best=best)) + "\n")
