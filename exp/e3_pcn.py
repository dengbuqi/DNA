"""E3: Predictive Coding Network (PC / iPC style) — local energy minimisation, no global backprop.

Layers x_0 (clamped input) ... x_L (logits).  x_{l-1} is predicted from x_l:
    a_l = W_l x_l ,  x_hat_{l-1} = f(a_l)
    eps_{l-1} = x_{l-1} - x_hat_{l-1}
    E = sum_l ||eps_{l-1}||^2 + CE(x_L, y)

Inference (fast, per batch): gradient descent on latents, using only neighbour errors:
    dx_l = 2 eps_l - W_l^T (f'(a_l) * 2 eps_{l-1})        (l < L)
    dx_L = -W_L^T (f'(a_L) * 2 eps_{L-1}) + (softmax(x_L) - y)
Learning (slow): dW_l = -2 (f'(a_l) * eps_{l-1}) x_l^T      -- local in x_l and eps_{l-1}
"""
import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/e/DNA/exp")
from common import load_mnist

DEV = "cuda"


class PCN:
    def __init__(self, dims, T=30, lr_inf=0.1, lr_w=1e-3, ce_scale=1.0, clamp=True, loss="ce"):
        self.dims, self.T, self.lr_inf, self.lr_w = dims, T, lr_inf, lr_w
        self.ce_scale = ce_scale
        self.clamp = clamp
        self.loss = loss
        self.W = []
        for l in range(1, len(dims)):
            self.W.append((torch.randn(dims[l - 1], dims[l], device=DEV) / dims[l - 1] ** 0.5)
                          .requires_grad_(True))
        self.opt = torch.optim.Adam(self.W, lr=lr_w)

    def _f(self, a, top):
        return a if top else torch.tanh(a)

    def _fprime(self, a, top):
        return torch.ones_like(a) if top else 1.0 - torch.tanh(a) ** 2

    def _infer(self, xs, y=None, clamp_top=False):
        """Free inference on latents. clamp_top: hold the top layer at one-hot(y)."""
        L = len(self.W)
        for _ in range(self.T):
            gx = [torch.zeros_like(xs[l]) for l in range(L + 1)]
            for k in range(L):
                a = xs[k + 1] @ self.W[k].t()
                e = xs[k] - self._f(a, False)
                ge = 2.0 * e
                gx[k] = gx[k] + ge
                gx[k + 1] = gx[k + 1] - (ge * self._fprime(a, False)) @ self.W[k]
            if y is not None and self.loss == "mse":
                gx[L] = gx[L] + 2.0 * self.ce_scale * (
                    xs[L] - F.one_hot(y, self.dims[-1]).float())
            if y is not None and clamp_top:
                xs[L] = F.one_hot(y, self.dims[-1]).float()
            else:
                for l in range(1, L + 1):
                    xs[l] = (xs[l] - self.lr_inf * gx[l]).detach()
        return xs

    def train_batch(self, x0, y):
        L = len(self.W)
        xs = [x0]
        for l in range(1, L + 1):
            xs.append(self._f(xs[l - 1] @ self.W[l - 1], l == L))
        if self.clamp:
            xs[L] = F.one_hot(y, self.dims[-1]).float()
            self._infer(xs, y, clamp_top=True)
        else:
            self._infer(xs, y)
        # local weight update (each W_l only sees x_l, x_{l+1} and eps_l)
        self.opt.zero_grad()
        loss = 0.0
        for k in range(L):
            a = xs[k + 1] @ self.W[k].t()
            loss = loss + ((xs[k] - self._f(a, False)) ** 2).sum()
        total = loss
        if not self.clamp:
            if self.loss == "mse":
                total = total + self.ce_scale * ((xs[L] - F.one_hot(y, self.dims[-1]).float()) ** 2).sum()
            else:
                total = total + self.ce_scale * F.cross_entropy(xs[L], y)
        total.backward()
        self.opt.step()
        return float(loss.item()) / x0.shape[0]

    @torch.no_grad()
    def predict(self, x0):
        L = len(self.W)
        xs = [x0]
        for l in range(1, L + 1):
            xs.append(self._f(xs[l - 1] @ self.W[l - 1], l == L))
        self._infer(xs, None)
        return xs[L]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", default="784,128,128,128,10")
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--lr_inf", type=float, default=0.1)
    ap.add_argument("--lr_w", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--ce_scale", type=float, default=1.0)
    ap.add_argument("--clamp", type=int, default=1)
    ap.add_argument("--loss", default="ce", choices=["ce", "mse"])
    args = ap.parse_args()
    dims = [int(d) for d in args.dims.split(",")]

    xtr, ytr, xte, yte = load_mnist(DEV)
    net = PCN(dims, T=args.T, lr_inf=args.lr_inf, lr_w=args.lr_w, ce_scale=args.ce_scale,
              clamp=bool(args.clamp), loss=args.loss)
    t0 = time.time()
    n, bs = xtr.shape[0], 128
    best = 0.0
    for ep in range(args.epochs):
        perm = torch.randperm(n, device=DEV)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            tot += net.train_batch(xtr[idx], ytr[idx])
        correct = 0
        for i in range(0, xte.shape[0], 2048):
            pred = net.predict(xte[i:i + 2048]).argmax(1)
            correct += (pred == yte[i:i + 2048]).sum().item()
        acc = 100.0 * correct / xte.shape[0]
        best = max(best, acc)
        print(f"  ep{ep+1} acc={acc:.2f}% E={tot/(n//bs):.3f} {time.time()-t0:.0f}s")
    print(f"RESULT PCN dims={args.dims} T={args.T} lr_inf={args.lr_inf} lr_w={args.lr_w} "
          f"-> best={best:.2f}%  total {time.time()-t0:.1f}s")
    with open("/mnt/e/DNA/exp/results_pcn.jsonl", "a") as f:
        f.write(json.dumps(dict(dims=args.dims, T=args.T, lr_inf=args.lr_inf, lr_w=args.lr_w,
                                epochs=args.epochs, best=best, sec=round(time.time() - t0, 1))) + "\n")
