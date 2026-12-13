"""E0: BP baselines — where the ceilings actually are.

logreg 784->10      : linear ceiling (what DNA's cells can express)
MLP 784-256-10      : small nonlinear ceiling
MLP 784-2000-2000-10: the architecture the backprop-free methods will use
"""
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/mnt/e/DNA/exp")
from common import load_mnist, evaluate

DEV = "cuda"
xtr, ytr, xte, yte = load_mnist(DEV)


def run(name, model, epochs=30, lr=1e-3, bs=128):
    model = model.to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    n = xtr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    acc = evaluate(lambda x: model(x), xte, yte)
    print(f"{name:26s} acc={acc:6.2f}%  {time.time()-t0:6.1f}s  params={sum(p.numel() for p in model.parameters())/1e3:.0f}k")
    return acc


def mlp(*dims):
    layers, prev = [], dims[0]
    for d in dims[1:-1]:
        layers += [nn.Linear(prev, d), nn.ReLU()]
        prev = d
    layers.append(nn.Linear(prev, dims[-1]))
    return nn.Sequential(*layers)


if __name__ == "__main__":
    run("BP logreg 784-10", mlp(784, 10), epochs=30)
    run("BP MLP 784-256-10", mlp(784, 256, 10), epochs=20)
    run("BP MLP 784-2000-2000-10", mlp(784, 2000, 2000, 10), epochs=20)
