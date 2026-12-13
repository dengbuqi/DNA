"""Shared MNIST loader (raw idx, no torchvision download) + eval helpers."""
import os
import struct

import numpy as np
import torch

DATA_DIR = "/mnt/e/data/MNIST/MNIST/raw"


def _images(path):
    with open(path, "rb") as f:
        _, n, r, c = struct.unpack(">IIII", f.read(16))
        buf = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r * c)
    return buf


def _labels(path):
    with open(path, "rb") as f:
        _, n = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


def load_mnist(device="cuda"):
    xtr = torch.tensor(_images(os.path.join(DATA_DIR, "train-images-idx3-ubyte")).astype(np.float32) / 255.0)
    ytr = torch.tensor(_labels(os.path.join(DATA_DIR, "train-labels-idx1-ubyte")).astype(np.int64))
    xte = torch.tensor(_images(os.path.join(DATA_DIR, "t10k-images-idx3-ubyte")).astype(np.float32) / 255.0)
    yte = torch.tensor(_labels(os.path.join(DATA_DIR, "t10k-labels-idx1-ubyte")).astype(np.int64))
    return xtr.to(device), ytr.to(device), xte.to(device), yte.to(device)


@torch.no_grad()
def evaluate(fn, x, y, bs=2000):
    """fn(x) -> logits [B, C]"""
    correct = 0
    for i in range(0, x.shape[0], bs):
        logits = fn(x[i:i + bs])
        correct += (logits.argmax(1) == y[i:i + bs]).sum().item()
    return 100.0 * correct / x.shape[0]


def train_linear_readout(feats_tr, ytr, feats_te, yte, epochs=200, lr=0.05, device="cuda"):
    """Local delta-rule / SGD logistic regression on frozen features. No hidden layer."""
    d = feats_tr.shape[1]
    W = torch.zeros(d, 10, device=device, requires_grad=True)
    b = torch.zeros(10, device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    lossf = torch.nn.CrossEntropyLoss()
    n = feats_tr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            loss = lossf(feats_tr[idx] @ W + b, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = 100.0 * ((feats_te @ W + b).argmax(1) == yte).float().mean().item()
    return acc, (W.detach(), b.detach())
