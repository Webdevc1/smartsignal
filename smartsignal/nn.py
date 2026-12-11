"""A small neural network library in numpy: an MLP with ReLU, manual backprop, and Adam.
(No PyTorch needed, so it runs anywhere and every gradient is visible.)"""
import numpy as np


class MLP:
    def __init__(self, sizes, rng):
        self.params = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.params.append(rng.normal(0, np.sqrt(2.0 / a), (a, b)).astype(np.float32))   # He init
            self.params.append(np.zeros(b, np.float32))

    def forward(self, x, keep=False):
        acts = [x]
        n = len(self.params) // 2
        for i in range(n):
            x = x @ self.params[2 * i] + self.params[2 * i + 1]
            if i < n - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        if keep:
            self._acts = acts
        return x

    def backward(self, grad):
        """Gradient of the loss w.r.t. every parameter, given dLoss/dOutput (after forward(keep=True))."""
        acts, n = self._acts, len(self.params) // 2
        grads = [None] * len(self.params)
        for i in reversed(range(n)):
            if i < n - 1:
                grad = grad * (acts[i + 1] > 0)
            grads[2 * i] = acts[i].T @ grad
            grads[2 * i + 1] = grad.sum(0)
            grad = grad @ self.params[2 * i].T
        return grads

    def copy_from(self, other):
        self.params = [p.copy() for p in other.params]

    def state(self):
        return {f"p{i}": p for i, p in enumerate(self.params)}

    def load(self, state):
        self.params = [state[f"p{i}"].astype(np.float32) for i in range(len(state))]


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, clip=10.0):
        self.lr, self.b1, self.b2, self.eps, self.clip = lr, b1, b2, eps, clip
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads))
        scale = min(1.0, self.clip / (norm + 1e-12))           # clip the global gradient norm
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            g = g * scale
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)
        return norm
