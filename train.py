import time
import numpy as np
import torch
from core import *

rng = np.random.default_rng(0)
torch.manual_seed(0)
P = np.array([sample(rng) for _ in range(12000)])
y = np.array([simulate(p) for p in P])
X, T = features(P[:10000]), torch.tensor(y[:10000], dtype=torch.float32)

models = []
for _ in range(5):  # ensemble
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    for epoch in range(40):
        for i in torch.randperm(len(X)).split(256):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X[i])[:, 0], T[i])
            opt.zero_grad(); loss.backward(); opt.step()
    models.append(net)
torch.save([m.state_dict() for m in models], "models.pt")

test, truth = P[10000:], y[10000:]
start = time.perf_counter(); [simulate(p) for p in test]; full = time.perf_counter() - start
start = time.perf_counter()
prob = probabilities(models, test)
pred, fallback = prob > 0.5, unsure(prob)
pred[fallback] = [simulate(p) for p in test[fallback]]
hybrid = time.perf_counter() - start

print(f"stable fraction {truth.mean():.1%}")
print(f"network alone accuracy {((prob > 0.5) == truth).mean():.1%}")
print(f"hybrid accuracy vs simulator {(pred == truth).mean():.1%}")
print(f"fallback rate {fallback.mean():.1%}, speedup {full / hybrid:.1f}x")
