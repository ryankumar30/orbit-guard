import numpy as np
import torch
from torch import nn
import orbitsim

ORBITS = 500

def sample(rng):
    """Random system: m1, m2, gap, e1, e2, phase, peri1, peri2."""
    lo = [1e-4, 1e-4, 0.1, 0, 0, 0, 0, 0]
    hi = [3e-3, 3e-3, 0.6, 0.08, 0.08, 2*np.pi, 2*np.pi, 2*np.pi]
    return rng.uniform(lo, hi)

def simulate(p):
    m1, m2, gap, e1, e2, phase, w1, w2 = map(float, p)
    state = [0.0] * 4
    for m, a, e, angle, w in [(m1, 1, e1, 0, w1), (m2, 1 + gap, e2, phase, w2)]:
        f = angle - w  # true anomaly
        r = a * (1 - e*e) / (1 + e*np.cos(f))
        h = np.sqrt((1 + m) / (a * (1 - e*e)))
        vr, vt = h*e*np.sin(f), h*(1 + e*np.cos(f))
        c, s = np.cos(angle), np.sin(angle)
        state += [r*c, r*s, vr*c - vt*s, vr*s + vt*c]
    return orbitsim.is_stable(state, m1, m2, ORBITS)

def features(P):
    P = np.atleast_2d(P)
    angles = P[:, 5:]
    x = np.column_stack([P[:, 0]*1000, P[:, 1]*1000, P[:, 2]*5, P[:, 3:5]*20,
                         np.cos(angles), np.sin(angles)])
    return torch.tensor(x, dtype=torch.float32)

def network():
    return nn.Sequential(nn.Linear(11, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

def probabilities(models, P):
    with torch.no_grad():
        return torch.stack([torch.sigmoid(m(features(P)))[:, 0] for m in models]).mean(0).numpy()

def unsure(prob):
    return (prob > 0.1) & (prob < 0.9)
