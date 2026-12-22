import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from core import *

models = []
for state in torch.load("models.pt"):
    net = network(); net.load_state_dict(state); models.append(net)
app = FastAPI(title="Orbit Guard")

class System(BaseModel):
    m1: float = Field(ge=1e-4, le=3e-3)
    m2: float = Field(ge=1e-4, le=3e-3)
    gap: float = Field(ge=0.1, le=0.6)
    e1: float = Field(0, ge=0, le=0.08)
    e2: float = Field(0, ge=0, le=0.08)
    phase: float = 0
    peri1: float = 0
    peri2: float = 0

@app.post("/predict")
def predict(s: System):
    p = list(s.model_dump().values())
    prob = float(probabilities(models, p)[0])
    if unsure(prob):
        return {"stable": simulate(p), "source": "simulator"}
    return {"stable": prob > 0.5, "source": "network", "probability": prob}
