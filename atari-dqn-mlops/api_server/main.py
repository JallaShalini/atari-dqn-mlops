from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException

from atari_dqn.serving.model_loader import load_dqn_model
from atari_dqn.serving.schemas import PredictRequest, PredictResponse

app = FastAPI(title="Atari DQN API", version="1.0")

MODEL_PATH = Path("artifacts/checkpoints/best_model.pt")

USE_MINIMAL_ACTIONS = True  # change to False if you trained with 6 actions

model = load_dqn_model(MODEL_PATH, use_minimal_actions=USE_MINIMAL_ACTIONS)

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    global model

    # If model not loaded → 500
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Convert input to numpy
    state = np.array(req.state, dtype=np.float32)

    # Validate shape (must be 4x84x84) → else 400
    if state.shape != (4, 84, 84):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid state shape {state.shape}. Expected (4, 84, 84)",
        )

    # Convert to torch tensor with batch dimension
    state_tensor = torch.tensor(state).unsqueeze(0)  # (1,4,84,84)

    with torch.no_grad():
        q_values = model(state_tensor)
        action = int(torch.argmax(q_values, dim=1).item())

    return PredictResponse(action=action)
