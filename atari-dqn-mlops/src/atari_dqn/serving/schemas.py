from __future__ import annotations

from typing import List
from pydantic import BaseModel


class PredictRequest(BaseModel):
    # must be JSON nested list (4,84,84)
    state: List[List[List[int]]]


class PredictResponse(BaseModel):
    action: int
