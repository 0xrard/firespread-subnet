"""Base interface for FireSpread miners."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone

from firespread.protocol import FireChallenge, MinerForecast


class BaseFireMiner(ABC):
    def __init__(self, uid: int, hotkey: str, miner_name: str, model_family: str) -> None:
        self.uid = uid
        self.hotkey = hotkey
        self.miner_name = miner_name
        self.model_family = model_family

    @abstractmethod
    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        """Return a (grid_size x grid_size) matrix of burn probabilities in [0, 1]."""

    def forecast(self, challenge: FireChallenge, simulated_extra_latency_ms: float = 0.0) -> MinerForecast:
        t0 = time.perf_counter()
        prob_grid = self.predict_grid(challenge)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 + simulated_extra_latency_ms
        return MinerForecast(
            uid=self.uid,
            hotkey=self.hotkey,
            miner_name=self.miner_name,
            model_family=self.model_family,
            round_id=challenge.round_id,
            prob_grid=prob_grid,
            latency_ms=round(elapsed_ms, 2),
            submitted_at_utc=datetime.now(timezone.utc).isoformat(),
        )
