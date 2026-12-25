"""Miner 4: Adversarial / Lazy Miners used on Testnet to prove 0.0 anti-gaming collapse."""

from __future__ import annotations

import copy

from firespread.miners.base import BaseFireMiner
from firespread.protocol import FireChallenge


class LazyStaticMiner(BaseFireMiner):
    """Predicts fire never moves (1.0 where currently burning, 0.0 elsewhere).

    Must be strictly eliminated (0.0 weight) by the Anti-Static Skill Gate.
    """

    def __init__(self, uid: int, hotkey: str, miner_name: str = "LazyStatic-Adversary") -> None:
        super().__init__(
            uid=uid,
            hotkey=hotkey,
            miner_name=miner_name,
            model_family="Adversary: Lazy Static Persistence",
        )

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        return [[1.0 if v > 0.0 else 0.0 for v in row] for row in challenge.fire_grid_t0]


class CopycatAdversaryMiner(BaseFireMiner):
    """Copies an honest miner's forecast with tiny epsilon noise and delayed latency."""

    def __init__(
        self,
        uid: int,
        hotkey: str,
        target_miner: BaseFireMiner,
        noise_eps: float = 0.0005,
        miner_name: str = "Copycat-Adversary",
    ) -> None:
        super().__init__(
            uid=uid,
            hotkey=hotkey,
            miner_name=miner_name,
            model_family="Adversary: Delayed Forecast Copycat",
        )
        self.target_miner = target_miner
        self.noise_eps = noise_eps

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        base = copy.deepcopy(self.target_miner.predict_grid(challenge))
        return [[min(1.0, max(0.0, v + self.noise_eps)) for v in row] for row in base]
