#!/usr/bin/env python3
"""10-Seed Adversarial Anti-Gaming Simulation Suite for FireSpread Incentive Mechanism."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from firespread.config import GRID_SIZE
from firespread.miners import (
    BaseFireMiner,
    CalibratedSpatioMLMiner,
    CopycatAdversaryMiner,
    IsotropicDiffusionMiner,
    LazyStaticMiner,
    WindSlopePhysicsMiner,
)
from firespread.protocol import FireChallenge, WeatherContext
from firespread.scoring import settle_round


class RandomNoiseMiner(BaseFireMiner):
    def __init__(self, uid: int, hotkey: str, seed: int = 99) -> None:
        super().__init__(uid, hotkey, "RandomNoise-Adversary", "Adversary: Uniform Random Noise")
        self.rng = np.random.default_rng(seed)

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        arr = self.rng.uniform(0.05, 0.95, size=(challenge.grid_size, challenge.grid_size))
        return [[round(float(arr[y, x]), 4) for x in range(challenge.grid_size)] for y in range(challenge.grid_size)]


def build_round(seed: int):
    rng = np.random.default_rng(seed)
    n = GRID_SIZE
    g0 = [[0.0] * n for _ in range(n)]
    frp0 = [[0.0] * n for _ in range(n)]
    elev = [[100.0 + 2.5 * x + 1.5 * y for x in range(n)] for y in range(n)]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            g0[10 + dy][10 + dx] = 1.0
            frp0[10 + dy][10 + dx] = 90.0

    ang = float(rng.uniform(0, 360))
    wspd = float(rng.uniform(18.0, 35.0))
    ux = wspd * float(np.sin(np.radians(ang)))
    uy = wspd * float(np.cos(np.radians(ang)))
    wx = WeatherContext(38.0, 18.0, wspd, ang, ux, uy, 12.0, 0.0)
    ch = FireChallenge(
        f"SIM-{seed}", "AU-SIM", "Victoria", -37.0, 145.0,
        "2026-12-24T00:00:00+00:00", 12.0, n, 1.0, g0, frp0, elev, wx, 9, 90.0
    )

    # Ground truth shifts downwind
    dx_w = ux / max(wspd, 1.0)
    dy_w = uy / max(wspd, 1.0)
    g1 = [[0.0] * n for _ in range(n)]
    for y in range(n):
        for x in range(n):
            d = float(np.hypot(x - 10, y - 10))
            if d <= 4.5:
                align = ((x - 10) * dx_w + (y - 10) * dy_w) / max(d, 0.5)
                p = 0.03 + (0.28 if g0[y][x] > 0 else 0.0) + max(0.0, align) * 0.25 / (1.0 + 0.4 * d)
                if rng.random() < min(0.85, p):
                    g1[y][x] = 1.0
    return ch, g1


def main() -> None:
    honest_ml = CalibratedSpatioMLMiner(1, "hk_ml")
    honest_phys = WindSlopePhysicsMiner(2, "hk_phys")
    honest_iso = IsotropicDiffusionMiner(3, "hk_iso")
    lazy = LazyStaticMiner(4, "hk_lazy")
    copycat = CopycatAdversaryMiner(5, "hk_copy", target_miner=honest_ml, noise_eps=0.0002)
    noise = RandomNoiseMiner(6, "hk_noise")

    # Also test 3 simultaneous Sybil clones of honest_phys
    sybils = [WindSlopePhysicsMiner(10 + k, f"hk_sybil_{k}", f"SybilClone-{k}") for k in range(3)]

    ema: dict[int, float] = {}
    for seed in range(100, 110):
        ch, g1 = build_round(seed)
        fcs = [
            honest_ml.forecast(ch, simulated_extra_latency_ms=40.0),
            honest_phys.forecast(ch, simulated_extra_latency_ms=55.0),
            honest_iso.forecast(ch, simulated_extra_latency_ms=30.0),
            lazy.forecast(ch, simulated_extra_latency_ms=10.0),
            copycat.forecast(ch, simulated_extra_latency_ms=280.0),
            noise.forecast(ch, simulated_extra_latency_ms=25.0),
            *[s.forecast(ch, simulated_extra_latency_ms=120.0 + k) for k, s in enumerate(sybils)],
        ]
        settlement, ema = settle_round(ch, fcs, g1, "2026-12-24T12:00:00+00:00", ema)

    print("=== 10-SEED ADVERSARIAL ANTI-GAMING SIMULATION RESULTS ===")
    by_uid = {s.uid: s for s in settlement.miner_scores}
    for s in settlement.miner_scores:
        flags = []
        if s.copycat_flag:
            flags.append("COPYCAT->0")
        if s.sybil_flag:
            flags.append("SYBIL-DILUTED")
        if s.skill_vs_static <= 0:
            flags.append("BELOW-STATIC->0")
        flag_str = ",".join(flags) if flags else "HONEST"
        print(
            f"  UID {s.uid:2d} | {s.miner_name:22s} | Weight={s.normalized_weight:6.2%} | "
            f"Brier={s.brier_score:.4f} | Status={flag_str}"
        )

    assert by_uid[4].normalized_weight == 0.0, "Lazy static miner must earn 0%"
    assert by_uid[5].normalized_weight == 0.0, "Delayed copycat miner must earn 0%"
    assert by_uid[6].normalized_weight == 0.0, "Random noise miner must earn 0%"
    sybil_coalition = sum(by_uid[10 + k].normalized_weight for k in range(3))
    assert sybil_coalition < by_uid[1].normalized_weight, "Sybil coalition must earn less than single honest miner"

    out = ROOT / "docs" / "adversarial_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([s.to_dict() for s in settlement.miner_scores], indent=2))
    print(f"\nALL ADVERSARIAL INVARIANTS PASSED! Saved proof to {out}")


if __name__ == "__main__":
    main()
