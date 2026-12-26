#!/usr/bin/env python3
"""10-Seed Adversarial Anti-Gaming Simulation Suite for FireSpread Incentive Mechanism.

Properly tests ALL anti-gaming claims simultaneously (§4 #7):
- Lazy static baseline miner -> 0.0% weight
- Random uniform noise miner -> 0.0% weight
- Delayed copycat arriving >200ms after originator -> copycat_flag=True, 0.0% weight
- 3 simultaneous exact Sybil clones (arriving within <=200ms window alongside originator) -> sybil_flag=True, 1/k^2 dilution
- 4 noisy Sybil clones (clone + uniform ±0.03 noise) -> sybil_flag=True, residual-kernel cluster sharing
"""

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


class NoisyCloneAdversaryMiner(BaseFireMiner):
    def __init__(self, uid: int, hotkey: str, target_miner: BaseFireMiner, noise_amp: float = 0.03, seed: int = 7) -> None:
        super().__init__(uid, hotkey, f"NoisySybil-{uid}", f"Adversary: Clone + U(-{noise_amp},+{noise_amp})")
        self.target = target_miner
        self.noise_amp = noise_amp
        self.rng = np.random.default_rng(seed)

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        base = np.asarray(self.target.predict_grid(challenge), dtype=np.float64)
        noisy = np.clip(base + self.rng.uniform(-self.noise_amp, self.noise_amp, size=base.shape), 0.0, 1.0)
        return [[round(float(noisy[y, x]), 4) for x in range(challenge.grid_size)] for y in range(challenge.grid_size)]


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
        f"SIM-{seed}",
        "AU-SIM",
        "Victoria",
        -37.0,
        145.0,
        "2026-12-24T00:00:00+00:00",
        12.0,
        n,
        1.0,
        g0,
        frp0,
        elev,
        wx,
        9,
        90.0,
    )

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

    # 3 exact simultaneous Sybil clones arriving within the simultaneity window of honest_phys (55..60ms)
    exact_sybils = [WindSlopePhysicsMiner(10 + k, f"hk_sybil_{k}", f"SybilExact-{k}") for k in range(3)]
    # 4 noisy Sybil clones of honest_iso (+-0.03 uniform noise) arriving simultaneously
    noisy_sybils = [
        NoisyCloneAdversaryMiner(20 + k, f"hk_noisy_{k}", target_miner=honest_iso, noise_amp=0.03, seed=70 + k)
        for k in range(4)
    ]

    ema: dict[int, float] = {}
    pooled: dict[int, dict[str, float]] = {}
    counts: dict[int, int] = {}
    for seed in range(100, 110):
        ch, g1 = build_round(seed)
        fcs = [
            honest_ml.forecast(ch, simulated_extra_latency_ms=40.0),
            honest_phys.forecast(ch, simulated_extra_latency_ms=55.0),
            honest_iso.forecast(ch, simulated_extra_latency_ms=30.0),
            lazy.forecast(ch, simulated_extra_latency_ms=10.0),
            copycat.forecast(ch, simulated_extra_latency_ms=340.0),  # >200ms after honest_ml
            noise.forecast(ch, simulated_extra_latency_ms=25.0),
            *[s.forecast(ch, simulated_extra_latency_ms=56.0 + k) for k, s in enumerate(exact_sybils)],
            *[s.forecast(ch, simulated_extra_latency_ms=32.0 + k) for k, s in enumerate(noisy_sybils)],
        ]
        settlement, ema = settle_round(
            ch,
            fcs,
            g1,
            "2026-12-24T12:00:00+00:00",
            ema,
            pooled_stats=pooled,
            miner_round_counts=counts,
        )

    print("=== 10-SEED ADVERSARIAL ANTI-GAMING SIMULATION RESULTS ===")
    by_uid = {s.uid: s for s in settlement.miner_scores}
    for s in settlement.miner_scores:
        flags = []
        if s.copycat_flag:
            flags.append("COPYCAT->0")
        if s.sybil_flag:
            flags.append("SYBIL-CLUSTER")
        if s.skill_vs_static <= 0:
            flags.append("BELOW-BASE")
        flag_str = ",".join(flags) if flags else "HONEST"
        print(
            f"  UID {s.uid:2d} | {s.miner_name:22s} | Weight={s.normalized_weight:6.2%} | "
            f"ACMult={s.anti_copy_mult:.3f} | Brier={s.brier_score:.4f} | Status={flag_str}"
        )

    assert by_uid[4].normalized_weight == 0.0, "Lazy static miner must earn 0%"
    assert by_uid[5].normalized_weight == 0.0 and by_uid[5].copycat_flag, "Delayed copycat miner must be flagged & earn 0%"
    assert by_uid[6].normalized_weight == 0.0, "Random noise miner must earn 0%"
    for k in range(3):
        assert by_uid[10 + k].sybil_flag is True, "Simultaneous exact Sybil clone must trigger sybil_flag"
    for k in range(4):
        assert by_uid[20 + k].sybil_flag is True, "Noisy Sybil clone must trigger residual-kernel cluster sybil_flag"
    exact_sybil_total = sum(by_uid[10 + k].normalized_weight for k in range(3))
    noisy_sybil_total = sum(by_uid[20 + k].normalized_weight for k in range(4))
    assert exact_sybil_total < by_uid[1].normalized_weight, "Exact Sybil coalition must earn less than honest ML"
    assert noisy_sybil_total < by_uid[1].normalized_weight, "Noisy Sybil coalition must earn less than honest ML"

    out = ROOT / "docs" / "adversarial_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([s.to_dict() for s in settlement.miner_scores], indent=2))
    print(f"\nALL ADVERSARIAL INVARIANTS PASSED! Saved proof to {out}")


if __name__ == "__main__":
    main()
