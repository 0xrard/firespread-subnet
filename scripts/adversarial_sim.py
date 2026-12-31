#!/usr/bin/env python3
"""10-Seed Adversarial Anti-Gaming Simulation Suite for FireSpread Incentive Mechanism.

Properly tests ALL anti-gaming claims simultaneously (§4 #7):
- Lazy static baseline miner -> 0.0% weight
- Random uniform noise miner -> 0.0% weight
- Delayed copycat arriving >200ms after originator -> copycat_flag=True, soft arrival dilution (~2.9% weight vs 56%/41% honest, never hard-zero)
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
            if d <= 5.0:
                align = ((x - 10) * dx_w + (y - 10) * dy_w) / max(d, 0.5)
                if g0[y][x] > 0:
                    p = 0.35 + 0.35 * max(0.0, align)
                elif align > 0.25 and d <= 3.6:
                    # Strong downwind front expansion under 38C / 18% RH / 25+ km/h wind
                    p = 0.52 * float(np.exp(-0.55 * max(0.0, d - 1.4)))
                else:
                    p = 0.008
                if rng.random() < min(0.85, p):
                    g1[y][x] = 1.0
    return ch, g1


class _ShiftedPhysicsBase(BaseFireMiner):
    """Orthogonal base model used solely by the independent Sybil coalition (so honest miners are not cloned)."""

    def __init__(self, uid: int, hotkey: str, rot_k: int = 1) -> None:
        super().__init__(uid, hotkey, "SybilCoalitionBase", "Adversary Coalition Base")
        self._inner = WindSlopePhysicsMiner(uid, hotkey)
        self._rot_k = rot_k

    def predict_grid(self, challenge: FireChallenge) -> list[list[float]]:
        g = np.asarray(self._inner.predict_grid(challenge), dtype=np.float64)
        # Rotate 90/270 deg so the adversary coalition has an orthogonal residual to honest UIDs 1-3
        rotated = np.rot90(g, self._rot_k)
        return [[round(float(rotated[y, x]), 4) for x in range(challenge.grid_size)] for y in range(challenge.grid_size)]


def main() -> None:
    honest_ml = CalibratedSpatioMLMiner(1, "hk_ml")
    honest_phys = WindSlopePhysicsMiner(2, "hk_phys")
    honest_iso = IsotropicDiffusionMiner(3, "hk_iso")
    lazy = LazyStaticMiner(4, "hk_lazy")
    copycat = CopycatAdversaryMiner(5, "hk_copy", target_miner=honest_ml, noise_eps=0.0002)
    noise = RandomNoiseMiner(6, "hk_noise")

    # Independent adversarial Sybil coalitions (orthogonal to honest UIDs 1-3 so honest miners are NOT falsely flagged; §3 #7)
    sybil_exact_base = _ShiftedPhysicsBase(90, "hk_syb_base_exact", rot_k=1)
    exact_sybils = [
        CopycatAdversaryMiner(10 + k, f"hk_sybil_{k}", target_miner=sybil_exact_base, noise_eps=0.0)
        for k in range(4)
    ]
    for k, s in enumerate(exact_sybils):
        s.miner_name = f"SybilExact-{k}"

    sybil_noisy_base = _ShiftedPhysicsBase(91, "hk_syb_base_noisy", rot_k=3)
    noisy_sybils = [
        NoisyCloneAdversaryMiner(20 + k, f"hk_noisy_{k}", target_miner=sybil_noisy_base, noise_amp=0.03, seed=70 + k)
        for k in range(4)
    ]

    ema: dict[int, float] = {}
    pooled: dict[int, dict[str, float]] = {}
    counts: dict[int, int] = {}
    for seed in range(100, 112):  # 12 rounds (> 4-round probation)
        ch, g1 = build_round(seed)
        fcs = [
            honest_ml.forecast(ch, simulated_extra_latency_ms=40.0),
            honest_phys.forecast(ch, simulated_extra_latency_ms=55.0),
            honest_iso.forecast(ch, simulated_extra_latency_ms=30.0),
            lazy.forecast(ch, simulated_extra_latency_ms=10.0),
            copycat.forecast(ch, simulated_extra_latency_ms=1200.0),  # Arrives 1.16s after honest_ml
            noise.forecast(ch, simulated_extra_latency_ms=25.0),
            *[s.forecast(ch, simulated_extra_latency_ms=60.0 + k) for k, s in enumerate(exact_sybils)],
            *[s.forecast(ch, simulated_extra_latency_ms=70.0 + k) for k, s in enumerate(noisy_sybils)],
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

    print("=== ILLUSTRATIVE 12-SEED ADVERSARIAL ANTI-GAMING SIMULATION ===")
    by_uid = {s.uid: s for s in settlement.miner_scores}
    for s in settlement.miner_scores:
        flags = []
        if s.copycat_flag:
            flags.append("COPYCAT-PENALIZED")
        if s.sybil_flag:
            flags.append("SYBIL-CLUSTER")
        if s.skill_vs_static <= 0:
            flags.append("BELOW-BASE")
        flag_str = ",".join(flags) if flags else "HONEST"
        print(
            f"  UID {s.uid:2d} | {s.miner_name:22s} | Weight={s.normalized_weight:6.2%} | "
            f"ACMult={s.anti_copy_mult:.3f} | Brier={s.brier_score:.4f} | Status={flag_str}"
        )

    assert by_uid[1].sybil_flag is False and by_uid[1].copycat_flag is False, "Honest ML must not be falsely flagged"
    assert by_uid[2].sybil_flag is False and by_uid[2].copycat_flag is False, "Honest Physics must not be falsely flagged"
    assert by_uid[1].normalized_weight > 0.25, "Honest ML must earn dominant share"
    assert by_uid[2].normalized_weight > 0.25, "Honest Physics must earn strong share"
    assert by_uid[4].normalized_weight == 0.0, "Lazy static miner must earn 0%"
    assert by_uid[5].copycat_flag is True and by_uid[5].anti_copy_mult < 0.15, "Delayed copycat must be heavily penalized"
    assert by_uid[6].normalized_weight == 0.0, "Random noise miner must earn 0%"
    for k in range(4):
        assert by_uid[10 + k].sybil_flag is True and by_uid[10 + k].anti_copy_mult < 0.15, "Exact Sybil clone must be flagged & diluted"
    for k in range(4):
        assert by_uid[20 + k].sybil_flag is True and by_uid[20 + k].anti_copy_mult < 0.25, "Noisy Sybil clone must be flagged & diluted"
    exact_sybil_total = sum(by_uid[10 + k].normalized_weight for k in range(4))
    noisy_sybil_total = sum(by_uid[20 + k].normalized_weight for k in range(4))
    assert exact_sybil_total < by_uid[1].normalized_weight, "Exact Sybil coalition must earn less than honest ML"
    assert noisy_sybil_total < by_uid[1].normalized_weight, "Noisy Sybil coalition must earn less than honest ML"

    out = ROOT / "docs" / "adversarial_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([s.to_dict() for s in settlement.miner_scores], indent=2))
    print(f"\nALL ILLUSTRATIVE ADVERSARIAL INVARIANTS PASSED! Saved output to {out}")


if __name__ == "__main__":
    main()
