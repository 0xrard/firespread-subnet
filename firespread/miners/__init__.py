"""Reference FireSpread Miners representing 4 distinct strategies on Testnet."""

from firespread.miners.base import BaseFireMiner
from firespread.miners.isotropic_miner import IsotropicDiffusionMiner
from firespread.miners.lazy_miner import CopycatAdversaryMiner, LazyStaticMiner
from firespread.miners.ml_miner import CalibratedSpatioMLMiner
from firespread.miners.physics_miner import WindSlopePhysicsMiner

__all__ = [
    "BaseFireMiner",
    "CalibratedSpatioMLMiner",
    "WindSlopePhysicsMiner",
    "IsotropicDiffusionMiner",
    "LazyStaticMiner",
    "CopycatAdversaryMiner",
]
