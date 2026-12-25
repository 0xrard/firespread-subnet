"""Bittensor v11 chain client wrapper for Testnet/Mainnet metagraph reads and weight commits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import bittensor as bt
from bittensor.wallet import Wallet


@dataclass
class WeightSubmissionResult:
    success: bool
    mode: str  # "commit_weights" | "set_weights" | "dry_run"
    netuid: int
    block: int | None
    extrinsic_id: str | None
    message: str
    uids: list[int]
    weights: list[float]


class BittensorChainClient:
    def __init__(
        self,
        network: str = "test",
        netuid: int | None = None,
        wallet_name: str = "firespread_testnet",
        hotkey_name: str = "validator",
    ) -> None:
        self.network = network
        self.netuid = netuid
        self.wallet_name = wallet_name
        self.hotkey_name = hotkey_name
        self._sub: bt.Subtensor | None = None
        self._wallet: Wallet | None = None

    def connect(self) -> bt.Subtensor:
        if self._sub is None:
            self._sub = bt.Subtensor(network=self.network)
        return self._sub

    def wallet(self) -> Wallet:
        if self._wallet is None:
            self._wallet = Wallet(name=self.wallet_name, hotkey=self.hotkey_name)
        return self._wallet

    def current_block(self) -> dict[str, Any]:
        sub = self.connect()
        return dict(sub.chain.timestamp())

    def get_metagraph_summary(self, netuid: int | None = None) -> list[dict[str, Any]]:
        nid = netuid if netuid is not None else self.netuid
        if nid is None:
            return []
        sub = self.connect()
        mg = sub.subnets.metagraph(netuid=nid)
        rows = []
        for n in mg:
            axon = getattr(n, "axon", None)
            axon_ip = str(getattr(axon, "ip", "") or "") if axon is not None else ""
            axon_port = int(getattr(axon, "port", 0) or 0) if axon is not None else 0
            rows.append(
                {
                    "uid": int(n.uid),
                    "hotkey": str(n.hotkey),
                    "coldkey": str(n.coldkey),
                    "incentive": float(getattr(n, "incentive", 0.0)),
                    "trust": float(getattr(n, "trust", 0.0)),
                    "consensus": float(getattr(n, "consensus", 0.0)),
                    "dividends": float(getattr(n, "dividends", 0.0)),
                    "emission": str(getattr(n, "emission", "0")),
                    "total_stake": str(getattr(n, "total_stake", "0")),
                    "axon_ip": axon_ip,
                    "axon_port": axon_port,
                }
            )
        return rows

    def discover_axon_endpoints(self, netuid: int | None = None) -> dict[int, str]:
        """Return `{uid: 'http://ip:port'}` for all registered miners advertising a routable Axon on-chain."""
        endpoints: dict[int, str] = {}
        for row in self.get_metagraph_summary(netuid=netuid):
            ip = row.get("axon_ip", "")
            port = int(row.get("axon_port", 0))
            if ip and ip not in {"0.0.0.0", "::"} and port > 0:
                endpoints[int(row["uid"])] = f"http://{ip}:{port}"
        return endpoints

    def serve_axon(self, ip: str, port: int, netuid: int | None = None) -> dict[str, Any]:
        """Publish this miner's HTTP endpoint on-chain using Bittensor v11 `bt.ServeAxon`."""
        nid = netuid if netuid is not None else self.netuid
        if nid is None:
            return {"success": False, "message": "No NetUID configured"}
        sub = self.connect()
        w = self.wallet()
        res = sub.execute(bt.ServeAxon(netuid=nid, ip=ip, port=int(port)), w)
        return {
            "success": bool(res.success),
            "netuid": nid,
            "ip": ip,
            "port": int(port),
            "extrinsic_id": getattr(res, "extrinsic_id", None),
            "message": str(res.message),
        }

    def submit_weights(
        self,
        uids: list[int],
        weights: list[float],
        netuid: int | None = None,
        use_commit_reveal: bool = True,
        version_key: int = 1,
    ) -> WeightSubmissionResult:
        """Submit normalized miner weights on-chain using Bittensor v11 intents."""
        nid = netuid if netuid is not None else self.netuid
        if nid is None:
            return WeightSubmissionResult(
                success=False,
                mode="dry_run",
                netuid=-1,
                block=None,
                extrinsic_id=None,
                message="No NetUID configured yet; running in local/dry-run mode.",
                uids=uids,
                weights=weights,
            )

        sub = self.connect()
        w = self.wallet()
        block_info = self.current_block()
        blk = int(block_info["block"])

        # Normalize strictly to sum=1.0
        total = sum(max(0.0, float(x)) for x in weights)
        norm_w = [max(0.0, float(x)) / total if total > 0 else 0.0 for x in weights]

        if use_commit_reveal:
            res = sub.execute(
                bt.CommitWeights(
                    netuid=nid,
                    uids=uids,
                    weights=norm_w,
                    version_key=version_key,
                ),
                w,
            )
            if res.success:
                return WeightSubmissionResult(
                    success=True,
                    mode="commit_weights",
                    netuid=nid,
                    block=blk,
                    extrinsic_id=getattr(res, "extrinsic_id", None),
                    message=str(res.message),
                    uids=uids,
                    weights=norm_w,
                )

        # Fallback to direct SetWeights (e.g. if commit-reveal is disabled on subnet)
        res = sub.execute(
            bt.SetWeights(
                netuid=nid,
                uids=uids,
                weights=norm_w,
                version_key=version_key,
            ),
            w,
        )
        return WeightSubmissionResult(
            success=bool(res.success),
            mode="set_weights",
            netuid=nid,
            block=blk,
            extrinsic_id=getattr(res, "extrinsic_id", None),
            message=str(res.message),
            uids=uids,
            weights=norm_w,
        )
