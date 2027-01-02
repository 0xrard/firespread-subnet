"""Bittensor v11 chain client wrapper for Testnet/Mainnet metagraph reads and weight commits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import ipaddress

import bittensor as bt
from bittensor.wallet import Wallet


def is_public_routable_ip(ip_str: str) -> bool:
    """Return True iff ip_str is a valid globally routable public IPv4/IPv6 address (SSRF defense B-07)."""
    if not ip_str:
        return False
    try:
        addr = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    if (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return False
    return bool(getattr(addr, "is_global", True))


def validate_axon_endpoint(ip: str, port: int, allow_private: bool = False) -> str | None:
    """Validate IP and TCP port (1..65535) before constructing a miner HTTP URL."""
    try:
        p = int(port)
    except (TypeError, ValueError):
        return None
    if p < 1 or p > 65535:
        return None
    ip_clean = str(ip or "").strip()
    if not ip_clean or ip_clean in {"0.0.0.0", "::"}:
        return None
    try:
        addr = ipaddress.ip_address(ip_clean)
    except ValueError:
        return None
    if not allow_private and not is_public_routable_ip(ip_clean):
        return None
    host = f"[{addr.compressed}]" if addr.version == 6 else addr.compressed
    return f"http://{host}:{p}"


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
        wallet_path: str | None = None,
        wallet: Wallet | None = None,
    ) -> None:
        self.network = network
        self.netuid = netuid
        self.wallet_name = wallet_name
        self.hotkey_name = hotkey_name
        self.wallet_path = wallet_path
        self._sub: bt.Subtensor | None = None
        self._wallet: Wallet | None = wallet

    def connect(self) -> bt.Subtensor:
        if self._sub is None:
            self._sub = bt.Subtensor(network=self.network)
        return self._sub

    def wallet(self) -> Wallet:
        if self._wallet is None:
            kwargs: dict[str, Any] = {"name": self.wallet_name, "hotkey": self.hotkey_name}
            if self.wallet_path:
                kwargs["path"] = self.wallet_path
            self._wallet = Wallet(**kwargs)
        return self._wallet

    def loaded_hotkey_ss58(self) -> str:
        return str(self.wallet().hotkey.ss58_address)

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
                    "validator_permit": bool(getattr(n, "validator_permit", False)),
                    "active": bool(getattr(n, "active", False)),
                    "last_update": int(getattr(n, "last_update", 0) or 0),
                    "axon_ip": axon_ip,
                    "axon_port": axon_port,
                }
            )
        return rows

    def _storage_query(self, name: str, params: list[Any] | None = None) -> Any:
        sub = self.connect()
        item = getattr(bt.storage.SubtensorModule, name)
        return sub.query(item, params) if params is not None else sub.query(item)

    def get_weight_timing(self, uid: int = 0, netuid: int | None = None) -> dict[str, Any]:
        """Read-only timing data used to respect rate limits and the activity cutoff."""
        nid = netuid if netuid is not None else self.netuid
        block = int(self.current_block()["block"])
        hyperparameters: dict[str, Any] = {}
        try:
            raw_hp = self.connect().subnets.subnet_hyperparameters(netuid=nid)
            if isinstance(raw_hp, dict):
                hyperparameters = raw_hp
        except Exception:
            hyperparameters = {}
        rate_limit = int(hyperparameters.get("weights_rate_limit") or 100)
        activity_cutoff = int(hyperparameters.get("activity_cutoff") or 5000)
        last_update = None
        try:
            last_updates = self._storage_query("LastUpdate", [nid])
            if isinstance(last_updates, (list, tuple)) and 0 <= int(uid) < len(last_updates):
                last_update = int(last_updates[int(uid)])
        except Exception:
            last_update = None
        if last_update is None:
            try:
                for row in self.get_metagraph_summary(netuid=nid):
                    if int(row["uid"]) == int(uid):
                        last_update = int(row.get("last_update") or 0) or None
                        break
            except Exception:
                last_update = None
        blocks_since = None if last_update is None else max(0, block - int(last_update))
        return {
            "block": block,
            "uid": int(uid),
            "last_update": last_update,
            "blocks_since_last_update": blocks_since,
            "weights_rate_limit": rate_limit,
            "activity_cutoff": activity_cutoff,
            "weights_version": int(hyperparameters.get("weights_version") or 0),
            "commit_reveal_weights_enabled": bool(hyperparameters.get("commit_reveal_weights_enabled", True)),
            "min_allowed_weights": int(hyperparameters.get("min_allowed_weights") or 1),
            "max_weights_limit": int(hyperparameters.get("max_weights_limit") or 65535),
        }

    def get_owner_fallback_target(self, netuid: int | None = None) -> dict[str, Any]:
        """Return the subnet owner UID used as the all-zero weight fallback.

        On Bittensor, miner emission directed at owner hotkeys is withheld and then
        burned or recycled according to `RecycleOrBurn`.
        """
        nid = netuid if netuid is not None else self.netuid
        if nid is None:
            raise RuntimeError("No NetUID configured")
        owner_hotkey = str(self._storage_query("SubnetOwnerHotkey", [nid]) or "").strip()
        owner_coldkey = str(self._storage_query("SubnetOwner", [nid]) or "").strip()
        recycle_or_burn = str(self._storage_query("RecycleOrBurn", [nid]) or "Burn")
        owner_uid = None
        if owner_hotkey:
            try:
                raw_uid = self._storage_query("Uids", [nid, owner_hotkey])
                if raw_uid is not None:
                    owner_uid = int(raw_uid)
            except Exception:
                owner_uid = None
        registered_hotkey = ""
        if owner_uid is None or not owner_hotkey:
            for row in self.get_metagraph_summary(netuid=nid):
                if owner_hotkey and str(row.get("hotkey", "")).strip() == owner_hotkey:
                    owner_uid = int(row["uid"])
                    registered_hotkey = owner_hotkey
                    break
        else:
            for row in self.get_metagraph_summary(netuid=nid):
                if int(row["uid"]) == int(owner_uid):
                    registered_hotkey = str(row.get("hotkey", "")).strip()
                    break
        if owner_uid is None:
            raise RuntimeError("Subnet owner hotkey is not registered on the metagraph")
        if registered_hotkey and owner_hotkey and registered_hotkey != owner_hotkey:
            raise RuntimeError("Subnet owner UID hotkey does not match SubnetOwnerHotkey")
        min_allowed_weights = 1
        try:
            hp = self.connect().subnets.subnet_hyperparameters(netuid=nid)
            if isinstance(hp, dict):
                min_allowed_weights = int(hp.get("min_allowed_weights") or 1)
        except Exception:
            min_allowed_weights = 1
        return {
            "uid": int(owner_uid),
            "hotkey": owner_hotkey or registered_hotkey,
            "coldkey": owner_coldkey,
            "recycle_or_burn": recycle_or_burn,
            "min_allowed_weights": min_allowed_weights,
        }

    def verify_validator_hotkey(
        self,
        expected_ss58: str,
        uid: int = 0,
        netuid: int | None = None,
    ) -> dict[str, Any]:
        """Confirm the loaded wallet hotkey is the registered validator UID."""
        loaded = self.loaded_hotkey_ss58()
        expected = str(expected_ss58 or "").strip()
        if not expected:
            raise RuntimeError("Expected validator hotkey is empty")
        if loaded != expected:
            raise RuntimeError(
                f"Loaded hotkey {loaded} does not match expected validator hotkey {expected}"
            )
        rows = {int(row["uid"]): row for row in self.get_metagraph_summary(netuid=netuid)}
        row = rows.get(int(uid))
        if row is None:
            raise RuntimeError(f"Validator UID {uid} is not registered on the metagraph")
        registered = str(row.get("hotkey", "")).strip()
        if registered != loaded:
            raise RuntimeError(
                f"Registered UID {uid} hotkey {registered} does not match loaded hotkey {loaded}"
            )
        if not bool(row.get("validator_permit", False)) and int(uid) != 0:
            raise RuntimeError(f"UID {uid} does not hold a validator permit")
        return {"uid": int(uid), "hotkey": loaded, "validator_permit": bool(row.get("validator_permit", False))}

    def discover_axon_endpoints(
        self,
        netuid: int | None = None,
        allow_private: bool = False,
        exclude_uids: set[int] | None = None,
        exclude_validator_uid0: bool = True,
    ) -> dict[int, str]:
        """Return `{uid: 'http://ip:port'}` for registered miner UIDs with validated public Axons (B-02 + B-07).

        Excludes validator UID 0 (and any `exclude_uids`) so validators never query themselves as miners.
        """
        excluded = set(int(u) for u in (exclude_uids or set()))
        if exclude_validator_uid0:
            excluded.add(0)
        endpoints: dict[int, str] = {}
        for row in self.get_metagraph_summary(netuid=netuid):
            uid = int(row["uid"])
            if uid in excluded:
                continue
            if exclude_validator_uid0 and bool(row.get("validator_permit", False)) and uid == 0:
                continue
            url = validate_axon_endpoint(
                ip=str(row.get("axon_ip", "")),
                port=int(row.get("axon_port", 0) or 0),
                allow_private=allow_private,
            )
            if url is not None:
                endpoints[uid] = url
        return endpoints

    def discover_validator_hotkeys(self, netuid: int | None = None, min_stake: float = 0.0) -> set[str]:
        """Return ss58 hotkeys holding validator_permit (or stake >= min_stake) on metagraph (B-03)."""
        allowed: set[str] = set()
        for row in self.get_metagraph_summary(netuid=netuid):
            hk = str(row.get("hotkey", "")).strip()
            if not hk:
                continue
            has_permit = bool(row.get("validator_permit", False))
            try:
                stake_val = float(str(row.get("total_stake", "0")).replace("τ", "").strip() or 0.0)
            except ValueError:
                stake_val = 0.0
            if has_permit or (min_stake > 0.0 and stake_val >= min_stake) or int(row.get("uid", -1)) == 0:
                allowed.add(hk)
        return allowed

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

        network_name = str(self.network or "").strip().lower()
        if network_name not in {"test", "testnet"}:
            return WeightSubmissionResult(
                success=False,
                mode="refused",
                netuid=int(nid),
                block=None,
                extrinsic_id=None,
                message=f"Refusing to submit weights on network={self.network!r}; only Bittensor testnet is allowed",
                uids=uids,
                weights=weights,
            )
        if int(nid) != 781:
            return WeightSubmissionResult(
                success=False,
                mode="refused",
                netuid=int(nid),
                block=None,
                extrinsic_id=None,
                message=f"Refusing to submit weights on netuid={nid}; only testnet NetUID 781 is allowed",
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

        commit_message = ""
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
            commit_message = str(res.message)
            if not self._should_fallback_to_set_weights(sub, nid, commit_message):
                return WeightSubmissionResult(
                    success=False,
                    mode="commit_weights",
                    netuid=nid,
                    block=blk,
                    extrinsic_id=getattr(res, "extrinsic_id", None),
                    message=commit_message,
                    uids=uids,
                    weights=norm_w,
                )

        # Fallback to SetWeights only when commit-reveal is actually unavailable.
        # SetWeights auto-selects the subnet's configured path in Bittensor v11.
        res = sub.execute(
            bt.SetWeights(
                netuid=nid,
                uids=uids,
                weights=norm_w,
                version_key=version_key,
            ),
            w,
        )
        fallback_msg = str(res.message)
        if commit_message:
            fallback_msg = f"commit_weights failed ({commit_message}); set_weights: {fallback_msg}"
        return WeightSubmissionResult(
            success=bool(res.success),
            mode="set_weights",
            netuid=nid,
            block=blk,
            extrinsic_id=getattr(res, "extrinsic_id", None),
            message=fallback_msg,
            uids=uids,
            weights=norm_w,
        )

    def _should_fallback_to_set_weights(self, sub: Any, netuid: int, message: str) -> bool:
        """Fall back from CommitWeights to SetWeights only when commit-reveal is disabled."""
        msg = (message or "").lower()
        disabled_markers = (
            "commit reveal disabled",
            "commit-reveal disabled",
            "commit_reveal disabled",
            "commit reveal is not enabled",
            "commit-reveal is not enabled",
            "commit reveal not enabled",
            "commit-reveal not enabled",
            "commit_reveal_weights_enabled is false",
            "commit reveal weights disabled",
        )
        if any(marker in msg for marker in disabled_markers):
            return True
        try:
            hyperparameters = sub.subnets.subnet_hyperparameters(netuid=netuid)
            enabled = None
            if isinstance(hyperparameters, dict):
                enabled = hyperparameters.get("commit_reveal_weights_enabled")
            else:
                enabled = getattr(hyperparameters, "commit_reveal_weights_enabled", None)
            if enabled is False or enabled == 0:
                return True
        except Exception:
            return False
        return False
