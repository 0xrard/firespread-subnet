# Contributing to FireSpread

Thank you for your interest in contributing to **FireSpread** — an open-source Bittensor wildfire spread forecasting subnet (**Testnet NetUID `781`**).

## Ways to Contribute

1. **Run or Build a Better Fire-Spread Miner**
   - Follow [`docs/MINING.md`](docs/MINING.md) to run a standalone `sr25519`-signed HTTP miner node on Bittensor Testnet **NetUID `781`**.
   - Compete against the reference miners (`EmberML-WindSlope`, `RothermelWind-CA`, `IsotropicKernel-Base`) with your own physics, ML, or satellite-fusion model.
   - **CI request-signing hotkey (allowlist this):** `TBA`: the maintainer will publish this address here once the CI signing key is configured. After it is published, pass it via `--allowed-validators` or `FIRESPREAD_ALLOWED_VALIDATORS`. Until then, the scheduled GitHub Actions validator does not query external miners.
2. **Improve Data & Features**
   - Multi-region bounding boxes (Indonesia peatland fires, Western North America, Mediterranean Europe).
   - Vegetation/fuel layers (e.g., Sentinel-2 NDVI / land-cover masks) or geostationary satellite ingestion (Himawari-9 / GOES-18).
3. **Frontend & Accessibility**
   - Improvements to the zero-wallet MapLibre GL map and `AI Network` inspection interface in [`web/`](web/).
4. **Bug Reports**
   - Open a public GitHub Issue for non-exploitable bugs (UI, docs, or scoring edge cases that are not attack vectors), with reproduction steps.
   - Report vulnerabilities and incentive/anti-gaming exploits privately as described in [`SECURITY.md`](SECURITY.md). Do not open a public issue for an exploit.

## Contribution Workflow

Contributors do **not** need write access.

1. Fork [`0xrard/firespread-subnet`](https://github.com/0xrard/firespread-subnet) and create a short descriptive branch (`docs/…`, `fix/…`, `feat/…`, or `miner/…`).
2. Open a pull request against `main`.
3. The maintainer [@0xrard](https://github.com/0xrard) reviews and merges.
4. This repository currently has **no pull-request CI workflow**. The only GitHub Actions workflow is the scheduled live sync (`.github/workflows/sync-live-fires.yml`), which runs on `schedule` / `workflow_dispatch`, not on PRs. Run `pytest -v` and, for frontend changes, `npm run build` locally before opening the PR.
5. Workflows from forks do **not** receive repository secrets. Do not expect a fork PR to sign miner requests, sync Supabase, submit weights, or use the CI signing key. The weight-submission secret `FIRESPREAD_TESTNET_VALIDATOR_HOTKEY` is injected only on default-branch `schedule` / `workflow_dispatch` runs.

## Local Development Setup

### Python Subnet & Tests
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -v
```

### Next.js Web Frontend
```bash
cd web
npm install
npm run dev
npm run build
```

## Pull Request Checklist

- Keep changes focused and well-scoped.
- Ensure `pytest -v` passes (all scoring, ocean-mask, and signed `sr25519` protocol tests) for Python changes.
- Ensure `npm run build` succeeds with zero lint/type errors for frontend changes in `web/`.
- **Never commit secrets, `.env` files, API keys, or `~/.bittensor/wallets` private keys.**

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
