# Automatic Testnet Weight Submission

FireSpread can submit validator weights to **Bittensor testnet NetUID 781** from the existing scheduled GitHub Actions workflow. After the owner creates one new repository secret, scheduled and manually dispatched runs on `main` submit weights without a laptop, server, or always-on validator node.

This path never uses the coldkey. The request-signing secret `FIRESPREAD_VALIDATOR_SIGNING_MNEMONIC` / `FIRESPREAD_VALIDATOR_SIGNING_URI` stays separate and is still used only to query miners.

## What gets submitted

1. The live cycle computes miner scores exactly as before. Dashboard `normalized_weight` values stay those miner scores.
2. If at least one registered miner has positive weight, the validator submits that miner vector.
3. If every miner weight is zero, the validator does **not** skip submission. Skipping would leave the previous on-chain weights in place. Instead it submits the all-zero fallback described below.
4. Submission uses commit-reveal when the subnet has it enabled. On NetUID 781, `commit_reveal_weights_enabled = true` and `commit_reveal_period = 1` tempo. The chain auto-reveals timelocked commits; no separate reveal job is required.
5. The workflow respects `weights_rate_limit` (100 blocks on NetUID 781). It submits when the weight vector changes, retries after a failure, and otherwise resubmits on a keepalive interval well inside `activity_cutoff` (5000 blocks).

## All-zero fallback

Read-only inspection of testnet 781 on 2027-01-02 found:

| Setting | Live value |
|---|---|
| Subnet owner coldkey | `5HfvHjrEbRezLKGvgCiihyJmnZkDBMZxqKAmX6hVaB43LFTs` |
| Subnet owner hotkey | `5H6NXwsc9bQ7V5cmQH56ckxwkAnVd9vNNJ7RCYEx6782x2u9` |
| Owner UID | **0** (same hotkey as the validator) |
| `RecycleOrBurn` | **Burn** |
| `min_allowed_weights` | **1** |
| `max_weights_limit` | **65535** (no single-UID cap) |
| `weights_rate_limit` | **100** blocks |
| `activity_cutoff` | **5000** blocks |
| Last UID 0 weight update | block **8740022** |

Bittensor never pays miner incentive to owner hotkeys. Directing weight at the owner UID therefore withholds that miner emission; with `RecycleOrBurn = Burn`, the withheld alpha is burned. `min_allowed_weights = 1` also makes a single owner-UID weight a valid submission. UID 0 is the submitting validator, so the self-weight exemption would apply even if the minimum were higher.

The dashboard continues to show miner scores, including zeros. When a fallback is sent, the AI Network tab shows an explicit fallback notice and records the submitted owner-UID vector separately from miner scores.

## Enable automatic submission

Do this yourself in the GitHub UI. Do not paste a mnemonic, seed, or wallet file into chat, issues, pull requests, or Actions logs.

1. On the machine that already holds the testnet wallet, confirm the **public** validator hotkey only:

   ```bash
   python - <<'PY'
   from bittensor.wallet import Wallet
   wallet = Wallet(name="firespread_testnet", hotkey="validator")
   print(wallet.hotkey.ss58_address)
   PY
   ```

   The printed address must be `5H6NXwsc9bQ7V5cmQH56ckxwkAnVd9vNNJ7RCYEx6782x2u9`.

2. Export **only the hotkey**, not the coldkey. The hotkey file is:

   `~/.bittensor/wallets/firespread_testnet/hotkeys/validator`

   Open that file locally. Copy either `secretPhrase` (the hotkey mnemonic) or `secretSeed` (the hotkey hex seed). Do **not** open or copy:

   `~/.bittensor/wallets/firespread_testnet/coldkey`

3. In the GitHub repository, open **Settings → Secrets and variables → Actions → New repository secret**.
   - Name: `FIRESPREAD_TESTNET_VALIDATOR_HOTKEY`
   - Value: the hotkey mnemonic or hex seed from step 2
4. Delete any temporary local copy of the mnemonic or seed.
5. Re-apply [`supabase/schema.sql`](../supabase/schema.sql) in the Supabase SQL editor so the dashboard can store the latest submission result. The sync still works on the old schema, but the extra submission fields need the new columns.
6. Wait for the next scheduled run, or open **Actions → Sync Live NASA Fires to Supabase → Run workflow** on branch `main`.

Until that secret exists, the workflow keeps the previous behavior: it syncs NASA FIRMS and Supabase and does not submit weights.

## Safety properties

- The secret is injected only into the live-cycle step, and only when the run is on the default branch.
- The workflow does not run on `pull_request`. Forks and other branches never receive the secret.
- CI writes the hotkey into a `0700` temporary wallet directory, never creates a coldkey file, and deletes the directory even if the job fails.
- The loaded hotkey must match the registered UID 0 hotkey before any submission.
- Submission is refused unless the network is testnet and the NetUID is 781.
- A failed submission is saved to the snapshot / Supabase state, then the workflow exits nonzero so the next run can retry.

## Current reference-miner coldkeys

The four reference miners on NetUID 781 are registered under the same coldkey as the subnet owner. Bittensor withholds miner incentive from every hotkey owned by the subnet owner coldkey, not only from UID 0. Automatic weight submission still reactivates the validator and replaces stale weights. Independent third-party miners with their own coldkeys can receive incentive from the submitted miner weights. The owner-operated reference miners remain unpaid for as long as they share the owner coldkey.
