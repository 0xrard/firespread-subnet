# Security Policy

## Reporting a vulnerability

Please **do not** open a public GitHub issue for a vulnerability or an incentive/anti-gaming exploit.

1. **Preferred:** use GitHub private vulnerability reporting. Open the repository **Security** tab (GitHub may label it **Security and quality**) and choose **Report a vulnerability**.
2. **Fallback:** if that form is not available (private reporting is not enabled), contact the maintainer [@0xrard](https://github.com/0xrard) on GitHub and ask for a private channel. Do **not** include exploit details, payloads, or reproduction steps in a public issue, discussion, or pull request.

Include: affected component, impact, reproduction steps, and whether the issue is already public.

## Scope

In scope:

- Scoring or incentive gaming vectors (Sybil, copycat, probation/identity reset, climatology-gate bypass, EMA banking)
- Validator/miner `sr25519` signature, nonce, or replay bypass
- SSRF, DNS rebinding, or private-endpoint bypass against miner queries
- Secret exposure (wallets, mnemonics, signing seeds, Supabase service keys, GitHub Actions secrets)
- Validator state corruption, receipt-store tampering, or settlement replay

Out of scope: issues that require committing secrets you already own, social engineering of the maintainer, or attacks against third-party services (NASA FIRMS, Open-Meteo, Bittensor, GitHub, Vercel, Supabase) that are not caused by this repository.

## Expected response

The maintainer will acknowledge a private report, assess severity, and coordinate a fix and disclosure. Please give a reasonable window before any public write-up.

## Public issues

Use public GitHub Issues only for non-exploitable bugs. See [`CONTRIBUTING.md`](CONTRIBUTING.md).
