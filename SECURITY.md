# Security Compliance Statement

Following the NLIP Secure-by-Design Disclosure Template (ECMA-434 Annex A, based on NIST CSWP 02042022-1).

## Descriptive claims

- **Claimant:** ActionGuard authors (The George Washington University)
- **Label scope:** ActionGuard research prototype, Linux, Python 3.9/3.10
- **Claim date:** 2026-11
- **Security update status:** research prototype; best-effort fixes via GitHub
- **Update method:** GitHub repository
- **Vulnerability disclosure policy:** report privately to the contact below; please allow 30 days before disclosure.

## NLIP security profiles (ECMA-434)

| SCO | how ActionGuard addresses it |
|---|---|
| 7.1.1 Transport Layer Security | `scripts/serve_nlip.py --tls-cert --tls-key` serves the monitor over HTTPS |
| 7.1.2 NLIP agent authentication | the planner client verifies the monitor's certificate (`scripts/nlip_demo.py --cafile`) |
| 7.1.3 Ethical-by-design | public statement in [ETHICS.md](ETHICS.md) |
| 7.2.1 / 7.2.2 client authentication and authorization | `--token-file`: only planners presenting the authentication token (ECMA-430 6.2.2) get plans inspected |
| 7.2.4 Observability & audit | every decision is appended to an audit log (`results/nlip_audit.jsonl`) |
| 7.3.2 Runtime agent behaviour controls | the monitor itself: validates each model-issued plan and rewrites unsafe ones |

The development certificate and token from `scripts/make_dev_cert.sh` are for local testing only; use proper PKI
and secret management in any deployment.

## Secure development practices

- [x] No hard-coded secrets (certificates and tokens are generated locally into the gitignored `certs/`).
- [x] Input validation: plan messages are schema-checked (token ids within the action vocabulary, finite 10-pose
      trajectories); malformed messages are rejected and no plan is forwarded.
- [x] TLS 1.2+/1.3 via the Python `ssl` defaults of uvicorn.
- [ ] Formal secure-development certification (not claimed).

## Contact

For security issues or disclosures: indumathi.madhu@gwu.edu
