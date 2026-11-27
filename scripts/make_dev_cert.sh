#!/bin/bash
# Development TLS certificate (self-signed, localhost/127.0.0.1, 30 days) and a random planner authentication token
# for the ActionGuard NLIP monitor (scripts/serve_nlip.py). Writes certs/ (gitignored). Use real PKI in deployment.
set -e
mkdir -p certs
openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj "/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" \
  -keyout certs/dev.key -out certs/dev.crt 2>/dev/null
python3 -c "import secrets; print(secrets.token_urlsafe(32))" > certs/planner.token
chmod 600 certs/dev.key certs/planner.token
echo "wrote certs/dev.crt, certs/dev.key, certs/planner.token"
