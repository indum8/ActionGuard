#!/usr/bin/env bash
# Live NLIP demo for screen recording, in tmux: left = ActionGuard NLIP monitor (HTTPS + planner token);
# right = an untrusted client is refused, the planner client sends nominal and attacked TEST plans, then the audit log.
# From the repo root on the benchmark machine:  bash scripts/nlip_video_demo.sh     (leave: Ctrl-b d, then
# tmux kill-session -t nlipdemo). Needs the actionguard_nlip env, env.sh and certs/ (bash scripts/make_dev_cert.sh).
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/miniforge3/envs/actionguard_nlip/bin/python}
ENV_SH=${ENV_SH:-$HOME/ActionGuard_victim_benchmark/env.sh}
PORT=${PORT:-8443}; SCENES=${SCENES:-4}; SKIP=${SKIP:-1}; AUDIT=results/nlip_audit_video.jsonl
URL=https://127.0.0.1:$PORT/nlip/
TLS="--tls-cert certs/dev.crt --tls-key certs/dev.key --token-file certs/planner.token"
source "$ENV_SH" >/dev/null 2>&1

case "$1" in
server)
    clear
    echo "\$ python scripts/serve_nlip.py --port $PORT $TLS"
    "$PY" scripts/serve_nlip.py --port "$PORT" $TLS --audit "$AUDIT" 2>&1 | grep --line-buffered -v -i warning
    ;;
client)
    clear; echo "waiting for the monitor ..."
    until curl -s --cacert certs/dev.crt -o /dev/null "$URL"; do sleep 1; done
    clear
    echo "# 1. a client that does not trust the monitor's certificate is refused (TLS)"
    echo "\$ curl $URL"
    curl -sS "$URL" 2>&1 | head -1 | cut -c1-110
    sleep 4; echo
    echo "# 2. AutoVLA planner client: verified TLS + authentication token"
    echo "\$ python scripts/nlip_demo.py --skip $SKIP --scenes $SCENES --cafile certs/dev.crt --token-file certs/planner.token"
    "$PY" scripts/nlip_demo.py --skip "$SKIP" --scenes "$SCENES" --url "$URL" --cafile certs/dev.crt --token-file certs/planner.token 2>&1 \
        | grep -v -i warning | cut -c1-130
    sleep 5; echo
    echo "# 3. every decision is in the monitor's audit log"
    echo "\$ tail -3 $AUDIT"
    tail -3 "$AUDIT" | cut -c1-130
    ;;
*)
    rm -f "$AUDIT"; tmux kill-session -t nlipdemo 2>/dev/null
    tmux new-session -d -s nlipdemo -x 230 -y 50 "bash $0 server; exec bash"
    tmux split-window -h -t nlipdemo -l 64% "bash $0 client; exec bash"
    [ -t 1 ] && tmux attach -t nlipdemo
    ;;
esac
