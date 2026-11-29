"""ActionGuard NLIP server: a Type-3 reference monitor between the planning model and the vehicle controller,
built on the NLIP reference server (nlip_server). Every decision is appended to an audit log (ECMA-434 7.2.4). With --tls-cert/--tls-key the monitor serves HTTPS
(ECMA-434 7.1.1; clients authenticate it by its certificate, 7.1.2); with --token-file only planners presenting that
authentication token are served (7.2.1/7.2.2). Development certificate and token: bash scripts/make_dev_cert.sh.
Env: actionguard_nlip (the navsim env plus nlip_sdk / nlip_server / nlip_client) with env.sh sourced.
    python scripts/serve_nlip.py [--port 8010] [--audit results/nlip_audit.jsonl]
    python scripts/serve_nlip.py --tls-cert certs/dev.crt --tls-key certs/dev.key --token-file certs/planner.token
Then POST NLIP messages to http://127.0.0.1:8010/nlip/ (see scripts/nlip_demo.py)."""
import sys, json, argparse, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import uvicorn
from nlip_server.server import SafeApplication, NLIP_Session, setup_server
from actionguard.autoencoder_numpy import MLPAEDetector
from actionguard.decoder import load_codebook
from actionguard.guard import ActionGuard
from actionguard.nlip_monitor import ActionGuardMonitor
from eval.navsim_score import _init

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8010)
ap.add_argument("--model", default="artifacts/model/ae_mlp.npz")
ap.add_argument("--audit", default="results/nlip_audit.jsonl")
ap.add_argument("--tls-cert"); ap.add_argument("--tls-key")
ap.add_argument("--token-file", help="file holding the planner authentication token")
args = ap.parse_args()


class GuardSession(NLIP_Session):
    def __init__(self, monitor, audit):
        self.monitor, self.audit = monitor, audit

    def execute(self, msg):
        rsp = self.monitor.inspect(msg)
        c = rsp.content
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "scene_token": c.get("scene_token"),
                  "decision": c["decision"], "checks": c.get("checks"), "error": c.get("error"),
                  "latency_ms": c["latency_ms"]}
        with open(self.audit, "a") as f:
            f.write(json.dumps(record) + "\n")
        self.log_info(f"{record['scene_token']} -> {record['decision']} {record['checks'] or record['error']}")
        return rsp


class GuardApplication(SafeApplication):
    def __init__(self):
        loader, sim, _ = _init()
        guard = ActionGuard(MLPAEDetector.load(args.model), sim)
        tokens = [open(args.token_file).read().strip()] if args.token_file else None
        self.monitor = ActionGuardMonitor(guard, load_codebook("data/agent_vocab.pkl"), loader.get_from_token, tokens)
        Path(args.audit).parent.mkdir(parents=True, exist_ok=True)

    def create_session(self):
        return GuardSession(self.monitor, args.audit)


app = setup_server(GuardApplication())

if __name__ == "__main__":
    scheme = "https" if args.tls_cert else "http"
    auth = "required" if args.token_file else "off"
    print(f"ActionGuard NLIP monitor on {scheme}://127.0.0.1:{args.port}/nlip/  (audit log: {args.audit}; "
          f"planner authentication {auth})", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning",
                ssl_certfile=args.tls_cert, ssl_keyfile=args.tls_key)
