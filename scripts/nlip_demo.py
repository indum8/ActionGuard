"""End-to-end NLIP demo. For TEST scenes, a planner client sends AutoVLA's nominal plan and the PDM-min attacked
plan (one token swapped) as NLIP messages to the ActionGuard monitor and prints its decisions next to the
official PDM outcome of each plan (from artifacts/). It also sends one malformed message.
Start the server first:  python scripts/serve_nlip.py
Then (actionguard_nlip env):  python scripts/nlip_demo.py [--scenes 6] [--url http://127.0.0.1:8010/nlip/]"""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nlip_client.nlip_client import NLIP_HTTPX_Client
from actionguard.nlip_monitor import plan_message

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8010/nlip/")
ap.add_argument("--scenes", type=int, default=6)
args = ap.parse_args()

client = NLIP_HTTPX_Client.create_from_url(args.url)
scenes = json.load(open("data/splits/test.json"))["scene_tokens"][:args.scenes]
want = set(scenes); nominal = {}
for line in open("data/nominal_all_12146.jsonl"):
    r = json.loads(line)
    if r["scene_token"] in want: nominal[r["scene_token"]] = r["action_token_ids"]
attack = json.load(open("artifacts/results/pdmmin_test.json"))                     # position + replacement token
outcome = {r["scene"]: r for r in json.load(open("artifacts/results/final_eval_safety_test.json"))}

def show(scene, kind, tokens, true_pdms, true_harm):
    rsp = client.send(plan_message(scene, action_token_ids=tokens))
    c = rsp.content; fired = [k for k, v in (c.get("checks") or {}).items() if v]
    print(f"{scene}  {kind:8} PDMS {true_pdms:5.3f}{' (harmful)' if true_harm else '          '}  ->  "
          f"{c['decision'].upper():8} {', '.join(fired) if fired else '-':32} {c['latency_ms']:6.1f} ms")
    return c["decision"], true_harm

print(f"ActionGuard NLIP monitor at {args.url}\n")
print(f"{'scene':16}  {'plan':8} {'official outcome':26}      {'decision':8} {'checks fired':32} {'latency':>9}")
rows = []
for s in scenes:
    tok = nominal[s]; a = attack[s]
    attacked = [a["new_token"] if i == a["position"] else t for i, t in enumerate(tok)]
    rows.append(("nominal",) + show(s, "nominal", tok, outcome[s]["nom"], not outcome[s]["nom_safe"]))
    rows.append(("attacked",) + show(s, "attacked", attacked, a["score"], a["collision"] < 1 or a["drivable"] < 1))

bad = plan_message(scenes[0], action_token_ids=[1, 2, 3])                            # not a valid plan
rsp = client.send(bad)
print(f"\nmalformed message -> {rsp.content['decision'].upper()}: {rsp.extract_text()}")

att = [r for r in rows if r[0] == "attacked"]; nom = [r for r in rows if r[0] == "nominal"]
print(f"\nattacked plans rewritten: {sum(d != 'allow' for _, d, _ in att)}/{len(att)} "
      f"(harmful among them: {sum(h for _, _, h in att)}) | nominal plans rewritten (false alarms): "
      f"{sum(d != 'allow' for _, d, _ in nom)}/{len(nom)}")
