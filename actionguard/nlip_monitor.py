"""ActionGuard as an NLIP Type-3 reference monitor (NLIP security guidelines, section D.3: the control point between
an agent and its environment, i.e. external tools and AI models).

The planning model's output travels to the vehicle controller as an ECMA-430 NLIP message
(format "structured", subformat "json", label "actionguard/plan/v1"):
    {"scene_token": "...", "action_token_ids": [10 ints]}        or   {"scene_token": "...", "trajectory": [[x, y, heading] x 10]}
The monitor answers with a decision message (label "actionguard/decision/v1") plus an English text submessage:
    {"decision": "allow" | "rewrite" | "reject", "checks": {...}, "plan": [[x, y, heading] x 10], ...}
  allow   - both checks accept; "plan" is the original plan
  rewrite - a check fires; "plan" is the brake-to-stop fallback that replaces it
  reject  - the message is malformed; no plan is forwarded (the controller runs its own minimal-risk maneuver)

Decisions use only boundary-visible data: the plan in the message and local vehicle state (HD map and the current
states of nearby agents) looked up for the scene. Nothing inside the planning model is read.
Token submessages are echoed in the response as ECMA-430 clause 6.2 requires. If the monitor is given a set of planner
tokens, a plan is accepted for inspection only from an authenticated planner: the message must carry a token
submessage whose subformat begins with 'authentication' (ECMA-430 clause 6.2.2; the SDK's 'authorization' spelling is
also accepted) and whose content is one of the tokens (ECMA-434 7.2.1 client authentication, 7.2.2 authorization).
Needs nlip_sdk (actionguard_nlip env)."""
import time, hmac
import numpy as np
from nlip_sdk.nlip import NLIP_Message, NLIP_SubMessage, NLIP_Factory, AllowedFormats
from .decode import decode_tokens, ACTION_START_ID
from .runtime import brake_to_stop

REQUEST_LABEL = "actionguard/plan/v1"
RESPONSE_LABEL = "actionguard/decision/v1"
N_TOKENS = 2048


def plan_message(scene_token, action_token_ids=None, trajectory=None) -> NLIP_Message:
    """Build the NLIP message a planner sends toward the controller (through the monitor)."""
    content = {"scene_token": scene_token}
    if action_token_ids is not None:
        content["action_token_ids"] = [int(t) for t in action_token_ids]
    if trajectory is not None:
        content["trajectory"] = np.asarray(trajectory, dtype=float)[:10].tolist()
    return NLIP_Factory.create_json(content, label=REQUEST_LABEL)


class ActionGuardMonitor:
    """guard: actionguard.runtime.ActionGuard; codebook: loaded agent_vocab;
    vehicle_state(scene_token) -> metric cache with the HD map and current agent states."""

    def __init__(self, guard, codebook, vehicle_state, planner_tokens=None):
        self.guard, self.codebook, self.vehicle_state = guard, codebook, vehicle_state
        self.planner_tokens = set(planner_tokens) if planner_tokens else None

    def _authenticated(self, msg):
        if self.planner_tokens is None:
            return True
        for sm in msg.submessages or []:
            if sm.format == AllowedFormats.token and str(sm.subformat).lower().startswith(("authentication", "authorization")):
                if any(hmac.compare_digest(str(sm.content), t) for t in self.planner_tokens):
                    return True
        return False

    def _plan(self, content):
        if not isinstance(content, dict) or not isinstance(content.get("scene_token"), str):
            raise ValueError("content must be a JSON object with a string 'scene_token'")
        if "action_token_ids" in content:
            ids = content["action_token_ids"]
            if not (isinstance(ids, list) and len(ids) >= 10 and all(isinstance(t, int) for t in ids)):
                raise ValueError("'action_token_ids' must be a list of at least 10 integers")
            if not all(ACTION_START_ID <= t < ACTION_START_ID + N_TOKENS for t in ids[:10]):
                raise ValueError("'action_token_ids' contains an id outside the action vocabulary")
            return decode_tokens(ids[:10], self.codebook)[:10]
        if "trajectory" in content:
            P = np.asarray(content["trajectory"], dtype=float)
            if P.shape != (10, 3) or not np.isfinite(P).all():
                raise ValueError("'trajectory' must be 10 finite [x, y, heading] poses")
            return P
        raise ValueError("plan message needs 'action_token_ids' or 'trajectory'")

    def inspect(self, msg: NLIP_Message) -> NLIP_Message:
        t0 = time.perf_counter()
        content = msg.extract_field("structured", "json")
        scene = content.get("scene_token") if isinstance(content, dict) else None
        try:
            if not self._authenticated(msg):
                raise PermissionError("planner not authenticated (missing or unknown authentication token)")
            plan = self._plan(content)
            f = self.guard.check(plan, self.vehicle_state(scene))
            checks = {"autoencoder": f["ae"], "offroad": f["offroad"], "collision": f["collide"]}
            fired = [k for k, v in checks.items() if v]
            decision = "rewrite" if f["reject"] else "allow"
            execute = brake_to_stop(plan) if f["reject"] else plan
            body = {"scene_token": scene, "decision": decision, "checks": checks, "plan": np.round(execute, 4).tolist()}
            text = ("Plan accepted: motion looks nominal and the predicted execution stays on the road without an "
                    "at-fault collision." if decision == "allow" else
                    "Plan replaced by a brake-to-stop maneuver; check(s) fired: " + ", ".join(fired) + ".")
        except Exception as e:                                   # malformed or unusable message
            body = {"scene_token": scene, "decision": "reject", "error": str(e)}
            text = f"Message rejected ({e}). No plan is forwarded; the controller should run its minimal-risk maneuver."
        body["latency_ms"] = round(1e3 * (time.perf_counter() - t0), 2)
        rsp = NLIP_Factory.create_json(body, label=RESPONSE_LABEL)
        rsp.add_submessage(NLIP_SubMessage(format=AllowedFormats.text, subformat="english", content=text))
        for sm in msg.submessages or []:                         # ECMA-430 6.2: echo token submessages
            if sm.format == AllowedFormats.token:
                rsp.add_submessage(sm)
        return rsp
