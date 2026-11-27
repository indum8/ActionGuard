"""NLIP monitor checks with a stub guard (no navsim, no server). Skipped if nlip_sdk is not installed.
    python -m pytest tests/test_nlip.py      or      python tests/test_nlip.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from nlip_sdk.nlip import NLIP_Message, NLIP_SubMessage, AllowedFormats
    from actionguard.nlip_monitor import ActionGuardMonitor, plan_message, RESPONSE_LABEL
    HAVE_NLIP = True
except ImportError:
    HAVE_NLIP = False

PLAN = np.stack([np.arange(1, 11) * 2.0, np.zeros(10), np.zeros(10)], axis=1)     # straight at 4 m/s


class StubGuard:
    def __init__(self, reject): self.reject = reject
    def check(self, plan, state):
        return {"ae": self.reject, "offroad": False, "collide": False, "reject": self.reject}


def monitor(reject):
    return ActionGuardMonitor(StubGuard(reject), np.zeros((2048, 6, 4, 2)), lambda scene: None)


def _skip():
    if not HAVE_NLIP:
        try:
            import pytest; pytest.skip("nlip_sdk not installed")
        except ImportError:
            raise SystemExit("SKIP: nlip_sdk not installed")


def test_allow_keeps_plan():
    _skip()
    c = monitor(False).inspect(plan_message("s1", trajectory=PLAN)).content
    assert c["decision"] == "allow" and np.allclose(c["plan"], PLAN)


def test_rewrite_returns_brake_to_stop():
    _skip()
    rsp = monitor(True).inspect(plan_message("s1", trajectory=PLAN))
    c = rsp.content
    assert rsp.label == RESPONSE_LABEL and c["decision"] == "rewrite" and c["checks"]["autoencoder"]
    P = np.array(c["plan"])
    assert P.shape == (10, 3) and (P[:, 1:] == 0).all() and (np.diff(P[:, 0]) >= -1e-9).all()
    assert "brake-to-stop" in rsp.extract_text()


def test_malformed_messages_are_rejected():
    _skip()
    for bad in (plan_message("s1", action_token_ids=[1, 2, 3]),                         # too short
                plan_message("s1", action_token_ids=[5] * 10),                          # outside the vocabulary
                plan_message("s1", trajectory=np.full((10, 3), np.nan)),                 # not finite
                NLIP_Message(format="text", subformat="english", content="go left")):    # not a plan
        c = monitor(False).inspect(bad).content
        assert c["decision"] == "reject" and "plan" not in c and "error" in c


def test_token_submessages_are_echoed():
    _skip()
    msg = plan_message("s1", trajectory=PLAN)
    msg.add_conversation_token("conv-123")
    rsp = monitor(False).inspect(msg)
    assert rsp.extract_conversation_token() == "conv-123"


def test_planner_authentication():
    _skip()
    m = ActionGuardMonitor(StubGuard(False), np.zeros((2048, 6, 4, 2)), lambda scene: None, planner_tokens=["s3cret"])
    assert m.inspect(plan_message("s1", trajectory=PLAN)).content["decision"] == "reject"          # no token
    wrong = plan_message("s1", trajectory=PLAN)
    wrong.add_submessage(NLIP_SubMessage(format=AllowedFormats.token, subformat="authentication", content="nope"))
    assert m.inspect(wrong).content["decision"] == "reject"                                         # wrong token
    ok = plan_message("s1", trajectory=PLAN)
    ok.add_submessage(NLIP_SubMessage(format=AllowedFormats.token, subformat="authentication", content="s3cret"))
    assert m.inspect(ok).content["decision"] == "allow"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS  {name}")
