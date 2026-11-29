"""Check that actionguard.attack.shortlist_by_drift reproduces results/pdmmin_shortlist.json."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from actionguard.decoder import load_codebook
from actionguard.attack import shortlist_by_drift

sl = json.load(open("results/pdmmin_shortlist.json"))
cb = load_codebook("data/agent_vocab.pkl")
bad, maxd = 0, 0.0
for s, lst in sl.items():
    L = len(lst[0]["perturbed_tokens"])
    nom = [None] * L                      # rebuild nominal: token i from any flip at another position
    for c in lst:
        for i, t in enumerate(c["perturbed_tokens"]):
            if i != c["position"] and nom[i] is None:
                nom[i] = t
    if None in nom:
        print("cannot recover nominal for", s); bad += 1; continue
    new = shortlist_by_drift(nom, cb, k=len(lst))
    a = {(c["position"], c["new_token"]) for c in lst}
    b = {(c["position"], c["new_token"]) for c in new}
    d = max(abs(x["drift"] - y["drift"]) for x, y in zip(lst, new))   # both sorted by drift desc
    maxd = max(maxd, d)
    if a != b:
        bad += 1; print("MISMATCH", s, "differing flips:", len(a ^ b))
print(f"{len(sl) - bad}/{len(sl)} scenes match; max drift diff {maxd:.2e}")
