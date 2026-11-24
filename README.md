# ActionGuard

A runtime security check at the AutoVLA action-token/trajectory control point.
Inspects a proposed trajectory before execution and accepts it or triggers a validated fallback.
Standalone (pure-numpy decoder + attack + guard; no AutoVLA code). Evaluated with NAVSIM PDMS on navtest.
