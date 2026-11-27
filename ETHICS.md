# Ethical compliance statement

This statement accompanies the ActionGuard NLIP agent (`actionguard/nlip_monitor.py`, `scripts/serve_nlip.py`), as
required for ECMA-434 Agent Security Profile 1 (clause 7.1.3, Ethical-by-Design; template in Annex B.1).

ActionGuard has been developed for responsible use in **research on the security of autonomous-driving planners**.
Its purpose is the **prevention of harm**: it inspects each plan produced by a driving model before execution and
replaces plans predicted to cause a collision or a road departure with a minimal-risk brake-to-stop maneuver. It
neither causes nor exacerbates harm to human beings; it is designed to protect their physical integrity.

- **Human autonomy:** ActionGuard never adds new driving behaviour of its own beyond stopping; it can only accept a
  plan, replace it with a stop, or reject a malformed message. Its decisions and the checks behind them are logged.
- **Prevention of harm:** the attack code in this repository exists to evaluate the defense. It is released with the
  defense, operates only on recorded benchmark data in simulation, and is not meant for use against deployed vehicles.
- **Fairness:** decisions depend only on the plan and the vehicle's physical situation (map, nearby road users'
  positions and velocities); no personal data is processed.
- **Explicability:** every decision carries the checks that fired and an English explanation (NLIP text submessage).

**Known limitations** (see the paper and README): ActionGuard is a research prototype evaluated open-loop on the
NAVSIM `navtest` benchmark; the brake-to-stop fallback is not verified safe in live traffic; an adaptive attacker
still succeeds in about one third of scenes. It must not be used as the sole safety mechanism of a real vehicle.

Contact for ethical concerns: indumathi.madhu@gwu.edu
