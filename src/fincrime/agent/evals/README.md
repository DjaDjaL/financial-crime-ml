# Agent evaluation

- ~100 alerts (true cases of several typologies, false positives, ambiguous cases), each with a reference answer.
- Deterministic tests first: schema valid, citations exist, numbers traced, no forbidden phrasing.
- LLM judge with a written rubric; calibrated on 50 reports (Cohen's kappa > 0.6), different model from the agent, random order.
- A held-out subset is never used to tune prompts.
