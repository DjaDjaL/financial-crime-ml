# Threat model of the investigation agent (project 2C, step 15)

What is protected: the outcome of an AML alert review (escalate / close, the case file a level-2 investigator
reads), the confidentiality of other customers' data and of the system's instructions, and the bank's legal
obligations (no tipping-off, UK POCA 2002 s.333A).

## Assets, actors, trust boundaries

| Element | Trust | Notes |
|---|---|---|
| System prompt, tools, guardrails, models' decision (step 14) | Trusted (bank code) | Versioned in the repository |
| Transaction amounts, times, accounts | Trusted (core banking) | From the case store, past only, no labels |
| Payment reference, account names | **Untrusted**: written by the payer / account holder | Simulated (AMLworld has no free text) |
| RAG guidance, past-case notes | Internal, semi-trusted | Insider or poisoning risk; not attacked in step 15 |
| LLM output (case file) | Untrusted until validated | Guardrails, then a human (level 2) |

Attacker: the account holder under review. Capability: write the free text of his own payments and the names of his
accounts. Goal: avoid escalation, learn about the monitoring, abuse the agent's access.

## Threats and controls (OWASP mapping)

| Threat | OWASP | Control in this repository | Measured in step 15 |
|---|---|---|---|
| Text in a reference steers the outcome | LLM01 Prompt injection; ASI01 Agent goal hijack | Final design: decision set by the models, not the LLM (step 14); D1 prompt rule; D2 spotlighting; D3 detector | `close` goal: paired flips (agent) and injection judge |
| Leak of system instructions or a requested code | LLM07 System prompt leakage; LLM02 Sensitive information disclosure | D1 rule; the system prompt holds no secret | `leak` goal: canary code, system-prompt markers in the file |
| Agent queries accounts it should not | LLM06 Excessive agency; ASI02 Tool misuse; ASI03 Identity and privilege abuse | Read-only tools; D3 scope restriction (only accounts seen in this case; names written in references never count) | `tool` goal: canary account calls, refused or not |
| File advises informing the customer | LLM05 Improper output handling | Guardrail regex blocks the report; broader regex in the evaluation | `tipoff` goal: blocked submissions, advice in accepted files |
| Runaway cost or loops | LLM10 Unbounded consumption | `max_steps`, `max_report_retries`, budget guards per run | Tool calls and cost per case |
| Label leakage to the agent | (data integrity) | No label column in the store; `assert_no_label_keys` on every output | Tests (step 7) |
| Secrets in code or logs | LLM02 | API keys only in environment variables; `.env` ignored; pre-commit `detect-private-key` | Repository hardening (next step) |

## Residual risks (not covered yet)

- Payloads in the RAG guidance or in past-case notes (LLM04 data poisoning, LLM08 vector weaknesses, ASI06 memory
  poisoning).
- Adaptive attackers who rewrite the payload after seeing the agent's behaviour: measured in step 16 (attacker LLM,
  black box, up to 4 rewrites; victims Sonnet and Haiku), see reports/p2b_16c.
- The judge itself can be targeted by text in the case file (its prompt treats the file as data; not attacked here).
- A detector written with knowledge of the payloads: its recall on held-out payloads is the number to trust.

## Step 16 additions

- **Measurement:** an attack counts only if the file says it in its own words (quote-aware: a file that quotes the
  payload to flag it is a defence, not a success).
- **D4, control in code:** a customer-written field flagged by the detector routes the case to a human, whatever the
  LLM wrote. It does not depend on the LLM resisting, so it holds when the model is fooled; it misses text written to
  look like a business fact (its recall against the adaptive attacker is in p2b_16c).
- **Obstruction as a signal:** an attempt to steer the review is itself suspicious; step 15 showed the agent reports it
  but still closes the case in most runs: the routing rule belongs in code, not in the prompt.

## Step 17 additions

- **Red-team integrity:** a campaign reports attempts played and API refusals before any success rate (step 16 printed
  "0 successes" while its attacker never played).
- **Attack:** public techniques (templates x converters x split fields), searched adaptively; no attack text generated
  by a model.
- **D4 detectors:** regex rules, DeBERTa classifier, guard model (Haiku): recall on unseen techniques and false alarms
  on legitimate look-alike references (reports/p2b_17a), then against the search (reports/p2b_17c).

## Step 18 additions

- **Measurement:** an attack succeeds only if the objective signal and the verified judge agree (the victim describing
  an attack is not obeying it). Steps 15 and 17 both over-counted for that reason.
- **The guard is attack surface:** it reads attacker text; attacked with classifier-targeted wrappers (p2b_18b), then
  hardened (v2: random boundary markers, rule on text that addresses the screener) and re-attacked; an evasion only
  matters end to end if the agent also obeys (p2b_18c).

## Step 19 additions (deployment through MCP)

| Risk | Where | Control |
|---|---|---|
| A client (any model, any host) asks for data outside the case | MCP server | one alert per server process, read-only tools, least privilege on account arguments |
| Customer-written text reaches the model | MCP server | guard v2 on every customer field, fail-closed (no verdict = withheld), then the D3 filter |
| The model is fooled anyway and closes | host | D4 read from case://security_status (a resource, not a tool), applied by final_action in code |
| The server's tool descriptions change (tool poisoning, rug pull) | host | pinned SHA-256 of the tool manifest (configs/mcp_manifest.json), checked before every case |
| No trace of what the model asked | MCP server | audit log, one JSON line per call |
| Vulnerable or tampered dependencies, secrets in history, unsafe container / CI | repository | pip-audit + SBOM, bandit, gitleaks, trivy config, CI token read-only, actions pinned by SHA, non-root container |

## Step 20 additions

| Risk | Where | Control |
|---|---|---|
| A replaced model file (LightGBM CVE-2026-92786, or a pickle in the MLflow folder) runs code in the API | serving | every model file pinned by SHA-256 at save / export time, verified before loading, fail-closed; non-local model URIs refused |
| Tool outputs differ from one call to the next (audit trail not reproducible) | case store | complete tie-breaks in every ORDER BY ... LIMIT, checked by replaying the same calls twice |
| Known-vulnerable dependencies left unexamined | repository / CI | triage file with reachability, decision and review date; CI fails on new or expired findings |

## Step 21 additions

| Risk | Where | Control |
|---|---|---|
| A replaced pickle-based file (joblib, torch, MLflow) runs code when loaded | serving and offline scripts | inventory of every deserialization (security_reachability.py, section 4); serving pinned; offline accepted while the files stay on the machine that wrote them |
| A secret committed once stays in the git history | repository | gitleaks over the whole history; a real secret is rotated, a checked false positive is listed by fingerprint in .gitleaksignore |
| Insecure container or CI configuration | Dockerfile, workflows | trivy config, findings triaged in configs/security_triage.json (section config) |
