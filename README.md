# thesis-engine

A small, domain-agnostic **"LLM proposes, rules dispose"** reasoning gate for autonomous agents.

Before an agent commits to a consequential action, an LLM **analyst** reads the relevant data,
reasons through a fixed **process**, scores the decision through a **committee of expert lenses**,
and emits a **structured, pre-registered memo** — with explicit *kill-criteria* — plus a Go/No-Go
and a confidence. Then **deterministic rules** decide. After the fact, a **post-mortem** compares
the frozen memo to the outcome and writes a durable, qualitative lesson.

The LLM never executes. It only proposes. This separates *judgment* (LLM) from *restraint* (code).

## Why
LLMs are good analysts and bad disciplinarians. They form plausible theses but also rationalize,
hallucinate, and report false confidence. This framework keeps the LLM in the analyst seat and puts
hard, falsifiable, **evidence-bound** checks between its memo and any action:

- **Pre-registration** — kill-criteria are written *before* the commitment and frozen, so the memo
  can't be rationalized after the fact.
- **Evidence-binding** — every lens must cite the data keys it used; unsupported bullish claims are
  rejected by `decide()`. This guards *epistemic* risk that downstream mechanical checks can't see.
- **Fail-closed** — an unparseable or ungrounded memo is a No.
- **Qualitative learning** — post-mortems produce lessons, never auto-tuned parameters (no overfitting).

## Shape
```python
from thesis_engine.core import Lens, generate_memo, decide, post_mortem, LlmConfig, default_llm

lenses = [Lens("Skeptic", "default to doubt", "strongest reason this is wrong?"), ...]
memo = generate_memo(subject, context, lenses, memo_fields,
                     role="You are an analyst, not the decider...",
                     llm=lambda msgs: default_llm(msgs, LlmConfig()),
                     evidence_keys=["price", "rsi", ...])
verdict = decide(memo, min_confidence=0.55, require_killer=True, require_evidence=True)
# verdict["approved"] -> bool ; verdict["reasons"] -> why not
```

It is **LLM-agnostic** (any OpenAI-compatible endpoint) and **domain-agnostic** — it knows
"subject / context / lenses / process", not your domain. Build your lenses + memo fields on top.

## Tests
`python3 tests/test_core.py` — pure logic, mock LLM, no network.

## Provenance
Distilled from a multi-model design panel (2026-06): the answer to *"my agent gathers data but
has no judgment — it's a library it never reads."* The first instantiation is an investing analyst
(KL-Pros credit committee); this repo is the reusable core.

MIT licensed.
