#!/usr/bin/env python3
"""thesis-engine/core — a domain-agnostic "LLM proposes, rules dispose" reasoning gate.

The reusable pattern (validated by a multi-model panel, 2026-06-24): before an agent
commits to an action, an LLM ANALYST reads the relevant data, reasons it through a
fixed PROCESS, scores it against a COMMITTEE of expert lenses, and emits a STRUCTURED,
PRE-REGISTERED memo with explicit kill-criteria + a Go/No-Go + confidence. Deterministic
rules then dispose. After the fact, a POST-MORTEM compares the frozen memo to the
outcome and writes a durable lesson. The LLM never executes; it only proposes.

This module is domain-agnostic: it knows "subject", "context", "lenses", "process".
The investing instantiation (KL Pros lenses, investment-memo fields) lives elsewhere.
"""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional


# --------------------------------------------------------------------------- LLM
@dataclass
class LlmConfig:
    endpoint: str = "http://192.168.11.13:8080/v1/chat/completions"  # local brain default
    model: str = "/Users/justinp/ai-stack/mlx/models/Qwen3.6-35B-A3B-4bit"
    temperature: float = 0.3
    max_tokens: int = 3000   # a full memo + 8 committee lenses is long; don't truncate
    timeout: int = 240


def default_llm(messages: list[dict], cfg: LlmConfig) -> str:
    body = json.dumps({"model": cfg.model, "messages": messages,
                       "temperature": cfg.temperature, "max_tokens": cfg.max_tokens}).encode()
    req = urllib.request.Request(cfg.endpoint, data=body, headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=cfg.timeout))
    return d["choices"][0]["message"]["content"]


# ----------------------------------------------------------------------- Lenses
@dataclass
class Lens:
    """One expert perspective the committee scores a subject through."""
    name: str          # e.g. "Graham"
    principle: str     # e.g. "margin of safety; mean-reversion of extremes"
    question: str      # what this lens asks of the subject


# ------------------------------------------------------------------------- Memo
def _balanced_objects(text: str) -> list[str]:
    """All balanced {...} spans in text (handles strings/escapes/nesting)."""
    spans, start = [], text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\" and not esc)
                if ch == '"' and not esc:
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    spans.append(text[start:i + 1])
                    break
        start = text.find("{", start + 1)
    return spans


def _repair_truncated(text: str) -> Optional[str]:
    """If the outer object was truncated (LLM hit the token cap mid-JSON), close the
    open brackets so it parses — recovering the memo fields written before the cut."""
    s = text[text.find("{"):]
    if not s:
        return None
    depth_obj = depth_arr = 0
    in_str = esc = False
    for ch in s:
        if in_str:
            esc = (ch == "\\" and not esc)
            if ch == '"' and not esc:
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth_obj += 1
        elif ch == "}":
            depth_obj -= 1
        elif ch == "[":
            depth_arr += 1
        elif ch == "]":
            depth_arr -= 1
    s = s.rstrip().rstrip(",")
    if in_str:
        s += '"'
    s += "]" * max(0, depth_arr) + "}" * max(0, depth_obj)
    return s


def extract_json(text: str) -> Optional[dict]:
    """Pull the intended JSON object from an LLM response. Robust to: prose/markdown
    wrapping, multiple objects (returns the RICHEST = most keys, i.e. the memo not a
    nested lens), and truncation at the token cap (repairs unclosed brackets)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    best = None
    for blob in _balanced_objects(text):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (best is None or len(obj) > len(best)):
            best = obj
    if best is not None:
        return best
    repaired = _repair_truncated(text)  # nothing parsed cleanly -> try truncation repair
    if repaired:
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            return None
    return None


PROCESS = [
    ("explain", "What is happening with this subject? State the facts plainly."),
    ("edge", "Why might the consensus be wrong — what is the non-obvious insight?"),
    ("catalyst", "What concrete event/change makes this play out, and on what horizon?"),
    ("risk", "What specifically would break the thesis?"),
    ("committee", "Score the subject through every lens (supports/concerns/score)."),
]


def build_messages(subject: str, context: str, lenses: list[Lens],
                   memo_fields: list[str], role: str, evidence_keys: list[str] | None = None) -> list[dict]:
    lens_block = "\n".join(f"- {l.name} ({l.principle}): {l.question}" for l in lenses)
    field_block = "\n".join(f'  "{f}": "...",' for f in memo_fields)
    proc = "\n".join(f"{i+1}. {name.upper()}: {desc}" for i, (name, desc) in enumerate(PROCESS))
    keys = evidence_keys or []
    ev_rule = (
        "EVIDENCE DISCIPLINE (enforced): you may ONLY rely on the data fields listed under "
        f"DATA AVAILABLE, whose keys are: {keys}. Every committee lens MUST cite the keys it "
        "used in `evidence_refs` (a subset of those keys). If you state anything NOT backed by "
        "the provided data (e.g. invented fundamentals, earnings, guidance), list it in "
        "`unsupported_claims`. A bullish lens (score>0.5) with no evidence_refs is invalid. "
        "Unknown facts are RISKS, never assumptions.\n\n"
    ) if keys else ""
    system = (
        f"{role}\n\n"
        "You are an ANALYST, not the decision-maker. You do NOT execute. You produce a "
        "rigorous, FALSIFIABLE memo; deterministic rules decide afterward. Pre-register your "
        "kill-criteria (what_would_prove_me_wrong) BEFORE any commitment, and make them "
        "MEASURABLE (a price/indicator level or a date). Do not rationalize a predetermined "
        "conclusion. If the evidence is weak, say No.\n\n"
        + ev_rule +
        f"FOLLOW THIS PROCESS:\n{proc}\n\n"
        f"SCORE THROUGH THESE LENSES:\n{lens_block}\n\n"
        "Keep each memo field to 1-2 sentences and each committee entry terse so the JSON "
        "stays complete and valid.\n\n"
        "OUTPUT: a single strict JSON object, no prose outside it, of the form:\n"
        "{\n" + field_block +
        '  "committee": [{"lens": "<name>", "supports": "...", "concerns": "...", '
        '"score": 0.0, "evidence_refs": ["<key>"]}],\n'
        '  "unsupported_claims": [],\n'
        '  "go": true,\n'
        '  "confidence": 0.0\n'
        "}"
    )
    user = f"SUBJECT: {subject}\n\nDATA AVAILABLE:\n{context}\n\nProduce the memo now."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def validate_evidence(raw: dict, evidence_keys: list[str]) -> list[str]:
    """Codex hardening: catch EPISTEMIC risk the mechanical gates can't. Reject memos whose
    bullish reasoning isn't grounded in the data we actually supplied."""
    issues = []
    keyset = set(evidence_keys or [])
    unsupported = raw.get("unsupported_claims") or []
    if unsupported:
        issues.append(f"unsupported_claims present: {unsupported[:3]}")
    for lens in (raw.get("committee") or []):
        if not isinstance(lens, dict):
            continue
        score = lens.get("score", 0) or 0
        refs = lens.get("evidence_refs") or []
        bad_refs = [r for r in refs if keyset and r not in keyset]
        if bad_refs:
            issues.append(f"{lens.get('lens','?')} cites unknown data: {bad_refs}")
        if keyset and score > 0.5 and not refs:
            issues.append(f"{lens.get('lens','?')} is bullish ({score}) with no evidence_refs")
    return issues


@dataclass
class Memo:
    subject: str
    raw: dict
    go: bool
    confidence: float
    committee: list[dict] = field(default_factory=list)
    parse_ok: bool = True
    evidence_issues: list[str] = field(default_factory=list)

    def killer(self) -> Optional[str]:
        return self.raw.get("what_would_prove_me_wrong")


def generate_memo(subject: str, context: str, lenses: list[Lens], memo_fields: list[str],
                  *, role: str, llm: Callable[[list[dict]], str],
                  evidence_keys: list[str] | None = None) -> Memo:
    messages = build_messages(subject, context, lenses, memo_fields, role, evidence_keys)
    text = llm(messages)
    parsed = extract_json(text)
    if not parsed:
        return Memo(subject=subject, raw={"_unparsed": text[:500]}, go=False, confidence=0.0, parse_ok=False)
    return Memo(subject=subject, raw=parsed, go=bool(parsed.get("go", False)),
                confidence=float(parsed.get("confidence", 0.0) or 0.0),
                committee=parsed.get("committee", []) or [],
                evidence_issues=validate_evidence(parsed, evidence_keys or []))


# --------------------------------------------------------------- decision + gate
def decide(memo: Memo, *, min_confidence: float, min_committee_avg: float = 0.0,
           require_killer: bool = True, require_evidence: bool = True) -> dict:
    """Deterministic gate over the memo. The RULES dispose; the memo only proposes.

    Note: confidence/go/scores all come from the SAME (possibly weak) model, so they are
    self-reported, not independent evidence. The evidence_issues check (Codex hardening) is
    what guards EPISTEMIC risk — that the bullish case is grounded in supplied data."""
    reasons = []
    if not memo.parse_ok:
        return {"approved": False, "reasons": ["memo did not parse"]}
    if not memo.go:
        reasons.append("analyst said No-Go")
    if memo.confidence < min_confidence:
        reasons.append(f"confidence {memo.confidence:.2f} < {min_confidence:.2f}")
    if require_killer and not memo.killer():
        reasons.append("no pre-registered kill-criteria")
    if require_evidence and memo.evidence_issues:
        reasons.append("evidence issues: " + "; ".join(memo.evidence_issues[:3]))
    scores = [c.get("score", 0) for c in memo.committee if isinstance(c, dict)]
    avg = sum(scores) / len(scores) if scores else 0.0
    if avg < min_committee_avg:
        reasons.append(f"committee avg {avg:.2f} < {min_committee_avg:.2f}")
    return {"approved": not reasons, "reasons": reasons, "committee_avg": round(avg, 3),
            "confidence": memo.confidence, "evidence_issues": memo.evidence_issues}


# -------------------------------------------------------------------- post-mortem
def post_mortem(frozen_memo: dict, outcome: dict, *, role: str,
                llm: Callable[[list[dict]], str]) -> str:
    """Compare the FROZEN pre-registered thesis to the realized outcome -> a durable lesson.
    Qualitative only — it never returns parameters to auto-tune (that overfits)."""
    system = (role + "\n\nYou write a SHORT, blunt post-mortem. Compare the PRE-REGISTERED "
              "thesis (frozen before the trade) to what actually happened. Did a kill-criterion "
              "fire? Which lens was right/wrong? State ONE concrete, transferable lesson. Do NOT "
              "propose numeric parameter changes — lessons are qualitative.")
    user = ("FROZEN THESIS:\n" + json.dumps(frozen_memo, indent=2)[:2500] +
            "\n\nREALIZED OUTCOME:\n" + json.dumps(outcome, indent=2)[:800] +
            "\n\nWrite: (1) what we got right, (2) what we got wrong, (3) ONE lesson to inject "
            "into future decisions. <120 words.")
    return llm([{"role": "system", "content": system}, {"role": "user", "content": user}]).strip()
