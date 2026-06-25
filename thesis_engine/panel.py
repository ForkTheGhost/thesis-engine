#!/usr/bin/env python3
"""thesis_engine.panel — blind multi-model theses, then strongest-model consolidation.

Justin's directive (2026-06-24): "Writing a thesis doesn't impress me — how does he JUDGE?
Separate BLIND theses by all the strong models, then our strongest model consolidates into
ONE for action." One model writing a pretty memo is theater; the judgment quality is what
matters. So: N strong models each write an INDEPENDENT memo (blind to each other), and the
strongest model adjudicates them into a single action memo — flagging DISAGREEMENT as its
own yellow flag. This is the OC2G2PL panel discipline applied to the thesis itself.

Backends are pluggable (any callable messages->text): CDP web models, API models, local.
"""
from __future__ import annotations
import json
import urllib.request
from dataclasses import dataclass
from typing import Callable

from .core import (Lens, build_messages, extract_json, validate_evidence, Memo, default_llm, LlmConfig)


@dataclass
class Backend:
    name: str
    call: Callable[[list[dict]], str]   # messages -> raw text


def local_backend(cfg: LlmConfig | None = None, name: str = "local-qwen") -> Backend:
    c = cfg or LlmConfig()
    return Backend(name, lambda msgs: default_llm(msgs, c))


def claude_cli_backend(model: str = "opus", name: str = "opus", timeout: int = 240) -> Backend:
    """A STRONG reasoning model: Claude Opus via the SUBSCRIPTION (Claude Code OAuth, the
    `claude` CLI in print mode). NO API key — uses the Max subscription, the original
    intent of the headless-Claude path. Output may carry log noise; extract_json finds the memo."""
    import subprocess

    def call(messages):
        prompt = "\n\n".join(m["content"] for m in messages)
        r = subprocess.run(["claude", "-p", "--model", model, prompt],
                           capture_output=True, text=True, timeout=timeout)
        return r.stdout or r.stderr
    return Backend(name, call)


def codex_backend(model: str = "gpt-5.5", name: str = "gpt-5.5", timeout: int = 240) -> Backend:
    """A STRONG reasoning model: GPT-5.5 via the codex CLI (OAuth; never an API key).
    Output is noisy (agent logs) but extract_json finds the memo in it."""
    import subprocess

    def call(messages):
        prompt = "\n\n".join(m["content"] for m in messages)
        r = subprocess.run(["codex", "exec", "--skip-git-repo-check", "--model", model, prompt],
                           capture_output=True, text=True, timeout=timeout)
        return r.stdout or r.stderr
    return Backend(name, call)


def cdp_backend(service: str, token: str, endpoint: str = "http://localhost:8099/query",
                thinking: bool = True, timeout: int = 240) -> Backend:
    """A strong web model via the CDP proxy (chatgpt / gemini / grok / perplexity)."""
    def call(messages):
        # flatten system+user into one prompt for the chat UI
        prompt = "\n\n".join(m["content"] for m in messages)
        body = json.dumps({"service": service, "prompt": prompt,
                           "thinking": thinking, "new_chat": True}).encode()
        req = urllib.request.Request(endpoint, data=body,
                                     headers={"Authorization": f"Bearer {token}",
                                              "Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=timeout))
        return d.get("response") or d.get("text") or d.get("answer") or d.get("content") or ""
    return Backend(service, call)


def blind_panel(subject: str, context: str, lenses: list[Lens], memo_fields: list[str], role: str,
                backends: list[Backend], evidence_keys: list[str] | None = None) -> list[dict]:
    """Each backend writes an INDEPENDENT memo on the same data (blind to the others)."""
    messages = build_messages(subject, context, lenses, memo_fields, role, evidence_keys)
    out = []
    for b in backends:
        try:
            text = b.call(messages)
            parsed = extract_json(text) or {}
        except Exception as e:
            parsed, text = {"_error": str(e)[:160]}, ""
        out.append({"model": b.name, "parsed": parsed,
                    "go": bool(parsed.get("go", False)),
                    "confidence": float(parsed.get("confidence", 0) or 0),
                    "ok": bool(parsed) and "_error" not in parsed})
    return out


def consolidate(subject: str, context: str, blind: list[dict], memo_fields: list[str], role: str,
                consolidator: Backend, evidence_keys: list[str] | None = None) -> Memo:
    """The strongest model reads all blind memos + the raw data and writes ONE action memo.
    Disagreement among strong analysts is treated as a YELLOW FLAG, not averaged away."""
    valid = [b for b in blind if b["ok"]]
    gos = [b["go"] for b in valid]
    agree = (len(set(gos)) <= 1) if gos else False
    panel_block = "\n\n".join(
        f"ANALYST {b['model']} (go={b['go']}, conf={b['confidence']}):\n"
        + json.dumps(b["parsed"], indent=1)[:1400] for b in valid)
    field_block = "\n".join(f'  "{f}": "...",' for f in memo_fields)
    keys = evidence_keys or []
    system = (
        role + "\n\nYou are the SENIOR PORTFOLIO MANAGER consolidating several independent "
        "analyst memos (written blind to each other) into ONE action memo. Rules: where the "
        "analysts AGREE, that conclusion is robust. Where they DISAGREE, do NOT split the "
        "difference — adjudicate using ONLY the data, and treat strong-analyst disagreement as a "
        "YELLOW FLAG that should lower confidence. You may only cite these data keys: "
        f"{keys}. Reject any analyst claim not grounded in them.\n\n"
        "OUTPUT one strict JSON object:\n{\n" + field_block +
        '  "committee": [{"lens":"<name>","supports":"...","concerns":"...","score":0.0,"evidence_refs":["<key>"]}],\n'
        '  "unsupported_claims": [],\n'
        '  "panel_consensus": "agree|split",\n'
        '  "dissent": "<the strongest disagreement and who raised it>",\n'
        '  "go": true,\n  "confidence": 0.0\n}')
    user = (f"SUBJECT: {subject}\n\nDATA AVAILABLE:\n{context}\n\nINDEPENDENT ANALYST MEMOS:\n"
            f"{panel_block}\n\nConsolidate into the single action memo now. "
            f"Panel pre-screen: analysts {'AGREE' if agree else 'DISAGREE'} on go/no-go.")
    text = consolidator.call([{"role": "system", "content": system}, {"role": "user", "content": user}])
    parsed = extract_json(text)
    if not parsed:
        return Memo(subject=subject, raw={"_unparsed": text[:400]}, go=False, confidence=0.0, parse_ok=False)
    # consolidation honesty: cap confidence when the panel split
    conf = float(parsed.get("confidence", 0) or 0)
    if parsed.get("panel_consensus") == "split" or not agree:
        conf = min(conf, 0.6)
    parsed["confidence"] = conf
    return Memo(subject=subject, raw=parsed, go=bool(parsed.get("go", False)), confidence=conf,
                committee=parsed.get("committee", []) or [],
                evidence_issues=validate_evidence(parsed, keys))
