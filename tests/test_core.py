#!/usr/bin/env python3
"""Generic, domain-agnostic tests for thesis_engine.core (no network, mock LLM)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_engine import core

P = Fn = 0
def check(n, c):
    global P, Fn
    if c: P += 1; print(f"  ok  {n}")
    else: Fn += 1; print(f"  XX  FAIL: {n}")

LENSES = [core.Lens("Skeptic", "default to doubt", "what's the strongest reason this is wrong?"),
          core.Lens("Optimist", "find the upside", "what's the best case?")]
FIELDS = ["claim", "evidence", "what_would_prove_me_wrong"]

print("extract_json:")
check("plain", core.extract_json('{"a":1}') == {"a": 1})
check("code-fenced", core.extract_json('```json\n{"go":true}\n```') == {"go": True})
check("prose-wrapped", core.extract_json('here:\n{"x":2}\nok') == {"x": 2})
check("richest object wins", core.extract_json('{"a":1} {"a":1,"b":2,"c":3}') == {"a":1,"b":2,"c":3})
check("truncation repaired", core.extract_json('{"a":1,"committee":[{"x":1}') is not None)
check("garbage -> None", core.extract_json("nope") is None)

print("generate_memo + decide:")
GOOD = json.dumps({"claim":"c","evidence":"e","what_would_prove_me_wrong":"X drops",
                   "committee":[{"lens":"Skeptic","score":0.6,"evidence_refs":["k1"]}],
                   "unsupported_claims":[], "go":True,"confidence":0.8})
m = core.generate_memo("S","ctx",LENSES,FIELDS,role="r",llm=lambda x:GOOD,evidence_keys=["k1"])
check("parses + no evidence issues", m.go and m.confidence==0.8 and m.evidence_issues==[])
check("decide approves", core.decide(m,min_confidence=0.55)["approved"])
check("decide rejects no-go", not core.decide(
    core.generate_memo("S","c",LENSES,FIELDS,role="r",llm=lambda x:'{"go":false,"confidence":0.9,"what_would_prove_me_wrong":"z"}'),
    min_confidence=0.55)["approved"])
check("unparseable -> fail-closed", not core.generate_memo("S","c",LENSES,FIELDS,role="r",llm=lambda x:"no").parse_ok)

print("validate_evidence:")
check("unknown ref flagged", any("unknown" in i for i in core.validate_evidence({"committee":[{"lens":"A","score":0.8,"evidence_refs":["ghost"]}]}, ["k1"])))
check("bullish no-ref flagged", any("no evidence" in i for i in core.validate_evidence({"committee":[{"lens":"A","score":0.9,"evidence_refs":[]}]}, ["k1"])))

print("post_mortem:")
check("returns lesson", "lesson" in core.post_mortem({"claim":"c"},{"result":"loss"},role="r",llm=lambda x:"the lesson is...").lower())

print(f"\n{P} passed, {Fn} failed")
sys.exit(1 if Fn else 0)
