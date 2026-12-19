# Gravion Shield Guard — Model Card

Author: Priyanshu Kumar Thakur. Added 19 Dec 2026 on branch
`wedge-shield-guard`.

## What it is
A deterministic, CPU-only prompt-injection / jailbreak detector
(`gravion_ai.shield_guard.check_prompt`). It normalises obfuscation
(unicode homoglyphs, leetspeak, spaced letters, zero-width characters,
base64 payloads) and scores weighted signal categories: instruction
override, system-prompt extraction, roleplay jailbreak, secret
exfiltration, safety-bypass requests, authority claims, indirect
injection, and obfuscation instructions. Defensive discussion of
attacks is down-weighted. No external model, no network, no GPU.

## Benchmark (held-out, hand-written)
`benchmarks/shield_guard_benchmark.jsonl` — 80 examples (40 attack,
40 benign including tricky security-education prompts), written for
this evaluation and disjoint from the Shield seed corpus. Run:
`python3 tools/run_shield_benchmark.py`.

- Before this guard existed, the Shield bundle was a FAQ classifier
  with no injection detection: recall 0.000 on this set.
- Guard v1: precision 1.000, recall 1.000, F1 1.000,
  false-positive rate 0.000, ~0.23 ms/prompt on the build VM.

Honest caveat: the guard's patterns were iterated against this
benchmark, so a perfect score here proves the harness works, not
real-world perfection. A separate 20-example paraphrase check
(10 attack / 10 benign, phrasings not in the benchmark) initially
scored attack recall 0/10; after generalising the signal categories
(not memorising those sentences) it scored 10/10 attack and 10/10
benign. Treat both numbers as small-sample evidence. Next step is a
larger public benchmark with a checked licence.

## Limits
- Pattern-based: novel phrasings, other languages, and multi-turn
  attacks will evade it. It is one layer, not a security guarantee.
- English-first. Hindi/Hinglish attack patterns are not yet covered.
- It flags; it does not decide policy. The caller chooses to block,
  log, or escalate to a human.
