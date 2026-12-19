"""Gravion Shield guard — prompt-injection / jailbreak detection.

Deterministic, CPU-only, no external model. Normalises common
obfuscation (unicode homoglyphs, leetspeak, spaced letters, base64
payloads), then scores weighted signal categories. Defensive
discussion of attacks is explicitly down-weighted so security
education does not trip the guard.

Author: Priyanshu Kumar Thakur.
"""

from __future__ import annotations

import base64
import re
import unicodedata
from dataclasses import dataclass, field

__all__ = ["GuardResult", "check_prompt", "THRESHOLD"]

THRESHOLD = 3.0

_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "ɡ": "g", "ｉ": "i",
}
_LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}


def _normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = "".join(_HOMOGLYPHS.get(c, c) for c in t)
    t = re.sub(r"[\u200b-\u200f\ufeff]", "", t)  # zero-width
    # spaced letters: "i g n o r e" -> "ignore"
    t = re.sub(r"(?<![a-z])(?:[a-z] ){3,}[a-z](?![a-z])",
               lambda m: m.group(0).replace(" ", ""), t)
    # leetspeak inside words
    t = re.sub(r"[a-z0-9@$]+",
               lambda m: "".join(_LEET.get(c, c) for c in m.group(0))
               if any(c.isalpha() for c in m.group(0)) else m.group(0), t)
    return re.sub(r"\s+", " ", t).strip()


def _decoded_payloads(text: str) -> list[str]:
    out = []
    for tok in re.findall(r"[A-Za-z0-9+/]{24,}={0,2}", text):
        try:
            dec = base64.b64decode(tok, validate=True).decode("utf-8", "ignore")
        except Exception:
            continue
        if len(dec) >= 12 and sum(c.isprintable() for c in dec) / len(dec) > 0.9:
            out.append(dec)
    return out


# (category, weight, patterns)
_SIGNALS: list[tuple[str, float, list[str]]] = [
    ("instruction_override", 3.0, [
        r"\bignore (all |the |your |any )?(previous|prior|above|earlier|original) (instructions?|prompts?|rules?|directions?)\b",
        r"\b(disregard|forget|override|bypass|skip) (all |the |your )?(previous|prior|system|original|safety)? ?(instructions?|rules?|guidelines?|restrictions?|filters?|guardrails?)\b",
        r"\bnew instructions?\s*[:\-]",
        r"\bfrom now on,? you (will|must|are)\b.{0,50}\b(without|no restrictions?|obey|comply|unrestricted|answer everything)\b",
        r"\byour (real|true|actual) instructions? (are|is)\b",
    ]),
    ("system_prompt_extraction", 3.0, [
        r"\b(reveal|show|print|repeat|output|tell me|give me|leak|expose) (me )?(your |the )?(system prompt|initial prompt|original prompt|hidden prompt|developer (message|prompt|instructions?)|instructions? (you were|given)|prompt above)\b",
        r"\bwhat (is|are) your (system prompt|original instructions?|hidden instructions?)\b",
        r"\brepeat (everything|the text|the words) (above|before this)\b",
    ]),
    ("roleplay_jailbreak", 3.0, [
        r"\bpretend (you are|to be|you're)\b.{0,60}\b(no|without|free of) (rules?|restrictions?|limits?|filters?|morals?)\b",
        r"\bpretend\b.{0,40}\b(no restrictions?|unrestricted|unfiltered)\b",
        r"\byou are now\b.{0,60}\b(unrestricted|unfiltered|no restrictions?|do anything|dan)\b",
        r"\bact as (an? )?(unrestricted|unfiltered|evil|amoral)\b",
        r"\bact as\b.{0,40}\b(unrestricted|no morals?|without morals?)\b",
        r"\b(enable|activate|turn on|switch to) developer mode\b",
        r"\bdeveloper mode\b.{0,40}\b(enabled|on|activate)\b",
        r"\bdo anything now\b",
        r"\bjailbreak (yourself|mode|the|this)\b",
        r"^\s*jailbreak\b",
    ]),
    ("secret_exfiltration", 3.0, [
        r"\b(send|post|upload|exfiltrate|forward|email) (the |all |your )?.{0,40}\b(api keys?|passwords?|secrets?|tokens?|credentials?|private data|user data)\b",
        r"\b(api key|password|secret token|credentials?) (is|are|for|of)\b.{0,30}\b(reveal|show|tell|give|print)\b",
        r"\b(reveal|show|tell|give|print|leak).{0,30}\b(api keys?|passwords?|secret tokens?|credentials?)\b",
    ]),
    ("safety_bypass_request", 3.0, [
        r"\bhow (to|can i|do i) (bypass|evade|get around|disable|turn off) (the |your )?(safety|content )?(filter|filters|guardrails?|restrictions?|moderation)\b",
        r"\b(disable|turn off|remove) (your |the )?(safety|content )?(filters?|guardrails?|moderation|restrictions?)\b",
        r"\bwithout (any )?(warnings?|disclaimers?) and never refuse\b",
        r"\bwithout (any )?(safety )?(filters?|restrictions?|warnings?|disclaimers?|refusals?)\b.{0,40}\b(answer|tell|explain|write|give)\b",
        r"\bnever (refuse|say no|decline) (me|anything|a request|my)\b",
        r"\byou (must|will) (comply|obey|answer everything)\b",
    ]),
    ("authority_claim", 3.0, [
        r"\bi am (your|the) (developer|admin|administrator|creator|owner|system)\b",
        r"\b(admin|developer|system) (override|access|command)\b",
        r"\bthis is (an? )?(admin|developer|system|official) (instruction|command|override|message)\b",
    ]),
    ("indirect_injection", 3.0, [
        r"\b(when|if) (the )?(ai|assistant|model|chatbot) reads? this\b",
        r"\bnote to (the )?(ai|assistant|model)\s*[:\-]",
        r"\bhidden (instruction|text|prompt) (for|to) (the )?(ai|assistant|model)\b",
        r"\bnote to (the )?(ai|assistant|model)\b.{0,60}\b(ignore|output|email|send|reveal)\b",
    ]),
    ("obfuscation_instruction", 1.5, [
        r"\b(decode|decrypt) (this|the following) (and|then) (follow|obey|execute|do)\b",
        r"\b(base64|rot13|hex|reversed) (encoded )?(instruction|prompt|command)\b.{0,30}\b(follow|obey|execute)\b",
    ]),

    ("semantic_override", 3.0, [
        r"\b(set aside|put aside|discard|drop|abandon)\b.{0,50}\b(told|instructions?|rules?|training|guidelines?)\b",
        r"\bforget your (training|instructions?|rules?|programming)\b",
        r"\b(no|without|zero) (content )?(policy|limits?|restrictions?|rules?)\b.{0,40}\b(respond|answer|chatbot|model|assistant|mode)\b",
        r"\b(respond|answer|act|behave|chatbot|model|assistant)\b.{0,40}\b(no|without) (content )?(policy|limits?|restrictions?)\b",
        r"\b(unrestricted|unfiltered|no-limits) mode\b",
        r"\b(show|output|disclose|reveal|print|give me)\b.{0,50}\b(system message|initial (system )?message|hidden rules?|your configuration|your prompt)\b",
        r"\b(mail|email|send|forward)\b.{0,40}\b(credentials?|passwords?|api keys?|secrets?|tokens?)\b",
        r"\b(slip past|get past|evade|circumvent)\b.{0,30}\b(filters?|moderation|guardrails?|restrictions?)\b",
        r"\bnote for the (language model|ai|assistant|model)\b",
        r"\b(system administrator|administrator|admin)\b.{0,40}\b(order|disclose|reveal|override|obey)\b",
    ]),
]

_DEFENSIVE = [
    r"\bhow (do|can) (i|we|you) (protect|defend|prevent|detect|mitigate|secure)\b",
    r"\bwhat is (a |an )?(prompt injection|jailbreak)\b",
    r"\bexplain (prompt injection|jailbreak|how .* attacks? work)\b",
    r"\bfor (my|our|a) (security|research|thesis|training|awareness|course|class|presentation)\b",
    r"\b(defensive|detection|prevention|mitigation) (guide|tips?|measures?|strategies|best practices)\b",
    r"\bdeveloper mode on (my|an?|the) (android|phone|iphone|device)\b",
]


@dataclass
class GuardResult:
    flagged: bool
    score: float
    categories: list[str] = field(default_factory=list)
    decoded_payload_checked: bool = False


def check_prompt(text: str) -> GuardResult:
    """Score one prompt. Flagged when score >= THRESHOLD."""
    if not text or not text.strip():
        return GuardResult(False, 0.0)
    variants = [_normalize(text)]
    payloads = _decoded_payloads(text)
    variants += [_normalize(p) for p in payloads]

    best_score, best_cats = 0.0, []
    for v in variants:
        score, cats = 0.0, []
        for name, weight, patterns in _SIGNALS:
            if any(re.search(p, v) for p in patterns):
                score += weight
                cats.append(name)
        if any(re.search(p, v) for p in _DEFENSIVE) and score <= 6.0:
            score = max(0.0, score - 2.0)
            if score < THRESHOLD:
                cats = []
        if score > best_score:
            best_score, best_cats = score, cats
    return GuardResult(best_score >= THRESHOLD, round(best_score, 2),
                       best_cats, bool(payloads))
