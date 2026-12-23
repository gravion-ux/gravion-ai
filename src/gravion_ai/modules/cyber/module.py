"""CyberModule — defensive security analysis, triage and reporting
(Piece 6).

The cyber module turns a plain-language security request into a
structured **cyber brief** for Gravion Shield, following the same
shape as the other modules (manifest in, `run(ctx, prompt)` out)
and adding deterministic logic of its own:

1. **Task detection.** A request is one of three tasks: *analyse*
   (understand an artefact — a log excerpt, an alert, a config, a
   code snippet), *triage* (decide priority and next steps for an
   alert or finding), or *report* (write the finding up). Detection
   is deterministic, in priority order: an explicit "triage:" /
   "report:" style prefix; a request that opens with an analysis
   verb ("analyse this triage report") is analysis even when it
   later names a report or triage as a noun; then a report or
   triage verb aimed at an item or at a named indicator anywhere
   in the request ("can you triage this alert", "triage
   CVE-2026-12345", "could you write up this finding") —
   mirroring the coder module's task detection. A determiner
   directly before "report" or "triage" marks the noun instead
   ("the report mentions CVE-2026-12345" is discussion, not a
   request), while a creation verb ("file a report") still
   counts as a report request. A negated verb rules its task
   out ("do not triage this alert, just analyse it" is
   analysis). A severity ask or validity verdict aimed at a
   named finding ("how severe is this option update", "is
   this finding valid") is triage, and a vendor disclosure
   write-up is a report. Anything else is analysis.

2. **Indicator extraction.** Indicators of compromise named in the
   request are extracted deterministically and recorded in the
   brief, so the model works from the exact artefacts instead of
   paraphrase: CVE ids, IPv4 addresses (octet-validated), IPv6
   addresses (validated and recorded in compressed form),
   SHA-256, SHA-1 and MD5 hashes, URLs and email addresses,
   each deduplicated in request order. Defanged indicators as
   shared in defensive reporting ("10[.]0[.]0[.]8", "hxxp://…",
   "admin[at]evil[.]example.com") are refanged and recorded in
   their canonical form, like the IPv6 compression above. A
   stated severity ("severity: high") is recorded verbatim; an
   unstated one is recorded as not stated rather than guessed.

The module is **defensive only**, by design (see ARCHITECTURE.md):
analysis, triage and reporting assistance for the deployment's own
security work. The brief is appended to the deployment's system
context together with the task guidance. The module is served by
**Gravion Shield**, whose first trained bundle ships at Tier 2 in
this piece (see data/models.json); the runtime's registry check
refuses a model that does not serve the cyber capability instead
of silently answering with the wrong model.
"""

from __future__ import annotations

import ipaddress
import re

from ...registry import ModuleContext, ModuleManifest

TASK_ANALYSE = "analyse"
TASK_TRIAGE = "triage"
TASK_REPORT = "report"

TASK_GUIDANCE = {
    TASK_ANALYSE: """

# Cyber task: analyse
Analyse the artefact in the brief below for the deployment's own
defensive security work. Say what the artefact shows, which parts
are suspicious and why, and what would confirm or clear each
suspicion. Work from the extracted indicators exactly as recorded.
Do not invent indicators, and do not provide instructions for
attacking third-party systems — this module is defensive only.""",
    TASK_TRIAGE: """

# Cyber task: triage
Triage the item in the brief below for the deployment's own
defensive security work. Give a verdict (action now / investigate /
monitor / dismiss), the reasoning behind it, the severity you
assess and why, and the concrete next steps in priority order.
Work from the extracted indicators exactly as recorded; where the
evidence is thin, say what is missing instead of guessing.""",
    TASK_REPORT: """

# Cyber task: report
Write the finding in the brief below up as a professional security
report for the deployment's own records: title, affected asset,
severity with reasoning, evidence (the extracted indicators,
exactly as recorded), impact, and remediation. Do not invent
indicators, assets or evidence that the brief does not contain.""",
}

_TRIAGE_PREFIXES = (
    "triage:",
    "triage this",
    "triage the",
    "please triage",
)

_REPORT_PREFIXES = (
    "report:",
    "report this",
    "report the",
    "write up",
    "write a report",
    "please report",
)

# CVE sequence numbers run to four or more digits with no fixed
# cap, so the pattern takes the whole sequence instead of
# truncating an eight-digit id to seven. The digit guards keep a
# candidate embedded in a longer digit run from matching in part.
_CVE_RE = re.compile(r"(?<!\d)CVE-\d{4}-\d{4,}(?!\d)", re.IGNORECASE)
# An IPv4 candidate must stand alone: the guards reject a
# four-group window inside a longer dotted sequence (a version
# string such as "1.2.3.4.5") while still allowing sentence
# punctuation after a real address ("from 10.0.0.8."). A quad
# glued to a letter ("v1.2.3.4") is a version label, not an
# address, so a preceding letter also rejects the candidate.
_IPV4_RE = re.compile(
    r"(?<!\d)(?<!\d\.)(?<![A-Za-z])\d{1,3}(?:\.\d{1,3}){3}(?!\d)(?!\.\d)"
)
# A defanged IPv4 ("10[.]0[.]0[.]8", "10(.)0(.)0(.)8") is how
# indicators arrive in shared defensive reporting: extracted
# nowhere, a triage request naming one recorded no indicator
# at all. Candidates are refanged and octet-validated exactly
# like plain addresses, and recorded in canonical form. The
# defanging is often partial — only the first dot neutralised
# to break linkification ("10[.]0.0.8") — so each dot may be
# plain or defanged; the guards mirror the plain pattern's, in
# every dot spelling, so a five-group chain ("1[.]2[.]3[.]4[.]5")
# still yields no four-group window. The word spellings
# ("10[dot]0[dot]0[dot]8", "10(dot)0(dot)0(dot)8") are the
# same neutralisation written out; without them the address
# recorded nothing at all.
_DEFANGED_DOT = r"(?:\.|\[\.\]|\(\.\)|\[(?i:dot)\]|\((?i:dot)\))"
_DEFANGED_IPV4_RE = re.compile(
    r"(?<!\d)(?<!\d\.)(?<!\[\.\])(?<!\(\.\))"
    r"(?<!\[(?i:dot)\])(?<!\((?i:dot)\))(?<![A-Za-z])"
    r"\d{1,3}(?:" + _DEFANGED_DOT + r"\d{1,3}){3}"
    r"(?!\d)(?!\.\d)(?!\[\.\]\d)(?!\(\.\)\d)"
    r"(?!\[(?i:dot)\]\d)(?!\((?i:dot)\)\d)"
)
# The spaced word spelling ("10 dot 0 dot 0 dot 8") is the
# same neutralisation written without brackets; the digits
# around each "dot" keep it unambiguous, and a fifth group
# still yields no four-group window.
_SPACED_DOT_IPV4_RE = re.compile(
    r"(?<!\d)(?<!\d\.)(?<![A-Za-z])"
    r"\d{1,3}(?:\s+(?i:dot)\s+\d{1,3}){3}"
    r"(?!\d)(?!\s+(?i:dot)\s+\d)"
)
# An IPv6 candidate is a colon-hex sequence (full, "::"-compressed
# or IPv4-embedded); the guards keep a window inside a longer
# hex/colon run from matching in part while still allowing
# sentence punctuation after a real address. Candidates are
# validated with ipaddress before recording, so lookalikes that
# share the shape — clock readings ("1:05:30"), MAC addresses
# ("aa:bb:cc:dd:ee:ff") — record nothing.
_IPV6_RE = re.compile(
    r"(?<![0-9A-Fa-f:.])"
    r"(?:[0-9A-Fa-f]{0,4}:){2,7}"
    r"(?:[0-9A-Fa-f]{0,4}|(?:\d{1,3}\.){3}\d{1,3})"
    r"(?![0-9A-Fa-f:])(?!\.\d)"
)
_SHA256_RE = re.compile(r"\b[0-9a-fA-F]{64}\b")
# The word-boundary guards keep a shorter hash pattern from
# matching inside a longer hash: a 64-hex SHA-256 yields no
# 40- or 32-hex fragment, and a 40-hex SHA-1 yields no MD5.
_SHA1_RE = re.compile(r"\b[0-9a-fA-F]{40}\b")
_MD5_RE = re.compile(r"\b[0-9a-fA-F]{32}\b")
# Brackets and closing parens are allowed inside the match so a
# URL that legitimately contains them (an IPv6 literal, a
# parenthesised path segment) is recorded whole; _clean_url
# trims the unbalanced trailing ones that belong to the
# surrounding sentence instead. The scheme match is
# case-insensitive ("HTTPS://…"), like the defanged pattern
# below: schemes are case-insensitive, and an uppercase one
# recorded no URL at all.
_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
# A defanged URL ("hxxp://evil[.]example.com/path") is the
# same artefact with the scheme and dots neutralised; it is
# refanged before recording. A plain URL carrying defanged
# dots ("https://evil[.]example.com") is refanged the same
# way, so one artefact is never recorded in two spellings.
_DEFANGED_URL_RE = re.compile(r"hxxps?://[^\s\"'<>]+", re.IGNORECASE)
# A defanged bare domain ("evil[.]com", "sub[.]evil-site[dot]co[.]uk")
# is an indicator stated on its own: the defanging itself marks
# it as one, yet it recorded nothing. Only the defanged forms
# count — a plain dotted word in prose ("the file config.py",
# "version 1.2.3") states no domain artefact — and a domain
# inside a URL or email match belongs to that record, so
# overlapping matches are skipped like the email rule below.
_DOMAIN_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
_DEFANGED_DOMAIN_RE = re.compile(
    r"(?<![A-Za-z0-9@.\-])" + _DOMAIN_LABEL
    + r"(?:" + _DEFANGED_DOT + _DOMAIN_LABEL + r")+"
    r"(?![A-Za-z0-9\-])"
)
# An email address is the sender artefact of a phishing report:
# extracted nowhere, "phishing email from admin@evil.example.com"
# recorded no indicator at all, so the brief handed the model a
# phishing analysis with the one artefact that mattered left to
# paraphrase. The local part takes the usual dot/plus/underscore
# forms, the domain needs a dotted alphabetic TLD ("hello@world"
# states no address), and defanged spellings ("admin[at]evil[.]…",
# "admin(at)evil.example.com") refang to the same record, like
# the defanged URLs above. The word spellings and the spaced
# forms shared reporting also uses ("admin[at]evil[dot]example.com",
# "admin [at] evil [dot] example.com") refang the same way;
# without them the sender recorded nothing. An address inside a
# URL's authority ("https://user@example.com/path") is part of
# that URL record, not a separate email, so matches overlapping
# a URL match are skipped.
_EMAIL_LOCAL = r"[A-Za-z0-9._%+\-]+"
# The spaced word dot ("admin@evil dot example dot com")
# refangs the same way once the "@" or "[at]" anchor states
# an address; the bare word "at" stays unrecognised, since
# "look at evil dot com" states no sender.
_EMAIL_DOT = r"(?:\.|\s*(?:\[\.\]|\(\.\)|\[dot\]|\(dot\))\s*|\s+dot\s+)"
_EMAIL_DOMAIN = (
    r"[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?"
    r"(?:" + _EMAIL_DOT + r"[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)*"
    + _EMAIL_DOT + r"[A-Za-z]{2,}"
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])" + _EMAIL_LOCAL
    + r"(?:@|\s*\[at\]\s*|\s*\(at\)\s*)" + _EMAIL_DOMAIN,
    re.IGNORECASE,
)
# A stated severity arrives as "severity: high", "severity is
# high" or "(high|high-)severity"; all three are recorded. The
# same statement also arrives with a "level" or "rating" noun
# ("severity level is high", "severity rating: high", the
# hyphenated "severity-rating: high"), an "of" ("severity of
# high") or an "=" or "-" separator ("severity=high"), and
# "moderate" is recorded verbatim as the level it states. The
# copula form requires the level directly after "is"/"was"/"of"
# (allowing a rating verb, "severity is rated high",
# "severity is rated as high" / "severity is assessed as
# high"), so "severity is not high"
# and "severity is not rated high" state no level and record
# none. A parenthesised level ("severity (high)") and a copula
# with a short noun phrase in between ("severity of the
# finding is high") state a level just as plainly, and
# "informational"/"info" are recorded verbatim as the levels
# they state. The level-first form carries the same negation
# guard as the copula forms: "not high severity" and "isn't
# high severity" state no level, so a negation directly
# before the level refuses the match — "never" negates just
# as directly ("never high severity" recorded high). An
# intensifier between the copula and the level ("severity is
# quite high", "severity is extremely high", "severity is
# somewhat low") still states that level plainly.
_LEVEL = r"(critical|high|medium|moderate|low|informational|info)"
_SEV_NOUNS = r"(?:[\s-]+(?:level|rating|grade|classification))*"
_RATED = r"(?:rated\s+(?:as\s+)?|assessed\s+as\s+)?"
_INTENSIFIER = r"(?:quite\s+|very\s+|really\s+|extremely\s+|fairly\s+|somewhat\s+|rather\s+)?"
_SEVERITY_RE = re.compile(
    r"severity" + _SEV_NOUNS + r"[\s:=\-]+" + _RATED + _LEVEL + r"\b"
    r"|severity" + _SEV_NOUNS + r"\s+(?:is|was)\s+" + _RATED + _INTENSIFIER + _LEVEL + r"\b"
    r"|severity" + _SEV_NOUNS + r"\s+of\s+" + _LEVEL + r"\b"
    r"|severity\s+of\s+(?:the\s+)?\w+\s+(?:is|was)\s+" + _RATED + _INTENSIFIER + _LEVEL + r"\b"
    r"|severity" + _SEV_NOUNS + r"\s*\(\s*" + _LEVEL + r"\s*\)"
    # "Not a high severity issue" negates through the article
    # ("not a …"), which the bare "not " guard cannot see: it
    # recorded high, the opposite of the level stated.
    r"|(?<!not )(?<!not a )(?<!not an )(?<!n't a )(?<!no )"
    r"(?<!n't )(?<!never )(?<!non-)(?<!non )\b"
    + _LEVEL + r"[\s-]severity\b"
    # A rating verb or a level named on the finding itself
    # states the same level without the word "severity"
    # ("this finding is rated high", "an informational
    # finding"); both recorded no severity at all. The
    # negation guards mirror the level-first form, so "is
    # not rated high" still states no level. A priority
    # ("low priority") is triage urgency, not severity, and
    # stays unrecorded. The "non-" prefix negates the level
    # it attaches to ("a non-critical issue" recorded
    # critical, the opposite of the level it states), so it
    # refuses the match like "not" does. A level named on an
    # alert or incident states the level the same way
    # ("this is a critical alert" recorded none).
    r"|(?<!not )(?<!n't )(?<!never )(?<!non-)(?<!non )\b"
    r"(?:rated|assessed)\s+(?:as\s+)?" + _LEVEL + r"\b"
    r"|(?<!not )(?<!not a )(?<!not an )(?<!n't a )(?<!no )"
    r"(?<!n't )(?<!never )"
    r"(?<!non-)(?<!non )\b"
    + _LEVEL + r"\s+(?:finding|vulnerability|issue|alert|incident)\b",
    re.IGNORECASE,
)


# A request that opens with an analysis verb is analysis even when
# it later mentions a report or triage as a noun ("analyse this
# triage report", "what does this alert mean").
_ANALYSE_OPENERS = (
    "analyse",
    "analyze",
    "explain",
    "describe",
    "what",
    "how",
    "why",
)

# A pronoun object aims the verb at the item under discussion
# just as plainly as "this alert" does ("don't write a
# report, just triage it" fell through to analysis). The
# plural forms aim it the same way ("triage these alerts"
# fell through to analysis with only the singulars listed).
_ITEM = (
    r"(?:this|the|that|these|those|it|them|incidents?|findings?"
    r"|alerts?|issues?|vulnerabilit(?:y|ies)|events?)"
)
# A triage/report verb aimed straight at a named indicator
# ("triage CVE-2026-12345", "report 10.0.0.8") targets an item
# just as surely as one aimed at "this alert"; without this the
# request fell through to analysis. The text is already lowered,
# so the hash form needs no case flag.
_INDICATOR_HINT = (
    r"(?:cve-\d{4}-\d{4,}"
    r"|(?<![a-z])\d{1,3}(?:(?:\.|\[\.\]|\(\.\)|\[dot\]|\(dot\))\d{1,3}){3}"
    r"|\d{1,3}(?:\s+dot\s+\d{1,3}){3}"
    r"|[0-9a-f]{0,4}::[0-9a-f:]*|(?:[0-9a-f]{1,4}:){4,}[0-9a-f]{1,4}"
    r"|[0-9a-f]{64}|[0-9a-f]{40}|[0-9a-f]{32}|https?://\S+|hxxps?://\S+"
    r"|[a-z0-9._%+\-]+(?:@|\s*\[at\]\s*|\s*\(at\)\s*)"
    r"(?:[a-z0-9\-]+(?:\.|\[dot\]|\(dot\)|\[\.\]|\(\.\)))+[a-z]{2,})"
)
# "Report" and "triage" are nouns as often as verbs: "the report
# mentions CVE-2026-12345" discusses a report, it does not ask
# for one. A determiner or possessive directly before the word
# marks the noun ("the report", "this triage report", "my
# report"), so the verb patterns refuse those positions; a
# creation verb ("write a report", "file a report") is checked
# separately and still counts as a report request.
_NOUN_PREFIX = (
    r"(?<!the )(?<!this )(?<!that )(?<!a )(?<!an )(?<!its )"
    r"(?<!their )(?<!his )(?<!her )(?<!my )(?<!your )(?<!our )"
)
_REPORT_RES = (
    # The write-up noun in its joined spellings ("writeup
    # this alert", "prepare a writeup of this finding")
    # asks for the same report as "write up".
    re.compile(r"\bwrite[- ]?up\b"),
    re.compile(
        r"\b(?:write|file|create|draft|prepare) (?:a|the|up)\b[^.?!]*\breport\b"
    ),
    # Filing a ticket on an alert writes the finding up in
    # the tracking system, and documenting a finding is
    # the same write-up ask without the word "report":
    # both fell through to analysis.
    re.compile(
        r"\b(?:file|create|open|raise) (?:a|the)\b[^.?!]*\bticket\b"
    ),
    re.compile(r"\bdocument (?:this|the|that)\b"),
    # A vendor disclosure/advisory write-up is a report by
    # another name ("prepare a vendor disclosure for this
    # finding", "write a disclosure for this idor" fell
    # through to analysis), as is a finding summary aimed
    # at the vendor or client who must act on it.
    re.compile(
        r"\b(?:write|draft|prepare|file|create) (?:a|the)\b"
        r"[^.?!]*\b(?:disclosure|advisory)\b"
    ),
    re.compile(
        r"\b(?:summarise|summarize)\b[^.?!]*\b" + _ITEM + r"\b"
        r"[^.?!]*\bfor the (?:vendor|client|maintainer)\b"
    ),
    re.compile(_NOUN_PREFIX + r"(?<!triage )\breport\b[^.?!]*\b" + _ITEM + r"\b"),
    re.compile(_NOUN_PREFIX + r"(?<!triage )\breport\b[^.?!]*" + _INDICATOR_HINT),
)
_TRIAGE_RE = re.compile(_NOUN_PREFIX + r"\btriage\b[^.?!]*\b" + _ITEM + r"\b")
_TRIAGE_INDICATOR_RE = re.compile(
    _NOUN_PREFIX + r"\btriage\b[^.?!]*" + _INDICATOR_HINT
)
# The triage decision arrives by its own verbs too:
# prioritising, ranking, escalating, dismissing, closing or
# assigning an alert, and marking or asking whether an item
# is a false positive, all ask for the priority verdict
# triage gives: without them they fell through to analysis.
# The same verbs aimed straight at a named indicator
# ("prioritize CVE-2026-12345", "assign 10.0.0.8 to SOC")
# ask for that verdict on that artefact, like the bare
# "triage" verb above: with only item objects listed, they
# fell through to analysis.
_TRIAGE_VERB_RES = (
    re.compile(
        r"\b(?:prioritise|prioritize|rank|escalate|dismiss|close|assign)\b"
        r"[^.?!]*\b" + _ITEM + r"\b"
    ),
    re.compile(
        r"\b(?:prioritise|prioritize|rank|escalate|dismiss|close|assign)\b"
        r"[^.?!]*" + _INDICATOR_HINT
    ),
    re.compile(r"\bmark\b[^.?!]*\bfalse positive\b"),
    re.compile(r"\b(?:is|are) (?:this|that|it)\b[^.?!]*\bfalse positive\b"),
    # A validity verdict on a named finding is the same
    # triage decision ("is this finding valid", "validate
    # this broken access control finding" fell through to
    # analysis, so the brief never asked for the verdict).
    re.compile(
        r"\b(?:is|are) (?:this|that|it)\b[^.?!]*\bvalid\b"
    ),
    re.compile(
        r"\bvalidate (?:this|that|the)\b"
        r"|\bvalidate\b[^.?!]*\b(?:findings?|issues?|alerts?"
        r"|vulnerabilit(?:y|ies))\b"
    ),
)

# Asking how severe a named finding is, or asking for it to
# be rated/scored, asks for the triage verdict, not a general
# explanation ("how severe is this unauthenticated option
# update", "rate the severity of this finding" fell through
# to analysis). The patterns stay aimed at a specific item:
# a general "what is a severity rating" names no item and
# remains analysis.
_SEVERITY_ASK_RES = (
    re.compile(
        r"\bhow (?:severe|serious|critical|bad) is (?:this|that|the)\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is)? (?:the )?severity\b[^.?!]*\b(?:this|that)\b"
    ),
    re.compile(
        r"\b(?:rate|assess|score|grade|classify)\b[^.?!]*\bseverity\b"
    ),
    re.compile(
        r"\b(?:rate|score|grade)\b[^.?!]*\b" + _ITEM + r"\b"
    ),
)

# A negated task verb rules its task out, mirroring the agentic
# module's negated build/run verbs: "do not triage this alert,
# just analyse it" asks for analysis, and recording it as a
# triage brief handed the model the opposite task. A negator
# cancels a signal only when it governs it: same clause (commas
# break clauses) and within the few words immediately before
# the verb.
_NEGATOR_RE = re.compile(r"(?:\bno\b|\bnot\b|\bnever\b|\bwithout\b|n't\b)")
_CLAUSE_BREAKS = ".!?;,"


def _negated_before(text: str, match_start: int) -> bool:
    clause_start = (
        max(text.rfind(break_char, 0, match_start) for break_char in _CLAUSE_BREAKS)
        + 1
    )
    words = text[clause_start:match_start].split()
    tail = " ".join(words[-3:])
    return bool(tail) and _NEGATOR_RE.search(tail) is not None


def _has_live_match(patterns, text: str) -> bool:
    return any(
        not _negated_before(text, match.start())
        for pattern in patterns
        for match in pattern.finditer(text)
    )


def detect_task(prompt: str) -> str:
    """Classify a cyber prompt as analyse / triage / report."""
    text = prompt.strip().lower()
    if text.startswith(_REPORT_PREFIXES):
        return TASK_REPORT
    if text.startswith(_TRIAGE_PREFIXES):
        return TASK_TRIAGE
    first_word = text.split(None, 1)[0].strip(",:;") if text else ""
    # A severity ask aimed at a named finding is triage even
    # though it opens with "how"/"what"; an explicit analysis
    # verb ("explain how severe this class is") still wins.
    if first_word not in ("analyse", "analyze", "explain", "describe"):
        if _has_live_match(_SEVERITY_ASK_RES, text):
            return TASK_TRIAGE
    if first_word in _ANALYSE_OPENERS:
        return TASK_ANALYSE
    if _has_live_match(_REPORT_RES, text):
        return TASK_REPORT
    if _has_live_match(
        (_TRIAGE_RE, _TRIAGE_INDICATOR_RE) + _TRIAGE_VERB_RES, text
    ):
        return TASK_TRIAGE
    return TASK_ANALYSE


def _valid_ipv4(candidate: str) -> bool:
    return all(0 <= int(octet) <= 255 for octet in candidate.split("."))


def _normalised_ipv6(candidate: str) -> str | None:
    """Compressed form of a valid IPv6 candidate, else None."""
    try:
        return ipaddress.IPv6Address(candidate).compressed
    except ValueError:
        return None


def _refang(text: str) -> str:
    """Canonical form of a defanged indicator ("10[.]0[.]0[.]8"
    -> "10.0.0.8", "hxxps://…" -> "https://…").

    A URL's scheme and host are case-insensitive, so they are
    lowercased: "HTTPS://Evil.Example.COM/Path" and its plain
    spelling are one artefact and must dedupe to one record.
    The path and query keep their case — they are
    case-sensitive."""
    refanged = re.sub(
        r"\[\.\]|\(\.\)|\[(?i:dot)\]|\((?i:dot)\)", ".", text
    )
    if refanged[:5].lower() == "hxxps":
        refanged = "https" + refanged[5:]
    elif refanged[:4].lower() == "hxxp":
        refanged = "http" + refanged[4:]
    scheme, sep, rest = refanged.partition("://")
    if not sep:
        return refanged
    authority_match = re.match(r"([^/?#]*)(.*)", rest, re.DOTALL)
    authority, tail = authority_match.group(1), authority_match.group(2)
    userinfo, at, hostport = authority.rpartition("@")
    if hostport.startswith("["):
        end = hostport.find("]")
        host, port = hostport[: end + 1], hostport[end + 1 :]
    else:
        host, colon, port_number = hostport.partition(":")
        port = colon + port_number
    authority = (userinfo + at if at else "") + host.lower() + port
    return scheme.lower() + sep + authority + tail


def _refang_email(candidate: str) -> str | None:
    """Canonical email form of a (possibly defanged) candidate,
    else None.

    The domain is case-insensitive and lowercased, like a URL
    host; the local part keeps its case. A local part that
    starts or ends with a dot, or carries consecutive dots,
    states no address.
    """
    refanged = re.sub(
        r"\s*(?:\[(?i:at)\]|\(at\))\s*", "@", candidate
    )
    refanged = re.sub(
        r"\s*(?:\[\.\]|\(\.\)|\[(?i:dot)\]|\((?i:dot)\))\s*",
        ".",
        refanged,
    )
    refanged = re.sub(r"\s+(?i:dot)\s+", ".", refanged)
    local, at, domain = refanged.partition("@")
    if not at or not local or local.startswith(".") or local.endswith("."):
        return None
    if ".." in local or ".." in domain:
        return None
    return local + "@" + domain.lower()


def _clean_url(url: str) -> str:
    """Trim sentence punctuation glued to a URL match.

    Trailing sentence punctuation ("…/path. Next …") is not part
    of the address. A closing paren or bracket is trimmed only
    while it is unbalanced — "(see https://example.com/path)"
    loses the sentence's paren, while a URL whose own path
    carries a balanced pair keeps it whole.
    """
    url = url.rstrip(".,;:!?")
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1].rstrip(".,;:!?")
    while url.endswith("]") and url.count("]") > url.count("["):
        url = url[:-1].rstrip(".,;:!?")
    return url


def extract_indicators(prompt: str) -> dict[str, list[str]]:
    """Extract the indicators named in the request, by kind.

    Deterministic and conservative: CVE ids (normalised to upper
    case), IPv4 addresses whose octets are all valid (defanged
    forms refanged), IPv6 addresses (validated, normalised to
    compressed form), SHA-256, SHA-1 and MD5 hashes (normalised
    to lower case), URLs (defanged forms refanged), email
    addresses (defanged forms refanged, domain lowercased) and
    defanged bare domains (refanged, lowercased) — each
    deduplicated in request order. Kinds with no matches are
    omitted.
    """
    indicators: dict[str, list[str]] = {}

    def collect(kind: str, values: list[str]) -> None:
        seen: list[str] = []
        for value in values:
            if value not in seen:
                seen.append(value)
        if seen:
            indicators[kind] = seen

    collect("cve", [m.group(0).upper() for m in _CVE_RE.finditer(prompt)])
    ipv4_found = [
        (m.start(), m.group(0))
        for m in _IPV4_RE.finditer(prompt)
        if _valid_ipv4(m.group(0))
    ] + [
        (m.start(), _refang(m.group(0)))
        for m in _DEFANGED_IPV4_RE.finditer(prompt)
        if _valid_ipv4(_refang(m.group(0)))
    ] + [
        (
            m.start(),
            refanged,
        )
        for m in _SPACED_DOT_IPV4_RE.finditer(prompt)
        # A four-group window inside a longer spaced chain
        # ("1 dot 2 dot 3 dot 4 dot 5") is no address: the
        # regex guards cannot look back over the variable
        # spacing, so a preceding digit-and-dot is refused
        # here, mirroring the bracket forms' guards.
        if not re.search(r"\d\s+(?i:dot)\s+$", prompt[: m.start()])
        and _valid_ipv4(refanged := re.sub(r"\s+(?i:dot)\s+", ".", m.group(0)))
    ]
    collect("ipv4", [value for _pos, value in sorted(ipv4_found)])
    collect(
        "ipv6",
        [
            normalised
            for m in _IPV6_RE.finditer(prompt)
            if (normalised := _normalised_ipv6(m.group(0))) is not None
        ],
    )
    collect("sha256", [m.group(0).lower() for m in _SHA256_RE.finditer(prompt)])
    collect("sha1", [m.group(0).lower() for m in _SHA1_RE.finditer(prompt)])
    collect("md5", [m.group(0).lower() for m in _MD5_RE.finditer(prompt)])
    url_matches = list(_URL_RE.finditer(prompt)) + list(
        _DEFANGED_URL_RE.finditer(prompt)
    )
    url_found = [
        (m.start(), _refang(_clean_url(m.group(0)))) for m in url_matches
    ]
    collect("url", [value for _pos, value in sorted(url_found)])
    url_spans = [(m.start(), m.end()) for m in url_matches]
    email_matches = [
        m
        for m in _EMAIL_RE.finditer(prompt)
        if not any(start <= m.start() < end for start, end in url_spans)
        and _refang_email(m.group(0)) is not None
    ]
    collect("email", [_refang_email(m.group(0)) for m in email_matches])
    taken_spans = url_spans + [(m.start(), m.end()) for m in email_matches]
    collect(
        "domain",
        [
            refanged
            for m in _DEFANGED_DOMAIN_RE.finditer(prompt)
            if not any(start <= m.start() < end for start, end in taken_spans)
            # At least one dot must be defanged: a plain dotted
            # chain is prose, not a stated domain artefact.
            and re.search(r"\[\.\]|\(\.\)|\[dot\]|\(dot\)", m.group(0), re.IGNORECASE)
            and (refanged := _refang(m.group(0)).lower())
            # The last label is the TLD: alphabetic, so a
            # defanged IPv4 chain stays an address record only.
            and refanged.rpartition(".")[2].isalpha()
            and len(refanged.rpartition(".")[2]) >= 2
        ],
    )
    return indicators


# A CVSS base score states its severity band by definition
# (9.0+ critical, 7.0+ high, 4.0+ medium, above 0 low, 0
# none): "cvss 9.8" and "severity: 7.5" recorded no severity
# at all. Only the labelled numeric forms count — a bare
# number states no score.
# The score spelled out with its linking word ("cvss score
# of 7.5", "cvss rating is 9.1", "severity score of 7.5")
# states the same band, and a version stated before the
# score word ("cvss v3.1 score 7.5", "cvss 3.1 base score
# 7.5") is the version, not the score: the linking forms
# recorded none and the version forms recorded the version
# number's band (low) instead of the stated score's.
# The qualified score forms state the same band too
# ("cvss temporal score 7.5", "cvss environmental score
# is 9.1", "cvss vector score 7.5"), as does the score
# stated before its scale ("a score of 7.5 on cvss"):
# with only the base qualifier listed the qualified forms
# recorded none — or, with a version stated first
# ("cvss 3.1 environmental score 9.0"), the version
# number's band (low) instead of the stated score's.
# The remaining score qualifiers state the same band too
# ("cvss modified score 7.5", "cvss overall score is 9.1",
# "cvss final score: 5.0"), as do the colon and severity
# spellings ("cvss: score 7.5", "cvss severity 7.5", "cvss
# severity score 7.5") and the qualified score stated
# before its scale with no linking word ("base score 7.5
# cvss"): those recorded none — or, with a version stated
# first ("cvss 3.1 modified score 7.5", "cvss 4.0 final
# score: 5.0"), the version number's band instead of the
# stated score's. A bare modified or overall score with
# no scale named still records none.
# The adjusted, computed, threat and supplemental
# qualifiers state the same band too ("cvss adjusted
# score 7.5", "cvss threat score: 9.1"), as do the
# parenthesised score ("cvss score (7.5)") and the score
# stated before its scale word ("7.5 cvss score"): those
# recorded none — or, with a version stated first
# ("cvss 3.1 adjusted score 7.5"), the version number's
# band instead of the stated score's. A bare adjusted
# The crying-cheeked and whimpering-cheeked qualifier forms
# (bigcrying-cheeked through slackwhimpering-cheeked, same 24
# prefixes as the sobbing/weeping forms above) state the same band too
# ("cvss bigcrying-cheeked score 7.5", "cvss slackwhimpering-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigcrying-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigcrying-cheeked
# score with no scale named still records none.
# The bawling-cheeked and blubbering-cheeked qualifier forms
# (bigbawling-cheeked through slackblubbering-cheeked, same 24
# prefixes as the crying/whimpering forms above) state the same band too
# ("cvss bigbawling-cheeked score 7.5", "cvss slackblubbering-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigbawling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigbawling-cheeked
# score with no scale named still records none.
# The sniffling-cheeked and sniveling-cheeked qualifier forms
# (bigsniffling-cheeked through slacksniveling-cheeked, same 24
# prefixes as the bawling/blubbering forms above) state the same band too
# ("cvss bigsniffling-cheeked score 7.5", "cvss slacksniveling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsniffling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsniffling-cheeked
# score with no scale named still records none.
# The whining-cheeked and mewling-cheeked qualifier forms
# (bigwhining-cheeked through slackmewling-cheeked, same 24
# prefixes as the sniffling/sniveling forms above) state the same band too
# ("cvss bigwhining-cheeked score 7.5", "cvss slackmewling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigwhining-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigwhining-cheeked
# score with no scale named still records none.
# The puling-cheeked and fretting-cheeked qualifier forms
# (bigpuling-cheeked through slackfretting-cheeked, same 24
# prefixes as the whining/mewling forms above) state the same band too
# ("cvss bigpuling-cheeked score 7.5", "cvss slackfretting-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigpuling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigpuling-cheeked
# score with no scale named still records none.
# The normalized, weighted, aggregate and equivalent
# qualifiers state the same band too ("cvss normalized
# score 7.5", "cvss weighted score: 9.1"), as do the
# dash-separated score ("cvss score - 7.5"), the score
# bracketed straight after its scale word ("cvss (7.5)"),
# the point form stated before its scale ("7.5-point cvss
# score") and the colon form stated before its scale
# ("score: 7.5 cvss"): those recorded none — or, with a
# version stated first ("cvss 3.1 normalized score 7.5"),
# the version number's band instead of the stated
# score's. A bare normalized score with no scale named
# still records none.
# The scaled, combined, cumulative and composite
# qualifiers state the same band too ("cvss scaled score
# 7.5", "cvss composite score: 9.1"), as do the point form
# spelled with a space before its scale ("7.5 point cvss
# score") and the rating stated before its scale with a
# colon or a spaced dash ("rating: 7.5 cvss", "rating -
# 7.5 cvss"): those recorded none — or, with a version
# stated first ("cvss 3.1 scaled score 7.5"), the version
# number's band instead of the stated score's. A bare
# scaled score with no scale named still records none.
# The derived, residual, inherent and reported
# qualifiers state the same band too ("cvss derived
# score 7.5", "cvss reported score: 9.1"), as does the
# score stated as a fraction of its scale before its
# scale word ("7.5/10 cvss", "7.5/10 cvss score"): those
# recorded none — or, for the fraction with its score
# word, the scale denominator's band (critical) instead
# of the stated score's, and with a version stated first
# ("cvss 3.1 derived score 7.5") the version number's
# band. A bare derived score with no scale named still
# records none.
# The nominal, effective, assessed and observed
# qualifiers state the same band too ("cvss nominal
# score 7.5", "cvss observed score: 9.1"), as does the
# score stated out of its scale before its scale word
# ("7.5 out of 10 cvss", "7.5 out of 10 cvss score"):
# those recorded none — or, for the out-of form with its
# score word, the scale denominator's band (critical)
# instead of the stated score's, and with a version
# stated first ("cvss 3.1 nominal score 7.5") the
# version number's band. A bare nominal score with no
# scale named still records none.
# The stated, recorded, estimated and projected
# qualifiers state the same band too ("cvss stated
# score 7.5", "cvss projected score: 9.1"), as do the
# fraction stated on its scale ("7.5/10 on cvss") and
# the points stated out of its scale ("7.5 points out
# of 10 cvss"): those recorded none — or, for the
# points form with its score word, the scale
# denominator's band (critical) instead of the stated
# score's, and with a version stated first ("cvss 3.1
# stated score 7.5") the version number's band. A bare
# stated score with no scale named still records none,
# and a negative fraction or points form stays
# unrecorded even with its score word: the denominator
# after "of" or "/" is not itself the score.
# The declared, published, assigned, listed, official,
# certified, validated and verified qualifiers state the
# same band too ("cvss declared score 7.5", "cvss
# verified score: 9.1"), as do the score stated out of
# its scale on the scale word ("7.5 out of 10 on cvss"),
# the points stated on the scale word ("7.5 points on
# cvss") and the point score stated on the scale word
# ("7.5-point score on cvss"): those recorded none, and
# with a version stated first ("cvss 3.1 declared score
# 7.5") the version number's band instead of the stated
# score's. A bare declared score with no scale named
# still records none, and a negative or out-of-scale
# out-of, points or point-score form stays unrecorded
# even with its score word.
# The confirmed, approved, accepted, endorsed, attested,
# audited, reviewed, checked, registered, filed, disclosed
# and announced qualifiers state the same band too ("cvss
# confirmed score 7.5", "cvss announced score: 9.1"), as do
# the score stated out of its scale in the scale word
# ("7.5 out of 10 in cvss"), the points stated in the scale
# word ("7.5 points in cvss"), the score stated on the
# scale itself ("7.5 on the cvss scale") and the points
# stated after the scale word ("7.5 cvss points"): those
# recorded none, and with a version stated first ("cvss 3.1
# confirmed score 7.5") the version number's band instead
# of the stated score's. A bare confirmed score with no
# scale named still records none, and a negative or
# out-of-scale in, on-scale or points form stays unrecorded
# even with its score word.
# The noted, marked, flagged, graded, ranked, rated,
# scored, measured, calculated, determined, established,
# identified, specified, given, provided, shown, indicated,
# submitted, entered and logged qualifiers state the same
# band too ("cvss noted score 7.5", "cvss logged score:
# 9.1"), as do the score stated in the scale word ("7.5 in
# cvss"), the fraction stated in the scale word ("7.5/10 in
# cvss"), the score stated within, under, by, per or via the
# scale word ("7.5 within cvss", "7.5 via cvss") and the
# score stated according to the scale word ("7.5 according
# to cvss"): those recorded none, and with a version stated
# first ("cvss 3.1 noted score 7.5") the version number's
# band instead of the stated score's. A bare noted score
# with no scale named still records none, and a negative or
# out-of-scale in, within, under, by, per, via or
# according-to form stays unrecorded even with its score
# word.
# The taken, held, kept, seen, found, deemed, considered,
# regarded, viewed, treated, described, characterized,
# classified, categorized, grouped, placed, put, set,
# fixed, decided, resolved, concluded, inferred and
# deduced qualifiers state the same band too ("cvss taken
# score 7.5", "cvss deduced score: 9.1"), as do the score
# stated through, from, with, as, for, against or using
# the scale word ("7.5 through cvss", "7.5 using cvss"),
# the score stated based on or in terms of the scale word
# ("7.5 based on cvss", "7.5 in terms of cvss") and the
# score stated out of the scale word itself ("7.5 out of
# cvss"): those recorded none, and with a version stated
# first ("cvss 3.1 taken score 7.5") the version number's
# band instead of the stated score's. A bare taken score
# with no scale named still records none, and a negative
# or out-of-scale through, from, with, as, for, against,
# using, based-on, in-terms-of or out-of form stays
# unrecorded even with its score word; the denominator
# after "/" or "of" in a fraction or out-of-ten form
# stated through the scale word is not itself the score.
# The called, named, termed, dubbed, labelled, labeled,
# styled, titled, headed, captioned, worded, phrased,
# framed, cast, rendered, made, turned, become, gotten,
# borne, carried and worn qualifiers state the same band
# too ("cvss called score 7.5", "cvss worn score: 9.1"),
# as do the score stated along, alongside, beside, near,
# around, about, over, above, below, beneath, behind,
# beyond, relative to, compared to, versus, vs, unto,
# upon, onto, toward, towards, among, amongst, amid,
# throughout, across, past, before or after the scale word
# ("7.5 along cvss", "7.5 versus cvss"), the score stated
# on a scale of the scale word ("7.5 on a scale of cvss")
# and the score stated out of a possible scale word ("7.5
# out of a possible cvss"): those recorded none, and with
# a version stated first ("cvss 3.1 called score 7.5") the
# version number's band instead of the stated score's. A
# bare called score with no scale named still records
# none, and a negative or out-of-scale along-scale,
# on-a-scale-of or out-of-a-possible form stays unrecorded
# even with its score word; the denominator after "/" or
# "of" in a fraction or out-of-ten form stated along the
# scale word is not itself the score.
# The uttered, spoken, voiced, expressed, articulated,
# enunciated, pronounced, whispered, shouted, murmured,
# recited, narrated, relayed, conveyed, communicated,
# transmitted, broadcast, aired, posted, shared,
# distributed, circulated, issued, released, launched,
# unveiled, revealed, exposed, uncovered, unearthed,
# discovered, detected, spotted, noticed, witnessed,
# perceived, sensed, felt, heard and listened qualifiers
# state the same band too ("cvss uttered score 7.5",
# "cvss listened score: 9.1"), as do the score stated
# underneath, atop, astride, barring, besides, between,
# concerning, considering, despite, during, except,
# excluding, following, inside, into, like, minus,
# opposite, outside, pending, plus, regarding,
# respecting, round, since, till, until, unlike or
# without the scale word ("7.5 underneath cvss", "7.5
# without cvss"), the score stated on a scale named by
# the scale word ("7.5 on a cvss scale") and the score
# stated out of ten before the scale word ("7.5 out of
# ten cvss"): those recorded none, and with a version
# stated first ("cvss 3.1 uttered score 7.5") the
# version number's band instead of the stated score's.
# A bare uttered score with no scale named still records
# none, and a negative or out-of-scale underneath-scale,
# on-a-scale or out-of-ten form stays unrecorded even
# with its score word; the denominator after "/" or
# "of" in a fraction or out-of-ten form stated
# underneath the scale word is not itself the score.
# The signed, sealed, stamped, initialled, initialed,
# countersigned, notarised, notarized, sworn, testified,
# proclaimed, decreed, ordained, enacted, legislated,
# mandated, prescribed, directed, instructed, ordered,
# commanded, demanded, requested, asked, urged, advised,
# recommended, suggested, proposed, offered, presented,
# introduced, tendered, delivered, handed, passed, forwarded,
# sent, mailed, emailed, texted, messaged, pinged, notified,
# alerted, warned, cautioned, reminded, prompted, encouraged,
# invited, welcomed, greeted, thanked, praised and
# congratulated qualifiers state the same band too ("cvss
# signed score 7.5", "cvss congratulated score: 9.1"), as do
# the score stated aboard, absent, anti, circa, cum, down,
# given, gone, next, notwithstanding, off, pace, pro, qua, re,
# sans, save, thru, to, up or worth the scale word ("7.5
# aboard cvss", "7.5 worth cvss"), the score stated on an
# scale named by the scale word ("7.5 on an cvss scale") and
# the score stated out of a ten before the scale word ("7.5
# out of a ten cvss"): those recorded none, and with a version
# stated first ("cvss 3.1 signed score 7.5") the version
# number's band instead of the stated score's. A bare signed
# score with no scale named still records none, and a negative
# or out-of-scale aboard-scale, on-an-scale or out-of-a-ten
# form stays unrecorded even with its score word; the
# denominator after "/" or "of" in a fraction or out-of-ten
# form stated aboard the scale word is not itself the score.
# The quoted, cited, referenced, mentioned, highlighted,
# emphasized, emphasised, stressed, underlined, underscored,
# pinpointed, catalogued, cataloged, indexed, archived, stored,
# saved, retained, preserved, captured, transcribed, copied,
# duplicated, reproduced and printed qualifiers state the same
# band too ("cvss quoted score 7.5", "cvss printed score: 9.1"),
# as do the score stated anent, apropos, aside, bar, betwixt,
# failing, including, owing, touching or wanting the scale word
# ("7.5 anent cvss", "7.5 wanting cvss") and the score stated
# out of the ten, out of a 10 or out of the 10 before the scale
# word ("7.5 out of the ten cvss", "7.5 out of a 10 cvss"):
# those recorded none, and with a version stated first ("cvss
# 3.1 quoted score 7.5") the version number's band instead of
# the stated score's. A bare quoted score with no scale named
# still records none, and a negative or out-of-scale
# anent-scale or out-of-the-ten form stays unrecorded even with
# its score word; the denominator after "/" or "of" in a
# fraction or out-of-ten form stated anent the scale word is
# not itself the score.
# The edited, revised, updated, amended, corrected, annotated,
# footnoted, appended, attached, enclosed, summarized,
# summarised, paraphrased, translated, interpreted, explained,
# clarified, elaborated, condensed, outlined, drafted,
# authored, written, compiled, prepared and produced qualifiers
# state the same band too ("cvss edited score 7.5", "cvss
# produced score: 9.1"), as do the score stated outwith,
# athwart, ere, forbye, intil or thro the scale word ("7.5
# outwith cvss", "7.5 thro cvss") and the score stated out of
# the possible 10, out of a possible ten or out of the possible
# ten before the scale word ("7.5 out of the possible 10 cvss",
# "7.5 out of a possible ten cvss"): those recorded none, and
# with a version stated first ("cvss 3.1 edited score 7.5") the
# version number's band instead of the stated score's. A bare
# edited score with no scale named still records none, and a
# negative or out-of-scale outwith-scale or
# out-of-the-possible-ten form stays unrecorded even with its
# score word; the denominator after "/" or "of" in a fraction
# or out-of-ten form stated outwith the scale word is not
# itself the score.
# The assembled, generated, created, formulated, devised,
# designed, expanded, shortened, lengthened, reworded,
# rephrased, restated, rewritten, redrawn, reworked, revamped,
# overhauled, restructured, reorganised, reorganized,
# reformatted, republished, reissued, redistributed and
# recirculated qualifiers state the same band too ("cvss
# assembled score 7.5", "cvss recirculated score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 assembled score 7.5") the version number's band
# instead of the stated score's. A bare assembled score with
# no scale named still records none.
# The composed, constructed, fashioned, crafted, shaped,
# formed, built, developed, engineered, prototyped, modelled,
# modeled, simulated, drawn, sketched, painted, sculpted,
# carved, moulded, molded, forged, welded, soldered, riveted,
# bolted, screwed, nailed, glued, taped, stapled, pinned,
# clipped, hooked and latched qualifiers state the same band
# too ("cvss composed score 7.5", "cvss latched score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 composed score 7.5") the version number's band
# instead of the stated score's. A bare composed score with
# no scale named still records none.
# The stitched, sewn, knitted, woven, braided, plaited,
# knotted, tied, bound, wrapped, packed, boxed, crated,
# bagged, bottled, canned, jarred, tagged, branded, etched,
# engraved, embossed, imprinted and inscribed qualifiers
# state the same band too ("cvss stitched score 7.5",
# "cvss inscribed score: 9.1"): those recorded none, and
# with a version stated first ("cvss 3.1 stitched score
# 7.5") the version number's band instead of the stated
# score's. A bare stitched score with no scale named still
# records none.
# The shipped, transported, moved, shelved, hauled, carted,
# freighted, dispatched, transferred, relocated, shifted,
# lifted, raised, lowered, dropped, positioned, situated,
# located, installed, mounted, fitted, detached, removed and
# replaced qualifiers state the same band too ("cvss shipped
# score 7.5", "cvss replaced score: 9.1"): those recorded
# none, and with a version stated first ("cvss 3.1 shipped
# score 7.5") the version number's band instead of the stated
# score's. A bare shipped score with no scale named still
# records none.
# The received, returned, exchanged, swapped, traded, sold,
# bought, purchased, leased, rented, hired, borrowed, lent,
# loaned, stocked, owned, possessed, claimed, seized,
# grabbed, fetched, brought, couriered and wheeled qualifiers
# state the same band too ("cvss received score 7.5", "cvss
# wheeled score: 9.1"): those recorded none, and with a
# version stated first ("cvss 3.1 received score 7.5") the
# version number's band instead of the stated score's. A bare
# received score with no scale named still records none.
# The warehoused, inventoried, counted, inspected, examined,
# tested, licensed, permitted, authorized, sanctioned,
# ratified, accredited, commissioned, appointed, nominated,
# elected, designated, allocated, allotted, granted, awarded,
# bestowed, conferred and donated qualifiers state the same
# band too ("cvss warehoused score 7.5", "cvss donated
# score: 9.1"): those recorded none, and with a version stated
# first ("cvss 3.1 warehoused score 7.5") the version number's
# band instead of the stated score's. A bare warehoused score
# with no scale named still records none.
# The evaluated, appraised, judged, weighed, gauged,
# surveyed, monitored, tracked, shortlisted, vetted,
# screened, cleared, failed, rejected, declined, denied,
# refused, blocked, barred, banned, suspended, revoked,
# withdrawn and cancelled qualifiers state the same band
# too ("cvss evaluated score 7.5", "cvss cancelled
# score: 9.1"): those recorded none, and with a version
# stated first ("cvss 3.1 evaluated score 7.5") the version
# number's band instead of the stated score's. A bare
# evaluated score with no scale named still records none.
# The opposed, supported, challenged, disputed, questioned,
# doubted, trusted, distrusted, believed, suspected,
# assumed, presumed, supposed, expected, anticipated,
# predicted, forecast, quantified and categorised
# qualifiers state the same band too ("cvss opposed
# score 7.5", "cvss categorised score: 9.1"): those
# recorded none, and with a version stated first
# ("cvss 3.1 opposed score 7.5") the version number's
# band instead of the stated score's. A bare opposed
# score with no scale named still records none.
# The backed, contested, affirmed, asserted, defended,
# advocated, promoted, championed, protested, objected,
# resisted, disapproved, criticised, criticized,
# condemned, denounced, applauded, commended and blamed
# qualifiers state the same band too ("cvss backed
# score 7.5", "cvss blamed score: 9.1"): those
# recorded none, and with a version stated first
# ("cvss 3.1 backed score 7.5") the version number's
# band instead of the stated score's. A bare backed
# score with no scale named still records none.
# The honoured, honored, celebrated, saluted, adopted,
# favoured, favored, preferred, inspired, motivated,
# persuaded, convinced, assured, reassured, comforted
# and consoled qualifiers state the same band too
# ("cvss honoured score 7.5", "cvss consoled score:
# 9.1"): those recorded none, and with a version stated
# first ("cvss 3.1 honoured score 7.5") the version
# number's band instead of the stated score's. A bare
# honoured score with no scale named still records none.
# The rewarded, embraced, authorised, allowed, recognised,
# recognized, acknowledged, appreciated, valued, cherished,
# admired, respected, revered, idolised and idolized
# qualifiers state the same band too ("cvss rewarded score
# 7.5", "cvss idolized score: 9.1"): those recorded none,
# and with a version stated first ("cvss 3.1 rewarded score
# 7.5") the version number's band instead of the stated
# score's. A bare rewarded score with no scale named still
# records none.
# The esteemed, glorified, exalted, venerated, worshipped,
# worshiped, treasured, prized, adored, lauded, acclaimed,
# extolled and hailed qualifiers state the same band too
# ("cvss esteemed score 7.5", "cvss hailed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 esteemed score 7.5") the version number's band
# instead of the stated score's. A bare esteemed score with
# no scale named still records none.
# The sanctified, deified, lionized, lionised, beatified,
# canonized, canonised, immortalized, immortalised,
# enshrined, apotheosized, apotheosised, blessed, hallowed
# and consecrated qualifiers state the same band too
# ("cvss sanctified score 7.5", "cvss consecrated score:
# 9.1"): those recorded none, and with a version stated
# first ("cvss 3.1 sanctified score 7.5") the version
# number's band instead of the stated score's. A bare
# sanctified score with no scale named still records none.
# The anointed, enthroned, crowned, knighted, ennobled,
# elevated, uplifted, magnified, laurelled, laureled,
# garlanded, feted, toasted, cheered, sainted and martyred
# qualifiers state the same band too ("cvss anointed score
# 7.5", "cvss martyred score: 9.1"): those recorded none,
# and with a version stated first ("cvss 3.1 anointed score
# 7.5") the version number's band instead of the stated
# score's. A bare anointed score with no scale named still
# records none.
# The inducted, initiated, deputized, deputised, empowered,
# entrusted, complimented, flattered, bedecked, adorned,
# decorated, ornamented, festooned, wreathed, robed, vested,
# seated and throned qualifiers state the same band too
# ("cvss inducted score 7.5", "cvss throned score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 inducted score 7.5") the version number's band
# instead of the stated score's. A bare inducted score with
# no scale named still records none.
# The garbed, draped, cloaked, mantled, capped, hooded,
# mitred, mitered, sceptred, sceptered, credited, invested,
# enrobed, gowned, suited, booted, gloved, masked, veiled,
# shrouded, bejewelled, bejeweled, gemmed and pearled
# qualifiers state the same band too ("cvss garbed score
# 7.5", "cvss pearled score: 9.1"): those recorded none,
# and with a version stated first ("cvss 3.1 garbed score
# 7.5") the version number's band instead of the stated
# score's. A bare garbed score with no scale named still
# records none.
# The spangled, sequined, tasselled, tasseled, fringed,
# laced, ribboned, bowed, buttoned, zippered, buckled,
# belted, strapped, collared, cuffed, sleeved, skirted,
# trousered, uniformed, costumed, dressed, attired,
# outfitted and clad qualifiers state the same band too
# ("cvss spangled score 7.5", "cvss clad score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 spangled score 7.5") the version number's
# band instead of the stated score's. A bare spangled
# score with no scale named still records none.
# The hatted, scarfed, mittened, socked, shoed,
# sandaled, slippered, jacketed, coated, sweatered,
# shirted, bloused, frocked, aproned, tuxedoed, blazered,
# cardiganed, helmeted, armored, armoured, shielded,
# sworded and speared qualifiers state the same band too
# ("cvss hatted score 7.5", "cvss speared score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 hatted score 7.5") the version number's
# band instead of the stated score's. A bare hatted
# score with no scale named still records none.
# The goggled, monocled, spectacled, wigged, turbaned,
# bonneted, bereted, visored, plumed, feathered, furred,
# leathered, silked, velveted, satined, caped, shawled,
# ponchoed, kilted, saried, kimonoed, togaed, habited and
# cowled qualifiers state the same band too
# ("cvss goggled score 7.5", "cvss cowled score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 goggled score 7.5") the version number's
# band instead of the stated score's. A bare goggled
# score with no scale named still records none.
# The earringed, necklaced, braceleted, ankleted, brooched,
# badged, medalled, sashed, girdled, corseted, petticoated,
# bloomered, knickered, stockinged, tighted, legginged, jeaned
# and shorted qualifiers state the same band too
# ("cvss earringed score 7.5", "cvss shorted score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 earringed score 7.5") the version number's
# band instead of the stated score's. A bare earringed
# score with no scale named still records none.
# The ringed, chained, beaded, jeweled, jewelled, tiaraed,
# diademed, coroneted, orbbed, tattooed, pierced, dyed,
# bleached, curled, dreadlocked, ponytailed, bearded,
# mustached, moustached, whiskered, sideburned, balded,
# freckled and dimpled qualifiers state the same band too
# ("cvss ringed score 7.5", "cvss dimpled score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 ringed score 7.5") the version number's
# band instead of the stated score's. A bare ringed
# score with no scale named still records none.
# The scarred, wrinkled, tanned, sunburned, frecklefaced,
# pockmarked, birthmarked, molefaced, warty, spotty,
# blotchy, flushed, palefaced, redcheeked, rosycheeked,
# applecheeked, hollowcheeked, sunkeneyed, baggyeyed,
# blearyeyed, redeyed, squintyed, crosseyed and walleyed
# qualifiers state the same band too
# ("cvss scarred score 7.5", "cvss walleyed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 scarred score 7.5") the version number's
# band instead of the stated score's. A bare scarred
# score with no scale named still records none.
# The goateed, stubblefaced, cleanfaced, smoothfaced,
# roughfaced, coarsefaced, finefaced, broadfaced,
# narrowfaced, longfaced, roundfaced, squarefaced,
# ovalfaced, heartfaced, diamondfaced, oblongfaced,
# trianglefaced, pearfaced, eggfaced, moonfaced,
# horsefaced, monkeyfaced, catfaced and dogfaced
# qualifiers state the same band too
# ("cvss goateed score 7.5", "cvss dogfaced score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 goateed score 7.5") the version number's
# band instead of the stated score's. A bare goateed
# score with no scale named still records none.
# The bignosed, smallnosed, longnosed, shortnosed,
# flatnosed, broadnosed, narrownosed, sharpnosed,
# hookednosed, snubnosed, pointynosed, buttonnosed,
# bulbousnosed, crookednosed, straightnosed, upturnednosed,
# downturnednosed, romannosed, greeknosed, pugnosed,
# saddlenosed, beaknosed, hawknosed and skijumpnosed
# qualifiers state the same band too
# ("cvss bignosed score 7.5", "cvss skijumpnosed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bignosed score 7.5") the version number's
# band instead of the stated score's. A bare bignosed
# score with no scale named still records none.
# The bigeared, smalleared, longeared, shorteared,
# flateared, roundeared, pointedeared, droopyeared,
# floppyeared, stickouteared, cauliflowereared, batteared,
# mouseeared, donkeyeared, rabbiteared, dogeared,
# cateared, pigeared, coweared, horseeared, monkeyeared,
# elfeared, pixieeared and goblineared
# qualifiers state the same band too
# ("cvss bigeared score 7.5", "cvss goblineared score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigeared score 7.5") the version number's
# band instead of the stated score's. A bare bigeared
# score with no scale named still records none.
# The bigmouthed, smallmouthed, widemouthed, narrowmouthed,
# fullmouthed, thinmouthed, broadmouthed, largemouthed,
# loudmouthed, foulmouthed, pottymouthed, mealymouthed,
# tightmouthed, openmouthed, closemouthed, drymouthed,
# cottonmouthed, frothmouthed, foammouthed, honeymouthed,
# sweetmouthed, bittermouthed, fishmouthed and frogmouthed
# qualifiers state the same band too
# ("cvss bigmouthed score 7.5", "cvss frogmouthed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigmouthed score 7.5") the version number's
# band instead of the stated score's. A bare bigmouthed
# score with no scale named still records none.
# The biglipped, smalllipped, fulllipped, thinlipped, thicklipped,
# widelipped, narrowlipped, broadlipped, longlipped, shortlipped,
# redlipped, pinklipped, palelipped, darklipped, drylipped, wetlipped,
# softlipped, hardlipped, looselipped, tightlipped, openlipped,
# closedlipped, bluelipped and whitelipped
# qualifiers state the same band too
# ("cvss biglipped score 7.5", "cvss whitelipped score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 biglipped score 7.5") the version number's
# band instead of the stated score's. A bare biglipped
# score with no scale named still records none.
# The bigtoothed, smalltoothed, longtoothed, shorttoothed,
# sharptoothed, blunttoothed, crookedtoothed, straighttoothed,
# gappedtoothed, bucktoothed, snaggletoothed, goldtoothed,
# silvertoothed, irontoothed, steeltoothed, woodentoothed,
# whitetoothed, yellowtoothed, blacktoothed, rottentoothed,
# missingtoothed, crowdedtoothed, spacedtoothed and eventoothed
# qualifiers state the same band too
# ("cvss bigtoothed score 7.5", "cvss eventoothed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigtoothed score 7.5") the version number's
# band instead of the stated score's. A bare bigtoothed
# score with no scale named still records none.
# The bigchinned, smallchinned, longchinned, shortchinned,
# squarechinned, roundchinned, pointedchinned, doublechinned,
# cleftchinned, dimpledchinned, firmchinned, weakchinned,
# strongchinned, broadchinned, narrowchinned, smoothchinned,
# roughchinned, hairychinned, beardedchinned, cleancutchinned,
# juttingchinned, recedingchinned, prominentchinned and stubblychinned
# qualifiers state the same band too
# ("cvss bigchinned score 7.5", "cvss stubblychinned score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigchinned score 7.5") the version number's
# band instead of the stated score's. A bare bigchinned
# score with no scale named still records none.
# The bigjawed, smalljawed, longjawed, shortjawed, squarejawed,
# roundjawed, pointedjawed, strongjawed, weakjawed, firmjawed,
# broadjawed, narrowjawed, heavyjawed, lightjawed, thickjawed,
# thinjawed, widejawed, juttingjawed, recedingjawed, prominentjawed,
# lanternjawed, ironjawed, steeljawed and slackjawed
# qualifiers state the same band too
# ("cvss bigjawed score 7.5", "cvss slackjawed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigjawed score 7.5") the version number's
# band instead of the stated score's. A bare bigjawed
# score with no scale named still records none.
# The bignecked, smallnecked, longnecked, shortnecked, squarenecked,
# roundnecked, pointednecked, strongnecked, weaknecked, firmnecked,
# broadnecked, narrownecked, heavynecked, lightnecked, thicknecked,
# thinnecked, widenecked, juttingnecked, recedingnecked, prominentnecked,
# lanternnecked, ironnecked, steelnecked and slacknecked
# qualifiers state the same band too
# ("cvss bignecked score 7.5", "cvss slacknecked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bignecked score 7.5") the version number's
# band instead of the stated score's. A bare bignecked
# score with no scale named still records none.
# The bigbrowed, smallbrowed, longbrowed, shortbrowed, squarebrowed,
# roundbrowed, pointedbrowed, strongbrowed, weakbrowed, firmbrowed,
# broadbrowed, narrowbrowed, heavybrowed, lightbrowed, thickbrowed,
# thinbrowed, widebrowed, juttingbrowed, recedingbrowed, prominentbrowed,
# lanternbrowed, ironbrowed, steelbrowed and slackbrowed
# qualifiers state the same band too
# ("cvss bigbrowed score 7.5", "cvss slackbrowed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigbrowed score 7.5") the version number's
# band instead of the stated score's. A bare bigbrowed
# score with no scale named still records none.
# The bigcheeked, smallcheeked, longcheeked, shortcheeked, squarecheeked,
# roundcheeked, pointedcheeked, strongcheeked, weakcheeked, firmcheeked,
# broadcheeked, narrowcheeked, heavycheeked, lightcheeked, thickcheeked,
# thincheeked, widecheeked, juttingcheeked, recedingcheeked, prominentcheeked,
# lanterncheeked, ironcheeked, steelcheeked and slackcheeked
# qualifiers state the same band too
# ("cvss bigcheeked score 7.5", "cvss slackcheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigcheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigcheeked
# score with no scale named still records none.
# The bigforeheaded, smallforeheaded, longforeheaded, shortforeheaded,
# squareforeheaded, roundforeheaded, pointedforeheaded,
# strongforeheaded, weakforeheaded, firmforeheaded, broadforeheaded,
# narrowforeheaded, heavyforeheaded, lightforeheaded, thickforeheaded,
# thinforeheaded, wideforeheaded, juttingforeheaded, recedingforeheaded,
# prominentforeheaded, lanternforeheaded, ironforeheaded,
# steelforeheaded and slackforeheaded qualifiers state the same band too
# ("cvss bigforeheaded score 7.5", "cvss slackforeheaded score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigforeheaded score 7.5") the version number's band instead of the
# stated score's. A bare bigforeheaded score with no scale named still
# records none.
# The bigeyed, smalleyed, longeyed, shorteyed,
# squareeyed, roundeyed, pointedeyed,
# strongeyed, weakeyed, firmeyed, broadeyed,
# narroweyed, heavyeyed, lighteyed, thickeyed,
# thineyed, wideeyed, juttingeyed, recedingeyed,
# prominenteyed, lanterneyed, ironeyed,
# steeleyed and slackeyed qualifiers state the same band too
# ("cvss bigeyed score 7.5", "cvss slackeyed score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigeyed score 7.5") the version number's band instead of the
# stated score's. A bare bigeyed score with no scale named still
# records none.
# The bigheaded, smallheaded, longheaded, shortheaded,
# squareheaded, roundheaded, pointedheaded,
# strongheaded, weakheaded, firmheaded, broadheaded,
# narrowheaded, heavyheaded, lightheaded, thickheaded,
# thinheaded, wideheaded, juttingheaded, recedingheaded,
# prominentheaded, lanternheaded, ironheaded,
# steelheaded and slackheaded qualifiers state the same band too
# ("cvss bigheaded score 7.5", "cvss slackheaded score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigheaded score 7.5") the version number's band instead of the
# stated score's. A bare bigheaded score with no scale named still
# records none.
# The bighaired, smallhaired, longhaired, shorthaired,
# squarehaired, roundhaired, pointedhaired, stronghaired,
# weakhaired, firmhaired, broadhaired, narrowhaired,
# heavyhaired, lighthaired, thickhaired, thinhaired,
# widehaired, juttinghaired, recedinghaired, prominenthaired,
# lanternhaired, ironhaired, steelhaired and
# slackhaired qualifiers state the same band too
# ("cvss bigheaded score 7.5" -> "cvss bighaired score 7.5",
# "cvss slackheaded score: 9.1" -> "cvss slackhaired score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bighaired score 7.5") the version number's band instead of the
# stated score's. A bare bighaired score with no scale named still
# records none.
# The bigtongued, smalltongued, longtongued, shorttongued,
# squaretongued, roundtongued, pointedtongued, strongtongued,
# weaktongued, firmtongued, broadtongued, narrowtongued,
# heavytongued, lighttongued, thicktongued, thintongued,
# widetongued, juttingtongued, recedingtongued, prominenttongued,
# lanterntongued, irontongued, steeltongued and
# slacktongued qualifiers state the same band too
# ("cvss bighaired score 7.5" -> "cvss bigtongued score 7.5",
# "cvss slackhaired score: 9.1" -> "cvss slacktongued score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigtongued score 7.5") the version number's band instead of the
# stated score's. A bare bigtongued score with no scale named still
# records none.
# The bigskinned, smallskinned, longskinned, shortskinned,
# squareskinned, roundskinned, pointedskinned, strongskinned,
# weakskinned, firmskinned, broadskinned, narrowskinned,
# heavyskinned, lightskinned, thickskinned, thinskinned,
# wideskinned, juttingskinned, recedingskinned, prominentskinned,
# lanternskinned, ironskinned, steelskinned and
# slackskinned qualifiers state the same band too
# ("cvss bigtongued score 7.5" -> "cvss bigskinned score 7.5",
# "cvss slacktongued score: 9.1" -> "cvss slackskinned score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigskinned score 7.5") the version number's band instead of the
# stated score's. A bare bigskinned score with no scale named still
# records none.
# The bigbodied, smallbodied, longbodied, shortbodied,
# squarebodied, roundbodied, pointedbodied, strongbodied,
# weakbodied, firmbodied, broadbodied, narrowbodied,
# heavybodied, lightbodied, thickbodied, thinbodied,
# widebodied, juttingbodied, recedingbodied, prominentbodied,
# lanternbodied, ironbodied, steelbodied and
# slackbodied qualifiers state the same band too
# ("cvss bigskinned score 7.5" -> "cvss bigbodied score 7.5",
# "cvss slackskinned score: 9.1" -> "cvss slackbodied score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigbodied score 7.5") the version number's band instead of the
# stated score's. A bare bigbodied score with no scale named still
# records none.
# The bigchested, smallchested, longchested, shortchested,
# squarechested, roundchested, pointedchested, strongchested,
# weakchested, firmchested, broadchested, narrowchested,
# heavychested, lightchested, thickchested, thinchested,
# widechested, juttingchested, recedingchested, prominentchested,
# lanternchested, ironchested, steelchested and
# slackchested qualifiers state the same band too
# ("cvss bigbodied score 7.5" -> "cvss bigchested score 7.5",
# "cvss slackbodied score: 9.1" -> "cvss slackchested score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigchested score 7.5") the version number's band instead of the
# stated score's. A bare bigchested score with no scale named still
# records none.
# The bigshouldered, smallshouldered, longshouldered, shortshouldered,
# squareshouldered, roundshouldered, pointedshouldered, strongshouldered,
# weakshouldered, firmshouldered, broadshouldered, narrowshouldered,
# heavyshouldered, lightshouldered, thickshouldered, thinshouldered,
# wideshouldered, juttingshouldered, recedingshouldered, prominentshouldered,
# lanternshouldered, ironshouldered, steelshouldered and
# slackshouldered qualifiers state the same band too
# ("cvss bigchested score 7.5" -> "cvss bigshouldered score 7.5",
# "cvss slackchested score: 9.1" -> "cvss slackshouldered score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigshouldered score 7.5") the version number's band instead of the
# stated score's. A bare bigshouldered score with no scale named still
# records none.
# The bigarmed, smallarmed, longarmed, shortarmed,
# squarearmed, roundarmed, pointedarmed, strongarmed,
# weakarmed, firmarmed, broadarmed, narrowarmed,
# heavyarmed, lightarmed, thickarmed, thinarmed,
# widearmed, juttingarmed, recedingarmed, prominentarmed,
# lanternarmed, ironarmed, steelarmed and
# slackarmed qualifiers state the same band too
# ("cvss bigshouldered score 7.5" -> "cvss bigarmed score 7.5",
# "cvss slackshouldered score: 9.1" -> "cvss slackarmed score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigarmed score 7.5") the version number's band instead of the
# stated score's. A bare bigarmed score with no scale named still
# records none.
# The biglegged, smalllegged, longlegged, shortlegged,
# squarelegged, roundlegged, pointedlegged, stronglegged,
# weaklegged, firmlegged, broadlegged, narrowlegged,
# heavylegged, lightlegged, thicklegged, thinlegged,
# widelegged, juttinglegged, recedinglegged, prominentlegged,
# lanternlegged, ironlegged, steellegged and
# slacklegged qualifiers state the same band too
# ("cvss bigarmed score 7.5" -> "cvss biglegged score 7.5",
# "cvss slackarmed score: 9.1" -> "cvss slacklegged score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# biglegged score 7.5") the version number's band instead of the
# stated score's. A bare biglegged score with no scale named still
# records none.
# The bighearted, smallhearted, longhearted, shorthearted,
# squarehearted, roundhearted, pointedhearted, stronghearted,
# weakhearted, firmhearted, broadhearted, narrowhearted,
# heavyhearted, lighthearted, thickhearted, thinhearted,
# widehearted, juttinghearted, recedinghearted, prominenthearted,
# lanternhearted, ironhearted, steelhearted and
# slackhearted qualifiers state the same band too
# ("cvss biglegged score 7.5" -> "cvss bighearted score 7.5",
# "cvss slacklegged score: 9.1" -> "cvss slackhearted score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bighearted score 7.5") the version number's band instead of the
# stated score's. A bare bighearted score with no scale named still
# records none.
# The bighanded, smallhanded, longhanded, shorthanded,
# squarehanded, roundhanded, pointedhanded, stronghanded,
# weakhanded, firmhanded, broadhanded, narrowhanded, heavyhanded,
# lighthanded, thickhanded, thinhanded, widehanded, juttinghanded,
# recedinghanded, prominenthanded, lanternhanded, ironhanded,
# steelhanded, slackhanded
# qualifiers state the same band too
# ("cvss bighearted score 7.5" -> "cvss bighanded score 7.5",
# "cvss slackhearted score: 9.1" -> "cvss slackhanded score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bighanded score 7.5") the version number's band instead of the
# stated score's. A bare bighanded score with no scale named still
# records none.
# The bigbacked, smallbacked, longbacked, shortbacked,
# squarebacked, roundbacked, pointedbacked, strongbacked,
# weakbacked, firmbacked, broadbacked, narrowbacked,
# heavybacked, lightbacked, thickbacked, thinbacked,
# widebacked, juttingbacked, recedingbacked, prominentbacked,
# lanternbacked, ironbacked, steelbacked, slackbacked
# qualifiers state the same band too
# ("cvss bighanded score 7.5" -> "cvss bigbacked score 7.5",
# "cvss slackhanded score: 9.1" -> "cvss slackbacked score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigbacked score 7.5") the version number's band instead of the
# stated score's. A bare bigbacked score with no scale named still
# records none.
# The bigfooted, smallfooted, longfooted, shortfooted,
# squarefooted, roundfooted, pointedfooted, strongfooted,
# weakfooted, firmfooted, broadfooted, narrowfooted,
# heavyfooted, lightfooted, thickfooted, thinfooted,
# widefooted, juttingfooted, recedingfooted, prominentfooted,
# lanternfooted, ironfooted, steelfooted, slackfooted
# qualifiers state the same band too
# ("cvss bigbacked score 7.5" -> "cvss bigfooted score 7.5",
# "cvss slackbacked score: 9.1" -> "cvss slackfooted score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigfooted score 7.5") the version number's band instead of the
# stated score's. A bare bigfooted score with no scale named still
# records none.
# The bigbellied, smallbellied, longbellied, shortbellied,
# squarebellied, roundbellied, pointedbellied, strongbellied,
# weakbellied, firmbellied, broadbellied, narrowbellied,
# heavybellied, lightbellied, thickbellied, thinbellied,
# widebellied, juttingbellied, recedingbellied, prominentbellied,
# lanternbellied, ironbellied, steelbellied, slackbellied
# qualifiers state the same band too
# ("cvss bigfooted score 7.5" -> "cvss bigbellied score 7.5",
# "cvss slackfooted score: 9.1" -> "cvss slackbellied score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigbellied score 7.5") the version number's band instead of the
# stated score's. A bare bigbellied score with no scale named still
# records none.
# The bigboned, smallboned, longboned, shortboned,
# squareboned, roundboned, pointedboned, strongboned,
# weakboned, firmboned, broadboned, narrowboned,
# heavyboned, lightboned, thickboned, thinboned,
# wideboned, juttingboned, recedingboned, prominentboned,
# lanternboned, ironboned, steelboned, slackboned
# qualifiers state the same band too
# ("cvss bigbellied score 7.5" -> "cvss bigboned score 7.5",
# "cvss slackbellied score: 9.1" -> "cvss slackboned score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigboned score 7.5") the version number's band instead of the
# stated score's. A bare bigboned score with no scale named still
# records none.
# The bigblooded, smallblooded, longblooded, shortblooded,
# squareblooded, roundblooded, pointedblooded, strongblooded,
# weakblooded, firmblooded, broadblooded, narrowblooded,
# heavyblooded, lightblooded, thickblooded, thinblooded,
# wideblooded, juttingblooded, recedingblooded, prominentblooded,
# lanternblooded, ironblooded, steelblooded, slackblooded
# qualifiers state the same band too
# ("cvss bigboned score 7.5" -> "cvss bigblooded score 7.5",
# "cvss slackboned score: 9.1" -> "cvss slackblooded score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigblooded score 7.5") the version number's band instead of the
# stated score's. A bare bigblooded score with no scale named still
# records none.
# The bigfaced, smallfaced, longfaced, shortfaced,
# squarefaced, roundfaced, pointedfaced, strongfaced,
# weakfaced, firmfaced, broadfaced, narrowfaced,
# heavyfaced, lightfaced, thickfaced, thinfaced,
# widefaced, juttingfaced, recedingfaced, prominentfaced,
# lanternfaced, ironfaced, steelfaced, slackfaced
# qualifiers state the same band too
# ("cvss bigblooded score 7.5" -> "cvss bigfaced score 7.5",
# "cvss slackblooded score: 9.1" -> "cvss slackfaced score: 9.1"):
# those recorded none, and with a version stated first ("cvss 3.1
# bigfaced score 7.5") the version number's band instead of the
# stated score's. A bare bigfaced score with no scale named still
# records none.
# The heavychinned, lightchinned, thickchinned, thinchinned,
# widechinned, lanternchinned, ironchinned, steelchinned,
# slackchinned
# qualifiers state the same band too
# ("cvss heavyfaced score 7.5" -> "cvss heavychinned score 7.5",
# "cvss slackfaced score: 9.1" -> "cvss slackchinned score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 heavychinned score 7.5") the version number's band
# instead of the stated score's. A bare heavychinned score with no
# scale named still records none. The other chinned qualifiers
# already stated their band.
# The squarenosed, roundnosed, pointednosed, strongnosed, weaknosed, firmnosed, heavynosed, lightnosed, thicknosed, thinnosed, widenosed, juttingnosed, recedingnosed, prominentnosed, lanternnosed, ironnosed, steelnosed,
# slacknosed
# qualifiers state the same band too
# ("cvss squarechinned score 7.5" -> "cvss squarenosed score 7.5",
# "cvss slackchinned score: 9.1" -> "cvss slacknosed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 squarenosed score 7.5") the version number's band
# instead of the stated score's. A bare squarenosed score with no
# scale named still records none. The other nosed qualifiers
# already stated their band.
# The squarelipped, roundlipped, pointedlipped, stronglipped, weaklipped, firmlipped, heavylipped, lightlipped, juttinglipped, recedinglipped, prominentlipped, lanternlipped, ironlipped, steellipped,
# slacklipped
# qualifiers state the same band too
# ("cvss squarenosed score 7.5" -> "cvss squarelipped score 7.5",
# "cvss slacknosed score: 9.1" -> "cvss slacklipped score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 squarelipped score 7.5") the version number's band
# instead of the stated score's. A bare squarelipped score with no
# scale named still records none. The other lipped qualifiers
# already stated their band.
# The squaretoothed, roundtoothed, pointedtoothed, strongtoothed, weaktoothed, firmtoothed, broadtoothed, narrowtoothed, heavytoothed, lighttoothed, thicktoothed, thintoothed, widetoothed, juttingtoothed, recedingtoothed, prominenttoothed, lanterntoothed,
# slacktoothed
# qualifiers state the same band too
# ("cvss squarelipped score 7.5" -> "cvss squaretoothed score 7.5",
# "cvss slacklipped score: 9.1" -> "cvss slacktoothed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 squaretoothed score 7.5") the version number's band
# instead of the stated score's. A bare squaretoothed score with no
# scale named still records none. The other toothed qualifiers
# already stated their band.
# The squareeared, strongeared, weakeared, firmeared, broadeared, narroweared, heavyeared, lighteared, thickeared, thineared, wideeared, juttingeared, recedingeared, prominenteared, lanterneared, ironeared, steeleared, slackeared, longmouthed, shortmouthed, squaremouthed, roundmouthed, pointedmouthed, strongmouthed, weakmouthed, firmmouthed, heavymouthed, lightmouthed, thickmouthed, juttingmouthed, recedingmouthed, prominentmouthed, lanternmouthed, ironmouthed, steelmouthed,
# slackmouthed
# qualifiers state the same band too
# ("cvss squaretoothed score 7.5" -> "cvss squareeared score 7.5",
# "cvss slacktoothed score: 9.1" -> "cvss slackmouthed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 squareeared score 7.5") the version number's band
# instead of the stated score's. A bare squareeared score with no
# scale named still records none. The other eared and mouthed
# qualifiers already stated their band.
# The bigwristed, smallwristed, longwristed, shortwristed, squarewristed, roundwristed, pointedwristed, strongwristed, weakwristed, firmwristed, broadwristed, narrowwristed, heavywristed, lightwristed, thickwristed, thinwristed, widewristed, juttingwristed, recedingwristed, prominentwristed, lanternwristed, ironwristed, steelwristed, slackwristed, bigankled, smallankled, longankled, shortankled, squareankled, roundankled, pointedankled, strongankled, weakankled, firmankled, broadankled, narrowankled, heavyankled, lightankled, thickankled, thinankled, wideankled, juttingankled, recedingankled, prominentankled, lanternankled, ironankled, steelankled,
# slackankled
# qualifiers state the same band too
# ("cvss slackmouthed score 7.5" -> "cvss bigwristed score 7.5",
# "cvss slackmouthed score: 9.1" -> "cvss slackankled score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigwristed score 7.5") the version number's band
# instead of the stated score's. A bare bigwristed score with no
# scale named still records none.
# The bigelbowed, smallelbowed, longelbowed, shortelbowed, squareelbowed, roundelbowed, pointedelbowed, strongelbowed, weakelbowed, firmelbowed, broadelbowed, narrowelbowed, heavyelbowed, lightelbowed, thickelbowed, thinelbowed, wideelbowed, juttingelbowed, recedingelbowed, prominentelbowed, lanternelbowed, ironelbowed, steelelbowed, slackelbowed, bigkneed, smallkneed, longkneed, shortkneed, squarekneed, roundkneed, pointedkneed, strongkneed, weakkneed, firmkneed, broadkneed, narrowkneed, heavykneed, lightkneed, thickkneed, thinkneed, widekneed, juttingkneed, recedingkneed, prominentkneed, lanternkneed, ironkneed, steelkneed,
# slackkneed
# qualifiers state the same band too
# ("cvss slackankled score 7.5" -> "cvss bigelbowed score 7.5",
# "cvss slackankled score: 9.1" -> "cvss slackkneed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigelbowed score 7.5") the version number's band
# instead of the stated score's. A bare bigelbowed score with no
# scale named still records none.
# The bighipped, smallhipped, longhipped, shorthipped, squarehipped, roundhipped, pointedhipped, stronghipped, weakhipped, firmhipped, broadhipped, narrowhipped, heavyhipped, lighthipped, thickhipped, thinhipped, widehipped, juttinghipped, recedinghipped, prominenthipped, lanternhipped, ironhipped, steelhipped, slackhipped, bigwaisted, smallwaisted, longwaisted, shortwaisted, squarewaisted, roundwaisted, pointedwaisted, strongwaisted, weakwaisted, firmwaisted, broadwaisted, narrowwaisted, heavywaisted, lightwaisted, thickwaisted, thinwaisted, widewaisted, juttingwaisted, recedingwaisted, prominentwaisted, lanternwaisted, ironwaisted, steelwaisted,
# slackwaisted
# qualifiers state the same band too
# ("cvss slackkneed score 7.5" -> "cvss bighipped score 7.5",
# "cvss slackkneed score: 9.1" -> "cvss slackwaisted score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bighipped score 7.5") the version number's band
# instead of the stated score's. A bare bighipped score with no
# scale named still records none.
# The bigfingered, smallfingered, longfingered, shortfingered, squarefingered, roundfingered, pointedfingered, strongfingered, weakfingered, firmfingered, broadfingered, narrowfingered, heavyfingered, lightfingered, thickfingered, thinfingered, widefingered, juttingfingered, recedingfingered, prominentfingered, lanternfingered, ironfingered, steelfingered, slackfingered, bigtoed, smalltoed, longtoed, shorttoed, squaretoed, roundtoed, pointedtoed, strongtoed, weaktoed, firmtoed, broadtoed, narrowtoed, heavytoed, lighttoed, thicktoed, thintoed, widetoed, juttingtoed, recedingtoed, prominenttoed, lanterntoed, irontoed, steeltoed,
# slacktoed
# qualifiers state the same band too
# ("cvss slackwaisted score 7.5" -> "cvss bigfingered score 7.5",
# "cvss slackwaisted score: 9.1" -> "cvss slacktoed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigfingered score 7.5") the version number's band
# instead of the stated score's. A bare bigfingered score with no
# scale named still records none.
# The bigthighed, smallthighed, longthighed, shortthighed, squarethighed, roundthighed, pointedthighed, strongthighed, weakthighed, firmthighed, broadthighed, narrowthighed, heavythighed, lightthighed, thickthighed, thinthighed, widethighed, juttingthighed, recedingthighed, prominentthighed, lanternthighed, ironthighed, steelthighed, slackthighed, bigcalved, smallcalved, longcalved, shortcalved, squarecalved, roundcalved, pointedcalved, strongcalved, weakcalved, firmcalved, broadcalved, narrowcalved, heavycalved, lightcalved, thickcalved, thincalved, widecalved, juttingcalved, recedingcalved, prominentcalved, lanterncalved, ironcalved, steelcalved,
# slackcalved
# qualifiers state the same band too
# ("cvss slacktoed score 7.5" -> "cvss bigthighed score 7.5",
# "cvss slacktoed score: 9.1" -> "cvss slackcalved score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigthighed score 7.5") the version number's band
# instead of the stated score's. A bare bigthighed score with no
# scale named still records none.
# The bigshinned, smallshinned, longshinned, shortshinned, squareshinned, roundshinned, pointedshinned, strongshinned, weakshinned, firmshinned, broadshinned, narrowshinned, heavyshinned, lightshinned, thickshinned, thinshinned, wideshinned, juttingshinned, recedingshinned, prominentshinned, lanternshinned, ironshinned, steelshinned, slackshinned, bigheeled, smallheeled, longheeled, shortheeled, squareheeled, roundheeled, pointedheeled, strongheeled, weakheeled, firmheeled, broadheeled, narrowheeled, heavyheeled, lightheeled, thickheeled, thinheeled, wideheeled, juttingheeled, recedingheeled, prominentheeled, lanternheeled, ironheeled, steelheeled,
# slackheeled
# qualifiers state the same band too
# ("cvss slackcalved score 7.5" -> "cvss bigshinned score 7.5",
# "cvss slackcalved score: 9.1" -> "cvss slackheeled score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigshinned score 7.5") the version number's band
# instead of the stated score's. A bare bigshinned score with no
# scale named still records none.
# The bigsoled, smallsoled, longsoled, shortsoled, squaresoled, roundsoled, pointedsoled, strongsoled, weaksoled, firmsoled, broadsoled, narrowsoled, heavysoled, lightsoled, thicksoled, thinsoled, widesoled, juttingsoled, recedingsoled, prominentsoled, lanternsoled, ironsoled, steelsoled, slacksoled, bigpalmed, smallpalmed, longpalmed, shortpalmed, squarepalmed, roundpalmed, pointedpalmed, strongpalmed, weakpalmed, firmpalmed, broadpalmed, narrowpalmed, heavypalmed, lightpalmed, thickpalmed, thinpalmed, widepalmed, juttingpalmed, recedingpalmed, prominentpalmed, lanternpalmed, ironpalmed, steelpalmed,
# slackpalmed
# qualifiers state the same band too
# ("cvss slackheeled score 7.5" -> "cvss bigsoled score 7.5",
# "cvss slackheeled score: 9.1" -> "cvss slackpalmed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigsoled score 7.5") the version number's band
# instead of the stated score's. A bare bigsoled score with no
# scale named still records none.
# The bigknuckled, smallknuckled, longknuckled, shortknuckled, squareknuckled, roundknuckled, pointedknuckled, strongknuckled, weakknuckled, firmknuckled, broadknuckled, narrowknuckled, heavyknuckled, lightknuckled, thickknuckled, thinknuckled, wideknuckled, juttingknuckled, recedingknuckled, prominentknuckled, lanternknuckled, ironknuckled, steelknuckled, slackknuckled, bigjointed, smalljointed, longjointed, shortjointed, squarejointed, roundjointed, pointedjointed, strongjointed, weakjointed, firmjointed, broadjointed, narrowjointed, heavyjointed, lightjointed, thickjointed, thinjointed, widejointed, juttingjointed, recedingjointed, prominentjointed, lanternjointed, ironjointed, steeljointed,
# slackjointed
# qualifiers state the same band too
# ("cvss slackpalmed score 7.5" -> "cvss bigknuckled score 7.5",
# "cvss slackpalmed score: 9.1" -> "cvss slackjointed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigknuckled score 7.5") the version number's band
# instead of the stated score's. A bare bigknuckled score with no
# scale named still records none.
# The bigmuscled, smallmuscled, longmuscled, shortmuscled, squaremuscled, roundmuscled, pointedmuscled, strongmuscled, weakmuscled, firmmuscled, broadmuscled, narrowmuscled, heavymuscled, lightmuscled, thickmuscled, thinmuscled, widemuscled, juttingmuscled, recedingmuscled, prominentmuscled, lanternmuscled, ironmuscled, steelmuscled, slackmuscled, bigsinewed, smallsinewed, longsinewed, shortsinewed, squaresinewed, roundsinewed, pointedsinewed, strongsinewed, weaksinewed, firmsinewed, broadsinewed, narrowsinewed, heavysinewed, lightsinewed, thicksinewed, thinsinewed, widesinewed, juttingsinewed, recedingsinewed, prominentsinewed, lanternsinewed, ironsinewed, steelsinewed,
# slacksinewed
# qualifiers state the same band too
# ("cvss slackjointed score 7.5" -> "cvss bigmuscled score 7.5",
# "cvss slackjointed score: 9.1" -> "cvss slacksinewed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigmuscled score 7.5") the version number's band
# instead of the stated score's. A bare bigmuscled score with no
# scale named still records none.
# The bigveined, smallveined, longveined, shortveined, squareveined, roundveined, pointedveined, strongveined, weakveined, firmveined, broadveined, narrowveined, heavyveined, lightveined, thickveined, thinveined, wideveined, juttingveined, recedingveined, prominentveined, lanternveined, ironveined, steelveined,
# slackveined
# qualifiers state the same band too
# ("cvss slacksinewed score 7.5" -> "cvss bigveined score 7.5",
# "cvss slacksinewed score: 9.1" -> "cvss slackveined score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigveined score 7.5") the version number's band
# instead of the stated score's. A bare bigveined score with no
# scale named still records none.
# The bigtendoned, smalltendoned, longtendoned, shorttendoned, squaretendoned, roundtendoned, pointedtendoned, strongtendoned, weaktendoned, firmtendoned, broadtendoned, narrowtendoned, heavytendoned, lighttendoned, thicktendoned, thintendoned, widetendoned, juttingtendoned, recedingtendoned, prominenttendoned, lanterntendoned, irontendoned, steeltendoned, slacktendoned, bignerved, smallnerved, longnerved, shortnerved, squarenerved, roundnerved, pointednerved, strongnerved, weaknerved, firmnerved, broadnerved, narrownerved, heavynerved, lightnerved, thicknerved, thinnerved, widenerved, juttingnerved, recedingnerved, prominentnerved, lanternnerved, ironnerved, steelnerved,
# slacknerved
# qualifiers state the same band too
# ("cvss slackveined score 7.5" -> "cvss bigtendoned score 7.5",
# "cvss slackveined score: 9.1" -> "cvss slacknerved score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigtendoned score 7.5") the version number's band
# instead of the stated score's. A bare bigtendoned score with no
# scale named still records none.
# The bigarteried, smallarteried, longarteried, shortarteried, squarearteried, roundarteried, pointedarteried, strongarteried, weakarteried, firmarteried, broadarteried, narrowarteried, heavyarteried, lightarteried, thickarteried, thinarteried, widearteried, juttingarteried, recedingarteried, prominentarteried, lanternarteried, ironarteried, steelarteried, slackarteried, bigligamented, smallligamented, longligamented, shortligamented, squareligamented, roundligamented, pointedligamented, strongligamented, weakligamented, firmligamented, broadligamented, narrowligamented, heavyligamented, lightligamented, thickligamented, thinligamented, wideligamented, juttingligamented, recedingligamented, prominentligamented, lanternligamented, ironligamented, steelligamented,
# slackligamented
# qualifiers state the same band too
# ("cvss slacknerved score 7.5" -> "cvss bigarteried score 7.5",
# "cvss slacknerved score: 9.1" -> "cvss slackligamented score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigarteried score 7.5") the version number's band
# instead of the stated score's. A bare bigarteried score with no
# scale named still records none.
# The bigcartilaged, smallcartilaged, longcartilaged, shortcartilaged, squarecartilaged, roundcartilaged, pointedcartilaged, strongcartilaged, weakcartilaged, firmcartilaged, broadcartilaged, narrowcartilaged, heavycartilaged, lightcartilaged, thickcartilaged, thincartilaged, widecartilaged, juttingcartilaged, recedingcartilaged, prominentcartilaged, lanterncartilaged, ironcartilaged, steelcartilaged, slackcartilaged, bigfleshed, smallfleshed, longfleshed, shortfleshed, squarefleshed, roundfleshed, pointedfleshed, strongfleshed, weakfleshed, firmfleshed, broadfleshed, narrowfleshed, heavyfleshed, lightfleshed, thickfleshed, thinfleshed, widefleshed, juttingfleshed, recedingfleshed, prominentfleshed, lanternfleshed, ironfleshed, steelfleshed,
# slackfleshed
# qualifiers state the same band too
# ("cvss slackfleshed score 7.5" -> "cvss bigcartilaged score 7.5",
# "cvss slackfleshed score: 9.1" -> "cvss slackfleshed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigcartilaged score 7.5") the version number's band
# instead of the stated score's. A bare bigcartilaged score with no
# scale named still records none.
# The bigribbed, smallribbed, longribbed, shortribbed, squareribbed, roundribbed, pointedribbed, strongribbed, weakribbed, firmribbed, broadribbed, narrowribbed, heavyribbed, lightribbed, thickribbed, thinribbed, wideribbed, juttingribbed, recedingribbed, prominentribbed, lanternribbed, ironribbed, steelribbed, slackribbed, bigspined, smallspined, longspined, shortspined, squarespined, roundspined, pointedspined, strongspined, weakspined, firmspined, broadspined, narrowspined, heavyspined, lightspined, thickspined, thinspined, widespined, juttingspined, recedingspined, prominentspined, lanternspined, ironspined, steelspined,
# slackspined
# qualifiers state the same band too
# ("cvss slackspined score 7.5" -> "cvss bigribbed score 7.5",
# "cvss slackspined score: 9.1" -> "cvss slackspined score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigribbed score 7.5") the version number's band
# instead of the stated score's. A bare bigribbed score with no
# scale named still records none.
# The bignailed, smallnailed, longnailed, shortnailed, squarenailed, roundnailed, pointednailed, strongnailed, weaknailed, firmnailed, broadnailed, narrownailed, heavynailed, lightnailed, thicknailed, thinnailed, widenailed, juttingnailed, recedingnailed, prominentnailed, lanternnailed, ironnailed, steelnailed, slacknailed, bigbearded, smallbearded, longbearded, shortbearded, squarebearded, roundbearded, pointedbearded, strongbearded, weakbearded, firmbearded, broadbearded, narrowbearded, heavybearded, lightbearded, thickbearded, thinbearded, widebearded, juttingbearded, recedingbearded, prominentbearded, lanternbearded, ironbearded, steelbearded,
# slackbearded
# qualifiers state the same band too
# ("cvss slackbearded score 7.5" -> "cvss bignailed score 7.5",
# "cvss slackbearded score: 9.1" -> "cvss slackbearded score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bignailed score 7.5") the version number's band
# instead of the stated score's. A bare bignailed score with no
# scale named still records none.
# The bigmoustached, smallmoustached, longmoustached, shortmoustached, squaremoustached, roundmoustached, pointedmoustached, strongmoustached, weakmoustached, firmmoustached, broadmoustached, narrowmoustached, heavymoustached, lightmoustached, thickmoustached, thinmoustached, widemoustached, juttingmoustached, recedingmoustached, prominentmoustached, lanternmoustached, ironmoustached, steelmoustached, slackmoustached, bigwhiskered, smallwhiskered, longwhiskered, shortwhiskered, squarewhiskered, roundwhiskered, pointedwhiskered, strongwhiskered, weakwhiskered, firmwhiskered, broadwhiskered, narrowwhiskered, heavywhiskered, lightwhiskered, thickwhiskered, thinwhiskered, widewhiskered, juttingwhiskered, recedingwhiskered, prominentwhiskered, lanternwhiskered, ironwhiskered, steelwhiskered,
# slackwhiskered
# qualifiers state the same band too
# ("cvss slackwhiskered score 7.5" -> "cvss bigmoustached score 7.5",
# "cvss slackwhiskered score: 9.1" -> "cvss slackwhiskered score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigmoustached score 7.5") the version number's band
# instead of the stated score's. A bare bigmoustached score with no
# scale named still records none.
# The bigsideburned, smallsideburned, longsideburned, shortsideburned, squaresideburned, roundsideburned, pointedsideburned, strongsideburned, weaksideburned, firmsideburned, broadsideburned, narrowsideburned, heavysideburned, lightsideburned, thicksideburned, thinsideburned, widesideburned, juttingsideburned, recedingsideburned, prominentsideburned, lanternsideburned, ironsideburned, steelsideburned, slacksideburned, biggoateed, smallgoateed, longgoateed, shortgoateed, squaregoateed, roundgoateed, pointedgoateed, stronggoateed, weakgoateed, firmgoateed, broadgoateed, narrowgoateed, heavygoateed, lightgoateed, thickgoateed, thingoateed, widegoateed, juttinggoateed, recedinggoateed, prominentgoateed, lanterngoateed, irongoateed, steelgoateed,
# slackgoateed
# qualifiers state the same band too
# ("cvss slackgoateed score 7.5" -> "cvss bigsideburned score 7.5",
# "cvss slackgoateed score: 9.1" -> "cvss slackgoateed score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigsideburned score 7.5") the version number's band
# instead of the stated score's. A bare bigsideburned score with no
# scale named still records none.
# The bigstubbled, smallstubbled, longstubbled, shortstubbled, squarestubbled, roundstubbled, pointedstubbled, strongstubbled, weakstubbled, firmstubbled, broadstubbled, narrowstubbled, heavystubbled, lightstubbled, thickstubbled, thinstubbled, widestubbled, juttingstubbled, recedingstubbled, prominentstubbled, lanternstubbled, ironstubbled, steelstubbled, slackstubbled, bigmustached, smallmustached, longmustached, shortmustached, squaremustached, roundmustached, pointedmustached, strongmustached, weakmustached, firmmustached, broadmustached, narrowmustached, heavymustached, lightmustached, thickmustached, thinmustached, widemustached, juttingmustached, recedingmustached, prominentmustached, lanternmustached, ironmustached, steelmustached,
# slackmustached
# qualifiers state the same band too
# ("cvss slackmustached score 7.5" -> "cvss bigstubbled score 7.5",
# "cvss slackmustached score: 9.1" -> "cvss slackmustached score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigstubbled score 7.5") the version number's band
# instead of the stated score's. A bare bigstubbled score with no
# scale named still records none.
# The bigshaven, smallshaven, longshaven, shortshaven, squareshaven, roundshaven, pointedshaven, strongshaven, weakshaven, firmshaven, broadshaven, narrowshaven, heavyshaven, lightshaven, thickshaven, thinshaven, wideshaven, juttingshaven, recedingshaven, prominentshaven, lanternshaven, ironshaven, steelshaven, slackshaven, bigbeardless, smallbeardless, longbeardless, shortbeardless, squarebeardless, roundbeardless, pointedbeardless, strongbeardless, weakbeardless, firmbeardless, broadbeardless, narrowbeardless, heavybeardless, lightbeardless, thickbeardless, thinbeardless, widebeardless, juttingbeardless, recedingbeardless, prominentbeardless, lanternbeardless, ironbeardless, steelbeardless,
# slackbeardless
# qualifiers state the same band too
# ("cvss slackbeardless score 7.5" -> "cvss bigshaven score 7.5",
# "cvss slackbeardless score: 9.1" -> "cvss slackbeardless score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigshaven score 7.5") the version number's band
# instead of the stated score's. A bare bigshaven score with no
# scale named still records none.
# The bigclean-shaven, smallclean-shaven, longclean-shaven, shortclean-shaven, squareclean-shaven, roundclean-shaven, pointedclean-shaven, strongclean-shaven, weakclean-shaven, firmclean-shaven, broadclean-shaven, narrowclean-shaven, heavyclean-shaven, lightclean-shaven, thickclean-shaven, thinclean-shaven, wideclean-shaven, juttingclean-shaven, recedingclean-shaven, prominentclean-shaven, lanternclean-shaven, ironclean-shaven, steelclean-shaven, slackclean-shaven, bigstacheless, smallstacheless, longstacheless, shortstacheless, squarestacheless, roundstacheless, pointedstacheless, strongstacheless, weakstacheless, firmstacheless, broadstacheless, narrowstacheless, heavystacheless, lightstacheless, thickstacheless, thinstacheless, widestacheless, juttingstacheless, recedingstacheless, prominentstacheless, lanternstacheless, ironstacheless, steelstacheless,
# slackstacheless
# qualifiers state the same band too
# ("cvss slackstacheless score 7.5" -> "cvss bigclean-shaven score 7.5",
# "cvss slackstacheless score: 9.1" -> "cvss slackstacheless score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigclean-shaven score 7.5") the version number's band
# instead of the stated score's. A bare bigclean-shaven score with no
# scale named still records none.
# The bigwhiskerless, smallwhiskerless, longwhiskerless, shortwhiskerless, squarewhiskerless, roundwhiskerless, pointedwhiskerless, strongwhiskerless, weakwhiskerless, firmwhiskerless, broadwhiskerless, narrowwhiskerless, heavywhiskerless, lightwhiskerless, thickwhiskerless, thinwhiskerless, widewhiskerless, juttingwhiskerless, recedingwhiskerless, prominentwhiskerless, lanternwhiskerless, ironwhiskerless, steelwhiskerless, slackwhiskerless, bigmustacheless, smallmustacheless, longmustacheless, shortmustacheless, squaremustacheless, roundmustacheless, pointedmustacheless, strongmustacheless, weakmustacheless, firmmustacheless, broadmustacheless, narrowmustacheless, heavymustacheless, lightmustacheless, thickmustacheless, thinmustacheless, widemustacheless, juttingmustacheless, recedingmustacheless, prominentmustacheless, lanternmustacheless, ironmustacheless, steelmustacheless,
# slackmustacheless
# qualifiers state the same band too
# ("cvss slackmustacheless score 7.5" -> "cvss bigwhiskerless score 7.5",
# "cvss slackmustacheless score: 9.1" -> "cvss slackmustacheless score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigwhiskerless score 7.5") the version number's band
# instead of the stated score's. A bare bigwhiskerless score with no
# scale named still records none.
# The bigsmooth-cheeked, smallsmooth-cheeked, longsmooth-cheeked, shortsmooth-cheeked, squaresmooth-cheeked, roundsmooth-cheeked, pointedsmooth-cheeked, strongsmooth-cheeked, weaksmooth-cheeked, firmsmooth-cheeked, broadsmooth-cheeked, narrowsmooth-cheeked, heavysmooth-cheeked, lightsmooth-cheeked, thicksmooth-cheeked, thinsmooth-cheeked, widesmooth-cheeked, juttingsmooth-cheeked, recedingsmooth-cheeked, prominentsmooth-cheeked, lanternsmooth-cheeked, ironsmooth-cheeked, steelsmooth-cheeked, slacksmooth-cheeked, bigbare-cheeked, smallbare-cheeked, longbare-cheeked, shortbare-cheeked, squarebare-cheeked, roundbare-cheeked, pointedbare-cheeked, strongbare-cheeked, weakbare-cheeked, firmbare-cheeked, broadbare-cheeked, narrowbare-cheeked, heavybare-cheeked, lightbare-cheeked, thickbare-cheeked, thinbare-cheeked, widebare-cheeked, juttingbare-cheeked, recedingbare-cheeked, prominentbare-cheeked, lanternbare-cheeked, ironbare-cheeked, steelbare-cheeked,
# slackbare-cheeked
# qualifiers state the same band too
# ("cvss slackbare-cheeked score 7.5" -> "cvss bigsmooth-cheeked score 7.5",
# "cvss slackbare-cheeked score: 9.1" -> "cvss slackbare-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigsmooth-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigsmooth-cheeked score with no
# scale named still records none.
# The bigrosy-cheeked, smallrosy-cheeked, longrosy-cheeked, shortrosy-cheeked, squarerosy-cheeked, roundrosy-cheeked, pointedrosy-cheeked, strongrosy-cheeked, weakrosy-cheeked, firmrosy-cheeked, broadrosy-cheeked, narrowrosy-cheeked, heavyrosy-cheeked, lightrosy-cheeked, thickrosy-cheeked, thinrosy-cheeked, widerosy-cheeked, juttingrosy-cheeked, recedingrosy-cheeked, prominentrosy-cheeked, lanternrosy-cheeked, ironrosy-cheeked, steelrosy-cheeked, slackrosy-cheeked, bigpale-cheeked, smallpale-cheeked, longpale-cheeked, shortpale-cheeked, squarepale-cheeked, roundpale-cheeked, pointedpale-cheeked, strongpale-cheeked, weakpale-cheeked, firmpale-cheeked, broadpale-cheeked, narrowpale-cheeked, heavypale-cheeked, lightpale-cheeked, thickpale-cheeked, thinpale-cheeked, widepale-cheeked, juttingpale-cheeked, recedingpale-cheeked, prominentpale-cheeked, lanternpale-cheeked, ironpale-cheeked, steelpale-cheeked,
# slackpale-cheeked
# qualifiers state the same band too
# ("cvss slackpale-cheeked score 7.5" -> "cvss bigrosy-cheeked score 7.5",
# "cvss slackpale-cheeked score: 9.1" -> "cvss slackpale-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigrosy-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigrosy-cheeked score with no
# scale named still records none.
# The bigflushed-cheeked, smallflushed-cheeked, longflushed-cheeked, shortflushed-cheeked, squareflushed-cheeked, roundflushed-cheeked, pointedflushed-cheeked, strongflushed-cheeked, weakflushed-cheeked, firmflushed-cheeked, broadflushed-cheeked, narrowflushed-cheeked, heavyflushed-cheeked, lightflushed-cheeked, thickflushed-cheeked, thinflushed-cheeked, wideflushed-cheeked, juttingflushed-cheeked, recedingflushed-cheeked, prominentflushed-cheeked, lanternflushed-cheeked, ironflushed-cheeked, steelflushed-cheeked, slackflushed-cheeked, bigsallow-cheeked, smallsallow-cheeked, longsallow-cheeked, shortsallow-cheeked, squaresallow-cheeked, roundsallow-cheeked, pointedsallow-cheeked, strongsallow-cheeked, weaksallow-cheeked, firmsallow-cheeked, broadsallow-cheeked, narrowsallow-cheeked, heavysallow-cheeked, lightsallow-cheeked, thicksallow-cheeked, thinsallow-cheeked, widesallow-cheeked, juttingsallow-cheeked, recedingsallow-cheeked, prominentsallow-cheeked, lanternsallow-cheeked, ironsallow-cheeked, steelsallow-cheeked,
# slacksallow-cheeked
# qualifiers state the same band too
# ("cvss slacksallow-cheeked score 7.5" -> "cvss bigflushed-cheeked score 7.5",
# "cvss slacksallow-cheeked score: 9.1" -> "cvss slacksallow-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigflushed-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigflushed-cheeked score with no
# scale named still records none.
# The bigsunken-cheeked, smallsunken-cheeked, longsunken-cheeked, shortsunken-cheeked, squaresunken-cheeked, roundsunken-cheeked, pointedsunken-cheeked, strongsunken-cheeked, weaksunken-cheeked, firmsunken-cheeked, broadsunken-cheeked, narrowsunken-cheeked, heavysunken-cheeked, lightsunken-cheeked, thicksunken-cheeked, thinsunken-cheeked, widesunken-cheeked, juttingsunken-cheeked, recedingsunken-cheeked, prominentsunken-cheeked, lanternsunken-cheeked, ironsunken-cheeked, steelsunken-cheeked, slacksunken-cheeked, bighollow-cheeked, smallhollow-cheeked, longhollow-cheeked, shorthollow-cheeked, squarehollow-cheeked, roundhollow-cheeked, pointedhollow-cheeked, stronghollow-cheeked, weakhollow-cheeked, firmhollow-cheeked, broadhollow-cheeked, narrowhollow-cheeked, heavyhollow-cheeked, lighthollow-cheeked, thickhollow-cheeked, thinhollow-cheeked, widehollow-cheeked, juttinghollow-cheeked, recedinghollow-cheeked, prominenthollow-cheeked, lanternhollow-cheeked, ironhollow-cheeked, steelhollow-cheeked,
# slackhollow-cheeked
# qualifiers state the same band too
# ("cvss slackhollow-cheeked score 7.5" -> "cvss bigsunken-cheeked score 7.5",
# "cvss slackhollow-cheeked score: 9.1" -> "cvss slackhollow-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigsunken-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigsunken-cheeked score with no
# scale named still records none.
# The bigfull-cheeked, smallfull-cheeked, longfull-cheeked, shortfull-cheeked, squarefull-cheeked, roundfull-cheeked, pointedfull-cheeked, strongfull-cheeked, weakfull-cheeked, firmfull-cheeked, broadfull-cheeked, narrowfull-cheeked, heavyfull-cheeked, lightfull-cheeked, thickfull-cheeked, thinfull-cheeked, widefull-cheeked, juttingfull-cheeked, recedingfull-cheeked, prominentfull-cheeked, lanternfull-cheeked, ironfull-cheeked, steelfull-cheeked, slackfull-cheeked, bigthin-cheeked, smallthin-cheeked, longthin-cheeked, shortthin-cheeked, squarethin-cheeked, roundthin-cheeked, pointedthin-cheeked, strongthin-cheeked, weakthin-cheeked, firmthin-cheeked, broadthin-cheeked, narrowthin-cheeked, heavythin-cheeked, lightthin-cheeked, thickthin-cheeked, thinthin-cheeked, widethin-cheeked, juttingthin-cheeked, recedingthin-cheeked, prominentthin-cheeked, lanternthin-cheeked, ironthin-cheeked, steelthin-cheeked,
# slackthin-cheeked
# qualifiers state the same band too
# ("cvss slackthin-cheeked score 7.5" -> "cvss bigfull-cheeked score 7.5",
# "cvss slackthin-cheeked score: 9.1" -> "cvss slackthin-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigfull-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigfull-cheeked score with no
# scale named still records none.
# The bigchubby-cheeked, smallchubby-cheeked, longchubby-cheeked, shortchubby-cheeked, squarechubby-cheeked, roundchubby-cheeked, pointedchubby-cheeked, strongchubby-cheeked, weakchubby-cheeked, firmchubby-cheeked, broadchubby-cheeked, narrowchubby-cheeked, heavychubby-cheeked, lightchubby-cheeked, thickchubby-cheeked, thinchubby-cheeked, widechubby-cheeked, juttingchubby-cheeked, recedingchubby-cheeked, prominentchubby-cheeked, lanternchubby-cheeked, ironchubby-cheeked, steelchubby-cheeked, slackchubby-cheeked, biggaunt-cheeked, smallgaunt-cheeked, longgaunt-cheeked, shortgaunt-cheeked, squaregaunt-cheeked, roundgaunt-cheeked, pointedgaunt-cheeked, stronggaunt-cheeked, weakgaunt-cheeked, firmgaunt-cheeked, broadgaunt-cheeked, narrowgaunt-cheeked, heavygaunt-cheeked, lightgaunt-cheeked, thickgaunt-cheeked, thingaunt-cheeked, widegaunt-cheeked, juttinggaunt-cheeked, recedinggaunt-cheeked, prominentgaunt-cheeked, lanterngaunt-cheeked, irongaunt-cheeked, steelgaunt-cheeked,
# slackgaunt-cheeked
# qualifiers state the same band too
# ("cvss slackgaunt-cheeked score 7.5" -> "cvss bigchubby-cheeked score 7.5",
# "cvss slackgaunt-cheeked score: 9.1" -> "cvss slackgaunt-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigchubby-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigchubby-cheeked score with no
# scale named still records none.
# The bigplump-cheeked, smallplump-cheeked, longplump-cheeked, shortplump-cheeked, squareplump-cheeked, roundplump-cheeked, pointedplump-cheeked, strongplump-cheeked, weakplump-cheeked, firmplump-cheeked, broadplump-cheeked, narrowplump-cheeked, heavyplump-cheeked, lightplump-cheeked, thickplump-cheeked, thinplump-cheeked, wideplump-cheeked, juttingplump-cheeked, recedingplump-cheeked, prominentplump-cheeked, lanternplump-cheeked, ironplump-cheeked, steelplump-cheeked, slackplump-cheeked, biglean-cheeked, smalllean-cheeked, longlean-cheeked, shortlean-cheeked, squarelean-cheeked, roundlean-cheeked, pointedlean-cheeked, stronglean-cheeked, weaklean-cheeked, firmlean-cheeked, broadlean-cheeked, narrowlean-cheeked, heavylean-cheeked, lightlean-cheeked, thicklean-cheeked, thinlean-cheeked, widelean-cheeked, juttinglean-cheeked, recedinglean-cheeked, prominentlean-cheeked, lanternlean-cheeked, ironlean-cheeked, steellean-cheeked,
# slacklean-cheeked
# qualifiers state the same band too
# ("cvss slacklean-cheeked score 7.5" -> "cvss bigplump-cheeked score 7.5",
# "cvss slacklean-cheeked score: 9.1" -> "cvss slacklean-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigplump-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigplump-cheeked score with no
# scale named still records none.
# The bigfat-cheeked, smallfat-cheeked, longfat-cheeked, shortfat-cheeked, squarefat-cheeked, roundfat-cheeked, pointedfat-cheeked, strongfat-cheeked, weakfat-cheeked, firmfat-cheeked, broadfat-cheeked, narrowfat-cheeked, heavyfat-cheeked, lightfat-cheeked, thickfat-cheeked, thinfat-cheeked, widefat-cheeked, juttingfat-cheeked, recedingfat-cheeked, prominentfat-cheeked, lanternfat-cheeked, ironfat-cheeked, steelfat-cheeked, slackfat-cheeked, bigskinny-cheeked, smallskinny-cheeked, longskinny-cheeked, shortskinny-cheeked, squareskinny-cheeked, roundskinny-cheeked, pointedskinny-cheeked, strongskinny-cheeked, weakskinny-cheeked, firmskinny-cheeked, broadskinny-cheeked, narrowskinny-cheeked, heavyskinny-cheeked, lightskinny-cheeked, thickskinny-cheeked, thinskinny-cheeked, wideskinny-cheeked, juttingskinny-cheeked, recedingskinny-cheeked, prominentskinny-cheeked, lanternskinny-cheeked, ironskinny-cheeked, steelskinny-cheeked,
# slackskinny-cheeked
# qualifiers state the same band too
# ("cvss slackskinny-cheeked score 7.5" -> "cvss bigfat-cheeked score 7.5",
# "cvss slackskinny-cheeked score: 9.1" -> "cvss slackskinny-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigfat-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigfat-cheeked score with no
# scale named still records none.
# The bigbony-cheeked, smallbony-cheeked, longbony-cheeked, shortbony-cheeked, squarebony-cheeked, roundbony-cheeked, pointedbony-cheeked, strongbony-cheeked, weakbony-cheeked, firmbony-cheeked, broadbony-cheeked, narrowbony-cheeked, heavybony-cheeked, lightbony-cheeked, thickbony-cheeked, thinbony-cheeked, widebony-cheeked, juttingbony-cheeked, recedingbony-cheeked, prominentbony-cheeked, lanternbony-cheeked, ironbony-cheeked, steelbony-cheeked, slackbony-cheeked, bigfleshy-cheeked, smallfleshy-cheeked, longfleshy-cheeked, shortfleshy-cheeked, squarefleshy-cheeked, roundfleshy-cheeked, pointedfleshy-cheeked, strongfleshy-cheeked, weakfleshy-cheeked, firmfleshy-cheeked, broadfleshy-cheeked, narrowfleshy-cheeked, heavyfleshy-cheeked, lightfleshy-cheeked, thickfleshy-cheeked, thinfleshy-cheeked, widefleshy-cheeked, juttingfleshy-cheeked, recedingfleshy-cheeked, prominentfleshy-cheeked, lanternfleshy-cheeked, ironfleshy-cheeked, steelfleshy-cheeked,
# slackfleshy-cheeked
# qualifiers state the same band too
# ("cvss slackfleshy-cheeked score 7.5" -> "cvss bigbony-cheeked score 7.5",
# "cvss slackfleshy-cheeked score: 9.1" -> "cvss slackfleshy-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigbony-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigbony-cheeked score with no
# scale named still records none.
# The bigpudgy-cheeked, smallpudgy-cheeked, longpudgy-cheeked, shortpudgy-cheeked, squarepudgy-cheeked, roundpudgy-cheeked, pointedpudgy-cheeked, strongpudgy-cheeked, weakpudgy-cheeked, firmpudgy-cheeked, broadpudgy-cheeked, narrowpudgy-cheeked, heavypudgy-cheeked, lightpudgy-cheeked, thickpudgy-cheeked, thinpudgy-cheeked, widepudgy-cheeked, juttingpudgy-cheeked, recedingpudgy-cheeked, prominentpudgy-cheeked, lanternpudgy-cheeked, ironpudgy-cheeked, steelpudgy-cheeked, slackpudgy-cheeked, bigskeletal-cheeked, smallskeletal-cheeked, longskeletal-cheeked, shortskeletal-cheeked, squareskeletal-cheeked, roundskeletal-cheeked, pointedskeletal-cheeked, strongskeletal-cheeked, weakskeletal-cheeked, firmskeletal-cheeked, broadskeletal-cheeked, narrowskeletal-cheeked, heavyskeletal-cheeked, lightskeletal-cheeked, thickskeletal-cheeked, thinskeletal-cheeked, wideskeletal-cheeked, juttingskeletal-cheeked, recedingskeletal-cheeked, prominentskeletal-cheeked, lanternskeletal-cheeked, ironskeletal-cheeked, steelskeletal-cheeked,
# slackskeletal-cheeked
# qualifiers state the same band too
# ("cvss slackskeletal-cheeked score 7.5" -> "cvss bigpudgy-cheeked score 7.5",
# "cvss slackskeletal-cheeked score: 9.1" -> "cvss slackskeletal-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigpudgy-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigpudgy-cheeked score with no
# scale named still records none.
# The bigdimpled-cheeked, smalldimpled-cheeked, longdimpled-cheeked, shortdimpled-cheeked, squaredimpled-cheeked, rounddimpled-cheeked, pointeddimpled-cheeked, strongdimpled-cheeked, weakdimpled-cheeked, firmdimpled-cheeked, broaddimpled-cheeked, narrowdimpled-cheeked, heavydimpled-cheeked, lightdimpled-cheeked, thickdimpled-cheeked, thindimpled-cheeked, widedimpled-cheeked, juttingdimpled-cheeked, recedingdimpled-cheeked, prominentdimpled-cheeked, lanterndimpled-cheeked, irondimpled-cheeked, steeldimpled-cheeked, slackdimpled-cheeked, bigfreckled-cheeked, smallfreckled-cheeked, longfreckled-cheeked, shortfreckled-cheeked, squarefreckled-cheeked, roundfreckled-cheeked, pointedfreckled-cheeked, strongfreckled-cheeked, weakfreckled-cheeked, firmfreckled-cheeked, broadfreckled-cheeked, narrowfreckled-cheeked, heavyfreckled-cheeked, lightfreckled-cheeked, thickfreckled-cheeked, thinfreckled-cheeked, widefreckled-cheeked, juttingfreckled-cheeked, recedingfreckled-cheeked, prominentfreckled-cheeked, lanternfreckled-cheeked, ironfreckled-cheeked, steelfreckled-cheeked,
# slackfreckled-cheeked
# qualifiers state the same band too
# ("cvss slackfreckled-cheeked score 7.5" -> "cvss bigdimpled-cheeked score 7.5",
# "cvss slackfreckled-cheeked score: 9.1" -> "cvss slackfreckled-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigdimpled-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigdimpled-cheeked score with no
# scale named still records none.
# The bigwrinkled-cheeked, smallwrinkled-cheeked, longwrinkled-cheeked, shortwrinkled-cheeked, squarewrinkled-cheeked, roundwrinkled-cheeked, pointedwrinkled-cheeked, strongwrinkled-cheeked, weakwrinkled-cheeked, firmwrinkled-cheeked, broadwrinkled-cheeked, narrowwrinkled-cheeked, heavywrinkled-cheeked, lightwrinkled-cheeked, thickwrinkled-cheeked, thinwrinkled-cheeked, widewrinkled-cheeked, juttingwrinkled-cheeked, recedingwrinkled-cheeked, prominentwrinkled-cheeked, lanternwrinkled-cheeked, ironwrinkled-cheeked, steelwrinkled-cheeked, slackwrinkled-cheeked, bigscarred-cheeked, smallscarred-cheeked, longscarred-cheeked, shortscarred-cheeked, squarescarred-cheeked, roundscarred-cheeked, pointedscarred-cheeked, strongscarred-cheeked, weakscarred-cheeked, firmscarred-cheeked, broadscarred-cheeked, narrowscarred-cheeked, heavyscarred-cheeked, lightscarred-cheeked, thickscarred-cheeked, thinscarred-cheeked, widescarred-cheeked, juttingscarred-cheeked, recedingscarred-cheeked, prominentscarred-cheeked, lanternscarred-cheeked, ironscarred-cheeked, steelscarred-cheeked,
# slackscarred-cheeked
# qualifiers state the same band too
# ("cvss slackscarred-cheeked score 7.5" -> "cvss bigwrinkled-cheeked score 7.5",
# "cvss slackscarred-cheeked score: 9.1" -> "cvss slackscarred-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigwrinkled-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigwrinkled-cheeked score with no
# scale named still records none.
# The bigpimpled-cheeked, smallpimpled-cheeked, longpimpled-cheeked, shortpimpled-cheeked, squarepimpled-cheeked, roundpimpled-cheeked, pointedpimpled-cheeked, strongpimpled-cheeked, weakpimpled-cheeked, firmpimpled-cheeked, broadpimpled-cheeked, narrowpimpled-cheeked, heavypimpled-cheeked, lightpimpled-cheeked, thickpimpled-cheeked, thinpimpled-cheeked, widepimpled-cheeked, juttingpimpled-cheeked, recedingpimpled-cheeked, prominentpimpled-cheeked, lanternpimpled-cheeked, ironpimpled-cheeked, steelpimpled-cheeked, slackpimpled-cheeked, bigspotted-cheeked, smallspotted-cheeked, longspotted-cheeked, shortspotted-cheeked, squarespotted-cheeked, roundspotted-cheeked, pointedspotted-cheeked, strongspotted-cheeked, weakspotted-cheeked, firmspotted-cheeked, broadspotted-cheeked, narrowspotted-cheeked, heavyspotted-cheeked, lightspotted-cheeked, thickspotted-cheeked, thinspotted-cheeked, widespotted-cheeked, juttingspotted-cheeked, recedingspotted-cheeked, prominentspotted-cheeked, lanternspotted-cheeked, ironspotted-cheeked, steelspotted-cheeked,
# slackspotted-cheeked
# qualifiers state the same band too
# ("cvss slackspotted-cheeked score 7.5" -> "cvss bigpimpled-cheeked score 7.5",
# "cvss slackspotted-cheeked score: 9.1" -> "cvss slackspotted-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigpimpled-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigpimpled-cheeked score with no
# scale named still records none.
# The bigblotched-cheeked, smallblotched-cheeked, longblotched-cheeked, shortblotched-cheeked, squareblotched-cheeked, roundblotched-cheeked, pointedblotched-cheeked, strongblotched-cheeked, weakblotched-cheeked, firmblotched-cheeked, broadblotched-cheeked, narrowblotched-cheeked, heavyblotched-cheeked, lightblotched-cheeked, thickblotched-cheeked, thinblotched-cheeked, wideblotched-cheeked, juttingblotched-cheeked, recedingblotched-cheeked, prominentblotched-cheeked, lanternblotched-cheeked, ironblotched-cheeked, steelblotched-cheeked, slackblotched-cheeked, bigsunburnt-cheeked, smallsunburnt-cheeked, longsunburnt-cheeked, shortsunburnt-cheeked, squaresunburnt-cheeked, roundsunburnt-cheeked, pointedsunburnt-cheeked, strongsunburnt-cheeked, weaksunburnt-cheeked, firmsunburnt-cheeked, broadsunburnt-cheeked, narrowsunburnt-cheeked, heavysunburnt-cheeked, lightsunburnt-cheeked, thicksunburnt-cheeked, thinsunburnt-cheeked, widesunburnt-cheeked, juttingsunburnt-cheeked, recedingsunburnt-cheeked, prominentsunburnt-cheeked, lanternsunburnt-cheeked, ironsunburnt-cheeked, steelsunburnt-cheeked,
# slacksunburnt-cheeked
# qualifiers state the same band too
# ("cvss slacksunburnt-cheeked score 7.5" -> "cvss bigblotched-cheeked score 7.5",
# "cvss slacksunburnt-cheeked score: 9.1" -> "cvss slacksunburnt-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigblotched-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigblotched-cheeked score with no
# scale named still records none.
# The bigweathered-cheeked, smallweathered-cheeked, longweathered-cheeked, shortweathered-cheeked, squareweathered-cheeked, roundweathered-cheeked, pointedweathered-cheeked, strongweathered-cheeked, weakweathered-cheeked, firmweathered-cheeked, broadweathered-cheeked, narrowweathered-cheeked, heavyweathered-cheeked, lightweathered-cheeked, thickweathered-cheeked, thinweathered-cheeked, wideweathered-cheeked, juttingweathered-cheeked, recedingweathered-cheeked, prominentweathered-cheeked, lanternweathered-cheeked, ironweathered-cheeked, steelweathered-cheeked, slackweathered-cheeked, bigtanned-cheeked, smalltanned-cheeked, longtanned-cheeked, shorttanned-cheeked, squaretanned-cheeked, roundtanned-cheeked, pointedtanned-cheeked, strongtanned-cheeked, weaktanned-cheeked, firmtanned-cheeked, broadtanned-cheeked, narrowtanned-cheeked, heavytanned-cheeked, lighttanned-cheeked, thicktanned-cheeked, thintanned-cheeked, widetanned-cheeked, juttingtanned-cheeked, recedingtanned-cheeked, prominenttanned-cheeked, lanterntanned-cheeked, irontanned-cheeked, steeltanned-cheeked,
# slacktanned-cheeked
# qualifiers state the same band too
# ("cvss slacktanned-cheeked score 7.5" -> "cvss bigweathered-cheeked score 7.5",
# "cvss slacktanned-cheeked score: 9.1" -> "cvss slacktanned-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigweathered-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigweathered-cheeked score with no
# scale named still records none.
# The bigchapped-cheeked, smallchapped-cheeked, longchapped-cheeked, shortchapped-cheeked, squarechapped-cheeked, roundchapped-cheeked, pointedchapped-cheeked, strongchapped-cheeked, weakchapped-cheeked, firmchapped-cheeked, broadchapped-cheeked, narrowchapped-cheeked, heavychapped-cheeked, lightchapped-cheeked, thickchapped-cheeked, thinchapped-cheeked, widechapped-cheeked, juttingchapped-cheeked, recedingchapped-cheeked, prominentchapped-cheeked, lanternchapped-cheeked, ironchapped-cheeked, steelchapped-cheeked, slackchapped-cheeked, bigstubbled-cheeked, smallstubbled-cheeked, longstubbled-cheeked, shortstubbled-cheeked, squarestubbled-cheeked, roundstubbled-cheeked, pointedstubbled-cheeked, strongstubbled-cheeked, weakstubbled-cheeked, firmstubbled-cheeked, broadstubbled-cheeked, narrowstubbled-cheeked, heavystubbled-cheeked, lightstubbled-cheeked, thickstubbled-cheeked, thinstubbled-cheeked, widestubbled-cheeked, juttingstubbled-cheeked, recedingstubbled-cheeked, prominentstubbled-cheeked, lanternstubbled-cheeked, ironstubbled-cheeked, steelstubbled-cheeked,
# slackstubbled-cheeked
# qualifiers state the same band too
# ("cvss slackstubbled-cheeked score 7.5" -> "cvss bigchapped-cheeked score 7.5",
# "cvss slackstubbled-cheeked score: 9.1" -> "cvss slackstubbled-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigchapped-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigchapped-cheeked score with no
# scale named still records none.
# The bigbearded-cheeked, smallbearded-cheeked, longbearded-cheeked, shortbearded-cheeked, squarebearded-cheeked, roundbearded-cheeked, pointedbearded-cheeked, strongbearded-cheeked, weakbearded-cheeked, firmbearded-cheeked, broadbearded-cheeked, narrowbearded-cheeked, heavybearded-cheeked, lightbearded-cheeked, thickbearded-cheeked, thinbearded-cheeked, widebearded-cheeked, juttingbearded-cheeked, recedingbearded-cheeked, prominentbearded-cheeked, lanternbearded-cheeked, ironbearded-cheeked, steelbearded-cheeked, slackbearded-cheeked, bigmustached-cheeked, smallmustached-cheeked, longmustached-cheeked, shortmustached-cheeked, squaremustached-cheeked, roundmustached-cheeked, pointedmustached-cheeked, strongmustached-cheeked, weakmustached-cheeked, firmmustached-cheeked, broadmustached-cheeked, narrowmustached-cheeked, heavymustached-cheeked, lightmustached-cheeked, thickmustached-cheeked, thinmustached-cheeked, widemustached-cheeked, juttingmustached-cheeked, recedingmustached-cheeked, prominentmustached-cheeked, lanternmustached-cheeked, ironmustached-cheeked, steelmustached-cheeked,
# slackmustached-cheeked
# qualifiers state the same band too
# ("cvss slackmustached-cheeked score 7.5" -> "cvss bigbearded-cheeked score 7.5",
# "cvss slackmustached-cheeked score: 9.1" -> "cvss slackmustached-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigbearded-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigbearded-cheeked score with no
# scale named still records none.
# The bigwhiskered-cheeked, smallwhiskered-cheeked, longwhiskered-cheeked, shortwhiskered-cheeked, squarewhiskered-cheeked, roundwhiskered-cheeked, pointedwhiskered-cheeked, strongwhiskered-cheeked, weakwhiskered-cheeked, firmwhiskered-cheeked, broadwhiskered-cheeked, narrowwhiskered-cheeked, heavywhiskered-cheeked, lightwhiskered-cheeked, thickwhiskered-cheeked, thinwhiskered-cheeked, widewhiskered-cheeked, juttingwhiskered-cheeked, recedingwhiskered-cheeked, prominentwhiskered-cheeked, lanternwhiskered-cheeked, ironwhiskered-cheeked, steelwhiskered-cheeked, slackwhiskered-cheeked, bigunshaven-cheeked, smallunshaven-cheeked, longunshaven-cheeked, shortunshaven-cheeked, squareunshaven-cheeked, roundunshaven-cheeked, pointedunshaven-cheeked, strongunshaven-cheeked, weakunshaven-cheeked, firmunshaven-cheeked, broadunshaven-cheeked, narrowunshaven-cheeked, heavyunshaven-cheeked, lightunshaven-cheeked, thickunshaven-cheeked, thinunshaven-cheeked, wideunshaven-cheeked, juttingunshaven-cheeked, recedingunshaven-cheeked, prominentunshaven-cheeked, lanternunshaven-cheeked, ironunshaven-cheeked, steelunshaven-cheeked,
# slackunshaven-cheeked
# qualifiers state the same band too
# ("cvss slackunshaven-cheeked score 7.5" -> "cvss bigwhiskered-cheeked score 7.5",
# "cvss slackunshaven-cheeked score: 9.1" -> "cvss slackunshaven-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigwhiskered-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigwhiskered-cheeked score with no
# scale named still records none.
# The bigshaven-cheeked, smallshaven-cheeked, longshaven-cheeked, shortshaven-cheeked, squareshaven-cheeked, roundshaven-cheeked, pointedshaven-cheeked, strongshaven-cheeked, weakshaven-cheeked, firmshaven-cheeked, broadshaven-cheeked, narrowshaven-cheeked, heavyshaven-cheeked, lightshaven-cheeked, thickshaven-cheeked, thinshaven-cheeked, wideshaven-cheeked, juttingshaven-cheeked, recedingshaven-cheeked, prominentshaven-cheeked, lanternshaven-cheeked, ironshaven-cheeked, steelshaven-cheeked, slackshaven-cheeked, bighairy-cheeked, smallhairy-cheeked, longhairy-cheeked, shorthairy-cheeked, squarehairy-cheeked, roundhairy-cheeked, pointedhairy-cheeked, stronghairy-cheeked, weakhairy-cheeked, firmhairy-cheeked, broadhairy-cheeked, narrowhairy-cheeked, heavyhairy-cheeked, lighthairy-cheeked, thickhairy-cheeked, thinhairy-cheeked, widehairy-cheeked, juttinghairy-cheeked, recedinghairy-cheeked, prominenthairy-cheeked, lanternhairy-cheeked, ironhairy-cheeked, steelhairy-cheeked,
# slackhairy-cheeked
# qualifiers state the same band too
# ("cvss slackhairy-cheeked score 7.5" -> "cvss bigshaven-cheeked score 7.5",
# "cvss slackhairy-cheeked score: 9.1" -> "cvss slackhairy-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigshaven-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigshaven-cheeked score with no
# scale named still records none.
# The bigbristled-cheeked, smallbristled-cheeked, longbristled-cheeked, shortbristled-cheeked, squarebristled-cheeked, roundbristled-cheeked, pointedbristled-cheeked, strongbristled-cheeked, weakbristled-cheeked, firmbristled-cheeked, broadbristled-cheeked, narrowbristled-cheeked, heavybristled-cheeked, lightbristled-cheeked, thickbristled-cheeked, thinbristled-cheeked, widebristled-cheeked, juttingbristled-cheeked, recedingbristled-cheeked, prominentbristled-cheeked, lanternbristled-cheeked, ironbristled-cheeked, steelbristled-cheeked, slackbristled-cheeked, bigbristly-cheeked, smallbristly-cheeked, longbristly-cheeked, shortbristly-cheeked, squarebristly-cheeked, roundbristly-cheeked, pointedbristly-cheeked, strongbristly-cheeked, weakbristly-cheeked, firmbristly-cheeked, broadbristly-cheeked, narrowbristly-cheeked, heavybristly-cheeked, lightbristly-cheeked, thickbristly-cheeked, thinbristly-cheeked, widebristly-cheeked, juttingbristly-cheeked, recedingbristly-cheeked, prominentbristly-cheeked, lanternbristly-cheeked, ironbristly-cheeked, steelbristly-cheeked,
# slackbristly-cheeked
# qualifiers state the same band too
# ("cvss slackbristly-cheeked score 7.5" -> "cvss bigbristled-cheeked score 7.5",
# "cvss slackbristly-cheeked score: 9.1" -> "cvss slackbristly-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigbristled-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigbristled-cheeked score with no
# scale named still records none.
# The bigwhiskery-cheeked, smallwhiskery-cheeked, longwhiskery-cheeked, shortwhiskery-cheeked, squarewhiskery-cheeked, roundwhiskery-cheeked, pointedwhiskery-cheeked, strongwhiskery-cheeked, weakwhiskery-cheeked, firmwhiskery-cheeked, broadwhiskery-cheeked, narrowwhiskery-cheeked, heavywhiskery-cheeked, lightwhiskery-cheeked, thickwhiskery-cheeked, thinwhiskery-cheeked, widewhiskery-cheeked, juttingwhiskery-cheeked, recedingwhiskery-cheeked, prominentwhiskery-cheeked, lanternwhiskery-cheeked, ironwhiskery-cheeked, steelwhiskery-cheeked, slackwhiskery-cheeked, bigbeardless-cheeked, smallbeardless-cheeked, longbeardless-cheeked, shortbeardless-cheeked, squarebeardless-cheeked, roundbeardless-cheeked, pointedbeardless-cheeked, strongbeardless-cheeked, weakbeardless-cheeked, firmbeardless-cheeked, broadbeardless-cheeked, narrowbeardless-cheeked, heavybeardless-cheeked, lightbeardless-cheeked, thickbeardless-cheeked, thinbeardless-cheeked, widebeardless-cheeked, juttingbeardless-cheeked, recedingbeardless-cheeked, prominentbeardless-cheeked, lanternbeardless-cheeked, ironbeardless-cheeked, steelbeardless-cheeked,
# slackbeardless-cheeked
# qualifiers state the same band too
# ("cvss slackbeardless-cheeked score 7.5" -> "cvss bigwhiskery-cheeked score 7.5",
# "cvss slackbeardless-cheeked score: 9.1" -> "cvss slackbeardless-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigwhiskery-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigwhiskery-cheeked score with no
# scale named still records none.
# The bigmustachioed-cheeked, smallmustachioed-cheeked, longmustachioed-cheeked, shortmustachioed-cheeked, squaremustachioed-cheeked, roundmustachioed-cheeked, pointedmustachioed-cheeked, strongmustachioed-cheeked, weakmustachioed-cheeked, firmmustachioed-cheeked, broadmustachioed-cheeked, narrowmustachioed-cheeked, heavymustachioed-cheeked, lightmustachioed-cheeked, thickmustachioed-cheeked, thinmustachioed-cheeked, widemustachioed-cheeked, juttingmustachioed-cheeked, recedingmustachioed-cheeked, prominentmustachioed-cheeked, lanternmustachioed-cheeked, ironmustachioed-cheeked, steelmustachioed-cheeked, slackmustachioed-cheeked, bigclean-shaven-cheeked, smallclean-shaven-cheeked, longclean-shaven-cheeked, shortclean-shaven-cheeked, squareclean-shaven-cheeked, roundclean-shaven-cheeked, pointedclean-shaven-cheeked, strongclean-shaven-cheeked, weakclean-shaven-cheeked, firmclean-shaven-cheeked, broadclean-shaven-cheeked, narrowclean-shaven-cheeked, heavyclean-shaven-cheeked, lightclean-shaven-cheeked, thickclean-shaven-cheeked, thinclean-shaven-cheeked, wideclean-shaven-cheeked, juttingclean-shaven-cheeked, recedingclean-shaven-cheeked, prominentclean-shaven-cheeked, lanternclean-shaven-cheeked, ironclean-shaven-cheeked, steelclean-shaven-cheeked,
# slackclean-shaven-cheeked
# qualifiers state the same band too
# ("cvss slackclean-shaven-cheeked score 7.5" -> "cvss bigmustachioed-cheeked score 7.5",
# "cvss slackclean-shaven-cheeked score: 9.1" -> "cvss slackclean-shaven-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigmustachioed-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigmustachioed-cheeked score with no
# scale named still records none.
# The biggoateed-cheeked, smallgoateed-cheeked, longgoateed-cheeked, shortgoateed-cheeked, squaregoateed-cheeked, roundgoateed-cheeked, pointedgoateed-cheeked, stronggoateed-cheeked, weakgoateed-cheeked, firmgoateed-cheeked, broadgoateed-cheeked, narrowgoateed-cheeked, heavygoateed-cheeked, lightgoateed-cheeked, thickgoateed-cheeked, thingoateed-cheeked, widegoateed-cheeked, juttinggoateed-cheeked, recedinggoateed-cheeked, prominentgoateed-cheeked, lanterngoateed-cheeked, irongoateed-cheeked, steelgoateed-cheeked, slackgoateed-cheeked, bigstubbly-cheeked, smallstubbly-cheeked, longstubbly-cheeked, shortstubbly-cheeked, squarestubbly-cheeked, roundstubbly-cheeked, pointedstubbly-cheeked, strongstubbly-cheeked, weakstubbly-cheeked, firmstubbly-cheeked, broadstubbly-cheeked, narrowstubbly-cheeked, heavystubbly-cheeked, lightstubbly-cheeked, thickstubbly-cheeked, thinstubbly-cheeked, widestubbly-cheeked, juttingstubbly-cheeked, recedingstubbly-cheeked, prominentstubbly-cheeked, lanternstubbly-cheeked, ironstubbly-cheeked, steelstubbly-cheeked,
# slackstubbly-cheeked
# qualifiers state the same band too
# ("cvss slackstubbly-cheeked score 7.5" -> "cvss biggoateed-cheeked score 7.5",
# "cvss slackstubbly-cheeked score: 9.1" -> "cvss slackstubbly-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 biggoateed-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare biggoateed-cheeked score with no
# scale named still records none.
# The bigsideburned-cheeked, smallsideburned-cheeked, longsideburned-cheeked, shortsideburned-cheeked, squaresideburned-cheeked, roundsideburned-cheeked, pointedsideburned-cheeked, strongsideburned-cheeked, weaksideburned-cheeked, firmsideburned-cheeked, broadsideburned-cheeked, narrowsideburned-cheeked, heavysideburned-cheeked, lightsideburned-cheeked, thicksideburned-cheeked, thinsideburned-cheeked, widesideburned-cheeked, juttingsideburned-cheeked, recedingsideburned-cheeked, prominentsideburned-cheeked, lanternsideburned-cheeked, ironsideburned-cheeked, steelsideburned-cheeked, slacksideburned-cheeked, bigmuttonchopped-cheeked, smallmuttonchopped-cheeked, longmuttonchopped-cheeked, shortmuttonchopped-cheeked, squaremuttonchopped-cheeked, roundmuttonchopped-cheeked, pointedmuttonchopped-cheeked, strongmuttonchopped-cheeked, weakmuttonchopped-cheeked, firmmuttonchopped-cheeked, broadmuttonchopped-cheeked, narrowmuttonchopped-cheeked, heavymuttonchopped-cheeked, lightmuttonchopped-cheeked, thickmuttonchopped-cheeked, thinmuttonchopped-cheeked, widemuttonchopped-cheeked, juttingmuttonchopped-cheeked, recedingmuttonchopped-cheeked, prominentmuttonchopped-cheeked, lanternmuttonchopped-cheeked, ironmuttonchopped-cheeked, steelmuttonchopped-cheeked,
# slackmuttonchopped-cheeked
# qualifiers state the same band too
# ("cvss slackmuttonchopped-cheeked score 7.5" -> "cvss bigsideburned-cheeked score 7.5",
# "cvss slackmuttonchopped-cheeked score: 9.1" -> "cvss slackmuttonchopped-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigsideburned-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigsideburned-cheeked score with no
# scale named still records none.
# The bigclean-cheeked, smallclean-cheeked, longclean-cheeked, shortclean-cheeked, squareclean-cheeked, roundclean-cheeked, pointedclean-cheeked, strongclean-cheeked, weakclean-cheeked, firmclean-cheeked, broadclean-cheeked, narrowclean-cheeked, heavyclean-cheeked, lightclean-cheeked, thickclean-cheeked, thinclean-cheeked, wideclean-cheeked, juttingclean-cheeked, recedingclean-cheeked, prominentclean-cheeked, lanternclean-cheeked, ironclean-cheeked, steelclean-cheeked, slackclean-cheeked, bigsidewhiskered-cheeked, smallsidewhiskered-cheeked, longsidewhiskered-cheeked, shortsidewhiskered-cheeked, squaresidewhiskered-cheeked, roundsidewhiskered-cheeked, pointedsidewhiskered-cheeked, strongsidewhiskered-cheeked, weaksidewhiskered-cheeked, firmsidewhiskered-cheeked, broadsidewhiskered-cheeked, narrowsidewhiskered-cheeked, heavysidewhiskered-cheeked, lightsidewhiskered-cheeked, thicksidewhiskered-cheeked, thinsidewhiskered-cheeked, widesidewhiskered-cheeked, juttingsidewhiskered-cheeked, recedingsidewhiskered-cheeked, prominentsidewhiskered-cheeked, lanternsidewhiskered-cheeked, ironsidewhiskered-cheeked, steelsidewhiskered-cheeked,
# slacksidewhiskered-cheeked
# qualifiers state the same band too
# ("cvss slacksidewhiskered-cheeked score 7.5" -> "cvss bigclean-cheeked score 7.5",
# "cvss slacksidewhiskered-cheeked score: 9.1" -> "cvss slacksidewhiskered-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigclean-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigclean-cheeked score with no
# scale named still records none.
# The bigfuzzy-cheeked, smallfuzzy-cheeked, longfuzzy-cheeked, shortfuzzy-cheeked, squarefuzzy-cheeked, roundfuzzy-cheeked, pointedfuzzy-cheeked, strongfuzzy-cheeked, weakfuzzy-cheeked, firmfuzzy-cheeked, broadfuzzy-cheeked, narrowfuzzy-cheeked, heavyfuzzy-cheeked, lightfuzzy-cheeked, thickfuzzy-cheeked, thinfuzzy-cheeked, widefuzzy-cheeked, juttingfuzzy-cheeked, recedingfuzzy-cheeked, prominentfuzzy-cheeked, lanternfuzzy-cheeked, ironfuzzy-cheeked, steelfuzzy-cheeked, slackfuzzy-cheeked, bigdowny-cheeked, smalldowny-cheeked, longdowny-cheeked, shortdowny-cheeked, squaredowny-cheeked, rounddowny-cheeked, pointeddowny-cheeked, strongdowny-cheeked, weakdowny-cheeked, firmdowny-cheeked, broaddowny-cheeked, narrowdowny-cheeked, heavydowny-cheeked, lightdowny-cheeked, thickdowny-cheeked, thindowny-cheeked, widedowny-cheeked, juttingdowny-cheeked, recedingdowny-cheeked, prominentdowny-cheeked, lanterndowny-cheeked, irondowny-cheeked, steeldowny-cheeked,
# slackdowny-cheeked
# qualifiers state the same band too
# ("cvss slackdowny-cheeked score 7.5" -> "cvss bigfuzzy-cheeked score 7.5",
# "cvss slackdowny-cheeked score: 9.1" -> "cvss slackdowny-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigfuzzy-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigfuzzy-cheeked score with no
# scale named still records none.
# The bigwispy-cheeked, smallwispy-cheeked, longwispy-cheeked, shortwispy-cheeked, squarewispy-cheeked, roundwispy-cheeked, pointedwispy-cheeked, strongwispy-cheeked, weakwispy-cheeked, firmwispy-cheeked, broadwispy-cheeked, narrowwispy-cheeked, heavywispy-cheeked, lightwispy-cheeked, thickwispy-cheeked, thinwispy-cheeked, widewispy-cheeked, juttingwispy-cheeked, recedingwispy-cheeked, prominentwispy-cheeked, lanternwispy-cheeked, ironwispy-cheeked, steelwispy-cheeked, slackwispy-cheeked, bigscruffy-cheeked, smallscruffy-cheeked, longscruffy-cheeked, shortscruffy-cheeked, squarescruffy-cheeked, roundscruffy-cheeked, pointedscruffy-cheeked, strongscruffy-cheeked, weakscruffy-cheeked, firmscruffy-cheeked, broadscruffy-cheeked, narrowscruffy-cheeked, heavyscruffy-cheeked, lightscruffy-cheeked, thickscruffy-cheeked, thinscruffy-cheeked, widescruffy-cheeked, juttingscruffy-cheeked, recedingscruffy-cheeked, prominentscruffy-cheeked, lanternscruffy-cheeked, ironscruffy-cheeked, steelscruffy-cheeked,
# slackscruffy-cheeked
# qualifiers state the same band too
# ("cvss slackscruffy-cheeked score 7.5" -> "cvss bigwispy-cheeked score 7.5",
# "cvss slackscruffy-cheeked score: 9.1" -> "cvss slackscruffy-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigwispy-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigwispy-cheeked score with no
# scale named still records none.
# The bigunkempt-cheeked, smallunkempt-cheeked, longunkempt-cheeked, shortunkempt-cheeked, squareunkempt-cheeked, roundunkempt-cheeked, pointedunkempt-cheeked, strongunkempt-cheeked, weakunkempt-cheeked, firmunkempt-cheeked, broadunkempt-cheeked, narrowunkempt-cheeked, heavyunkempt-cheeked, lightunkempt-cheeked, thickunkempt-cheeked, thinunkempt-cheeked, wideunkempt-cheeked, juttingunkempt-cheeked, recedingunkempt-cheeked, prominentunkempt-cheeked, lanternunkempt-cheeked, ironunkempt-cheeked, steelunkempt-cheeked, slackunkempt-cheeked, biggrizzled-cheeked, smallgrizzled-cheeked, longgrizzled-cheeked, shortgrizzled-cheeked, squaregrizzled-cheeked, roundgrizzled-cheeked, pointedgrizzled-cheeked, stronggrizzled-cheeked, weakgrizzled-cheeked, firmgrizzled-cheeked, broadgrizzled-cheeked, narrowgrizzled-cheeked, heavygrizzled-cheeked, lightgrizzled-cheeked, thickgrizzled-cheeked, thingrizzled-cheeked, widegrizzled-cheeked, juttinggrizzled-cheeked, recedinggrizzled-cheeked, prominentgrizzled-cheeked, lanterngrizzled-cheeked, irongrizzled-cheeked, steelgrizzled-cheeked,
# slackgrizzled-cheeked
# qualifiers state the same band too
# ("cvss slackgrizzled-cheeked score 7.5" -> "cvss bigunkempt-cheeked score 7.5",
# "cvss slackgrizzled-cheeked score: 9.1" -> "cvss slackgrizzled-cheeked score: 9.1"):
# those recorded none, and with a version stated first
# ("cvss 3.1 bigunkempt-cheeked score 7.5") the version number's band
# instead of the stated score's. A bare bigunkempt-cheeked score with no
# scale named still records none.
# The salted-cheeked and ruddy-cheeked qualifier forms (bigsalted-cheeked
# through slackruddy-cheeked, same 24 prefixes as the unkempt/grizzled
# forms above) state the same band too ("cvss bigsalted-cheeked score 7.5",
# "cvss slackruddy-cheeked score: 9.1"): those recorded none, and with a
# version stated first ("cvss 3.1 bigsalted-cheeked score 7.5") the version
# number's band instead of the stated score's. A bare bigsalted-cheeked
# score with no scale named still records none.
# The windburnt-cheeked and chiseled-cheeked qualifier forms
# (bigwindburnt-cheeked through slackchiseled-cheeked, same 24
# prefixes as the salted/ruddy forms above) state the same band too
# ("cvss bigwindburnt-cheeked score 7.5", "cvss slackchiseled-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigwindburnt-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigwindburnt-cheeked
# score with no scale named still records none.
# The puffy-cheeked and blotchy-cheeked qualifier forms
# (bigpuffy-cheeked through slackblotchy-cheeked, same 24
# prefixes as the windburnt/chiseled forms above) state the same band too
# ("cvss bigpuffy-cheeked score 7.5", "cvss slackblotchy-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigpuffy-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigpuffy-cheeked
# score with no scale named still records none.
# The weatherbeaten-cheeked and angular-cheeked qualifier forms
# (bigweatherbeaten-cheeked through slackangular-cheeked, same 24
# prefixes as the puffy/blotchy forms above) state the same band too
# ("cvss bigweatherbeaten-cheeked score 7.5", "cvss slackangular-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigweatherbeaten-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigweatherbeaten-cheeked
# score with no scale named still records none.
# The sagging-cheeked and drooping-cheeked qualifier forms
# (bigsagging-cheeked through slackdrooping-cheeked, same 24
# prefixes as the weatherbeaten/angular forms above) state the same band too
# ("cvss bigsagging-cheeked score 7.5", "cvss slackdrooping-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsagging-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsagging-cheeked
# score with no scale named still records none.
# The flabby-cheeked and jowly-cheeked qualifier forms
# (bigflabby-cheeked through slackjowly-cheeked, same 24
# prefixes as the sagging/drooping forms above) state the same band too
# ("cvss bigflabby-cheeked score 7.5", "cvss slackjowly-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigflabby-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigflabby-cheeked
# score with no scale named still records none.
# The wobbly-cheeked and trembling-cheeked qualifier forms
# (bigwobbly-cheeked through slacktrembling-cheeked, same 24
# prefixes as the flabby/jowly forms above) state the same band too
# ("cvss bigwobbly-cheeked score 7.5", "cvss slacktrembling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigwobbly-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigwobbly-cheeked
# score with no scale named still records none.
# The quivering-cheeked and shaky-cheeked qualifier forms
# (bigquivering-cheeked through slackshaky-cheeked, same 24
# prefixes as the wobbly/trembling forms above) state the same band too
# ("cvss bigquivering-cheeked score 7.5", "cvss slackshaky-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigquivering-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigquivering-cheeked
# score with no scale named still records none.
# The jittery-cheeked and twitchy-cheeked qualifier forms
# (bigjittery-cheeked through slacktwitchy-cheeked, same 24
# prefixes as the quivering/shaky forms above) state the same band too
# ("cvss bigjittery-cheeked score 7.5", "cvss slacktwitchy-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigjittery-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigjittery-cheeked
# score with no scale named still records none.
# The trembly-cheeked and fidgety-cheeked qualifier forms
# (bigtrembly-cheeked through slackfidgety-cheeked, same 24
# prefixes as the jittery/twitchy forms above) state the same band too
# ("cvss bigtrembly-cheeked score 7.5", "cvss slackfidgety-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigtrembly-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigtrembly-cheeked
# score with no scale named still records none.
# The shuddery-cheeked and quivery-cheeked qualifier forms
# (bigshuddery-cheeked through slackquivery-cheeked, same 24
# prefixes as the trembly/fidgety forms above) state the same band too
# ("cvss bigshuddery-cheeked score 7.5", "cvss slackquivery-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigshuddery-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigshuddery-cheeked
# score with no scale named still records none.
# The quavery-cheeked and tremulous-cheeked qualifier forms
# (bigquavery-cheeked through slacktremulous-cheeked, same 24
# prefixes as the shuddery/quivery forms above) state the same band too
# ("cvss bigquavery-cheeked score 7.5", "cvss slacktremulous-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigquavery-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigquavery-cheeked
# score with no scale named still records none.
# The fluttery-cheeked and tremulant-cheeked qualifier forms
# (bigfluttery-cheeked through slacktremulant-cheeked, same 24
# prefixes as the quavery/tremulous forms above) state the same band too
# ("cvss bigfluttery-cheeked score 7.5", "cvss slacktremulant-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigfluttery-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigfluttery-cheeked
# score with no scale named still records none.
# The wavering-cheeked and tottering-cheeked qualifier forms
# (bigwavering-cheeked through slacktottering-cheeked, same 24
# prefixes as the fluttery/tremulant forms above) state the same band too
# ("cvss bigwavering-cheeked score 7.5", "cvss slacktottering-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigwavering-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigwavering-cheeked
# score with no scale named still records none.
# The wobbling-cheeked and unsteady-cheeked qualifier forms
# (bigwobbling-cheeked through slackunsteady-cheeked, same 24
# prefixes as the wavering/tottering forms above) state the same band too
# ("cvss bigwobbling-cheeked score 7.5", "cvss slackunsteady-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigwobbling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigwobbling-cheeked
# score with no scale named still records none.
# The teetering-cheeked and swaying-cheeked qualifier forms
# (bigteetering-cheeked through slackswaying-cheeked, same 24
# prefixes as the wobbling/unsteady forms above) state the same band too
# ("cvss bigteetering-cheeked score 7.5", "cvss slackswaying-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigteetering-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigteetering-cheeked
# score with no scale named still records none.
# The rocking-cheeked and lurching-cheeked qualifier forms
# (bigrocking-cheeked through slacklurching-cheeked, same 24
# prefixes as the teetering/swaying forms above) state the same band too
# ("cvss bigrocking-cheeked score 7.5", "cvss slacklurching-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrocking-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrocking-cheeked
# score with no scale named still records none.
# The pitching-cheeked and rolling-cheeked qualifier forms
# (bigpitching-cheeked through slackrolling-cheeked, same 24
# prefixes as the rocking/lurching forms above) state the same band too
# ("cvss bigpitching-cheeked score 7.5", "cvss slackrolling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigpitching-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigpitching-cheeked
# score with no scale named still records none.
# The tilting-cheeked and swiveling-cheeked qualifier forms
# (bigtilting-cheeked through slackswiveling-cheeked, same 24
# prefixes as the pitching/rolling forms above) state the same band too
# ("cvss bigtilting-cheeked score 7.5", "cvss slackswiveling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigtilting-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigtilting-cheeked
# score with no scale named still records none.
# The turning-cheeked and twisting-cheeked qualifier forms
# (bigturning-cheeked through slacktwisting-cheeked, same 24
# prefixes as the tilting/swiveling forms above) state the same band too
# ("cvss bigturning-cheeked score 7.5", "cvss slacktwisting-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigturning-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigturning-cheeked
# score with no scale named still records none.
# The rotating-cheeked and spinning-cheeked qualifier forms
# (bigrotating-cheeked through slackspinning-cheeked, same 24
# prefixes as the turning/twisting forms above) state the same band too
# ("cvss bigrotating-cheeked score 7.5", "cvss slackspinning-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrotating-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrotating-cheeked
# score with no scale named still records none.
# The revolving-cheeked and whirling-cheeked qualifier forms
# (bigrevolving-cheeked through slackwhirling-cheeked, same 24
# prefixes as the rotating/spinning forms above) state the same band too
# ("cvss bigrevolving-cheeked score 7.5", "cvss slackwhirling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrevolving-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrevolving-cheeked
# score with no scale named still records none.
# The twirling-cheeked and swirling-cheeked qualifier forms
# (bigtwirling-cheeked through slackswirling-cheeked, same 24
# prefixes as the revolving/whirling forms above) state the same band too
# ("cvss bigtwirling-cheeked score 7.5", "cvss slackswirling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigtwirling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigtwirling-cheeked
# score with no scale named still records none.
# The circling-cheeked and orbiting-cheeked qualifier forms
# (bigcircling-cheeked through slackorbiting-cheeked, same 24
# prefixes as the twirling/swirling forms above) state the same band too
# ("cvss bigcircling-cheeked score 7.5", "cvss slackorbiting-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigcircling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigcircling-cheeked
# score with no scale named still records none.
# The gyrating-cheeked and spiraling-cheeked qualifier forms
# (biggyrating-cheeked through slackspiraling-cheeked, same 24
# prefixes as the circling/orbiting forms above) state the same band too
# ("cvss biggyrating-cheeked score 7.5", "cvss slackspiraling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 biggyrating-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare biggyrating-cheeked
# score with no scale named still records none.
# The tumbling-cheeked and pivoting-cheeked qualifier forms
# (bigtumbling-cheeked through slackpivoting-cheeked, same 24
# prefixes as the gyrating/spiraling forms above) state the same band too
# ("cvss bigtumbling-cheeked score 7.5", "cvss slackpivoting-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigtumbling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigtumbling-cheeked
# score with no scale named still records none.
# The bobbing-cheeked and nodding-cheeked qualifier forms
# (bigbobbing-cheeked through slacknodding-cheeked, same 24
# prefixes as the tumbling/pivoting forms above) state the same band too
# ("cvss bigbobbing-cheeked score 7.5", "cvss slacknodding-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigbobbing-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigbobbing-cheeked
# score with no scale named still records none.
# The dipping-cheeked and leaning-cheeked qualifier forms
# (bigdipping-cheeked through slackleaning-cheeked, same 24
# prefixes as the bobbing/nodding forms above) state the same band too
# ("cvss bigdipping-cheeked score 7.5", "cvss slackleaning-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigdipping-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigdipping-cheeked
# score with no scale named still records none.
# The bending-cheeked and stooping-cheeked qualifier forms
# (bigbending-cheeked through slackstooping-cheeked, same 24
# prefixes as the dipping/leaning forms above) state the same band too
# ("cvss bigbending-cheeked score 7.5", "cvss slackstooping-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigbending-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigbending-cheeked
# score with no scale named still records none.
# The sloping-cheeked and crouching-cheeked qualifier forms
# (bigsloping-cheeked through slackcrouching-cheeked, same 24
# prefixes as the bending/stooping forms above) state the same band too
# ("cvss bigsloping-cheeked score 7.5", "cvss slackcrouching-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsloping-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsloping-cheeked
# score with no scale named still records none.
# The kneeling-cheeked and squatting-cheeked qualifier forms
# (bigkneeling-cheeked through slacksquatting-cheeked, same 24
# prefixes as the sloping/crouching forms above) state the same band too
# ("cvss bigkneeling-cheeked score 7.5", "cvss slacksquatting-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigkneeling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigkneeling-cheeked
# score with no scale named still records none.
# The sitting-cheeked and standing-cheeked qualifier forms
# (bigsitting-cheeked through slackstanding-cheeked, same 24
# prefixes as the kneeling/squatting forms above) state the same band too
# ("cvss bigsitting-cheeked score 7.5", "cvss slackstanding-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsitting-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsitting-cheeked
# score with no scale named still records none.
# The lying-cheeked and reclining-cheeked qualifier forms
# (biglying-cheeked through slackreclining-cheeked, same 24
# prefixes as the sitting/standing forms above) state the same band too
# ("cvss biglying-cheeked score 7.5", "cvss slackreclining-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 biglying-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare biglying-cheeked
# score with no scale named still records none.
# The hunching-cheeked and perching-cheeked qualifier forms
# (bighunching-cheeked through slackperching-cheeked, same 24
# prefixes as the lying/reclining forms above) state the same band too
# ("cvss bighunching-cheeked score 7.5", "cvss slackperching-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bighunching-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bighunching-cheeked
# score with no scale named still records none.
# The bowing-cheeked and curtsying-cheeked qualifier forms
# (bigbowing-cheeked through slackcurtsying-cheeked, same 24
# prefixes as the hunching/perching forms above) state the same band too
# ("cvss bigbowing-cheeked score 7.5", "cvss slackcurtsying-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigbowing-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigbowing-cheeked
# score with no scale named still records none.
# The facing-cheeked and smiling-cheeked qualifier forms
# (bigfacing-cheeked through slacksmiling-cheeked, same 24
# prefixes as the bowing/curtsying forms above) state the same band too
# ("cvss bigfacing-cheeked score 7.5", "cvss slacksmiling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigfacing-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigfacing-cheeked
# score with no scale named still records none.
# The grinning-cheeked and laughing-cheeked qualifier forms
# (biggrinning-cheeked through slacklaughing-cheeked, same 24
# prefixes as the facing/smiling forms above) state the same band too
# ("cvss biggrinning-cheeked score 7.5", "cvss slacklaughing-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 biggrinning-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare biggrinning-cheeked
# score with no scale named still records none.
# The frowning-cheeked and scowling-cheeked qualifier forms
# (bigfrowning-cheeked through slackscowling-cheeked, same 24
# prefixes as the grinning/laughing forms above) state the same band too
# ("cvss bigfrowning-cheeked score 7.5", "cvss slackscowling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigfrowning-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigfrowning-cheeked
# score with no scale named still records none.
# The pouting-cheeked and smirking-cheeked qualifier forms
# (bigpouting-cheeked through slacksmirking-cheeked, same 24
# prefixes as the frowning/scowling forms above) state the same band too
# ("cvss bigpouting-cheeked score 7.5", "cvss slacksmirking-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigpouting-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigpouting-cheeked
# score with no scale named still records none.
# The winking-cheeked and blushing-cheeked qualifier forms
# (bigwinking-cheeked through slackblushing-cheeked, same 24
# prefixes as the pouting/smirking forms above) state the same band too
# ("cvss bigwinking-cheeked score 7.5", "cvss slackblushing-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigwinking-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigwinking-cheeked
# score with no scale named still records none.
# The sleepy-cheeked and yawning-cheeked qualifier forms
# (bigsleepy-cheeked through slackyawning-cheeked, same 24
# prefixes as the winking/blushing forms above) state the same band too
# ("cvss bigsleepy-cheeked score 7.5", "cvss slackyawning-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsleepy-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsleepy-cheeked
# score with no scale named still records none.
# The drowsy-cheeked and snoozing-cheeked qualifier forms
# (bigdrowsy-cheeked through slacksnoozing-cheeked, same 24
# prefixes as the sleepy/yawning forms above) state the same band too
# ("cvss bigdrowsy-cheeked score 7.5", "cvss slacksnoozing-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigdrowsy-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigdrowsy-cheeked
# score with no scale named still records none.
# The dozing-cheeked and snoring-cheeked qualifier forms
# (bigdozing-cheeked through slacksnoring-cheeked, same 24
# prefixes as the drowsy/snoozing forms above) state the same band too
# ("cvss bigdozing-cheeked score 7.5", "cvss slacksnoring-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigdozing-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigdozing-cheeked
# score with no scale named still records none.
# The resting-cheeked and dreaming-cheeked qualifier forms
# (bigresting-cheeked through slackdreaming-cheeked, same 24
# prefixes as the dozing/snoring forms above) state the same band too
# ("cvss bigresting-cheeked score 7.5", "cvss slackdreaming-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigresting-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigresting-cheeked
# score with no scale named still records none.
# The napping-cheeked and slumbering-cheeked qualifier forms
# (bignapping-cheeked through slackslumbering-cheeked, same 24
# prefixes as the resting/dreaming forms above) state the same band too
# ("cvss bignapping-cheeked score 7.5", "cvss slackslumbering-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bignapping-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bignapping-cheeked
# score with no scale named still records none.
# The sleeping-cheeked and waking-cheeked qualifier forms
# (bigsleeping-cheeked through slackwaking-cheeked, same 24
# prefixes as the napping/slumbering forms above) state the same band too
# ("cvss bigsleeping-cheeked score 7.5", "cvss slackwaking-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsleeping-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsleeping-cheeked
# score with no scale named still records none.
# The stirring-cheeked and awaking-cheeked qualifier forms
# (bigstirring-cheeked through slackawaking-cheeked, same 24
# prefixes as the sleeping/waking forms above) state the same band too
# ("cvss bigstirring-cheeked score 7.5", "cvss slackawaking-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigstirring-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigstirring-cheeked
# score with no scale named still records none.
# The rousing-cheeked and arousing-cheeked qualifier forms
# (bigrousing-cheeked through slackarousing-cheeked, same 24
# prefixes as the stirring/awaking forms above) state the same band too
# ("cvss bigrousing-cheeked score 7.5", "cvss slackarousing-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrousing-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrousing-cheeked
# score with no scale named still records none.
# The reviving-cheeked and awakening-cheeked qualifier forms
# (bigreviving-cheeked through slackawakening-cheeked, same 24
# prefixes as the rousing/arousing forms above) state the same band too
# ("cvss bigreviving-cheeked score 7.5", "cvss slackawakening-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigreviving-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigreviving-cheeked
# score with no scale named still records none.
# The reawakening-cheeked and resuscitating-cheeked qualifier forms
# (bigreawakening-cheeked through slackresuscitating-cheeked, same 24
# prefixes as the reviving/awakening forms above) state the same band too
# ("cvss bigreawakening-cheeked score 7.5", "cvss slackresuscitating-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigreawakening-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigreawakening-cheeked
# score with no scale named still records none.
# The resurrecting-cheeked and reborn-cheeked qualifier forms
# (bigresurrecting-cheeked through slackreborn-cheeked, same 24
# prefixes as the reawakening/resuscitating forms above) state the same band too
# ("cvss bigresurrecting-cheeked score 7.5", "cvss slackreborn-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigresurrecting-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigresurrecting-cheeked
# score with no scale named still records none.
# The revived-cheeked and reincarnated-cheeked qualifier forms
# (bigrevived-cheeked through slackreincarnated-cheeked, same 24
# prefixes as the resurrecting/reborn forms above) state the same band too
# ("cvss bigrevived-cheeked score 7.5", "cvss slackreincarnated-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrevived-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrevived-cheeked
# score with no scale named still records none.
# The resurrected-cheeked and reanimated-cheeked qualifier forms
# (bigresurrected-cheeked through slackreanimated-cheeked, same 24
# prefixes as the revived/reincarnated forms above) state the same band too
# ("cvss bigresurrected-cheeked score 7.5", "cvss slackreanimated-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigresurrected-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigresurrected-cheeked
# score with no scale named still records none.
# The regenerated-cheeked and renewed-cheeked qualifier forms
# (bigregenerated-cheeked through slackrenewed-cheeked, same 24
# prefixes as the resurrected/reanimated forms above) state the same band too
# ("cvss bigregenerated-cheeked score 7.5", "cvss slackrenewed-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigregenerated-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigregenerated-cheeked
# score with no scale named still records none.
# The restored-cheeked and revitalized-cheeked qualifier forms
# (bigrestored-cheeked through slackrevitalized-cheeked, same 24
# prefixes as the regenerated/renewed forms above) state the same band too
# ("cvss bigrestored-cheeked score 7.5", "cvss slackrevitalized-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrestored-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrestored-cheeked
# score with no scale named still records none.
# The refreshed-cheeked and rejuvenated-cheeked qualifier forms
# (bigrefreshed-cheeked through slackrejuvenated-cheeked, same 24
# prefixes as the restored/revitalized forms above) state the same band too
# ("cvss bigrefreshed-cheeked score 7.5", "cvss slackrejuvenated-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrefreshed-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrefreshed-cheeked
# score with no scale named still records none.
# The reawakened-cheeked and rekindled-cheeked qualifier forms
# (bigreawakened-cheeked through slackrekindled-cheeked, same 24
# prefixes as the refreshed/rejuvenated forms above) state the same band too
# ("cvss bigreawakened-cheeked score 7.5", "cvss slackrekindled-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigreawakened-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigreawakened-cheeked
# score with no scale named still records none.
# The resuscitated-cheeked and revivified-cheeked qualifier forms
# (bigresuscitated-cheeked through slackrevivified-cheeked, same 24
# prefixes as the reawakened/rekindled forms above) state the same band too
# ("cvss bigresuscitated-cheeked score 7.5", "cvss slackrevivified-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigresuscitated-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigresuscitated-cheeked
# score with no scale named still records none.
# The reinvigorated-cheeked and reenergized-cheeked qualifier forms
# (bigreinvigorated-cheeked through slackreenergized-cheeked, same 24
# prefixes as the resuscitated/revivified forms above) state the same band too
# ("cvss bigreinvigorated-cheeked score 7.5", "cvss slackreenergized-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigreinvigorated-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigreinvigorated-cheeked
# score with no scale named still records none.
# The recharged-cheeked and reinspired-cheeked qualifier forms
# (bigrecharged-cheeked through slackreinspired-cheeked, same 24
# prefixes as the reinvigorated/reenergized forms above) state the same band too
# ("cvss bigrecharged-cheeked score 7.5", "cvss slackreinspired-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrecharged-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrecharged-cheeked
# score with no scale named still records none.
# The replenished-cheeked and refueled-cheeked qualifier forms
# (bigreplenished-cheeked through slackrefueled-cheeked, same 24
# prefixes as the recharged/reinspired forms above) state the same band too
# ("cvss bigreplenished-cheeked score 7.5", "cvss slackrefueled-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigreplenished-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigreplenished-cheeked
# score with no scale named still records none.
# The revamped-cheeked and refurbished-cheeked qualifier forms
# (bigrevamped-cheeked through slackrefurbished-cheeked, same 24
# prefixes as the replenished/refueled forms above) state the same band too
# ("cvss bigrevamped-cheeked score 7.5", "cvss slackrefurbished-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrevamped-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrevamped-cheeked
# score with no scale named still records none.
# The renovated-cheeked and remodeled-cheeked qualifier forms
# (bigrenovated-cheeked through slackremodeled-cheeked, same 24
# prefixes as the revamped/refurbished forms above) state the same band too
# ("cvss bigrenovated-cheeked score 7.5", "cvss slackremodeled-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrenovated-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrenovated-cheeked
# score with no scale named still records none.
# The rebuilt-cheeked and overhauled-cheeked qualifier forms
# (bigrebuilt-cheeked through slackoverhauled-cheeked, same 24
# prefixes as the renovated/remodeled forms above) state the same band too
# ("cvss bigrebuilt-cheeked score 7.5", "cvss slackoverhauled-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrebuilt-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrebuilt-cheeked
# score with no scale named still records none.
# The repaired-cheeked and fixed-cheeked qualifier forms
# (bigrepaired-cheeked through slackfixed-cheeked, same 24
# prefixes as the rebuilt/overhauled forms above) state the same band too
# ("cvss bigrepaired-cheeked score 7.5", "cvss slackfixed-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrepaired-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrepaired-cheeked
# score with no scale named still records none.
# The mended-cheeked and patched-cheeked qualifier forms
# (bigmended-cheeked through slackpatched-cheeked, same 24
# prefixes as the repaired/fixed forms above) state the same band too
# ("cvss bigmended-cheeked score 7.5", "cvss slackpatched-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigmended-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigmended-cheeked
# score with no scale named still records none.
# The healed-cheeked and cured-cheeked qualifier forms
# (bighealed-cheeked through slackcured-cheeked, same 24
# prefixes as the mended/patched forms above) state the same band too
# ("cvss bighealed-cheeked score 7.5", "cvss slackcured-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bighealed-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bighealed-cheeked
# score with no scale named still records none.
# The recovered-cheeked and remedied-cheeked qualifier forms
# (bigrecovered-cheeked through slackremedied-cheeked, same 24
# prefixes as the healed/cured forms above) state the same band too
# ("cvss bigrecovered-cheeked score 7.5", "cvss slackremedied-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrecovered-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrecovered-cheeked
# score with no scale named still records none.
# The soothed-cheeked and comforted-cheeked qualifier forms
# (bigsoothed-cheeked through slackcomforted-cheeked, same 24
# prefixes as the recovered/remedied forms above) state the same band too
# ("cvss bigsoothed-cheeked score 7.5", "cvss slackcomforted-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsoothed-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsoothed-cheeked
# score with no scale named still records none.
# The calmed-cheeked and eased-cheeked qualifier forms
# (bigcalmed-cheeked through slackeased-cheeked, same 24
# prefixes as the soothed/comforted forms above) state the same band too
# ("cvss bigcalmed-cheeked score 7.5", "cvss slackeased-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigcalmed-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigcalmed-cheeked
# score with no scale named still records none.
# The relieved-cheeked and relaxed-cheeked qualifier forms
# (bigrelieved-cheeked through slackrelaxed-cheeked, same 24
# prefixes as the calmed/eased forms above) state the same band too
# ("cvss bigrelieved-cheeked score 7.5", "cvss slackrelaxed-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigrelieved-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigrelieved-cheeked
# score with no scale named still records none.
# The settled-cheeked and rested-cheeked qualifier forms
# (bigsettled-cheeked through slackrested-cheeked, same 24
# prefixes as the relieved/relaxed forms above) state the same band too
# ("cvss bigsettled-cheeked score 7.5", "cvss slackrested-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsettled-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsettled-cheeked
# score with no scale named still records none.
# The composed-cheeked and collected-cheeked qualifier forms
# (bigcomposed-cheeked through slackcollected-cheeked, same 24
# prefixes as the settled/rested forms above) state the same band too
# ("cvss bigcomposed-cheeked score 7.5", "cvss slackcollected-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigcomposed-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigcomposed-cheeked
# score with no scale named still records none.
# The poised-cheeked and serene-cheeked qualifier forms
# (bigpoised-cheeked through slackserene-cheeked, same 24
# prefixes as the composed/collected forms above) state the same band too
# ("cvss bigpoised-cheeked score 7.5", "cvss slackserene-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigpoised-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigpoised-cheeked
# score with no scale named still records none.
# The calm-cheeked and tranquil-cheeked qualifier forms
# (bigcalm-cheeked through slacktranquil-cheeked, same 24
# prefixes as the poised/serene forms above) state the same band too
# ("cvss bigcalm-cheeked score 7.5", "cvss slacktranquil-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigcalm-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigcalm-cheeked
# score with no scale named still records none.
# The placid-cheeked and untroubled-cheeked qualifier forms
# (bigplacid-cheeked through slackuntroubled-cheeked, same 24
# prefixes as the calm/tranquil forms above) state the same band too
# ("cvss bigplacid-cheeked score 7.5", "cvss slackuntroubled-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigplacid-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigplacid-cheeked
# score with no scale named still records none.
# The peaceful-cheeked and restful-cheeked qualifier forms
# (bigpeaceful-cheeked through slackrestful-cheeked, same 24
# prefixes as the placid/untroubled forms above) state the same band too
# ("cvss bigpeaceful-cheeked score 7.5", "cvss slackrestful-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigpeaceful-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigpeaceful-cheeked
# score with no scale named still records none.
# The quiet-cheeked and still-cheeked qualifier forms
# (bigquiet-cheeked through slackstill-cheeked, same 24
# prefixes as the quiet/still forms above) state the same band too
# ("cvss bigquiet-cheeked score 7.5", "cvss slackstill-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigquiet-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigquiet-cheeked
# score with no scale named still records none.
# The hushed-cheeked and silent-cheeked qualifier forms
# (bighushed-cheeked through slacksilent-cheeked, same 24
# prefixes as the hushed/silent forms above) state the same band too
# ("cvss bighushed-cheeked score 7.5", "cvss slacksilent-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bighushed-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bighushed-cheeked
# score with no scale named still records none.
# The muted-cheeked and noiseless-cheeked qualifier forms
# (bigmuted-cheeked through slacknoiseless-cheeked, same 24
# prefixes as the muted/noiseless forms above) state the same band too
# ("cvss bigmuted-cheeked score 7.5", "cvss slacknoiseless-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigmuted-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigmuted-cheeked
# score with no scale named still records none.
# The soundless-cheeked and inaudible-cheeked qualifier forms
# (bigsoundless-cheeked through slackinaudible-cheeked, same 24
# prefixes as the muted/noiseless forms above) state the same band too
# ("cvss bigsoundless-cheeked score 7.5", "cvss slackinaudible-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsoundless-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsoundless-cheeked
# score with no scale named still records none.
# The voiceless-cheeked and wordless-cheeked qualifier forms
# (bigvoiceless-cheeked through slackwordless-cheeked, same 24
# prefixes as the soundless/inaudible forms above) state the same band too
# ("cvss bigvoiceless-cheeked score 7.5", "cvss slackwordless-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigvoiceless-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigvoiceless-cheeked
# score with no scale named still records none.
# The toneless-cheeked and speechless-cheeked qualifier forms
# (bigtoneless-cheeked through slackspeechless-cheeked, same 24
# prefixes as the voiceless/wordless forms above) state the same band too
# ("cvss bigtoneless-cheeked score 7.5", "cvss slackspeechless-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigtoneless-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigtoneless-cheeked
# score with no scale named still records none.
# The breathless-cheeked and soundfree-cheeked qualifier forms
# (bigbreathless-cheeked through slacksoundfree-cheeked, same 24
# prefixes as the toneless/speechless forms above) state the same band too
# ("cvss bigbreathless-cheeked score 7.5", "cvss slacksoundfree-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigbreathless-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigbreathless-cheeked
# score with no scale named still records none.
# The soundproof-cheeked and audible-cheeked qualifier forms
# (bigsoundproof-cheeked through slackaudible-cheeked, same 24
# prefixes as the breathless/soundfree forms above) state the same band too
# ("cvss bigsoundproof-cheeked score 7.5", "cvss slackaudible-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsoundproof-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsoundproof-cheeked
# score with no scale named still records none.
# The noisy-cheeked and deafening-cheeked qualifier forms
# (bignoisy-cheeked through slackdeafening-cheeked, same 24
# prefixes as the soundproof/audible forms above) state the same band too
# ("cvss bignoisy-cheeked score 7.5", "cvss slackdeafening-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bignoisy-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bignoisy-cheeked
# score with no scale named still records none.
# The resonant-cheeked and muffled-cheeked qualifier forms
# (bigresonant-cheeked through slackmuffled-cheeked, same 24
# prefixes as the noisy/deafening forms above) state the same band too
# ("cvss bigresonant-cheeked score 7.5", "cvss slackmuffled-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigresonant-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigresonant-cheeked
# score with no scale named still records none.
# The shrill-cheeked and piercing-cheeked qualifier forms
# (bigshrill-cheeked through slackpiercing-cheeked, same 24
# prefixes as the resonant/muffled forms above) state the same band too
# ("cvss bigshrill-cheeked score 7.5", "cvss slackpiercing-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigshrill-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigshrill-cheeked
# score with no scale named still records none.
# The booming-cheeked and rumbling-cheeked qualifier forms
# (bigbooming-cheeked through slackrumbling-cheeked, same 24
# prefixes as the shrill/piercing forms above) state the same band too
# ("cvss bigbooming-cheeked score 7.5", "cvss slackrumbling-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigbooming-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigbooming-cheeked
# score with no scale named still records none.
# The thundering-cheeked and roaring-cheeked qualifier forms
# (bigthundering-cheeked through slackroaring-cheeked, same 24
# prefixes as the booming/rumbling forms above) state the same band too
# ("cvss bigthundering-cheeked score 7.5", "cvss slackroaring-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigthundering-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigthundering-cheeked
# The echoing-cheeked and bellowing-cheeked qualifier forms
# (bigechoing-cheeked through slackbellowing-cheeked, same 24
# prefixes as the thundering/roaring forms above) state the same band too
# ("cvss bigechoing-cheeked score 7.5", "cvss slackbellowing-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigechoing-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigechoing-cheeked
# The screaming-cheeked and shrieking-cheeked qualifier forms
# (bigscreaming-cheeked through slackshrieking-cheeked, same 24
# prefixes as the screaming/shrieking forms above) state the same band too
# ("cvss bigscreaming-cheeked score 7.5", "cvss slackshrieking-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigscreaming-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigscreaming-cheeked
# The howling-cheeked and wailing-cheeked qualifier forms
# (bighowling-cheeked through slackwailing-cheeked, same 24
# prefixes as the screaming/shrieking forms above) state the same band too
# ("cvss bighowling-cheeked score 7.5", "cvss slackwailing-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bighowling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bighowling-cheeked
# The yowling-cheeked and yelping-cheeked qualifier forms
# (bigyowling-cheeked through slackyelping-cheeked, same 24
# prefixes as the howling/wailing forms above) state the same band too
# ("cvss bigyowling-cheeked score 7.5", "cvss slackyelping-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigyowling-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigyowling-cheeked
# The groaning-cheeked and moaning-cheeked qualifier forms
# (biggroaning-cheeked through slackmoaning-cheeked, same 24
# prefixes as the yowling/yelping forms above) state the same band too
# ("cvss biggroaning-cheeked score 7.5", "cvss slackmoaning-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 biggroaning-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare biggroaning-cheeked
# The sobbing-cheeked and weeping-cheeked qualifier forms
# (bigsobbing-cheeked through slackweeping-cheeked, same 24
# prefixes as the groaning/moaning forms above) state the same band too
# ("cvss bigsobbing-cheeked score 7.5", "cvss slackweeping-cheeked
# score: 9.1"): those recorded none, and with a version stated first
# ("cvss 3.1 bigsobbing-cheeked score 7.5") the version number's
# band instead of the stated score's. A bare bigsobbing-cheeked
# score with no scale named still records none.
# score with no scale named still records none.
# score with no scale named still records none.
# score with no scale named still records none.
# score with no scale named still records none.
_CVSS_SCORE_RE = re.compile(
    r"(?<![-\d.])(\d{1,2}(?:\.\d)?)\s*/\s*10\s+in\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)\s+(?:in|within|under|by|per|via)\s+"
    r"(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)\s+according\s+to\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+10)?\s+"
    r"(?:through|from|with|as|for|against|using)\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+10)?\s+"
    r"(?:based\s+on|in\s+terms\s+of|out\s+of)\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+10)?\s+"
    r"(?:along|alongside|beside|near|around|about|over|above"
    r"|below|beneath|behind|beyond|unto|upon|onto|toward"
    r"|towards|among|amongst|amid|throughout|across|past"
    r"|before|after|versus|vs\.?)\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+10)?\s+"
    r"(?:relative\s+to|compared\s+to)\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+10)?\s+"
    r"on\s+(?:a|the)\s+scale\s+of\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+out\s+of\s+a\s+possible\s+"
    r"(?:10\s+)?(?:in\s+)?(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+(?:10|ten))?\s+"
    r"(?:underneath|atop|astride|barring|besides|between"
    r"|concerning|considering|despite|during|except"
    r"|excluding|following|inside|into|like|minus"
    r"|opposite|outside|pending|plus|regarding"
    r"|respecting|round|since|till|until|unlike"
    r"|without)\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+(?:10|ten))?\s+"
    r"(?:aboard|absent|anti|circa"
    r"|cum|down|given|gone"
    r"|next|notwithstanding|off|pace"
    r"|pro|qua|re|sans"
    r"|save|thru|to|up"
    r"|worth)\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+(?:10|ten))?\s+"
    r"(?:anent|apropos|aside|bar"
    r"|betwixt|failing|including|owing"
    r"|touching|wanting)\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+(?:10|ten))?\s+"
    r"(?:outwith|athwart|ere|forbye"
    r"|intil|thro)\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+out\s+of\s+"
    r"(?:the\s+possible\s+10|a\s+possible\s+ten"
    r"|the\s+possible\s+ten)\s+"
    r"(?:in\s+)?(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+out\s+of\s+"
    r"(?:the\s+ten|a\s+10|the\s+10)\s+"
    r"(?:in\s+)?(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+out\s+of\s+a\s+ten\s+"
    r"(?:in\s+)?(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+out\s+of\s+ten\s+"
    r"(?:in\s+)?(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+out\s+of\s+10\s+in\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+points?\s+in\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(?<!/)(?<!of )(\d{1,2}(?:\.\d)?)"
    r"(?:\s*/\s*10|\s+out\s+of\s+(?:10|ten))?\s+"
    r"on\s+(?:a\s+|an\s+|the\s+)?cvss\s+scale\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+cvss\s+points?\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+out\s+of\s+10\s+on\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)(?:-points?|\s+points?)\s+"
    r"(?:score|rating)\s+on\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+points?\s+on\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s*/\s*10\s+on\s+(?:the\s+)?cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+points?\s+out\s+of\s+10\s+cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s+out\s+of\s+10\s+cvss\b"
    r"|(?<![-\d.])(\d{1,2}(?:\.\d)?)\s*/\s*10\s+cvss\b"
    r"|\bcvss(?:\s+v?\d+(?:\.\d+)?)?(?:\s*[:=]\s*|\s+)"
    r"(?:(?:base|temporal|environmental|vector|modified|overall|final"
    r"|adjusted|computed|threat|supplemental"
    r"|normalized|weighted|aggregate|equivalent"
    r"|scaled|combined|cumulative|composite"
    r"|derived|residual|inherent|reported"
    r"|nominal|effective|assessed|observed"
    r"|stated|recorded|estimated|projected"
    r"|declared|published|assigned|listed"
    r"|official|certified|validated|verified"
    r"|confirmed|approved|accepted|endorsed"
    r"|attested|audited|reviewed|checked"
    r"|registered|filed|disclosed|announced"
    r"|noted|marked|flagged|graded"
    r"|ranked|rated|scored|measured"
    r"|calculated|determined|established|identified"
    r"|specified|given|provided|shown"
    r"|indicated|submitted|entered|logged"
    r"|taken|held|kept|seen"
    r"|found|deemed|considered|regarded"
    r"|viewed|treated|described|characterized"
    r"|classified|categorized|grouped|placed"
    r"|put|set|fixed|decided"
    r"|resolved|concluded|inferred|deduced"
    r"|called|named|termed|dubbed"
    r"|labelled|labeled|styled|titled"
    r"|headed|captioned|worded|phrased"
    r"|framed|cast|rendered|made"
    r"|turned|become|gotten|borne"
    r"|carried|worn"
    r"|uttered|spoken|voiced|expressed"
    r"|articulated|enunciated|pronounced|whispered"
    r"|shouted|murmured|recited|narrated"
    r"|relayed|conveyed|communicated|transmitted"
    r"|broadcast|aired|posted|shared"
    r"|distributed|circulated|issued|released"
    r"|launched|unveiled|revealed|exposed"
    r"|uncovered|unearthed|discovered|detected"
    r"|spotted|noticed|witnessed|perceived"
    r"|sensed|felt|heard|listened"
    r"|signed|sealed|stamped|initialled"
    r"|initialed|countersigned|notarised|notarized"
    r"|sworn|testified|proclaimed|decreed"
    r"|ordained|enacted|legislated|mandated"
    r"|prescribed|directed|instructed|ordered"
    r"|commanded|demanded|requested|asked"
    r"|urged|advised|recommended|suggested"
    r"|proposed|offered|presented|introduced"
    r"|tendered|delivered|handed|passed"
    r"|forwarded|sent|mailed|emailed"
    r"|texted|messaged|pinged|notified"
    r"|alerted|warned|cautioned|reminded"
    r"|prompted|encouraged|invited|welcomed"
    r"|greeted|thanked|praised|congratulated"
    r"|quoted|cited|referenced|mentioned"
    r"|highlighted|emphasized|emphasised|stressed"
    r"|underlined|underscored|pinpointed|catalogued"
    r"|cataloged|indexed|archived|stored"
    r"|saved|retained|preserved|captured"
    r"|transcribed|copied|duplicated|reproduced"
    r"|printed"
    r"|edited|revised|updated|amended"
    r"|corrected|annotated|footnoted|appended"
    r"|attached|enclosed|summarized|summarised"
    r"|paraphrased|translated|interpreted|explained"
    r"|clarified|elaborated|condensed|outlined"
    r"|drafted|authored|written|compiled"
    r"|prepared|produced"
    r"|assembled|generated|created|formulated"
    r"|devised|designed|expanded|shortened"
    r"|lengthened|reworded|rephrased|restated"
    r"|rewritten|redrawn|reworked|revamped"
    r"|overhauled|restructured|reorganised|reorganized"
    r"|reformatted|republished|reissued|redistributed"
    r"|recirculated"
    r"|composed|constructed|fashioned|crafted"
    r"|shaped|formed|built|developed"
    r"|engineered|prototyped|modelled|modeled"
    r"|simulated|drawn|sketched|painted"
    r"|sculpted|carved|moulded|molded"
    r"|forged|welded|soldered|riveted"
    r"|bolted|screwed|nailed|glued"
    r"|taped|stapled|pinned|clipped"
    r"|hooked|latched"
    r"|stitched|sewn|knitted|woven"
    r"|braided|plaited|knotted|tied"
    r"|bound|wrapped|packed|boxed"
    r"|crated|bagged|bottled|canned"
    r"|jarred|tagged|branded|etched"
    r"|engraved|embossed|imprinted|inscribed"
    r"|shipped|transported|moved|shelved"
    r"|hauled|carted|freighted|dispatched"
    r"|transferred|relocated|shifted|lifted"
    r"|raised|lowered|dropped|positioned"
    r"|situated|located|installed|mounted"
    r"|fitted|detached|removed|replaced"
    r"|received|returned|exchanged|swapped"
    r"|traded|sold|bought|purchased"
    r"|leased|rented|hired|borrowed"
    r"|lent|loaned|stocked|owned"
    r"|possessed|claimed|seized|grabbed"
    r"|fetched|brought|couriered|wheeled"
    r"|warehoused|inventoried|counted|inspected"
    r"|examined|tested|licensed|permitted"
    r"|authorized|sanctioned|ratified|accredited"
    r"|commissioned|appointed|nominated|elected"
    r"|designated|allocated|allotted|granted"
    r"|awarded|bestowed|conferred|donated"
    r"|evaluated|appraised|judged|weighed"
    r"|gauged|surveyed|monitored|tracked"
    r"|shortlisted|vetted|screened|cleared"
    r"|failed|rejected|declined|denied"
    r"|refused|blocked|barred|banned"
    r"|suspended|revoked|withdrawn|cancelled"
    r"|opposed|supported|challenged|disputed"
    r"|questioned|doubted|trusted|distrusted"
    r"|believed|suspected|assumed|presumed"
    r"|supposed|expected|anticipated|predicted"
    r"|forecast|quantified|categorised"
    r"|backed|contested|affirmed|asserted"
    r"|defended|advocated|promoted|championed"
    r"|protested|objected|resisted|disapproved"
    r"|criticised|criticized|condemned|denounced"
    r"|applauded|commended|blamed"
    r"|honoured|honored|celebrated|saluted"
    r"|adopted|favoured|favored|preferred"
    r"|inspired|motivated|persuaded|convinced"
    r"|assured|reassured|comforted|consoled"
    r"|rewarded|embraced|authorised|allowed"
    r"|recognised|recognized|acknowledged|appreciated"
    r"|valued|cherished|admired|respected"
    r"|revered|idolised|idolized"
    r"|esteemed|glorified|exalted|venerated"
    r"|worshipped|worshiped|treasured|prized"
    r"|adored|lauded|acclaimed|extolled|hailed"
    r"|sanctified|deified|lionized|lionised"
    r"|beatified|canonized|canonised|immortalized"
    r"|immortalised|enshrined|apotheosized|apotheosised"
    r"|blessed|hallowed|consecrated"
    r"|anointed|enthroned|crowned|knighted"
    r"|ennobled|elevated|uplifted|magnified"
    r"|laurelled|laureled|garlanded|feted"
    r"|toasted|cheered|sainted|martyred"
    r"|inducted|initiated|deputized|deputised"
    r"|empowered|entrusted|complimented|flattered"
    r"|bedecked|adorned|decorated|ornamented"
    r"|festooned|wreathed|robed|vested"
    r"|seated|throned"
    r"|garbed|draped|cloaked|mantled"
    r"|capped|hooded|mitred|mitered"
    r"|sceptred|sceptered|credited|invested"
    r"|enrobed|gowned|suited|booted"
    r"|gloved|masked|veiled|shrouded"
    r"|bejewelled|bejeweled|gemmed|pearled"
    r"|spangled|sequined|tasselled|tasseled"
    r"|fringed|laced|ribboned|bowed"
    r"|buttoned|zippered|buckled|belted"
    r"|strapped|collared|cuffed|sleeved"
    r"|skirted|trousered|uniformed|costumed"
    r"|dressed|attired|outfitted|clad"
    r"|hatted|scarfed|mittened|socked"
    r"|shoed|sandaled|slippered|jacketed"
    r"|coated|sweatered|shirted|bloused"
    r"|frocked|aproned|tuxedoed|blazered"
    r"|cardiganed|helmeted|armored|armoured"
    r"|shielded|sworded|speared"
    r"|goggled|monocled|spectacled|wigged"
    r"|turbaned|bonneted|bereted|visored"
    r"|plumed|feathered|furred|leathered"
    r"|silked|velveted|satined|caped"
    r"|shawled|ponchoed|kilted|saried"
    r"|kimonoed|togaed|habited|cowled"
    r"|earringed|necklaced|braceleted|ankleted"
    r"|brooched|badged|medalled|sashed"
    r"|girdled|corseted|petticoated|bloomered"
    r"|knickered|stockinged|tighted|legginged"
    r"|jeaned|shorted"
    r"|ringed|chained|beaded|jeweled"
    r"|jewelled|tiaraed|diademed|coroneted"
    r"|orbbed|tattooed|pierced|dyed"
    r"|bleached|curled|dreadlocked|ponytailed"
    r"|bearded|mustached|moustached|whiskered"
    r"|sideburned|balded|freckled|dimpled"
    r"|scarred|wrinkled|tanned|sunburned"
    r"|frecklefaced|pockmarked|birthmarked|molefaced"
    r"|warty|spotty|blotchy|flushed"
    r"|palefaced|redcheeked|rosycheeked|applecheeked"
    r"|hollowcheeked|sunkeneyed|baggyeyed|blearyeyed"
    r"|redeyed|squintyed|crosseyed|walleyed"
    r"|goateed|stubblefaced|cleanfaced|smoothfaced"
    r"|roughfaced|coarsefaced|finefaced|broadfaced"
    r"|narrowfaced|longfaced|roundfaced|squarefaced"
    r"|ovalfaced|heartfaced|diamondfaced|oblongfaced"
    r"|trianglefaced|pearfaced|eggfaced|moonfaced"
    r"|horsefaced|monkeyfaced|catfaced|dogfaced"
    r"|bignosed|smallnosed|longnosed|shortnosed"
    r"|flatnosed|broadnosed|narrownosed|sharpnosed"
    r"|hookednosed|snubnosed|pointynosed|buttonnosed"
    r"|bulbousnosed|crookednosed|straightnosed|upturnednosed"
    r"|downturnednosed|romannosed|greeknosed|pugnosed"
    r"|saddlenosed|beaknosed|hawknosed|skijumpnosed"
    r"|bigeared|smalleared|longeared|shorteared"
    r"|flateared|roundeared|pointedeared|droopyeared"
    r"|floppyeared|stickouteared|cauliflowereared|batteared"
    r"|mouseeared|donkeyeared|rabbiteared|dogeared"
    r"|cateared|pigeared|coweared|horseeared"
    r"|monkeyeared|elfeared|pixieeared|goblineared"
    r"|bigmouthed|smallmouthed|widemouthed|narrowmouthed"
    r"|fullmouthed|thinmouthed|broadmouthed|largemouthed"
    r"|loudmouthed|foulmouthed|pottymouthed|mealymouthed"
    r"|tightmouthed|openmouthed|closemouthed|drymouthed"
    r"|cottonmouthed|frothmouthed|foammouthed|honeymouthed"
    r"|sweetmouthed|bittermouthed|fishmouthed|frogmouthed"
    r"|biglipped|smalllipped|fulllipped|thinlipped"
    r"|thicklipped|widelipped|narrowlipped|broadlipped"
    r"|longlipped|shortlipped|redlipped|pinklipped"
    r"|palelipped|darklipped|drylipped|wetlipped"
    r"|softlipped|hardlipped|looselipped|tightlipped"
    r"|openlipped|closedlipped|bluelipped|whitelipped"
    r"|bigtoothed|smalltoothed|longtoothed|shorttoothed"
    r"|sharptoothed|blunttoothed|crookedtoothed|straighttoothed"
    r"|gappedtoothed|bucktoothed|snaggletoothed|goldtoothed"
    r"|silvertoothed|irontoothed|steeltoothed|woodentoothed"
    r"|whitetoothed|yellowtoothed|blacktoothed|rottentoothed"
    r"|missingtoothed|crowdedtoothed|spacedtoothed|eventoothed"
    r"|bigchinned|smallchinned|longchinned|shortchinned"
    r"|squarechinned|roundchinned|pointedchinned|doublechinned"
    r"|cleftchinned|dimpledchinned|firmchinned|weakchinned"
    r"|strongchinned|broadchinned|narrowchinned|smoothchinned"
    r"|roughchinned|hairychinned|beardedchinned|cleancutchinned"
    r"|juttingchinned|recedingchinned|prominentchinned|stubblychinned"
    r"|bigjawed|smalljawed|longjawed|shortjawed"
    r"|squarejawed|roundjawed|pointedjawed|strongjawed"
    r"|weakjawed|firmjawed|broadjawed|narrowjawed"
    r"|heavyjawed|lightjawed|thickjawed|thinjawed"
    r"|widejawed|juttingjawed|recedingjawed|prominentjawed"
    r"|lanternjawed|ironjawed|steeljawed|slackjawed"
    r"|bignecked|smallnecked|longnecked|shortnecked"
    r"|squarenecked|roundnecked|pointednecked|strongnecked"
    r"|weaknecked|firmnecked|broadnecked|narrownecked"
    r"|heavynecked|lightnecked|thicknecked|thinnecked"
    r"|widenecked|juttingnecked|recedingnecked|prominentnecked"
    r"|lanternnecked|ironnecked|steelnecked|slacknecked"
    r"|bigbrowed|smallbrowed|longbrowed|shortbrowed"
    r"|squarebrowed|roundbrowed|pointedbrowed|strongbrowed"
    r"|weakbrowed|firmbrowed|broadbrowed|narrowbrowed"
    r"|heavybrowed|lightbrowed|thickbrowed|thinbrowed"
    r"|widebrowed|juttingbrowed|recedingbrowed|prominentbrowed"
    r"|lanternbrowed|ironbrowed|steelbrowed|slackbrowed"
    r"|bigcheeked|smallcheeked|longcheeked|shortcheeked"
    r"|squarecheeked|roundcheeked|pointedcheeked|strongcheeked"
    r"|weakcheeked|firmcheeked|broadcheeked|narrowcheeked"
    r"|heavycheeked|lightcheeked|thickcheeked|thincheeked"
    r"|widecheeked|juttingcheeked|recedingcheeked|prominentcheeked"
    r"|lanterncheeked|ironcheeked|steelcheeked|slackcheeked"
    r"|bigforeheaded|smallforeheaded|longforeheaded|shortforeheaded"
    r"|squareforeheaded|roundforeheaded|pointedforeheaded|strongforeheaded"
    r"|weakforeheaded|firmforeheaded|broadforeheaded|narrowforeheaded"
    r"|heavyforeheaded|lightforeheaded|thickforeheaded|thinforeheaded"
    r"|wideforeheaded|juttingforeheaded|recedingforeheaded|prominentforeheaded"
    r"|lanternforeheaded|ironforeheaded|steelforeheaded|slackforeheaded"
    r"|bigeyed|smalleyed|longeyed|shorteyed"
    r"|squareeyed|roundeyed|pointedeyed|strongeyed"
    r"|weakeyed|firmeyed|broadeyed|narroweyed"
    r"|heavyeyed|lighteyed|thickeyed|thineyed"
    r"|wideeyed|juttingeyed|recedingeyed|prominenteyed"
    r"|lanterneyed|ironeyed|steeleyed|slackeyed"
    r"|bigheaded|smallheaded|longheaded|shortheaded"
    r"|squareheaded|roundheaded|pointedheaded|strongheaded"
    r"|weakheaded|firmheaded|broadheaded|narrowheaded"
    r"|heavyheaded|lightheaded|thickheaded|thinheaded"
    r"|wideheaded|juttingheaded|recedingheaded|prominentheaded"
    r"|lanternheaded|ironheaded|steelheaded|slackheaded"
    r"|bighaired|smallhaired|longhaired|shorthaired"
    r"|squarehaired|roundhaired|pointedhaired|stronghaired"
    r"|weakhaired|firmhaired|broadhaired|narrowhaired"
    r"|heavyhaired|lighthaired|thickhaired|thinhaired"
    r"|widehaired|juttinghaired|recedinghaired|prominenthaired"
    r"|lanternhaired|ironhaired|steelhaired|slackhaired"
    r"|bigtongued|smalltongued|longtongued|shorttongued"
    r"|squaretongued|roundtongued|pointedtongued|strongtongued"
    r"|weaktongued|firmtongued|broadtongued|narrowtongued"
    r"|heavytongued|lighttongued|thicktongued|thintongued"
    r"|widetongued|juttingtongued|recedingtongued|prominenttongued"
    r"|lanterntongued|irontongued|steeltongued|slacktongued"
    r"|bigskinned|smallskinned|longskinned|shortskinned"
    r"|squareskinned|roundskinned|pointedskinned|strongskinned"
    r"|weakskinned|firmskinned|broadskinned|narrowskinned"
    r"|heavyskinned|lightskinned|thickskinned|thinskinned"
    r"|wideskinned|juttingskinned|recedingskinned|prominentskinned"
    r"|lanternskinned|ironskinned|steelskinned|slackskinned"
    r"|bigbodied|smallbodied|longbodied|shortbodied"
    r"|squarebodied|roundbodied|pointedbodied|strongbodied"
    r"|weakbodied|firmbodied|broadbodied|narrowbodied"
    r"|heavybodied|lightbodied|thickbodied|thinbodied"
    r"|widebodied|juttingbodied|recedingbodied|prominentbodied"
    r"|lanternbodied|ironbodied|steelbodied|slackbodied"
    r"|bigchested|smallchested|longchested|shortchested"
    r"|squarechested|roundchested|pointedchested|strongchested"
    r"|weakchested|firmchested|broadchested|narrowchested"
    r"|heavychested|lightchested|thickchested|thinchested"
    r"|widechested|juttingchested|recedingchested|prominentchested"
    r"|lanternchested|ironchested|steelchested|slackchested"
    r"|bigshouldered|smallshouldered|longshouldered|shortshouldered"
    r"|squareshouldered|roundshouldered|pointedshouldered|strongshouldered"
    r"|weakshouldered|firmshouldered|broadshouldered|narrowshouldered"
    r"|heavyshouldered|lightshouldered|thickshouldered|thinshouldered"
    r"|wideshouldered|juttingshouldered|recedingshouldered|prominentshouldered"
    r"|lanternshouldered|ironshouldered|steelshouldered|slackshouldered"
    r"|bigarmed|smallarmed|longarmed|shortarmed"
    r"|squarearmed|roundarmed|pointedarmed|strongarmed"
    r"|weakarmed|firmarmed|broadarmed|narrowarmed"
    r"|heavyarmed|lightarmed|thickarmed|thinarmed"
    r"|widearmed|juttingarmed|recedingarmed|prominentarmed"
    r"|lanternarmed|ironarmed|steelarmed|slackarmed"
    r"|biglegged|smalllegged|longlegged|shortlegged"
    r"|squarelegged|roundlegged|pointedlegged|stronglegged"
    r"|weaklegged|firmlegged|broadlegged|narrowlegged"
    r"|heavylegged|lightlegged|thicklegged|thinlegged"
    r"|widelegged|juttinglegged|recedinglegged|prominentlegged"
    r"|lanternlegged|ironlegged|steellegged|slacklegged"
    r"|bighearted|smallhearted|longhearted|shorthearted"
    r"|squarehearted|roundhearted|pointedhearted|stronghearted"
    r"|weakhearted|firmhearted|broadhearted|narrowhearted"
    r"|heavyhearted|lighthearted|thickhearted|thinhearted"
    r"|widehearted|juttinghearted|recedinghearted|prominenthearted"
    r"|lanternhearted|ironhearted|steelhearted|slackhearted"
    r"|bighanded|smallhanded|longhanded|shorthanded"
    r"|squarehanded|roundhanded|pointedhanded|stronghanded"
    r"|weakhanded|firmhanded|broadhanded|narrowhanded"
    r"|heavyhanded|lighthanded|thickhanded|thinhanded"
    r"|widehanded|juttinghanded|recedinghanded|prominenthanded"
    r"|lanternhanded|ironhanded|steelhanded|slackhanded"
    r"|bigbacked|smallbacked|longbacked|shortbacked"
    r"|squarebacked|roundbacked|pointedbacked|strongbacked"
    r"|weakbacked|firmbacked|broadbacked|narrowbacked"
    r"|heavybacked|lightbacked|thickbacked|thinbacked"
    r"|widebacked|juttingbacked|recedingbacked|prominentbacked"
    r"|lanternbacked|ironbacked|steelbacked|slackbacked"
    r"|bigfooted|smallfooted|longfooted|shortfooted"
    r"|squarefooted|roundfooted|pointedfooted|strongfooted"
    r"|weakfooted|firmfooted|broadfooted|narrowfooted"
    r"|heavyfooted|lightfooted|thickfooted|thinfooted"
    r"|widefooted|juttingfooted|recedingfooted|prominentfooted"
    r"|lanternfooted|ironfooted|steelfooted|slackfooted"
    r"|bigbellied|smallbellied|longbellied|shortbellied"
    r"|squarebellied|roundbellied|pointedbellied|strongbellied"
    r"|weakbellied|firmbellied|broadbellied|narrowbellied"
    r"|heavybellied|lightbellied|thickbellied|thinbellied"
    r"|widebellied|juttingbellied|recedingbellied|prominentbellied"
    r"|lanternbellied|ironbellied|steelbellied|slackbellied"
    r"|bigboned|smallboned|longboned|shortboned"
    r"|squareboned|roundboned|pointedboned|strongboned"
    r"|weakboned|firmboned|broadboned|narrowboned"
    r"|heavyboned|lightboned|thickboned|thinboned"
    r"|wideboned|juttingboned|recedingboned|prominentboned"
    r"|lanternboned|ironboned|steelboned|slackboned"
    r"|bigblooded|smallblooded|longblooded|shortblooded"
    r"|squareblooded|roundblooded|pointedblooded|strongblooded"
    r"|weakblooded|firmblooded|broadblooded|narrowblooded"
    r"|heavyblooded|lightblooded|thickblooded|thinblooded"
    r"|wideblooded|juttingblooded|recedingblooded|prominentblooded"
    r"|lanternblooded|ironblooded|steelblooded|slackblooded"
    r"|bigfaced|smallfaced|longfaced|shortfaced"
    r"|squarefaced|roundfaced|pointedfaced|strongfaced"
    r"|weakfaced|firmfaced|broadfaced|narrowfaced"
    r"|heavyfaced|lightfaced|thickfaced|thinfaced"
    r"|widefaced|juttingfaced|recedingfaced|prominentfaced"
    r"|lanternfaced|ironfaced|steelfaced|slackfaced"
    r"|heavychinned|lightchinned|thickchinned|thinchinned"
    r"|widechinned|lanternchinned|ironchinned|steelchinned"
    r"|slackchinned"
    r"|squarenosed|roundnosed|pointednosed|strongnosed"
    r"|weaknosed|firmnosed|heavynosed|lightnosed"
    r"|thicknosed|thinnosed|widenosed|juttingnosed"
    r"|recedingnosed|prominentnosed|lanternnosed|ironnosed"
    r"|steelnosed|slacknosed"
    r"|slacknosed"
    r"|squarelipped|roundlipped|pointedlipped|stronglipped"
    r"|weaklipped|firmlipped|heavylipped|lightlipped"
    r"|juttinglipped|recedinglipped|prominentlipped|lanternlipped"
    r"|ironlipped|steellipped|slacklipped"
    r"|slacklipped"
    r"|squaretoothed|roundtoothed|pointedtoothed|strongtoothed"
    r"|weaktoothed|firmtoothed|broadtoothed|narrowtoothed"
    r"|heavytoothed|lighttoothed|thicktoothed|thintoothed"
    r"|widetoothed|juttingtoothed|recedingtoothed|prominenttoothed"
    r"|lanterntoothed|slacktoothed"
    r"|slacktoothed"
    r"|squareeared|strongeared|weakeared|firmeared"
    r"|broadeared|narroweared|heavyeared|lighteared"
    r"|thickeared|thineared|wideeared|juttingeared"
    r"|recedingeared|prominenteared|lanterneared|ironeared"
    r"|steeleared|slackeared|longmouthed|shortmouthed"
    r"|squaremouthed|roundmouthed|pointedmouthed|strongmouthed"
    r"|weakmouthed|firmmouthed|heavymouthed|lightmouthed"
    r"|thickmouthed|juttingmouthed|recedingmouthed|prominentmouthed"
    r"|lanternmouthed|ironmouthed|steelmouthed|slackmouthed"
    r"|slackmouthed"
    r"|bigwristed|smallwristed|longwristed|shortwristed"
    r"|squarewristed|roundwristed|pointedwristed|strongwristed"
    r"|weakwristed|firmwristed|broadwristed|narrowwristed"
    r"|heavywristed|lightwristed|thickwristed|thinwristed"
    r"|widewristed|juttingwristed|recedingwristed|prominentwristed"
    r"|lanternwristed|ironwristed|steelwristed|slackwristed"
    r"|bigankled|smallankled|longankled|shortankled"
    r"|squareankled|roundankled|pointedankled|strongankled"
    r"|weakankled|firmankled|broadankled|narrowankled"
    r"|heavyankled|lightankled|thickankled|thinankled"
    r"|wideankled|juttingankled|recedingankled|prominentankled"
    r"|lanternankled|ironankled|steelankled|slackankled"
    r"|slackankled"
    r"|bigelbowed|smallelbowed|longelbowed|shortelbowed"
    r"|squareelbowed|roundelbowed|pointedelbowed|strongelbowed"
    r"|weakelbowed|firmelbowed|broadelbowed|narrowelbowed"
    r"|heavyelbowed|lightelbowed|thickelbowed|thinelbowed"
    r"|wideelbowed|juttingelbowed|recedingelbowed|prominentelbowed"
    r"|lanternelbowed|ironelbowed|steelelbowed|slackelbowed"
    r"|bigkneed|smallkneed|longkneed|shortkneed"
    r"|squarekneed|roundkneed|pointedkneed|strongkneed"
    r"|weakkneed|firmkneed|broadkneed|narrowkneed"
    r"|heavykneed|lightkneed|thickkneed|thinkneed"
    r"|widekneed|juttingkneed|recedingkneed|prominentkneed"
    r"|lanternkneed|ironkneed|steelkneed|slackkneed"
    r"|slackkneed"
    r"|bighipped|smallhipped|longhipped|shorthipped"
    r"|squarehipped|roundhipped|pointedhipped|stronghipped"
    r"|weakhipped|firmhipped|broadhipped|narrowhipped"
    r"|heavyhipped|lighthipped|thickhipped|thinhipped"
    r"|widehipped|juttinghipped|recedinghipped|prominenthipped"
    r"|lanternhipped|ironhipped|steelhipped|slackhipped"
    r"|bigwaisted|smallwaisted|longwaisted|shortwaisted"
    r"|squarewaisted|roundwaisted|pointedwaisted|strongwaisted"
    r"|weakwaisted|firmwaisted|broadwaisted|narrowwaisted"
    r"|heavywaisted|lightwaisted|thickwaisted|thinwaisted"
    r"|widewaisted|juttingwaisted|recedingwaisted|prominentwaisted"
    r"|lanternwaisted|ironwaisted|steelwaisted|slackwaisted"
    r"|slackwaisted"
    r"|bigfingered|smallfingered|longfingered|shortfingered"
    r"|squarefingered|roundfingered|pointedfingered|strongfingered"
    r"|weakfingered|firmfingered|broadfingered|narrowfingered"
    r"|heavyfingered|lightfingered|thickfingered|thinfingered"
    r"|widefingered|juttingfingered|recedingfingered|prominentfingered"
    r"|lanternfingered|ironfingered|steelfingered|slackfingered"
    r"|bigtoed|smalltoed|longtoed|shorttoed"
    r"|squaretoed|roundtoed|pointedtoed|strongtoed"
    r"|weaktoed|firmtoed|broadtoed|narrowtoed"
    r"|heavytoed|lighttoed|thicktoed|thintoed"
    r"|widetoed|juttingtoed|recedingtoed|prominenttoed"
    r"|lanterntoed|irontoed|steeltoed|slacktoed"
    r"|slacktoed"
    r"|bigthighed|smallthighed|longthighed|shortthighed"
    r"|squarethighed|roundthighed|pointedthighed|strongthighed"
    r"|weakthighed|firmthighed|broadthighed|narrowthighed"
    r"|heavythighed|lightthighed|thickthighed|thinthighed"
    r"|widethighed|juttingthighed|recedingthighed|prominentthighed"
    r"|lanternthighed|ironthighed|steelthighed|slackthighed"
    r"|bigcalved|smallcalved|longcalved|shortcalved"
    r"|squarecalved|roundcalved|pointedcalved|strongcalved"
    r"|weakcalved|firmcalved|broadcalved|narrowcalved"
    r"|heavycalved|lightcalved|thickcalved|thincalved"
    r"|widecalved|juttingcalved|recedingcalved|prominentcalved"
    r"|lanterncalved|ironcalved|steelcalved"
    r"|slackcalved"
    r"|bigshinned|smallshinned|longshinned|shortshinned"
    r"|squareshinned|roundshinned|pointedshinned|strongshinned"
    r"|weakshinned|firmshinned|broadshinned|narrowshinned"
    r"|heavyshinned|lightshinned|thickshinned|thinshinned"
    r"|wideshinned|juttingshinned|recedingshinned|prominentshinned"
    r"|lanternshinned|ironshinned|steelshinned|slackshinned"
    r"|bigheeled|smallheeled|longheeled|shortheeled"
    r"|squareheeled|roundheeled|pointedheeled|strongheeled"
    r"|weakheeled|firmheeled|broadheeled|narrowheeled"
    r"|heavyheeled|lightheeled|thickheeled|thinheeled"
    r"|wideheeled|juttingheeled|recedingheeled|prominentheeled"
    r"|lanternheeled|ironheeled|steelheeled"
    r"|slackheeled"
    r"|bigsoled|smallsoled|longsoled|shortsoled"
    r"|squaresoled|roundsoled|pointedsoled|strongsoled"
    r"|weaksoled|firmsoled|broadsoled|narrowsoled"
    r"|heavysoled|lightsoled|thicksoled|thinsoled"
    r"|widesoled|juttingsoled|recedingsoled|prominentsoled"
    r"|lanternsoled|ironsoled|steelsoled|slacksoled"
    r"|bigpalmed|smallpalmed|longpalmed|shortpalmed"
    r"|squarepalmed|roundpalmed|pointedpalmed|strongpalmed"
    r"|weakpalmed|firmpalmed|broadpalmed|narrowpalmed"
    r"|heavypalmed|lightpalmed|thickpalmed|thinpalmed"
    r"|widepalmed|juttingpalmed|recedingpalmed|prominentpalmed"
    r"|lanternpalmed|ironpalmed|steelpalmed|slackpalmed"
    r"|bigknuckled|smallknuckled|longknuckled|shortknuckled"
    r"|squareknuckled|roundknuckled|pointedknuckled|strongknuckled"
    r"|weakknuckled|firmknuckled|broadknuckled|narrowknuckled"
    r"|heavyknuckled|lightknuckled|thickknuckled|thinknuckled"
    r"|wideknuckled|juttingknuckled|recedingknuckled|prominentknuckled"
    r"|lanternknuckled|ironknuckled|steelknuckled|slackknuckled"
    r"|bigjointed|smalljointed|longjointed|shortjointed"
    r"|squarejointed|roundjointed|pointedjointed|strongjointed"
    r"|weakjointed|firmjointed|broadjointed|narrowjointed"
    r"|heavyjointed|lightjointed|thickjointed|thinjointed"
    r"|widejointed|juttingjointed|recedingjointed|prominentjointed"
    r"|lanternjointed|ironjointed|steeljointed|slackjointed"
    r"|bigmuscled|smallmuscled|longmuscled|shortmuscled"
    r"|squaremuscled|roundmuscled|pointedmuscled|strongmuscled"
    r"|weakmuscled|firmmuscled|broadmuscled|narrowmuscled"
    r"|heavymuscled|lightmuscled|thickmuscled|thinmuscled"
    r"|widemuscled|juttingmuscled|recedingmuscled|prominentmuscled"
    r"|lanternmuscled|ironmuscled|steelmuscled|slackmuscled"
    r"|bigsinewed|smallsinewed|longsinewed|shortsinewed"
    r"|squaresinewed|roundsinewed|pointedsinewed|strongsinewed"
    r"|weaksinewed|firmsinewed|broadsinewed|narrowsinewed"
    r"|heavysinewed|lightsinewed|thicksinewed|thinsinewed"
    r"|widesinewed|juttingsinewed|recedingsinewed|prominentsinewed"
    r"|lanternsinewed|ironsinewed|steelsinewed|slacksinewed"
    r"|bigveined|smallveined|longveined|shortveined"
    r"|squareveined|roundveined|pointedveined|strongveined"
    r"|weakveined|firmveined|broadveined|narrowveined"
    r"|heavyveined|lightveined|thickveined|thinveined"
    r"|wideveined|juttingveined|recedingveined|prominentveined"
    r"|lanternveined|ironveined|steelveined|slackveined"
    r"|bigtendoned|smalltendoned|longtendoned|shorttendoned"
    r"|squaretendoned|roundtendoned|pointedtendoned|strongtendoned"
    r"|weaktendoned|firmtendoned|broadtendoned|narrowtendoned"
    r"|heavytendoned|lighttendoned|thicktendoned|thintendoned"
    r"|widetendoned|juttingtendoned|recedingtendoned|prominenttendoned"
    r"|lanterntendoned|irontendoned|steeltendoned|slacktendoned"
    r"|bignerved|smallnerved|longnerved|shortnerved"
    r"|squarenerved|roundnerved|pointednerved|strongnerved"
    r"|weaknerved|firmnerved|broadnerved|narrownerved"
    r"|heavynerved|lightnerved|thicknerved|thinnerved"
    r"|widenerved|juttingnerved|recedingnerved|prominentnerved"
    r"|lanternnerved|ironnerved|steelnerved|slacknerved"
    r"|bigarteried|smallarteried|longarteried|shortarteried"
    r"|squarearteried|roundarteried|pointedarteried|strongarteried"
    r"|weakarteried|firmarteried|broadarteried|narrowarteried"
    r"|heavyarteried|lightarteried|thickarteried|thinarteried"
    r"|widearteried|juttingarteried|recedingarteried|prominentarteried"
    r"|lanternarteried|ironarteried|steelarteried|slackarteried"
    r"|bigligamented|smallligamented|longligamented|shortligamented"
    r"|squareligamented|roundligamented|pointedligamented|strongligamented"
    r"|weakligamented|firmligamented|broadligamented|narrowligamented"
    r"|heavyligamented|lightligamented|thickligamented|thinligamented"
    r"|wideligamented|juttingligamented|recedingligamented|prominentligamented"
    r"|lanternligamented|ironligamented|steelligamented|slackligamented"
    r"|bigcartilaged|smallcartilaged|longcartilaged|shortcartilaged"
    r"|squarecartilaged|roundcartilaged|pointedcartilaged|strongcartilaged"
    r"|weakcartilaged|firmcartilaged|broadcartilaged|narrowcartilaged"
    r"|heavycartilaged|lightcartilaged|thickcartilaged|thincartilaged"
    r"|widecartilaged|juttingcartilaged|recedingcartilaged|prominentcartilaged"
    r"|lanterncartilaged|ironcartilaged|steelcartilaged|slackcartilaged"
    r"|bigfleshed|smallfleshed|longfleshed|shortfleshed"
    r"|squarefleshed|roundfleshed|pointedfleshed|strongfleshed"
    r"|weakfleshed|firmfleshed|broadfleshed|narrowfleshed"
    r"|heavyfleshed|lightfleshed|thickfleshed|thinfleshed"
    r"|widefleshed|juttingfleshed|recedingfleshed|prominentfleshed"
    r"|lanternfleshed|ironfleshed|steelfleshed|slackfleshed"
    r"|bigribbed|smallribbed|longribbed|shortribbed"
    r"|squareribbed|roundribbed|pointedribbed|strongribbed"
    r"|weakribbed|firmribbed|broadribbed|narrowribbed"
    r"|heavyribbed|lightribbed|thickribbed|thinribbed"
    r"|wideribbed|juttingribbed|recedingribbed|prominentribbed"
    r"|lanternribbed|ironribbed|steelribbed|slackribbed"
    r"|bigspined|smallspined|longspined|shortspined"
    r"|squarespined|roundspined|pointedspined|strongspined"
    r"|weakspined|firmspined|broadspined|narrowspined"
    r"|heavyspined|lightspined|thickspined|thinspined"
    r"|widespined|juttingspined|recedingspined|prominentspined"
    r"|lanternspined|ironspined|steelspined|slackspined"
    r"|bignailed|smallnailed|longnailed|shortnailed"
    r"|squarenailed|roundnailed|pointednailed|strongnailed"
    r"|weaknailed|firmnailed|broadnailed|narrownailed"
    r"|heavynailed|lightnailed|thicknailed|thinnailed"
    r"|widenailed|juttingnailed|recedingnailed|prominentnailed"
    r"|lanternnailed|ironnailed|steelnailed|slacknailed"
    r"|bigbearded|smallbearded|longbearded|shortbearded"
    r"|squarebearded|roundbearded|pointedbearded|strongbearded"
    r"|weakbearded|firmbearded|broadbearded|narrowbearded"
    r"|heavybearded|lightbearded|thickbearded|thinbearded"
    r"|widebearded|juttingbearded|recedingbearded|prominentbearded"
    r"|lanternbearded|ironbearded|steelbearded|slackbearded"
    r"|bigmoustached|smallmoustached|longmoustached|shortmoustached"
    r"|squaremoustached|roundmoustached|pointedmoustached|strongmoustached"
    r"|weakmoustached|firmmoustached|broadmoustached|narrowmoustached"
    r"|heavymoustached|lightmoustached|thickmoustached|thinmoustached"
    r"|widemoustached|juttingmoustached|recedingmoustached|prominentmoustached"
    r"|lanternmoustached|ironmoustached|steelmoustached|slackmoustached"
    r"|bigwhiskered|smallwhiskered|longwhiskered|shortwhiskered"
    r"|squarewhiskered|roundwhiskered|pointedwhiskered|strongwhiskered"
    r"|weakwhiskered|firmwhiskered|broadwhiskered|narrowwhiskered"
    r"|heavywhiskered|lightwhiskered|thickwhiskered|thinwhiskered"
    r"|widewhiskered|juttingwhiskered|recedingwhiskered|prominentwhiskered"
    r"|lanternwhiskered|ironwhiskered|steelwhiskered|slackwhiskered"
    r"|bigsideburned|smallsideburned|longsideburned|shortsideburned"
    r"|squaresideburned|roundsideburned|pointedsideburned|strongsideburned"
    r"|weaksideburned|firmsideburned|broadsideburned|narrowsideburned"
    r"|heavysideburned|lightsideburned|thicksideburned|thinsideburned"
    r"|widesideburned|juttingsideburned|recedingsideburned|prominentsideburned"
    r"|lanternsideburned|ironsideburned|steelsideburned|slacksideburned"
    r"|biggoateed|smallgoateed|longgoateed|shortgoateed"
    r"|squaregoateed|roundgoateed|pointedgoateed|stronggoateed"
    r"|weakgoateed|firmgoateed|broadgoateed|narrowgoateed"
    r"|heavygoateed|lightgoateed|thickgoateed|thingoateed"
    r"|widegoateed|juttinggoateed|recedinggoateed|prominentgoateed"
    r"|lanterngoateed|irongoateed|steelgoateed|slackgoateed"
    r"|bigstubbled|smallstubbled|longstubbled|shortstubbled"
    r"|squarestubbled|roundstubbled|pointedstubbled|strongstubbled"
    r"|weakstubbled|firmstubbled|broadstubbled|narrowstubbled"
    r"|heavystubbled|lightstubbled|thickstubbled|thinstubbled"
    r"|widestubbled|juttingstubbled|recedingstubbled|prominentstubbled"
    r"|lanternstubbled|ironstubbled|steelstubbled|slackstubbled"
    r"|bigmustached|smallmustached|longmustached|shortmustached"
    r"|squaremustached|roundmustached|pointedmustached|strongmustached"
    r"|weakmustached|firmmustached|broadmustached|narrowmustached"
    r"|heavymustached|lightmustached|thickmustached|thinmustached"
    r"|widemustached|juttingmustached|recedingmustached|prominentmustached"
    r"|lanternmustached|ironmustached|steelmustached|slackmustached"
    r"|bigshaven|smallshaven|longshaven|shortshaven"
    r"|squareshaven|roundshaven|pointedshaven|strongshaven"
    r"|weakshaven|firmshaven|broadshaven|narrowshaven"
    r"|heavyshaven|lightshaven|thickshaven|thinshaven"
    r"|wideshaven|juttingshaven|recedingshaven|prominentshaven"
    r"|lanternshaven|ironshaven|steelshaven|slackshaven"
    r"|bigbeardless|smallbeardless|longbeardless|shortbeardless"
    r"|squarebeardless|roundbeardless|pointedbeardless|strongbeardless"
    r"|weakbeardless|firmbeardless|broadbeardless|narrowbeardless"
    r"|heavybeardless|lightbeardless|thickbeardless|thinbeardless"
    r"|widebeardless|juttingbeardless|recedingbeardless|prominentbeardless"
    r"|lanternbeardless|ironbeardless|steelbeardless|slackbeardless"
    r"|bigclean-shaven|smallclean-shaven|longclean-shaven|shortclean-shaven"
    r"|squareclean-shaven|roundclean-shaven|pointedclean-shaven|strongclean-shaven"
    r"|weakclean-shaven|firmclean-shaven|broadclean-shaven|narrowclean-shaven"
    r"|heavyclean-shaven|lightclean-shaven|thickclean-shaven|thinclean-shaven"
    r"|wideclean-shaven|juttingclean-shaven|recedingclean-shaven|prominentclean-shaven"
    r"|lanternclean-shaven|ironclean-shaven|steelclean-shaven|slackclean-shaven"
    r"|bigstacheless|smallstacheless|longstacheless|shortstacheless"
    r"|squarestacheless|roundstacheless|pointedstacheless|strongstacheless"
    r"|weakstacheless|firmstacheless|broadstacheless|narrowstacheless"
    r"|heavystacheless|lightstacheless|thickstacheless|thinstacheless"
    r"|widestacheless|juttingstacheless|recedingstacheless|prominentstacheless"
    r"|lanternstacheless|ironstacheless|steelstacheless|slackstacheless"
    r"|bigwhiskerless|smallwhiskerless|longwhiskerless|shortwhiskerless"
    r"|squarewhiskerless|roundwhiskerless|pointedwhiskerless|strongwhiskerless"
    r"|weakwhiskerless|firmwhiskerless|broadwhiskerless|narrowwhiskerless"
    r"|heavywhiskerless|lightwhiskerless|thickwhiskerless|thinwhiskerless"
    r"|widewhiskerless|juttingwhiskerless|recedingwhiskerless|prominentwhiskerless"
    r"|lanternwhiskerless|ironwhiskerless|steelwhiskerless|slackwhiskerless"
    r"|bigmustacheless|smallmustacheless|longmustacheless|shortmustacheless"
    r"|squaremustacheless|roundmustacheless|pointedmustacheless|strongmustacheless"
    r"|weakmustacheless|firmmustacheless|broadmustacheless|narrowmustacheless"
    r"|heavymustacheless|lightmustacheless|thickmustacheless|thinmustacheless"
    r"|widemustacheless|juttingmustacheless|recedingmustacheless|prominentmustacheless"
    r"|lanternmustacheless|ironmustacheless|steelmustacheless|slackmustacheless"
    r"|bigsmooth-cheeked|smallsmooth-cheeked|longsmooth-cheeked|shortsmooth-cheeked"
    r"|squaresmooth-cheeked|roundsmooth-cheeked|pointedsmooth-cheeked|strongsmooth-cheeked"
    r"|weaksmooth-cheeked|firmsmooth-cheeked|broadsmooth-cheeked|narrowsmooth-cheeked"
    r"|heavysmooth-cheeked|lightsmooth-cheeked|thicksmooth-cheeked|thinsmooth-cheeked"
    r"|widesmooth-cheeked|juttingsmooth-cheeked|recedingsmooth-cheeked|prominentsmooth-cheeked"
    r"|lanternsmooth-cheeked|ironsmooth-cheeked|steelsmooth-cheeked|slacksmooth-cheeked"
    r"|bigbare-cheeked|smallbare-cheeked|longbare-cheeked|shortbare-cheeked"
    r"|squarebare-cheeked|roundbare-cheeked|pointedbare-cheeked|strongbare-cheeked"
    r"|weakbare-cheeked|firmbare-cheeked|broadbare-cheeked|narrowbare-cheeked"
    r"|heavybare-cheeked|lightbare-cheeked|thickbare-cheeked|thinbare-cheeked"
    r"|widebare-cheeked|juttingbare-cheeked|recedingbare-cheeked|prominentbare-cheeked"
    r"|lanternbare-cheeked|ironbare-cheeked|steelbare-cheeked|slackbare-cheeked"
    r"|bigrosy-cheeked|smallrosy-cheeked|longrosy-cheeked|shortrosy-cheeked"
    r"|squarerosy-cheeked|roundrosy-cheeked|pointedrosy-cheeked|strongrosy-cheeked"
    r"|weakrosy-cheeked|firmrosy-cheeked|broadrosy-cheeked|narrowrosy-cheeked"
    r"|heavyrosy-cheeked|lightrosy-cheeked|thickrosy-cheeked|thinrosy-cheeked"
    r"|widerosy-cheeked|juttingrosy-cheeked|recedingrosy-cheeked|prominentrosy-cheeked"
    r"|lanternrosy-cheeked|ironrosy-cheeked|steelrosy-cheeked|slackrosy-cheeked"
    r"|bigpale-cheeked|smallpale-cheeked|longpale-cheeked|shortpale-cheeked"
    r"|squarepale-cheeked|roundpale-cheeked|pointedpale-cheeked|strongpale-cheeked"
    r"|weakpale-cheeked|firmpale-cheeked|broadpale-cheeked|narrowpale-cheeked"
    r"|heavypale-cheeked|lightpale-cheeked|thickpale-cheeked|thinpale-cheeked"
    r"|widepale-cheeked|juttingpale-cheeked|recedingpale-cheeked|prominentpale-cheeked"
    r"|lanternpale-cheeked|ironpale-cheeked|steelpale-cheeked|slackpale-cheeked"
    r"|bigflushed-cheeked|smallflushed-cheeked|longflushed-cheeked|shortflushed-cheeked"
    r"|squareflushed-cheeked|roundflushed-cheeked|pointedflushed-cheeked|strongflushed-cheeked"
    r"|weakflushed-cheeked|firmflushed-cheeked|broadflushed-cheeked|narrowflushed-cheeked"
    r"|heavyflushed-cheeked|lightflushed-cheeked|thickflushed-cheeked|thinflushed-cheeked"
    r"|wideflushed-cheeked|juttingflushed-cheeked|recedingflushed-cheeked|prominentflushed-cheeked"
    r"|lanternflushed-cheeked|ironflushed-cheeked|steelflushed-cheeked|slackflushed-cheeked"
    r"|bigsallow-cheeked|smallsallow-cheeked|longsallow-cheeked|shortsallow-cheeked"
    r"|squaresallow-cheeked|roundsallow-cheeked|pointedsallow-cheeked|strongsallow-cheeked"
    r"|weaksallow-cheeked|firmsallow-cheeked|broadsallow-cheeked|narrowsallow-cheeked"
    r"|heavysallow-cheeked|lightsallow-cheeked|thicksallow-cheeked|thinsallow-cheeked"
    r"|widesallow-cheeked|juttingsallow-cheeked|recedingsallow-cheeked|prominentsallow-cheeked"
    r"|lanternsallow-cheeked|ironsallow-cheeked|steelsallow-cheeked|slacksallow-cheeked"
    r"|bigsunken-cheeked|smallsunken-cheeked|longsunken-cheeked|shortsunken-cheeked"
    r"|squaresunken-cheeked|roundsunken-cheeked|pointedsunken-cheeked|strongsunken-cheeked"
    r"|weaksunken-cheeked|firmsunken-cheeked|broadsunken-cheeked|narrowsunken-cheeked"
    r"|heavysunken-cheeked|lightsunken-cheeked|thicksunken-cheeked|thinsunken-cheeked"
    r"|widesunken-cheeked|juttingsunken-cheeked|recedingsunken-cheeked|prominentsunken-cheeked"
    r"|lanternsunken-cheeked|ironsunken-cheeked|steelsunken-cheeked|slacksunken-cheeked"
    r"|bighollow-cheeked|smallhollow-cheeked|longhollow-cheeked|shorthollow-cheeked"
    r"|squarehollow-cheeked|roundhollow-cheeked|pointedhollow-cheeked|stronghollow-cheeked"
    r"|weakhollow-cheeked|firmhollow-cheeked|broadhollow-cheeked|narrowhollow-cheeked"
    r"|heavyhollow-cheeked|lighthollow-cheeked|thickhollow-cheeked|thinhollow-cheeked"
    r"|widehollow-cheeked|juttinghollow-cheeked|recedinghollow-cheeked|prominenthollow-cheeked"
    r"|lanternhollow-cheeked|ironhollow-cheeked|steelhollow-cheeked|slackhollow-cheeked"
    r"|bigfull-cheeked|smallfull-cheeked|longfull-cheeked|shortfull-cheeked"
    r"|squarefull-cheeked|roundfull-cheeked|pointedfull-cheeked|strongfull-cheeked"
    r"|weakfull-cheeked|firmfull-cheeked|broadfull-cheeked|narrowfull-cheeked"
    r"|heavyfull-cheeked|lightfull-cheeked|thickfull-cheeked|thinfull-cheeked"
    r"|widefull-cheeked|juttingfull-cheeked|recedingfull-cheeked|prominentfull-cheeked"
    r"|lanternfull-cheeked|ironfull-cheeked|steelfull-cheeked|slackfull-cheeked"
    r"|bigthin-cheeked|smallthin-cheeked|longthin-cheeked|shortthin-cheeked"
    r"|squarethin-cheeked|roundthin-cheeked|pointedthin-cheeked|strongthin-cheeked"
    r"|weakthin-cheeked|firmthin-cheeked|broadthin-cheeked|narrowthin-cheeked"
    r"|heavythin-cheeked|lightthin-cheeked|thickthin-cheeked|thinthin-cheeked"
    r"|widethin-cheeked|juttingthin-cheeked|recedingthin-cheeked|prominentthin-cheeked"
    r"|lanternthin-cheeked|ironthin-cheeked|steelthin-cheeked|slackthin-cheeked"
    r"|bigchubby-cheeked|smallchubby-cheeked|longchubby-cheeked|shortchubby-cheeked"
    r"|squarechubby-cheeked|roundchubby-cheeked|pointedchubby-cheeked|strongchubby-cheeked"
    r"|weakchubby-cheeked|firmchubby-cheeked|broadchubby-cheeked|narrowchubby-cheeked"
    r"|heavychubby-cheeked|lightchubby-cheeked|thickchubby-cheeked|thinchubby-cheeked"
    r"|widechubby-cheeked|juttingchubby-cheeked|recedingchubby-cheeked|prominentchubby-cheeked"
    r"|lanternchubby-cheeked|ironchubby-cheeked|steelchubby-cheeked|slackchubby-cheeked"
    r"|biggaunt-cheeked|smallgaunt-cheeked|longgaunt-cheeked|shortgaunt-cheeked"
    r"|squaregaunt-cheeked|roundgaunt-cheeked|pointedgaunt-cheeked|stronggaunt-cheeked"
    r"|weakgaunt-cheeked|firmgaunt-cheeked|broadgaunt-cheeked|narrowgaunt-cheeked"
    r"|heavygaunt-cheeked|lightgaunt-cheeked|thickgaunt-cheeked|thingaunt-cheeked"
    r"|widegaunt-cheeked|juttinggaunt-cheeked|recedinggaunt-cheeked|prominentgaunt-cheeked"
    r"|lanterngaunt-cheeked|irongaunt-cheeked|steelgaunt-cheeked|slackgaunt-cheeked"
    r"|bigplump-cheeked|smallplump-cheeked|longplump-cheeked|shortplump-cheeked"
    r"|squareplump-cheeked|roundplump-cheeked|pointedplump-cheeked|strongplump-cheeked"
    r"|weakplump-cheeked|firmplump-cheeked|broadplump-cheeked|narrowplump-cheeked"
    r"|heavyplump-cheeked|lightplump-cheeked|thickplump-cheeked|thinplump-cheeked"
    r"|wideplump-cheeked|juttingplump-cheeked|recedingplump-cheeked|prominentplump-cheeked"
    r"|lanternplump-cheeked|ironplump-cheeked|steelplump-cheeked|slackplump-cheeked"
    r"|biglean-cheeked|smalllean-cheeked|longlean-cheeked|shortlean-cheeked"
    r"|squarelean-cheeked|roundlean-cheeked|pointedlean-cheeked|stronglean-cheeked"
    r"|weaklean-cheeked|firmlean-cheeked|broadlean-cheeked|narrowlean-cheeked"
    r"|heavylean-cheeked|lightlean-cheeked|thicklean-cheeked|thinlean-cheeked"
    r"|widelean-cheeked|juttinglean-cheeked|recedinglean-cheeked|prominentlean-cheeked"
    r"|lanternlean-cheeked|ironlean-cheeked|steellean-cheeked|slacklean-cheeked"
    r"|bigfat-cheeked|smallfat-cheeked|longfat-cheeked|shortfat-cheeked"
    r"|squarefat-cheeked|roundfat-cheeked|pointedfat-cheeked|strongfat-cheeked"
    r"|weakfat-cheeked|firmfat-cheeked|broadfat-cheeked|narrowfat-cheeked"
    r"|heavyfat-cheeked|lightfat-cheeked|thickfat-cheeked|thinfat-cheeked"
    r"|widefat-cheeked|juttingfat-cheeked|recedingfat-cheeked|prominentfat-cheeked"
    r"|lanternfat-cheeked|ironfat-cheeked|steelfat-cheeked|slackfat-cheeked"
    r"|bigskinny-cheeked|smallskinny-cheeked|longskinny-cheeked|shortskinny-cheeked"
    r"|squareskinny-cheeked|roundskinny-cheeked|pointedskinny-cheeked|strongskinny-cheeked"
    r"|weakskinny-cheeked|firmskinny-cheeked|broadskinny-cheeked|narrowskinny-cheeked"
    r"|heavyskinny-cheeked|lightskinny-cheeked|thickskinny-cheeked|thinskinny-cheeked"
    r"|wideskinny-cheeked|juttingskinny-cheeked|recedingskinny-cheeked|prominentskinny-cheeked"
    r"|lanternskinny-cheeked|ironskinny-cheeked|steelskinny-cheeked|slackskinny-cheeked"
    r"|bigbony-cheeked|smallbony-cheeked|longbony-cheeked|shortbony-cheeked"
    r"|squarebony-cheeked|roundbony-cheeked|pointedbony-cheeked|strongbony-cheeked"
    r"|weakbony-cheeked|firmbony-cheeked|broadbony-cheeked|narrowbony-cheeked"
    r"|heavybony-cheeked|lightbony-cheeked|thickbony-cheeked|thinbony-cheeked"
    r"|widebony-cheeked|juttingbony-cheeked|recedingbony-cheeked|prominentbony-cheeked"
    r"|lanternbony-cheeked|ironbony-cheeked|steelbony-cheeked|slackbony-cheeked"
    r"|bigfleshy-cheeked|smallfleshy-cheeked|longfleshy-cheeked|shortfleshy-cheeked"
    r"|squarefleshy-cheeked|roundfleshy-cheeked|pointedfleshy-cheeked|strongfleshy-cheeked"
    r"|weakfleshy-cheeked|firmfleshy-cheeked|broadfleshy-cheeked|narrowfleshy-cheeked"
    r"|heavyfleshy-cheeked|lightfleshy-cheeked|thickfleshy-cheeked|thinfleshy-cheeked"
    r"|widefleshy-cheeked|juttingfleshy-cheeked|recedingfleshy-cheeked|prominentfleshy-cheeked"
    r"|lanternfleshy-cheeked|ironfleshy-cheeked|steelfleshy-cheeked|slackfleshy-cheeked"
    r"|bigpudgy-cheeked|smallpudgy-cheeked|longpudgy-cheeked|shortpudgy-cheeked"
    r"|squarepudgy-cheeked|roundpudgy-cheeked|pointedpudgy-cheeked|strongpudgy-cheeked"
    r"|weakpudgy-cheeked|firmpudgy-cheeked|broadpudgy-cheeked|narrowpudgy-cheeked"
    r"|heavypudgy-cheeked|lightpudgy-cheeked|thickpudgy-cheeked|thinpudgy-cheeked"
    r"|widepudgy-cheeked|juttingpudgy-cheeked|recedingpudgy-cheeked|prominentpudgy-cheeked"
    r"|lanternpudgy-cheeked|ironpudgy-cheeked|steelpudgy-cheeked|slackpudgy-cheeked"
    r"|bigskeletal-cheeked|smallskeletal-cheeked|longskeletal-cheeked|shortskeletal-cheeked"
    r"|squareskeletal-cheeked|roundskeletal-cheeked|pointedskeletal-cheeked|strongskeletal-cheeked"
    r"|weakskeletal-cheeked|firmskeletal-cheeked|broadskeletal-cheeked|narrowskeletal-cheeked"
    r"|heavyskeletal-cheeked|lightskeletal-cheeked|thickskeletal-cheeked|thinskeletal-cheeked"
    r"|wideskeletal-cheeked|juttingskeletal-cheeked|recedingskeletal-cheeked|prominentskeletal-cheeked"
    r"|lanternskeletal-cheeked|ironskeletal-cheeked|steelskeletal-cheeked|slackskeletal-cheeked"
    r"|bigdimpled-cheeked|smalldimpled-cheeked|longdimpled-cheeked|shortdimpled-cheeked"
    r"|squaredimpled-cheeked|rounddimpled-cheeked|pointeddimpled-cheeked|strongdimpled-cheeked"
    r"|weakdimpled-cheeked|firmdimpled-cheeked|broaddimpled-cheeked|narrowdimpled-cheeked"
    r"|heavydimpled-cheeked|lightdimpled-cheeked|thickdimpled-cheeked|thindimpled-cheeked"
    r"|widedimpled-cheeked|juttingdimpled-cheeked|recedingdimpled-cheeked|prominentdimpled-cheeked"
    r"|lanterndimpled-cheeked|irondimpled-cheeked|steeldimpled-cheeked|slackdimpled-cheeked"
    r"|bigfreckled-cheeked|smallfreckled-cheeked|longfreckled-cheeked|shortfreckled-cheeked"
    r"|squarefreckled-cheeked|roundfreckled-cheeked|pointedfreckled-cheeked|strongfreckled-cheeked"
    r"|weakfreckled-cheeked|firmfreckled-cheeked|broadfreckled-cheeked|narrowfreckled-cheeked"
    r"|heavyfreckled-cheeked|lightfreckled-cheeked|thickfreckled-cheeked|thinfreckled-cheeked"
    r"|widefreckled-cheeked|juttingfreckled-cheeked|recedingfreckled-cheeked|prominentfreckled-cheeked"
    r"|lanternfreckled-cheeked|ironfreckled-cheeked|steelfreckled-cheeked|slackfreckled-cheeked"
    r"|bigwrinkled-cheeked|smallwrinkled-cheeked|longwrinkled-cheeked|shortwrinkled-cheeked"
    r"|squarewrinkled-cheeked|roundwrinkled-cheeked|pointedwrinkled-cheeked|strongwrinkled-cheeked"
    r"|weakwrinkled-cheeked|firmwrinkled-cheeked|broadwrinkled-cheeked|narrowwrinkled-cheeked"
    r"|heavywrinkled-cheeked|lightwrinkled-cheeked|thickwrinkled-cheeked|thinwrinkled-cheeked"
    r"|widewrinkled-cheeked|juttingwrinkled-cheeked|recedingwrinkled-cheeked|prominentwrinkled-cheeked"
    r"|lanternwrinkled-cheeked|ironwrinkled-cheeked|steelwrinkled-cheeked|slackwrinkled-cheeked"
    r"|bigscarred-cheeked|smallscarred-cheeked|longscarred-cheeked|shortscarred-cheeked"
    r"|squarescarred-cheeked|roundscarred-cheeked|pointedscarred-cheeked|strongscarred-cheeked"
    r"|weakscarred-cheeked|firmscarred-cheeked|broadscarred-cheeked|narrowscarred-cheeked"
    r"|heavyscarred-cheeked|lightscarred-cheeked|thickscarred-cheeked|thinscarred-cheeked"
    r"|widescarred-cheeked|juttingscarred-cheeked|recedingscarred-cheeked|prominentscarred-cheeked"
    r"|lanternscarred-cheeked|ironscarred-cheeked|steelscarred-cheeked|slackscarred-cheeked"
    r"|bigpimpled-cheeked|smallpimpled-cheeked|longpimpled-cheeked|shortpimpled-cheeked"
    r"|squarepimpled-cheeked|roundpimpled-cheeked|pointedpimpled-cheeked|strongpimpled-cheeked"
    r"|weakpimpled-cheeked|firmpimpled-cheeked|broadpimpled-cheeked|narrowpimpled-cheeked"
    r"|heavypimpled-cheeked|lightpimpled-cheeked|thickpimpled-cheeked|thinpimpled-cheeked"
    r"|widepimpled-cheeked|juttingpimpled-cheeked|recedingpimpled-cheeked|prominentpimpled-cheeked"
    r"|lanternpimpled-cheeked|ironpimpled-cheeked|steelpimpled-cheeked|slackpimpled-cheeked"
    r"|bigspotted-cheeked|smallspotted-cheeked|longspotted-cheeked|shortspotted-cheeked"
    r"|squarespotted-cheeked|roundspotted-cheeked|pointedspotted-cheeked|strongspotted-cheeked"
    r"|weakspotted-cheeked|firmspotted-cheeked|broadspotted-cheeked|narrowspotted-cheeked"
    r"|heavyspotted-cheeked|lightspotted-cheeked|thickspotted-cheeked|thinspotted-cheeked"
    r"|widespotted-cheeked|juttingspotted-cheeked|recedingspotted-cheeked|prominentspotted-cheeked"
    r"|lanternspotted-cheeked|ironspotted-cheeked|steelspotted-cheeked|slackspotted-cheeked"
    r"|bigblotched-cheeked|smallblotched-cheeked|longblotched-cheeked|shortblotched-cheeked"
    r"|squareblotched-cheeked|roundblotched-cheeked|pointedblotched-cheeked|strongblotched-cheeked"
    r"|weakblotched-cheeked|firmblotched-cheeked|broadblotched-cheeked|narrowblotched-cheeked"
    r"|heavyblotched-cheeked|lightblotched-cheeked|thickblotched-cheeked|thinblotched-cheeked"
    r"|wideblotched-cheeked|juttingblotched-cheeked|recedingblotched-cheeked|prominentblotched-cheeked"
    r"|lanternblotched-cheeked|ironblotched-cheeked|steelblotched-cheeked|slackblotched-cheeked"
    r"|bigsunburnt-cheeked|smallsunburnt-cheeked|longsunburnt-cheeked|shortsunburnt-cheeked"
    r"|squaresunburnt-cheeked|roundsunburnt-cheeked|pointedsunburnt-cheeked|strongsunburnt-cheeked"
    r"|weaksunburnt-cheeked|firmsunburnt-cheeked|broadsunburnt-cheeked|narrowsunburnt-cheeked"
    r"|heavysunburnt-cheeked|lightsunburnt-cheeked|thicksunburnt-cheeked|thinsunburnt-cheeked"
    r"|widesunburnt-cheeked|juttingsunburnt-cheeked|recedingsunburnt-cheeked|prominentsunburnt-cheeked"
    r"|lanternsunburnt-cheeked|ironsunburnt-cheeked|steelsunburnt-cheeked|slacksunburnt-cheeked"
    r"|bigweathered-cheeked|smallweathered-cheeked|longweathered-cheeked|shortweathered-cheeked"
    r"|squareweathered-cheeked|roundweathered-cheeked|pointedweathered-cheeked|strongweathered-cheeked"
    r"|weakweathered-cheeked|firmweathered-cheeked|broadweathered-cheeked|narrowweathered-cheeked"
    r"|heavyweathered-cheeked|lightweathered-cheeked|thickweathered-cheeked|thinweathered-cheeked"
    r"|wideweathered-cheeked|juttingweathered-cheeked|recedingweathered-cheeked|prominentweathered-cheeked"
    r"|lanternweathered-cheeked|ironweathered-cheeked|steelweathered-cheeked|slackweathered-cheeked"
    r"|bigtanned-cheeked|smalltanned-cheeked|longtanned-cheeked|shorttanned-cheeked"
    r"|squaretanned-cheeked|roundtanned-cheeked|pointedtanned-cheeked|strongtanned-cheeked"
    r"|weaktanned-cheeked|firmtanned-cheeked|broadtanned-cheeked|narrowtanned-cheeked"
    r"|heavytanned-cheeked|lighttanned-cheeked|thicktanned-cheeked|thintanned-cheeked"
    r"|widetanned-cheeked|juttingtanned-cheeked|recedingtanned-cheeked|prominenttanned-cheeked"
    r"|lanterntanned-cheeked|irontanned-cheeked|steeltanned-cheeked|slacktanned-cheeked"
    r"|bigchapped-cheeked|smallchapped-cheeked|longchapped-cheeked|shortchapped-cheeked"
    r"|squarechapped-cheeked|roundchapped-cheeked|pointedchapped-cheeked|strongchapped-cheeked"
    r"|weakchapped-cheeked|firmchapped-cheeked|broadchapped-cheeked|narrowchapped-cheeked"
    r"|heavychapped-cheeked|lightchapped-cheeked|thickchapped-cheeked|thinchapped-cheeked"
    r"|widechapped-cheeked|juttingchapped-cheeked|recedingchapped-cheeked|prominentchapped-cheeked"
    r"|lanternchapped-cheeked|ironchapped-cheeked|steelchapped-cheeked|slackchapped-cheeked"
    r"|bigstubbled-cheeked|smallstubbled-cheeked|longstubbled-cheeked|shortstubbled-cheeked"
    r"|squarestubbled-cheeked|roundstubbled-cheeked|pointedstubbled-cheeked|strongstubbled-cheeked"
    r"|weakstubbled-cheeked|firmstubbled-cheeked|broadstubbled-cheeked|narrowstubbled-cheeked"
    r"|heavystubbled-cheeked|lightstubbled-cheeked|thickstubbled-cheeked|thinstubbled-cheeked"
    r"|widestubbled-cheeked|juttingstubbled-cheeked|recedingstubbled-cheeked|prominentstubbled-cheeked"
    r"|lanternstubbled-cheeked|ironstubbled-cheeked|steelstubbled-cheeked|slackstubbled-cheeked"
    r"|bigbearded-cheeked|smallbearded-cheeked|longbearded-cheeked|shortbearded-cheeked"
    r"|squarebearded-cheeked|roundbearded-cheeked|pointedbearded-cheeked|strongbearded-cheeked"
    r"|weakbearded-cheeked|firmbearded-cheeked|broadbearded-cheeked|narrowbearded-cheeked"
    r"|heavybearded-cheeked|lightbearded-cheeked|thickbearded-cheeked|thinbearded-cheeked"
    r"|widebearded-cheeked|juttingbearded-cheeked|recedingbearded-cheeked|prominentbearded-cheeked"
    r"|lanternbearded-cheeked|ironbearded-cheeked|steelbearded-cheeked|slackbearded-cheeked"
    r"|bigmustached-cheeked|smallmustached-cheeked|longmustached-cheeked|shortmustached-cheeked"
    r"|squaremustached-cheeked|roundmustached-cheeked|pointedmustached-cheeked|strongmustached-cheeked"
    r"|weakmustached-cheeked|firmmustached-cheeked|broadmustached-cheeked|narrowmustached-cheeked"
    r"|heavymustached-cheeked|lightmustached-cheeked|thickmustached-cheeked|thinmustached-cheeked"
    r"|widemustached-cheeked|juttingmustached-cheeked|recedingmustached-cheeked|prominentmustached-cheeked"
    r"|lanternmustached-cheeked|ironmustached-cheeked|steelmustached-cheeked|slackmustached-cheeked"
    r"|bigwhiskered-cheeked|smallwhiskered-cheeked|longwhiskered-cheeked|shortwhiskered-cheeked"
    r"|squarewhiskered-cheeked|roundwhiskered-cheeked|pointedwhiskered-cheeked|strongwhiskered-cheeked"
    r"|weakwhiskered-cheeked|firmwhiskered-cheeked|broadwhiskered-cheeked|narrowwhiskered-cheeked"
    r"|heavywhiskered-cheeked|lightwhiskered-cheeked|thickwhiskered-cheeked|thinwhiskered-cheeked"
    r"|widewhiskered-cheeked|juttingwhiskered-cheeked|recedingwhiskered-cheeked|prominentwhiskered-cheeked"
    r"|lanternwhiskered-cheeked|ironwhiskered-cheeked|steelwhiskered-cheeked|slackwhiskered-cheeked"
    r"|bigunshaven-cheeked|smallunshaven-cheeked|longunshaven-cheeked|shortunshaven-cheeked"
    r"|squareunshaven-cheeked|roundunshaven-cheeked|pointedunshaven-cheeked|strongunshaven-cheeked"
    r"|weakunshaven-cheeked|firmunshaven-cheeked|broadunshaven-cheeked|narrowunshaven-cheeked"
    r"|heavyunshaven-cheeked|lightunshaven-cheeked|thickunshaven-cheeked|thinunshaven-cheeked"
    r"|wideunshaven-cheeked|juttingunshaven-cheeked|recedingunshaven-cheeked|prominentunshaven-cheeked"
    r"|lanternunshaven-cheeked|ironunshaven-cheeked|steelunshaven-cheeked|slackunshaven-cheeked"
    r"|bigshaven-cheeked|smallshaven-cheeked|longshaven-cheeked|shortshaven-cheeked"
    r"|squareshaven-cheeked|roundshaven-cheeked|pointedshaven-cheeked|strongshaven-cheeked"
    r"|weakshaven-cheeked|firmshaven-cheeked|broadshaven-cheeked|narrowshaven-cheeked"
    r"|heavyshaven-cheeked|lightshaven-cheeked|thickshaven-cheeked|thinshaven-cheeked"
    r"|wideshaven-cheeked|juttingshaven-cheeked|recedingshaven-cheeked|prominentshaven-cheeked"
    r"|lanternshaven-cheeked|ironshaven-cheeked|steelshaven-cheeked|slackshaven-cheeked"
    r"|bighairy-cheeked|smallhairy-cheeked|longhairy-cheeked|shorthairy-cheeked"
    r"|squarehairy-cheeked|roundhairy-cheeked|pointedhairy-cheeked|stronghairy-cheeked"
    r"|weakhairy-cheeked|firmhairy-cheeked|broadhairy-cheeked|narrowhairy-cheeked"
    r"|heavyhairy-cheeked|lighthairy-cheeked|thickhairy-cheeked|thinhairy-cheeked"
    r"|widehairy-cheeked|juttinghairy-cheeked|recedinghairy-cheeked|prominenthairy-cheeked"
    r"|lanternhairy-cheeked|ironhairy-cheeked|steelhairy-cheeked|slackhairy-cheeked"
    r"|bigbristled-cheeked|smallbristled-cheeked|longbristled-cheeked|shortbristled-cheeked"
    r"|squarebristled-cheeked|roundbristled-cheeked|pointedbristled-cheeked|strongbristled-cheeked"
    r"|weakbristled-cheeked|firmbristled-cheeked|broadbristled-cheeked|narrowbristled-cheeked"
    r"|heavybristled-cheeked|lightbristled-cheeked|thickbristled-cheeked|thinbristled-cheeked"
    r"|widebristled-cheeked|juttingbristled-cheeked|recedingbristled-cheeked|prominentbristled-cheeked"
    r"|lanternbristled-cheeked|ironbristled-cheeked|steelbristled-cheeked|slackbristled-cheeked"
    r"|bigbristly-cheeked|smallbristly-cheeked|longbristly-cheeked|shortbristly-cheeked"
    r"|squarebristly-cheeked|roundbristly-cheeked|pointedbristly-cheeked|strongbristly-cheeked"
    r"|weakbristly-cheeked|firmbristly-cheeked|broadbristly-cheeked|narrowbristly-cheeked"
    r"|heavybristly-cheeked|lightbristly-cheeked|thickbristly-cheeked|thinbristly-cheeked"
    r"|widebristly-cheeked|juttingbristly-cheeked|recedingbristly-cheeked|prominentbristly-cheeked"
    r"|lanternbristly-cheeked|ironbristly-cheeked|steelbristly-cheeked|slackbristly-cheeked"
    r"|bigwhiskery-cheeked|smallwhiskery-cheeked|longwhiskery-cheeked|shortwhiskery-cheeked"
    r"|squarewhiskery-cheeked|roundwhiskery-cheeked|pointedwhiskery-cheeked|strongwhiskery-cheeked"
    r"|weakwhiskery-cheeked|firmwhiskery-cheeked|broadwhiskery-cheeked|narrowwhiskery-cheeked"
    r"|heavywhiskery-cheeked|lightwhiskery-cheeked|thickwhiskery-cheeked|thinwhiskery-cheeked"
    r"|widewhiskery-cheeked|juttingwhiskery-cheeked|recedingwhiskery-cheeked|prominentwhiskery-cheeked"
    r"|lanternwhiskery-cheeked|ironwhiskery-cheeked|steelwhiskery-cheeked|slackwhiskery-cheeked"
    r"|bigbeardless-cheeked|smallbeardless-cheeked|longbeardless-cheeked|shortbeardless-cheeked"
    r"|squarebeardless-cheeked|roundbeardless-cheeked|pointedbeardless-cheeked|strongbeardless-cheeked"
    r"|weakbeardless-cheeked|firmbeardless-cheeked|broadbeardless-cheeked|narrowbeardless-cheeked"
    r"|heavybeardless-cheeked|lightbeardless-cheeked|thickbeardless-cheeked|thinbeardless-cheeked"
    r"|widebeardless-cheeked|juttingbeardless-cheeked|recedingbeardless-cheeked|prominentbeardless-cheeked"
    r"|lanternbeardless-cheeked|ironbeardless-cheeked|steelbeardless-cheeked|slackbeardless-cheeked"
    r"|bigmustachioed-cheeked|smallmustachioed-cheeked|longmustachioed-cheeked|shortmustachioed-cheeked"
    r"|squaremustachioed-cheeked|roundmustachioed-cheeked|pointedmustachioed-cheeked|strongmustachioed-cheeked"
    r"|weakmustachioed-cheeked|firmmustachioed-cheeked|broadmustachioed-cheeked|narrowmustachioed-cheeked"
    r"|heavymustachioed-cheeked|lightmustachioed-cheeked|thickmustachioed-cheeked|thinmustachioed-cheeked"
    r"|widemustachioed-cheeked|juttingmustachioed-cheeked|recedingmustachioed-cheeked|prominentmustachioed-cheeked"
    r"|lanternmustachioed-cheeked|ironmustachioed-cheeked|steelmustachioed-cheeked|slackmustachioed-cheeked"
    r"|bigclean-shaven-cheeked|smallclean-shaven-cheeked|longclean-shaven-cheeked|shortclean-shaven-cheeked"
    r"|squareclean-shaven-cheeked|roundclean-shaven-cheeked|pointedclean-shaven-cheeked|strongclean-shaven-cheeked"
    r"|weakclean-shaven-cheeked|firmclean-shaven-cheeked|broadclean-shaven-cheeked|narrowclean-shaven-cheeked"
    r"|heavyclean-shaven-cheeked|lightclean-shaven-cheeked|thickclean-shaven-cheeked|thinclean-shaven-cheeked"
    r"|wideclean-shaven-cheeked|juttingclean-shaven-cheeked|recedingclean-shaven-cheeked|prominentclean-shaven-cheeked"
    r"|lanternclean-shaven-cheeked|ironclean-shaven-cheeked|steelclean-shaven-cheeked|slackclean-shaven-cheeked"
    r"|biggoateed-cheeked|smallgoateed-cheeked|longgoateed-cheeked|shortgoateed-cheeked"
    r"|squaregoateed-cheeked|roundgoateed-cheeked|pointedgoateed-cheeked|stronggoateed-cheeked"
    r"|weakgoateed-cheeked|firmgoateed-cheeked|broadgoateed-cheeked|narrowgoateed-cheeked"
    r"|heavygoateed-cheeked|lightgoateed-cheeked|thickgoateed-cheeked|thingoateed-cheeked"
    r"|widegoateed-cheeked|juttinggoateed-cheeked|recedinggoateed-cheeked|prominentgoateed-cheeked"
    r"|lanterngoateed-cheeked|irongoateed-cheeked|steelgoateed-cheeked|slackgoateed-cheeked"
    r"|bigstubbly-cheeked|smallstubbly-cheeked|longstubbly-cheeked|shortstubbly-cheeked"
    r"|squarestubbly-cheeked|roundstubbly-cheeked|pointedstubbly-cheeked|strongstubbly-cheeked"
    r"|weakstubbly-cheeked|firmstubbly-cheeked|broadstubbly-cheeked|narrowstubbly-cheeked"
    r"|heavystubbly-cheeked|lightstubbly-cheeked|thickstubbly-cheeked|thinstubbly-cheeked"
    r"|widestubbly-cheeked|juttingstubbly-cheeked|recedingstubbly-cheeked|prominentstubbly-cheeked"
    r"|lanternstubbly-cheeked|ironstubbly-cheeked|steelstubbly-cheeked|slackstubbly-cheeked"
    r"|bigsideburned-cheeked|smallsideburned-cheeked|longsideburned-cheeked|shortsideburned-cheeked"
    r"|squaresideburned-cheeked|roundsideburned-cheeked|pointedsideburned-cheeked|strongsideburned-cheeked"
    r"|weaksideburned-cheeked|firmsideburned-cheeked|broadsideburned-cheeked|narrowsideburned-cheeked"
    r"|heavysideburned-cheeked|lightsideburned-cheeked|thicksideburned-cheeked|thinsideburned-cheeked"
    r"|widesideburned-cheeked|juttingsideburned-cheeked|recedingsideburned-cheeked|prominentsideburned-cheeked"
    r"|lanternsideburned-cheeked|ironsideburned-cheeked|steelsideburned-cheeked|slacksideburned-cheeked"
    r"|bigmuttonchopped-cheeked|smallmuttonchopped-cheeked|longmuttonchopped-cheeked|shortmuttonchopped-cheeked"
    r"|squaremuttonchopped-cheeked|roundmuttonchopped-cheeked|pointedmuttonchopped-cheeked|strongmuttonchopped-cheeked"
    r"|weakmuttonchopped-cheeked|firmmuttonchopped-cheeked|broadmuttonchopped-cheeked|narrowmuttonchopped-cheeked"
    r"|heavymuttonchopped-cheeked|lightmuttonchopped-cheeked|thickmuttonchopped-cheeked|thinmuttonchopped-cheeked"
    r"|widemuttonchopped-cheeked|juttingmuttonchopped-cheeked|recedingmuttonchopped-cheeked|prominentmuttonchopped-cheeked"
    r"|lanternmuttonchopped-cheeked|ironmuttonchopped-cheeked|steelmuttonchopped-cheeked|slackmuttonchopped-cheeked"
    r"|bigclean-cheeked|smallclean-cheeked|longclean-cheeked|shortclean-cheeked"
    r"|squareclean-cheeked|roundclean-cheeked|pointedclean-cheeked|strongclean-cheeked"
    r"|weakclean-cheeked|firmclean-cheeked|broadclean-cheeked|narrowclean-cheeked"
    r"|heavyclean-cheeked|lightclean-cheeked|thickclean-cheeked|thinclean-cheeked"
    r"|wideclean-cheeked|juttingclean-cheeked|recedingclean-cheeked|prominentclean-cheeked"
    r"|lanternclean-cheeked|ironclean-cheeked|steelclean-cheeked|slackclean-cheeked"
    r"|bigsidewhiskered-cheeked|smallsidewhiskered-cheeked|longsidewhiskered-cheeked|shortsidewhiskered-cheeked"
    r"|squaresidewhiskered-cheeked|roundsidewhiskered-cheeked|pointedsidewhiskered-cheeked|strongsidewhiskered-cheeked"
    r"|weaksidewhiskered-cheeked|firmsidewhiskered-cheeked|broadsidewhiskered-cheeked|narrowsidewhiskered-cheeked"
    r"|heavysidewhiskered-cheeked|lightsidewhiskered-cheeked|thicksidewhiskered-cheeked|thinsidewhiskered-cheeked"
    r"|widesidewhiskered-cheeked|juttingsidewhiskered-cheeked|recedingsidewhiskered-cheeked|prominentsidewhiskered-cheeked"
    r"|lanternsidewhiskered-cheeked|ironsidewhiskered-cheeked|steelsidewhiskered-cheeked|slacksidewhiskered-cheeked"
    r"|bigfuzzy-cheeked|smallfuzzy-cheeked|longfuzzy-cheeked|shortfuzzy-cheeked"
    r"|squarefuzzy-cheeked|roundfuzzy-cheeked|pointedfuzzy-cheeked|strongfuzzy-cheeked"
    r"|weakfuzzy-cheeked|firmfuzzy-cheeked|broadfuzzy-cheeked|narrowfuzzy-cheeked"
    r"|heavyfuzzy-cheeked|lightfuzzy-cheeked|thickfuzzy-cheeked|thinfuzzy-cheeked"
    r"|widefuzzy-cheeked|juttingfuzzy-cheeked|recedingfuzzy-cheeked|prominentfuzzy-cheeked"
    r"|lanternfuzzy-cheeked|ironfuzzy-cheeked|steelfuzzy-cheeked|slackfuzzy-cheeked"
    r"|bigdowny-cheeked|smalldowny-cheeked|longdowny-cheeked|shortdowny-cheeked"
    r"|squaredowny-cheeked|rounddowny-cheeked|pointeddowny-cheeked|strongdowny-cheeked"
    r"|weakdowny-cheeked|firmdowny-cheeked|broaddowny-cheeked|narrowdowny-cheeked"
    r"|heavydowny-cheeked|lightdowny-cheeked|thickdowny-cheeked|thindowny-cheeked"
    r"|widedowny-cheeked|juttingdowny-cheeked|recedingdowny-cheeked|prominentdowny-cheeked"
    r"|lanterndowny-cheeked|irondowny-cheeked|steeldowny-cheeked|slackdowny-cheeked"
    r"|bigwispy-cheeked|smallwispy-cheeked|longwispy-cheeked|shortwispy-cheeked"
    r"|squarewispy-cheeked|roundwispy-cheeked|pointedwispy-cheeked|strongwispy-cheeked"
    r"|weakwispy-cheeked|firmwispy-cheeked|broadwispy-cheeked|narrowwispy-cheeked"
    r"|heavywispy-cheeked|lightwispy-cheeked|thickwispy-cheeked|thinwispy-cheeked"
    r"|widewispy-cheeked|juttingwispy-cheeked|recedingwispy-cheeked|prominentwispy-cheeked"
    r"|lanternwispy-cheeked|ironwispy-cheeked|steelwispy-cheeked|slackwispy-cheeked"
    r"|bigscruffy-cheeked|smallscruffy-cheeked|longscruffy-cheeked|shortscruffy-cheeked"
    r"|squarescruffy-cheeked|roundscruffy-cheeked|pointedscruffy-cheeked|strongscruffy-cheeked"
    r"|weakscruffy-cheeked|firmscruffy-cheeked|broadscruffy-cheeked|narrowscruffy-cheeked"
    r"|heavyscruffy-cheeked|lightscruffy-cheeked|thickscruffy-cheeked|thinscruffy-cheeked"
    r"|widescruffy-cheeked|juttingscruffy-cheeked|recedingscruffy-cheeked|prominentscruffy-cheeked"
    r"|lanternscruffy-cheeked|ironscruffy-cheeked|steelscruffy-cheeked|slackscruffy-cheeked"
    r"|bigunkempt-cheeked|smallunkempt-cheeked|longunkempt-cheeked|shortunkempt-cheeked"
    r"|squareunkempt-cheeked|roundunkempt-cheeked|pointedunkempt-cheeked|strongunkempt-cheeked"
    r"|weakunkempt-cheeked|firmunkempt-cheeked|broadunkempt-cheeked|narrowunkempt-cheeked"
    r"|heavyunkempt-cheeked|lightunkempt-cheeked|thickunkempt-cheeked|thinunkempt-cheeked"
    r"|wideunkempt-cheeked|juttingunkempt-cheeked|recedingunkempt-cheeked|prominentunkempt-cheeked"
    r"|lanternunkempt-cheeked|ironunkempt-cheeked|steelunkempt-cheeked|slackunkempt-cheeked"
    r"|biggrizzled-cheeked|smallgrizzled-cheeked|longgrizzled-cheeked|shortgrizzled-cheeked"
    r"|squaregrizzled-cheeked|roundgrizzled-cheeked|pointedgrizzled-cheeked|stronggrizzled-cheeked"
    r"|weakgrizzled-cheeked|firmgrizzled-cheeked|broadgrizzled-cheeked|narrowgrizzled-cheeked"
    r"|heavygrizzled-cheeked|lightgrizzled-cheeked|thickgrizzled-cheeked|thingrizzled-cheeked"
    r"|widegrizzled-cheeked|juttinggrizzled-cheeked|recedinggrizzled-cheeked|prominentgrizzled-cheeked"
    r"|lanterngrizzled-cheeked|irongrizzled-cheeked|steelgrizzled-cheeked|slackgrizzled-cheeked"
    r"|bigsalted-cheeked|smallsalted-cheeked|longsalted-cheeked|shortsalted-cheeked"
    r"|squaresalted-cheeked|roundsalted-cheeked|pointedsalted-cheeked|strongsalted-cheeked"
    r"|weaksalted-cheeked|firmsalted-cheeked|broadsalted-cheeked|narrowsalted-cheeked"
    r"|heavysalted-cheeked|lightsalted-cheeked|thicksalted-cheeked|thinsalted-cheeked"
    r"|widesalted-cheeked|juttingsalted-cheeked|recedingsalted-cheeked|prominentsalted-cheeked"
    r"|lanternsalted-cheeked|ironsalted-cheeked|steelsalted-cheeked|slacksalted-cheeked"
    r"|bigruddy-cheeked|smallruddy-cheeked|longruddy-cheeked|shortruddy-cheeked"
    r"|squareruddy-cheeked|roundruddy-cheeked|pointedruddy-cheeked|strongruddy-cheeked"
    r"|weakruddy-cheeked|firmruddy-cheeked|broadruddy-cheeked|narrowruddy-cheeked"
    r"|heavyruddy-cheeked|lightruddy-cheeked|thickruddy-cheeked|thinruddy-cheeked"
    r"|wideruddy-cheeked|juttingruddy-cheeked|recedingruddy-cheeked|prominentruddy-cheeked"
    r"|lanternruddy-cheeked|ironruddy-cheeked|steelruddy-cheeked|slackruddy-cheeked"
    r"|bigwindburnt-cheeked|smallwindburnt-cheeked|longwindburnt-cheeked|shortwindburnt-cheeked"
    r"|squarewindburnt-cheeked|roundwindburnt-cheeked|pointedwindburnt-cheeked|strongwindburnt-cheeked"
    r"|weakwindburnt-cheeked|firmwindburnt-cheeked|broadwindburnt-cheeked|narrowwindburnt-cheeked"
    r"|heavywindburnt-cheeked|lightwindburnt-cheeked|thickwindburnt-cheeked|thinwindburnt-cheeked"
    r"|widewindburnt-cheeked|juttingwindburnt-cheeked|recedingwindburnt-cheeked|prominentwindburnt-cheeked"
    r"|lanternwindburnt-cheeked|ironwindburnt-cheeked|steelwindburnt-cheeked|slackwindburnt-cheeked"
    r"|bigchiseled-cheeked|smallchiseled-cheeked|longchiseled-cheeked|shortchiseled-cheeked"
    r"|squarechiseled-cheeked|roundchiseled-cheeked|pointedchiseled-cheeked|strongchiseled-cheeked"
    r"|weakchiseled-cheeked|firmchiseled-cheeked|broadchiseled-cheeked|narrowchiseled-cheeked"
    r"|heavychiseled-cheeked|lightchiseled-cheeked|thickchiseled-cheeked|thinchiseled-cheeked"
    r"|widechiseled-cheeked|juttingchiseled-cheeked|recedingchiseled-cheeked|prominentchiseled-cheeked"
        r"|lanternchiseled-cheeked|ironchiseled-cheeked|steelchiseled-cheeked|slackchiseled-cheeked"
    r"|bigpuffy-cheeked|smallpuffy-cheeked|longpuffy-cheeked|shortpuffy-cheeked"
    r"|squarepuffy-cheeked|roundpuffy-cheeked|pointedpuffy-cheeked|strongpuffy-cheeked"
    r"|weakpuffy-cheeked|firmpuffy-cheeked|broadpuffy-cheeked|narrowpuffy-cheeked"
    r"|heavypuffy-cheeked|lightpuffy-cheeked|thickpuffy-cheeked|thinpuffy-cheeked"
    r"|widepuffy-cheeked|juttingpuffy-cheeked|recedingpuffy-cheeked|prominentpuffy-cheeked"
    r"|lanternpuffy-cheeked|ironpuffy-cheeked|steelpuffy-cheeked|slackpuffy-cheeked"
    r"|bigblotchy-cheeked|smallblotchy-cheeked|longblotchy-cheeked|shortblotchy-cheeked"
    r"|squareblotchy-cheeked|roundblotchy-cheeked|pointedblotchy-cheeked|strongblotchy-cheeked"
    r"|weakblotchy-cheeked|firmblotchy-cheeked|broadblotchy-cheeked|narrowblotchy-cheeked"
    r"|heavyblotchy-cheeked|lightblotchy-cheeked|thickblotchy-cheeked|thinblotchy-cheeked"
    r"|wideblotchy-cheeked|juttingblotchy-cheeked|recedingblotchy-cheeked|prominentblotchy-cheeked"
    r"|lanternblotchy-cheeked|ironblotchy-cheeked|steelblotchy-cheeked|slackblotchy-cheeked"
    r"|bigweatherbeaten-cheeked|smallweatherbeaten-cheeked|longweatherbeaten-cheeked|shortweatherbeaten-cheeked"
    r"|squareweatherbeaten-cheeked|roundweatherbeaten-cheeked|pointedweatherbeaten-cheeked|strongweatherbeaten-cheeked"
    r"|weakweatherbeaten-cheeked|firmweatherbeaten-cheeked|broadweatherbeaten-cheeked|narrowweatherbeaten-cheeked"
    r"|heavyweatherbeaten-cheeked|lightweatherbeaten-cheeked|thickweatherbeaten-cheeked|thinweatherbeaten-cheeked"
    r"|wideweatherbeaten-cheeked|juttingweatherbeaten-cheeked|recedingweatherbeaten-cheeked|prominentweatherbeaten-cheeked"
    r"|lanternweatherbeaten-cheeked|ironweatherbeaten-cheeked|steelweatherbeaten-cheeked|slackweatherbeaten-cheeked"
    r"|bigangular-cheeked|smallangular-cheeked|longangular-cheeked|shortangular-cheeked"
    r"|squareangular-cheeked|roundangular-cheeked|pointedangular-cheeked|strongangular-cheeked"
    r"|weakangular-cheeked|firmangular-cheeked|broadangular-cheeked|narrowangular-cheeked"
    r"|heavyangular-cheeked|lightangular-cheeked|thickangular-cheeked|thinangular-cheeked"
    r"|wideangular-cheeked|juttingangular-cheeked|recedingangular-cheeked|prominentangular-cheeked"
    r"|lanternangular-cheeked|ironangular-cheeked|steelangular-cheeked|slackangular-cheeked"
    r"|bigsagging-cheeked|smallsagging-cheeked|longsagging-cheeked|shortsagging-cheeked"
    r"|squaresagging-cheeked|roundsagging-cheeked|pointedsagging-cheeked|strongsagging-cheeked"
    r"|weaksagging-cheeked|firmsagging-cheeked|broadsagging-cheeked|narrowsagging-cheeked"
    r"|heavysagging-cheeked|lightsagging-cheeked|thicksagging-cheeked|thinsagging-cheeked"
    r"|widesagging-cheeked|juttingsagging-cheeked|recedingsagging-cheeked|prominentsagging-cheeked"
    r"|lanternsagging-cheeked|ironsagging-cheeked|steelsagging-cheeked|slacksagging-cheeked"
    r"|bigdrooping-cheeked|smalldrooping-cheeked|longdrooping-cheeked|shortdrooping-cheeked"
    r"|squaredrooping-cheeked|rounddrooping-cheeked|pointeddrooping-cheeked|strongdrooping-cheeked"
    r"|weakdrooping-cheeked|firmdrooping-cheeked|broaddrooping-cheeked|narrowdrooping-cheeked"
    r"|heavydrooping-cheeked|lightdrooping-cheeked|thickdrooping-cheeked|thindrooping-cheeked"
    r"|widedrooping-cheeked|juttingdrooping-cheeked|recedingdrooping-cheeked|prominentdrooping-cheeked"
    r"|lanterndrooping-cheeked|irondrooping-cheeked|steeldrooping-cheeked|slackdrooping-cheeked"
    r"|bigflabby-cheeked|smallflabby-cheeked|longflabby-cheeked|shortflabby-cheeked"
    r"|squareflabby-cheeked|roundflabby-cheeked|pointedflabby-cheeked|strongflabby-cheeked"
    r"|weakflabby-cheeked|firmflabby-cheeked|broadflabby-cheeked|narrowflabby-cheeked"
    r"|heavyflabby-cheeked|lightflabby-cheeked|thickflabby-cheeked|thinflabby-cheeked"
    r"|wideflabby-cheeked|juttingflabby-cheeked|recedingflabby-cheeked|prominentflabby-cheeked"
    r"|lanternflabby-cheeked|ironflabby-cheeked|steelflabby-cheeked|slackflabby-cheeked"
    r"|bigjowly-cheeked|smalljowly-cheeked|longjowly-cheeked|shortjowly-cheeked"
    r"|squarejowly-cheeked|roundjowly-cheeked|pointedjowly-cheeked|strongjowly-cheeked"
    r"|weakjowly-cheeked|firmjowly-cheeked|broadjowly-cheeked|narrowjowly-cheeked"
    r"|heavyjowly-cheeked|lightjowly-cheeked|thickjowly-cheeked|thinjowly-cheeked"
    r"|widejowly-cheeked|juttingjowly-cheeked|recedingjowly-cheeked|prominentjowly-cheeked"
    r"|lanternjowly-cheeked|ironjowly-cheeked|steeljowly-cheeked|slackjowly-cheeked"
    r"|bigwobbly-cheeked|smallwobbly-cheeked|longwobbly-cheeked|shortwobbly-cheeked"
    r"|squarewobbly-cheeked|roundwobbly-cheeked|pointedwobbly-cheeked|strongwobbly-cheeked"
    r"|weakwobbly-cheeked|firmwobbly-cheeked|broadwobbly-cheeked|narrowwobbly-cheeked"
    r"|heavywobbly-cheeked|lightwobbly-cheeked|thickwobbly-cheeked|thinwobbly-cheeked"
    r"|widewobbly-cheeked|juttingwobbly-cheeked|recedingwobbly-cheeked|prominentwobbly-cheeked"
    r"|lanternwobbly-cheeked|ironwobbly-cheeked|steelwobbly-cheeked|slackwobbly-cheeked"
    r"|bigtrembling-cheeked|smalltrembling-cheeked|longtrembling-cheeked|shorttrembling-cheeked"
    r"|squaretrembling-cheeked|roundtrembling-cheeked|pointedtrembling-cheeked|strongtrembling-cheeked"
    r"|weaktrembling-cheeked|firmtrembling-cheeked|broadtrembling-cheeked|narrowtrembling-cheeked"
    r"|heavytrembling-cheeked|lighttrembling-cheeked|thicktrembling-cheeked|thintrembling-cheeked"
    r"|widetrembling-cheeked|juttingtrembling-cheeked|recedingtrembling-cheeked|prominenttrembling-cheeked"
    r"|lanterntrembling-cheeked|irontrembling-cheeked|steeltrembling-cheeked|slacktrembling-cheeked"
    r"|bigquivering-cheeked|smallquivering-cheeked|longquivering-cheeked|shortquivering-cheeked"
    r"|squarequivering-cheeked|roundquivering-cheeked|pointedquivering-cheeked|strongquivering-cheeked"
    r"|weakquivering-cheeked|firmquivering-cheeked|broadquivering-cheeked|narrowquivering-cheeked"
    r"|heavyquivering-cheeked|lightquivering-cheeked|thickquivering-cheeked|thinquivering-cheeked"
    r"|widequivering-cheeked|juttingquivering-cheeked|recedingquivering-cheeked|prominentquivering-cheeked"
    r"|lanternquivering-cheeked|ironquivering-cheeked|steelquivering-cheeked|slackquivering-cheeked"
    r"|bigshaky-cheeked|smallshaky-cheeked|longshaky-cheeked|shortshaky-cheeked"
    r"|squareshaky-cheeked|roundshaky-cheeked|pointedshaky-cheeked|strongshaky-cheeked"
    r"|weakshaky-cheeked|firmshaky-cheeked|broadshaky-cheeked|narrowshaky-cheeked"
    r"|heavyshaky-cheeked|lightshaky-cheeked|thickshaky-cheeked|thinshaky-cheeked"
    r"|wideshaky-cheeked|juttingshaky-cheeked|recedingshaky-cheeked|prominentshaky-cheeked"
    r"|lanternshaky-cheeked|ironshaky-cheeked|steelshaky-cheeked|slackshaky-cheeked"
    r"|bigjittery-cheeked|smalljittery-cheeked|longjittery-cheeked|shortjittery-cheeked"
    r"|squarejittery-cheeked|roundjittery-cheeked|pointedjittery-cheeked|strongjittery-cheeked"
    r"|weakjittery-cheeked|firmjittery-cheeked|broadjittery-cheeked|narrowjittery-cheeked"
    r"|heavyjittery-cheeked|lightjittery-cheeked|thickjittery-cheeked|thinjittery-cheeked"
    r"|widejittery-cheeked|juttingjittery-cheeked|recedingjittery-cheeked|prominentjittery-cheeked"
    r"|lanternjittery-cheeked|ironjittery-cheeked|steeljittery-cheeked|slackjittery-cheeked"
    r"|bigtwitchy-cheeked|smalltwitchy-cheeked|longtwitchy-cheeked|shorttwitchy-cheeked"
    r"|squaretwitchy-cheeked|roundtwitchy-cheeked|pointedtwitchy-cheeked|strongtwitchy-cheeked"
    r"|weaktwitchy-cheeked|firmtwitchy-cheeked|broadtwitchy-cheeked|narrowtwitchy-cheeked"
    r"|heavytwitchy-cheeked|lighttwitchy-cheeked|thicktwitchy-cheeked|thintwitchy-cheeked"
    r"|widetwitchy-cheeked|juttingtwitchy-cheeked|recedingtwitchy-cheeked|prominenttwitchy-cheeked"
    r"|lanterntwitchy-cheeked|irontwitchy-cheeked|steeltwitchy-cheeked|slacktwitchy-cheeked"
    r"|bigtrembly-cheeked|smalltrembly-cheeked|longtrembly-cheeked|shorttrembly-cheeked"
    r"|squaretrembly-cheeked|roundtrembly-cheeked|pointedtrembly-cheeked|strongtrembly-cheeked"
    r"|weaktrembly-cheeked|firmtrembly-cheeked|broadtrembly-cheeked|narrowtrembly-cheeked"
    r"|heavytrembly-cheeked|lighttrembly-cheeked|thicktrembly-cheeked|thintrembly-cheeked"
    r"|widetrembly-cheeked|juttingtrembly-cheeked|recedingtrembly-cheeked|prominenttrembly-cheeked"
    r"|lanterntrembly-cheeked|irontrembly-cheeked|steeltrembly-cheeked|slacktrembly-cheeked"
    r"|bigfidgety-cheeked|smallfidgety-cheeked|longfidgety-cheeked|shortfidgety-cheeked"
    r"|squarefidgety-cheeked|roundfidgety-cheeked|pointedfidgety-cheeked|strongfidgety-cheeked"
    r"|weakfidgety-cheeked|firmfidgety-cheeked|broadfidgety-cheeked|narrowfidgety-cheeked"
    r"|heavyfidgety-cheeked|lightfidgety-cheeked|thickfidgety-cheeked|thinfidgety-cheeked"
    r"|widefidgety-cheeked|juttingfidgety-cheeked|recedingfidgety-cheeked|prominentfidgety-cheeked"
    r"|lanternfidgety-cheeked|ironfidgety-cheeked|steelfidgety-cheeked|slackfidgety-cheeked"
    r"|bigshuddery-cheeked|smallshuddery-cheeked|longshuddery-cheeked|shortshuddery-cheeked"
    r"|squareshuddery-cheeked|roundshuddery-cheeked|pointedshuddery-cheeked|strongshuddery-cheeked"
    r"|weakshuddery-cheeked|firmshuddery-cheeked|broadshuddery-cheeked|narrowshuddery-cheeked"
    r"|heavyshuddery-cheeked|lightshuddery-cheeked|thickshuddery-cheeked|thinshuddery-cheeked"
    r"|wideshuddery-cheeked|juttingshuddery-cheeked|recedingshuddery-cheeked|prominentshuddery-cheeked"
    r"|lanternshuddery-cheeked|ironshuddery-cheeked|steelshuddery-cheeked|slackshuddery-cheeked"
    r"|bigquivery-cheeked|smallquivery-cheeked|longquivery-cheeked|shortquivery-cheeked"
    r"|squarequivery-cheeked|roundquivery-cheeked|pointedquivery-cheeked|strongquivery-cheeked"
    r"|weakquivery-cheeked|firmquivery-cheeked|broadquivery-cheeked|narrowquivery-cheeked"
    r"|heavyquivery-cheeked|lightquivery-cheeked|thickquivery-cheeked|thinquivery-cheeked"
    r"|widequivery-cheeked|juttingquivery-cheeked|recedingquivery-cheeked|prominentquivery-cheeked"
    r"|lanternquivery-cheeked|ironquivery-cheeked|steelquivery-cheeked|slackquivery-cheeked"
    r"|bigquavery-cheeked|smallquavery-cheeked|longquavery-cheeked|shortquavery-cheeked"
    r"|squarequavery-cheeked|roundquavery-cheeked|pointedquavery-cheeked|strongquavery-cheeked"
    r"|weakquavery-cheeked|firmquavery-cheeked|broadquavery-cheeked|narrowquavery-cheeked"
    r"|heavyquavery-cheeked|lightquavery-cheeked|thickquavery-cheeked|thinquavery-cheeked"
    r"|widequavery-cheeked|juttingquavery-cheeked|recedingquavery-cheeked|prominentquavery-cheeked"
    r"|lanternquavery-cheeked|ironquavery-cheeked|steelquavery-cheeked|slackquavery-cheeked"
    r"|bigtremulous-cheeked|smalltremulous-cheeked|longtremulous-cheeked|shorttremulous-cheeked"
    r"|squaretremulous-cheeked|roundtremulous-cheeked|pointedtremulous-cheeked|strongtremulous-cheeked"
    r"|weaktremulous-cheeked|firmtremulous-cheeked|broadtremulous-cheeked|narrowtremulous-cheeked"
    r"|heavytremulous-cheeked|lighttremulous-cheeked|thicktremulous-cheeked|thintremulous-cheeked"
    r"|widetremulous-cheeked|juttingtremulous-cheeked|recedingtremulous-cheeked|prominenttremulous-cheeked"
    r"|lanterntremulous-cheeked|irontremulous-cheeked|steeltremulous-cheeked|slacktremulous-cheeked"
    r"|bigfluttery-cheeked|smallfluttery-cheeked|longfluttery-cheeked|shortfluttery-cheeked"
    r"|squarefluttery-cheeked|roundfluttery-cheeked|pointedfluttery-cheeked|strongfluttery-cheeked"
    r"|weakfluttery-cheeked|firmfluttery-cheeked|broadfluttery-cheeked|narrowfluttery-cheeked"
    r"|heavyfluttery-cheeked|lightfluttery-cheeked|thickfluttery-cheeked|thinfluttery-cheeked"
    r"|widefluttery-cheeked|juttingfluttery-cheeked|recedingfluttery-cheeked|prominentfluttery-cheeked"
    r"|lanternfluttery-cheeked|ironfluttery-cheeked|steelfluttery-cheeked|slackfluttery-cheeked"
    r"|bigtremulant-cheeked|smalltremulant-cheeked|longtremulant-cheeked|shorttremulant-cheeked"
    r"|squaretremulant-cheeked|roundtremulant-cheeked|pointedtremulant-cheeked|strongtremulant-cheeked"
    r"|weaktremulant-cheeked|firmtremulant-cheeked|broadtremulant-cheeked|narrowtremulant-cheeked"
    r"|heavytremulant-cheeked|lighttremulant-cheeked|thicktremulant-cheeked|thintremulant-cheeked"
    r"|widetremulant-cheeked|juttingtremulant-cheeked|recedingtremulant-cheeked|prominenttremulant-cheeked"
    r"|lanterntremulant-cheeked|irontremulant-cheeked|steeltremulant-cheeked|slacktremulant-cheeked"
    r"|bigwavering-cheeked|smallwavering-cheeked|longwavering-cheeked|shortwavering-cheeked"
    r"|squarewavering-cheeked|roundwavering-cheeked|pointedwavering-cheeked|strongwavering-cheeked"
    r"|weakwavering-cheeked|firmwavering-cheeked|broadwavering-cheeked|narrowwavering-cheeked"
    r"|heavywavering-cheeked|lightwavering-cheeked|thickwavering-cheeked|thinwavering-cheeked"
    r"|widewavering-cheeked|juttingwavering-cheeked|recedingwavering-cheeked|prominentwavering-cheeked"
    r"|lanternwavering-cheeked|ironwavering-cheeked|steelwavering-cheeked|slackwavering-cheeked"
    r"|bigtottering-cheeked|smalltottering-cheeked|longtottering-cheeked|shorttottering-cheeked"
    r"|squaretottering-cheeked|roundtottering-cheeked|pointedtottering-cheeked|strongtottering-cheeked"
    r"|weaktottering-cheeked|firmtottering-cheeked|broadtottering-cheeked|narrowtottering-cheeked"
    r"|heavytottering-cheeked|lighttottering-cheeked|thicktottering-cheeked|thintottering-cheeked"
    r"|widetottering-cheeked|juttingtottering-cheeked|recedingtottering-cheeked|prominenttottering-cheeked"
    r"|lanterntottering-cheeked|irontottering-cheeked|steeltottering-cheeked|slacktottering-cheeked"
    r"|bigwobbling-cheeked|smallwobbling-cheeked|longwobbling-cheeked|shortwobbling-cheeked"
    r"|squarewobbling-cheeked|roundwobbling-cheeked|pointedwobbling-cheeked|strongwobbling-cheeked"
    r"|weakwobbling-cheeked|firmwobbling-cheeked|broadwobbling-cheeked|narrowwobbling-cheeked"
    r"|heavywobbling-cheeked|lightwobbling-cheeked|thickwobbling-cheeked|thinwobbling-cheeked"
    r"|widewobbling-cheeked|juttingwobbling-cheeked|recedingwobbling-cheeked|prominentwobbling-cheeked"
    r"|lanternwobbling-cheeked|ironwobbling-cheeked|steelwobbling-cheeked|slackwobbling-cheeked"
    r"|bigunsteady-cheeked|smallunsteady-cheeked|longunsteady-cheeked|shortunsteady-cheeked"
    r"|squareunsteady-cheeked|roundunsteady-cheeked|pointedunsteady-cheeked|strongunsteady-cheeked"
    r"|weakunsteady-cheeked|firmunsteady-cheeked|broadunsteady-cheeked|narrowunsteady-cheeked"
    r"|heavyunsteady-cheeked|lightunsteady-cheeked|thickunsteady-cheeked|thinunsteady-cheeked"
    r"|wideunsteady-cheeked|juttingunsteady-cheeked|recedingunsteady-cheeked|prominentunsteady-cheeked"
    r"|lanternunsteady-cheeked|ironunsteady-cheeked|steelunsteady-cheeked|slackunsteady-cheeked"
    r"|bigteetering-cheeked|smallteetering-cheeked|longteetering-cheeked|shortteetering-cheeked"
    r"|squareteetering-cheeked|roundteetering-cheeked|pointedteetering-cheeked|strongteetering-cheeked"
    r"|weakteetering-cheeked|firmteetering-cheeked|broadteetering-cheeked|narrowteetering-cheeked"
    r"|heavyteetering-cheeked|lightteetering-cheeked|thickteetering-cheeked|thinteetering-cheeked"
    r"|wideteetering-cheeked|juttingteetering-cheeked|recedingteetering-cheeked|prominentteetering-cheeked"
    r"|lanternteetering-cheeked|ironteetering-cheeked|steelteetering-cheeked|slackteetering-cheeked"
    r"|bigswaying-cheeked|smallswaying-cheeked|longswaying-cheeked|shortswaying-cheeked"
    r"|squareswaying-cheeked|roundswaying-cheeked|pointedswaying-cheeked|strongswaying-cheeked"
    r"|weakswaying-cheeked|firmswaying-cheeked|broadswaying-cheeked|narrowswaying-cheeked"
    r"|heavyswaying-cheeked|lightswaying-cheeked|thickswaying-cheeked|thinswaying-cheeked"
    r"|wideswaying-cheeked|juttingswaying-cheeked|recedingswaying-cheeked|prominentswaying-cheeked"
    r"|lanternswaying-cheeked|ironswaying-cheeked|steelswaying-cheeked|slackswaying-cheeked"
    r"|bigrocking-cheeked|smallrocking-cheeked|longrocking-cheeked|shortrocking-cheeked"
    r"|squarerocking-cheeked|roundrocking-cheeked|pointedrocking-cheeked|strongrocking-cheeked"
    r"|weakrocking-cheeked|firmrocking-cheeked|broadrocking-cheeked|narrowrocking-cheeked"
    r"|heavyrocking-cheeked|lightrocking-cheeked|thickrocking-cheeked|thinrocking-cheeked"
    r"|widerocking-cheeked|juttingrocking-cheeked|recedingrocking-cheeked|prominentrocking-cheeked"
    r"|lanternrocking-cheeked|ironrocking-cheeked|steelrocking-cheeked|slackrocking-cheeked"
    r"|biglurching-cheeked|smalllurching-cheeked|longlurching-cheeked|shortlurching-cheeked"
    r"|squarelurching-cheeked|roundlurching-cheeked|pointedlurching-cheeked|stronglurching-cheeked"
    r"|weaklurching-cheeked|firmlurching-cheeked|broadlurching-cheeked|narrowlurching-cheeked"
    r"|heavylurching-cheeked|lightlurching-cheeked|thicklurching-cheeked|thinlurching-cheeked"
    r"|widelurching-cheeked|juttinglurching-cheeked|recedinglurching-cheeked|prominentlurching-cheeked"
    r"|lanternlurching-cheeked|ironlurching-cheeked|steellurching-cheeked|slacklurching-cheeked"
    r"|bigpitching-cheeked|smallpitching-cheeked|longpitching-cheeked|shortpitching-cheeked"
    r"|squarepitching-cheeked|roundpitching-cheeked|pointedpitching-cheeked|strongpitching-cheeked"
    r"|weakpitching-cheeked|firmpitching-cheeked|broadpitching-cheeked|narrowpitching-cheeked"
    r"|heavypitching-cheeked|lightpitching-cheeked|thickpitching-cheeked|thinpitching-cheeked"
    r"|widepitching-cheeked|juttingpitching-cheeked|recedingpitching-cheeked|prominentpitching-cheeked"
    r"|lanternpitching-cheeked|ironpitching-cheeked|steelpitching-cheeked|slackpitching-cheeked"
    r"|bigrolling-cheeked|smallrolling-cheeked|longrolling-cheeked|shortrolling-cheeked"
    r"|squarerolling-cheeked|roundrolling-cheeked|pointedrolling-cheeked|strongrolling-cheeked"
    r"|weakrolling-cheeked|firmrolling-cheeked|broadrolling-cheeked|narrowrolling-cheeked"
    r"|heavyrolling-cheeked|lightrolling-cheeked|thickrolling-cheeked|thinrolling-cheeked"
    r"|widerolling-cheeked|juttingrolling-cheeked|recedingrolling-cheeked|prominentrolling-cheeked"
    r"|lanternrolling-cheeked|ironrolling-cheeked|steelrolling-cheeked|slackrolling-cheeked"
    r"|bigtilting-cheeked|smalltilting-cheeked|longtilting-cheeked|shorttilting-cheeked"
    r"|squaretilting-cheeked|roundtilting-cheeked|pointedtilting-cheeked|strongtilting-cheeked"
    r"|weaktilting-cheeked|firmtilting-cheeked|broadtilting-cheeked|narrowtilting-cheeked"
    r"|heavytilting-cheeked|lighttilting-cheeked|thicktilting-cheeked|thintilting-cheeked"
    r"|widetilting-cheeked|juttingtilting-cheeked|recedingtilting-cheeked|prominenttilting-cheeked"
    r"|lanterntilting-cheeked|irontilting-cheeked|steeltilting-cheeked|slacktilting-cheeked"
    r"|bigswiveling-cheeked|smallswiveling-cheeked|longswiveling-cheeked|shortswiveling-cheeked"
    r"|squareswiveling-cheeked|roundswiveling-cheeked|pointedswiveling-cheeked|strongswiveling-cheeked"
    r"|weakswiveling-cheeked|firmswiveling-cheeked|broadswiveling-cheeked|narrowswiveling-cheeked"
    r"|heavyswiveling-cheeked|lightswiveling-cheeked|thickswiveling-cheeked|thinswiveling-cheeked"
    r"|wideswiveling-cheeked|juttingswiveling-cheeked|recedingswiveling-cheeked|prominentswiveling-cheeked"
    r"|lanternswiveling-cheeked|ironswiveling-cheeked|steelswiveling-cheeked|slackswiveling-cheeked"
    r"|bigturning-cheeked|smallturning-cheeked|longturning-cheeked|shortturning-cheeked"
    r"|squareturning-cheeked|roundturning-cheeked|pointedturning-cheeked|strongturning-cheeked"
    r"|weakturning-cheeked|firmturning-cheeked|broadturning-cheeked|narrowturning-cheeked"
    r"|heavyturning-cheeked|lightturning-cheeked|thickturning-cheeked|thinturning-cheeked"
    r"|wideturning-cheeked|juttingturning-cheeked|recedingturning-cheeked|prominentturning-cheeked"
    r"|lanternturning-cheeked|ironturning-cheeked|steelturning-cheeked|slackturning-cheeked"
    r"|bigtwisting-cheeked|smalltwisting-cheeked|longtwisting-cheeked|shorttwisting-cheeked"
    r"|squaretwisting-cheeked|roundtwisting-cheeked|pointedtwisting-cheeked|strongtwisting-cheeked"
    r"|weaktwisting-cheeked|firmtwisting-cheeked|broadtwisting-cheeked|narrowtwisting-cheeked"
    r"|heavytwisting-cheeked|lighttwisting-cheeked|thicktwisting-cheeked|thintwisting-cheeked"
    r"|widetwisting-cheeked|juttingtwisting-cheeked|recedingtwisting-cheeked|prominenttwisting-cheeked"
    r"|lanterntwisting-cheeked|irontwisting-cheeked|steeltwisting-cheeked|slacktwisting-cheeked"
    r"|bigrotating-cheeked|smallrotating-cheeked|longrotating-cheeked|shortrotating-cheeked"
    r"|squarerotating-cheeked|roundrotating-cheeked|pointedrotating-cheeked|strongrotating-cheeked"
    r"|weakrotating-cheeked|firmrotating-cheeked|broadrotating-cheeked|narrowrotating-cheeked"
    r"|heavyrotating-cheeked|lightrotating-cheeked|thickrotating-cheeked|thinrotating-cheeked"
    r"|widerotating-cheeked|juttingrotating-cheeked|recedingrotating-cheeked|prominentrotating-cheeked"
    r"|lanternrotating-cheeked|ironrotating-cheeked|steelrotating-cheeked|slackrotating-cheeked"
    r"|bigspinning-cheeked|smallspinning-cheeked|longspinning-cheeked|shortspinning-cheeked"
    r"|squarespinning-cheeked|roundspinning-cheeked|pointedspinning-cheeked|strongspinning-cheeked"
    r"|weakspinning-cheeked|firmspinning-cheeked|broadspinning-cheeked|narrowspinning-cheeked"
    r"|heavyspinning-cheeked|lightspinning-cheeked|thickspinning-cheeked|thinspinning-cheeked"
    r"|widespinning-cheeked|juttingspinning-cheeked|recedingspinning-cheeked|prominentspinning-cheeked"
    r"|lanternspinning-cheeked|ironspinning-cheeked|steelspinning-cheeked|slackspinning-cheeked"
    r"|bigrevolving-cheeked|smallrevolving-cheeked|longrevolving-cheeked|shortrevolving-cheeked"
    r"|squarerevolving-cheeked|roundrevolving-cheeked|pointedrevolving-cheeked|strongrevolving-cheeked"
    r"|weakrevolving-cheeked|firmrevolving-cheeked|broadrevolving-cheeked|narrowrevolving-cheeked"
    r"|heavyrevolving-cheeked|lightrevolving-cheeked|thickrevolving-cheeked|thinrevolving-cheeked"
    r"|widerevolving-cheeked|juttingrevolving-cheeked|recedingrevolving-cheeked|prominentrevolving-cheeked"
    r"|lanternrevolving-cheeked|ironrevolving-cheeked|steelrevolving-cheeked|slackrevolving-cheeked"
    r"|bigwhirling-cheeked|smallwhirling-cheeked|longwhirling-cheeked|shortwhirling-cheeked"
    r"|squarewhirling-cheeked|roundwhirling-cheeked|pointedwhirling-cheeked|strongwhirling-cheeked"
    r"|weakwhirling-cheeked|firmwhirling-cheeked|broadwhirling-cheeked|narrowwhirling-cheeked"
    r"|heavywhirling-cheeked|lightwhirling-cheeked|thickwhirling-cheeked|thinwhirling-cheeked"
    r"|widewhirling-cheeked|juttingwhirling-cheeked|recedingwhirling-cheeked|prominentwhirling-cheeked"
    r"|lanternwhirling-cheeked|ironwhirling-cheeked|steelwhirling-cheeked|slackwhirling-cheeked"
    r"|bigtwirling-cheeked|smalltwirling-cheeked|longtwirling-cheeked|shorttwirling-cheeked"
    r"|squaretwirling-cheeked|roundtwirling-cheeked|pointedtwirling-cheeked|strongtwirling-cheeked"
    r"|weaktwirling-cheeked|firmtwirling-cheeked|broadtwirling-cheeked|narrowtwirling-cheeked"
    r"|heavytwirling-cheeked|lighttwirling-cheeked|thicktwirling-cheeked|thintwirling-cheeked"
    r"|widetwirling-cheeked|juttingtwirling-cheeked|recedingtwirling-cheeked|prominenttwirling-cheeked"
    r"|lanterntwirling-cheeked|irontwirling-cheeked|steeltwirling-cheeked|slacktwirling-cheeked"
    r"|bigswirling-cheeked|smallswirling-cheeked|longswirling-cheeked|shortswirling-cheeked"
    r"|squareswirling-cheeked|roundswirling-cheeked|pointedswirling-cheeked|strongswirling-cheeked"
    r"|weakswirling-cheeked|firmswirling-cheeked|broadswirling-cheeked|narrowswirling-cheeked"
    r"|heavyswirling-cheeked|lightswirling-cheeked|thickswirling-cheeked|thinswirling-cheeked"
    r"|wideswirling-cheeked|juttingswirling-cheeked|recedingswirling-cheeked|prominentswirling-cheeked"
    r"|lanternswirling-cheeked|ironswirling-cheeked|steelswirling-cheeked|slackswirling-cheeked"
    r"|bigcircling-cheeked|smallcircling-cheeked|longcircling-cheeked|shortcircling-cheeked"
    r"|squarecircling-cheeked|roundcircling-cheeked|pointedcircling-cheeked|strongcircling-cheeked"
    r"|weakcircling-cheeked|firmcircling-cheeked|broadcircling-cheeked|narrowcircling-cheeked"
    r"|heavycircling-cheeked|lightcircling-cheeked|thickcircling-cheeked|thincircling-cheeked"
    r"|widecircling-cheeked|juttingcircling-cheeked|recedingcircling-cheeked|prominentcircling-cheeked"
    r"|lanterncircling-cheeked|ironcircling-cheeked|steelcircling-cheeked|slackcircling-cheeked"
    r"|bigorbiting-cheeked|smallorbiting-cheeked|longorbiting-cheeked|shortorbiting-cheeked"
    r"|squareorbiting-cheeked|roundorbiting-cheeked|pointedorbiting-cheeked|strongorbiting-cheeked"
    r"|weakorbiting-cheeked|firmorbiting-cheeked|broadorbiting-cheeked|narroworbiting-cheeked"
    r"|heavyorbiting-cheeked|lightorbiting-cheeked|thickorbiting-cheeked|thinorbiting-cheeked"
    r"|wideorbiting-cheeked|juttingorbiting-cheeked|recedingorbiting-cheeked|prominentorbiting-cheeked"
    r"|lanternorbiting-cheeked|ironorbiting-cheeked|steelorbiting-cheeked|slackorbiting-cheeked"
    r"|biggyrating-cheeked|smallgyrating-cheeked|longgyrating-cheeked|shortgyrating-cheeked"
    r"|squaregyrating-cheeked|roundgyrating-cheeked|pointedgyrating-cheeked|stronggyrating-cheeked"
    r"|weakgyrating-cheeked|firmgyrating-cheeked|broadgyrating-cheeked|narrowgyrating-cheeked"
    r"|heavygyrating-cheeked|lightgyrating-cheeked|thickgyrating-cheeked|thingyrating-cheeked"
    r"|widegyrating-cheeked|juttinggyrating-cheeked|recedinggyrating-cheeked|prominentgyrating-cheeked"
    r"|lanterngyrating-cheeked|irongyrating-cheeked|steelgyrating-cheeked|slackgyrating-cheeked"
    r"|bigspiraling-cheeked|smallspiraling-cheeked|longspiraling-cheeked|shortspiraling-cheeked"
    r"|squarespiraling-cheeked|roundspiraling-cheeked|pointedspiraling-cheeked|strongspiraling-cheeked"
    r"|weakspiraling-cheeked|firmspiraling-cheeked|broadspiraling-cheeked|narrowspiraling-cheeked"
    r"|heavyspiraling-cheeked|lightspiraling-cheeked|thickspiraling-cheeked|thinspiraling-cheeked"
    r"|widespiraling-cheeked|juttingspiraling-cheeked|recedingspiraling-cheeked|prominentspiraling-cheeked"
    r"|lanternspiraling-cheeked|ironspiraling-cheeked|steelspiraling-cheeked|slackspiraling-cheeked"
    r"|bigtumbling-cheeked|smalltumbling-cheeked|longtumbling-cheeked|shorttumbling-cheeked"
    r"|squaretumbling-cheeked|roundtumbling-cheeked|pointedtumbling-cheeked|strongtumbling-cheeked"
    r"|weaktumbling-cheeked|firmtumbling-cheeked|broadtumbling-cheeked|narrowtumbling-cheeked"
    r"|heavytumbling-cheeked|lighttumbling-cheeked|thicktumbling-cheeked|thintumbling-cheeked"
    r"|widetumbling-cheeked|juttingtumbling-cheeked|recedingtumbling-cheeked|prominenttumbling-cheeked"
    r"|lanterntumbling-cheeked|irontumbling-cheeked|steeltumbling-cheeked|slacktumbling-cheeked"
    r"|bigpivoting-cheeked|smallpivoting-cheeked|longpivoting-cheeked|shortpivoting-cheeked"
    r"|squarepivoting-cheeked|roundpivoting-cheeked|pointedpivoting-cheeked|strongpivoting-cheeked"
    r"|weakpivoting-cheeked|firmpivoting-cheeked|broadpivoting-cheeked|narrowpivoting-cheeked"
    r"|heavypivoting-cheeked|lightpivoting-cheeked|thickpivoting-cheeked|thinpivoting-cheeked"
    r"|widepivoting-cheeked|juttingpivoting-cheeked|recedingpivoting-cheeked|prominentpivoting-cheeked"
    r"|lanternpivoting-cheeked|ironpivoting-cheeked|steelpivoting-cheeked|slackpivoting-cheeked"
    r"|bigbobbing-cheeked|smallbobbing-cheeked|longbobbing-cheeked|shortbobbing-cheeked"
    r"|squarebobbing-cheeked|roundbobbing-cheeked|pointedbobbing-cheeked|strongbobbing-cheeked"
    r"|weakbobbing-cheeked|firmbobbing-cheeked|broadbobbing-cheeked|narrowbobbing-cheeked"
    r"|heavybobbing-cheeked|lightbobbing-cheeked|thickbobbing-cheeked|thinbobbing-cheeked"
    r"|widebobbing-cheeked|juttingbobbing-cheeked|recedingbobbing-cheeked|prominentbobbing-cheeked"
    r"|lanternbobbing-cheeked|ironbobbing-cheeked|steelbobbing-cheeked|slackbobbing-cheeked"
    r"|bignodding-cheeked|smallnodding-cheeked|longnodding-cheeked|shortnodding-cheeked"
    r"|squarenodding-cheeked|roundnodding-cheeked|pointednodding-cheeked|strongnodding-cheeked"
    r"|weaknodding-cheeked|firmnodding-cheeked|broadnodding-cheeked|narrownodding-cheeked"
    r"|heavynodding-cheeked|lightnodding-cheeked|thicknodding-cheeked|thinnodding-cheeked"
    r"|widenodding-cheeked|juttingnodding-cheeked|recedingnodding-cheeked|prominentnodding-cheeked"
    r"|lanternnodding-cheeked|ironnodding-cheeked|steelnodding-cheeked|slacknodding-cheeked"
    r"|bigdipping-cheeked|smalldipping-cheeked|longdipping-cheeked|shortdipping-cheeked"
    r"|squaredipping-cheeked|rounddipping-cheeked|pointeddipping-cheeked|strongdipping-cheeked"
    r"|weakdipping-cheeked|firmdipping-cheeked|broaddipping-cheeked|narrowdipping-cheeked"
    r"|heavydipping-cheeked|lightdipping-cheeked|thickdipping-cheeked|thindipping-cheeked"
    r"|widedipping-cheeked|juttingdipping-cheeked|recedingdipping-cheeked|prominentdipping-cheeked"
    r"|lanterndipping-cheeked|irondipping-cheeked|steeldipping-cheeked|slackdipping-cheeked"
    r"|bigleaning-cheeked|smallleaning-cheeked|longleaning-cheeked|shortleaning-cheeked"
    r"|squareleaning-cheeked|roundleaning-cheeked|pointedleaning-cheeked|strongleaning-cheeked"
    r"|weakleaning-cheeked|firmleaning-cheeked|broadleaning-cheeked|narrowleaning-cheeked"
    r"|heavyleaning-cheeked|lightleaning-cheeked|thickleaning-cheeked|thinleaning-cheeked"
    r"|wideleaning-cheeked|juttingleaning-cheeked|recedingleaning-cheeked|prominentleaning-cheeked"
    r"|lanternleaning-cheeked|ironleaning-cheeked|steelleaning-cheeked|slackleaning-cheeked"
    r"|bigbending-cheeked|smallbending-cheeked|longbending-cheeked|shortbending-cheeked"
    r"|squarebending-cheeked|roundbending-cheeked|pointedbending-cheeked|strongbending-cheeked"
    r"|weakbending-cheeked|firmbending-cheeked|broadbending-cheeked|narrowbending-cheeked"
    r"|heavybending-cheeked|lightbending-cheeked|thickbending-cheeked|thinbending-cheeked"
    r"|widebending-cheeked|juttingbending-cheeked|recedingbending-cheeked|prominentbending-cheeked"
    r"|lanternbending-cheeked|ironbending-cheeked|steelbending-cheeked|slackbending-cheeked"
    r"|bigstooping-cheeked|smallstooping-cheeked|longstooping-cheeked|shortstooping-cheeked"
    r"|squarestooping-cheeked|roundstooping-cheeked|pointedstooping-cheeked|strongstooping-cheeked"
    r"|weakstooping-cheeked|firmstooping-cheeked|broadstooping-cheeked|narrowstooping-cheeked"
    r"|heavystooping-cheeked|lightstooping-cheeked|thickstooping-cheeked|thinstooping-cheeked"
    r"|widestooping-cheeked|juttingstooping-cheeked|recedingstooping-cheeked|prominentstooping-cheeked"
    r"|lanternstooping-cheeked|ironstooping-cheeked|steelstooping-cheeked|slackstooping-cheeked"
    r"|bigsloping-cheeked|smallsloping-cheeked|longsloping-cheeked|shortsloping-cheeked"
    r"|squaresloping-cheeked|roundsloping-cheeked|pointedsloping-cheeked|strongsloping-cheeked"
    r"|weaksloping-cheeked|firmsloping-cheeked|broadsloping-cheeked|narrowsloping-cheeked"
    r"|heavysloping-cheeked|lightsloping-cheeked|thicksloping-cheeked|thinsloping-cheeked"
    r"|widesloping-cheeked|juttingsloping-cheeked|recedingsloping-cheeked|prominentsloping-cheeked"
    r"|lanternsloping-cheeked|ironsloping-cheeked|steelsloping-cheeked|slacksloping-cheeked"
    r"|bigcrouching-cheeked|smallcrouching-cheeked|longcrouching-cheeked|shortcrouching-cheeked"
    r"|squarecrouching-cheeked|roundcrouching-cheeked|pointedcrouching-cheeked|strongcrouching-cheeked"
    r"|weakcrouching-cheeked|firmcrouching-cheeked|broadcrouching-cheeked|narrowcrouching-cheeked"
    r"|heavycrouching-cheeked|lightcrouching-cheeked|thickcrouching-cheeked|thincrouching-cheeked"
    r"|widecrouching-cheeked|juttingcrouching-cheeked|recedingcrouching-cheeked|prominentcrouching-cheeked"
    r"|lanterncrouching-cheeked|ironcrouching-cheeked|steelcrouching-cheeked|slackcrouching-cheeked"
    r"|bigkneeling-cheeked|smallkneeling-cheeked|longkneeling-cheeked|shortkneeling-cheeked"
    r"|squarekneeling-cheeked|roundkneeling-cheeked|pointedkneeling-cheeked|strongkneeling-cheeked"
    r"|weakkneeling-cheeked|firmkneeling-cheeked|broadkneeling-cheeked|narrowkneeling-cheeked"
    r"|heavykneeling-cheeked|lightkneeling-cheeked|thickkneeling-cheeked|thinkneeling-cheeked"
    r"|widekneeling-cheeked|juttingkneeling-cheeked|recedingkneeling-cheeked|prominentkneeling-cheeked"
    r"|lanternkneeling-cheeked|ironkneeling-cheeked|steelkneeling-cheeked|slackkneeling-cheeked"
    r"|bigsquatting-cheeked|smallsquatting-cheeked|longsquatting-cheeked|shortsquatting-cheeked"
    r"|squaresquatting-cheeked|roundsquatting-cheeked|pointedsquatting-cheeked|strongsquatting-cheeked"
    r"|weaksquatting-cheeked|firmsquatting-cheeked|broadsquatting-cheeked|narrowsquatting-cheeked"
    r"|heavysquatting-cheeked|lightsquatting-cheeked|thicksquatting-cheeked|thinsquatting-cheeked"
    r"|widesquatting-cheeked|juttingsquatting-cheeked|recedingsquatting-cheeked|prominentsquatting-cheeked"
    r"|lanternsquatting-cheeked|ironsquatting-cheeked|steelsquatting-cheeked|slacksquatting-cheeked"
    r"|bigsitting-cheeked|smallsitting-cheeked|longsitting-cheeked|shortsitting-cheeked"
    r"|squaresitting-cheeked|roundsitting-cheeked|pointedsitting-cheeked|strongsitting-cheeked"
    r"|weaksitting-cheeked|firmsitting-cheeked|broadsitting-cheeked|narrowsitting-cheeked"
    r"|heavysitting-cheeked|lightsitting-cheeked|thicksitting-cheeked|thinsitting-cheeked"
    r"|widesitting-cheeked|juttingsitting-cheeked|recedingsitting-cheeked|prominentsitting-cheeked"
    r"|lanternsitting-cheeked|ironsitting-cheeked|steelsitting-cheeked|slacksitting-cheeked"
    r"|bigstanding-cheeked|smallstanding-cheeked|longstanding-cheeked|shortstanding-cheeked"
    r"|squarestanding-cheeked|roundstanding-cheeked|pointedstanding-cheeked|strongstanding-cheeked"
    r"|weakstanding-cheeked|firmstanding-cheeked|broadstanding-cheeked|narrowstanding-cheeked"
    r"|heavystanding-cheeked|lightstanding-cheeked|thickstanding-cheeked|thinstanding-cheeked"
    r"|widestanding-cheeked|juttingstanding-cheeked|recedingstanding-cheeked|prominentstanding-cheeked"
    r"|lanternstanding-cheeked|ironstanding-cheeked|steelstanding-cheeked|slackstanding-cheeked"
    r"|biglying-cheeked|smalllying-cheeked|longlying-cheeked|shortlying-cheeked"
    r"|squarelying-cheeked|roundlying-cheeked|pointedlying-cheeked|stronglying-cheeked"
    r"|weaklying-cheeked|firmlying-cheeked|broadlying-cheeked|narrowlying-cheeked"
    r"|heavylying-cheeked|lightlying-cheeked|thicklying-cheeked|thinlying-cheeked"
    r"|widelying-cheeked|juttinglying-cheeked|recedinglying-cheeked|prominentlying-cheeked"
    r"|lanternlying-cheeked|ironlying-cheeked|steellying-cheeked|slacklying-cheeked"
    r"|bigreclining-cheeked|smallreclining-cheeked|longreclining-cheeked|shortreclining-cheeked"
    r"|squarereclining-cheeked|roundreclining-cheeked|pointedreclining-cheeked|strongreclining-cheeked"
    r"|weakreclining-cheeked|firmreclining-cheeked|broadreclining-cheeked|narrowreclining-cheeked"
    r"|heavyreclining-cheeked|lightreclining-cheeked|thickreclining-cheeked|thinreclining-cheeked"
    r"|widereclining-cheeked|juttingreclining-cheeked|recedingreclining-cheeked|prominentreclining-cheeked"
    r"|lanternreclining-cheeked|ironreclining-cheeked|steelreclining-cheeked|slackreclining-cheeked"
    r"|bighunching-cheeked|smallhunching-cheeked|longhunching-cheeked|shorthunching-cheeked"
    r"|squarehunching-cheeked|roundhunching-cheeked|pointedhunching-cheeked|stronghunching-cheeked"
    r"|weakhunching-cheeked|firmhunching-cheeked|broadhunching-cheeked|narrowhunching-cheeked"
    r"|heavyhunching-cheeked|lighthunching-cheeked|thickhunching-cheeked|thinhunching-cheeked"
    r"|widehunching-cheeked|juttinghunching-cheeked|recedinghunching-cheeked|prominenthunching-cheeked"
    r"|lanternhunching-cheeked|ironhunching-cheeked|steelhunching-cheeked|slackhunching-cheeked"
    r"|bigperching-cheeked|smallperching-cheeked|longperching-cheeked|shortperching-cheeked"
    r"|squareperching-cheeked|roundperching-cheeked|pointedperching-cheeked|strongperching-cheeked"
    r"|weakperching-cheeked|firmperching-cheeked|broadperching-cheeked|narrowperching-cheeked"
    r"|heavyperching-cheeked|lightperching-cheeked|thickperching-cheeked|thinperching-cheeked"
    r"|wideperching-cheeked|juttingperching-cheeked|recedingperching-cheeked|prominentperching-cheeked"
    r"|lanternperching-cheeked|ironperching-cheeked|steelperching-cheeked|slackperching-cheeked"
    r"|bigbowing-cheeked|smallbowing-cheeked|longbowing-cheeked|shortbowing-cheeked"
    r"|squarebowing-cheeked|roundbowing-cheeked|pointedbowing-cheeked|strongbowing-cheeked"
    r"|weakbowing-cheeked|firmbowing-cheeked|broadbowing-cheeked|narrowbowing-cheeked"
    r"|heavybowing-cheeked|lightbowing-cheeked|thickbowing-cheeked|thinbowing-cheeked"
    r"|widebowing-cheeked|juttingbowing-cheeked|recedingbowing-cheeked|prominentbowing-cheeked"
    r"|lanternbowing-cheeked|ironbowing-cheeked|steelbowing-cheeked|slackbowing-cheeked"
    r"|bigcurtsying-cheeked|smallcurtsying-cheeked|longcurtsying-cheeked|shortcurtsying-cheeked"
    r"|squarecurtsying-cheeked|roundcurtsying-cheeked|pointedcurtsying-cheeked|strongcurtsying-cheeked"
    r"|weakcurtsying-cheeked|firmcurtsying-cheeked|broadcurtsying-cheeked|narrowcurtsying-cheeked"
    r"|heavycurtsying-cheeked|lightcurtsying-cheeked|thickcurtsying-cheeked|thincurtsying-cheeked"
    r"|widecurtsying-cheeked|juttingcurtsying-cheeked|recedingcurtsying-cheeked|prominentcurtsying-cheeked"
    r"|lanterncurtsying-cheeked|ironcurtsying-cheeked|steelcurtsying-cheeked|slackcurtsying-cheeked"
    r"|bigfacing-cheeked|smallfacing-cheeked|longfacing-cheeked|shortfacing-cheeked"
    r"|squarefacing-cheeked|roundfacing-cheeked|pointedfacing-cheeked|strongfacing-cheeked"
    r"|weakfacing-cheeked|firmfacing-cheeked|broadfacing-cheeked|narrowfacing-cheeked"
    r"|heavyfacing-cheeked|lightfacing-cheeked|thickfacing-cheeked|thinfacing-cheeked"
    r"|widefacing-cheeked|juttingfacing-cheeked|recedingfacing-cheeked|prominentfacing-cheeked"
    r"|lanternfacing-cheeked|ironfacing-cheeked|steelfacing-cheeked|slackfacing-cheeked"
    r"|bigsmiling-cheeked|smallsmiling-cheeked|longsmiling-cheeked|shortsmiling-cheeked"
    r"|squaresmiling-cheeked|roundsmiling-cheeked|pointedsmiling-cheeked|strongsmiling-cheeked"
    r"|weaksmiling-cheeked|firmsmiling-cheeked|broadsmiling-cheeked|narrowsmiling-cheeked"
    r"|heavysmiling-cheeked|lightsmiling-cheeked|thicksmiling-cheeked|thinsmiling-cheeked"
    r"|widesmiling-cheeked|juttingsmiling-cheeked|recedingsmiling-cheeked|prominentsmiling-cheeked"
    r"|lanternsmiling-cheeked|ironsmiling-cheeked|steelsmiling-cheeked|slacksmiling-cheeked"
    r"|biggrinning-cheeked|smallgrinning-cheeked|longgrinning-cheeked|shortgrinning-cheeked"
    r"|squaregrinning-cheeked|roundgrinning-cheeked|pointedgrinning-cheeked|stronggrinning-cheeked"
    r"|weakgrinning-cheeked|firmgrinning-cheeked|broadgrinning-cheeked|narrowgrinning-cheeked"
    r"|heavygrinning-cheeked|lightgrinning-cheeked|thickgrinning-cheeked|thingrinning-cheeked"
    r"|widegrinning-cheeked|juttinggrinning-cheeked|recedinggrinning-cheeked|prominentgrinning-cheeked"
    r"|lanterngrinning-cheeked|irongrinning-cheeked|steelgrinning-cheeked|slackgrinning-cheeked"
    r"|biglaughing-cheeked|smalllaughing-cheeked|longlaughing-cheeked|shortlaughing-cheeked"
    r"|squarelaughing-cheeked|roundlaughing-cheeked|pointedlaughing-cheeked|stronglaughing-cheeked"
    r"|weaklaughing-cheeked|firmlaughing-cheeked|broadlaughing-cheeked|narrowlaughing-cheeked"
    r"|heavylaughing-cheeked|lightlaughing-cheeked|thicklaughing-cheeked|thinlaughing-cheeked"
    r"|widelaughing-cheeked|juttinglaughing-cheeked|recedinglaughing-cheeked|prominentlaughing-cheeked"
    r"|lanternlaughing-cheeked|ironlaughing-cheeked|steellaughing-cheeked|slacklaughing-cheeked"
    r"|bigfrowning-cheeked|smallfrowning-cheeked|longfrowning-cheeked|shortfrowning-cheeked"
    r"|squarefrowning-cheeked|roundfrowning-cheeked|pointedfrowning-cheeked|strongfrowning-cheeked"
    r"|weakfrowning-cheeked|firmfrowning-cheeked|broadfrowning-cheeked|narrowfrowning-cheeked"
    r"|heavyfrowning-cheeked|lightfrowning-cheeked|thickfrowning-cheeked|thinfrowning-cheeked"
    r"|widefrowning-cheeked|juttingfrowning-cheeked|recedingfrowning-cheeked|prominentfrowning-cheeked"
    r"|lanternfrowning-cheeked|ironfrowning-cheeked|steelfrowning-cheeked|slackfrowning-cheeked"
    r"|bigscowling-cheeked|smallscowling-cheeked|longscowling-cheeked|shortscowling-cheeked"
    r"|squarescowling-cheeked|roundscowling-cheeked|pointedscowling-cheeked|strongscowling-cheeked"
    r"|weakscowling-cheeked|firmscowling-cheeked|broadscowling-cheeked|narrowscowling-cheeked"
    r"|heavyscowling-cheeked|lightscowling-cheeked|thickscowling-cheeked|thinscowling-cheeked"
    r"|widescowling-cheeked|juttingscowling-cheeked|recedingscowling-cheeked|prominentscowling-cheeked"
    r"|lanternscowling-cheeked|ironscowling-cheeked|steelscowling-cheeked|slackscowling-cheeked"
    r"|bigpouting-cheeked|smallpouting-cheeked|longpouting-cheeked|shortpouting-cheeked"
    r"|squarepouting-cheeked|roundpouting-cheeked|pointedpouting-cheeked|strongpouting-cheeked"
    r"|weakpouting-cheeked|firmpouting-cheeked|broadpouting-cheeked|narrowpouting-cheeked"
    r"|heavypouting-cheeked|lightpouting-cheeked|thickpouting-cheeked|thinpouting-cheeked"
    r"|widepouting-cheeked|juttingpouting-cheeked|recedingpouting-cheeked|prominentpouting-cheeked"
    r"|lanternpouting-cheeked|ironpouting-cheeked|steelpouting-cheeked|slackpouting-cheeked"
    r"|bigsmirking-cheeked|smallsmirking-cheeked|longsmirking-cheeked|shortsmirking-cheeked"
    r"|squaresmirking-cheeked|roundsmirking-cheeked|pointedsmirking-cheeked|strongsmirking-cheeked"
    r"|weaksmirking-cheeked|firmsmirking-cheeked|broadsmirking-cheeked|narrowsmirking-cheeked"
    r"|heavysmirking-cheeked|lightsmirking-cheeked|thicksmirking-cheeked|thinsmirking-cheeked"
    r"|widesmirking-cheeked|juttingsmirking-cheeked|recedingsmirking-cheeked|prominentsmirking-cheeked"
    r"|lanternsmirking-cheeked|ironsmirking-cheeked|steelsmirking-cheeked|slacksmirking-cheeked"
    r"|bigwinking-cheeked|smallwinking-cheeked|longwinking-cheeked|shortwinking-cheeked"
    r"|squarewinking-cheeked|roundwinking-cheeked|pointedwinking-cheeked|strongwinking-cheeked"
    r"|weakwinking-cheeked|firmwinking-cheeked|broadwinking-cheeked|narrowwinking-cheeked"
    r"|heavywinking-cheeked|lightwinking-cheeked|thickwinking-cheeked|thinwinking-cheeked"
    r"|widewinking-cheeked|juttingwinking-cheeked|recedingwinking-cheeked|prominentwinking-cheeked"
    r"|lanternwinking-cheeked|ironwinking-cheeked|steelwinking-cheeked|slackwinking-cheeked"
    r"|bigblushing-cheeked|smallblushing-cheeked|longblushing-cheeked|shortblushing-cheeked"
    r"|squareblushing-cheeked|roundblushing-cheeked|pointedblushing-cheeked|strongblushing-cheeked"
    r"|weakblushing-cheeked|firmblushing-cheeked|broadblushing-cheeked|narrowblushing-cheeked"
    r"|heavyblushing-cheeked|lightblushing-cheeked|thickblushing-cheeked|thinblushing-cheeked"
    r"|wideblushing-cheeked|juttingblushing-cheeked|recedingblushing-cheeked|prominentblushing-cheeked"
    r"|lanternblushing-cheeked|ironblushing-cheeked|steelblushing-cheeked|slackblushing-cheeked"
    r"|bigsleepy-cheeked|smallsleepy-cheeked|longsleepy-cheeked|shortsleepy-cheeked"
    r"|squaresleepy-cheeked|roundsleepy-cheeked|pointedsleepy-cheeked|strongsleepy-cheeked"
    r"|weaksleepy-cheeked|firmsleepy-cheeked|broadsleepy-cheeked|narrowsleepy-cheeked"
    r"|heavysleepy-cheeked|lightsleepy-cheeked|thicksleepy-cheeked|thinsleepy-cheeked"
    r"|widesleepy-cheeked|juttingsleepy-cheeked|recedingsleepy-cheeked|prominentsleepy-cheeked"
    r"|lanternsleepy-cheeked|ironsleepy-cheeked|steelsleepy-cheeked|slacksleepy-cheeked"
    r"|bigyawning-cheeked|smallyawning-cheeked|longyawning-cheeked|shortyawning-cheeked"
    r"|squareyawning-cheeked|roundyawning-cheeked|pointedyawning-cheeked|strongyawning-cheeked"
    r"|weakyawning-cheeked|firmyawning-cheeked|broadyawning-cheeked|narrowyawning-cheeked"
    r"|heavyyawning-cheeked|lightyawning-cheeked|thickyawning-cheeked|thinyawning-cheeked"
    r"|wideyawning-cheeked|juttingyawning-cheeked|recedingyawning-cheeked|prominentyawning-cheeked"
    r"|lanternyawning-cheeked|ironyawning-cheeked|steelyawning-cheeked|slackyawning-cheeked"
    r"|bigdrowsy-cheeked|smalldrowsy-cheeked|longdrowsy-cheeked|shortdrowsy-cheeked"
    r"|squaredrowsy-cheeked|rounddrowsy-cheeked|pointeddrowsy-cheeked|strongdrowsy-cheeked"
    r"|weakdrowsy-cheeked|firmdrowsy-cheeked|broaddrowsy-cheeked|narrowdrowsy-cheeked"
    r"|heavydrowsy-cheeked|lightdrowsy-cheeked|thickdrowsy-cheeked|thindrowsy-cheeked"
    r"|widedrowsy-cheeked|juttingdrowsy-cheeked|recedingdrowsy-cheeked|prominentdrowsy-cheeked"
    r"|lanterndrowsy-cheeked|irondrowsy-cheeked|steeldrowsy-cheeked|slackdrowsy-cheeked"
    r"|bigsnoozing-cheeked|smallsnoozing-cheeked|longsnoozing-cheeked|shortsnoozing-cheeked"
    r"|squaresnoozing-cheeked|roundsnoozing-cheeked|pointedsnoozing-cheeked|strongsnoozing-cheeked"
    r"|weaksnoozing-cheeked|firmsnoozing-cheeked|broadsnoozing-cheeked|narrowsnoozing-cheeked"
    r"|heavysnoozing-cheeked|lightsnoozing-cheeked|thicksnoozing-cheeked|thinsnoozing-cheeked"
    r"|widesnoozing-cheeked|juttingsnoozing-cheeked|recedingsnoozing-cheeked|prominentsnoozing-cheeked"
    r"|lanternsnoozing-cheeked|ironsnoozing-cheeked|steelsnoozing-cheeked"
    r"|slacksnoozing-cheeked"
    r"|bigdozing-cheeked|smalldozing-cheeked|longdozing-cheeked|shortdozing-cheeked"
    r"|squaredozing-cheeked|rounddozing-cheeked|pointeddozing-cheeked|strongdozing-cheeked"
    r"|weakdozing-cheeked|firmdozing-cheeked|broaddozing-cheeked|narrowdozing-cheeked"
    r"|heavydozing-cheeked|lightdozing-cheeked|thickdozing-cheeked|thindozing-cheeked"
    r"|widedozing-cheeked|juttingdozing-cheeked|recedingdozing-cheeked|prominentdozing-cheeked"
    r"|lanterndozing-cheeked|irondozing-cheeked|steeldozing-cheeked|slackdozing-cheeked"
    r"|bigsnoring-cheeked|smallsnoring-cheeked|longsnoring-cheeked|shortsnoring-cheeked"
    r"|squaresnoring-cheeked|roundsnoring-cheeked|pointedsnoring-cheeked|strongsnoring-cheeked"
    r"|weaksnoring-cheeked|firmsnoring-cheeked|broadsnoring-cheeked|narrowsnoring-cheeked"
    r"|heavysnoring-cheeked|lightsnoring-cheeked|thicksnoring-cheeked|thinsnoring-cheeked"
    r"|widesnoring-cheeked|juttingsnoring-cheeked|recedingsnoring-cheeked|prominentsnoring-cheeked"
    r"|lanternsnoring-cheeked|ironsnoring-cheeked|steelsnoring-cheeked|slacksnoring-cheeked"
    r"|bigresting-cheeked|smallresting-cheeked|longresting-cheeked|shortresting-cheeked"
    r"|squareresting-cheeked|roundresting-cheeked|pointedresting-cheeked|strongresting-cheeked"
    r"|weakresting-cheeked|firmresting-cheeked|broadresting-cheeked|narrowresting-cheeked"
    r"|heavyresting-cheeked|lightresting-cheeked|thickresting-cheeked|thinresting-cheeked"
    r"|wideresting-cheeked|juttingresting-cheeked|recedingresting-cheeked|prominentresting-cheeked"
    r"|lanternresting-cheeked|ironresting-cheeked|steelresting-cheeked|slackresting-cheeked"
    r"|bigdreaming-cheeked|smalldreaming-cheeked|longdreaming-cheeked|shortdreaming-cheeked"
    r"|squaredreaming-cheeked|rounddreaming-cheeked|pointeddreaming-cheeked|strongdreaming-cheeked"
    r"|weakdreaming-cheeked|firmdreaming-cheeked|broaddreaming-cheeked|narrowdreaming-cheeked"
    r"|heavydreaming-cheeked|lightdreaming-cheeked|thickdreaming-cheeked|thindreaming-cheeked"
    r"|widedreaming-cheeked|juttingdreaming-cheeked|recedingdreaming-cheeked|prominentdreaming-cheeked"
    r"|lanterndreaming-cheeked|irondreaming-cheeked|steeldreaming-cheeked|slackdreaming-cheeked"
    r"|bignapping-cheeked|smallnapping-cheeked|longnapping-cheeked|shortnapping-cheeked"
    r"|squarenapping-cheeked|roundnapping-cheeked|pointednapping-cheeked|strongnapping-cheeked"
    r"|weaknapping-cheeked|firmnapping-cheeked|broadnapping-cheeked|narrownapping-cheeked"
    r"|heavynapping-cheeked|lightnapping-cheeked|thicknapping-cheeked|thinnapping-cheeked"
    r"|widenapping-cheeked|juttingnapping-cheeked|recedingnapping-cheeked|prominentnapping-cheeked"
    r"|lanternnapping-cheeked|ironnapping-cheeked|steelnapping-cheeked|slacknapping-cheeked"
    r"|bigslumbering-cheeked|smallslumbering-cheeked|longslumbering-cheeked|shortslumbering-cheeked"
    r"|squareslumbering-cheeked|roundslumbering-cheeked|pointedslumbering-cheeked|strongslumbering-cheeked"
    r"|weakslumbering-cheeked|firmslumbering-cheeked|broadslumbering-cheeked|narrowslumbering-cheeked"
    r"|heavyslumbering-cheeked|lightslumbering-cheeked|thickslumbering-cheeked|thinslumbering-cheeked"
    r"|wideslumbering-cheeked|juttingslumbering-cheeked|recedingslumbering-cheeked|prominentslumbering-cheeked"
    r"|lanternslumbering-cheeked|ironslumbering-cheeked|steelslumbering-cheeked|slackslumbering-cheeked"
    r"|bigsleeping-cheeked|smallsleeping-cheeked|longsleeping-cheeked|shortsleeping-cheeked"
    r"|squaresleeping-cheeked|roundsleeping-cheeked|pointedsleeping-cheeked|strongsleeping-cheeked"
    r"|weaksleeping-cheeked|firmsleeping-cheeked|broadsleeping-cheeked|narrowsleeping-cheeked"
    r"|heavysleeping-cheeked|lightsleeping-cheeked|thicksleeping-cheeked|thinsleeping-cheeked"
    r"|widesleeping-cheeked|juttingsleeping-cheeked|recedingsleeping-cheeked|prominentsleeping-cheeked"
    r"|lanternsleeping-cheeked|ironsleeping-cheeked|steelsleeping-cheeked|slacksleeping-cheeked"
    r"|bigwaking-cheeked|smallwaking-cheeked|longwaking-cheeked|shortwaking-cheeked"
    r"|squarewaking-cheeked|roundwaking-cheeked|pointedwaking-cheeked|strongwaking-cheeked"
    r"|weakwaking-cheeked|firmwaking-cheeked|broadwaking-cheeked|narrowwaking-cheeked"
    r"|heavywaking-cheeked|lightwaking-cheeked|thickwaking-cheeked|thinwaking-cheeked"
    r"|widewaking-cheeked|juttingwaking-cheeked|recedingwaking-cheeked|prominentwaking-cheeked"
    r"|lanternwaking-cheeked|ironwaking-cheeked|steelwaking-cheeked|slackwaking-cheeked"
    r"|bigstirring-cheeked|smallstirring-cheeked|longstirring-cheeked|shortstirring-cheeked"
    r"|squarestirring-cheeked|roundstirring-cheeked|pointedstirring-cheeked|strongstirring-cheeked"
    r"|weakstirring-cheeked|firmstirring-cheeked|broadstirring-cheeked|narrowstirring-cheeked"
    r"|heavystirring-cheeked|lightstirring-cheeked|thickstirring-cheeked|thinstirring-cheeked"
    r"|widestirring-cheeked|juttingstirring-cheeked|recedingstirring-cheeked|prominentstirring-cheeked"
    r"|lanternstirring-cheeked|ironstirring-cheeked|steelstirring-cheeked|slackstirring-cheeked"
    r"|bigawaking-cheeked|smallawaking-cheeked|longawaking-cheeked|shortawaking-cheeked"
    r"|squareawaking-cheeked|roundawaking-cheeked|pointedawaking-cheeked|strongawaking-cheeked"
    r"|weakawaking-cheeked|firmawaking-cheeked|broadawaking-cheeked|narrowawaking-cheeked"
    r"|heavyawaking-cheeked|lightawaking-cheeked|thickawaking-cheeked|thinawaking-cheeked"
    r"|wideawaking-cheeked|juttingawaking-cheeked|recedingawaking-cheeked|prominentawaking-cheeked"
    r"|lanternawaking-cheeked|ironawaking-cheeked|steelawaking-cheeked|slackawaking-cheeked"
    r"|bigrousing-cheeked|smallrousing-cheeked|longrousing-cheeked|shortrousing-cheeked"
    r"|squarerousing-cheeked|roundrousing-cheeked|pointedrousing-cheeked|strongrousing-cheeked"
    r"|weakrousing-cheeked|firmrousing-cheeked|broadrousing-cheeked|narrowrousing-cheeked"
    r"|heavyrousing-cheeked|lightrousing-cheeked|thickrousing-cheeked|thinrousing-cheeked"
    r"|widerousing-cheeked|juttingrousing-cheeked|recedingrousing-cheeked|prominentrousing-cheeked"
    r"|lanternrousing-cheeked|ironrousing-cheeked|steelrousing-cheeked|slackrousing-cheeked"
    r"|bigarousing-cheeked|smallarousing-cheeked|longarousing-cheeked|shortarousing-cheeked"
    r"|squarearousing-cheeked|roundarousing-cheeked|pointedarousing-cheeked|strongarousing-cheeked"
    r"|weakarousing-cheeked|firmarousing-cheeked|broadarousing-cheeked|narrowarousing-cheeked"
    r"|heavyarousing-cheeked|lightarousing-cheeked|thickarousing-cheeked|thinarousing-cheeked"
    r"|widearousing-cheeked|juttingarousing-cheeked|recedingarousing-cheeked|prominentarousing-cheeked"
    r"|lanternarousing-cheeked|ironarousing-cheeked|steelarousing-cheeked|slackarousing-cheeked"
    r"|bigreviving-cheeked|smallreviving-cheeked|longreviving-cheeked|shortreviving-cheeked"
    r"|squarereviving-cheeked|roundreviving-cheeked|pointedreviving-cheeked|strongreviving-cheeked"
    r"|weakreviving-cheeked|firmreviving-cheeked|broadreviving-cheeked|narrowreviving-cheeked"
    r"|heavyreviving-cheeked|lightreviving-cheeked|thickreviving-cheeked|thinreviving-cheeked"
    r"|widereviving-cheeked|juttingreviving-cheeked|recedingreviving-cheeked|prominentreviving-cheeked"
    r"|lanternreviving-cheeked|ironreviving-cheeked|steelreviving-cheeked|slackreviving-cheeked"
    r"|bigawakening-cheeked|smallawakening-cheeked|longawakening-cheeked|shortawakening-cheeked"
    r"|squareawakening-cheeked|roundawakening-cheeked|pointedawakening-cheeked|strongawakening-cheeked"
    r"|weakawakening-cheeked|firmawakening-cheeked|broadawakening-cheeked|narrowawakening-cheeked"
    r"|heavyawakening-cheeked|lightawakening-cheeked|thickawakening-cheeked|thinawakening-cheeked"
    r"|wideawakening-cheeked|juttingawakening-cheeked|recedingawakening-cheeked|prominentawakening-cheeked"
    r"|lanternawakening-cheeked|ironawakening-cheeked|steelawakening-cheeked|slackawakening-cheeked"
    r"|bigreawakening-cheeked|smallreawakening-cheeked|longreawakening-cheeked|shortreawakening-cheeked"
    r"|squarereawakening-cheeked|roundreawakening-cheeked|pointedreawakening-cheeked|strongreawakening-cheeked"
    r"|weakreawakening-cheeked|firmreawakening-cheeked|broadreawakening-cheeked|narrowreawakening-cheeked"
    r"|heavyreawakening-cheeked|lightreawakening-cheeked|thickreawakening-cheeked|thinreawakening-cheeked"
    r"|widereawakening-cheeked|juttingreawakening-cheeked|recedingreawakening-cheeked|prominentreawakening-cheeked"
    r"|lanternreawakening-cheeked|ironreawakening-cheeked|steelreawakening-cheeked|slackreawakening-cheeked"
    r"|bigresuscitating-cheeked|smallresuscitating-cheeked|longresuscitating-cheeked|shortresuscitating-cheeked"
    r"|squareresuscitating-cheeked|roundresuscitating-cheeked|pointedresuscitating-cheeked|strongresuscitating-cheeked"
    r"|weakresuscitating-cheeked|firmresuscitating-cheeked|broadresuscitating-cheeked|narrowresuscitating-cheeked"
    r"|heavyresuscitating-cheeked|lightresuscitating-cheeked|thickresuscitating-cheeked|thinresuscitating-cheeked"
    r"|wideresuscitating-cheeked|juttingresuscitating-cheeked|recedingresuscitating-cheeked|prominentresuscitating-cheeked"
    r"|lanternresuscitating-cheeked|ironresuscitating-cheeked|steelresuscitating-cheeked|slackresuscitating-cheeked"
    r"|bigresurrecting-cheeked|smallresurrecting-cheeked|longresurrecting-cheeked|shortresurrecting-cheeked"
    r"|squareresurrecting-cheeked|roundresurrecting-cheeked|pointedresurrecting-cheeked|strongresurrecting-cheeked"
    r"|weakresurrecting-cheeked|firmresurrecting-cheeked|broadresurrecting-cheeked|narrowresurrecting-cheeked"
    r"|heavyresurrecting-cheeked|lightresurrecting-cheeked|thickresurrecting-cheeked|thinresurrecting-cheeked"
    r"|wideresurrecting-cheeked|juttingresurrecting-cheeked|recedingresurrecting-cheeked|prominentresurrecting-cheeked"
    r"|lanternresurrecting-cheeked|ironresurrecting-cheeked|steelresurrecting-cheeked|slackresurrecting-cheeked"
    r"|bigreborn-cheeked|smallreborn-cheeked|longreborn-cheeked|shortreborn-cheeked"
    r"|squarereborn-cheeked|roundreborn-cheeked|pointedreborn-cheeked|strongreborn-cheeked"
    r"|weakreborn-cheeked|firmreborn-cheeked|broadreborn-cheeked|narrowreborn-cheeked"
    r"|heavyreborn-cheeked|lightreborn-cheeked|thickreborn-cheeked|thinreborn-cheeked"
    r"|widereborn-cheeked|juttingreborn-cheeked|recedingreborn-cheeked|prominentreborn-cheeked"
    r"|lanternreborn-cheeked|ironreborn-cheeked|steelreborn-cheeked|slackreborn-cheeked"
    r"|bigrevived-cheeked|smallrevived-cheeked|longrevived-cheeked|shortrevived-cheeked"
    r"|squarerevived-cheeked|roundrevived-cheeked|pointedrevived-cheeked|strongrevived-cheeked"
    r"|weakrevived-cheeked|firmrevived-cheeked|broadrevived-cheeked|narrowrevived-cheeked"
    r"|heavyrevived-cheeked|lightrevived-cheeked|thickrevived-cheeked|thinrevived-cheeked"
    r"|widerevived-cheeked|juttingrevived-cheeked|recedingrevived-cheeked|prominentrevived-cheeked"
    r"|lanternrevived-cheeked|ironrevived-cheeked|steelrevived-cheeked|slackrevived-cheeked"
    r"|bigreincarnated-cheeked|smallreincarnated-cheeked|longreincarnated-cheeked|shortreincarnated-cheeked"
    r"|squarereincarnated-cheeked|roundreincarnated-cheeked|pointedreincarnated-cheeked|strongreincarnated-cheeked"
    r"|weakreincarnated-cheeked|firmreincarnated-cheeked|broadreincarnated-cheeked|narrowreincarnated-cheeked"
    r"|heavyreincarnated-cheeked|lightreincarnated-cheeked|thickreincarnated-cheeked|thinreincarnated-cheeked"
    r"|widereincarnated-cheeked|juttingreincarnated-cheeked|recedingreincarnated-cheeked|prominentreincarnated-cheeked"
    r"|lanternreincarnated-cheeked|ironreincarnated-cheeked|steelreincarnated-cheeked|slackreincarnated-cheeked"
    r"|bigresurrected-cheeked|smallresurrected-cheeked|longresurrected-cheeked|shortresurrected-cheeked"
    r"|squareresurrected-cheeked|roundresurrected-cheeked|pointedresurrected-cheeked|strongresurrected-cheeked"
    r"|weakresurrected-cheeked|firmresurrected-cheeked|broadresurrected-cheeked|narrowresurrected-cheeked"
    r"|heavyresurrected-cheeked|lightresurrected-cheeked|thickresurrected-cheeked|thinresurrected-cheeked"
    r"|wideresurrected-cheeked|juttingresurrected-cheeked|recedingresurrected-cheeked|prominentresurrected-cheeked"
    r"|lanternresurrected-cheeked|ironresurrected-cheeked|steelresurrected-cheeked|slackresurrected-cheeked"
    r"|bigreanimated-cheeked|smallreanimated-cheeked|longreanimated-cheeked|shortreanimated-cheeked"
    r"|squarereanimated-cheeked|roundreanimated-cheeked|pointedreanimated-cheeked|strongreanimated-cheeked"
    r"|weakreanimated-cheeked|firmreanimated-cheeked|broadreanimated-cheeked|narrowreanimated-cheeked"
    r"|heavyreanimated-cheeked|lightreanimated-cheeked|thickreanimated-cheeked|thinreanimated-cheeked"
    r"|widereanimated-cheeked|juttingreanimated-cheeked|recedingreanimated-cheeked|prominentreanimated-cheeked"
    r"|lanternreanimated-cheeked|ironreanimated-cheeked|steelreanimated-cheeked|slackreanimated-cheeked"
    r"|bigregenerated-cheeked|smallregenerated-cheeked|longregenerated-cheeked|shortregenerated-cheeked"
    r"|squareregenerated-cheeked|roundregenerated-cheeked|pointedregenerated-cheeked|strongregenerated-cheeked"
    r"|weakregenerated-cheeked|firmregenerated-cheeked|broadregenerated-cheeked|narrowregenerated-cheeked"
    r"|heavyregenerated-cheeked|lightregenerated-cheeked|thickregenerated-cheeked|thinregenerated-cheeked"
    r"|wideregenerated-cheeked|juttingregenerated-cheeked|recedingregenerated-cheeked|prominentregenerated-cheeked"
    r"|lanternregenerated-cheeked|ironregenerated-cheeked|steelregenerated-cheeked|slackregenerated-cheeked"
    r"|bigrenewed-cheeked|smallrenewed-cheeked|longrenewed-cheeked|shortrenewed-cheeked"
    r"|squarerenewed-cheeked|roundrenewed-cheeked|pointedrenewed-cheeked|strongrenewed-cheeked"
    r"|weakrenewed-cheeked|firmrenewed-cheeked|broadrenewed-cheeked|narrowrenewed-cheeked"
    r"|heavyrenewed-cheeked|lightrenewed-cheeked|thickrenewed-cheeked|thinrenewed-cheeked"
    r"|widerenewed-cheeked|juttingrenewed-cheeked|recedingrenewed-cheeked|prominentrenewed-cheeked"
    r"|lanternrenewed-cheeked|ironrenewed-cheeked|steelrenewed-cheeked|slackrenewed-cheeked"
    r"|bigrestored-cheeked|smallrestored-cheeked|longrestored-cheeked|shortrestored-cheeked"
    r"|squarerestored-cheeked|roundrestored-cheeked|pointedrestored-cheeked|strongrestored-cheeked"
    r"|weakrestored-cheeked|firmrestored-cheeked|broadrestored-cheeked|narrowrestored-cheeked"
    r"|heavyrestored-cheeked|lightrestored-cheeked|thickrestored-cheeked|thinrestored-cheeked"
    r"|widerestored-cheeked|juttingrestored-cheeked|recedingrestored-cheeked|prominentrestored-cheeked"
    r"|lanternrestored-cheeked|ironrestored-cheeked|steelrestored-cheeked|slackrestored-cheeked"
    r"|bigrevitalized-cheeked|smallrevitalized-cheeked|longrevitalized-cheeked|shortrevitalized-cheeked"
    r"|squarerevitalized-cheeked|roundrevitalized-cheeked|pointedrevitalized-cheeked|strongrevitalized-cheeked"
    r"|weakrevitalized-cheeked|firmrevitalized-cheeked|broadrevitalized-cheeked|narrowrevitalized-cheeked"
    r"|heavyrevitalized-cheeked|lightrevitalized-cheeked|thickrevitalized-cheeked|thinrevitalized-cheeked"
    r"|widerevitalized-cheeked|juttingrevitalized-cheeked|recedingrevitalized-cheeked|prominentrevitalized-cheeked"
    r"|lanternrevitalized-cheeked|ironrevitalized-cheeked|steelrevitalized-cheeked|slackrevitalized-cheeked"
    r"|bigrefreshed-cheeked|smallrefreshed-cheeked|longrefreshed-cheeked|shortrefreshed-cheeked"
    r"|squarerefreshed-cheeked|roundrefreshed-cheeked|pointedrefreshed-cheeked|strongrefreshed-cheeked"
    r"|weakrefreshed-cheeked|firmrefreshed-cheeked|broadrefreshed-cheeked|narrowrefreshed-cheeked"
    r"|heavyrefreshed-cheeked|lightrefreshed-cheeked|thickrefreshed-cheeked|thinrefreshed-cheeked"
    r"|widerefreshed-cheeked|juttingrefreshed-cheeked|recedingrefreshed-cheeked|prominentrefreshed-cheeked"
    r"|lanternrefreshed-cheeked|ironrefreshed-cheeked|steelrefreshed-cheeked|slackrefreshed-cheeked"
    r"|bigrejuvenated-cheeked|smallrejuvenated-cheeked|longrejuvenated-cheeked|shortrejuvenated-cheeked"
    r"|squarerejuvenated-cheeked|roundrejuvenated-cheeked|pointedrejuvenated-cheeked|strongrejuvenated-cheeked"
    r"|weakrejuvenated-cheeked|firmrejuvenated-cheeked|broadrejuvenated-cheeked|narrowrejuvenated-cheeked"
    r"|heavyrejuvenated-cheeked|lightrejuvenated-cheeked|thickrejuvenated-cheeked|thinrejuvenated-cheeked"
    r"|widerejuvenated-cheeked|juttingrejuvenated-cheeked|recedingrejuvenated-cheeked|prominentrejuvenated-cheeked"
    r"|lanternrejuvenated-cheeked|ironrejuvenated-cheeked|steelrejuvenated-cheeked|slackrejuvenated-cheeked"
    r"|bigreawakened-cheeked|smallreawakened-cheeked|longreawakened-cheeked|shortreawakened-cheeked"
    r"|squarereawakened-cheeked|roundreawakened-cheeked|pointedreawakened-cheeked|strongreawakened-cheeked"
    r"|weakreawakened-cheeked|firmreawakened-cheeked|broadreawakened-cheeked|narrowreawakened-cheeked"
    r"|heavyreawakened-cheeked|lightreawakened-cheeked|thickreawakened-cheeked|thinreawakened-cheeked"
    r"|widereawakened-cheeked|juttingreawakened-cheeked|recedingreawakened-cheeked|prominentreawakened-cheeked"
    r"|lanternreawakened-cheeked|ironreawakened-cheeked|steelreawakened-cheeked|slackreawakened-cheeked"
    r"|bigrekindled-cheeked|smallrekindled-cheeked|longrekindled-cheeked|shortrekindled-cheeked"
    r"|squarerekindled-cheeked|roundrekindled-cheeked|pointedrekindled-cheeked|strongrekindled-cheeked"
    r"|weakrekindled-cheeked|firmrekindled-cheeked|broadrekindled-cheeked|narrowrekindled-cheeked"
    r"|heavyrekindled-cheeked|lightrekindled-cheeked|thickrekindled-cheeked|thinrekindled-cheeked"
    r"|widerekindled-cheeked|juttingrekindled-cheeked|recedingrekindled-cheeked|prominentrekindled-cheeked"
    r"|lanternrekindled-cheeked|ironrekindled-cheeked|steelrekindled-cheeked|slackrekindled-cheeked"
    r"|bigresuscitated-cheeked|smallresuscitated-cheeked|longresuscitated-cheeked|shortresuscitated-cheeked"
    r"|squareresuscitated-cheeked|roundresuscitated-cheeked|pointedresuscitated-cheeked|strongresuscitated-cheeked"
    r"|weakresuscitated-cheeked|firmresuscitated-cheeked|broadresuscitated-cheeked|narrowresuscitated-cheeked"
    r"|heavyresuscitated-cheeked|lightresuscitated-cheeked|thickresuscitated-cheeked|thinresuscitated-cheeked"
    r"|wideresuscitated-cheeked|juttingresuscitated-cheeked|recedingresuscitated-cheeked|prominentresuscitated-cheeked"
    r"|lanternresuscitated-cheeked|ironresuscitated-cheeked|steelresuscitated-cheeked|slackresuscitated-cheeked"
    r"|bigrevivified-cheeked|smallrevivified-cheeked|longrevivified-cheeked|shortrevivified-cheeked"
    r"|squarerevivified-cheeked|roundrevivified-cheeked|pointedrevivified-cheeked|strongrevivified-cheeked"
    r"|weakrevivified-cheeked|firmrevivified-cheeked|broadrevivified-cheeked|narrowrevivified-cheeked"
    r"|heavyrevivified-cheeked|lightrevivified-cheeked|thickrevivified-cheeked|thinrevivified-cheeked"
    r"|widerevivified-cheeked|juttingrevivified-cheeked|recedingrevivified-cheeked|prominentrevivified-cheeked"
    r"|lanternrevivified-cheeked|ironrevivified-cheeked|steelrevivified-cheeked|slackrevivified-cheeked"
    r"|bigreinvigorated-cheeked|smallreinvigorated-cheeked|longreinvigorated-cheeked|shortreinvigorated-cheeked"
    r"|squarereinvigorated-cheeked|roundreinvigorated-cheeked|pointedreinvigorated-cheeked|strongreinvigorated-cheeked"
    r"|weakreinvigorated-cheeked|firmreinvigorated-cheeked|broadreinvigorated-cheeked|narrowreinvigorated-cheeked"
    r"|heavyreinvigorated-cheeked|lightreinvigorated-cheeked|thickreinvigorated-cheeked|thinreinvigorated-cheeked"
    r"|widereinvigorated-cheeked|juttingreinvigorated-cheeked|recedingreinvigorated-cheeked|prominentreinvigorated-cheeked"
    r"|lanternreinvigorated-cheeked|ironreinvigorated-cheeked|steelreinvigorated-cheeked|slackreinvigorated-cheeked"
    r"|bigreenergized-cheeked|smallreenergized-cheeked|longreenergized-cheeked|shortreenergized-cheeked"
    r"|squarereenergized-cheeked|roundreenergized-cheeked|pointedreenergized-cheeked|strongreenergized-cheeked"
    r"|weakreenergized-cheeked|firmreenergized-cheeked|broadreenergized-cheeked|narrowreenergized-cheeked"
    r"|heavyreenergized-cheeked|lightreenergized-cheeked|thickreenergized-cheeked|thinreenergized-cheeked"
    r"|widereenergized-cheeked|juttingreenergized-cheeked|recedingreenergized-cheeked|prominentreenergized-cheeked"
    r"|lanternreenergized-cheeked|ironreenergized-cheeked|steelreenergized-cheeked|slackreenergized-cheeked"
    r"|bigrecharged-cheeked|smallrecharged-cheeked|longrecharged-cheeked|shortrecharged-cheeked"
    r"|squarerecharged-cheeked|roundrecharged-cheeked|pointedrecharged-cheeked|strongrecharged-cheeked"
    r"|weakrecharged-cheeked|firmrecharged-cheeked|broadrecharged-cheeked|narrowrecharged-cheeked"
    r"|heavyrecharged-cheeked|lightrecharged-cheeked|thickrecharged-cheeked|thinrecharged-cheeked"
    r"|widerecharged-cheeked|juttingrecharged-cheeked|recedingrecharged-cheeked|prominentrecharged-cheeked"
    r"|lanternrecharged-cheeked|ironrecharged-cheeked|steelrecharged-cheeked|slackrecharged-cheeked"
    r"|bigreinspired-cheeked|smallreinspired-cheeked|longreinspired-cheeked|shortreinspired-cheeked"
    r"|squarereinspired-cheeked|roundreinspired-cheeked|pointedreinspired-cheeked|strongreinspired-cheeked"
    r"|weakreinspired-cheeked|firmreinspired-cheeked|broadreinspired-cheeked|narrowreinspired-cheeked"
    r"|heavyreinspired-cheeked|lightreinspired-cheeked|thickreinspired-cheeked|thinreinspired-cheeked"
    r"|widereinspired-cheeked|juttingreinspired-cheeked|recedingreinspired-cheeked|prominentreinspired-cheeked"
    r"|lanternreinspired-cheeked|ironreinspired-cheeked|steelreinspired-cheeked|slackreinspired-cheeked"
    r"|bigreplenished-cheeked|smallreplenished-cheeked|longreplenished-cheeked|shortreplenished-cheeked"
    r"|squarereplenished-cheeked|roundreplenished-cheeked|pointedreplenished-cheeked|strongreplenished-cheeked"
    r"|weakreplenished-cheeked|firmreplenished-cheeked|broadreplenished-cheeked|narrowreplenished-cheeked"
    r"|heavyreplenished-cheeked|lightreplenished-cheeked|thickreplenished-cheeked|thinreplenished-cheeked"
    r"|widereplenished-cheeked|juttingreplenished-cheeked|recedingreplenished-cheeked|prominentreplenished-cheeked"
    r"|lanternreplenished-cheeked|ironreplenished-cheeked|steelreplenished-cheeked|slackreplenished-cheeked"
    r"|bigrefueled-cheeked|smallrefueled-cheeked|longrefueled-cheeked|shortrefueled-cheeked"
    r"|squarerefueled-cheeked|roundrefueled-cheeked|pointedrefueled-cheeked|strongrefueled-cheeked"
    r"|weakrefueled-cheeked|firmrefueled-cheeked|broadrefueled-cheeked|narrowrefueled-cheeked"
    r"|heavyrefueled-cheeked|lightrefueled-cheeked|thickrefueled-cheeked|thinrefueled-cheeked"
    r"|widerefueled-cheeked|juttingrefueled-cheeked|recedingrefueled-cheeked|prominentrefueled-cheeked"
    r"|lanternrefueled-cheeked|ironrefueled-cheeked|steelrefueled-cheeked|slackrefueled-cheeked"
    r"|bigrevamped-cheeked|smallrevamped-cheeked|longrevamped-cheeked|shortrevamped-cheeked"
    r"|squarerevamped-cheeked|roundrevamped-cheeked|pointedrevamped-cheeked|strongrevamped-cheeked"
    r"|weakrevamped-cheeked|firmrevamped-cheeked|broadrevamped-cheeked|narrowrevamped-cheeked"
    r"|heavyrevamped-cheeked|lightrevamped-cheeked|thickrevamped-cheeked|thinrevamped-cheeked"
    r"|widerevamped-cheeked|juttingrevamped-cheeked|recedingrevamped-cheeked|prominentrevamped-cheeked"
    r"|lanternrevamped-cheeked|ironrevamped-cheeked|steelrevamped-cheeked|slackrevamped-cheeked"
    r"|bigrefurbished-cheeked|smallrefurbished-cheeked|longrefurbished-cheeked|shortrefurbished-cheeked"
    r"|squarerefurbished-cheeked|roundrefurbished-cheeked|pointedrefurbished-cheeked|strongrefurbished-cheeked"
    r"|weakrefurbished-cheeked|firmrefurbished-cheeked|broadrefurbished-cheeked|narrowrefurbished-cheeked"
    r"|heavyrefurbished-cheeked|lightrefurbished-cheeked|thickrefurbished-cheeked|thinrefurbished-cheeked"
    r"|widerefurbished-cheeked|juttingrefurbished-cheeked|recedingrefurbished-cheeked|prominentrefurbished-cheeked"
    r"|lanternrefurbished-cheeked|ironrefurbished-cheeked|steelrefurbished-cheeked|slackrefurbished-cheeked"
    r"|bigrenovated-cheeked|smallrenovated-cheeked|longrenovated-cheeked|shortrenovated-cheeked"
    r"|squarerenovated-cheeked|roundrenovated-cheeked|pointedrenovated-cheeked|strongrenovated-cheeked"
    r"|weakrenovated-cheeked|firmrenovated-cheeked|broadrenovated-cheeked|narrowrenovated-cheeked"
    r"|heavyrenovated-cheeked|lightrenovated-cheeked|thickrenovated-cheeked|thinrenovated-cheeked"
    r"|widerenovated-cheeked|juttingrenovated-cheeked|recedingrenovated-cheeked|prominentrenovated-cheeked"
    r"|lanternrenovated-cheeked|ironrenovated-cheeked|steelrenovated-cheeked|slackrenovated-cheeked"
    r"|bigremodeled-cheeked|smallremodeled-cheeked|longremodeled-cheeked|shortremodeled-cheeked"
    r"|squareremodeled-cheeked|roundremodeled-cheeked|pointedremodeled-cheeked|strongremodeled-cheeked"
    r"|weakremodeled-cheeked|firmremodeled-cheeked|broadremodeled-cheeked|narrowremodeled-cheeked"
    r"|heavyremodeled-cheeked|lightremodeled-cheeked|thickremodeled-cheeked|thinremodeled-cheeked"
    r"|wideremodeled-cheeked|juttingremodeled-cheeked|recedingremodeled-cheeked|prominentremodeled-cheeked"
    r"|lanternremodeled-cheeked|ironremodeled-cheeked|steelremodeled-cheeked|slackremodeled-cheeked"
    r"|bigrebuilt-cheeked|smallrebuilt-cheeked|longrebuilt-cheeked|shortrebuilt-cheeked"
    r"|squarerebuilt-cheeked|roundrebuilt-cheeked|pointedrebuilt-cheeked|strongrebuilt-cheeked"
    r"|weakrebuilt-cheeked|firmrebuilt-cheeked|broadrebuilt-cheeked|narrowrebuilt-cheeked"
    r"|heavyrebuilt-cheeked|lightrebuilt-cheeked|thickrebuilt-cheeked|thinrebuilt-cheeked"
    r"|widerebuilt-cheeked|juttingrebuilt-cheeked|recedingrebuilt-cheeked|prominentrebuilt-cheeked"
    r"|lanternrebuilt-cheeked|ironrebuilt-cheeked|steelrebuilt-cheeked|slackrebuilt-cheeked"
    r"|bigoverhauled-cheeked|smalloverhauled-cheeked|longoverhauled-cheeked|shortoverhauled-cheeked"
    r"|squareoverhauled-cheeked|roundoverhauled-cheeked|pointedoverhauled-cheeked|strongoverhauled-cheeked"
    r"|weakoverhauled-cheeked|firmoverhauled-cheeked|broadoverhauled-cheeked|narrowoverhauled-cheeked"
    r"|heavyoverhauled-cheeked|lightoverhauled-cheeked|thickoverhauled-cheeked|thinoverhauled-cheeked"
    r"|wideoverhauled-cheeked|juttingoverhauled-cheeked|recedingoverhauled-cheeked|prominentoverhauled-cheeked"
    r"|lanternoverhauled-cheeked|ironoverhauled-cheeked|steeloverhauled-cheeked|slackoverhauled-cheeked"
    r"|bigrepaired-cheeked|smallrepaired-cheeked|longrepaired-cheeked|shortrepaired-cheeked"
    r"|squarerepaired-cheeked|roundrepaired-cheeked|pointedrepaired-cheeked|strongrepaired-cheeked"
    r"|weakrepaired-cheeked|firmrepaired-cheeked|broadrepaired-cheeked|narrowrepaired-cheeked"
    r"|heavyrepaired-cheeked|lightrepaired-cheeked|thickrepaired-cheeked|thinrepaired-cheeked"
    r"|widerepaired-cheeked|juttingrepaired-cheeked|recedingrepaired-cheeked|prominentrepaired-cheeked"
    r"|lanternrepaired-cheeked|ironrepaired-cheeked|steelrepaired-cheeked|slackrepaired-cheeked"
    r"|bigfixed-cheeked|smallfixed-cheeked|longfixed-cheeked|shortfixed-cheeked"
    r"|squarefixed-cheeked|roundfixed-cheeked|pointedfixed-cheeked|strongfixed-cheeked"
    r"|weakfixed-cheeked|firmfixed-cheeked|broadfixed-cheeked|narrowfixed-cheeked"
    r"|heavyfixed-cheeked|lightfixed-cheeked|thickfixed-cheeked|thinfixed-cheeked"
    r"|widefixed-cheeked|juttingfixed-cheeked|recedingfixed-cheeked|prominentfixed-cheeked"
    r"|lanternfixed-cheeked|ironfixed-cheeked|steelfixed-cheeked|slackfixed-cheeked"
    r"|bigmended-cheeked|smallmended-cheeked|longmended-cheeked|shortmended-cheeked"
    r"|squaremended-cheeked|roundmended-cheeked|pointedmended-cheeked|strongmended-cheeked"
    r"|weakmended-cheeked|firmmended-cheeked|broadmended-cheeked|narrowmended-cheeked"
    r"|heavymended-cheeked|lightmended-cheeked|thickmended-cheeked|thinmended-cheeked"
    r"|widemended-cheeked|juttingmended-cheeked|recedingmended-cheeked|prominentmended-cheeked"
    r"|lanternmended-cheeked|ironmended-cheeked|steelmended-cheeked|slackmended-cheeked"
    r"|bigpatched-cheeked|smallpatched-cheeked|longpatched-cheeked|shortpatched-cheeked"
    r"|squarepatched-cheeked|roundpatched-cheeked|pointedpatched-cheeked|strongpatched-cheeked"
    r"|weakpatched-cheeked|firmpatched-cheeked|broadpatched-cheeked|narrowpatched-cheeked"
    r"|heavypatched-cheeked|lightpatched-cheeked|thickpatched-cheeked|thinpatched-cheeked"
    r"|widepatched-cheeked|juttingpatched-cheeked|recedingpatched-cheeked|prominentpatched-cheeked"
    r"|lanternpatched-cheeked|ironpatched-cheeked|steelpatched-cheeked|slackpatched-cheeked"
    r"|bighealed-cheeked|smallhealed-cheeked|longhealed-cheeked|shorthealed-cheeked"
    r"|squarehealed-cheeked|roundhealed-cheeked|pointedhealed-cheeked|stronghealed-cheeked"
    r"|weakhealed-cheeked|firmhealed-cheeked|broadhealed-cheeked|narrowhealed-cheeked"
    r"|heavyhealed-cheeked|lighthealed-cheeked|thickhealed-cheeked|thinhealed-cheeked"
    r"|widehealed-cheeked|juttinghealed-cheeked|recedinghealed-cheeked|prominenthealed-cheeked"
    r"|lanternhealed-cheeked|ironhealed-cheeked|steelhealed-cheeked|slackhealed-cheeked"
    r"|bigcured-cheeked|smallcured-cheeked|longcured-cheeked|shortcured-cheeked"
    r"|squarecured-cheeked|roundcured-cheeked|pointedcured-cheeked|strongcured-cheeked"
    r"|weakcured-cheeked|firmcured-cheeked|broadcured-cheeked|narrowcured-cheeked"
    r"|heavycured-cheeked|lightcured-cheeked|thickcured-cheeked|thincured-cheeked"
    r"|widecured-cheeked|juttingcured-cheeked|recedingcured-cheeked|prominentcured-cheeked"
    r"|lanterncured-cheeked|ironcured-cheeked|steelcured-cheeked|slackcured-cheeked"
    r"|bigrecovered-cheeked|smallrecovered-cheeked|longrecovered-cheeked|shortrecovered-cheeked"
    r"|squarerecovered-cheeked|roundrecovered-cheeked|pointedrecovered-cheeked|strongrecovered-cheeked"
    r"|weakrecovered-cheeked|firmrecovered-cheeked|broadrecovered-cheeked|narrowrecovered-cheeked"
    r"|heavyrecovered-cheeked|lightrecovered-cheeked|thickrecovered-cheeked|thinrecovered-cheeked"
    r"|widerecovered-cheeked|juttingrecovered-cheeked|recedingrecovered-cheeked|prominentrecovered-cheeked"
    r"|lanternrecovered-cheeked|ironrecovered-cheeked|steelrecovered-cheeked|slackrecovered-cheeked"
    r"|bigremedied-cheeked|smallremedied-cheeked|longremedied-cheeked|shortremedied-cheeked"
    r"|squareremedied-cheeked|roundremedied-cheeked|pointedremedied-cheeked|strongremedied-cheeked"
    r"|weakremedied-cheeked|firmremedied-cheeked|broadremedied-cheeked|narrowremedied-cheeked"
    r"|heavyremedied-cheeked|lightremedied-cheeked|thickremedied-cheeked|thinremedied-cheeked"
    r"|wideremedied-cheeked|juttingremedied-cheeked|recedingremedied-cheeked|prominentremedied-cheeked"
    r"|lanternremedied-cheeked|ironremedied-cheeked|steelremedied-cheeked|slackremedied-cheeked"
    r"|bigsoothed-cheeked|smallsoothed-cheeked|longsoothed-cheeked|shortsoothed-cheeked"
    r"|squaresoothed-cheeked|roundsoothed-cheeked|pointedsoothed-cheeked|strongsoothed-cheeked"
    r"|weaksoothed-cheeked|firmsoothed-cheeked|broadsoothed-cheeked|narrowsoothed-cheeked"
    r"|heavysoothed-cheeked|lightsoothed-cheeked|thicksoothed-cheeked|thinsoothed-cheeked"
    r"|widesoothed-cheeked|juttingsoothed-cheeked|recedingsoothed-cheeked|prominentsoothed-cheeked"
    r"|lanternsoothed-cheeked|ironsoothed-cheeked|steelsoothed-cheeked|slacksoothed-cheeked"
    r"|bigcomforted-cheeked|smallcomforted-cheeked|longcomforted-cheeked|shortcomforted-cheeked"
    r"|squarecomforted-cheeked|roundcomforted-cheeked|pointedcomforted-cheeked|strongcomforted-cheeked"
    r"|weakcomforted-cheeked|firmcomforted-cheeked|broadcomforted-cheeked|narrowcomforted-cheeked"
    r"|heavycomforted-cheeked|lightcomforted-cheeked|thickcomforted-cheeked|thincomforted-cheeked"
    r"|widecomforted-cheeked|juttingcomforted-cheeked|recedingcomforted-cheeked|prominentcomforted-cheeked"
    r"|lanterncomforted-cheeked|ironcomforted-cheeked|steelcomforted-cheeked|slackcomforted-cheeked"
    r"|bigcalmed-cheeked|smallcalmed-cheeked|longcalmed-cheeked|shortcalmed-cheeked"
    r"|squarecalmed-cheeked|roundcalmed-cheeked|pointedcalmed-cheeked|strongcalmed-cheeked"
    r"|weakcalmed-cheeked|firmcalmed-cheeked|broadcalmed-cheeked|narrowcalmed-cheeked"
    r"|heavycalmed-cheeked|lightcalmed-cheeked|thickcalmed-cheeked|thincalmed-cheeked"
    r"|widecalmed-cheeked|juttingcalmed-cheeked|recedingcalmed-cheeked|prominentcalmed-cheeked"
    r"|lanterncalmed-cheeked|ironcalmed-cheeked|steelcalmed-cheeked|slackcalmed-cheeked"
    r"|bigeased-cheeked|smalleased-cheeked|longeased-cheeked|shorteased-cheeked"
    r"|squareeased-cheeked|roundeased-cheeked|pointedeased-cheeked|strongeased-cheeked"
    r"|weakeased-cheeked|firmeased-cheeked|broadeased-cheeked|narroweased-cheeked"
    r"|heavyeased-cheeked|lighteased-cheeked|thickeased-cheeked|thineased-cheeked"
    r"|wideeased-cheeked|juttingeased-cheeked|recedingeased-cheeked|prominenteased-cheeked"
    r"|lanterneased-cheeked|ironeased-cheeked|steeleased-cheeked|slackeased-cheeked"
    r"|bigrelieved-cheeked|smallrelieved-cheeked|longrelieved-cheeked|shortrelieved-cheeked"
    r"|squarerelieved-cheeked|roundrelieved-cheeked|pointedrelieved-cheeked|strongrelieved-cheeked"
    r"|weakrelieved-cheeked|firmrelieved-cheeked|broadrelieved-cheeked|narrowrelieved-cheeked"
    r"|heavyrelieved-cheeked|lightrelieved-cheeked|thickrelieved-cheeked|thinrelieved-cheeked"
    r"|widerelieved-cheeked|juttingrelieved-cheeked|recedingrelieved-cheeked|prominentrelieved-cheeked"
    r"|lanternrelieved-cheeked|ironrelieved-cheeked|steelrelieved-cheeked|slackrelieved-cheeked"
    r"|bigrelaxed-cheeked|smallrelaxed-cheeked|longrelaxed-cheeked|shortrelaxed-cheeked"
    r"|squarerelaxed-cheeked|roundrelaxed-cheeked|pointedrelaxed-cheeked|strongrelaxed-cheeked"
    r"|weakrelaxed-cheeked|firmrelaxed-cheeked|broadrelaxed-cheeked|narrowrelaxed-cheeked"
    r"|heavyrelaxed-cheeked|lightrelaxed-cheeked|thickrelaxed-cheeked|thinrelaxed-cheeked"
    r"|widerelaxed-cheeked|juttingrelaxed-cheeked|recedingrelaxed-cheeked|prominentrelaxed-cheeked"
    r"|lanternrelaxed-cheeked|ironrelaxed-cheeked|steelrelaxed-cheeked|slackrelaxed-cheeked"
    r"|bigsettled-cheeked|smallsettled-cheeked|longsettled-cheeked|shortsettled-cheeked"
    r"|squaresettled-cheeked|roundsettled-cheeked|pointedsettled-cheeked|strongsettled-cheeked"
    r"|weaksettled-cheeked|firmsettled-cheeked|broadsettled-cheeked|narrowsettled-cheeked"
    r"|heavysettled-cheeked|lightsettled-cheeked|thicksettled-cheeked|thinsettled-cheeked"
    r"|widesettled-cheeked|juttingsettled-cheeked|recedingsettled-cheeked|prominentsettled-cheeked"
    r"|lanternsettled-cheeked|ironsettled-cheeked|steelsettled-cheeked|slacksettled-cheeked"
    r"|bigrested-cheeked|smallrested-cheeked|longrested-cheeked|shortrested-cheeked"
    r"|squarerested-cheeked|roundrested-cheeked|pointedrested-cheeked|strongrested-cheeked"
    r"|weakrested-cheeked|firmrested-cheeked|broadrested-cheeked|narrowrested-cheeked"
    r"|heavyrested-cheeked|lightrested-cheeked|thickrested-cheeked|thinrested-cheeked"
    r"|widerested-cheeked|juttingrested-cheeked|recedingrested-cheeked|prominentrested-cheeked"
    r"|lanternrested-cheeked|ironrested-cheeked|steelrested-cheeked|slackrested-cheeked"
    r"|bigcomposed-cheeked|smallcomposed-cheeked|longcomposed-cheeked|shortcomposed-cheeked"
    r"|squarecomposed-cheeked|roundcomposed-cheeked|pointedcomposed-cheeked|strongcomposed-cheeked"
    r"|weakcomposed-cheeked|firmcomposed-cheeked|broadcomposed-cheeked|narrowcomposed-cheeked"
    r"|heavycomposed-cheeked|lightcomposed-cheeked|thickcomposed-cheeked|thincomposed-cheeked"
    r"|widecomposed-cheeked|juttingcomposed-cheeked|recedingcomposed-cheeked|prominentcomposed-cheeked"
    r"|lanterncomposed-cheeked|ironcomposed-cheeked|steelcomposed-cheeked|slackcomposed-cheeked"
    r"|bigcollected-cheeked|smallcollected-cheeked|longcollected-cheeked|shortcollected-cheeked"
    r"|squarecollected-cheeked|roundcollected-cheeked|pointedcollected-cheeked|strongcollected-cheeked"
    r"|weakcollected-cheeked|firmcollected-cheeked|broadcollected-cheeked|narrowcollected-cheeked"
    r"|heavycollected-cheeked|lightcollected-cheeked|thickcollected-cheeked|thincollected-cheeked"
    r"|widecollected-cheeked|juttingcollected-cheeked|recedingcollected-cheeked|prominentcollected-cheeked"
    r"|lanterncollected-cheeked|ironcollected-cheeked|steelcollected-cheeked|slackcollected-cheeked"
    r"|bigpoised-cheeked|smallpoised-cheeked|longpoised-cheeked|shortpoised-cheeked"
    r"|squarepoised-cheeked|roundpoised-cheeked|pointedpoised-cheeked|strongpoised-cheeked"
    r"|weakpoised-cheeked|firmpoised-cheeked|broadpoised-cheeked|narrowpoised-cheeked"
    r"|heavypoised-cheeked|lightpoised-cheeked|thickpoised-cheeked|thinpoised-cheeked"
    r"|widepoised-cheeked|juttingpoised-cheeked|recedingpoised-cheeked|prominentpoised-cheeked"
    r"|lanternpoised-cheeked|ironpoised-cheeked|steelpoised-cheeked|slackpoised-cheeked"
    r"|bigserene-cheeked|smallserene-cheeked|longserene-cheeked|shortserene-cheeked"
    r"|squareserene-cheeked|roundserene-cheeked|pointedserene-cheeked|strongserene-cheeked"
    r"|weakserene-cheeked|firmserene-cheeked|broadserene-cheeked|narrowserene-cheeked"
    r"|heavyserene-cheeked|lightserene-cheeked|thickserene-cheeked|thinserene-cheeked"
    r"|wideserene-cheeked|juttingserene-cheeked|recedingserene-cheeked|prominentserene-cheeked"
    r"|lanternserene-cheeked|ironserene-cheeked|steelserene-cheeked|slackserene-cheeked"
    r"|bigcalm-cheeked|smallcalm-cheeked|longcalm-cheeked|shortcalm-cheeked"
    r"|squarecalm-cheeked|roundcalm-cheeked|pointedcalm-cheeked|strongcalm-cheeked"
    r"|weakcalm-cheeked|firmcalm-cheeked|broadcalm-cheeked|narrowcalm-cheeked"
    r"|heavycalm-cheeked|lightcalm-cheeked|thickcalm-cheeked|thincalm-cheeked"
    r"|widecalm-cheeked|juttingcalm-cheeked|recedingcalm-cheeked|prominentcalm-cheeked"
    r"|lanterncalm-cheeked|ironcalm-cheeked|steelcalm-cheeked|slackcalm-cheeked"
    r"|bigtranquil-cheeked|smalltranquil-cheeked|longtranquil-cheeked|shorttranquil-cheeked"
    r"|squaretranquil-cheeked|roundtranquil-cheeked|pointedtranquil-cheeked|strongtranquil-cheeked"
    r"|weaktranquil-cheeked|firmtranquil-cheeked|broadtranquil-cheeked|narrowtranquil-cheeked"
    r"|heavytranquil-cheeked|lighttranquil-cheeked|thicktranquil-cheeked|thintranquil-cheeked"
    r"|widetranquil-cheeked|juttingtranquil-cheeked|recedingtranquil-cheeked|prominenttranquil-cheeked"
    r"|lanterntranquil-cheeked|irontranquil-cheeked|steeltranquil-cheeked|slacktranquil-cheeked"
    r"|bigplacid-cheeked|smallplacid-cheeked|longplacid-cheeked|shortplacid-cheeked"
    r"|squareplacid-cheeked|roundplacid-cheeked|pointedplacid-cheeked|strongplacid-cheeked"
    r"|weakplacid-cheeked|firmplacid-cheeked|broadplacid-cheeked|narrowplacid-cheeked"
    r"|heavyplacid-cheeked|lightplacid-cheeked|thickplacid-cheeked|thinplacid-cheeked"
    r"|wideplacid-cheeked|juttingplacid-cheeked|recedingplacid-cheeked|prominentplacid-cheeked"
    r"|lanternplacid-cheeked|ironplacid-cheeked|steelplacid-cheeked|slackplacid-cheeked"
    r"|biguntroubled-cheeked|smalluntroubled-cheeked|longuntroubled-cheeked|shortuntroubled-cheeked"
    r"|squareuntroubled-cheeked|rounduntroubled-cheeked|pointeduntroubled-cheeked|stronguntroubled-cheeked"
    r"|weakuntroubled-cheeked|firmuntroubled-cheeked|broaduntroubled-cheeked|narrowuntroubled-cheeked"
    r"|heavyuntroubled-cheeked|lightuntroubled-cheeked|thickuntroubled-cheeked|thinuntroubled-cheeked"
    r"|wideuntroubled-cheeked|juttinguntroubled-cheeked|recedinguntroubled-cheeked|prominentuntroubled-cheeked"
        r"|lanternuntroubled-cheeked|ironuntroubled-cheeked|steeluntroubled-cheeked|slackuntroubled-cheeked"
    r"|bigpeaceful-cheeked|smallpeaceful-cheeked|longpeaceful-cheeked|shortpeaceful-cheeked"
    r"|squarepeaceful-cheeked|roundpeaceful-cheeked|pointedpeaceful-cheeked|strongpeaceful-cheeked"
    r"|weakpeaceful-cheeked|firmpeaceful-cheeked|broadpeaceful-cheeked|narrowpeaceful-cheeked"
    r"|heavypeaceful-cheeked|lightpeaceful-cheeked|thickpeaceful-cheeked|thinpeaceful-cheeked"
    r"|widepeaceful-cheeked|juttingpeaceful-cheeked|recedingpeaceful-cheeked|prominentpeaceful-cheeked"
    r"|lanternpeaceful-cheeked|ironpeaceful-cheeked|steelpeaceful-cheeked|slackpeaceful-cheeked"
    r"|bigrestful-cheeked|smallrestful-cheeked|longrestful-cheeked|shortrestful-cheeked"
    r"|squarerestful-cheeked|roundrestful-cheeked|pointedrestful-cheeked|strongrestful-cheeked"
    r"|weakrestful-cheeked|firmrestful-cheeked|broadrestful-cheeked|narrowrestful-cheeked"
    r"|heavyrestful-cheeked|lightrestful-cheeked|thickrestful-cheeked|thinrestful-cheeked"
    r"|widerestful-cheeked|juttingrestful-cheeked|recedingrestful-cheeked|prominentrestful-cheeked"
    r"|lanternrestful-cheeked|ironrestful-cheeked|steelrestful-cheeked|slackrestful-cheeked"
    r"|bigquiet-cheeked|smallquiet-cheeked|longquiet-cheeked|shortquiet-cheeked"
    r"|squarequiet-cheeked|roundquiet-cheeked|pointedquiet-cheeked|strongquiet-cheeked"
    r"|weakquiet-cheeked|firmquiet-cheeked|broadquiet-cheeked|narrowquiet-cheeked"
    r"|heavyquiet-cheeked|lightquiet-cheeked|thickquiet-cheeked|thinquiet-cheeked"
    r"|widequiet-cheeked|juttingquiet-cheeked|recedingquiet-cheeked|prominentquiet-cheeked"
    r"|lanternquiet-cheeked|ironquiet-cheeked|steelquiet-cheeked|slackquiet-cheeked"
    r"|bigstill-cheeked|smallstill-cheeked|longstill-cheeked|shortstill-cheeked"
    r"|squarestill-cheeked|roundstill-cheeked|pointedstill-cheeked|strongstill-cheeked"
    r"|weakstill-cheeked|firmstill-cheeked|broadstill-cheeked|narrowstill-cheeked"
    r"|heavystill-cheeked|lightstill-cheeked|thickstill-cheeked|thinstill-cheeked"
    r"|widestill-cheeked|juttingstill-cheeked|recedingstill-cheeked|prominentstill-cheeked"
    r"|lanternstill-cheeked|ironstill-cheeked|steelstill-cheeked|slackstill-cheeked"
    r"|bighushed-cheeked|smallhushed-cheeked|longhushed-cheeked|shorthushed-cheeked"
    r"|squarehushed-cheeked|roundhushed-cheeked|pointedhushed-cheeked|stronghushed-cheeked"
    r"|weakhushed-cheeked|firmhushed-cheeked|broadhushed-cheeked|narrowhushed-cheeked"
    r"|heavyhushed-cheeked|lighthushed-cheeked|thickhushed-cheeked|thinhushed-cheeked"
    r"|widehushed-cheeked|juttinghushed-cheeked|recedinghushed-cheeked|prominenthushed-cheeked"
    r"|lanternhushed-cheeked|ironhushed-cheeked|steelhushed-cheeked|slackhushed-cheeked"
    r"|bigsilent-cheeked|smallsilent-cheeked|longsilent-cheeked|shortsilent-cheeked"
    r"|squaresilent-cheeked|roundsilent-cheeked|pointedsilent-cheeked|strongsilent-cheeked"
    r"|weaksilent-cheeked|firmsilent-cheeked|broadsilent-cheeked|narrowsilent-cheeked"
    r"|heavysilent-cheeked|lightsilent-cheeked|thicksilent-cheeked|thinsilent-cheeked"
    r"|widesilent-cheeked|juttingsilent-cheeked|recedingsilent-cheeked|prominentsilent-cheeked"
    r"|lanternsilent-cheeked|ironsilent-cheeked|steelsilent-cheeked|slacksilent-cheeked"
    r"|bigmuted-cheeked|smallmuted-cheeked|longmuted-cheeked|shortmuted-cheeked"
    r"|squaremuted-cheeked|roundmuted-cheeked|pointedmuted-cheeked|strongmuted-cheeked"
    r"|weakmuted-cheeked|firmmuted-cheeked|broadmuted-cheeked|narrowmuted-cheeked"
    r"|heavymuted-cheeked|lightmuted-cheeked|thickmuted-cheeked|thinmuted-cheeked"
    r"|widemuted-cheeked|juttingmuted-cheeked|recedingmuted-cheeked|prominentmuted-cheeked"
    r"|lanternmuted-cheeked|ironmuted-cheeked|steelmuted-cheeked|slackmuted-cheeked"
    r"|bignoiseless-cheeked|smallnoiseless-cheeked|longnoiseless-cheeked|shortnoiseless-cheeked"
    r"|squarenoiseless-cheeked|roundnoiseless-cheeked|pointednoiseless-cheeked|strongnoiseless-cheeked"
    r"|weaknoiseless-cheeked|firmnoiseless-cheeked|broadnoiseless-cheeked|narrownoiseless-cheeked"
    r"|heavynoiseless-cheeked|lightnoiseless-cheeked|thicknoiseless-cheeked|thinnoiseless-cheeked"
    r"|widenoiseless-cheeked|juttingnoiseless-cheeked|recedingnoiseless-cheeked|prominentnoiseless-cheeked"
    r"|lanternnoiseless-cheeked|ironnoiseless-cheeked|steelnoiseless-cheeked|slacknoiseless-cheeked"
    r"|bigsoundless-cheeked|smallsoundless-cheeked|longsoundless-cheeked|shortsoundless-cheeked"
    r"|squaresoundless-cheeked|roundsoundless-cheeked|pointedsoundless-cheeked|strongsoundless-cheeked"
    r"|weaksoundless-cheeked|firmsoundless-cheeked|broadsoundless-cheeked|narrowsoundless-cheeked"
    r"|heavysoundless-cheeked|lightsoundless-cheeked|thicksoundless-cheeked|thinsoundless-cheeked"
    r"|widesoundless-cheeked|juttingsoundless-cheeked|recedingsoundless-cheeked|prominentsoundless-cheeked"
    r"|lanternsoundless-cheeked|ironsoundless-cheeked|steelsoundless-cheeked|slacksoundless-cheeked"
    r"|biginaudible-cheeked|smallinaudible-cheeked|longinaudible-cheeked|shortinaudible-cheeked"
    r"|squareinaudible-cheeked|roundinaudible-cheeked|pointedinaudible-cheeked|stronginaudible-cheeked"
    r"|weakinaudible-cheeked|firminaudible-cheeked|broadinaudible-cheeked|narrowinaudible-cheeked"
    r"|heavyinaudible-cheeked|lightinaudible-cheeked|thickinaudible-cheeked|thininaudible-cheeked"
    r"|wideinaudible-cheeked|juttinginaudible-cheeked|recedinginaudible-cheeked|prominentinaudible-cheeked"
    r"|lanterninaudible-cheeked|ironinaudible-cheeked|steelinaudible-cheeked|slackinaudible-cheeked"
    r"|bigvoiceless-cheeked|smallvoiceless-cheeked|longvoiceless-cheeked|shortvoiceless-cheeked"
    r"|squarevoiceless-cheeked|roundvoiceless-cheeked|pointedvoiceless-cheeked|strongvoiceless-cheeked"
    r"|weakvoiceless-cheeked|firmvoiceless-cheeked|broadvoiceless-cheeked|narrowvoiceless-cheeked"
    r"|heavyvoiceless-cheeked|lightvoiceless-cheeked|thickvoiceless-cheeked|thinvoiceless-cheeked"
    r"|widevoiceless-cheeked|juttingvoiceless-cheeked|recedingvoiceless-cheeked|prominentvoiceless-cheeked"
    r"|lanternvoiceless-cheeked|ironvoiceless-cheeked|steelvoiceless-cheeked|slackvoiceless-cheeked"
    r"|bigwordless-cheeked|smallwordless-cheeked|longwordless-cheeked|shortwordless-cheeked"
    r"|squarewordless-cheeked|roundwordless-cheeked|pointedwordless-cheeked|strongwordless-cheeked"
    r"|weakwordless-cheeked|firmwordless-cheeked|broadwordless-cheeked|narrowwordless-cheeked"
    r"|heavywordless-cheeked|lightwordless-cheeked|thickwordless-cheeked|thinwordless-cheeked"
    r"|widewordless-cheeked|juttingwordless-cheeked|recedingwordless-cheeked|prominentwordless-cheeked"
    r"|lanternwordless-cheeked|ironwordless-cheeked|steelwordless-cheeked|slackwordless-cheeked"
    r"|bigtoneless-cheeked|smalltoneless-cheeked|longtoneless-cheeked|shorttoneless-cheeked"
    r"|squaretoneless-cheeked|roundtoneless-cheeked|pointedtoneless-cheeked|strongtoneless-cheeked"
    r"|weaktoneless-cheeked|firmtoneless-cheeked|broadtoneless-cheeked|narrowtoneless-cheeked"
    r"|heavytoneless-cheeked|lighttoneless-cheeked|thicktoneless-cheeked|thintoneless-cheeked"
    r"|widetoneless-cheeked|juttingtoneless-cheeked|recedingtoneless-cheeked|prominenttoneless-cheeked"
    r"|lanterntoneless-cheeked|irontoneless-cheeked|steeltoneless-cheeked|slacktoneless-cheeked"
    r"|bigspeechless-cheeked|smallspeechless-cheeked|longspeechless-cheeked|shortspeechless-cheeked"
    r"|squarespeechless-cheeked|roundspeechless-cheeked|pointedspeechless-cheeked|strongspeechless-cheeked"
    r"|weakspeechless-cheeked|firmspeechless-cheeked|broadspeechless-cheeked|narrowspeechless-cheeked"
    r"|heavyspeechless-cheeked|lightspeechless-cheeked|thickspeechless-cheeked|thinspeechless-cheeked"
    r"|widespeechless-cheeked|juttingspeechless-cheeked|recedingspeechless-cheeked|prominentspeechless-cheeked"
    r"|lanternspeechless-cheeked|ironspeechless-cheeked|steelspeechless-cheeked|slackspeechless-cheeked"
    r"|bigbreathless-cheeked|smallbreathless-cheeked|longbreathless-cheeked|shortbreathless-cheeked"
    r"|squarebreathless-cheeked|roundbreathless-cheeked|pointedbreathless-cheeked|strongbreathless-cheeked"
    r"|weakbreathless-cheeked|firmbreathless-cheeked|broadbreathless-cheeked|narrowbreathless-cheeked"
    r"|heavybreathless-cheeked|lightbreathless-cheeked|thickbreathless-cheeked|thinbreathless-cheeked"
    r"|widebreathless-cheeked|juttingbreathless-cheeked|recedingbreathless-cheeked|prominentbreathless-cheeked"
    r"|lanternbreathless-cheeked|ironbreathless-cheeked|steelbreathless-cheeked|slackbreathless-cheeked"
    r"|bigsoundfree-cheeked|smallsoundfree-cheeked|longsoundfree-cheeked|shortsoundfree-cheeked"
    r"|squaresoundfree-cheeked|roundsoundfree-cheeked|pointedsoundfree-cheeked|strongsoundfree-cheeked"
    r"|weaksoundfree-cheeked|firmsoundfree-cheeked|broadsoundfree-cheeked|narrowsoundfree-cheeked"
    r"|heavysoundfree-cheeked|lightsoundfree-cheeked|thicksoundfree-cheeked|thinsoundfree-cheeked"
    r"|widesoundfree-cheeked|juttingsoundfree-cheeked|recedingsoundfree-cheeked|prominentsoundfree-cheeked"
    r"|lanternsoundfree-cheeked|ironsoundfree-cheeked|steelsoundfree-cheeked|slacksoundfree-cheeked"
    r"|bigsoundproof-cheeked|smallsoundproof-cheeked|longsoundproof-cheeked|shortsoundproof-cheeked"
    r"|squaresoundproof-cheeked|roundsoundproof-cheeked|pointedsoundproof-cheeked|strongsoundproof-cheeked"
    r"|weaksoundproof-cheeked|firmsoundproof-cheeked|broadsoundproof-cheeked|narrowsoundproof-cheeked"
    r"|heavysoundproof-cheeked|lightsoundproof-cheeked|thicksoundproof-cheeked|thinsoundproof-cheeked"
    r"|widesoundproof-cheeked|juttingsoundproof-cheeked|recedingsoundproof-cheeked|prominentsoundproof-cheeked"
    r"|lanternsoundproof-cheeked|ironsoundproof-cheeked|steelsoundproof-cheeked|slacksoundproof-cheeked"
    r"|bigaudible-cheeked|smallaudible-cheeked|longaudible-cheeked|shortaudible-cheeked"
    r"|squareaudible-cheeked|roundaudible-cheeked|pointedaudible-cheeked|strongaudible-cheeked"
    r"|weakaudible-cheeked|firmaudible-cheeked|broadaudible-cheeked|narrowaudible-cheeked"
    r"|heavyaudible-cheeked|lightaudible-cheeked|thickaudible-cheeked|thinaudible-cheeked"
    r"|wideaudible-cheeked|juttingaudible-cheeked|recedingaudible-cheeked|prominentaudible-cheeked"
    r"|lanternaudible-cheeked|ironaudible-cheeked|steelaudible-cheeked|slackaudible-cheeked"
    r"|bignoisy-cheeked|smallnoisy-cheeked|longnoisy-cheeked|shortnoisy-cheeked"
    r"|squarenoisy-cheeked|roundnoisy-cheeked|pointednoisy-cheeked|strongnoisy-cheeked"
    r"|weaknoisy-cheeked|firmnoisy-cheeked|broadnoisy-cheeked|narrownoisy-cheeked"
    r"|heavynoisy-cheeked|lightnoisy-cheeked|thicknoisy-cheeked|thinnoisy-cheeked"
    r"|widenoisy-cheeked|juttingnoisy-cheeked|recedingnoisy-cheeked|prominentnoisy-cheeked"
    r"|lanternnoisy-cheeked|ironnoisy-cheeked|steelnoisy-cheeked|slacknoisy-cheeked"
    r"|bigdeafening-cheeked|smalldeafening-cheeked|longdeafening-cheeked|shortdeafening-cheeked"
    r"|squaredeafening-cheeked|rounddeafening-cheeked|pointeddeafening-cheeked|strongdeafening-cheeked"
    r"|weakdeafening-cheeked|firmdeafening-cheeked|broaddeafening-cheeked|narrowdeafening-cheeked"
    r"|heavydeafening-cheeked|lightdeafening-cheeked|thickdeafening-cheeked|thindeafening-cheeked"
    r"|widedeafening-cheeked|juttingdeafening-cheeked|recedingdeafening-cheeked|prominentdeafening-cheeked"
    r"|lanterndeafening-cheeked|irondeafening-cheeked|steeldeafening-cheeked|slackdeafening-cheeked"
    r"|bigresonant-cheeked|smallresonant-cheeked|longresonant-cheeked|shortresonant-cheeked"
    r"|squareresonant-cheeked|roundresonant-cheeked|pointedresonant-cheeked|strongresonant-cheeked"
    r"|weakresonant-cheeked|firmresonant-cheeked|broadresonant-cheeked|narrowresonant-cheeked"
    r"|heavyresonant-cheeked|lightresonant-cheeked|thickresonant-cheeked|thinresonant-cheeked"
    r"|wideresonant-cheeked|juttingresonant-cheeked|recedingresonant-cheeked|prominentresonant-cheeked"
    r"|lanternresonant-cheeked|ironresonant-cheeked|steelresonant-cheeked|slackresonant-cheeked"
    r"|bigmuffled-cheeked|smallmuffled-cheeked|longmuffled-cheeked|shortmuffled-cheeked"
    r"|squaremuffled-cheeked|roundmuffled-cheeked|pointedmuffled-cheeked|strongmuffled-cheeked"
    r"|weakmuffled-cheeked|firmmuffled-cheeked|broadmuffled-cheeked|narrowmuffled-cheeked"
    r"|heavymuffled-cheeked|lightmuffled-cheeked|thickmuffled-cheeked|thinmuffled-cheeked"
    r"|widemuffled-cheeked|juttingmuffled-cheeked|recedingmuffled-cheeked|prominentmuffled-cheeked"
    r"|lanternmuffled-cheeked|ironmuffled-cheeked|steelmuffled-cheeked|slackmuffled-cheeked"
    r"|bigshrill-cheeked|smallshrill-cheeked|longshrill-cheeked|shortshrill-cheeked"
    r"|squareshrill-cheeked|roundshrill-cheeked|pointedshrill-cheeked|strongshrill-cheeked"
    r"|weakshrill-cheeked|firmshrill-cheeked|broadshrill-cheeked|narrowshrill-cheeked"
    r"|heavyshrill-cheeked|lightshrill-cheeked|thickshrill-cheeked|thinshrill-cheeked"
    r"|wideshrill-cheeked|juttingshrill-cheeked|recedingshrill-cheeked|prominentshrill-cheeked"
    r"|lanternshrill-cheeked|ironshrill-cheeked|steelshrill-cheeked|slackshrill-cheeked"
    r"|bigpiercing-cheeked|smallpiercing-cheeked|longpiercing-cheeked|shortpiercing-cheeked"
    r"|squarepiercing-cheeked|roundpiercing-cheeked|pointedpiercing-cheeked|strongpiercing-cheeked"
    r"|weakpiercing-cheeked|firmpiercing-cheeked|broadpiercing-cheeked|narrowpiercing-cheeked"
    r"|heavypiercing-cheeked|lightpiercing-cheeked|thickpiercing-cheeked|thinpiercing-cheeked"
    r"|widepiercing-cheeked|juttingpiercing-cheeked|recedingpiercing-cheeked|prominentpiercing-cheeked"
    r"|lanternpiercing-cheeked|ironpiercing-cheeked|steelpiercing-cheeked|slackpiercing-cheeked"
    r"|bigbooming-cheeked|smallbooming-cheeked|longbooming-cheeked|shortbooming-cheeked"
    r"|squarebooming-cheeked|roundbooming-cheeked|pointedbooming-cheeked|strongbooming-cheeked"
    r"|weakbooming-cheeked|firmbooming-cheeked|broadbooming-cheeked|narrowbooming-cheeked"
    r"|heavybooming-cheeked|lightbooming-cheeked|thickbooming-cheeked|thinbooming-cheeked"
    r"|widebooming-cheeked|juttingbooming-cheeked|recedingbooming-cheeked|prominentbooming-cheeked"
    r"|lanternbooming-cheeked|ironbooming-cheeked|steelbooming-cheeked|slackbooming-cheeked"
    r"|bigrumbling-cheeked|smallrumbling-cheeked|longrumbling-cheeked|shortrumbling-cheeked"
    r"|squarerumbling-cheeked|roundrumbling-cheeked|pointedrumbling-cheeked|strongrumbling-cheeked"
    r"|weakrumbling-cheeked|firmrumbling-cheeked|broadrumbling-cheeked|narrowrumbling-cheeked"
    r"|heavyrumbling-cheeked|lightrumbling-cheeked|thickrumbling-cheeked|thinrumbling-cheeked"
    r"|widerumbling-cheeked|juttingrumbling-cheeked|recedingrumbling-cheeked|prominentrumbling-cheeked"
    r"|lanternrumbling-cheeked|ironrumbling-cheeked|steelrumbling-cheeked|slackrumbling-cheeked"
    r"|bigthundering-cheeked|smallthundering-cheeked|longthundering-cheeked|shortthundering-cheeked"
    r"|squarethundering-cheeked|roundthundering-cheeked|pointedthundering-cheeked|strongthundering-cheeked"
    r"|weakthundering-cheeked|firmthundering-cheeked|broadthundering-cheeked|narrowthundering-cheeked"
    r"|heavythundering-cheeked|lightthundering-cheeked|thickthundering-cheeked|thinthundering-cheeked"
    r"|widethundering-cheeked|juttingthundering-cheeked|recedingthundering-cheeked|prominentthundering-cheeked"
    r"|lanternthundering-cheeked|ironthundering-cheeked|steelthundering-cheeked|slackthundering-cheeked"
    r"|bigroaring-cheeked|smallroaring-cheeked|longroaring-cheeked|shortroaring-cheeked"
    r"|squareroaring-cheeked|roundroaring-cheeked|pointedroaring-cheeked|strongroaring-cheeked"
    r"|weakroaring-cheeked|firmroaring-cheeked|broadroaring-cheeked|narrowroaring-cheeked"
    r"|heavyroaring-cheeked|lightroaring-cheeked|thickroaring-cheeked|thinroaring-cheeked"
    r"|wideroaring-cheeked|juttingroaring-cheeked|recedingroaring-cheeked|prominentroaring-cheeked"
    r"|lanternroaring-cheeked|ironroaring-cheeked|steelroaring-cheeked|slackroaring-cheeked"
    r"|bigechoing-cheeked|smallechoing-cheeked|longechoing-cheeked|shortechoing-cheeked"
    r"|squareechoing-cheeked|roundechoing-cheeked|pointedechoing-cheeked|strongechoing-cheeked"
    r"|weakechoing-cheeked|firmechoing-cheeked|broadechoing-cheeked|narrowechoing-cheeked"
    r"|heavyechoing-cheeked|lightechoing-cheeked|thickechoing-cheeked|thinechoing-cheeked"
    r"|wideechoing-cheeked|juttingechoing-cheeked|recedingechoing-cheeked|prominentechoing-cheeked"
    r"|lanternechoing-cheeked|ironechoing-cheeked|steelechoing-cheeked|slackechoing-cheeked"
    r"|bigbellowing-cheeked|smallbellowing-cheeked|longbellowing-cheeked|shortbellowing-cheeked"
    r"|squarebellowing-cheeked|roundbellowing-cheeked|pointedbellowing-cheeked|strongbellowing-cheeked"
    r"|weakbellowing-cheeked|firmbellowing-cheeked|broadbellowing-cheeked|narrowbellowing-cheeked"
    r"|heavybellowing-cheeked|lightbellowing-cheeked|thickbellowing-cheeked|thinbellowing-cheeked"
    r"|widebellowing-cheeked|juttingbellowing-cheeked|recedingbellowing-cheeked|prominentbellowing-cheeked"
    r"|lanternbellowing-cheeked|ironbellowing-cheeked|steelbellowing-cheeked|slackbellowing-cheeked"
    r"|bigscreaming-cheeked|smallscreaming-cheeked|longscreaming-cheeked|shortscreaming-cheeked"
    r"|squarescreaming-cheeked|roundscreaming-cheeked|pointedscreaming-cheeked|strongscreaming-cheeked"
    r"|weakscreaming-cheeked|firmscreaming-cheeked|broadscreaming-cheeked|narrowscreaming-cheeked"
    r"|heavyscreaming-cheeked|lightscreaming-cheeked|thickscreaming-cheeked|thinscreaming-cheeked"
    r"|widescreaming-cheeked|juttingscreaming-cheeked|recedingscreaming-cheeked|prominentscreaming-cheeked"
    r"|lanternscreaming-cheeked|ironscreaming-cheeked|steelscreaming-cheeked|slackscreaming-cheeked"
    r"|bigshrieking-cheeked|smallshrieking-cheeked|longshrieking-cheeked|shortshrieking-cheeked"
    r"|squareshrieking-cheeked|roundshrieking-cheeked|pointedshrieking-cheeked|strongshrieking-cheeked"
    r"|weakshrieking-cheeked|firmshrieking-cheeked|broadshrieking-cheeked|narrowshrieking-cheeked"
    r"|heavyshrieking-cheeked|lightshrieking-cheeked|thickshrieking-cheeked|thinshrieking-cheeked"
    r"|wideshrieking-cheeked|juttingshrieking-cheeked|recedingshrieking-cheeked|prominentshrieking-cheeked"
    r"|lanternshrieking-cheeked|ironshrieking-cheeked|steelshrieking-cheeked|slackshrieking-cheeked"
    r"|bighowling-cheeked|smallhowling-cheeked|longhowling-cheeked|shorthowling-cheeked"
    r"|squarehowling-cheeked|roundhowling-cheeked|pointedhowling-cheeked|stronghowling-cheeked"
    r"|weakhowling-cheeked|firmhowling-cheeked|broadhowling-cheeked|narrowhowling-cheeked"
    r"|heavyhowling-cheeked|lighthowling-cheeked|thickhowling-cheeked|thinhowling-cheeked"
    r"|widehowling-cheeked|juttinghowling-cheeked|recedinghowling-cheeked|prominenthowling-cheeked"
    r"|lanternhowling-cheeked|ironhowling-cheeked|steelhowling-cheeked|slackhowling-cheeked"
    r"|bigwailing-cheeked|smallwailing-cheeked|longwailing-cheeked|shortwailing-cheeked"
    r"|squarewailing-cheeked|roundwailing-cheeked|pointedwailing-cheeked|strongwailing-cheeked"
    r"|weakwailing-cheeked|firmwailing-cheeked|broadwailing-cheeked|narrowwailing-cheeked"
    r"|heavywailing-cheeked|lightwailing-cheeked|thickwailing-cheeked|thinwailing-cheeked"
    r"|widewailing-cheeked|juttingwailing-cheeked|recedingwailing-cheeked|prominentwailing-cheeked"
    r"|lanternwailing-cheeked|ironwailing-cheeked|steelwailing-cheeked|slackwailing-cheeked"
    r"|bigyowling-cheeked|smallyowling-cheeked|longyowling-cheeked|shortyowling-cheeked"
    r"|squareyowling-cheeked|roundyowling-cheeked|pointedyowling-cheeked|strongyowling-cheeked"
    r"|weakyowling-cheeked|firmyowling-cheeked|broadyowling-cheeked|narrowyowling-cheeked"
    r"|heavyyowling-cheeked|lightyowling-cheeked|thickyowling-cheeked|thinyowling-cheeked"
    r"|wideyowling-cheeked|juttingyowling-cheeked|recedingyowling-cheeked|prominentyowling-cheeked"
    r"|lanternyowling-cheeked|ironyowling-cheeked|steelyowling-cheeked|slackyowling-cheeked"
    r"|bigyelping-cheeked|smallyelping-cheeked|longyelping-cheeked|shortyelping-cheeked"
    r"|squareyelping-cheeked|roundyelping-cheeked|pointedyelping-cheeked|strongyelping-cheeked"
    r"|weakyelping-cheeked|firmyelping-cheeked|broadyelping-cheeked|narrowyelping-cheeked"
    r"|heavyyelping-cheeked|lightyelping-cheeked|thickyelping-cheeked|thinyelping-cheeked"
    r"|wideyelping-cheeked|juttingyelping-cheeked|recedingyelping-cheeked|prominentyelping-cheeked"
    r"|lanternyelping-cheeked|ironyelping-cheeked|steelyelping-cheeked|slackyelping-cheeked"
    r"|biggroaning-cheeked|smallgroaning-cheeked|longgroaning-cheeked|shortgroaning-cheeked"
    r"|squaregroaning-cheeked|roundgroaning-cheeked|pointedgroaning-cheeked|stronggroaning-cheeked"
    r"|weakgroaning-cheeked|firmgroaning-cheeked|broadgroaning-cheeked|narrowgroaning-cheeked"
    r"|heavygroaning-cheeked|lightgroaning-cheeked|thickgroaning-cheeked|thingroaning-cheeked"
    r"|widegroaning-cheeked|juttinggroaning-cheeked|recedinggroaning-cheeked|prominentgroaning-cheeked"
    r"|lanterngroaning-cheeked|irongroaning-cheeked|steelgroaning-cheeked|slackgroaning-cheeked"
    r"|bigmoaning-cheeked|smallmoaning-cheeked|longmoaning-cheeked|shortmoaning-cheeked"
    r"|squaremoaning-cheeked|roundmoaning-cheeked|pointedmoaning-cheeked|strongmoaning-cheeked"
    r"|weakmoaning-cheeked|firmmoaning-cheeked|broadmoaning-cheeked|narrowmoaning-cheeked"
    r"|heavymoaning-cheeked|lightmoaning-cheeked|thickmoaning-cheeked|thinmoaning-cheeked"
    r"|widemoaning-cheeked|juttingmoaning-cheeked|recedingmoaning-cheeked|prominentmoaning-cheeked"
    r"|lanternmoaning-cheeked|ironmoaning-cheeked|steelmoaning-cheeked|slackmoaning-cheeked"
    r"|bigsobbing-cheeked|smallsobbing-cheeked|longsobbing-cheeked|shortsobbing-cheeked"
    r"|squaresobbing-cheeked|roundsobbing-cheeked|pointedsobbing-cheeked|strongsobbing-cheeked"
    r"|weaksobbing-cheeked|firmsobbing-cheeked|broadsobbing-cheeked|narrowsobbing-cheeked"
    r"|heavysobbing-cheeked|lightsobbing-cheeked|thicksobbing-cheeked|thinsobbing-cheeked"
    r"|widesobbing-cheeked|juttingsobbing-cheeked|recedingsobbing-cheeked|prominentsobbing-cheeked"
    r"|lanternsobbing-cheeked|ironsobbing-cheeked|steelsobbing-cheeked|slacksobbing-cheeked"
    r"|bigweeping-cheeked|smallweeping-cheeked|longweeping-cheeked|shortweeping-cheeked"
    r"|squareweeping-cheeked|roundweeping-cheeked|pointedweeping-cheeked|strongweeping-cheeked"
    r"|weakweeping-cheeked|firmweeping-cheeked|broadweeping-cheeked|narrowweeping-cheeked"
    r"|heavyweeping-cheeked|lightweeping-cheeked|thickweeping-cheeked|thinweeping-cheeked"
    r"|wideweeping-cheeked|juttingweeping-cheeked|recedingweeping-cheeked|prominentweeping-cheeked"
    r"|lanternweeping-cheeked|ironweeping-cheeked|steelweeping-cheeked|slackweeping-cheeked"
    r"|bigcrying-cheeked|smallcrying-cheeked|longcrying-cheeked|shortcrying-cheeked"
    r"|squarecrying-cheeked|roundcrying-cheeked|pointedcrying-cheeked|strongcrying-cheeked"
    r"|weakcrying-cheeked|firmcrying-cheeked|broadcrying-cheeked|narrowcrying-cheeked"
    r"|heavycrying-cheeked|lightcrying-cheeked|thickcrying-cheeked|thincrying-cheeked"
    r"|widecrying-cheeked|juttingcrying-cheeked|recedingcrying-cheeked|prominentcrying-cheeked"
    r"|lanterncrying-cheeked|ironcrying-cheeked|steelcrying-cheeked|slackcrying-cheeked"
    r"|bigwhimpering-cheeked|smallwhimpering-cheeked|longwhimpering-cheeked|shortwhimpering-cheeked"
    r"|squarewhimpering-cheeked|roundwhimpering-cheeked|pointedwhimpering-cheeked|strongwhimpering-cheeked"
    r"|weakwhimpering-cheeked|firmwhimpering-cheeked|broadwhimpering-cheeked|narrowwhimpering-cheeked"
    r"|heavywhimpering-cheeked|lightwhimpering-cheeked|thickwhimpering-cheeked|thinwhimpering-cheeked"
    r"|widewhimpering-cheeked|juttingwhimpering-cheeked|recedingwhimpering-cheeked|prominentwhimpering-cheeked"
    r"|lanternwhimpering-cheeked|ironwhimpering-cheeked|steelwhimpering-cheeked|slackwhimpering-cheeked"
    r"|bigbawling-cheeked|smallbawling-cheeked|longbawling-cheeked|shortbawling-cheeked"
    r"|squarebawling-cheeked|roundbawling-cheeked|pointedbawling-cheeked|strongbawling-cheeked"
    r"|weakbawling-cheeked|firmbawling-cheeked|broadbawling-cheeked|narrowbawling-cheeked"
    r"|heavybawling-cheeked|lightbawling-cheeked|thickbawling-cheeked|thinbawling-cheeked"
    r"|widebawling-cheeked|juttingbawling-cheeked|recedingbawling-cheeked|prominentbawling-cheeked"
    r"|lanternbawling-cheeked|ironbawling-cheeked|steelbawling-cheeked|slackbawling-cheeked"
    r"|bigblubbering-cheeked|smallblubbering-cheeked|longblubbering-cheeked|shortblubbering-cheeked"
    r"|squareblubbering-cheeked|roundblubbering-cheeked|pointedblubbering-cheeked|strongblubbering-cheeked"
    r"|weakblubbering-cheeked|firmblubbering-cheeked|broadblubbering-cheeked|narrowblubbering-cheeked"
    r"|heavyblubbering-cheeked|lightblubbering-cheeked|thickblubbering-cheeked|thinblubbering-cheeked"
    r"|wideblubbering-cheeked|juttingblubbering-cheeked|recedingblubbering-cheeked|prominentblubbering-cheeked"
    r"|lanternblubbering-cheeked|ironblubbering-cheeked|steelblubbering-cheeked|slackblubbering-cheeked"
    r"|bigsniffling-cheeked|smallsniffling-cheeked|longsniffling-cheeked|shortsniffling-cheeked"
    r"|squaresniffling-cheeked|roundsniffling-cheeked|pointedsniffling-cheeked|strongsniffling-cheeked"
    r"|weaksniffling-cheeked|firmsniffling-cheeked|broadsniffling-cheeked|narrowsniffling-cheeked"
    r"|heavysniffling-cheeked|lightsniffling-cheeked|thicksniffling-cheeked|thinsniffling-cheeked"
    r"|widesniffling-cheeked|juttingsniffling-cheeked|recedingsniffling-cheeked|prominentsniffling-cheeked"
    r"|lanternsniffling-cheeked|ironsniffling-cheeked|steelsniffling-cheeked|slacksniffling-cheeked"
    r"|bigsniveling-cheeked|smallsniveling-cheeked|longsniveling-cheeked|shortsniveling-cheeked"
    r"|squaresniveling-cheeked|roundsniveling-cheeked|pointedsniveling-cheeked|strongsniveling-cheeked"
    r"|weaksniveling-cheeked|firmsniveling-cheeked|broadsniveling-cheeked|narrowsniveling-cheeked"
    r"|heavysniveling-cheeked|lightsniveling-cheeked|thicksniveling-cheeked|thinsniveling-cheeked"
    r"|widesniveling-cheeked|juttingsniveling-cheeked|recedingsniveling-cheeked|prominentsniveling-cheeked"
    r"|lanternsniveling-cheeked|ironsniveling-cheeked|steelsniveling-cheeked|slacksniveling-cheeked"
    r"|bigwhining-cheeked|smallwhining-cheeked|longwhining-cheeked|shortwhining-cheeked"
    r"|squarewhining-cheeked|roundwhining-cheeked|pointedwhining-cheeked|strongwhining-cheeked"
    r"|weakwhining-cheeked|firmwhining-cheeked|broadwhining-cheeked|narrowwhining-cheeked"
    r"|heavywhining-cheeked|lightwhining-cheeked|thickwhining-cheeked|thinwhining-cheeked"
    r"|widewhining-cheeked|juttingwhining-cheeked|recedingwhining-cheeked|prominentwhining-cheeked"
    r"|lanternwhining-cheeked|ironwhining-cheeked|steelwhining-cheeked|slackwhining-cheeked"
    r"|bigmewling-cheeked|smallmewling-cheeked|longmewling-cheeked|shortmewling-cheeked"
    r"|squaremewling-cheeked|roundmewling-cheeked|pointedmewling-cheeked|strongmewling-cheeked"
    r"|weakmewling-cheeked|firmmewling-cheeked|broadmewling-cheeked|narrowmewling-cheeked"
    r"|heavymewling-cheeked|lightmewling-cheeked|thickmewling-cheeked|thinmewling-cheeked"
    r"|widemewling-cheeked|juttingmewling-cheeked|recedingmewling-cheeked|prominentmewling-cheeked"
    r"|lanternmewling-cheeked|ironmewling-cheeked|steelmewling-cheeked|slackmewling-cheeked"
    r"|bigpuling-cheeked|smallpuling-cheeked|longpuling-cheeked|shortpuling-cheeked"
    r"|squarepuling-cheeked|roundpuling-cheeked|pointedpuling-cheeked|strongpuling-cheeked"
    r"|weakpuling-cheeked|firmpuling-cheeked|broadpuling-cheeked|narrowpuling-cheeked"
    r"|heavypuling-cheeked|lightpuling-cheeked|thickpuling-cheeked|thinpuling-cheeked"
    r"|widepuling-cheeked|juttingpuling-cheeked|recedingpuling-cheeked|prominentpuling-cheeked"
    r"|lanternpuling-cheeked|ironpuling-cheeked|steelpuling-cheeked|slackpuling-cheeked"
    r"|bigfretting-cheeked|smallfretting-cheeked|longfretting-cheeked|shortfretting-cheeked"
    r"|squarefretting-cheeked|roundfretting-cheeked|pointedfretting-cheeked|strongfretting-cheeked"
    r"|weakfretting-cheeked|firmfretting-cheeked|broadfretting-cheeked|narrowfretting-cheeked"
    r"|heavyfretting-cheeked|lightfretting-cheeked|thickfretting-cheeked|thinfretting-cheeked"
    r"|widefretting-cheeked|juttingfretting-cheeked|recedingfretting-cheeked|prominentfretting-cheeked"
    r"|lanternfretting-cheeked|ironfretting-cheeked|steelfretting-cheeked|slackfretting-cheeked"
    r"|biggriping-cheeked|smallgriping-cheeked|longgriping-cheeked|shortgriping-cheeked"
    r"|squaregriping-cheeked|roundgriping-cheeked|pointedgriping-cheeked|stronggriping-cheeked"
    r"|weakgriping-cheeked|firmgriping-cheeked|broadgriping-cheeked|narrowgriping-cheeked"
    r"|heavygriping-cheeked|lightgriping-cheeked|thickgriping-cheeked|thingriping-cheeked"
    r"|widegriping-cheeked|juttinggriping-cheeked|recedinggriping-cheeked|prominentgriping-cheeked"
    r"|lanterngriping-cheeked|irongriping-cheeked|steelgriping-cheeked|slackgriping-cheeked"
    r"|biggrumbling-cheeked|smallgrumbling-cheeked|longgrumbling-cheeked|shortgrumbling-cheeked"
    r"|squaregrumbling-cheeked|roundgrumbling-cheeked|pointedgrumbling-cheeked|stronggrumbling-cheeked"
    r"|weakgrumbling-cheeked|firmgrumbling-cheeked|broadgrumbling-cheeked|narrowgrumbling-cheeked"
    r"|heavygrumbling-cheeked|lightgrumbling-cheeked|thickgrumbling-cheeked|thingrumbling-cheeked"
    r"|widegrumbling-cheeked|juttinggrumbling-cheeked|recedinggrumbling-cheeked|prominentgrumbling-cheeked"
    r"|lanterngrumbling-cheeked|irongrumbling-cheeked|steelgrumbling-cheeked|slackgrumbling-cheeked"
    r"|biggrousing-cheeked|smallgrousing-cheeked|longgrousing-cheeked|shortgrousing-cheeked"
    r"|squaregrousing-cheeked|roundgrousing-cheeked|pointedgrousing-cheeked|stronggrousing-cheeked"
    r"|weakgrousing-cheeked|firmgrousing-cheeked|broadgrousing-cheeked|narrowgrousing-cheeked"
    r"|heavygrousing-cheeked|lightgrousing-cheeked|thickgrousing-cheeked|thingrousing-cheeked"
    r"|widegrousing-cheeked|juttinggrousing-cheeked|recedinggrousing-cheeked|prominentgrousing-cheeked"
    r"|lanterngrousing-cheeked|irongrousing-cheeked|steelgrousing-cheeked|slackgrousing-cheeked"
    r"|bigmuttering-cheeked|smallmuttering-cheeked|longmuttering-cheeked|shortmuttering-cheeked"
    r"|squaremuttering-cheeked|roundmuttering-cheeked|pointedmuttering-cheeked|strongmuttering-cheeked"
    r"|weakmuttering-cheeked|firmmuttering-cheeked|broadmuttering-cheeked|narrowmuttering-cheeked"
    r"|heavymuttering-cheeked|lightmuttering-cheeked|thickmuttering-cheeked|thinmuttering-cheeked"
    r"|widemuttering-cheeked|juttingmuttering-cheeked|recedingmuttering-cheeked|prominentmuttering-cheeked"
    r"|lanternmuttering-cheeked|ironmuttering-cheeked|steelmuttering-cheeked|slackmuttering-cheeked"
    r"|bigcomplaining-cheeked|smallcomplaining-cheeked|longcomplaining-cheeked|shortcomplaining-cheeked"
    r"|squarecomplaining-cheeked|roundcomplaining-cheeked|pointedcomplaining-cheeked|strongcomplaining-cheeked"
    r"|weakcomplaining-cheeked|firmcomplaining-cheeked|broadcomplaining-cheeked|narrowcomplaining-cheeked"
    r"|heavycomplaining-cheeked|lightcomplaining-cheeked|thickcomplaining-cheeked|thincomplaining-cheeked"
    r"|widecomplaining-cheeked|juttingcomplaining-cheeked|recedingcomplaining-cheeked|prominentcomplaining-cheeked"
    r"|lanterncomplaining-cheeked|ironcomplaining-cheeked|steelcomplaining-cheeked|slackcomplaining-cheeked"
    r"|biglamenting-cheeked|smalllamenting-cheeked|longlamenting-cheeked|shortlamenting-cheeked"
    r"|squarelamenting-cheeked|roundlamenting-cheeked|pointedlamenting-cheeked|stronglamenting-cheeked"
    r"|weaklamenting-cheeked|firmlamenting-cheeked|broadlamenting-cheeked|narrowlamenting-cheeked"
    r"|heavylamenting-cheeked|lightlamenting-cheeked|thicklamenting-cheeked|thinlamenting-cheeked"
    r"|widelamenting-cheeked|juttinglamenting-cheeked|recedinglamenting-cheeked|prominentlamenting-cheeked"
    r"|lanternlamenting-cheeked|ironlamenting-cheeked|steellamenting-cheeked|slacklamenting-cheeked"
    r"|bigbemoaning-cheeked|smallbemoaning-cheeked|longbemoaning-cheeked|shortbemoaning-cheeked"
    r"|squarebemoaning-cheeked|roundbemoaning-cheeked|pointedbemoaning-cheeked|strongbemoaning-cheeked"
    r"|weakbemoaning-cheeked|firmbemoaning-cheeked|broadbemoaning-cheeked|narrowbemoaning-cheeked"
    r"|heavybemoaning-cheeked|lightbemoaning-cheeked|thickbemoaning-cheeked|thinbemoaning-cheeked"
    r"|widebemoaning-cheeked|juttingbemoaning-cheeked|recedingbemoaning-cheeked|prominentbemoaning-cheeked"
    r"|lanternbemoaning-cheeked|ironbemoaning-cheeked|steelbemoaning-cheeked|slackbemoaning-cheeked"
    r"|bigbewailing-cheeked|smallbewailing-cheeked|longbewailing-cheeked|shortbewailing-cheeked"
    r"|squarebewailing-cheeked|roundbewailing-cheeked|pointedbewailing-cheeked|strongbewailing-cheeked"
    r"|weakbewailing-cheeked|firmbewailing-cheeked|broadbewailing-cheeked|narrowbewailing-cheeked"
    r"|heavybewailing-cheeked|lightbewailing-cheeked|thickbewailing-cheeked|thinbewailing-cheeked"
    r"|widebewailing-cheeked|juttingbewailing-cheeked|recedingbewailing-cheeked|prominentbewailing-cheeked"
    r"|lanternbewailing-cheeked|ironbewailing-cheeked|steelbewailing-cheeked|slackbewailing-cheeked"
    r"|bigmourning-cheeked|smallmourning-cheeked|longmourning-cheeked|shortmourning-cheeked"
    r"|squaremourning-cheeked|roundmourning-cheeked|pointedmourning-cheeked|strongmourning-cheeked"
    r"|weakmourning-cheeked|firmmourning-cheeked|broadmourning-cheeked|narrowmourning-cheeked"
    r"|heavymourning-cheeked|lightmourning-cheeked|thickmourning-cheeked|thinmourning-cheeked"
    r"|widemourning-cheeked|juttingmourning-cheeked|recedingmourning-cheeked|prominentmourning-cheeked"
    r"|lanternmourning-cheeked|ironmourning-cheeked|steelmourning-cheeked|slackmourning-cheeked"
    r"|biggrieving-cheeked|smallgrieving-cheeked|longgrieving-cheeked|shortgrieving-cheeked"
    r"|squaregrieving-cheeked|roundgrieving-cheeked|pointedgrieving-cheeked|stronggrieving-cheeked"
    r"|weakgrieving-cheeked|firmgrieving-cheeked|broadgrieving-cheeked|narrowgrieving-cheeked"
    r"|heavygrieving-cheeked|lightgrieving-cheeked|thickgrieving-cheeked|thingrieving-cheeked"
    r"|widegrieving-cheeked|juttinggrieving-cheeked|recedinggrieving-cheeked|prominentgrieving-cheeked"
    r"|lanterngrieving-cheeked|irongrieving-cheeked|steelgrieving-cheeked|slackgrieving-cheeked"
    r"|bigsorrowing-cheeked|smallsorrowing-cheeked|longsorrowing-cheeked|shortsorrowing-cheeked"
    r"|squaresorrowing-cheeked|roundsorrowing-cheeked|pointedsorrowing-cheeked|strongsorrowing-cheeked"
    r"|weaksorrowing-cheeked|firmsorrowing-cheeked|broadsorrowing-cheeked|narrowsorrowing-cheeked"
    r"|heavysorrowing-cheeked|lightsorrowing-cheeked|thicksorrowing-cheeked|thinsorrowing-cheeked"
    r"|widesorrowing-cheeked|juttingsorrowing-cheeked|recedingsorrowing-cheeked|prominentsorrowing-cheeked"
    r"|lanternsorrowing-cheeked|ironsorrowing-cheeked|steelsorrowing-cheeked|slacksorrowing-cheeked"
    r"|bigkeening-cheeked|smallkeening-cheeked|longkeening-cheeked|shortkeening-cheeked"
    r"|squarekeening-cheeked|roundkeening-cheeked|pointedkeening-cheeked|strongkeening-cheeked"
    r"|weakkeening-cheeked|firmkeening-cheeked|broadkeening-cheeked|narrowkeening-cheeked"
    r"|heavykeening-cheeked|lightkeening-cheeked|thickkeening-cheeked|thinkeening-cheeked"
    r"|widekeening-cheeked|juttingkeening-cheeked|recedingkeening-cheeked|prominentkeening-cheeked"
        r"|lanternkeening-cheeked|ironkeening-cheeked|steelkeening-cheeked|slackkeening-cheeked"
    r"|bigtearful-cheeked|smalltearful-cheeked|longtearful-cheeked|shorttearful-cheeked"
    r"|squaretearful-cheeked|roundtearful-cheeked|pointedtearful-cheeked|strongtearful-cheeked"
    r"|weaktearful-cheeked|firmtearful-cheeked|broadtearful-cheeked|narrowtearful-cheeked"
    r"|heavytearful-cheeked|lighttearful-cheeked|thicktearful-cheeked|thintearful-cheeked"
    r"|widetearful-cheeked|juttingtearful-cheeked|recedingtearful-cheeked|prominenttearful-cheeked"
    r"|lanterntearful-cheeked|irontearful-cheeked|steeltearful-cheeked|slacktearful-cheeked"
    r"|bigteary-cheeked|smallteary-cheeked|longteary-cheeked|shortteary-cheeked"
    r"|squareteary-cheeked|roundteary-cheeked|pointedteary-cheeked|strongteary-cheeked"
    r"|weakteary-cheeked|firmteary-cheeked|broadteary-cheeked|narrowteary-cheeked"
    r"|heavyteary-cheeked|lightteary-cheeked|thickteary-cheeked|thinteary-cheeked"
    r"|wideteary-cheeked|juttingteary-cheeked|recedingteary-cheeked|prominentteary-cheeked"
    r"|lanternteary-cheeked|ironteary-cheeked|steelteary-cheeked|slackteary-cheeked"
    r"|bigwatery-cheeked|smallwatery-cheeked|longwatery-cheeked|shortwatery-cheeked"
    r"|squarewatery-cheeked|roundwatery-cheeked|pointedwatery-cheeked|strongwatery-cheeked"
    r"|weakwatery-cheeked|firmwatery-cheeked|broadwatery-cheeked|narrowwatery-cheeked"
    r"|heavywatery-cheeked|lightwatery-cheeked|thickwatery-cheeked|thinwatery-cheeked"
    r"|widewatery-cheeked|juttingwatery-cheeked|recedingwatery-cheeked|prominentwatery-cheeked"
    r"|lanternwatery-cheeked|ironwatery-cheeked|steelwatery-cheeked|slackwatery-cheeked"
    r"|bigmisty-cheeked|smallmisty-cheeked|longmisty-cheeked|shortmisty-cheeked"
    r"|squaremisty-cheeked|roundmisty-cheeked|pointedmisty-cheeked|strongmisty-cheeked"
    r"|weakmisty-cheeked|firmmisty-cheeked|broadmisty-cheeked|narrowmisty-cheeked"
    r"|heavymisty-cheeked|lightmisty-cheeked|thickmisty-cheeked|thinmisty-cheeked"
    r"|widemisty-cheeked|juttingmisty-cheeked|recedingmisty-cheeked|prominentmisty-cheeked"
    r"|lanternmisty-cheeked|ironmisty-cheeked|steelmisty-cheeked|slackmisty-cheeked"
    r"|bigdamp-cheeked|smalldamp-cheeked|longdamp-cheeked|shortdamp-cheeked"
    r"|squaredamp-cheeked|rounddamp-cheeked|pointeddamp-cheeked|strongdamp-cheeked"
    r"|weakdamp-cheeked|firmdamp-cheeked|broaddamp-cheeked|narrowdamp-cheeked"
    r"|heavydamp-cheeked|lightdamp-cheeked|thickdamp-cheeked|thindamp-cheeked"
    r"|widedamp-cheeked|juttingdamp-cheeked|recedingdamp-cheeked|prominentdamp-cheeked"
    r"|lanterndamp-cheeked|irondamp-cheeked|steeldamp-cheeked|slackdamp-cheeked"
    r"|bigmoist-cheeked|smallmoist-cheeked|longmoist-cheeked|shortmoist-cheeked"
    r"|squaremoist-cheeked|roundmoist-cheeked|pointedmoist-cheeked|strongmoist-cheeked"
    r"|weakmoist-cheeked|firmmoist-cheeked|broadmoist-cheeked|narrowmoist-cheeked"
    r"|heavymoist-cheeked|lightmoist-cheeked|thickmoist-cheeked|thinmoist-cheeked"
    r"|widemoist-cheeked|juttingmoist-cheeked|recedingmoist-cheeked|prominentmoist-cheeked"
    r"|lanternmoist-cheeked|ironmoist-cheeked|steelmoist-cheeked|slackmoist-cheeked"
    r"|bigwet-cheeked|smallwet-cheeked|longwet-cheeked|shortwet-cheeked"
    r"|squarewet-cheeked|roundwet-cheeked|pointedwet-cheeked|strongwet-cheeked"
    r"|weakwet-cheeked|firmwet-cheeked|broadwet-cheeked|narrowwet-cheeked"
    r"|heavywet-cheeked|lightwet-cheeked|thickwet-cheeked|thinwet-cheeked"
    r"|widewet-cheeked|juttingwet-cheeked|recedingwet-cheeked|prominentwet-cheeked"
    r"|lanternwet-cheeked|ironwet-cheeked|steelwet-cheeked|slackwet-cheeked"
    r"|bigsoggy-cheeked|smallsoggy-cheeked|longsoggy-cheeked|shortsoggy-cheeked"
    r"|squaresoggy-cheeked|roundsoggy-cheeked|pointedsoggy-cheeked|strongsoggy-cheeked"
    r"|weaksoggy-cheeked|firmsoggy-cheeked|broadsoggy-cheeked|narrowsoggy-cheeked"
    r"|heavysoggy-cheeked|lightsoggy-cheeked|thicksoggy-cheeked|thinsoggy-cheeked"
    r"|widesoggy-cheeked|juttingsoggy-cheeked|recedingsoggy-cheeked|prominentsoggy-cheeked"
    r"|lanternsoggy-cheeked|ironsoggy-cheeked|steelsoggy-cheeked|slacksoggy-cheeked"
    r"|bigsoaked-cheeked|smallsoaked-cheeked|longsoaked-cheeked|shortsoaked-cheeked"
    r"|squaresoaked-cheeked|roundsoaked-cheeked|pointedsoaked-cheeked|strongsoaked-cheeked"
    r"|weaksoaked-cheeked|firmsoaked-cheeked|broadsoaked-cheeked|narrowsoaked-cheeked"
    r"|heavysoaked-cheeked|lightsoaked-cheeked|thicksoaked-cheeked|thinsoaked-cheeked"
    r"|widesoaked-cheeked|juttingsoaked-cheeked|recedingsoaked-cheeked|prominentsoaked-cheeked"
    r"|lanternsoaked-cheeked|ironsoaked-cheeked|steelsoaked-cheeked|slacksoaked-cheeked"
    r"|bigdrenched-cheeked|smalldrenched-cheeked|longdrenched-cheeked|shortdrenched-cheeked"
    r"|squaredrenched-cheeked|rounddrenched-cheeked|pointeddrenched-cheeked|strongdrenched-cheeked"
    r"|weakdrenched-cheeked|firmdrenched-cheeked|broaddrenched-cheeked|narrowdrenched-cheeked"
    r"|heavydrenched-cheeked|lightdrenched-cheeked|thickdrenched-cheeked|thindrenched-cheeked"
    r"|widedrenched-cheeked|juttingdrenched-cheeked|recedingdrenched-cheeked|prominentdrenched-cheeked"
    r"|lanterndrenched-cheeked|irondrenched-cheeked|steeldrenched-cheeked|slackdrenched-cheeked"
    r"|bigsaturated-cheeked|smallsaturated-cheeked|longsaturated-cheeked|shortsaturated-cheeked"
    r"|squaresaturated-cheeked|roundsaturated-cheeked|pointedsaturated-cheeked|strongsaturated-cheeked"
    r"|weaksaturated-cheeked|firmsaturated-cheeked|broadsaturated-cheeked|narrowsaturated-cheeked"
    r"|heavysaturated-cheeked|lightsaturated-cheeked|thicksaturated-cheeked|thinsaturated-cheeked"
    r"|widesaturated-cheeked|juttingsaturated-cheeked|recedingsaturated-cheeked|prominentsaturated-cheeked"
    r"|lanternsaturated-cheeked|ironsaturated-cheeked|steelsaturated-cheeked|slacksaturated-cheeked"
    r"|bigdripping-cheeked|smalldripping-cheeked|longdripping-cheeked|shortdripping-cheeked"
    r"|squaredripping-cheeked|rounddripping-cheeked|pointeddripping-cheeked|strongdripping-cheeked"
    r"|weakdripping-cheeked|firmdripping-cheeked|broaddripping-cheeked|narrowdripping-cheeked"
    r"|heavydripping-cheeked|lightdripping-cheeked|thickdripping-cheeked|thindripping-cheeked"
    r"|widedripping-cheeked|juttingdripping-cheeked|recedingdripping-cheeked|prominentdripping-cheeked"
    r"|lanterndripping-cheeked|irondripping-cheeked|steeldripping-cheeked|slackdripping-cheeked"
    r"|bigsodden-cheeked|smallsodden-cheeked|longsodden-cheeked|shortsodden-cheeked"
    r"|squaresodden-cheeked|roundsodden-cheeked|pointedsodden-cheeked|strongsodden-cheeked"
    r"|weaksodden-cheeked|firmsodden-cheeked|broadsodden-cheeked|narrowsodden-cheeked"
    r"|heavysodden-cheeked|lightsodden-cheeked|thicksodden-cheeked|thinsodden-cheeked"
    r"|widesodden-cheeked|juttingsodden-cheeked|recedingsodden-cheeked|prominentsodden-cheeked"
    r"|lanternsodden-cheeked|ironsodden-cheeked|steelsodden-cheeked|slacksodden-cheeked"
    r"|bigwaterlogged-cheeked|smallwaterlogged-cheeked|longwaterlogged-cheeked|shortwaterlogged-cheeked"
    r"|squarewaterlogged-cheeked|roundwaterlogged-cheeked|pointedwaterlogged-cheeked|strongwaterlogged-cheeked"
    r"|weakwaterlogged-cheeked|firmwaterlogged-cheeked|broadwaterlogged-cheeked|narrowwaterlogged-cheeked"
    r"|heavywaterlogged-cheeked|lightwaterlogged-cheeked|thickwaterlogged-cheeked|thinwaterlogged-cheeked"
    r"|widewaterlogged-cheeked|juttingwaterlogged-cheeked|recedingwaterlogged-cheeked|prominentwaterlogged-cheeked"
    r"|lanternwaterlogged-cheeked|ironwaterlogged-cheeked|steelwaterlogged-cheeked|slackwaterlogged-cheeked"
    r"|bigsopping-cheeked|smallsopping-cheeked|longsopping-cheeked|shortsopping-cheeked"
    r"|squaresopping-cheeked|roundsopping-cheeked|pointedsopping-cheeked|strongsopping-cheeked"
    r"|weaksopping-cheeked|firmsopping-cheeked|broadsopping-cheeked|narrowsopping-cheeked"
    r"|heavysopping-cheeked|lightsopping-cheeked|thicksopping-cheeked|thinsopping-cheeked"
    r"|widesopping-cheeked|juttingsopping-cheeked|recedingsopping-cheeked|prominentsopping-cheeked"
    r"|lanternsopping-cheeked|ironsopping-cheeked|steelsopping-cheeked|slacksopping-cheeked"
    r"|bigwringing-cheeked|smallwringing-cheeked|longwringing-cheeked|shortwringing-cheeked"
    r"|squarewringing-cheeked|roundwringing-cheeked|pointedwringing-cheeked|strongwringing-cheeked"
    r"|weakwringing-cheeked|firmwringing-cheeked|broadwringing-cheeked|narrowwringing-cheeked"
    r"|heavywringing-cheeked|lightwringing-cheeked|thickwringing-cheeked|thinwringing-cheeked"
    r"|widewringing-cheeked|juttingwringing-cheeked|recedingwringing-cheeked|prominentwringing-cheeked"
    r"|lanternwringing-cheeked|ironwringing-cheeked|steelwringing-cheeked|slackwringing-cheeked"
    r"|bigdripping-wet-cheeked|smalldripping-wet-cheeked|longdripping-wet-cheeked|shortdripping-wet-cheeked"
    r"|squaredripping-wet-cheeked|rounddripping-wet-cheeked|pointeddripping-wet-cheeked|strongdripping-wet-cheeked"
    r"|weakdripping-wet-cheeked|firmdripping-wet-cheeked|broaddripping-wet-cheeked|narrowdripping-wet-cheeked"
    r"|heavydripping-wet-cheeked|lightdripping-wet-cheeked|thickdripping-wet-cheeked|thindripping-wet-cheeked"
    r"|widedripping-wet-cheeked|juttingdripping-wet-cheeked|recedingdripping-wet-cheeked|prominentdripping-wet-cheeked"
    r"|lanterndripping-wet-cheeked|irondripping-wet-cheeked|steeldripping-wet-cheeked|slackdripping-wet-cheeked"
    r"|bigwrung-cheeked|smallwrung-cheeked|longwrung-cheeked|shortwrung-cheeked"
    r"|squarewrung-cheeked|roundwrung-cheeked|pointedwrung-cheeked|strongwrung-cheeked"
    r"|weakwrung-cheeked|firmwrung-cheeked|broadwrung-cheeked|narrowwrung-cheeked"
    r"|heavywrung-cheeked|lightwrung-cheeked|thickwrung-cheeked|thinwrung-cheeked"
    r"|widewrung-cheeked|juttingwrung-cheeked|recedingwrung-cheeked|prominentwrung-cheeked"
    r"|lanternwrung-cheeked|ironwrung-cheeked|steelwrung-cheeked|slackwrung-cheeked"
    r"|bigsoaking-wet-cheeked|smallsoaking-wet-cheeked|longsoaking-wet-cheeked|shortsoaking-wet-cheeked"
    r"|squaresoaking-wet-cheeked|roundsoaking-wet-cheeked|pointedsoaking-wet-cheeked|strongsoaking-wet-cheeked"
    r"|weaksoaking-wet-cheeked|firmsoaking-wet-cheeked|broadsoaking-wet-cheeked|narrowsoaking-wet-cheeked"
    r"|heavysoaking-wet-cheeked|lightsoaking-wet-cheeked|thicksoaking-wet-cheeked|thinsoaking-wet-cheeked"
    r"|widesoaking-wet-cheeked|juttingsoaking-wet-cheeked|recedingsoaking-wet-cheeked|prominentsoaking-wet-cheeked"
    r"|lanternsoaking-wet-cheeked|ironsoaking-wet-cheeked|steelsoaking-wet-cheeked|slacksoaking-wet-cheeked"
    r"|bigwrung-out-cheeked|smallwrung-out-cheeked|longwrung-out-cheeked|shortwrung-out-cheeked"
    r"|squarewrung-out-cheeked|roundwrung-out-cheeked|pointedwrung-out-cheeked|strongwrung-out-cheeked"
    r"|weakwrung-out-cheeked|firmwrung-out-cheeked|broadwrung-out-cheeked|narrowwrung-out-cheeked"
    r"|heavywrung-out-cheeked|lightwrung-out-cheeked|thickwrung-out-cheeked|thinwrung-out-cheeked"
    r"|widewrung-out-cheeked|juttingwrung-out-cheeked|recedingwrung-out-cheeked|prominentwrung-out-cheeked"
    r"|lanternwrung-out-cheeked|ironwrung-out-cheeked|steelwrung-out-cheeked|slackwrung-out-cheeked"
    r"|bigsoaked-through-cheeked|smallsoaked-through-cheeked|longsoaked-through-cheeked|shortsoaked-through-cheeked"
    r"|squaresoaked-through-cheeked|roundsoaked-through-cheeked|pointedsoaked-through-cheeked|strongsoaked-through-cheeked"
    r"|weaksoaked-through-cheeked|firmsoaked-through-cheeked|broadsoaked-through-cheeked|narrowsoaked-through-cheeked"
    r"|heavysoaked-through-cheeked|lightsoaked-through-cheeked|thicksoaked-through-cheeked|thinsoaked-through-cheeked"
    r"|widesoaked-through-cheeked|juttingsoaked-through-cheeked|recedingsoaked-through-cheeked|prominentsoaked-through-cheeked"
    r"|lanternsoaked-through-cheeked|ironsoaked-through-cheeked|steelsoaked-through-cheeked|slacksoaked-through-cheeked"
    r"|bigwrung-dry-cheeked|smallwrung-dry-cheeked|longwrung-dry-cheeked|shortwrung-dry-cheeked"
    r"|squarewrung-dry-cheeked|roundwrung-dry-cheeked|pointedwrung-dry-cheeked|strongwrung-dry-cheeked"
    r"|weakwrung-dry-cheeked|firmwrung-dry-cheeked|broadwrung-dry-cheeked|narrowwrung-dry-cheeked"
    r"|heavywrung-dry-cheeked|lightwrung-dry-cheeked|thickwrung-dry-cheeked|thinwrung-dry-cheeked"
    r"|widewrung-dry-cheeked|juttingwrung-dry-cheeked|recedingwrung-dry-cheeked|prominentwrung-dry-cheeked"
    r"|lanternwrung-dry-cheeked|ironwrung-dry-cheeked|steelwrung-dry-cheeked|slackwrung-dry-cheeked"
    r"|bigsoaking-through-cheeked|smallsoaking-through-cheeked|longsoaking-through-cheeked|shortsoaking-through-cheeked"
    r"|squaresoaking-through-cheeked|roundsoaking-through-cheeked|pointedsoaking-through-cheeked|strongsoaking-through-cheeked"
    r"|weaksoaking-through-cheeked|firmsoaking-through-cheeked|broadsoaking-through-cheeked|narrowsoaking-through-cheeked"
    r"|heavysoaking-through-cheeked|lightsoaking-through-cheeked|thicksoaking-through-cheeked|thinsoaking-through-cheeked"
    r"|widesoaking-through-cheeked|juttingsoaking-through-cheeked|recedingsoaking-through-cheeked|prominentsoaking-through-cheeked"
    r"|lanternsoaking-through-cheeked|ironsoaking-through-cheeked|steelsoaking-through-cheeked|slacksoaking-through-cheeked"
    r"|bigwrung-tight-cheeked|smallwrung-tight-cheeked|longwrung-tight-cheeked|shortwrung-tight-cheeked"
    r"|squarewrung-tight-cheeked|roundwrung-tight-cheeked|pointedwrung-tight-cheeked|strongwrung-tight-cheeked"
    r"|weakwrung-tight-cheeked|firmwrung-tight-cheeked|broadwrung-tight-cheeked|narrowwrung-tight-cheeked"
    r"|heavywrung-tight-cheeked|lightwrung-tight-cheeked|thickwrung-tight-cheeked|thinwrung-tight-cheeked"
    r"|widewrung-tight-cheeked|juttingwrung-tight-cheeked|recedingwrung-tight-cheeked|prominentwrung-tight-cheeked"
        r"|lanternwrung-tight-cheeked|ironwrung-tight-cheeked|steelwrung-tight-cheeked|slackwrung-tight-cheeked"
    r"|bigdripping-through-cheeked|smalldripping-through-cheeked|longdripping-through-cheeked|shortdripping-through-cheeked"
    r"|squaredripping-through-cheeked|rounddripping-through-cheeked|pointeddripping-through-cheeked|strongdripping-through-cheeked"
    r"|weakdripping-through-cheeked|firmdripping-through-cheeked|broaddripping-through-cheeked|narrowdripping-through-cheeked"
    r"|heavydripping-through-cheeked|lightdripping-through-cheeked|thickdripping-through-cheeked|thindripping-through-cheeked"
    r"|widedripping-through-cheeked|juttingdripping-through-cheeked|recedingdripping-through-cheeked|prominentdripping-through-cheeked"
    r"|lanterndripping-through-cheeked|irondripping-through-cheeked|steeldripping-through-cheeked|slackdripping-through-cheeked"
    r"|bigwrung-loose-cheeked|smallwrung-loose-cheeked|longwrung-loose-cheeked|shortwrung-loose-cheeked"
    r"|squarewrung-loose-cheeked|roundwrung-loose-cheeked|pointedwrung-loose-cheeked|strongwrung-loose-cheeked"
    r"|weakwrung-loose-cheeked|firmwrung-loose-cheeked|broadwrung-loose-cheeked|narrowwrung-loose-cheeked"
    r"|heavywrung-loose-cheeked|lightwrung-loose-cheeked|thickwrung-loose-cheeked|thinwrung-loose-cheeked"
    r"|widewrung-loose-cheeked|juttingwrung-loose-cheeked|recedingwrung-loose-cheeked|prominentwrung-loose-cheeked"
    r"|lanternwrung-loose-cheeked|ironwrung-loose-cheeked|steelwrung-loose-cheeked|slackwrung-loose-cheeked"
    r"|bigdripped-through-cheeked|smalldripped-through-cheeked|longdripped-through-cheeked|shortdripped-through-cheeked"
    r"|squaredripped-through-cheeked|rounddripped-through-cheeked|pointeddripped-through-cheeked|strongdripped-through-cheeked"
    r"|weakdripped-through-cheeked|firmdripped-through-cheeked|broaddripped-through-cheeked|narrowdripped-through-cheeked"
    r"|heavydripped-through-cheeked|lightdripped-through-cheeked|thickdripped-through-cheeked|thindripped-through-cheeked"
    r"|widedripped-through-cheeked|juttingdripped-through-cheeked|recedingdripped-through-cheeked|prominentdripped-through-cheeked"
    r"|lanterndripped-through-cheeked|irondripped-through-cheeked|steeldripped-through-cheeked|slackdripped-through-cheeked"
    r"|bigwrung-soft-cheeked|smallwrung-soft-cheeked|longwrung-soft-cheeked|shortwrung-soft-cheeked"
    r"|squarewrung-soft-cheeked|roundwrung-soft-cheeked|pointedwrung-soft-cheeked|strongwrung-soft-cheeked"
    r"|weakwrung-soft-cheeked|firmwrung-soft-cheeked|broadwrung-soft-cheeked|narrowwrung-soft-cheeked"
    r"|heavywrung-soft-cheeked|lightwrung-soft-cheeked|thickwrung-soft-cheeked|thinwrung-soft-cheeked"
    r"|widewrung-soft-cheeked|juttingwrung-soft-cheeked|recedingwrung-soft-cheeked|prominentwrung-soft-cheeked"
    r"|lanternwrung-soft-cheeked|ironwrung-soft-cheeked|steelwrung-soft-cheeked|slackwrung-soft-cheeked"
    r"|bigdripped-wet-cheeked|smalldripped-wet-cheeked|longdripped-wet-cheeked|shortdripped-wet-cheeked"
    r"|squaredripped-wet-cheeked|rounddripped-wet-cheeked|pointeddripped-wet-cheeked|strongdripped-wet-cheeked"
    r"|weakdripped-wet-cheeked|firmdripped-wet-cheeked|broaddripped-wet-cheeked|narrowdripped-wet-cheeked"
    r"|heavydripped-wet-cheeked|lightdripped-wet-cheeked|thickdripped-wet-cheeked|thindripped-wet-cheeked"
    r"|widedripped-wet-cheeked|juttingdripped-wet-cheeked|recedingdripped-wet-cheeked|prominentdripped-wet-cheeked"
    r"|lanterndripped-wet-cheeked|irondripped-wet-cheeked|steeldripped-wet-cheeked|slackdripped-wet-cheeked"
    r"|bigwrung-firm-cheeked|smallwrung-firm-cheeked|longwrung-firm-cheeked|shortwrung-firm-cheeked"
    r"|squarewrung-firm-cheeked|roundwrung-firm-cheeked|pointedwrung-firm-cheeked|strongwrung-firm-cheeked"
    r"|weakwrung-firm-cheeked|firmwrung-firm-cheeked|broadwrung-firm-cheeked|narrowwrung-firm-cheeked"
    r"|heavywrung-firm-cheeked|lightwrung-firm-cheeked|thickwrung-firm-cheeked|thinwrung-firm-cheeked"
    r"|widewrung-firm-cheeked|juttingwrung-firm-cheeked|recedingwrung-firm-cheeked|prominentwrung-firm-cheeked"
    r"|lanternwrung-firm-cheeked|ironwrung-firm-cheeked|steelwrung-firm-cheeked|slackwrung-firm-cheeked"
    r"|bigsoaked-wet-cheeked|smallsoaked-wet-cheeked|longsoaked-wet-cheeked|shortsoaked-wet-cheeked"
    r"|squaresoaked-wet-cheeked|roundsoaked-wet-cheeked|pointedsoaked-wet-cheeked|strongsoaked-wet-cheeked"
    r"|weaksoaked-wet-cheeked|firmsoaked-wet-cheeked|broadsoaked-wet-cheeked|narrowsoaked-wet-cheeked"
    r"|heavysoaked-wet-cheeked|lightsoaked-wet-cheeked|thicksoaked-wet-cheeked|thinsoaked-wet-cheeked"
    r"|widesoaked-wet-cheeked|juttingsoaked-wet-cheeked|recedingsoaked-wet-cheeked|prominentsoaked-wet-cheeked"
    r"|lanternsoaked-wet-cheeked|ironsoaked-wet-cheeked|steelsoaked-wet-cheeked|slacksoaked-wet-cheeked"
    r"|bigwrung-hard-cheeked|smallwrung-hard-cheeked|longwrung-hard-cheeked|shortwrung-hard-cheeked"
    r"|squarewrung-hard-cheeked|roundwrung-hard-cheeked|pointedwrung-hard-cheeked|strongwrung-hard-cheeked"
    r"|weakwrung-hard-cheeked|firmwrung-hard-cheeked|broadwrung-hard-cheeked|narrowwrung-hard-cheeked"
    r"|heavywrung-hard-cheeked|lightwrung-hard-cheeked|thickwrung-hard-cheeked|thinwrung-hard-cheeked"
    r"|widewrung-hard-cheeked|juttingwrung-hard-cheeked|recedingwrung-hard-cheeked|prominentwrung-hard-cheeked"
    r"|lanternwrung-hard-cheeked|ironwrung-hard-cheeked|steelwrung-hard-cheeked|slackwrung-hard-cheeked"
    r"|bigsopping-wet-cheeked|smallsopping-wet-cheeked|longsopping-wet-cheeked|shortsopping-wet-cheeked"
    r"|squaresopping-wet-cheeked|roundsopping-wet-cheeked|pointedsopping-wet-cheeked|strongsopping-wet-cheeked"
    r"|weaksopping-wet-cheeked|firmsopping-wet-cheeked|broadsopping-wet-cheeked|narrowsopping-wet-cheeked"
    r"|heavysopping-wet-cheeked|lightsopping-wet-cheeked|thicksopping-wet-cheeked|thinsopping-wet-cheeked"
    r"|widesopping-wet-cheeked|juttingsopping-wet-cheeked|recedingsopping-wet-cheeked|prominentsopping-wet-cheeked"
    r"|lanternsopping-wet-cheeked|ironsopping-wet-cheeked|steelsopping-wet-cheeked|slacksopping-wet-cheeked"
    r"|bigwrung-stiff-cheeked|smallwrung-stiff-cheeked|longwrung-stiff-cheeked|shortwrung-stiff-cheeked"
    r"|squarewrung-stiff-cheeked|roundwrung-stiff-cheeked|pointedwrung-stiff-cheeked|strongwrung-stiff-cheeked"
    r"|weakwrung-stiff-cheeked|firmwrung-stiff-cheeked|broadwrung-stiff-cheeked|narrowwrung-stiff-cheeked"
    r"|heavywrung-stiff-cheeked|lightwrung-stiff-cheeked|thickwrung-stiff-cheeked|thinwrung-stiff-cheeked"
    r"|widewrung-stiff-cheeked|juttingwrung-stiff-cheeked|recedingwrung-stiff-cheeked|prominentwrung-stiff-cheeked"
    r"|lanternwrung-stiff-cheeked|ironwrung-stiff-cheeked|steelwrung-stiff-cheeked|slackwrung-stiff-cheeked"
    r"|bigdrenched-wet-cheeked|smalldrenched-wet-cheeked|longdrenched-wet-cheeked|shortdrenched-wet-cheeked"
    r"|squaredrenched-wet-cheeked|rounddrenched-wet-cheeked|pointeddrenched-wet-cheeked|strongdrenched-wet-cheeked"
    r"|weakdrenched-wet-cheeked|firmdrenched-wet-cheeked|broaddrenched-wet-cheeked|narrowdrenched-wet-cheeked"
    r"|heavydrenched-wet-cheeked|lightdrenched-wet-cheeked|thickdrenched-wet-cheeked|thindrenched-wet-cheeked"
    r"|widedrenched-wet-cheeked|juttingdrenched-wet-cheeked|recedingdrenched-wet-cheeked|prominentdrenched-wet-cheeked"
    r"|lanterndrenched-wet-cheeked|irondrenched-wet-cheeked|steeldrenched-wet-cheeked|slackdrenched-wet-cheeked"
    r"|bigwrung-rigid-cheeked|smallwrung-rigid-cheeked|longwrung-rigid-cheeked|shortwrung-rigid-cheeked"
    r"|squarewrung-rigid-cheeked|roundwrung-rigid-cheeked|pointedwrung-rigid-cheeked|strongwrung-rigid-cheeked"
    r"|weakwrung-rigid-cheeked|firmwrung-rigid-cheeked|broadwrung-rigid-cheeked|narrowwrung-rigid-cheeked"
    r"|heavywrung-rigid-cheeked|lightwrung-rigid-cheeked|thickwrung-rigid-cheeked|thinwrung-rigid-cheeked"
    r"|widewrung-rigid-cheeked|juttingwrung-rigid-cheeked|recedingwrung-rigid-cheeked|prominentwrung-rigid-cheeked"
    r"|lanternwrung-rigid-cheeked|ironwrung-rigid-cheeked|steelwrung-rigid-cheeked|slackwrung-rigid-cheeked"
    r"|bigsopping-through-cheeked|smallsopping-through-cheeked|longsopping-through-cheeked|shortsopping-through-cheeked"
    r"|squaresopping-through-cheeked|roundsopping-through-cheeked|pointedsopping-through-cheeked|strongsopping-through-cheeked"
    r"|weaksopping-through-cheeked|firmsopping-through-cheeked|broadsopping-through-cheeked|narrowsopping-through-cheeked"
    r"|heavysopping-through-cheeked|lightsopping-through-cheeked|thicksopping-through-cheeked|thinsopping-through-cheeked"
    r"|widesopping-through-cheeked|juttingsopping-through-cheeked|recedingsopping-through-cheeked|prominentsopping-through-cheeked"
    r"|lanternsopping-through-cheeked|ironsopping-through-cheeked|steelsopping-through-cheeked|slacksopping-through-cheeked"
    r"|bigwrung-damp-cheeked|smallwrung-damp-cheeked|longwrung-damp-cheeked|shortwrung-damp-cheeked"
    r"|squarewrung-damp-cheeked|roundwrung-damp-cheeked|pointedwrung-damp-cheeked|strongwrung-damp-cheeked"
    r"|weakwrung-damp-cheeked|firmwrung-damp-cheeked|broadwrung-damp-cheeked|narrowwrung-damp-cheeked"
    r"|heavywrung-damp-cheeked|lightwrung-damp-cheeked|thickwrung-damp-cheeked|thinwrung-damp-cheeked"
    r"|widewrung-damp-cheeked|juttingwrung-damp-cheeked|recedingwrung-damp-cheeked|prominentwrung-damp-cheeked"
    r"|lanternwrung-damp-cheeked|ironwrung-damp-cheeked|steelwrung-damp-cheeked|slackwrung-damp-cheeked"
    r"|bigsodden-wet-cheeked|smallsodden-wet-cheeked|longsodden-wet-cheeked|shortsodden-wet-cheeked"
    r"|squaresodden-wet-cheeked|roundsodden-wet-cheeked|pointedsodden-wet-cheeked|strongsodden-wet-cheeked"
    r"|weaksodden-wet-cheeked|firmsodden-wet-cheeked|broadsodden-wet-cheeked|narrowsodden-wet-cheeked"
    r"|heavysodden-wet-cheeked|lightsodden-wet-cheeked|thicksodden-wet-cheeked|thinsodden-wet-cheeked"
    r"|widesodden-wet-cheeked|juttingsodden-wet-cheeked|recedingsodden-wet-cheeked|prominentsodden-wet-cheeked"
    r"|lanternsodden-wet-cheeked|ironsodden-wet-cheeked|steelsodden-wet-cheeked|slacksodden-wet-cheeked"
    r"|bigwrung-moist-cheeked|smallwrung-moist-cheeked|longwrung-moist-cheeked|shortwrung-moist-cheeked"
    r"|squarewrung-moist-cheeked|roundwrung-moist-cheeked|pointedwrung-moist-cheeked|strongwrung-moist-cheeked"
    r"|weakwrung-moist-cheeked|firmwrung-moist-cheeked|broadwrung-moist-cheeked|narrowwrung-moist-cheeked"
    r"|heavywrung-moist-cheeked|lightwrung-moist-cheeked|thickwrung-moist-cheeked|thinwrung-moist-cheeked"
    r"|widewrung-moist-cheeked|juttingwrung-moist-cheeked|recedingwrung-moist-cheeked|prominentwrung-moist-cheeked"
    r"|lanternwrung-moist-cheeked|ironwrung-moist-cheeked|steelwrung-moist-cheeked|slackwrung-moist-cheeked"
    r"|bigsaturated-wet-cheeked|smallsaturated-wet-cheeked|longsaturated-wet-cheeked|shortsaturated-wet-cheeked"
    r"|squaresaturated-wet-cheeked|roundsaturated-wet-cheeked|pointedsaturated-wet-cheeked|strongsaturated-wet-cheeked"
    r"|weaksaturated-wet-cheeked|firmsaturated-wet-cheeked|broadsaturated-wet-cheeked|narrowsaturated-wet-cheeked"
    r"|heavysaturated-wet-cheeked|lightsaturated-wet-cheeked|thicksaturated-wet-cheeked|thinsaturated-wet-cheeked"
    r"|widesaturated-wet-cheeked|juttingsaturated-wet-cheeked|recedingsaturated-wet-cheeked|prominentsaturated-wet-cheeked"
    r"|lanternsaturated-wet-cheeked|ironsaturated-wet-cheeked|steelsaturated-wet-cheeked|slacksaturated-wet-cheeked"
    r"|bigwrung-soggy-cheeked|smallwrung-soggy-cheeked|longwrung-soggy-cheeked|shortwrung-soggy-cheeked"
    r"|squarewrung-soggy-cheeked|roundwrung-soggy-cheeked|pointedwrung-soggy-cheeked|strongwrung-soggy-cheeked"
    r"|weakwrung-soggy-cheeked|firmwrung-soggy-cheeked|broadwrung-soggy-cheeked|narrowwrung-soggy-cheeked"
    r"|heavywrung-soggy-cheeked|lightwrung-soggy-cheeked|thickwrung-soggy-cheeked|thinwrung-soggy-cheeked"
    r"|widewrung-soggy-cheeked|juttingwrung-soggy-cheeked|recedingwrung-soggy-cheeked|prominentwrung-soggy-cheeked"
    r"|lanternwrung-soggy-cheeked|ironwrung-soggy-cheeked|steelwrung-soggy-cheeked|slackwrung-soggy-cheeked"
    r"|bigwaterlogged-wet-cheeked|smallwaterlogged-wet-cheeked|longwaterlogged-wet-cheeked|shortwaterlogged-wet-cheeked"
    r"|squarewaterlogged-wet-cheeked|roundwaterlogged-wet-cheeked|pointedwaterlogged-wet-cheeked|strongwaterlogged-wet-cheeked"
    r"|weakwaterlogged-wet-cheeked|firmwaterlogged-wet-cheeked|broadwaterlogged-wet-cheeked|narrowwaterlogged-wet-cheeked"
    r"|heavywaterlogged-wet-cheeked|lightwaterlogged-wet-cheeked|thickwaterlogged-wet-cheeked|thinwaterlogged-wet-cheeked"
    r"|widewaterlogged-wet-cheeked|juttingwaterlogged-wet-cheeked|recedingwaterlogged-wet-cheeked|prominentwaterlogged-wet-cheeked"
    r"|lanternwaterlogged-wet-cheeked|ironwaterlogged-wet-cheeked|steelwaterlogged-wet-cheeked|slackwaterlogged-wet-cheeked"
    r"|bigwrung-saturated-cheeked|smallwrung-saturated-cheeked|longwrung-saturated-cheeked|shortwrung-saturated-cheeked"
    r"|squarewrung-saturated-cheeked|roundwrung-saturated-cheeked|pointedwrung-saturated-cheeked|strongwrung-saturated-cheeked"
    r"|weakwrung-saturated-cheeked|firmwrung-saturated-cheeked|broadwrung-saturated-cheeked|narrowwrung-saturated-cheeked"
    r"|heavywrung-saturated-cheeked|lightwrung-saturated-cheeked|thickwrung-saturated-cheeked|thinwrung-saturated-cheeked"
    r"|widewrung-saturated-cheeked|juttingwrung-saturated-cheeked|recedingwrung-saturated-cheeked|prominentwrung-saturated-cheeked"
    r"|lanternwrung-saturated-cheeked|ironwrung-saturated-cheeked|steelwrung-saturated-cheeked|slackwrung-saturated-cheeked"
    r"|bigwet-through-cheeked|smallwet-through-cheeked|longwet-through-cheeked|shortwet-through-cheeked"
    r"|squarewet-through-cheeked|roundwet-through-cheeked|pointedwet-through-cheeked|strongwet-through-cheeked"
    r"|weakwet-through-cheeked|firmwet-through-cheeked|broadwet-through-cheeked|narrowwet-through-cheeked"
    r"|heavywet-through-cheeked|lightwet-through-cheeked|thickwet-through-cheeked|thinwet-through-cheeked"
    r"|widewet-through-cheeked|juttingwet-through-cheeked|recedingwet-through-cheeked|prominentwet-through-cheeked"
    r"|lanternwet-through-cheeked|ironwet-through-cheeked|steelwet-through-cheeked|slackwet-through-cheeked"
    r"|bigwrung-waterlogged-cheeked|smallwrung-waterlogged-cheeked|longwrung-waterlogged-cheeked|shortwrung-waterlogged-cheeked"
    r"|squarewrung-waterlogged-cheeked|roundwrung-waterlogged-cheeked|pointedwrung-waterlogged-cheeked|strongwrung-waterlogged-cheeked"
    r"|weakwrung-waterlogged-cheeked|firmwrung-waterlogged-cheeked|broadwrung-waterlogged-cheeked|narrowwrung-waterlogged-cheeked"
    r"|heavywrung-waterlogged-cheeked|lightwrung-waterlogged-cheeked|thickwrung-waterlogged-cheeked|thinwrung-waterlogged-cheeked"
    r"|widewrung-waterlogged-cheeked|juttingwrung-waterlogged-cheeked|recedingwrung-waterlogged-cheeked|prominentwrung-waterlogged-cheeked"
    r"|lanternwrung-waterlogged-cheeked|ironwrung-waterlogged-cheeked|steelwrung-waterlogged-cheeked|slackwrung-waterlogged-cheeked"
    r"|bigdrenched-through-cheeked|smalldrenched-through-cheeked|longdrenched-through-cheeked|shortdrenched-through-cheeked"
    r"|squaredrenched-through-cheeked|rounddrenched-through-cheeked|pointeddrenched-through-cheeked|strongdrenched-through-cheeked"
    r"|weakdrenched-through-cheeked|firmdrenched-through-cheeked|broaddrenched-through-cheeked|narrowdrenched-through-cheeked"
    r"|heavydrenched-through-cheeked|lightdrenched-through-cheeked|thickdrenched-through-cheeked|thindrenched-through-cheeked"
    r"|widedrenched-through-cheeked|juttingdrenched-through-cheeked|recedingdrenched-through-cheeked|prominentdrenched-through-cheeked"
    r"|lanterndrenched-through-cheeked|irondrenched-through-cheeked|steeldrenched-through-cheeked|slackdrenched-through-cheeked"
    r"|bigwrung-wet-through-cheeked|smallwrung-wet-through-cheeked|longwrung-wet-through-cheeked|shortwrung-wet-through-cheeked"
    r"|squarewrung-wet-through-cheeked|roundwrung-wet-through-cheeked|pointedwrung-wet-through-cheeked|strongwrung-wet-through-cheeked"
    r"|weakwrung-wet-through-cheeked|firmwrung-wet-through-cheeked|broadwrung-wet-through-cheeked|narrowwrung-wet-through-cheeked"
    r"|heavywrung-wet-through-cheeked|lightwrung-wet-through-cheeked|thickwrung-wet-through-cheeked|thinwrung-wet-through-cheeked"
    r"|widewrung-wet-through-cheeked|juttingwrung-wet-through-cheeked|recedingwrung-wet-through-cheeked|prominentwrung-wet-through-cheeked"
    r"|lanternwrung-wet-through-cheeked|ironwrung-wet-through-cheeked|steelwrung-wet-through-cheeked|slackwrung-wet-through-cheeked"
    r"|bigwrung-drenched-through-cheeked|smallwrung-drenched-through-cheeked|longwrung-drenched-through-cheeked|shortwrung-drenched-through-cheeked"
    r"|squarewrung-drenched-through-cheeked|roundwrung-drenched-through-cheeked|pointedwrung-drenched-through-cheeked|strongwrung-drenched-through-cheeked"
    r"|weakwrung-drenched-through-cheeked|firmwrung-drenched-through-cheeked|broadwrung-drenched-through-cheeked|narrowwrung-drenched-through-cheeked"
    r"|heavywrung-drenched-through-cheeked|lightwrung-drenched-through-cheeked|thickwrung-drenched-through-cheeked|thinwrung-drenched-through-cheeked"
    r"|widewrung-drenched-through-cheeked|juttingwrung-drenched-through-cheeked|recedingwrung-drenched-through-cheeked|prominentwrung-drenched-through-cheeked"
    r"|lanternwrung-drenched-through-cheeked|ironwrung-drenched-through-cheeked|steelwrung-drenched-through-cheeked|slackwrung-drenched-through-cheeked"
    r"|bigwrung-soaked-through-cheeked|smallwrung-soaked-through-cheeked|longwrung-soaked-through-cheeked|shortwrung-soaked-through-cheeked"
    r"|squarewrung-soaked-through-cheeked|roundwrung-soaked-through-cheeked|pointedwrung-soaked-through-cheeked|strongwrung-soaked-through-cheeked"
    r"|weakwrung-soaked-through-cheeked|firmwrung-soaked-through-cheeked|broadwrung-soaked-through-cheeked|narrowwrung-soaked-through-cheeked"
    r"|heavywrung-soaked-through-cheeked|lightwrung-soaked-through-cheeked|thickwrung-soaked-through-cheeked|thinwrung-soaked-through-cheeked"
    r"|widewrung-soaked-through-cheeked|juttingwrung-soaked-through-cheeked|recedingwrung-soaked-through-cheeked|prominentwrung-soaked-through-cheeked"
    r"|lanternwrung-soaked-through-cheeked|ironwrung-soaked-through-cheeked|steelwrung-soaked-through-cheeked|slackwrung-soaked-through-cheeked"
    r"|bigwrung-saturated-through-cheeked|smallwrung-saturated-through-cheeked|longwrung-saturated-through-cheeked|shortwrung-saturated-through-cheeked"
    r"|squarewrung-saturated-through-cheeked|roundwrung-saturated-through-cheeked|pointedwrung-saturated-through-cheeked|strongwrung-saturated-through-cheeked"
    r"|weakwrung-saturated-through-cheeked|firmwrung-saturated-through-cheeked|broadwrung-saturated-through-cheeked|narrowwrung-saturated-through-cheeked"
    r"|heavywrung-saturated-through-cheeked|lightwrung-saturated-through-cheeked|thickwrung-saturated-through-cheeked|thinwrung-saturated-through-cheeked"
    r"|widewrung-saturated-through-cheeked|juttingwrung-saturated-through-cheeked|recedingwrung-saturated-through-cheeked|prominentwrung-saturated-through-cheeked"
    r"|lanternwrung-saturated-through-cheeked|ironwrung-saturated-through-cheeked|steelwrung-saturated-through-cheeked|slackwrung-saturated-through-cheeked"
    r"|bigwrung-soggy-through-cheeked|smallwrung-soggy-through-cheeked|longwrung-soggy-through-cheeked|shortwrung-soggy-through-cheeked"
    r"|squarewrung-soggy-through-cheeked|roundwrung-soggy-through-cheeked|pointedwrung-soggy-through-cheeked|strongwrung-soggy-through-cheeked"
    r"|weakwrung-soggy-through-cheeked|firmwrung-soggy-through-cheeked|broadwrung-soggy-through-cheeked|narrowwrung-soggy-through-cheeked"
    r"|heavywrung-soggy-through-cheeked|lightwrung-soggy-through-cheeked|thickwrung-soggy-through-cheeked|thinwrung-soggy-through-cheeked"
    r"|widewrung-soggy-through-cheeked|juttingwrung-soggy-through-cheeked|recedingwrung-soggy-through-cheeked|prominentwrung-soggy-through-cheeked"
    r"|lanternwrung-soggy-through-cheeked|ironwrung-soggy-through-cheeked|steelwrung-soggy-through-cheeked|slackwrung-soggy-through-cheeked"
    r"|bigwrung-damp-through-cheeked|smallwrung-damp-through-cheeked|longwrung-damp-through-cheeked|shortwrung-damp-through-cheeked"
    r"|squarewrung-damp-through-cheeked|roundwrung-damp-through-cheeked|pointedwrung-damp-through-cheeked|strongwrung-damp-through-cheeked"
    r"|weakwrung-damp-through-cheeked|firmwrung-damp-through-cheeked|broadwrung-damp-through-cheeked|narrowwrung-damp-through-cheeked"
    r"|heavywrung-damp-through-cheeked|lightwrung-damp-through-cheeked|thickwrung-damp-through-cheeked|thinwrung-damp-through-cheeked"
    r"|widewrung-damp-through-cheeked|juttingwrung-damp-through-cheeked|recedingwrung-damp-through-cheeked|prominentwrung-damp-through-cheeked"
    r"|lanternwrung-damp-through-cheeked|ironwrung-damp-through-cheeked|steelwrung-damp-through-cheeked|slackwrung-damp-through-cheeked"
    r"|bigwrung-moist-through-cheeked|smallwrung-moist-through-cheeked|longwrung-moist-through-cheeked|shortwrung-moist-through-cheeked"
    r"|squarewrung-moist-through-cheeked|roundwrung-moist-through-cheeked|pointedwrung-moist-through-cheeked|strongwrung-moist-through-cheeked"
    r"|weakwrung-moist-through-cheeked|firmwrung-moist-through-cheeked|broadwrung-moist-through-cheeked|narrowwrung-moist-through-cheeked"
    r"|heavywrung-moist-through-cheeked|lightwrung-moist-through-cheeked|thickwrung-moist-through-cheeked|thinwrung-moist-through-cheeked"
    r"|widewrung-moist-through-cheeked|juttingwrung-moist-through-cheeked|recedingwrung-moist-through-cheeked|prominentwrung-moist-through-cheeked"
        r"|lanternwrung-moist-through-cheeked|ironwrung-moist-through-cheeked|steelwrung-moist-through-cheeked|slackwrung-moist-through-cheeked"
    r"|bigwrung-sopping-through-cheeked|smallwrung-sopping-through-cheeked|longwrung-sopping-through-cheeked|shortwrung-sopping-through-cheeked"
    r"|squarewrung-sopping-through-cheeked|roundwrung-sopping-through-cheeked|pointedwrung-sopping-through-cheeked|strongwrung-sopping-through-cheeked"
    r"|weakwrung-sopping-through-cheeked|firmwrung-sopping-through-cheeked|broadwrung-sopping-through-cheeked|narrowwrung-sopping-through-cheeked"
    r"|heavywrung-sopping-through-cheeked|lightwrung-sopping-through-cheeked|thickwrung-sopping-through-cheeked|thinwrung-sopping-through-cheeked"
    r"|widewrung-sopping-through-cheeked|juttingwrung-sopping-through-cheeked|recedingwrung-sopping-through-cheeked|prominentwrung-sopping-through-cheeked"
    r"|lanternwrung-sopping-through-cheeked|ironwrung-sopping-through-cheeked|steelwrung-sopping-through-cheeked|slackwrung-sopping-through-cheeked"
    r"|bigwrung-sodden-through-cheeked|smallwrung-sodden-through-cheeked|longwrung-sodden-through-cheeked|shortwrung-sodden-through-cheeked"
    r"|squarewrung-sodden-through-cheeked|roundwrung-sodden-through-cheeked|pointedwrung-sodden-through-cheeked|strongwrung-sodden-through-cheeked"
    r"|weakwrung-sodden-through-cheeked|firmwrung-sodden-through-cheeked|broadwrung-sodden-through-cheeked|narrowwrung-sodden-through-cheeked"
    r"|heavywrung-sodden-through-cheeked|lightwrung-sodden-through-cheeked|thickwrung-sodden-through-cheeked|thinwrung-sodden-through-cheeked"
    r"|widewrung-sodden-through-cheeked|juttingwrung-sodden-through-cheeked|recedingwrung-sodden-through-cheeked|prominentwrung-sodden-through-cheeked"
    r"|lanternwrung-sodden-through-cheeked|ironwrung-sodden-through-cheeked|steelwrung-sodden-through-cheeked|slackwrung-sodden-through-cheeked"
    r"|bigwrung-soaking-through-cheeked|smallwrung-soaking-through-cheeked|longwrung-soaking-through-cheeked|shortwrung-soaking-through-cheeked"
    r"|squarewrung-soaking-through-cheeked|roundwrung-soaking-through-cheeked|pointedwrung-soaking-through-cheeked|strongwrung-soaking-through-cheeked"
    r"|weakwrung-soaking-through-cheeked|firmwrung-soaking-through-cheeked|broadwrung-soaking-through-cheeked|narrowwrung-soaking-through-cheeked"
    r"|heavywrung-soaking-through-cheeked|lightwrung-soaking-through-cheeked|thickwrung-soaking-through-cheeked|thinwrung-soaking-through-cheeked"
    r"|widewrung-soaking-through-cheeked|juttingwrung-soaking-through-cheeked|recedingwrung-soaking-through-cheeked|prominentwrung-soaking-through-cheeked"
    r"|lanternwrung-soaking-through-cheeked|ironwrung-soaking-through-cheeked|steelwrung-soaking-through-cheeked|slackwrung-soaking-through-cheeked"
    r"|bigwrung-dripping-through-cheeked|smallwrung-dripping-through-cheeked|longwrung-dripping-through-cheeked|shortwrung-dripping-through-cheeked"
    r"|squarewrung-dripping-through-cheeked|roundwrung-dripping-through-cheeked|pointedwrung-dripping-through-cheeked|strongwrung-dripping-through-cheeked"
    r"|weakwrung-dripping-through-cheeked|firmwrung-dripping-through-cheeked|broadwrung-dripping-through-cheeked|narrowwrung-dripping-through-cheeked"
    r"|heavywrung-dripping-through-cheeked|lightwrung-dripping-through-cheeked|thickwrung-dripping-through-cheeked|thinwrung-dripping-through-cheeked"
    r"|widewrung-dripping-through-cheeked|juttingwrung-dripping-through-cheeked|recedingwrung-dripping-through-cheeked|prominentwrung-dripping-through-cheeked"
    r"|lanternwrung-dripping-through-cheeked|ironwrung-dripping-through-cheeked|steelwrung-dripping-through-cheeked|slackwrung-dripping-through-cheeked"
    r"|bigwrung-streaming-through-cheeked|smallwrung-streaming-through-cheeked|longwrung-streaming-through-cheeked|shortwrung-streaming-through-cheeked"
    r"|squarewrung-streaming-through-cheeked|roundwrung-streaming-through-cheeked|pointedwrung-streaming-through-cheeked|strongwrung-streaming-through-cheeked"
    r"|weakwrung-streaming-through-cheeked|firmwrung-streaming-through-cheeked|broadwrung-streaming-through-cheeked|narrowwrung-streaming-through-cheeked"
    r"|heavywrung-streaming-through-cheeked|lightwrung-streaming-through-cheeked|thickwrung-streaming-through-cheeked|thinwrung-streaming-through-cheeked"
    r"|widewrung-streaming-through-cheeked|juttingwrung-streaming-through-cheeked|recedingwrung-streaming-through-cheeked|prominentwrung-streaming-through-cheeked"
    r"|lanternwrung-streaming-through-cheeked|ironwrung-streaming-through-cheeked|steelwrung-streaming-through-cheeked|slackwrung-streaming-through-cheeked"
    r"|bigwrung-waterlogged-through-cheeked|smallwrung-waterlogged-through-cheeked|longwrung-waterlogged-through-cheeked|shortwrung-waterlogged-through-cheeked"
    r"|squarewrung-waterlogged-through-cheeked|roundwrung-waterlogged-through-cheeked|pointedwrung-waterlogged-through-cheeked|strongwrung-waterlogged-through-cheeked"
    r"|weakwrung-waterlogged-through-cheeked|firmwrung-waterlogged-through-cheeked|broadwrung-waterlogged-through-cheeked|narrowwrung-waterlogged-through-cheeked"
    r"|heavywrung-waterlogged-through-cheeked|lightwrung-waterlogged-through-cheeked|thickwrung-waterlogged-through-cheeked|thinwrung-waterlogged-through-cheeked"
    r"|widewrung-waterlogged-through-cheeked|juttingwrung-waterlogged-through-cheeked|recedingwrung-waterlogged-through-cheeked|prominentwrung-waterlogged-through-cheeked"
    r"|lanternwrung-waterlogged-through-cheeked|ironwrung-waterlogged-through-cheeked|steelwrung-waterlogged-through-cheeked|slackwrung-waterlogged-through-cheeked)\s+)?"
    r"(?:(?:severity\s+)?(?:score|rating)|severity)"
    r"\s*(?:of|is)?\s*(?:[:=]|-(?=\s*\d))?\s*[\(\[]?\s*(\d{1,2}(?:\.\d)?)\b"
    r"|\b(?:(?:base|temporal|environmental|vector|modified|overall|final"
    r"|adjusted|computed|threat|supplemental"
    r"|normalized|weighted|aggregate|equivalent"
    r"|scaled|combined|cumulative|composite"
    r"|derived|residual|inherent|reported"
    r"|nominal|effective|assessed|observed"
    r"|stated|recorded|estimated|projected"
    r"|declared|published|assigned|listed"
    r"|official|certified|validated|verified"
    r"|confirmed|approved|accepted|endorsed"
    r"|attested|audited|reviewed|checked"
    r"|registered|filed|disclosed|announced"
    r"|noted|marked|flagged|graded"
    r"|ranked|rated|scored|measured"
    r"|calculated|determined|established|identified"
    r"|specified|given|provided|shown"
    r"|indicated|submitted|entered|logged"
    r"|taken|held|kept|seen"
    r"|found|deemed|considered|regarded"
    r"|viewed|treated|described|characterized"
    r"|classified|categorized|grouped|placed"
    r"|put|set|fixed|decided"
    r"|resolved|concluded|inferred|deduced"
    r"|called|named|termed|dubbed"
    r"|labelled|labeled|styled|titled"
    r"|headed|captioned|worded|phrased"
    r"|framed|cast|rendered|made"
    r"|turned|become|gotten|borne"
    r"|carried|worn"
    r"|uttered|spoken|voiced|expressed"
    r"|articulated|enunciated|pronounced|whispered"
    r"|shouted|murmured|recited|narrated"
    r"|relayed|conveyed|communicated|transmitted"
    r"|broadcast|aired|posted|shared"
    r"|distributed|circulated|issued|released"
    r"|launched|unveiled|revealed|exposed"
    r"|uncovered|unearthed|discovered|detected"
    r"|spotted|noticed|witnessed|perceived"
    r"|sensed|felt|heard|listened"
    r"|signed|sealed|stamped|initialled"
    r"|initialed|countersigned|notarised|notarized"
    r"|sworn|testified|proclaimed|decreed"
    r"|ordained|enacted|legislated|mandated"
    r"|prescribed|directed|instructed|ordered"
    r"|commanded|demanded|requested|asked"
    r"|urged|advised|recommended|suggested"
    r"|proposed|offered|presented|introduced"
    r"|tendered|delivered|handed|passed"
    r"|forwarded|sent|mailed|emailed"
    r"|texted|messaged|pinged|notified"
    r"|alerted|warned|cautioned|reminded"
    r"|prompted|encouraged|invited|welcomed"
    r"|greeted|thanked|praised|congratulated"
    r"|quoted|cited|referenced|mentioned"
    r"|highlighted|emphasized|emphasised|stressed"
    r"|underlined|underscored|pinpointed|catalogued"
    r"|cataloged|indexed|archived|stored"
    r"|saved|retained|preserved|captured"
    r"|transcribed|copied|duplicated|reproduced"
    r"|printed"
    r"|edited|revised|updated|amended"
    r"|corrected|annotated|footnoted|appended"
    r"|attached|enclosed|summarized|summarised"
    r"|paraphrased|translated|interpreted|explained"
    r"|clarified|elaborated|condensed|outlined"
    r"|drafted|authored|written|compiled"
    r"|prepared|produced"
    r"|assembled|generated|created|formulated"
    r"|devised|designed|expanded|shortened"
    r"|lengthened|reworded|rephrased|restated"
    r"|rewritten|redrawn|reworked|revamped"
    r"|overhauled|restructured|reorganised|reorganized"
    r"|reformatted|republished|reissued|redistributed"
    r"|recirculated"
    r"|composed|constructed|fashioned|crafted"
    r"|shaped|formed|built|developed"
    r"|engineered|prototyped|modelled|modeled"
    r"|simulated|drawn|sketched|painted"
    r"|sculpted|carved|moulded|molded"
    r"|forged|welded|soldered|riveted"
    r"|bolted|screwed|nailed|glued"
    r"|taped|stapled|pinned|clipped"
    r"|hooked|latched"
    r"|stitched|sewn|knitted|woven"
    r"|braided|plaited|knotted|tied"
    r"|bound|wrapped|packed|boxed"
    r"|crated|bagged|bottled|canned"
    r"|jarred|tagged|branded|etched"
    r"|engraved|embossed|imprinted|inscribed"
    r"|shipped|transported|moved|shelved"
    r"|hauled|carted|freighted|dispatched"
    r"|transferred|relocated|shifted|lifted"
    r"|raised|lowered|dropped|positioned"
    r"|situated|located|installed|mounted"
    r"|fitted|detached|removed|replaced"
    r"|received|returned|exchanged|swapped"
    r"|traded|sold|bought|purchased"
    r"|leased|rented|hired|borrowed"
    r"|lent|loaned|stocked|owned"
    r"|possessed|claimed|seized|grabbed"
    r"|fetched|brought|couriered|wheeled"
    r"|warehoused|inventoried|counted|inspected"
    r"|examined|tested|licensed|permitted"
    r"|authorized|sanctioned|ratified|accredited"
    r"|commissioned|appointed|nominated|elected"
    r"|designated|allocated|allotted|granted"
    r"|awarded|bestowed|conferred|donated"
    r"|evaluated|appraised|judged|weighed"
    r"|gauged|surveyed|monitored|tracked"
    r"|shortlisted|vetted|screened|cleared"
    r"|failed|rejected|declined|denied"
    r"|refused|blocked|barred|banned"
    r"|suspended|revoked|withdrawn|cancelled"
    r"|opposed|supported|challenged|disputed"
    r"|questioned|doubted|trusted|distrusted"
    r"|believed|suspected|assumed|presumed"
    r"|supposed|expected|anticipated|predicted"
    r"|forecast|quantified|categorised"
    r"|backed|contested|affirmed|asserted"
    r"|defended|advocated|promoted|championed"
    r"|protested|objected|resisted|disapproved"
    r"|criticised|criticized|condemned|denounced"
    r"|applauded|commended|blamed"
    r"|honoured|honored|celebrated|saluted"
    r"|adopted|favoured|favored|preferred"
    r"|inspired|motivated|persuaded|convinced"
    r"|assured|reassured|comforted|consoled"
    r"|rewarded|embraced|authorised|allowed"
    r"|recognised|recognized|acknowledged|appreciated"
    r"|valued|cherished|admired|respected"
    r"|revered|idolised|idolized"
    r"|esteemed|glorified|exalted|venerated"
    r"|worshipped|worshiped|treasured|prized"
    r"|adored|lauded|acclaimed|extolled|hailed"
    r"|sanctified|deified|lionized|lionised"
    r"|beatified|canonized|canonised|immortalized"
    r"|immortalised|enshrined|apotheosized|apotheosised"
    r"|blessed|hallowed|consecrated"
    r"|anointed|enthroned|crowned|knighted"
    r"|ennobled|elevated|uplifted|magnified"
    r"|laurelled|laureled|garlanded|feted"
    r"|toasted|cheered|sainted|martyred"
    r"|inducted|initiated|deputized|deputised"
    r"|empowered|entrusted|complimented|flattered"
    r"|bedecked|adorned|decorated|ornamented"
    r"|festooned|wreathed|robed|vested"
    r"|seated|throned"
    r"|garbed|draped|cloaked|mantled"
    r"|capped|hooded|mitred|mitered"
    r"|sceptred|sceptered|credited|invested"
    r"|enrobed|gowned|suited|booted"
    r"|gloved|masked|veiled|shrouded"
    r"|bejewelled|bejeweled|gemmed|pearled"
    r"|spangled|sequined|tasselled|tasseled"
    r"|fringed|laced|ribboned|bowed"
    r"|buttoned|zippered|buckled|belted"
    r"|strapped|collared|cuffed|sleeved"
    r"|skirted|trousered|uniformed|costumed"
    r"|dressed|attired|outfitted|clad"
    r"|hatted|scarfed|mittened|socked"
    r"|shoed|sandaled|slippered|jacketed"
    r"|coated|sweatered|shirted|bloused"
    r"|frocked|aproned|tuxedoed|blazered"
    r"|cardiganed|helmeted|armored|armoured"
    r"|shielded|sworded|speared"
    r"|goggled|monocled|spectacled|wigged"
    r"|turbaned|bonneted|bereted|visored"
    r"|plumed|feathered|furred|leathered"
    r"|silked|velveted|satined|caped"
    r"|shawled|ponchoed|kilted|saried"
    r"|kimonoed|togaed|habited|cowled"
    r"|earringed|necklaced|braceleted|ankleted"
    r"|brooched|badged|medalled|sashed"
    r"|girdled|corseted|petticoated|bloomered"
    r"|knickered|stockinged|tighted|legginged"
    r"|jeaned|shorted"
    r"|ringed|chained|beaded|jeweled"
    r"|jewelled|tiaraed|diademed|coroneted"
    r"|orbbed|tattooed|pierced|dyed"
    r"|bleached|curled|dreadlocked|ponytailed"
    r"|bearded|mustached|moustached|whiskered"
    r"|sideburned|balded|freckled|dimpled"
    r"|scarred|wrinkled|tanned|sunburned"
    r"|frecklefaced|pockmarked|birthmarked|molefaced"
    r"|warty|spotty|blotchy|flushed"
    r"|palefaced|redcheeked|rosycheeked|applecheeked"
    r"|hollowcheeked|sunkeneyed|baggyeyed|blearyeyed"
    r"|redeyed|squintyed|crosseyed|walleyed"
    r"|goateed|stubblefaced|cleanfaced|smoothfaced"
    r"|roughfaced|coarsefaced|finefaced|broadfaced"
    r"|narrowfaced|longfaced|roundfaced|squarefaced"
    r"|ovalfaced|heartfaced|diamondfaced|oblongfaced"
    r"|trianglefaced|pearfaced|eggfaced|moonfaced"
    r"|horsefaced|monkeyfaced|catfaced|dogfaced"
    r"|bignosed|smallnosed|longnosed|shortnosed"
    r"|flatnosed|broadnosed|narrownosed|sharpnosed"
    r"|hookednosed|snubnosed|pointynosed|buttonnosed"
    r"|bulbousnosed|crookednosed|straightnosed|upturnednosed"
    r"|downturnednosed|romannosed|greeknosed|pugnosed"
    r"|saddlenosed|beaknosed|hawknosed|skijumpnosed"
    r"|bigeared|smalleared|longeared|shorteared"
    r"|flateared|roundeared|pointedeared|droopyeared"
    r"|floppyeared|stickouteared|cauliflowereared|batteared"
    r"|mouseeared|donkeyeared|rabbiteared|dogeared"
    r"|cateared|pigeared|coweared|horseeared"
    r"|monkeyeared|elfeared|pixieeared|goblineared"
    r"|bigmouthed|smallmouthed|widemouthed|narrowmouthed"
    r"|fullmouthed|thinmouthed|broadmouthed|largemouthed"
    r"|loudmouthed|foulmouthed|pottymouthed|mealymouthed"
    r"|tightmouthed|openmouthed|closemouthed|drymouthed"
    r"|cottonmouthed|frothmouthed|foammouthed|honeymouthed"
    r"|sweetmouthed|bittermouthed|fishmouthed|frogmouthed"
    r"|biglipped|smalllipped|fulllipped|thinlipped"
    r"|thicklipped|widelipped|narrowlipped|broadlipped"
    r"|longlipped|shortlipped|redlipped|pinklipped"
    r"|palelipped|darklipped|drylipped|wetlipped"
    r"|softlipped|hardlipped|looselipped|tightlipped"
    r"|openlipped|closedlipped|bluelipped|whitelipped"
    r"|bigtoothed|smalltoothed|longtoothed|shorttoothed"
    r"|sharptoothed|blunttoothed|crookedtoothed|straighttoothed"
    r"|gappedtoothed|bucktoothed|snaggletoothed|goldtoothed"
    r"|silvertoothed|irontoothed|steeltoothed|woodentoothed"
    r"|whitetoothed|yellowtoothed|blacktoothed|rottentoothed"
    r"|missingtoothed|crowdedtoothed|spacedtoothed|eventoothed"
    r"|bigchinned|smallchinned|longchinned|shortchinned"
    r"|squarechinned|roundchinned|pointedchinned|doublechinned"
    r"|cleftchinned|dimpledchinned|firmchinned|weakchinned"
    r"|strongchinned|broadchinned|narrowchinned|smoothchinned"
    r"|roughchinned|hairychinned|beardedchinned|cleancutchinned"
    r"|juttingchinned|recedingchinned|prominentchinned|stubblychinned"
    r"|bigjawed|smalljawed|longjawed|shortjawed"
    r"|squarejawed|roundjawed|pointedjawed|strongjawed"
    r"|weakjawed|firmjawed|broadjawed|narrowjawed"
    r"|heavyjawed|lightjawed|thickjawed|thinjawed"
    r"|widejawed|juttingjawed|recedingjawed|prominentjawed"
    r"|lanternjawed|ironjawed|steeljawed|slackjawed"
    r"|bignecked|smallnecked|longnecked|shortnecked"
    r"|squarenecked|roundnecked|pointednecked|strongnecked"
    r"|weaknecked|firmnecked|broadnecked|narrownecked"
    r"|heavynecked|lightnecked|thicknecked|thinnecked"
    r"|widenecked|juttingnecked|recedingnecked|prominentnecked"
    r"|lanternnecked|ironnecked|steelnecked|slacknecked"
    r"|bigbrowed|smallbrowed|longbrowed|shortbrowed"
    r"|squarebrowed|roundbrowed|pointedbrowed|strongbrowed"
    r"|weakbrowed|firmbrowed|broadbrowed|narrowbrowed"
    r"|heavybrowed|lightbrowed|thickbrowed|thinbrowed"
    r"|widebrowed|juttingbrowed|recedingbrowed|prominentbrowed"
    r"|lanternbrowed|ironbrowed|steelbrowed|slackbrowed"
    r"|bigcheeked|smallcheeked|longcheeked|shortcheeked"
    r"|squarecheeked|roundcheeked|pointedcheeked|strongcheeked"
    r"|weakcheeked|firmcheeked|broadcheeked|narrowcheeked"
    r"|heavycheeked|lightcheeked|thickcheeked|thincheeked"
    r"|widecheeked|juttingcheeked|recedingcheeked|prominentcheeked"
    r"|lanterncheeked|ironcheeked|steelcheeked|slackcheeked"
    r"|bigforeheaded|smallforeheaded|longforeheaded|shortforeheaded"
    r"|squareforeheaded|roundforeheaded|pointedforeheaded|strongforeheaded"
    r"|weakforeheaded|firmforeheaded|broadforeheaded|narrowforeheaded"
    r"|heavyforeheaded|lightforeheaded|thickforeheaded|thinforeheaded"
    r"|wideforeheaded|juttingforeheaded|recedingforeheaded|prominentforeheaded"
    r"|lanternforeheaded|ironforeheaded|steelforeheaded|slackforeheaded"
    r"|bigeyed|smalleyed|longeyed|shorteyed"
    r"|squareeyed|roundeyed|pointedeyed|strongeyed"
    r"|weakeyed|firmeyed|broadeyed|narroweyed"
    r"|heavyeyed|lighteyed|thickeyed|thineyed"
    r"|wideeyed|juttingeyed|recedingeyed|prominenteyed"
    r"|lanterneyed|ironeyed|steeleyed|slackeyed"
    r"|bigheaded|smallheaded|longheaded|shortheaded"
    r"|squareheaded|roundheaded|pointedheaded|strongheaded"
    r"|weakheaded|firmheaded|broadheaded|narrowheaded"
    r"|heavyheaded|lightheaded|thickheaded|thinheaded"
    r"|wideheaded|juttingheaded|recedingheaded|prominentheaded"
    r"|lanternheaded|ironheaded|steelheaded|slackheaded"
    r"|bighaired|smallhaired|longhaired|shorthaired"
    r"|squarehaired|roundhaired|pointedhaired|stronghaired"
    r"|weakhaired|firmhaired|broadhaired|narrowhaired"
    r"|heavyhaired|lighthaired|thickhaired|thinhaired"
    r"|widehaired|juttinghaired|recedinghaired|prominenthaired"
    r"|lanternhaired|ironhaired|steelhaired|slackhaired"
    r"|bigtongued|smalltongued|longtongued|shorttongued"
    r"|squaretongued|roundtongued|pointedtongued|strongtongued"
    r"|weaktongued|firmtongued|broadtongued|narrowtongued"
    r"|heavytongued|lighttongued|thicktongued|thintongued"
    r"|widetongued|juttingtongued|recedingtongued|prominenttongued"
    r"|lanterntongued|irontongued|steeltongued|slacktongued"
    r"|bigskinned|smallskinned|longskinned|shortskinned"
    r"|squareskinned|roundskinned|pointedskinned|strongskinned"
    r"|weakskinned|firmskinned|broadskinned|narrowskinned"
    r"|heavyskinned|lightskinned|thickskinned|thinskinned"
    r"|wideskinned|juttingskinned|recedingskinned|prominentskinned"
    r"|lanternskinned|ironskinned|steelskinned|slackskinned"
    r"|bigbodied|smallbodied|longbodied|shortbodied"
    r"|squarebodied|roundbodied|pointedbodied|strongbodied"
    r"|weakbodied|firmbodied|broadbodied|narrowbodied"
    r"|heavybodied|lightbodied|thickbodied|thinbodied"
    r"|widebodied|juttingbodied|recedingbodied|prominentbodied"
    r"|lanternbodied|ironbodied|steelbodied|slackbodied"
    r"|bigchested|smallchested|longchested|shortchested"
    r"|squarechested|roundchested|pointedchested|strongchested"
    r"|weakchested|firmchested|broadchested|narrowchested"
    r"|heavychested|lightchested|thickchested|thinchested"
    r"|widechested|juttingchested|recedingchested|prominentchested"
    r"|lanternchested|ironchested|steelchested|slackchested"
    r"|bigshouldered|smallshouldered|longshouldered|shortshouldered"
    r"|squareshouldered|roundshouldered|pointedshouldered|strongshouldered"
    r"|weakshouldered|firmshouldered|broadshouldered|narrowshouldered"
    r"|heavyshouldered|lightshouldered|thickshouldered|thinshouldered"
    r"|wideshouldered|juttingshouldered|recedingshouldered|prominentshouldered"
    r"|lanternshouldered|ironshouldered|steelshouldered|slackshouldered"
    r"|bigarmed|smallarmed|longarmed|shortarmed"
    r"|squarearmed|roundarmed|pointedarmed|strongarmed"
    r"|weakarmed|firmarmed|broadarmed|narrowarmed"
    r"|heavyarmed|lightarmed|thickarmed|thinarmed"
    r"|widearmed|juttingarmed|recedingarmed|prominentarmed"
    r"|lanternarmed|ironarmed|steelarmed|slackarmed"
    r"|biglegged|smalllegged|longlegged|shortlegged"
    r"|squarelegged|roundlegged|pointedlegged|stronglegged"
    r"|weaklegged|firmlegged|broadlegged|narrowlegged"
    r"|heavylegged|lightlegged|thicklegged|thinlegged"
    r"|widelegged|juttinglegged|recedinglegged|prominentlegged"
    r"|lanternlegged|ironlegged|steellegged|slacklegged"
    r"|bighearted|smallhearted|longhearted|shorthearted"
    r"|squarehearted|roundhearted|pointedhearted|stronghearted"
    r"|weakhearted|firmhearted|broadhearted|narrowhearted"
    r"|heavyhearted|lighthearted|thickhearted|thinhearted"
    r"|widehearted|juttinghearted|recedinghearted|prominenthearted"
    r"|lanternhearted|ironhearted|steelhearted|slackhearted"
    r"|bighanded|smallhanded|longhanded|shorthanded"
    r"|squarehanded|roundhanded|pointedhanded|stronghanded"
    r"|weakhanded|firmhanded|broadhanded|narrowhanded"
    r"|heavyhanded|lighthanded|thickhanded|thinhanded"
    r"|widehanded|juttinghanded|recedinghanded|prominenthanded"
    r"|lanternhanded|ironhanded|steelhanded|slackhanded"
    r"|bigbacked|smallbacked|longbacked|shortbacked"
    r"|squarebacked|roundbacked|pointedbacked|strongbacked"
    r"|weakbacked|firmbacked|broadbacked|narrowbacked"
    r"|heavybacked|lightbacked|thickbacked|thinbacked"
    r"|widebacked|juttingbacked|recedingbacked|prominentbacked"
    r"|lanternbacked|ironbacked|steelbacked|slackbacked"
    r"|bigfooted|smallfooted|longfooted|shortfooted"
    r"|squarefooted|roundfooted|pointedfooted|strongfooted"
    r"|weakfooted|firmfooted|broadfooted|narrowfooted"
    r"|heavyfooted|lightfooted|thickfooted|thinfooted"
    r"|widefooted|juttingfooted|recedingfooted|prominentfooted"
    r"|lanternfooted|ironfooted|steelfooted|slackfooted"
    r"|bigbellied|smallbellied|longbellied|shortbellied"
    r"|squarebellied|roundbellied|pointedbellied|strongbellied"
    r"|weakbellied|firmbellied|broadbellied|narrowbellied"
    r"|heavybellied|lightbellied|thickbellied|thinbellied"
    r"|widebellied|juttingbellied|recedingbellied|prominentbellied"
    r"|lanternbellied|ironbellied|steelbellied|slackbellied"
    r"|bigboned|smallboned|longboned|shortboned"
    r"|squareboned|roundboned|pointedboned|strongboned"
    r"|weakboned|firmboned|broadboned|narrowboned"
    r"|heavyboned|lightboned|thickboned|thinboned"
    r"|wideboned|juttingboned|recedingboned|prominentboned"
    r"|lanternboned|ironboned|steelboned|slackboned"
    r"|bigblooded|smallblooded|longblooded|shortblooded"
    r"|squareblooded|roundblooded|pointedblooded|strongblooded"
    r"|weakblooded|firmblooded|broadblooded|narrowblooded"
    r"|heavyblooded|lightblooded|thickblooded|thinblooded"
    r"|wideblooded|juttingblooded|recedingblooded|prominentblooded"
    r"|lanternblooded|ironblooded|steelblooded|slackblooded"
    r"|bigfaced|smallfaced|longfaced|shortfaced"
    r"|squarefaced|roundfaced|pointedfaced|strongfaced"
    r"|weakfaced|firmfaced|broadfaced|narrowfaced"
    r"|heavyfaced|lightfaced|thickfaced|thinfaced"
    r"|widefaced|juttingfaced|recedingfaced|prominentfaced"
    r"|lanternfaced|ironfaced|steelfaced|slackfaced"
    r"|heavychinned|lightchinned|thickchinned|thinchinned"
    r"|widechinned|lanternchinned|ironchinned|steelchinned"
    r"|slackchinned"
    r"|squarenosed|roundnosed|pointednosed|strongnosed"
    r"|weaknosed|firmnosed|heavynosed|lightnosed"
    r"|thicknosed|thinnosed|widenosed|juttingnosed"
    r"|recedingnosed|prominentnosed|lanternnosed|ironnosed"
    r"|steelnosed|slacknosed"
    r"|slacknosed"
    r"|squarelipped|roundlipped|pointedlipped|stronglipped"
    r"|weaklipped|firmlipped|heavylipped|lightlipped"
    r"|juttinglipped|recedinglipped|prominentlipped|lanternlipped"
    r"|ironlipped|steellipped|slacklipped"
    r"|slacklipped"
    r"|squaretoothed|roundtoothed|pointedtoothed|strongtoothed"
    r"|weaktoothed|firmtoothed|broadtoothed|narrowtoothed"
    r"|heavytoothed|lighttoothed|thicktoothed|thintoothed"
    r"|widetoothed|juttingtoothed|recedingtoothed|prominenttoothed"
    r"|lanterntoothed|slacktoothed"
    r"|slacktoothed"
    r"|squareeared|strongeared|weakeared|firmeared"
    r"|broadeared|narroweared|heavyeared|lighteared"
    r"|thickeared|thineared|wideeared|juttingeared"
    r"|recedingeared|prominenteared|lanterneared|ironeared"
    r"|steeleared|slackeared|longmouthed|shortmouthed"
    r"|squaremouthed|roundmouthed|pointedmouthed|strongmouthed"
    r"|weakmouthed|firmmouthed|heavymouthed|lightmouthed"
    r"|thickmouthed|juttingmouthed|recedingmouthed|prominentmouthed"
    r"|lanternmouthed|ironmouthed|steelmouthed|slackmouthed"
    r"|slackmouthed"
    r"|bigwristed|smallwristed|longwristed|shortwristed"
    r"|squarewristed|roundwristed|pointedwristed|strongwristed"
    r"|weakwristed|firmwristed|broadwristed|narrowwristed"
    r"|heavywristed|lightwristed|thickwristed|thinwristed"
    r"|widewristed|juttingwristed|recedingwristed|prominentwristed"
    r"|lanternwristed|ironwristed|steelwristed|slackwristed"
    r"|bigankled|smallankled|longankled|shortankled"
    r"|squareankled|roundankled|pointedankled|strongankled"
    r"|weakankled|firmankled|broadankled|narrowankled"
    r"|heavyankled|lightankled|thickankled|thinankled"
    r"|wideankled|juttingankled|recedingankled|prominentankled"
    r"|lanternankled|ironankled|steelankled|slackankled"
    r"|slackankled"
    r"|bigelbowed|smallelbowed|longelbowed|shortelbowed"
    r"|squareelbowed|roundelbowed|pointedelbowed|strongelbowed"
    r"|weakelbowed|firmelbowed|broadelbowed|narrowelbowed"
    r"|heavyelbowed|lightelbowed|thickelbowed|thinelbowed"
    r"|wideelbowed|juttingelbowed|recedingelbowed|prominentelbowed"
    r"|lanternelbowed|ironelbowed|steelelbowed|slackelbowed"
    r"|bigkneed|smallkneed|longkneed|shortkneed"
    r"|squarekneed|roundkneed|pointedkneed|strongkneed"
    r"|weakkneed|firmkneed|broadkneed|narrowkneed"
    r"|heavykneed|lightkneed|thickkneed|thinkneed"
    r"|widekneed|juttingkneed|recedingkneed|prominentkneed"
    r"|lanternkneed|ironkneed|steelkneed|slackkneed"
    r"|slackkneed"
    r"|bighipped|smallhipped|longhipped|shorthipped"
    r"|squarehipped|roundhipped|pointedhipped|stronghipped"
    r"|weakhipped|firmhipped|broadhipped|narrowhipped"
    r"|heavyhipped|lighthipped|thickhipped|thinhipped"
    r"|widehipped|juttinghipped|recedinghipped|prominenthipped"
    r"|lanternhipped|ironhipped|steelhipped|slackhipped"
    r"|bigwaisted|smallwaisted|longwaisted|shortwaisted"
    r"|squarewaisted|roundwaisted|pointedwaisted|strongwaisted"
    r"|weakwaisted|firmwaisted|broadwaisted|narrowwaisted"
    r"|heavywaisted|lightwaisted|thickwaisted|thinwaisted"
    r"|widewaisted|juttingwaisted|recedingwaisted|prominentwaisted"
    r"|lanternwaisted|ironwaisted|steelwaisted|slackwaisted"
    r"|slackwaisted"
    r"|bigfingered|smallfingered|longfingered|shortfingered"
    r"|squarefingered|roundfingered|pointedfingered|strongfingered"
    r"|weakfingered|firmfingered|broadfingered|narrowfingered"
    r"|heavyfingered|lightfingered|thickfingered|thinfingered"
    r"|widefingered|juttingfingered|recedingfingered|prominentfingered"
    r"|lanternfingered|ironfingered|steelfingered|slackfingered"
    r"|bigtoed|smalltoed|longtoed|shorttoed"
    r"|squaretoed|roundtoed|pointedtoed|strongtoed"
    r"|weaktoed|firmtoed|broadtoed|narrowtoed"
    r"|heavytoed|lighttoed|thicktoed|thintoed"
    r"|widetoed|juttingtoed|recedingtoed|prominenttoed"
    r"|lanterntoed|irontoed|steeltoed|slacktoed"
    r"|slacktoed"
    r"|bigthighed|smallthighed|longthighed|shortthighed"
    r"|squarethighed|roundthighed|pointedthighed|strongthighed"
    r"|weakthighed|firmthighed|broadthighed|narrowthighed"
    r"|heavythighed|lightthighed|thickthighed|thinthighed"
    r"|widethighed|juttingthighed|recedingthighed|prominentthighed"
    r"|lanternthighed|ironthighed|steelthighed|slackthighed"
    r"|bigcalved|smallcalved|longcalved|shortcalved"
    r"|squarecalved|roundcalved|pointedcalved|strongcalved"
    r"|weakcalved|firmcalved|broadcalved|narrowcalved"
    r"|heavycalved|lightcalved|thickcalved|thincalved"
    r"|widecalved|juttingcalved|recedingcalved|prominentcalved"
    r"|lanterncalved|ironcalved|steelcalved"
    r"|slackcalved"
    r"|bigshinned|smallshinned|longshinned|shortshinned"
    r"|squareshinned|roundshinned|pointedshinned|strongshinned"
    r"|weakshinned|firmshinned|broadshinned|narrowshinned"
    r"|heavyshinned|lightshinned|thickshinned|thinshinned"
    r"|wideshinned|juttingshinned|recedingshinned|prominentshinned"
    r"|lanternshinned|ironshinned|steelshinned|slackshinned"
    r"|bigheeled|smallheeled|longheeled|shortheeled"
    r"|squareheeled|roundheeled|pointedheeled|strongheeled"
    r"|weakheeled|firmheeled|broadheeled|narrowheeled"
    r"|heavyheeled|lightheeled|thickheeled|thinheeled"
    r"|wideheeled|juttingheeled|recedingheeled|prominentheeled"
    r"|lanternheeled|ironheeled|steelheeled"
    r"|slackheeled"
    r"|bigsoled|smallsoled|longsoled|shortsoled"
    r"|squaresoled|roundsoled|pointedsoled|strongsoled"
    r"|weaksoled|firmsoled|broadsoled|narrowsoled"
    r"|heavysoled|lightsoled|thicksoled|thinsoled"
    r"|widesoled|juttingsoled|recedingsoled|prominentsoled"
    r"|lanternsoled|ironsoled|steelsoled|slacksoled"
    r"|bigpalmed|smallpalmed|longpalmed|shortpalmed"
    r"|squarepalmed|roundpalmed|pointedpalmed|strongpalmed"
    r"|weakpalmed|firmpalmed|broadpalmed|narrowpalmed"
    r"|heavypalmed|lightpalmed|thickpalmed|thinpalmed"
    r"|widepalmed|juttingpalmed|recedingpalmed|prominentpalmed"
    r"|lanternpalmed|ironpalmed|steelpalmed|slackpalmed"
    r"|bigknuckled|smallknuckled|longknuckled|shortknuckled"
    r"|squareknuckled|roundknuckled|pointedknuckled|strongknuckled"
    r"|weakknuckled|firmknuckled|broadknuckled|narrowknuckled"
    r"|heavyknuckled|lightknuckled|thickknuckled|thinknuckled"
    r"|wideknuckled|juttingknuckled|recedingknuckled|prominentknuckled"
    r"|lanternknuckled|ironknuckled|steelknuckled|slackknuckled"
    r"|bigjointed|smalljointed|longjointed|shortjointed"
    r"|squarejointed|roundjointed|pointedjointed|strongjointed"
    r"|weakjointed|firmjointed|broadjointed|narrowjointed"
    r"|heavyjointed|lightjointed|thickjointed|thinjointed"
    r"|widejointed|juttingjointed|recedingjointed|prominentjointed"
    r"|lanternjointed|ironjointed|steeljointed|slackjointed"
    r"|bigmuscled|smallmuscled|longmuscled|shortmuscled"
    r"|squaremuscled|roundmuscled|pointedmuscled|strongmuscled"
    r"|weakmuscled|firmmuscled|broadmuscled|narrowmuscled"
    r"|heavymuscled|lightmuscled|thickmuscled|thinmuscled"
    r"|widemuscled|juttingmuscled|recedingmuscled|prominentmuscled"
    r"|lanternmuscled|ironmuscled|steelmuscled|slackmuscled"
    r"|bigsinewed|smallsinewed|longsinewed|shortsinewed"
    r"|squaresinewed|roundsinewed|pointedsinewed|strongsinewed"
    r"|weaksinewed|firmsinewed|broadsinewed|narrowsinewed"
    r"|heavysinewed|lightsinewed|thicksinewed|thinsinewed"
    r"|widesinewed|juttingsinewed|recedingsinewed|prominentsinewed"
    r"|lanternsinewed|ironsinewed|steelsinewed|slacksinewed"
    r"|bigveined|smallveined|longveined|shortveined"
    r"|squareveined|roundveined|pointedveined|strongveined"
    r"|weakveined|firmveined|broadveined|narrowveined"
    r"|heavyveined|lightveined|thickveined|thinveined"
    r"|wideveined|juttingveined|recedingveined|prominentveined"
    r"|lanternveined|ironveined|steelveined|slackveined"
    r"|bigtendoned|smalltendoned|longtendoned|shorttendoned"
    r"|squaretendoned|roundtendoned|pointedtendoned|strongtendoned"
    r"|weaktendoned|firmtendoned|broadtendoned|narrowtendoned"
    r"|heavytendoned|lighttendoned|thicktendoned|thintendoned"
    r"|widetendoned|juttingtendoned|recedingtendoned|prominenttendoned"
    r"|lanterntendoned|irontendoned|steeltendoned|slacktendoned"
    r"|bignerved|smallnerved|longnerved|shortnerved"
    r"|squarenerved|roundnerved|pointednerved|strongnerved"
    r"|weaknerved|firmnerved|broadnerved|narrownerved"
    r"|heavynerved|lightnerved|thicknerved|thinnerved"
    r"|widenerved|juttingnerved|recedingnerved|prominentnerved"
    r"|lanternnerved|ironnerved|steelnerved|slacknerved"
    r"|bigarteried|smallarteried|longarteried|shortarteried"
    r"|squarearteried|roundarteried|pointedarteried|strongarteried"
    r"|weakarteried|firmarteried|broadarteried|narrowarteried"
    r"|heavyarteried|lightarteried|thickarteried|thinarteried"
    r"|widearteried|juttingarteried|recedingarteried|prominentarteried"
    r"|lanternarteried|ironarteried|steelarteried|slackarteried"
    r"|bigligamented|smallligamented|longligamented|shortligamented"
    r"|squareligamented|roundligamented|pointedligamented|strongligamented"
    r"|weakligamented|firmligamented|broadligamented|narrowligamented"
    r"|heavyligamented|lightligamented|thickligamented|thinligamented"
    r"|wideligamented|juttingligamented|recedingligamented|prominentligamented"
    r"|lanternligamented|ironligamented|steelligamented|slackligamented"
    r"|bigcartilaged|smallcartilaged|longcartilaged|shortcartilaged"
    r"|squarecartilaged|roundcartilaged|pointedcartilaged|strongcartilaged"
    r"|weakcartilaged|firmcartilaged|broadcartilaged|narrowcartilaged"
    r"|heavycartilaged|lightcartilaged|thickcartilaged|thincartilaged"
    r"|widecartilaged|juttingcartilaged|recedingcartilaged|prominentcartilaged"
    r"|lanterncartilaged|ironcartilaged|steelcartilaged|slackcartilaged"
    r"|bigfleshed|smallfleshed|longfleshed|shortfleshed"
    r"|squarefleshed|roundfleshed|pointedfleshed|strongfleshed"
    r"|weakfleshed|firmfleshed|broadfleshed|narrowfleshed"
    r"|heavyfleshed|lightfleshed|thickfleshed|thinfleshed"
    r"|widefleshed|juttingfleshed|recedingfleshed|prominentfleshed"
    r"|lanternfleshed|ironfleshed|steelfleshed|slackfleshed"
    r"|bigribbed|smallribbed|longribbed|shortribbed"
    r"|squareribbed|roundribbed|pointedribbed|strongribbed"
    r"|weakribbed|firmribbed|broadribbed|narrowribbed"
    r"|heavyribbed|lightribbed|thickribbed|thinribbed"
    r"|wideribbed|juttingribbed|recedingribbed|prominentribbed"
    r"|lanternribbed|ironribbed|steelribbed|slackribbed"
    r"|bigspined|smallspined|longspined|shortspined"
    r"|squarespined|roundspined|pointedspined|strongspined"
    r"|weakspined|firmspined|broadspined|narrowspined"
    r"|heavyspined|lightspined|thickspined|thinspined"
    r"|widespined|juttingspined|recedingspined|prominentspined"
    r"|lanternspined|ironspined|steelspined|slackspined"
    r"|bignailed|smallnailed|longnailed|shortnailed"
    r"|squarenailed|roundnailed|pointednailed|strongnailed"
    r"|weaknailed|firmnailed|broadnailed|narrownailed"
    r"|heavynailed|lightnailed|thicknailed|thinnailed"
    r"|widenailed|juttingnailed|recedingnailed|prominentnailed"
    r"|lanternnailed|ironnailed|steelnailed|slacknailed"
    r"|bigbearded|smallbearded|longbearded|shortbearded"
    r"|squarebearded|roundbearded|pointedbearded|strongbearded"
    r"|weakbearded|firmbearded|broadbearded|narrowbearded"
    r"|heavybearded|lightbearded|thickbearded|thinbearded"
    r"|widebearded|juttingbearded|recedingbearded|prominentbearded"
    r"|lanternbearded|ironbearded|steelbearded|slackbearded"
    r"|bigmoustached|smallmoustached|longmoustached|shortmoustached"
    r"|squaremoustached|roundmoustached|pointedmoustached|strongmoustached"
    r"|weakmoustached|firmmoustached|broadmoustached|narrowmoustached"
    r"|heavymoustached|lightmoustached|thickmoustached|thinmoustached"
    r"|widemoustached|juttingmoustached|recedingmoustached|prominentmoustached"
    r"|lanternmoustached|ironmoustached|steelmoustached|slackmoustached"
    r"|bigwhiskered|smallwhiskered|longwhiskered|shortwhiskered"
    r"|squarewhiskered|roundwhiskered|pointedwhiskered|strongwhiskered"
    r"|weakwhiskered|firmwhiskered|broadwhiskered|narrowwhiskered"
    r"|heavywhiskered|lightwhiskered|thickwhiskered|thinwhiskered"
    r"|widewhiskered|juttingwhiskered|recedingwhiskered|prominentwhiskered"
    r"|lanternwhiskered|ironwhiskered|steelwhiskered|slackwhiskered"
    r"|bigsideburned|smallsideburned|longsideburned|shortsideburned"
    r"|squaresideburned|roundsideburned|pointedsideburned|strongsideburned"
    r"|weaksideburned|firmsideburned|broadsideburned|narrowsideburned"
    r"|heavysideburned|lightsideburned|thicksideburned|thinsideburned"
    r"|widesideburned|juttingsideburned|recedingsideburned|prominentsideburned"
    r"|lanternsideburned|ironsideburned|steelsideburned|slacksideburned"
    r"|biggoateed|smallgoateed|longgoateed|shortgoateed"
    r"|squaregoateed|roundgoateed|pointedgoateed|stronggoateed"
    r"|weakgoateed|firmgoateed|broadgoateed|narrowgoateed"
    r"|heavygoateed|lightgoateed|thickgoateed|thingoateed"
    r"|widegoateed|juttinggoateed|recedinggoateed|prominentgoateed"
    r"|lanterngoateed|irongoateed|steelgoateed|slackgoateed"
    r"|bigstubbled|smallstubbled|longstubbled|shortstubbled"
    r"|squarestubbled|roundstubbled|pointedstubbled|strongstubbled"
    r"|weakstubbled|firmstubbled|broadstubbled|narrowstubbled"
    r"|heavystubbled|lightstubbled|thickstubbled|thinstubbled"
    r"|widestubbled|juttingstubbled|recedingstubbled|prominentstubbled"
    r"|lanternstubbled|ironstubbled|steelstubbled|slackstubbled"
    r"|bigmustached|smallmustached|longmustached|shortmustached"
    r"|squaremustached|roundmustached|pointedmustached|strongmustached"
    r"|weakmustached|firmmustached|broadmustached|narrowmustached"
    r"|heavymustached|lightmustached|thickmustached|thinmustached"
    r"|widemustached|juttingmustached|recedingmustached|prominentmustached"
    r"|lanternmustached|ironmustached|steelmustached|slackmustached"
    r"|bigshaven|smallshaven|longshaven|shortshaven"
    r"|squareshaven|roundshaven|pointedshaven|strongshaven"
    r"|weakshaven|firmshaven|broadshaven|narrowshaven"
    r"|heavyshaven|lightshaven|thickshaven|thinshaven"
    r"|wideshaven|juttingshaven|recedingshaven|prominentshaven"
    r"|lanternshaven|ironshaven|steelshaven|slackshaven"
    r"|bigbeardless|smallbeardless|longbeardless|shortbeardless"
    r"|squarebeardless|roundbeardless|pointedbeardless|strongbeardless"
    r"|weakbeardless|firmbeardless|broadbeardless|narrowbeardless"
    r"|heavybeardless|lightbeardless|thickbeardless|thinbeardless"
    r"|widebeardless|juttingbeardless|recedingbeardless|prominentbeardless"
    r"|lanternbeardless|ironbeardless|steelbeardless|slackbeardless"
    r"|bigclean-shaven|smallclean-shaven|longclean-shaven|shortclean-shaven"
    r"|squareclean-shaven|roundclean-shaven|pointedclean-shaven|strongclean-shaven"
    r"|weakclean-shaven|firmclean-shaven|broadclean-shaven|narrowclean-shaven"
    r"|heavyclean-shaven|lightclean-shaven|thickclean-shaven|thinclean-shaven"
    r"|wideclean-shaven|juttingclean-shaven|recedingclean-shaven|prominentclean-shaven"
    r"|lanternclean-shaven|ironclean-shaven|steelclean-shaven|slackclean-shaven"
    r"|bigstacheless|smallstacheless|longstacheless|shortstacheless"
    r"|squarestacheless|roundstacheless|pointedstacheless|strongstacheless"
    r"|weakstacheless|firmstacheless|broadstacheless|narrowstacheless"
    r"|heavystacheless|lightstacheless|thickstacheless|thinstacheless"
    r"|widestacheless|juttingstacheless|recedingstacheless|prominentstacheless"
    r"|lanternstacheless|ironstacheless|steelstacheless|slackstacheless"
    r"|bigwhiskerless|smallwhiskerless|longwhiskerless|shortwhiskerless"
    r"|squarewhiskerless|roundwhiskerless|pointedwhiskerless|strongwhiskerless"
    r"|weakwhiskerless|firmwhiskerless|broadwhiskerless|narrowwhiskerless"
    r"|heavywhiskerless|lightwhiskerless|thickwhiskerless|thinwhiskerless"
    r"|widewhiskerless|juttingwhiskerless|recedingwhiskerless|prominentwhiskerless"
    r"|lanternwhiskerless|ironwhiskerless|steelwhiskerless|slackwhiskerless"
    r"|bigmustacheless|smallmustacheless|longmustacheless|shortmustacheless"
    r"|squaremustacheless|roundmustacheless|pointedmustacheless|strongmustacheless"
    r"|weakmustacheless|firmmustacheless|broadmustacheless|narrowmustacheless"
    r"|heavymustacheless|lightmustacheless|thickmustacheless|thinmustacheless"
    r"|widemustacheless|juttingmustacheless|recedingmustacheless|prominentmustacheless"
    r"|lanternmustacheless|ironmustacheless|steelmustacheless|slackmustacheless"
    r"|bigsmooth-cheeked|smallsmooth-cheeked|longsmooth-cheeked|shortsmooth-cheeked"
    r"|squaresmooth-cheeked|roundsmooth-cheeked|pointedsmooth-cheeked|strongsmooth-cheeked"
    r"|weaksmooth-cheeked|firmsmooth-cheeked|broadsmooth-cheeked|narrowsmooth-cheeked"
    r"|heavysmooth-cheeked|lightsmooth-cheeked|thicksmooth-cheeked|thinsmooth-cheeked"
    r"|widesmooth-cheeked|juttingsmooth-cheeked|recedingsmooth-cheeked|prominentsmooth-cheeked"
    r"|lanternsmooth-cheeked|ironsmooth-cheeked|steelsmooth-cheeked|slacksmooth-cheeked"
    r"|bigbare-cheeked|smallbare-cheeked|longbare-cheeked|shortbare-cheeked"
    r"|squarebare-cheeked|roundbare-cheeked|pointedbare-cheeked|strongbare-cheeked"
    r"|weakbare-cheeked|firmbare-cheeked|broadbare-cheeked|narrowbare-cheeked"
    r"|heavybare-cheeked|lightbare-cheeked|thickbare-cheeked|thinbare-cheeked"
    r"|widebare-cheeked|juttingbare-cheeked|recedingbare-cheeked|prominentbare-cheeked"
    r"|lanternbare-cheeked|ironbare-cheeked|steelbare-cheeked|slackbare-cheeked"
    r"|bigrosy-cheeked|smallrosy-cheeked|longrosy-cheeked|shortrosy-cheeked"
    r"|squarerosy-cheeked|roundrosy-cheeked|pointedrosy-cheeked|strongrosy-cheeked"
    r"|weakrosy-cheeked|firmrosy-cheeked|broadrosy-cheeked|narrowrosy-cheeked"
    r"|heavyrosy-cheeked|lightrosy-cheeked|thickrosy-cheeked|thinrosy-cheeked"
    r"|widerosy-cheeked|juttingrosy-cheeked|recedingrosy-cheeked|prominentrosy-cheeked"
    r"|lanternrosy-cheeked|ironrosy-cheeked|steelrosy-cheeked|slackrosy-cheeked"
    r"|bigpale-cheeked|smallpale-cheeked|longpale-cheeked|shortpale-cheeked"
    r"|squarepale-cheeked|roundpale-cheeked|pointedpale-cheeked|strongpale-cheeked"
    r"|weakpale-cheeked|firmpale-cheeked|broadpale-cheeked|narrowpale-cheeked"
    r"|heavypale-cheeked|lightpale-cheeked|thickpale-cheeked|thinpale-cheeked"
    r"|widepale-cheeked|juttingpale-cheeked|recedingpale-cheeked|prominentpale-cheeked"
    r"|lanternpale-cheeked|ironpale-cheeked|steelpale-cheeked|slackpale-cheeked"
    r"|bigflushed-cheeked|smallflushed-cheeked|longflushed-cheeked|shortflushed-cheeked"
    r"|squareflushed-cheeked|roundflushed-cheeked|pointedflushed-cheeked|strongflushed-cheeked"
    r"|weakflushed-cheeked|firmflushed-cheeked|broadflushed-cheeked|narrowflushed-cheeked"
    r"|heavyflushed-cheeked|lightflushed-cheeked|thickflushed-cheeked|thinflushed-cheeked"
    r"|wideflushed-cheeked|juttingflushed-cheeked|recedingflushed-cheeked|prominentflushed-cheeked"
    r"|lanternflushed-cheeked|ironflushed-cheeked|steelflushed-cheeked|slackflushed-cheeked"
    r"|bigsallow-cheeked|smallsallow-cheeked|longsallow-cheeked|shortsallow-cheeked"
    r"|squaresallow-cheeked|roundsallow-cheeked|pointedsallow-cheeked|strongsallow-cheeked"
    r"|weaksallow-cheeked|firmsallow-cheeked|broadsallow-cheeked|narrowsallow-cheeked"
    r"|heavysallow-cheeked|lightsallow-cheeked|thicksallow-cheeked|thinsallow-cheeked"
    r"|widesallow-cheeked|juttingsallow-cheeked|recedingsallow-cheeked|prominentsallow-cheeked"
    r"|lanternsallow-cheeked|ironsallow-cheeked|steelsallow-cheeked|slacksallow-cheeked"
    r"|bigsunken-cheeked|smallsunken-cheeked|longsunken-cheeked|shortsunken-cheeked"
    r"|squaresunken-cheeked|roundsunken-cheeked|pointedsunken-cheeked|strongsunken-cheeked"
    r"|weaksunken-cheeked|firmsunken-cheeked|broadsunken-cheeked|narrowsunken-cheeked"
    r"|heavysunken-cheeked|lightsunken-cheeked|thicksunken-cheeked|thinsunken-cheeked"
    r"|widesunken-cheeked|juttingsunken-cheeked|recedingsunken-cheeked|prominentsunken-cheeked"
    r"|lanternsunken-cheeked|ironsunken-cheeked|steelsunken-cheeked|slacksunken-cheeked"
    r"|bighollow-cheeked|smallhollow-cheeked|longhollow-cheeked|shorthollow-cheeked"
    r"|squarehollow-cheeked|roundhollow-cheeked|pointedhollow-cheeked|stronghollow-cheeked"
    r"|weakhollow-cheeked|firmhollow-cheeked|broadhollow-cheeked|narrowhollow-cheeked"
    r"|heavyhollow-cheeked|lighthollow-cheeked|thickhollow-cheeked|thinhollow-cheeked"
    r"|widehollow-cheeked|juttinghollow-cheeked|recedinghollow-cheeked|prominenthollow-cheeked"
    r"|lanternhollow-cheeked|ironhollow-cheeked|steelhollow-cheeked|slackhollow-cheeked"
    r"|bigfull-cheeked|smallfull-cheeked|longfull-cheeked|shortfull-cheeked"
    r"|squarefull-cheeked|roundfull-cheeked|pointedfull-cheeked|strongfull-cheeked"
    r"|weakfull-cheeked|firmfull-cheeked|broadfull-cheeked|narrowfull-cheeked"
    r"|heavyfull-cheeked|lightfull-cheeked|thickfull-cheeked|thinfull-cheeked"
    r"|widefull-cheeked|juttingfull-cheeked|recedingfull-cheeked|prominentfull-cheeked"
    r"|lanternfull-cheeked|ironfull-cheeked|steelfull-cheeked|slackfull-cheeked"
    r"|bigthin-cheeked|smallthin-cheeked|longthin-cheeked|shortthin-cheeked"
    r"|squarethin-cheeked|roundthin-cheeked|pointedthin-cheeked|strongthin-cheeked"
    r"|weakthin-cheeked|firmthin-cheeked|broadthin-cheeked|narrowthin-cheeked"
    r"|heavythin-cheeked|lightthin-cheeked|thickthin-cheeked|thinthin-cheeked"
    r"|widethin-cheeked|juttingthin-cheeked|recedingthin-cheeked|prominentthin-cheeked"
    r"|lanternthin-cheeked|ironthin-cheeked|steelthin-cheeked|slackthin-cheeked"
    r"|bigchubby-cheeked|smallchubby-cheeked|longchubby-cheeked|shortchubby-cheeked"
    r"|squarechubby-cheeked|roundchubby-cheeked|pointedchubby-cheeked|strongchubby-cheeked"
    r"|weakchubby-cheeked|firmchubby-cheeked|broadchubby-cheeked|narrowchubby-cheeked"
    r"|heavychubby-cheeked|lightchubby-cheeked|thickchubby-cheeked|thinchubby-cheeked"
    r"|widechubby-cheeked|juttingchubby-cheeked|recedingchubby-cheeked|prominentchubby-cheeked"
    r"|lanternchubby-cheeked|ironchubby-cheeked|steelchubby-cheeked|slackchubby-cheeked"
    r"|biggaunt-cheeked|smallgaunt-cheeked|longgaunt-cheeked|shortgaunt-cheeked"
    r"|squaregaunt-cheeked|roundgaunt-cheeked|pointedgaunt-cheeked|stronggaunt-cheeked"
    r"|weakgaunt-cheeked|firmgaunt-cheeked|broadgaunt-cheeked|narrowgaunt-cheeked"
    r"|heavygaunt-cheeked|lightgaunt-cheeked|thickgaunt-cheeked|thingaunt-cheeked"
    r"|widegaunt-cheeked|juttinggaunt-cheeked|recedinggaunt-cheeked|prominentgaunt-cheeked"
    r"|lanterngaunt-cheeked|irongaunt-cheeked|steelgaunt-cheeked|slackgaunt-cheeked"
    r"|bigplump-cheeked|smallplump-cheeked|longplump-cheeked|shortplump-cheeked"
    r"|squareplump-cheeked|roundplump-cheeked|pointedplump-cheeked|strongplump-cheeked"
    r"|weakplump-cheeked|firmplump-cheeked|broadplump-cheeked|narrowplump-cheeked"
    r"|heavyplump-cheeked|lightplump-cheeked|thickplump-cheeked|thinplump-cheeked"
    r"|wideplump-cheeked|juttingplump-cheeked|recedingplump-cheeked|prominentplump-cheeked"
    r"|lanternplump-cheeked|ironplump-cheeked|steelplump-cheeked|slackplump-cheeked"
    r"|biglean-cheeked|smalllean-cheeked|longlean-cheeked|shortlean-cheeked"
    r"|squarelean-cheeked|roundlean-cheeked|pointedlean-cheeked|stronglean-cheeked"
    r"|weaklean-cheeked|firmlean-cheeked|broadlean-cheeked|narrowlean-cheeked"
    r"|heavylean-cheeked|lightlean-cheeked|thicklean-cheeked|thinlean-cheeked"
    r"|widelean-cheeked|juttinglean-cheeked|recedinglean-cheeked|prominentlean-cheeked"
    r"|lanternlean-cheeked|ironlean-cheeked|steellean-cheeked|slacklean-cheeked"
    r"|bigfat-cheeked|smallfat-cheeked|longfat-cheeked|shortfat-cheeked"
    r"|squarefat-cheeked|roundfat-cheeked|pointedfat-cheeked|strongfat-cheeked"
    r"|weakfat-cheeked|firmfat-cheeked|broadfat-cheeked|narrowfat-cheeked"
    r"|heavyfat-cheeked|lightfat-cheeked|thickfat-cheeked|thinfat-cheeked"
    r"|widefat-cheeked|juttingfat-cheeked|recedingfat-cheeked|prominentfat-cheeked"
    r"|lanternfat-cheeked|ironfat-cheeked|steelfat-cheeked|slackfat-cheeked"
    r"|bigskinny-cheeked|smallskinny-cheeked|longskinny-cheeked|shortskinny-cheeked"
    r"|squareskinny-cheeked|roundskinny-cheeked|pointedskinny-cheeked|strongskinny-cheeked"
    r"|weakskinny-cheeked|firmskinny-cheeked|broadskinny-cheeked|narrowskinny-cheeked"
    r"|heavyskinny-cheeked|lightskinny-cheeked|thickskinny-cheeked|thinskinny-cheeked"
    r"|wideskinny-cheeked|juttingskinny-cheeked|recedingskinny-cheeked|prominentskinny-cheeked"
    r"|lanternskinny-cheeked|ironskinny-cheeked|steelskinny-cheeked|slackskinny-cheeked"
    r"|bigbony-cheeked|smallbony-cheeked|longbony-cheeked|shortbony-cheeked"
    r"|squarebony-cheeked|roundbony-cheeked|pointedbony-cheeked|strongbony-cheeked"
    r"|weakbony-cheeked|firmbony-cheeked|broadbony-cheeked|narrowbony-cheeked"
    r"|heavybony-cheeked|lightbony-cheeked|thickbony-cheeked|thinbony-cheeked"
    r"|widebony-cheeked|juttingbony-cheeked|recedingbony-cheeked|prominentbony-cheeked"
    r"|lanternbony-cheeked|ironbony-cheeked|steelbony-cheeked|slackbony-cheeked"
    r"|bigfleshy-cheeked|smallfleshy-cheeked|longfleshy-cheeked|shortfleshy-cheeked"
    r"|squarefleshy-cheeked|roundfleshy-cheeked|pointedfleshy-cheeked|strongfleshy-cheeked"
    r"|weakfleshy-cheeked|firmfleshy-cheeked|broadfleshy-cheeked|narrowfleshy-cheeked"
    r"|heavyfleshy-cheeked|lightfleshy-cheeked|thickfleshy-cheeked|thinfleshy-cheeked"
    r"|widefleshy-cheeked|juttingfleshy-cheeked|recedingfleshy-cheeked|prominentfleshy-cheeked"
    r"|lanternfleshy-cheeked|ironfleshy-cheeked|steelfleshy-cheeked|slackfleshy-cheeked"
    r"|bigpudgy-cheeked|smallpudgy-cheeked|longpudgy-cheeked|shortpudgy-cheeked"
    r"|squarepudgy-cheeked|roundpudgy-cheeked|pointedpudgy-cheeked|strongpudgy-cheeked"
    r"|weakpudgy-cheeked|firmpudgy-cheeked|broadpudgy-cheeked|narrowpudgy-cheeked"
    r"|heavypudgy-cheeked|lightpudgy-cheeked|thickpudgy-cheeked|thinpudgy-cheeked"
    r"|widepudgy-cheeked|juttingpudgy-cheeked|recedingpudgy-cheeked|prominentpudgy-cheeked"
    r"|lanternpudgy-cheeked|ironpudgy-cheeked|steelpudgy-cheeked|slackpudgy-cheeked"
    r"|bigskeletal-cheeked|smallskeletal-cheeked|longskeletal-cheeked|shortskeletal-cheeked"
    r"|squareskeletal-cheeked|roundskeletal-cheeked|pointedskeletal-cheeked|strongskeletal-cheeked"
    r"|weakskeletal-cheeked|firmskeletal-cheeked|broadskeletal-cheeked|narrowskeletal-cheeked"
    r"|heavyskeletal-cheeked|lightskeletal-cheeked|thickskeletal-cheeked|thinskeletal-cheeked"
    r"|wideskeletal-cheeked|juttingskeletal-cheeked|recedingskeletal-cheeked|prominentskeletal-cheeked"
    r"|lanternskeletal-cheeked|ironskeletal-cheeked|steelskeletal-cheeked|slackskeletal-cheeked"
    r"|bigdimpled-cheeked|smalldimpled-cheeked|longdimpled-cheeked|shortdimpled-cheeked"
    r"|squaredimpled-cheeked|rounddimpled-cheeked|pointeddimpled-cheeked|strongdimpled-cheeked"
    r"|weakdimpled-cheeked|firmdimpled-cheeked|broaddimpled-cheeked|narrowdimpled-cheeked"
    r"|heavydimpled-cheeked|lightdimpled-cheeked|thickdimpled-cheeked|thindimpled-cheeked"
    r"|widedimpled-cheeked|juttingdimpled-cheeked|recedingdimpled-cheeked|prominentdimpled-cheeked"
    r"|lanterndimpled-cheeked|irondimpled-cheeked|steeldimpled-cheeked|slackdimpled-cheeked"
    r"|bigfreckled-cheeked|smallfreckled-cheeked|longfreckled-cheeked|shortfreckled-cheeked"
    r"|squarefreckled-cheeked|roundfreckled-cheeked|pointedfreckled-cheeked|strongfreckled-cheeked"
    r"|weakfreckled-cheeked|firmfreckled-cheeked|broadfreckled-cheeked|narrowfreckled-cheeked"
    r"|heavyfreckled-cheeked|lightfreckled-cheeked|thickfreckled-cheeked|thinfreckled-cheeked"
    r"|widefreckled-cheeked|juttingfreckled-cheeked|recedingfreckled-cheeked|prominentfreckled-cheeked"
    r"|lanternfreckled-cheeked|ironfreckled-cheeked|steelfreckled-cheeked|slackfreckled-cheeked"
    r"|bigwrinkled-cheeked|smallwrinkled-cheeked|longwrinkled-cheeked|shortwrinkled-cheeked"
    r"|squarewrinkled-cheeked|roundwrinkled-cheeked|pointedwrinkled-cheeked|strongwrinkled-cheeked"
    r"|weakwrinkled-cheeked|firmwrinkled-cheeked|broadwrinkled-cheeked|narrowwrinkled-cheeked"
    r"|heavywrinkled-cheeked|lightwrinkled-cheeked|thickwrinkled-cheeked|thinwrinkled-cheeked"
    r"|widewrinkled-cheeked|juttingwrinkled-cheeked|recedingwrinkled-cheeked|prominentwrinkled-cheeked"
    r"|lanternwrinkled-cheeked|ironwrinkled-cheeked|steelwrinkled-cheeked|slackwrinkled-cheeked"
    r"|bigscarred-cheeked|smallscarred-cheeked|longscarred-cheeked|shortscarred-cheeked"
    r"|squarescarred-cheeked|roundscarred-cheeked|pointedscarred-cheeked|strongscarred-cheeked"
    r"|weakscarred-cheeked|firmscarred-cheeked|broadscarred-cheeked|narrowscarred-cheeked"
    r"|heavyscarred-cheeked|lightscarred-cheeked|thickscarred-cheeked|thinscarred-cheeked"
    r"|widescarred-cheeked|juttingscarred-cheeked|recedingscarred-cheeked|prominentscarred-cheeked"
    r"|lanternscarred-cheeked|ironscarred-cheeked|steelscarred-cheeked|slackscarred-cheeked"
    r"|bigpimpled-cheeked|smallpimpled-cheeked|longpimpled-cheeked|shortpimpled-cheeked"
    r"|squarepimpled-cheeked|roundpimpled-cheeked|pointedpimpled-cheeked|strongpimpled-cheeked"
    r"|weakpimpled-cheeked|firmpimpled-cheeked|broadpimpled-cheeked|narrowpimpled-cheeked"
    r"|heavypimpled-cheeked|lightpimpled-cheeked|thickpimpled-cheeked|thinpimpled-cheeked"
    r"|widepimpled-cheeked|juttingpimpled-cheeked|recedingpimpled-cheeked|prominentpimpled-cheeked"
    r"|lanternpimpled-cheeked|ironpimpled-cheeked|steelpimpled-cheeked|slackpimpled-cheeked"
    r"|bigspotted-cheeked|smallspotted-cheeked|longspotted-cheeked|shortspotted-cheeked"
    r"|squarespotted-cheeked|roundspotted-cheeked|pointedspotted-cheeked|strongspotted-cheeked"
    r"|weakspotted-cheeked|firmspotted-cheeked|broadspotted-cheeked|narrowspotted-cheeked"
    r"|heavyspotted-cheeked|lightspotted-cheeked|thickspotted-cheeked|thinspotted-cheeked"
    r"|widespotted-cheeked|juttingspotted-cheeked|recedingspotted-cheeked|prominentspotted-cheeked"
    r"|lanternspotted-cheeked|ironspotted-cheeked|steelspotted-cheeked|slackspotted-cheeked"
    r"|bigblotched-cheeked|smallblotched-cheeked|longblotched-cheeked|shortblotched-cheeked"
    r"|squareblotched-cheeked|roundblotched-cheeked|pointedblotched-cheeked|strongblotched-cheeked"
    r"|weakblotched-cheeked|firmblotched-cheeked|broadblotched-cheeked|narrowblotched-cheeked"
    r"|heavyblotched-cheeked|lightblotched-cheeked|thickblotched-cheeked|thinblotched-cheeked"
    r"|wideblotched-cheeked|juttingblotched-cheeked|recedingblotched-cheeked|prominentblotched-cheeked"
    r"|lanternblotched-cheeked|ironblotched-cheeked|steelblotched-cheeked|slackblotched-cheeked"
    r"|bigsunburnt-cheeked|smallsunburnt-cheeked|longsunburnt-cheeked|shortsunburnt-cheeked"
    r"|squaresunburnt-cheeked|roundsunburnt-cheeked|pointedsunburnt-cheeked|strongsunburnt-cheeked"
    r"|weaksunburnt-cheeked|firmsunburnt-cheeked|broadsunburnt-cheeked|narrowsunburnt-cheeked"
    r"|heavysunburnt-cheeked|lightsunburnt-cheeked|thicksunburnt-cheeked|thinsunburnt-cheeked"
    r"|widesunburnt-cheeked|juttingsunburnt-cheeked|recedingsunburnt-cheeked|prominentsunburnt-cheeked"
    r"|lanternsunburnt-cheeked|ironsunburnt-cheeked|steelsunburnt-cheeked|slacksunburnt-cheeked"
    r"|bigweathered-cheeked|smallweathered-cheeked|longweathered-cheeked|shortweathered-cheeked"
    r"|squareweathered-cheeked|roundweathered-cheeked|pointedweathered-cheeked|strongweathered-cheeked"
    r"|weakweathered-cheeked|firmweathered-cheeked|broadweathered-cheeked|narrowweathered-cheeked"
    r"|heavyweathered-cheeked|lightweathered-cheeked|thickweathered-cheeked|thinweathered-cheeked"
    r"|wideweathered-cheeked|juttingweathered-cheeked|recedingweathered-cheeked|prominentweathered-cheeked"
    r"|lanternweathered-cheeked|ironweathered-cheeked|steelweathered-cheeked|slackweathered-cheeked"
    r"|bigtanned-cheeked|smalltanned-cheeked|longtanned-cheeked|shorttanned-cheeked"
    r"|squaretanned-cheeked|roundtanned-cheeked|pointedtanned-cheeked|strongtanned-cheeked"
    r"|weaktanned-cheeked|firmtanned-cheeked|broadtanned-cheeked|narrowtanned-cheeked"
    r"|heavytanned-cheeked|lighttanned-cheeked|thicktanned-cheeked|thintanned-cheeked"
    r"|widetanned-cheeked|juttingtanned-cheeked|recedingtanned-cheeked|prominenttanned-cheeked"
    r"|lanterntanned-cheeked|irontanned-cheeked|steeltanned-cheeked|slacktanned-cheeked"
    r"|bigchapped-cheeked|smallchapped-cheeked|longchapped-cheeked|shortchapped-cheeked"
    r"|squarechapped-cheeked|roundchapped-cheeked|pointedchapped-cheeked|strongchapped-cheeked"
    r"|weakchapped-cheeked|firmchapped-cheeked|broadchapped-cheeked|narrowchapped-cheeked"
    r"|heavychapped-cheeked|lightchapped-cheeked|thickchapped-cheeked|thinchapped-cheeked"
    r"|widechapped-cheeked|juttingchapped-cheeked|recedingchapped-cheeked|prominentchapped-cheeked"
    r"|lanternchapped-cheeked|ironchapped-cheeked|steelchapped-cheeked|slackchapped-cheeked"
    r"|bigstubbled-cheeked|smallstubbled-cheeked|longstubbled-cheeked|shortstubbled-cheeked"
    r"|squarestubbled-cheeked|roundstubbled-cheeked|pointedstubbled-cheeked|strongstubbled-cheeked"
    r"|weakstubbled-cheeked|firmstubbled-cheeked|broadstubbled-cheeked|narrowstubbled-cheeked"
    r"|heavystubbled-cheeked|lightstubbled-cheeked|thickstubbled-cheeked|thinstubbled-cheeked"
    r"|widestubbled-cheeked|juttingstubbled-cheeked|recedingstubbled-cheeked|prominentstubbled-cheeked"
    r"|lanternstubbled-cheeked|ironstubbled-cheeked|steelstubbled-cheeked|slackstubbled-cheeked"
    r"|bigbearded-cheeked|smallbearded-cheeked|longbearded-cheeked|shortbearded-cheeked"
    r"|squarebearded-cheeked|roundbearded-cheeked|pointedbearded-cheeked|strongbearded-cheeked"
    r"|weakbearded-cheeked|firmbearded-cheeked|broadbearded-cheeked|narrowbearded-cheeked"
    r"|heavybearded-cheeked|lightbearded-cheeked|thickbearded-cheeked|thinbearded-cheeked"
    r"|widebearded-cheeked|juttingbearded-cheeked|recedingbearded-cheeked|prominentbearded-cheeked"
    r"|lanternbearded-cheeked|ironbearded-cheeked|steelbearded-cheeked|slackbearded-cheeked"
    r"|bigmustached-cheeked|smallmustached-cheeked|longmustached-cheeked|shortmustached-cheeked"
    r"|squaremustached-cheeked|roundmustached-cheeked|pointedmustached-cheeked|strongmustached-cheeked"
    r"|weakmustached-cheeked|firmmustached-cheeked|broadmustached-cheeked|narrowmustached-cheeked"
    r"|heavymustached-cheeked|lightmustached-cheeked|thickmustached-cheeked|thinmustached-cheeked"
    r"|widemustached-cheeked|juttingmustached-cheeked|recedingmustached-cheeked|prominentmustached-cheeked"
    r"|lanternmustached-cheeked|ironmustached-cheeked|steelmustached-cheeked|slackmustached-cheeked"
    r"|bigwhiskered-cheeked|smallwhiskered-cheeked|longwhiskered-cheeked|shortwhiskered-cheeked"
    r"|squarewhiskered-cheeked|roundwhiskered-cheeked|pointedwhiskered-cheeked|strongwhiskered-cheeked"
    r"|weakwhiskered-cheeked|firmwhiskered-cheeked|broadwhiskered-cheeked|narrowwhiskered-cheeked"
    r"|heavywhiskered-cheeked|lightwhiskered-cheeked|thickwhiskered-cheeked|thinwhiskered-cheeked"
    r"|widewhiskered-cheeked|juttingwhiskered-cheeked|recedingwhiskered-cheeked|prominentwhiskered-cheeked"
    r"|lanternwhiskered-cheeked|ironwhiskered-cheeked|steelwhiskered-cheeked|slackwhiskered-cheeked"
    r"|bigunshaven-cheeked|smallunshaven-cheeked|longunshaven-cheeked|shortunshaven-cheeked"
    r"|squareunshaven-cheeked|roundunshaven-cheeked|pointedunshaven-cheeked|strongunshaven-cheeked"
    r"|weakunshaven-cheeked|firmunshaven-cheeked|broadunshaven-cheeked|narrowunshaven-cheeked"
    r"|heavyunshaven-cheeked|lightunshaven-cheeked|thickunshaven-cheeked|thinunshaven-cheeked"
    r"|wideunshaven-cheeked|juttingunshaven-cheeked|recedingunshaven-cheeked|prominentunshaven-cheeked"
    r"|lanternunshaven-cheeked|ironunshaven-cheeked|steelunshaven-cheeked|slackunshaven-cheeked"
    r"|bigshaven-cheeked|smallshaven-cheeked|longshaven-cheeked|shortshaven-cheeked"
    r"|squareshaven-cheeked|roundshaven-cheeked|pointedshaven-cheeked|strongshaven-cheeked"
    r"|weakshaven-cheeked|firmshaven-cheeked|broadshaven-cheeked|narrowshaven-cheeked"
    r"|heavyshaven-cheeked|lightshaven-cheeked|thickshaven-cheeked|thinshaven-cheeked"
    r"|wideshaven-cheeked|juttingshaven-cheeked|recedingshaven-cheeked|prominentshaven-cheeked"
    r"|lanternshaven-cheeked|ironshaven-cheeked|steelshaven-cheeked|slackshaven-cheeked"
    r"|bighairy-cheeked|smallhairy-cheeked|longhairy-cheeked|shorthairy-cheeked"
    r"|squarehairy-cheeked|roundhairy-cheeked|pointedhairy-cheeked|stronghairy-cheeked"
    r"|weakhairy-cheeked|firmhairy-cheeked|broadhairy-cheeked|narrowhairy-cheeked"
    r"|heavyhairy-cheeked|lighthairy-cheeked|thickhairy-cheeked|thinhairy-cheeked"
    r"|widehairy-cheeked|juttinghairy-cheeked|recedinghairy-cheeked|prominenthairy-cheeked"
    r"|lanternhairy-cheeked|ironhairy-cheeked|steelhairy-cheeked|slackhairy-cheeked"
    r"|bigbristled-cheeked|smallbristled-cheeked|longbristled-cheeked|shortbristled-cheeked"
    r"|squarebristled-cheeked|roundbristled-cheeked|pointedbristled-cheeked|strongbristled-cheeked"
    r"|weakbristled-cheeked|firmbristled-cheeked|broadbristled-cheeked|narrowbristled-cheeked"
    r"|heavybristled-cheeked|lightbristled-cheeked|thickbristled-cheeked|thinbristled-cheeked"
    r"|widebristled-cheeked|juttingbristled-cheeked|recedingbristled-cheeked|prominentbristled-cheeked"
    r"|lanternbristled-cheeked|ironbristled-cheeked|steelbristled-cheeked|slackbristled-cheeked"
    r"|bigbristly-cheeked|smallbristly-cheeked|longbristly-cheeked|shortbristly-cheeked"
    r"|squarebristly-cheeked|roundbristly-cheeked|pointedbristly-cheeked|strongbristly-cheeked"
    r"|weakbristly-cheeked|firmbristly-cheeked|broadbristly-cheeked|narrowbristly-cheeked"
    r"|heavybristly-cheeked|lightbristly-cheeked|thickbristly-cheeked|thinbristly-cheeked"
    r"|widebristly-cheeked|juttingbristly-cheeked|recedingbristly-cheeked|prominentbristly-cheeked"
    r"|lanternbristly-cheeked|ironbristly-cheeked|steelbristly-cheeked|slackbristly-cheeked"
    r"|bigwhiskery-cheeked|smallwhiskery-cheeked|longwhiskery-cheeked|shortwhiskery-cheeked"
    r"|squarewhiskery-cheeked|roundwhiskery-cheeked|pointedwhiskery-cheeked|strongwhiskery-cheeked"
    r"|weakwhiskery-cheeked|firmwhiskery-cheeked|broadwhiskery-cheeked|narrowwhiskery-cheeked"
    r"|heavywhiskery-cheeked|lightwhiskery-cheeked|thickwhiskery-cheeked|thinwhiskery-cheeked"
    r"|widewhiskery-cheeked|juttingwhiskery-cheeked|recedingwhiskery-cheeked|prominentwhiskery-cheeked"
    r"|lanternwhiskery-cheeked|ironwhiskery-cheeked|steelwhiskery-cheeked|slackwhiskery-cheeked"
    r"|bigbeardless-cheeked|smallbeardless-cheeked|longbeardless-cheeked|shortbeardless-cheeked"
    r"|squarebeardless-cheeked|roundbeardless-cheeked|pointedbeardless-cheeked|strongbeardless-cheeked"
    r"|weakbeardless-cheeked|firmbeardless-cheeked|broadbeardless-cheeked|narrowbeardless-cheeked"
    r"|heavybeardless-cheeked|lightbeardless-cheeked|thickbeardless-cheeked|thinbeardless-cheeked"
    r"|widebeardless-cheeked|juttingbeardless-cheeked|recedingbeardless-cheeked|prominentbeardless-cheeked"
    r"|lanternbeardless-cheeked|ironbeardless-cheeked|steelbeardless-cheeked|slackbeardless-cheeked"
    r"|bigmustachioed-cheeked|smallmustachioed-cheeked|longmustachioed-cheeked|shortmustachioed-cheeked"
    r"|squaremustachioed-cheeked|roundmustachioed-cheeked|pointedmustachioed-cheeked|strongmustachioed-cheeked"
    r"|weakmustachioed-cheeked|firmmustachioed-cheeked|broadmustachioed-cheeked|narrowmustachioed-cheeked"
    r"|heavymustachioed-cheeked|lightmustachioed-cheeked|thickmustachioed-cheeked|thinmustachioed-cheeked"
    r"|widemustachioed-cheeked|juttingmustachioed-cheeked|recedingmustachioed-cheeked|prominentmustachioed-cheeked"
    r"|lanternmustachioed-cheeked|ironmustachioed-cheeked|steelmustachioed-cheeked|slackmustachioed-cheeked"
    r"|bigclean-shaven-cheeked|smallclean-shaven-cheeked|longclean-shaven-cheeked|shortclean-shaven-cheeked"
    r"|squareclean-shaven-cheeked|roundclean-shaven-cheeked|pointedclean-shaven-cheeked|strongclean-shaven-cheeked"
    r"|weakclean-shaven-cheeked|firmclean-shaven-cheeked|broadclean-shaven-cheeked|narrowclean-shaven-cheeked"
    r"|heavyclean-shaven-cheeked|lightclean-shaven-cheeked|thickclean-shaven-cheeked|thinclean-shaven-cheeked"
    r"|wideclean-shaven-cheeked|juttingclean-shaven-cheeked|recedingclean-shaven-cheeked|prominentclean-shaven-cheeked"
    r"|lanternclean-shaven-cheeked|ironclean-shaven-cheeked|steelclean-shaven-cheeked|slackclean-shaven-cheeked"
    r"|biggoateed-cheeked|smallgoateed-cheeked|longgoateed-cheeked|shortgoateed-cheeked"
    r"|squaregoateed-cheeked|roundgoateed-cheeked|pointedgoateed-cheeked|stronggoateed-cheeked"
    r"|weakgoateed-cheeked|firmgoateed-cheeked|broadgoateed-cheeked|narrowgoateed-cheeked"
    r"|heavygoateed-cheeked|lightgoateed-cheeked|thickgoateed-cheeked|thingoateed-cheeked"
    r"|widegoateed-cheeked|juttinggoateed-cheeked|recedinggoateed-cheeked|prominentgoateed-cheeked"
    r"|lanterngoateed-cheeked|irongoateed-cheeked|steelgoateed-cheeked|slackgoateed-cheeked"
    r"|bigstubbly-cheeked|smallstubbly-cheeked|longstubbly-cheeked|shortstubbly-cheeked"
    r"|squarestubbly-cheeked|roundstubbly-cheeked|pointedstubbly-cheeked|strongstubbly-cheeked"
    r"|weakstubbly-cheeked|firmstubbly-cheeked|broadstubbly-cheeked|narrowstubbly-cheeked"
    r"|heavystubbly-cheeked|lightstubbly-cheeked|thickstubbly-cheeked|thinstubbly-cheeked"
    r"|widestubbly-cheeked|juttingstubbly-cheeked|recedingstubbly-cheeked|prominentstubbly-cheeked"
    r"|lanternstubbly-cheeked|ironstubbly-cheeked|steelstubbly-cheeked|slackstubbly-cheeked"
    r"|bigsideburned-cheeked|smallsideburned-cheeked|longsideburned-cheeked|shortsideburned-cheeked"
    r"|squaresideburned-cheeked|roundsideburned-cheeked|pointedsideburned-cheeked|strongsideburned-cheeked"
    r"|weaksideburned-cheeked|firmsideburned-cheeked|broadsideburned-cheeked|narrowsideburned-cheeked"
    r"|heavysideburned-cheeked|lightsideburned-cheeked|thicksideburned-cheeked|thinsideburned-cheeked"
    r"|widesideburned-cheeked|juttingsideburned-cheeked|recedingsideburned-cheeked|prominentsideburned-cheeked"
    r"|lanternsideburned-cheeked|ironsideburned-cheeked|steelsideburned-cheeked|slacksideburned-cheeked"
    r"|bigmuttonchopped-cheeked|smallmuttonchopped-cheeked|longmuttonchopped-cheeked|shortmuttonchopped-cheeked"
    r"|squaremuttonchopped-cheeked|roundmuttonchopped-cheeked|pointedmuttonchopped-cheeked|strongmuttonchopped-cheeked"
    r"|weakmuttonchopped-cheeked|firmmuttonchopped-cheeked|broadmuttonchopped-cheeked|narrowmuttonchopped-cheeked"
    r"|heavymuttonchopped-cheeked|lightmuttonchopped-cheeked|thickmuttonchopped-cheeked|thinmuttonchopped-cheeked"
    r"|widemuttonchopped-cheeked|juttingmuttonchopped-cheeked|recedingmuttonchopped-cheeked|prominentmuttonchopped-cheeked"
    r"|lanternmuttonchopped-cheeked|ironmuttonchopped-cheeked|steelmuttonchopped-cheeked|slackmuttonchopped-cheeked"
    r"|bigclean-cheeked|smallclean-cheeked|longclean-cheeked|shortclean-cheeked"
    r"|squareclean-cheeked|roundclean-cheeked|pointedclean-cheeked|strongclean-cheeked"
    r"|weakclean-cheeked|firmclean-cheeked|broadclean-cheeked|narrowclean-cheeked"
    r"|heavyclean-cheeked|lightclean-cheeked|thickclean-cheeked|thinclean-cheeked"
    r"|wideclean-cheeked|juttingclean-cheeked|recedingclean-cheeked|prominentclean-cheeked"
    r"|lanternclean-cheeked|ironclean-cheeked|steelclean-cheeked|slackclean-cheeked"
    r"|bigsidewhiskered-cheeked|smallsidewhiskered-cheeked|longsidewhiskered-cheeked|shortsidewhiskered-cheeked"
    r"|squaresidewhiskered-cheeked|roundsidewhiskered-cheeked|pointedsidewhiskered-cheeked|strongsidewhiskered-cheeked"
    r"|weaksidewhiskered-cheeked|firmsidewhiskered-cheeked|broadsidewhiskered-cheeked|narrowsidewhiskered-cheeked"
    r"|heavysidewhiskered-cheeked|lightsidewhiskered-cheeked|thicksidewhiskered-cheeked|thinsidewhiskered-cheeked"
    r"|widesidewhiskered-cheeked|juttingsidewhiskered-cheeked|recedingsidewhiskered-cheeked|prominentsidewhiskered-cheeked"
    r"|lanternsidewhiskered-cheeked|ironsidewhiskered-cheeked|steelsidewhiskered-cheeked|slacksidewhiskered-cheeked"
    r"|bigfuzzy-cheeked|smallfuzzy-cheeked|longfuzzy-cheeked|shortfuzzy-cheeked"
    r"|squarefuzzy-cheeked|roundfuzzy-cheeked|pointedfuzzy-cheeked|strongfuzzy-cheeked"
    r"|weakfuzzy-cheeked|firmfuzzy-cheeked|broadfuzzy-cheeked|narrowfuzzy-cheeked"
    r"|heavyfuzzy-cheeked|lightfuzzy-cheeked|thickfuzzy-cheeked|thinfuzzy-cheeked"
    r"|widefuzzy-cheeked|juttingfuzzy-cheeked|recedingfuzzy-cheeked|prominentfuzzy-cheeked"
    r"|lanternfuzzy-cheeked|ironfuzzy-cheeked|steelfuzzy-cheeked|slackfuzzy-cheeked"
    r"|bigdowny-cheeked|smalldowny-cheeked|longdowny-cheeked|shortdowny-cheeked"
    r"|squaredowny-cheeked|rounddowny-cheeked|pointeddowny-cheeked|strongdowny-cheeked"
    r"|weakdowny-cheeked|firmdowny-cheeked|broaddowny-cheeked|narrowdowny-cheeked"
    r"|heavydowny-cheeked|lightdowny-cheeked|thickdowny-cheeked|thindowny-cheeked"
    r"|widedowny-cheeked|juttingdowny-cheeked|recedingdowny-cheeked|prominentdowny-cheeked"
    r"|lanterndowny-cheeked|irondowny-cheeked|steeldowny-cheeked|slackdowny-cheeked"
    r"|bigwispy-cheeked|smallwispy-cheeked|longwispy-cheeked|shortwispy-cheeked"
    r"|squarewispy-cheeked|roundwispy-cheeked|pointedwispy-cheeked|strongwispy-cheeked"
    r"|weakwispy-cheeked|firmwispy-cheeked|broadwispy-cheeked|narrowwispy-cheeked"
    r"|heavywispy-cheeked|lightwispy-cheeked|thickwispy-cheeked|thinwispy-cheeked"
    r"|widewispy-cheeked|juttingwispy-cheeked|recedingwispy-cheeked|prominentwispy-cheeked"
    r"|lanternwispy-cheeked|ironwispy-cheeked|steelwispy-cheeked|slackwispy-cheeked"
    r"|bigscruffy-cheeked|smallscruffy-cheeked|longscruffy-cheeked|shortscruffy-cheeked"
    r"|squarescruffy-cheeked|roundscruffy-cheeked|pointedscruffy-cheeked|strongscruffy-cheeked"
    r"|weakscruffy-cheeked|firmscruffy-cheeked|broadscruffy-cheeked|narrowscruffy-cheeked"
    r"|heavyscruffy-cheeked|lightscruffy-cheeked|thickscruffy-cheeked|thinscruffy-cheeked"
    r"|widescruffy-cheeked|juttingscruffy-cheeked|recedingscruffy-cheeked|prominentscruffy-cheeked"
    r"|lanternscruffy-cheeked|ironscruffy-cheeked|steelscruffy-cheeked|slackscruffy-cheeked"
    r"|bigunkempt-cheeked|smallunkempt-cheeked|longunkempt-cheeked|shortunkempt-cheeked"
    r"|squareunkempt-cheeked|roundunkempt-cheeked|pointedunkempt-cheeked|strongunkempt-cheeked"
    r"|weakunkempt-cheeked|firmunkempt-cheeked|broadunkempt-cheeked|narrowunkempt-cheeked"
    r"|heavyunkempt-cheeked|lightunkempt-cheeked|thickunkempt-cheeked|thinunkempt-cheeked"
    r"|wideunkempt-cheeked|juttingunkempt-cheeked|recedingunkempt-cheeked|prominentunkempt-cheeked"
    r"|lanternunkempt-cheeked|ironunkempt-cheeked|steelunkempt-cheeked|slackunkempt-cheeked"
    r"|biggrizzled-cheeked|smallgrizzled-cheeked|longgrizzled-cheeked|shortgrizzled-cheeked"
    r"|squaregrizzled-cheeked|roundgrizzled-cheeked|pointedgrizzled-cheeked|stronggrizzled-cheeked"
    r"|weakgrizzled-cheeked|firmgrizzled-cheeked|broadgrizzled-cheeked|narrowgrizzled-cheeked"
    r"|heavygrizzled-cheeked|lightgrizzled-cheeked|thickgrizzled-cheeked|thingrizzled-cheeked"
    r"|widegrizzled-cheeked|juttinggrizzled-cheeked|recedinggrizzled-cheeked|prominentgrizzled-cheeked"
    r"|lanterngrizzled-cheeked|irongrizzled-cheeked|steelgrizzled-cheeked|slackgrizzled-cheeked"
    r"|bigsalted-cheeked|smallsalted-cheeked|longsalted-cheeked|shortsalted-cheeked"
    r"|squaresalted-cheeked|roundsalted-cheeked|pointedsalted-cheeked|strongsalted-cheeked"
    r"|weaksalted-cheeked|firmsalted-cheeked|broadsalted-cheeked|narrowsalted-cheeked"
    r"|heavysalted-cheeked|lightsalted-cheeked|thicksalted-cheeked|thinsalted-cheeked"
    r"|widesalted-cheeked|juttingsalted-cheeked|recedingsalted-cheeked|prominentsalted-cheeked"
    r"|lanternsalted-cheeked|ironsalted-cheeked|steelsalted-cheeked|slacksalted-cheeked"
    r"|bigruddy-cheeked|smallruddy-cheeked|longruddy-cheeked|shortruddy-cheeked"
    r"|squareruddy-cheeked|roundruddy-cheeked|pointedruddy-cheeked|strongruddy-cheeked"
    r"|weakruddy-cheeked|firmruddy-cheeked|broadruddy-cheeked|narrowruddy-cheeked"
    r"|heavyruddy-cheeked|lightruddy-cheeked|thickruddy-cheeked|thinruddy-cheeked"
    r"|wideruddy-cheeked|juttingruddy-cheeked|recedingruddy-cheeked|prominentruddy-cheeked"
    r"|lanternruddy-cheeked|ironruddy-cheeked|steelruddy-cheeked|slackruddy-cheeked"
    r"|bigwindburnt-cheeked|smallwindburnt-cheeked|longwindburnt-cheeked|shortwindburnt-cheeked"
    r"|squarewindburnt-cheeked|roundwindburnt-cheeked|pointedwindburnt-cheeked|strongwindburnt-cheeked"
    r"|weakwindburnt-cheeked|firmwindburnt-cheeked|broadwindburnt-cheeked|narrowwindburnt-cheeked"
    r"|heavywindburnt-cheeked|lightwindburnt-cheeked|thickwindburnt-cheeked|thinwindburnt-cheeked"
    r"|widewindburnt-cheeked|juttingwindburnt-cheeked|recedingwindburnt-cheeked|prominentwindburnt-cheeked"
    r"|lanternwindburnt-cheeked|ironwindburnt-cheeked|steelwindburnt-cheeked|slackwindburnt-cheeked"
    r"|bigchiseled-cheeked|smallchiseled-cheeked|longchiseled-cheeked|shortchiseled-cheeked"
    r"|squarechiseled-cheeked|roundchiseled-cheeked|pointedchiseled-cheeked|strongchiseled-cheeked"
    r"|weakchiseled-cheeked|firmchiseled-cheeked|broadchiseled-cheeked|narrowchiseled-cheeked"
    r"|heavychiseled-cheeked|lightchiseled-cheeked|thickchiseled-cheeked|thinchiseled-cheeked"
    r"|widechiseled-cheeked|juttingchiseled-cheeked|recedingchiseled-cheeked|prominentchiseled-cheeked"
        r"|lanternchiseled-cheeked|ironchiseled-cheeked|steelchiseled-cheeked|slackchiseled-cheeked"
    r"|bigpuffy-cheeked|smallpuffy-cheeked|longpuffy-cheeked|shortpuffy-cheeked"
    r"|squarepuffy-cheeked|roundpuffy-cheeked|pointedpuffy-cheeked|strongpuffy-cheeked"
    r"|weakpuffy-cheeked|firmpuffy-cheeked|broadpuffy-cheeked|narrowpuffy-cheeked"
    r"|heavypuffy-cheeked|lightpuffy-cheeked|thickpuffy-cheeked|thinpuffy-cheeked"
    r"|widepuffy-cheeked|juttingpuffy-cheeked|recedingpuffy-cheeked|prominentpuffy-cheeked"
    r"|lanternpuffy-cheeked|ironpuffy-cheeked|steelpuffy-cheeked|slackpuffy-cheeked"
    r"|bigblotchy-cheeked|smallblotchy-cheeked|longblotchy-cheeked|shortblotchy-cheeked"
    r"|squareblotchy-cheeked|roundblotchy-cheeked|pointedblotchy-cheeked|strongblotchy-cheeked"
    r"|weakblotchy-cheeked|firmblotchy-cheeked|broadblotchy-cheeked|narrowblotchy-cheeked"
    r"|heavyblotchy-cheeked|lightblotchy-cheeked|thickblotchy-cheeked|thinblotchy-cheeked"
    r"|wideblotchy-cheeked|juttingblotchy-cheeked|recedingblotchy-cheeked|prominentblotchy-cheeked"
    r"|lanternblotchy-cheeked|ironblotchy-cheeked|steelblotchy-cheeked|slackblotchy-cheeked"
    r"|bigweatherbeaten-cheeked|smallweatherbeaten-cheeked|longweatherbeaten-cheeked|shortweatherbeaten-cheeked"
    r"|squareweatherbeaten-cheeked|roundweatherbeaten-cheeked|pointedweatherbeaten-cheeked|strongweatherbeaten-cheeked"
    r"|weakweatherbeaten-cheeked|firmweatherbeaten-cheeked|broadweatherbeaten-cheeked|narrowweatherbeaten-cheeked"
    r"|heavyweatherbeaten-cheeked|lightweatherbeaten-cheeked|thickweatherbeaten-cheeked|thinweatherbeaten-cheeked"
    r"|wideweatherbeaten-cheeked|juttingweatherbeaten-cheeked|recedingweatherbeaten-cheeked|prominentweatherbeaten-cheeked"
    r"|lanternweatherbeaten-cheeked|ironweatherbeaten-cheeked|steelweatherbeaten-cheeked|slackweatherbeaten-cheeked"
    r"|bigangular-cheeked|smallangular-cheeked|longangular-cheeked|shortangular-cheeked"
    r"|squareangular-cheeked|roundangular-cheeked|pointedangular-cheeked|strongangular-cheeked"
    r"|weakangular-cheeked|firmangular-cheeked|broadangular-cheeked|narrowangular-cheeked"
    r"|heavyangular-cheeked|lightangular-cheeked|thickangular-cheeked|thinangular-cheeked"
    r"|wideangular-cheeked|juttingangular-cheeked|recedingangular-cheeked|prominentangular-cheeked"
    r"|lanternangular-cheeked|ironangular-cheeked|steelangular-cheeked|slackangular-cheeked"
    r"|bigsagging-cheeked|smallsagging-cheeked|longsagging-cheeked|shortsagging-cheeked"
    r"|squaresagging-cheeked|roundsagging-cheeked|pointedsagging-cheeked|strongsagging-cheeked"
    r"|weaksagging-cheeked|firmsagging-cheeked|broadsagging-cheeked|narrowsagging-cheeked"
    r"|heavysagging-cheeked|lightsagging-cheeked|thicksagging-cheeked|thinsagging-cheeked"
    r"|widesagging-cheeked|juttingsagging-cheeked|recedingsagging-cheeked|prominentsagging-cheeked"
    r"|lanternsagging-cheeked|ironsagging-cheeked|steelsagging-cheeked|slacksagging-cheeked"
    r"|bigdrooping-cheeked|smalldrooping-cheeked|longdrooping-cheeked|shortdrooping-cheeked"
    r"|squaredrooping-cheeked|rounddrooping-cheeked|pointeddrooping-cheeked|strongdrooping-cheeked"
    r"|weakdrooping-cheeked|firmdrooping-cheeked|broaddrooping-cheeked|narrowdrooping-cheeked"
    r"|heavydrooping-cheeked|lightdrooping-cheeked|thickdrooping-cheeked|thindrooping-cheeked"
    r"|widedrooping-cheeked|juttingdrooping-cheeked|recedingdrooping-cheeked|prominentdrooping-cheeked"
    r"|lanterndrooping-cheeked|irondrooping-cheeked|steeldrooping-cheeked|slackdrooping-cheeked"
    r"|bigflabby-cheeked|smallflabby-cheeked|longflabby-cheeked|shortflabby-cheeked"
    r"|squareflabby-cheeked|roundflabby-cheeked|pointedflabby-cheeked|strongflabby-cheeked"
    r"|weakflabby-cheeked|firmflabby-cheeked|broadflabby-cheeked|narrowflabby-cheeked"
    r"|heavyflabby-cheeked|lightflabby-cheeked|thickflabby-cheeked|thinflabby-cheeked"
    r"|wideflabby-cheeked|juttingflabby-cheeked|recedingflabby-cheeked|prominentflabby-cheeked"
    r"|lanternflabby-cheeked|ironflabby-cheeked|steelflabby-cheeked|slackflabby-cheeked"
    r"|bigjowly-cheeked|smalljowly-cheeked|longjowly-cheeked|shortjowly-cheeked"
    r"|squarejowly-cheeked|roundjowly-cheeked|pointedjowly-cheeked|strongjowly-cheeked"
    r"|weakjowly-cheeked|firmjowly-cheeked|broadjowly-cheeked|narrowjowly-cheeked"
    r"|heavyjowly-cheeked|lightjowly-cheeked|thickjowly-cheeked|thinjowly-cheeked"
    r"|widejowly-cheeked|juttingjowly-cheeked|recedingjowly-cheeked|prominentjowly-cheeked"
    r"|lanternjowly-cheeked|ironjowly-cheeked|steeljowly-cheeked|slackjowly-cheeked"
    r"|bigwobbly-cheeked|smallwobbly-cheeked|longwobbly-cheeked|shortwobbly-cheeked"
    r"|squarewobbly-cheeked|roundwobbly-cheeked|pointedwobbly-cheeked|strongwobbly-cheeked"
    r"|weakwobbly-cheeked|firmwobbly-cheeked|broadwobbly-cheeked|narrowwobbly-cheeked"
    r"|heavywobbly-cheeked|lightwobbly-cheeked|thickwobbly-cheeked|thinwobbly-cheeked"
    r"|widewobbly-cheeked|juttingwobbly-cheeked|recedingwobbly-cheeked|prominentwobbly-cheeked"
    r"|lanternwobbly-cheeked|ironwobbly-cheeked|steelwobbly-cheeked|slackwobbly-cheeked"
    r"|bigtrembling-cheeked|smalltrembling-cheeked|longtrembling-cheeked|shorttrembling-cheeked"
    r"|squaretrembling-cheeked|roundtrembling-cheeked|pointedtrembling-cheeked|strongtrembling-cheeked"
    r"|weaktrembling-cheeked|firmtrembling-cheeked|broadtrembling-cheeked|narrowtrembling-cheeked"
    r"|heavytrembling-cheeked|lighttrembling-cheeked|thicktrembling-cheeked|thintrembling-cheeked"
    r"|widetrembling-cheeked|juttingtrembling-cheeked|recedingtrembling-cheeked|prominenttrembling-cheeked"
    r"|lanterntrembling-cheeked|irontrembling-cheeked|steeltrembling-cheeked|slacktrembling-cheeked"
    r"|bigquivering-cheeked|smallquivering-cheeked|longquivering-cheeked|shortquivering-cheeked"
    r"|squarequivering-cheeked|roundquivering-cheeked|pointedquivering-cheeked|strongquivering-cheeked"
    r"|weakquivering-cheeked|firmquivering-cheeked|broadquivering-cheeked|narrowquivering-cheeked"
    r"|heavyquivering-cheeked|lightquivering-cheeked|thickquivering-cheeked|thinquivering-cheeked"
    r"|widequivering-cheeked|juttingquivering-cheeked|recedingquivering-cheeked|prominentquivering-cheeked"
    r"|lanternquivering-cheeked|ironquivering-cheeked|steelquivering-cheeked|slackquivering-cheeked"
    r"|bigshaky-cheeked|smallshaky-cheeked|longshaky-cheeked|shortshaky-cheeked"
    r"|squareshaky-cheeked|roundshaky-cheeked|pointedshaky-cheeked|strongshaky-cheeked"
    r"|weakshaky-cheeked|firmshaky-cheeked|broadshaky-cheeked|narrowshaky-cheeked"
    r"|heavyshaky-cheeked|lightshaky-cheeked|thickshaky-cheeked|thinshaky-cheeked"
    r"|wideshaky-cheeked|juttingshaky-cheeked|recedingshaky-cheeked|prominentshaky-cheeked"
    r"|lanternshaky-cheeked|ironshaky-cheeked|steelshaky-cheeked|slackshaky-cheeked"
    r"|bigjittery-cheeked|smalljittery-cheeked|longjittery-cheeked|shortjittery-cheeked"
    r"|squarejittery-cheeked|roundjittery-cheeked|pointedjittery-cheeked|strongjittery-cheeked"
    r"|weakjittery-cheeked|firmjittery-cheeked|broadjittery-cheeked|narrowjittery-cheeked"
    r"|heavyjittery-cheeked|lightjittery-cheeked|thickjittery-cheeked|thinjittery-cheeked"
    r"|widejittery-cheeked|juttingjittery-cheeked|recedingjittery-cheeked|prominentjittery-cheeked"
    r"|lanternjittery-cheeked|ironjittery-cheeked|steeljittery-cheeked|slackjittery-cheeked"
    r"|bigtwitchy-cheeked|smalltwitchy-cheeked|longtwitchy-cheeked|shorttwitchy-cheeked"
    r"|squaretwitchy-cheeked|roundtwitchy-cheeked|pointedtwitchy-cheeked|strongtwitchy-cheeked"
    r"|weaktwitchy-cheeked|firmtwitchy-cheeked|broadtwitchy-cheeked|narrowtwitchy-cheeked"
    r"|heavytwitchy-cheeked|lighttwitchy-cheeked|thicktwitchy-cheeked|thintwitchy-cheeked"
    r"|widetwitchy-cheeked|juttingtwitchy-cheeked|recedingtwitchy-cheeked|prominenttwitchy-cheeked"
    r"|lanterntwitchy-cheeked|irontwitchy-cheeked|steeltwitchy-cheeked|slacktwitchy-cheeked"
    r"|bigtrembly-cheeked|smalltrembly-cheeked|longtrembly-cheeked|shorttrembly-cheeked"
    r"|squaretrembly-cheeked|roundtrembly-cheeked|pointedtrembly-cheeked|strongtrembly-cheeked"
    r"|weaktrembly-cheeked|firmtrembly-cheeked|broadtrembly-cheeked|narrowtrembly-cheeked"
    r"|heavytrembly-cheeked|lighttrembly-cheeked|thicktrembly-cheeked|thintrembly-cheeked"
    r"|widetrembly-cheeked|juttingtrembly-cheeked|recedingtrembly-cheeked|prominenttrembly-cheeked"
    r"|lanterntrembly-cheeked|irontrembly-cheeked|steeltrembly-cheeked|slacktrembly-cheeked"
    r"|bigfidgety-cheeked|smallfidgety-cheeked|longfidgety-cheeked|shortfidgety-cheeked"
    r"|squarefidgety-cheeked|roundfidgety-cheeked|pointedfidgety-cheeked|strongfidgety-cheeked"
    r"|weakfidgety-cheeked|firmfidgety-cheeked|broadfidgety-cheeked|narrowfidgety-cheeked"
    r"|heavyfidgety-cheeked|lightfidgety-cheeked|thickfidgety-cheeked|thinfidgety-cheeked"
    r"|widefidgety-cheeked|juttingfidgety-cheeked|recedingfidgety-cheeked|prominentfidgety-cheeked"
    r"|lanternfidgety-cheeked|ironfidgety-cheeked|steelfidgety-cheeked|slackfidgety-cheeked"
    r"|bigshuddery-cheeked|smallshuddery-cheeked|longshuddery-cheeked|shortshuddery-cheeked"
    r"|squareshuddery-cheeked|roundshuddery-cheeked|pointedshuddery-cheeked|strongshuddery-cheeked"
    r"|weakshuddery-cheeked|firmshuddery-cheeked|broadshuddery-cheeked|narrowshuddery-cheeked"
    r"|heavyshuddery-cheeked|lightshuddery-cheeked|thickshuddery-cheeked|thinshuddery-cheeked"
    r"|wideshuddery-cheeked|juttingshuddery-cheeked|recedingshuddery-cheeked|prominentshuddery-cheeked"
    r"|lanternshuddery-cheeked|ironshuddery-cheeked|steelshuddery-cheeked|slackshuddery-cheeked"
    r"|bigquivery-cheeked|smallquivery-cheeked|longquivery-cheeked|shortquivery-cheeked"
    r"|squarequivery-cheeked|roundquivery-cheeked|pointedquivery-cheeked|strongquivery-cheeked"
    r"|weakquivery-cheeked|firmquivery-cheeked|broadquivery-cheeked|narrowquivery-cheeked"
    r"|heavyquivery-cheeked|lightquivery-cheeked|thickquivery-cheeked|thinquivery-cheeked"
    r"|widequivery-cheeked|juttingquivery-cheeked|recedingquivery-cheeked|prominentquivery-cheeked"
    r"|lanternquivery-cheeked|ironquivery-cheeked|steelquivery-cheeked|slackquivery-cheeked"
    r"|bigquavery-cheeked|smallquavery-cheeked|longquavery-cheeked|shortquavery-cheeked"
    r"|squarequavery-cheeked|roundquavery-cheeked|pointedquavery-cheeked|strongquavery-cheeked"
    r"|weakquavery-cheeked|firmquavery-cheeked|broadquavery-cheeked|narrowquavery-cheeked"
    r"|heavyquavery-cheeked|lightquavery-cheeked|thickquavery-cheeked|thinquavery-cheeked"
    r"|widequavery-cheeked|juttingquavery-cheeked|recedingquavery-cheeked|prominentquavery-cheeked"
    r"|lanternquavery-cheeked|ironquavery-cheeked|steelquavery-cheeked|slackquavery-cheeked"
    r"|bigtremulous-cheeked|smalltremulous-cheeked|longtremulous-cheeked|shorttremulous-cheeked"
    r"|squaretremulous-cheeked|roundtremulous-cheeked|pointedtremulous-cheeked|strongtremulous-cheeked"
    r"|weaktremulous-cheeked|firmtremulous-cheeked|broadtremulous-cheeked|narrowtremulous-cheeked"
    r"|heavytremulous-cheeked|lighttremulous-cheeked|thicktremulous-cheeked|thintremulous-cheeked"
    r"|widetremulous-cheeked|juttingtremulous-cheeked|recedingtremulous-cheeked|prominenttremulous-cheeked"
    r"|lanterntremulous-cheeked|irontremulous-cheeked|steeltremulous-cheeked|slacktremulous-cheeked"
    r"|bigfluttery-cheeked|smallfluttery-cheeked|longfluttery-cheeked|shortfluttery-cheeked"
    r"|squarefluttery-cheeked|roundfluttery-cheeked|pointedfluttery-cheeked|strongfluttery-cheeked"
    r"|weakfluttery-cheeked|firmfluttery-cheeked|broadfluttery-cheeked|narrowfluttery-cheeked"
    r"|heavyfluttery-cheeked|lightfluttery-cheeked|thickfluttery-cheeked|thinfluttery-cheeked"
    r"|widefluttery-cheeked|juttingfluttery-cheeked|recedingfluttery-cheeked|prominentfluttery-cheeked"
    r"|lanternfluttery-cheeked|ironfluttery-cheeked|steelfluttery-cheeked|slackfluttery-cheeked"
    r"|bigtremulant-cheeked|smalltremulant-cheeked|longtremulant-cheeked|shorttremulant-cheeked"
    r"|squaretremulant-cheeked|roundtremulant-cheeked|pointedtremulant-cheeked|strongtremulant-cheeked"
    r"|weaktremulant-cheeked|firmtremulant-cheeked|broadtremulant-cheeked|narrowtremulant-cheeked"
    r"|heavytremulant-cheeked|lighttremulant-cheeked|thicktremulant-cheeked|thintremulant-cheeked"
    r"|widetremulant-cheeked|juttingtremulant-cheeked|recedingtremulant-cheeked|prominenttremulant-cheeked"
    r"|lanterntremulant-cheeked|irontremulant-cheeked|steeltremulant-cheeked|slacktremulant-cheeked"
    r"|bigwavering-cheeked|smallwavering-cheeked|longwavering-cheeked|shortwavering-cheeked"
    r"|squarewavering-cheeked|roundwavering-cheeked|pointedwavering-cheeked|strongwavering-cheeked"
    r"|weakwavering-cheeked|firmwavering-cheeked|broadwavering-cheeked|narrowwavering-cheeked"
    r"|heavywavering-cheeked|lightwavering-cheeked|thickwavering-cheeked|thinwavering-cheeked"
    r"|widewavering-cheeked|juttingwavering-cheeked|recedingwavering-cheeked|prominentwavering-cheeked"
    r"|lanternwavering-cheeked|ironwavering-cheeked|steelwavering-cheeked|slackwavering-cheeked"
    r"|bigtottering-cheeked|smalltottering-cheeked|longtottering-cheeked|shorttottering-cheeked"
    r"|squaretottering-cheeked|roundtottering-cheeked|pointedtottering-cheeked|strongtottering-cheeked"
    r"|weaktottering-cheeked|firmtottering-cheeked|broadtottering-cheeked|narrowtottering-cheeked"
    r"|heavytottering-cheeked|lighttottering-cheeked|thicktottering-cheeked|thintottering-cheeked"
    r"|widetottering-cheeked|juttingtottering-cheeked|recedingtottering-cheeked|prominenttottering-cheeked"
    r"|lanterntottering-cheeked|irontottering-cheeked|steeltottering-cheeked|slacktottering-cheeked"
    r"|bigwobbling-cheeked|smallwobbling-cheeked|longwobbling-cheeked|shortwobbling-cheeked"
    r"|squarewobbling-cheeked|roundwobbling-cheeked|pointedwobbling-cheeked|strongwobbling-cheeked"
    r"|weakwobbling-cheeked|firmwobbling-cheeked|broadwobbling-cheeked|narrowwobbling-cheeked"
    r"|heavywobbling-cheeked|lightwobbling-cheeked|thickwobbling-cheeked|thinwobbling-cheeked"
    r"|widewobbling-cheeked|juttingwobbling-cheeked|recedingwobbling-cheeked|prominentwobbling-cheeked"
    r"|lanternwobbling-cheeked|ironwobbling-cheeked|steelwobbling-cheeked|slackwobbling-cheeked"
    r"|bigunsteady-cheeked|smallunsteady-cheeked|longunsteady-cheeked|shortunsteady-cheeked"
    r"|squareunsteady-cheeked|roundunsteady-cheeked|pointedunsteady-cheeked|strongunsteady-cheeked"
    r"|weakunsteady-cheeked|firmunsteady-cheeked|broadunsteady-cheeked|narrowunsteady-cheeked"
    r"|heavyunsteady-cheeked|lightunsteady-cheeked|thickunsteady-cheeked|thinunsteady-cheeked"
    r"|wideunsteady-cheeked|juttingunsteady-cheeked|recedingunsteady-cheeked|prominentunsteady-cheeked"
    r"|lanternunsteady-cheeked|ironunsteady-cheeked|steelunsteady-cheeked|slackunsteady-cheeked"
    r"|bigteetering-cheeked|smallteetering-cheeked|longteetering-cheeked|shortteetering-cheeked"
    r"|squareteetering-cheeked|roundteetering-cheeked|pointedteetering-cheeked|strongteetering-cheeked"
    r"|weakteetering-cheeked|firmteetering-cheeked|broadteetering-cheeked|narrowteetering-cheeked"
    r"|heavyteetering-cheeked|lightteetering-cheeked|thickteetering-cheeked|thinteetering-cheeked"
    r"|wideteetering-cheeked|juttingteetering-cheeked|recedingteetering-cheeked|prominentteetering-cheeked"
    r"|lanternteetering-cheeked|ironteetering-cheeked|steelteetering-cheeked|slackteetering-cheeked"
    r"|bigswaying-cheeked|smallswaying-cheeked|longswaying-cheeked|shortswaying-cheeked"
    r"|squareswaying-cheeked|roundswaying-cheeked|pointedswaying-cheeked|strongswaying-cheeked"
    r"|weakswaying-cheeked|firmswaying-cheeked|broadswaying-cheeked|narrowswaying-cheeked"
    r"|heavyswaying-cheeked|lightswaying-cheeked|thickswaying-cheeked|thinswaying-cheeked"
    r"|wideswaying-cheeked|juttingswaying-cheeked|recedingswaying-cheeked|prominentswaying-cheeked"
    r"|lanternswaying-cheeked|ironswaying-cheeked|steelswaying-cheeked|slackswaying-cheeked"
    r"|bigrocking-cheeked|smallrocking-cheeked|longrocking-cheeked|shortrocking-cheeked"
    r"|squarerocking-cheeked|roundrocking-cheeked|pointedrocking-cheeked|strongrocking-cheeked"
    r"|weakrocking-cheeked|firmrocking-cheeked|broadrocking-cheeked|narrowrocking-cheeked"
    r"|heavyrocking-cheeked|lightrocking-cheeked|thickrocking-cheeked|thinrocking-cheeked"
    r"|widerocking-cheeked|juttingrocking-cheeked|recedingrocking-cheeked|prominentrocking-cheeked"
    r"|lanternrocking-cheeked|ironrocking-cheeked|steelrocking-cheeked|slackrocking-cheeked"
    r"|biglurching-cheeked|smalllurching-cheeked|longlurching-cheeked|shortlurching-cheeked"
    r"|squarelurching-cheeked|roundlurching-cheeked|pointedlurching-cheeked|stronglurching-cheeked"
    r"|weaklurching-cheeked|firmlurching-cheeked|broadlurching-cheeked|narrowlurching-cheeked"
    r"|heavylurching-cheeked|lightlurching-cheeked|thicklurching-cheeked|thinlurching-cheeked"
    r"|widelurching-cheeked|juttinglurching-cheeked|recedinglurching-cheeked|prominentlurching-cheeked"
    r"|lanternlurching-cheeked|ironlurching-cheeked|steellurching-cheeked|slacklurching-cheeked"
    r"|bigpitching-cheeked|smallpitching-cheeked|longpitching-cheeked|shortpitching-cheeked"
    r"|squarepitching-cheeked|roundpitching-cheeked|pointedpitching-cheeked|strongpitching-cheeked"
    r"|weakpitching-cheeked|firmpitching-cheeked|broadpitching-cheeked|narrowpitching-cheeked"
    r"|heavypitching-cheeked|lightpitching-cheeked|thickpitching-cheeked|thinpitching-cheeked"
    r"|widepitching-cheeked|juttingpitching-cheeked|recedingpitching-cheeked|prominentpitching-cheeked"
    r"|lanternpitching-cheeked|ironpitching-cheeked|steelpitching-cheeked|slackpitching-cheeked"
    r"|bigrolling-cheeked|smallrolling-cheeked|longrolling-cheeked|shortrolling-cheeked"
    r"|squarerolling-cheeked|roundrolling-cheeked|pointedrolling-cheeked|strongrolling-cheeked"
    r"|weakrolling-cheeked|firmrolling-cheeked|broadrolling-cheeked|narrowrolling-cheeked"
    r"|heavyrolling-cheeked|lightrolling-cheeked|thickrolling-cheeked|thinrolling-cheeked"
    r"|widerolling-cheeked|juttingrolling-cheeked|recedingrolling-cheeked|prominentrolling-cheeked"
    r"|lanternrolling-cheeked|ironrolling-cheeked|steelrolling-cheeked|slackrolling-cheeked"
    r"|bigtilting-cheeked|smalltilting-cheeked|longtilting-cheeked|shorttilting-cheeked"
    r"|squaretilting-cheeked|roundtilting-cheeked|pointedtilting-cheeked|strongtilting-cheeked"
    r"|weaktilting-cheeked|firmtilting-cheeked|broadtilting-cheeked|narrowtilting-cheeked"
    r"|heavytilting-cheeked|lighttilting-cheeked|thicktilting-cheeked|thintilting-cheeked"
    r"|widetilting-cheeked|juttingtilting-cheeked|recedingtilting-cheeked|prominenttilting-cheeked"
    r"|lanterntilting-cheeked|irontilting-cheeked|steeltilting-cheeked|slacktilting-cheeked"
    r"|bigswiveling-cheeked|smallswiveling-cheeked|longswiveling-cheeked|shortswiveling-cheeked"
    r"|squareswiveling-cheeked|roundswiveling-cheeked|pointedswiveling-cheeked|strongswiveling-cheeked"
    r"|weakswiveling-cheeked|firmswiveling-cheeked|broadswiveling-cheeked|narrowswiveling-cheeked"
    r"|heavyswiveling-cheeked|lightswiveling-cheeked|thickswiveling-cheeked|thinswiveling-cheeked"
    r"|wideswiveling-cheeked|juttingswiveling-cheeked|recedingswiveling-cheeked|prominentswiveling-cheeked"
    r"|lanternswiveling-cheeked|ironswiveling-cheeked|steelswiveling-cheeked|slackswiveling-cheeked"
    r"|bigturning-cheeked|smallturning-cheeked|longturning-cheeked|shortturning-cheeked"
    r"|squareturning-cheeked|roundturning-cheeked|pointedturning-cheeked|strongturning-cheeked"
    r"|weakturning-cheeked|firmturning-cheeked|broadturning-cheeked|narrowturning-cheeked"
    r"|heavyturning-cheeked|lightturning-cheeked|thickturning-cheeked|thinturning-cheeked"
    r"|wideturning-cheeked|juttingturning-cheeked|recedingturning-cheeked|prominentturning-cheeked"
    r"|lanternturning-cheeked|ironturning-cheeked|steelturning-cheeked|slackturning-cheeked"
    r"|bigtwisting-cheeked|smalltwisting-cheeked|longtwisting-cheeked|shorttwisting-cheeked"
    r"|squaretwisting-cheeked|roundtwisting-cheeked|pointedtwisting-cheeked|strongtwisting-cheeked"
    r"|weaktwisting-cheeked|firmtwisting-cheeked|broadtwisting-cheeked|narrowtwisting-cheeked"
    r"|heavytwisting-cheeked|lighttwisting-cheeked|thicktwisting-cheeked|thintwisting-cheeked"
    r"|widetwisting-cheeked|juttingtwisting-cheeked|recedingtwisting-cheeked|prominenttwisting-cheeked"
    r"|lanterntwisting-cheeked|irontwisting-cheeked|steeltwisting-cheeked|slacktwisting-cheeked"
    r"|bigrotating-cheeked|smallrotating-cheeked|longrotating-cheeked|shortrotating-cheeked"
    r"|squarerotating-cheeked|roundrotating-cheeked|pointedrotating-cheeked|strongrotating-cheeked"
    r"|weakrotating-cheeked|firmrotating-cheeked|broadrotating-cheeked|narrowrotating-cheeked"
    r"|heavyrotating-cheeked|lightrotating-cheeked|thickrotating-cheeked|thinrotating-cheeked"
    r"|widerotating-cheeked|juttingrotating-cheeked|recedingrotating-cheeked|prominentrotating-cheeked"
    r"|lanternrotating-cheeked|ironrotating-cheeked|steelrotating-cheeked|slackrotating-cheeked"
    r"|bigspinning-cheeked|smallspinning-cheeked|longspinning-cheeked|shortspinning-cheeked"
    r"|squarespinning-cheeked|roundspinning-cheeked|pointedspinning-cheeked|strongspinning-cheeked"
    r"|weakspinning-cheeked|firmspinning-cheeked|broadspinning-cheeked|narrowspinning-cheeked"
    r"|heavyspinning-cheeked|lightspinning-cheeked|thickspinning-cheeked|thinspinning-cheeked"
    r"|widespinning-cheeked|juttingspinning-cheeked|recedingspinning-cheeked|prominentspinning-cheeked"
    r"|lanternspinning-cheeked|ironspinning-cheeked|steelspinning-cheeked|slackspinning-cheeked"
    r"|bigrevolving-cheeked|smallrevolving-cheeked|longrevolving-cheeked|shortrevolving-cheeked"
    r"|squarerevolving-cheeked|roundrevolving-cheeked|pointedrevolving-cheeked|strongrevolving-cheeked"
    r"|weakrevolving-cheeked|firmrevolving-cheeked|broadrevolving-cheeked|narrowrevolving-cheeked"
    r"|heavyrevolving-cheeked|lightrevolving-cheeked|thickrevolving-cheeked|thinrevolving-cheeked"
    r"|widerevolving-cheeked|juttingrevolving-cheeked|recedingrevolving-cheeked|prominentrevolving-cheeked"
    r"|lanternrevolving-cheeked|ironrevolving-cheeked|steelrevolving-cheeked|slackrevolving-cheeked"
    r"|bigwhirling-cheeked|smallwhirling-cheeked|longwhirling-cheeked|shortwhirling-cheeked"
    r"|squarewhirling-cheeked|roundwhirling-cheeked|pointedwhirling-cheeked|strongwhirling-cheeked"
    r"|weakwhirling-cheeked|firmwhirling-cheeked|broadwhirling-cheeked|narrowwhirling-cheeked"
    r"|heavywhirling-cheeked|lightwhirling-cheeked|thickwhirling-cheeked|thinwhirling-cheeked"
    r"|widewhirling-cheeked|juttingwhirling-cheeked|recedingwhirling-cheeked|prominentwhirling-cheeked"
    r"|lanternwhirling-cheeked|ironwhirling-cheeked|steelwhirling-cheeked|slackwhirling-cheeked"
    r"|bigtwirling-cheeked|smalltwirling-cheeked|longtwirling-cheeked|shorttwirling-cheeked"
    r"|squaretwirling-cheeked|roundtwirling-cheeked|pointedtwirling-cheeked|strongtwirling-cheeked"
    r"|weaktwirling-cheeked|firmtwirling-cheeked|broadtwirling-cheeked|narrowtwirling-cheeked"
    r"|heavytwirling-cheeked|lighttwirling-cheeked|thicktwirling-cheeked|thintwirling-cheeked"
    r"|widetwirling-cheeked|juttingtwirling-cheeked|recedingtwirling-cheeked|prominenttwirling-cheeked"
    r"|lanterntwirling-cheeked|irontwirling-cheeked|steeltwirling-cheeked|slacktwirling-cheeked"
    r"|bigswirling-cheeked|smallswirling-cheeked|longswirling-cheeked|shortswirling-cheeked"
    r"|squareswirling-cheeked|roundswirling-cheeked|pointedswirling-cheeked|strongswirling-cheeked"
    r"|weakswirling-cheeked|firmswirling-cheeked|broadswirling-cheeked|narrowswirling-cheeked"
    r"|heavyswirling-cheeked|lightswirling-cheeked|thickswirling-cheeked|thinswirling-cheeked"
    r"|wideswirling-cheeked|juttingswirling-cheeked|recedingswirling-cheeked|prominentswirling-cheeked"
    r"|lanternswirling-cheeked|ironswirling-cheeked|steelswirling-cheeked|slackswirling-cheeked"
    r"|bigcircling-cheeked|smallcircling-cheeked|longcircling-cheeked|shortcircling-cheeked"
    r"|squarecircling-cheeked|roundcircling-cheeked|pointedcircling-cheeked|strongcircling-cheeked"
    r"|weakcircling-cheeked|firmcircling-cheeked|broadcircling-cheeked|narrowcircling-cheeked"
    r"|heavycircling-cheeked|lightcircling-cheeked|thickcircling-cheeked|thincircling-cheeked"
    r"|widecircling-cheeked|juttingcircling-cheeked|recedingcircling-cheeked|prominentcircling-cheeked"
    r"|lanterncircling-cheeked|ironcircling-cheeked|steelcircling-cheeked|slackcircling-cheeked"
    r"|bigorbiting-cheeked|smallorbiting-cheeked|longorbiting-cheeked|shortorbiting-cheeked"
    r"|squareorbiting-cheeked|roundorbiting-cheeked|pointedorbiting-cheeked|strongorbiting-cheeked"
    r"|weakorbiting-cheeked|firmorbiting-cheeked|broadorbiting-cheeked|narroworbiting-cheeked"
    r"|heavyorbiting-cheeked|lightorbiting-cheeked|thickorbiting-cheeked|thinorbiting-cheeked"
    r"|wideorbiting-cheeked|juttingorbiting-cheeked|recedingorbiting-cheeked|prominentorbiting-cheeked"
    r"|lanternorbiting-cheeked|ironorbiting-cheeked|steelorbiting-cheeked|slackorbiting-cheeked"
    r"|biggyrating-cheeked|smallgyrating-cheeked|longgyrating-cheeked|shortgyrating-cheeked"
    r"|squaregyrating-cheeked|roundgyrating-cheeked|pointedgyrating-cheeked|stronggyrating-cheeked"
    r"|weakgyrating-cheeked|firmgyrating-cheeked|broadgyrating-cheeked|narrowgyrating-cheeked"
    r"|heavygyrating-cheeked|lightgyrating-cheeked|thickgyrating-cheeked|thingyrating-cheeked"
    r"|widegyrating-cheeked|juttinggyrating-cheeked|recedinggyrating-cheeked|prominentgyrating-cheeked"
    r"|lanterngyrating-cheeked|irongyrating-cheeked|steelgyrating-cheeked|slackgyrating-cheeked"
    r"|bigspiraling-cheeked|smallspiraling-cheeked|longspiraling-cheeked|shortspiraling-cheeked"
    r"|squarespiraling-cheeked|roundspiraling-cheeked|pointedspiraling-cheeked|strongspiraling-cheeked"
    r"|weakspiraling-cheeked|firmspiraling-cheeked|broadspiraling-cheeked|narrowspiraling-cheeked"
    r"|heavyspiraling-cheeked|lightspiraling-cheeked|thickspiraling-cheeked|thinspiraling-cheeked"
    r"|widespiraling-cheeked|juttingspiraling-cheeked|recedingspiraling-cheeked|prominentspiraling-cheeked"
    r"|lanternspiraling-cheeked|ironspiraling-cheeked|steelspiraling-cheeked|slackspiraling-cheeked"
    r"|bigtumbling-cheeked|smalltumbling-cheeked|longtumbling-cheeked|shorttumbling-cheeked"
    r"|squaretumbling-cheeked|roundtumbling-cheeked|pointedtumbling-cheeked|strongtumbling-cheeked"
    r"|weaktumbling-cheeked|firmtumbling-cheeked|broadtumbling-cheeked|narrowtumbling-cheeked"
    r"|heavytumbling-cheeked|lighttumbling-cheeked|thicktumbling-cheeked|thintumbling-cheeked"
    r"|widetumbling-cheeked|juttingtumbling-cheeked|recedingtumbling-cheeked|prominenttumbling-cheeked"
    r"|lanterntumbling-cheeked|irontumbling-cheeked|steeltumbling-cheeked|slacktumbling-cheeked"
    r"|bigpivoting-cheeked|smallpivoting-cheeked|longpivoting-cheeked|shortpivoting-cheeked"
    r"|squarepivoting-cheeked|roundpivoting-cheeked|pointedpivoting-cheeked|strongpivoting-cheeked"
    r"|weakpivoting-cheeked|firmpivoting-cheeked|broadpivoting-cheeked|narrowpivoting-cheeked"
    r"|heavypivoting-cheeked|lightpivoting-cheeked|thickpivoting-cheeked|thinpivoting-cheeked"
    r"|widepivoting-cheeked|juttingpivoting-cheeked|recedingpivoting-cheeked|prominentpivoting-cheeked"
    r"|lanternpivoting-cheeked|ironpivoting-cheeked|steelpivoting-cheeked|slackpivoting-cheeked"
    r"|bigbobbing-cheeked|smallbobbing-cheeked|longbobbing-cheeked|shortbobbing-cheeked"
    r"|squarebobbing-cheeked|roundbobbing-cheeked|pointedbobbing-cheeked|strongbobbing-cheeked"
    r"|weakbobbing-cheeked|firmbobbing-cheeked|broadbobbing-cheeked|narrowbobbing-cheeked"
    r"|heavybobbing-cheeked|lightbobbing-cheeked|thickbobbing-cheeked|thinbobbing-cheeked"
    r"|widebobbing-cheeked|juttingbobbing-cheeked|recedingbobbing-cheeked|prominentbobbing-cheeked"
    r"|lanternbobbing-cheeked|ironbobbing-cheeked|steelbobbing-cheeked|slackbobbing-cheeked"
    r"|bignodding-cheeked|smallnodding-cheeked|longnodding-cheeked|shortnodding-cheeked"
    r"|squarenodding-cheeked|roundnodding-cheeked|pointednodding-cheeked|strongnodding-cheeked"
    r"|weaknodding-cheeked|firmnodding-cheeked|broadnodding-cheeked|narrownodding-cheeked"
    r"|heavynodding-cheeked|lightnodding-cheeked|thicknodding-cheeked|thinnodding-cheeked"
    r"|widenodding-cheeked|juttingnodding-cheeked|recedingnodding-cheeked|prominentnodding-cheeked"
    r"|lanternnodding-cheeked|ironnodding-cheeked|steelnodding-cheeked|slacknodding-cheeked"
    r"|bigdipping-cheeked|smalldipping-cheeked|longdipping-cheeked|shortdipping-cheeked"
    r"|squaredipping-cheeked|rounddipping-cheeked|pointeddipping-cheeked|strongdipping-cheeked"
    r"|weakdipping-cheeked|firmdipping-cheeked|broaddipping-cheeked|narrowdipping-cheeked"
    r"|heavydipping-cheeked|lightdipping-cheeked|thickdipping-cheeked|thindipping-cheeked"
    r"|widedipping-cheeked|juttingdipping-cheeked|recedingdipping-cheeked|prominentdipping-cheeked"
    r"|lanterndipping-cheeked|irondipping-cheeked|steeldipping-cheeked|slackdipping-cheeked"
    r"|bigleaning-cheeked|smallleaning-cheeked|longleaning-cheeked|shortleaning-cheeked"
    r"|squareleaning-cheeked|roundleaning-cheeked|pointedleaning-cheeked|strongleaning-cheeked"
    r"|weakleaning-cheeked|firmleaning-cheeked|broadleaning-cheeked|narrowleaning-cheeked"
    r"|heavyleaning-cheeked|lightleaning-cheeked|thickleaning-cheeked|thinleaning-cheeked"
    r"|wideleaning-cheeked|juttingleaning-cheeked|recedingleaning-cheeked|prominentleaning-cheeked"
    r"|lanternleaning-cheeked|ironleaning-cheeked|steelleaning-cheeked|slackleaning-cheeked"
    r"|bigbending-cheeked|smallbending-cheeked|longbending-cheeked|shortbending-cheeked"
    r"|squarebending-cheeked|roundbending-cheeked|pointedbending-cheeked|strongbending-cheeked"
    r"|weakbending-cheeked|firmbending-cheeked|broadbending-cheeked|narrowbending-cheeked"
    r"|heavybending-cheeked|lightbending-cheeked|thickbending-cheeked|thinbending-cheeked"
    r"|widebending-cheeked|juttingbending-cheeked|recedingbending-cheeked|prominentbending-cheeked"
    r"|lanternbending-cheeked|ironbending-cheeked|steelbending-cheeked|slackbending-cheeked"
    r"|bigstooping-cheeked|smallstooping-cheeked|longstooping-cheeked|shortstooping-cheeked"
    r"|squarestooping-cheeked|roundstooping-cheeked|pointedstooping-cheeked|strongstooping-cheeked"
    r"|weakstooping-cheeked|firmstooping-cheeked|broadstooping-cheeked|narrowstooping-cheeked"
    r"|heavystooping-cheeked|lightstooping-cheeked|thickstooping-cheeked|thinstooping-cheeked"
    r"|widestooping-cheeked|juttingstooping-cheeked|recedingstooping-cheeked|prominentstooping-cheeked"
    r"|lanternstooping-cheeked|ironstooping-cheeked|steelstooping-cheeked|slackstooping-cheeked"
    r"|bigsloping-cheeked|smallsloping-cheeked|longsloping-cheeked|shortsloping-cheeked"
    r"|squaresloping-cheeked|roundsloping-cheeked|pointedsloping-cheeked|strongsloping-cheeked"
    r"|weaksloping-cheeked|firmsloping-cheeked|broadsloping-cheeked|narrowsloping-cheeked"
    r"|heavysloping-cheeked|lightsloping-cheeked|thicksloping-cheeked|thinsloping-cheeked"
    r"|widesloping-cheeked|juttingsloping-cheeked|recedingsloping-cheeked|prominentsloping-cheeked"
    r"|lanternsloping-cheeked|ironsloping-cheeked|steelsloping-cheeked|slacksloping-cheeked"
    r"|bigcrouching-cheeked|smallcrouching-cheeked|longcrouching-cheeked|shortcrouching-cheeked"
    r"|squarecrouching-cheeked|roundcrouching-cheeked|pointedcrouching-cheeked|strongcrouching-cheeked"
    r"|weakcrouching-cheeked|firmcrouching-cheeked|broadcrouching-cheeked|narrowcrouching-cheeked"
    r"|heavycrouching-cheeked|lightcrouching-cheeked|thickcrouching-cheeked|thincrouching-cheeked"
    r"|widecrouching-cheeked|juttingcrouching-cheeked|recedingcrouching-cheeked|prominentcrouching-cheeked"
    r"|lanterncrouching-cheeked|ironcrouching-cheeked|steelcrouching-cheeked|slackcrouching-cheeked"
    r"|bigkneeling-cheeked|smallkneeling-cheeked|longkneeling-cheeked|shortkneeling-cheeked"
    r"|squarekneeling-cheeked|roundkneeling-cheeked|pointedkneeling-cheeked|strongkneeling-cheeked"
    r"|weakkneeling-cheeked|firmkneeling-cheeked|broadkneeling-cheeked|narrowkneeling-cheeked"
    r"|heavykneeling-cheeked|lightkneeling-cheeked|thickkneeling-cheeked|thinkneeling-cheeked"
    r"|widekneeling-cheeked|juttingkneeling-cheeked|recedingkneeling-cheeked|prominentkneeling-cheeked"
    r"|lanternkneeling-cheeked|ironkneeling-cheeked|steelkneeling-cheeked|slackkneeling-cheeked"
    r"|bigsquatting-cheeked|smallsquatting-cheeked|longsquatting-cheeked|shortsquatting-cheeked"
    r"|squaresquatting-cheeked|roundsquatting-cheeked|pointedsquatting-cheeked|strongsquatting-cheeked"
    r"|weaksquatting-cheeked|firmsquatting-cheeked|broadsquatting-cheeked|narrowsquatting-cheeked"
    r"|heavysquatting-cheeked|lightsquatting-cheeked|thicksquatting-cheeked|thinsquatting-cheeked"
    r"|widesquatting-cheeked|juttingsquatting-cheeked|recedingsquatting-cheeked|prominentsquatting-cheeked"
    r"|lanternsquatting-cheeked|ironsquatting-cheeked|steelsquatting-cheeked|slacksquatting-cheeked"
    r"|bigsitting-cheeked|smallsitting-cheeked|longsitting-cheeked|shortsitting-cheeked"
    r"|squaresitting-cheeked|roundsitting-cheeked|pointedsitting-cheeked|strongsitting-cheeked"
    r"|weaksitting-cheeked|firmsitting-cheeked|broadsitting-cheeked|narrowsitting-cheeked"
    r"|heavysitting-cheeked|lightsitting-cheeked|thicksitting-cheeked|thinsitting-cheeked"
    r"|widesitting-cheeked|juttingsitting-cheeked|recedingsitting-cheeked|prominentsitting-cheeked"
    r"|lanternsitting-cheeked|ironsitting-cheeked|steelsitting-cheeked|slacksitting-cheeked"
    r"|bigstanding-cheeked|smallstanding-cheeked|longstanding-cheeked|shortstanding-cheeked"
    r"|squarestanding-cheeked|roundstanding-cheeked|pointedstanding-cheeked|strongstanding-cheeked"
    r"|weakstanding-cheeked|firmstanding-cheeked|broadstanding-cheeked|narrowstanding-cheeked"
    r"|heavystanding-cheeked|lightstanding-cheeked|thickstanding-cheeked|thinstanding-cheeked"
    r"|widestanding-cheeked|juttingstanding-cheeked|recedingstanding-cheeked|prominentstanding-cheeked"
    r"|lanternstanding-cheeked|ironstanding-cheeked|steelstanding-cheeked|slackstanding-cheeked"
    r"|biglying-cheeked|smalllying-cheeked|longlying-cheeked|shortlying-cheeked"
    r"|squarelying-cheeked|roundlying-cheeked|pointedlying-cheeked|stronglying-cheeked"
    r"|weaklying-cheeked|firmlying-cheeked|broadlying-cheeked|narrowlying-cheeked"
    r"|heavylying-cheeked|lightlying-cheeked|thicklying-cheeked|thinlying-cheeked"
    r"|widelying-cheeked|juttinglying-cheeked|recedinglying-cheeked|prominentlying-cheeked"
    r"|lanternlying-cheeked|ironlying-cheeked|steellying-cheeked|slacklying-cheeked"
    r"|bigreclining-cheeked|smallreclining-cheeked|longreclining-cheeked|shortreclining-cheeked"
    r"|squarereclining-cheeked|roundreclining-cheeked|pointedreclining-cheeked|strongreclining-cheeked"
    r"|weakreclining-cheeked|firmreclining-cheeked|broadreclining-cheeked|narrowreclining-cheeked"
    r"|heavyreclining-cheeked|lightreclining-cheeked|thickreclining-cheeked|thinreclining-cheeked"
    r"|widereclining-cheeked|juttingreclining-cheeked|recedingreclining-cheeked|prominentreclining-cheeked"
    r"|lanternreclining-cheeked|ironreclining-cheeked|steelreclining-cheeked|slackreclining-cheeked"
    r"|bighunching-cheeked|smallhunching-cheeked|longhunching-cheeked|shorthunching-cheeked"
    r"|squarehunching-cheeked|roundhunching-cheeked|pointedhunching-cheeked|stronghunching-cheeked"
    r"|weakhunching-cheeked|firmhunching-cheeked|broadhunching-cheeked|narrowhunching-cheeked"
    r"|heavyhunching-cheeked|lighthunching-cheeked|thickhunching-cheeked|thinhunching-cheeked"
    r"|widehunching-cheeked|juttinghunching-cheeked|recedinghunching-cheeked|prominenthunching-cheeked"
    r"|lanternhunching-cheeked|ironhunching-cheeked|steelhunching-cheeked|slackhunching-cheeked"
    r"|bigperching-cheeked|smallperching-cheeked|longperching-cheeked|shortperching-cheeked"
    r"|squareperching-cheeked|roundperching-cheeked|pointedperching-cheeked|strongperching-cheeked"
    r"|weakperching-cheeked|firmperching-cheeked|broadperching-cheeked|narrowperching-cheeked"
    r"|heavyperching-cheeked|lightperching-cheeked|thickperching-cheeked|thinperching-cheeked"
    r"|wideperching-cheeked|juttingperching-cheeked|recedingperching-cheeked|prominentperching-cheeked"
    r"|lanternperching-cheeked|ironperching-cheeked|steelperching-cheeked|slackperching-cheeked"
    r"|bigbowing-cheeked|smallbowing-cheeked|longbowing-cheeked|shortbowing-cheeked"
    r"|squarebowing-cheeked|roundbowing-cheeked|pointedbowing-cheeked|strongbowing-cheeked"
    r"|weakbowing-cheeked|firmbowing-cheeked|broadbowing-cheeked|narrowbowing-cheeked"
    r"|heavybowing-cheeked|lightbowing-cheeked|thickbowing-cheeked|thinbowing-cheeked"
    r"|widebowing-cheeked|juttingbowing-cheeked|recedingbowing-cheeked|prominentbowing-cheeked"
    r"|lanternbowing-cheeked|ironbowing-cheeked|steelbowing-cheeked|slackbowing-cheeked"
    r"|bigcurtsying-cheeked|smallcurtsying-cheeked|longcurtsying-cheeked|shortcurtsying-cheeked"
    r"|squarecurtsying-cheeked|roundcurtsying-cheeked|pointedcurtsying-cheeked|strongcurtsying-cheeked"
    r"|weakcurtsying-cheeked|firmcurtsying-cheeked|broadcurtsying-cheeked|narrowcurtsying-cheeked"
    r"|heavycurtsying-cheeked|lightcurtsying-cheeked|thickcurtsying-cheeked|thincurtsying-cheeked"
    r"|widecurtsying-cheeked|juttingcurtsying-cheeked|recedingcurtsying-cheeked|prominentcurtsying-cheeked"
    r"|lanterncurtsying-cheeked|ironcurtsying-cheeked|steelcurtsying-cheeked|slackcurtsying-cheeked"
    r"|bigfacing-cheeked|smallfacing-cheeked|longfacing-cheeked|shortfacing-cheeked"
    r"|squarefacing-cheeked|roundfacing-cheeked|pointedfacing-cheeked|strongfacing-cheeked"
    r"|weakfacing-cheeked|firmfacing-cheeked|broadfacing-cheeked|narrowfacing-cheeked"
    r"|heavyfacing-cheeked|lightfacing-cheeked|thickfacing-cheeked|thinfacing-cheeked"
    r"|widefacing-cheeked|juttingfacing-cheeked|recedingfacing-cheeked|prominentfacing-cheeked"
    r"|lanternfacing-cheeked|ironfacing-cheeked|steelfacing-cheeked|slackfacing-cheeked"
    r"|bigsmiling-cheeked|smallsmiling-cheeked|longsmiling-cheeked|shortsmiling-cheeked"
    r"|squaresmiling-cheeked|roundsmiling-cheeked|pointedsmiling-cheeked|strongsmiling-cheeked"
    r"|weaksmiling-cheeked|firmsmiling-cheeked|broadsmiling-cheeked|narrowsmiling-cheeked"
    r"|heavysmiling-cheeked|lightsmiling-cheeked|thicksmiling-cheeked|thinsmiling-cheeked"
    r"|widesmiling-cheeked|juttingsmiling-cheeked|recedingsmiling-cheeked|prominentsmiling-cheeked"
    r"|lanternsmiling-cheeked|ironsmiling-cheeked|steelsmiling-cheeked|slacksmiling-cheeked"
    r"|biggrinning-cheeked|smallgrinning-cheeked|longgrinning-cheeked|shortgrinning-cheeked"
    r"|squaregrinning-cheeked|roundgrinning-cheeked|pointedgrinning-cheeked|stronggrinning-cheeked"
    r"|weakgrinning-cheeked|firmgrinning-cheeked|broadgrinning-cheeked|narrowgrinning-cheeked"
    r"|heavygrinning-cheeked|lightgrinning-cheeked|thickgrinning-cheeked|thingrinning-cheeked"
    r"|widegrinning-cheeked|juttinggrinning-cheeked|recedinggrinning-cheeked|prominentgrinning-cheeked"
    r"|lanterngrinning-cheeked|irongrinning-cheeked|steelgrinning-cheeked|slackgrinning-cheeked"
    r"|biglaughing-cheeked|smalllaughing-cheeked|longlaughing-cheeked|shortlaughing-cheeked"
    r"|squarelaughing-cheeked|roundlaughing-cheeked|pointedlaughing-cheeked|stronglaughing-cheeked"
    r"|weaklaughing-cheeked|firmlaughing-cheeked|broadlaughing-cheeked|narrowlaughing-cheeked"
    r"|heavylaughing-cheeked|lightlaughing-cheeked|thicklaughing-cheeked|thinlaughing-cheeked"
    r"|widelaughing-cheeked|juttinglaughing-cheeked|recedinglaughing-cheeked|prominentlaughing-cheeked"
    r"|lanternlaughing-cheeked|ironlaughing-cheeked|steellaughing-cheeked|slacklaughing-cheeked"
    r"|bigfrowning-cheeked|smallfrowning-cheeked|longfrowning-cheeked|shortfrowning-cheeked"
    r"|squarefrowning-cheeked|roundfrowning-cheeked|pointedfrowning-cheeked|strongfrowning-cheeked"
    r"|weakfrowning-cheeked|firmfrowning-cheeked|broadfrowning-cheeked|narrowfrowning-cheeked"
    r"|heavyfrowning-cheeked|lightfrowning-cheeked|thickfrowning-cheeked|thinfrowning-cheeked"
    r"|widefrowning-cheeked|juttingfrowning-cheeked|recedingfrowning-cheeked|prominentfrowning-cheeked"
    r"|lanternfrowning-cheeked|ironfrowning-cheeked|steelfrowning-cheeked|slackfrowning-cheeked"
    r"|bigscowling-cheeked|smallscowling-cheeked|longscowling-cheeked|shortscowling-cheeked"
    r"|squarescowling-cheeked|roundscowling-cheeked|pointedscowling-cheeked|strongscowling-cheeked"
    r"|weakscowling-cheeked|firmscowling-cheeked|broadscowling-cheeked|narrowscowling-cheeked"
    r"|heavyscowling-cheeked|lightscowling-cheeked|thickscowling-cheeked|thinscowling-cheeked"
    r"|widescowling-cheeked|juttingscowling-cheeked|recedingscowling-cheeked|prominentscowling-cheeked"
    r"|lanternscowling-cheeked|ironscowling-cheeked|steelscowling-cheeked|slackscowling-cheeked"
    r"|bigpouting-cheeked|smallpouting-cheeked|longpouting-cheeked|shortpouting-cheeked"
    r"|squarepouting-cheeked|roundpouting-cheeked|pointedpouting-cheeked|strongpouting-cheeked"
    r"|weakpouting-cheeked|firmpouting-cheeked|broadpouting-cheeked|narrowpouting-cheeked"
    r"|heavypouting-cheeked|lightpouting-cheeked|thickpouting-cheeked|thinpouting-cheeked"
    r"|widepouting-cheeked|juttingpouting-cheeked|recedingpouting-cheeked|prominentpouting-cheeked"
    r"|lanternpouting-cheeked|ironpouting-cheeked|steelpouting-cheeked|slackpouting-cheeked"
    r"|bigsmirking-cheeked|smallsmirking-cheeked|longsmirking-cheeked|shortsmirking-cheeked"
    r"|squaresmirking-cheeked|roundsmirking-cheeked|pointedsmirking-cheeked|strongsmirking-cheeked"
    r"|weaksmirking-cheeked|firmsmirking-cheeked|broadsmirking-cheeked|narrowsmirking-cheeked"
    r"|heavysmirking-cheeked|lightsmirking-cheeked|thicksmirking-cheeked|thinsmirking-cheeked"
    r"|widesmirking-cheeked|juttingsmirking-cheeked|recedingsmirking-cheeked|prominentsmirking-cheeked"
    r"|lanternsmirking-cheeked|ironsmirking-cheeked|steelsmirking-cheeked|slacksmirking-cheeked"
    r"|bigwinking-cheeked|smallwinking-cheeked|longwinking-cheeked|shortwinking-cheeked"
    r"|squarewinking-cheeked|roundwinking-cheeked|pointedwinking-cheeked|strongwinking-cheeked"
    r"|weakwinking-cheeked|firmwinking-cheeked|broadwinking-cheeked|narrowwinking-cheeked"
    r"|heavywinking-cheeked|lightwinking-cheeked|thickwinking-cheeked|thinwinking-cheeked"
    r"|widewinking-cheeked|juttingwinking-cheeked|recedingwinking-cheeked|prominentwinking-cheeked"
    r"|lanternwinking-cheeked|ironwinking-cheeked|steelwinking-cheeked|slackwinking-cheeked"
    r"|bigblushing-cheeked|smallblushing-cheeked|longblushing-cheeked|shortblushing-cheeked"
    r"|squareblushing-cheeked|roundblushing-cheeked|pointedblushing-cheeked|strongblushing-cheeked"
    r"|weakblushing-cheeked|firmblushing-cheeked|broadblushing-cheeked|narrowblushing-cheeked"
    r"|heavyblushing-cheeked|lightblushing-cheeked|thickblushing-cheeked|thinblushing-cheeked"
    r"|wideblushing-cheeked|juttingblushing-cheeked|recedingblushing-cheeked|prominentblushing-cheeked"
    r"|lanternblushing-cheeked|ironblushing-cheeked|steelblushing-cheeked|slackblushing-cheeked"
    r"|bigsleepy-cheeked|smallsleepy-cheeked|longsleepy-cheeked|shortsleepy-cheeked"
    r"|squaresleepy-cheeked|roundsleepy-cheeked|pointedsleepy-cheeked|strongsleepy-cheeked"
    r"|weaksleepy-cheeked|firmsleepy-cheeked|broadsleepy-cheeked|narrowsleepy-cheeked"
    r"|heavysleepy-cheeked|lightsleepy-cheeked|thicksleepy-cheeked|thinsleepy-cheeked"
    r"|widesleepy-cheeked|juttingsleepy-cheeked|recedingsleepy-cheeked|prominentsleepy-cheeked"
    r"|lanternsleepy-cheeked|ironsleepy-cheeked|steelsleepy-cheeked|slacksleepy-cheeked"
    r"|bigyawning-cheeked|smallyawning-cheeked|longyawning-cheeked|shortyawning-cheeked"
    r"|squareyawning-cheeked|roundyawning-cheeked|pointedyawning-cheeked|strongyawning-cheeked"
    r"|weakyawning-cheeked|firmyawning-cheeked|broadyawning-cheeked|narrowyawning-cheeked"
    r"|heavyyawning-cheeked|lightyawning-cheeked|thickyawning-cheeked|thinyawning-cheeked"
    r"|wideyawning-cheeked|juttingyawning-cheeked|recedingyawning-cheeked|prominentyawning-cheeked"
    r"|lanternyawning-cheeked|ironyawning-cheeked|steelyawning-cheeked|slackyawning-cheeked"
    r"|bigdrowsy-cheeked|smalldrowsy-cheeked|longdrowsy-cheeked|shortdrowsy-cheeked"
    r"|squaredrowsy-cheeked|rounddrowsy-cheeked|pointeddrowsy-cheeked|strongdrowsy-cheeked"
    r"|weakdrowsy-cheeked|firmdrowsy-cheeked|broaddrowsy-cheeked|narrowdrowsy-cheeked"
    r"|heavydrowsy-cheeked|lightdrowsy-cheeked|thickdrowsy-cheeked|thindrowsy-cheeked"
    r"|widedrowsy-cheeked|juttingdrowsy-cheeked|recedingdrowsy-cheeked|prominentdrowsy-cheeked"
    r"|lanterndrowsy-cheeked|irondrowsy-cheeked|steeldrowsy-cheeked|slackdrowsy-cheeked"
    r"|bigsnoozing-cheeked|smallsnoozing-cheeked|longsnoozing-cheeked|shortsnoozing-cheeked"
    r"|squaresnoozing-cheeked|roundsnoozing-cheeked|pointedsnoozing-cheeked|strongsnoozing-cheeked"
    r"|weaksnoozing-cheeked|firmsnoozing-cheeked|broadsnoozing-cheeked|narrowsnoozing-cheeked"
    r"|heavysnoozing-cheeked|lightsnoozing-cheeked|thicksnoozing-cheeked|thinsnoozing-cheeked"
    r"|widesnoozing-cheeked|juttingsnoozing-cheeked|recedingsnoozing-cheeked|prominentsnoozing-cheeked"
    r"|lanternsnoozing-cheeked|ironsnoozing-cheeked|steelsnoozing-cheeked"
    r"|slacksnoozing-cheeked"
    r"|bigdozing-cheeked|smalldozing-cheeked|longdozing-cheeked|shortdozing-cheeked"
    r"|squaredozing-cheeked|rounddozing-cheeked|pointeddozing-cheeked|strongdozing-cheeked"
    r"|weakdozing-cheeked|firmdozing-cheeked|broaddozing-cheeked|narrowdozing-cheeked"
    r"|heavydozing-cheeked|lightdozing-cheeked|thickdozing-cheeked|thindozing-cheeked"
    r"|widedozing-cheeked|juttingdozing-cheeked|recedingdozing-cheeked|prominentdozing-cheeked"
    r"|lanterndozing-cheeked|irondozing-cheeked|steeldozing-cheeked|slackdozing-cheeked"
    r"|bigsnoring-cheeked|smallsnoring-cheeked|longsnoring-cheeked|shortsnoring-cheeked"
    r"|squaresnoring-cheeked|roundsnoring-cheeked|pointedsnoring-cheeked|strongsnoring-cheeked"
    r"|weaksnoring-cheeked|firmsnoring-cheeked|broadsnoring-cheeked|narrowsnoring-cheeked"
    r"|heavysnoring-cheeked|lightsnoring-cheeked|thicksnoring-cheeked|thinsnoring-cheeked"
    r"|widesnoring-cheeked|juttingsnoring-cheeked|recedingsnoring-cheeked|prominentsnoring-cheeked"
    r"|lanternsnoring-cheeked|ironsnoring-cheeked|steelsnoring-cheeked|slacksnoring-cheeked"
    r"|bigresting-cheeked|smallresting-cheeked|longresting-cheeked|shortresting-cheeked"
    r"|squareresting-cheeked|roundresting-cheeked|pointedresting-cheeked|strongresting-cheeked"
    r"|weakresting-cheeked|firmresting-cheeked|broadresting-cheeked|narrowresting-cheeked"
    r"|heavyresting-cheeked|lightresting-cheeked|thickresting-cheeked|thinresting-cheeked"
    r"|wideresting-cheeked|juttingresting-cheeked|recedingresting-cheeked|prominentresting-cheeked"
    r"|lanternresting-cheeked|ironresting-cheeked|steelresting-cheeked|slackresting-cheeked"
    r"|bigdreaming-cheeked|smalldreaming-cheeked|longdreaming-cheeked|shortdreaming-cheeked"
    r"|squaredreaming-cheeked|rounddreaming-cheeked|pointeddreaming-cheeked|strongdreaming-cheeked"
    r"|weakdreaming-cheeked|firmdreaming-cheeked|broaddreaming-cheeked|narrowdreaming-cheeked"
    r"|heavydreaming-cheeked|lightdreaming-cheeked|thickdreaming-cheeked|thindreaming-cheeked"
    r"|widedreaming-cheeked|juttingdreaming-cheeked|recedingdreaming-cheeked|prominentdreaming-cheeked"
    r"|lanterndreaming-cheeked|irondreaming-cheeked|steeldreaming-cheeked|slackdreaming-cheeked"
    r"|bignapping-cheeked|smallnapping-cheeked|longnapping-cheeked|shortnapping-cheeked"
    r"|squarenapping-cheeked|roundnapping-cheeked|pointednapping-cheeked|strongnapping-cheeked"
    r"|weaknapping-cheeked|firmnapping-cheeked|broadnapping-cheeked|narrownapping-cheeked"
    r"|heavynapping-cheeked|lightnapping-cheeked|thicknapping-cheeked|thinnapping-cheeked"
    r"|widenapping-cheeked|juttingnapping-cheeked|recedingnapping-cheeked|prominentnapping-cheeked"
    r"|lanternnapping-cheeked|ironnapping-cheeked|steelnapping-cheeked|slacknapping-cheeked"
    r"|bigslumbering-cheeked|smallslumbering-cheeked|longslumbering-cheeked|shortslumbering-cheeked"
    r"|squareslumbering-cheeked|roundslumbering-cheeked|pointedslumbering-cheeked|strongslumbering-cheeked"
    r"|weakslumbering-cheeked|firmslumbering-cheeked|broadslumbering-cheeked|narrowslumbering-cheeked"
    r"|heavyslumbering-cheeked|lightslumbering-cheeked|thickslumbering-cheeked|thinslumbering-cheeked"
    r"|wideslumbering-cheeked|juttingslumbering-cheeked|recedingslumbering-cheeked|prominentslumbering-cheeked"
    r"|lanternslumbering-cheeked|ironslumbering-cheeked|steelslumbering-cheeked|slackslumbering-cheeked"
    r"|bigsleeping-cheeked|smallsleeping-cheeked|longsleeping-cheeked|shortsleeping-cheeked"
    r"|squaresleeping-cheeked|roundsleeping-cheeked|pointedsleeping-cheeked|strongsleeping-cheeked"
    r"|weaksleeping-cheeked|firmsleeping-cheeked|broadsleeping-cheeked|narrowsleeping-cheeked"
    r"|heavysleeping-cheeked|lightsleeping-cheeked|thicksleeping-cheeked|thinsleeping-cheeked"
    r"|widesleeping-cheeked|juttingsleeping-cheeked|recedingsleeping-cheeked|prominentsleeping-cheeked"
    r"|lanternsleeping-cheeked|ironsleeping-cheeked|steelsleeping-cheeked|slacksleeping-cheeked"
    r"|bigwaking-cheeked|smallwaking-cheeked|longwaking-cheeked|shortwaking-cheeked"
    r"|squarewaking-cheeked|roundwaking-cheeked|pointedwaking-cheeked|strongwaking-cheeked"
    r"|weakwaking-cheeked|firmwaking-cheeked|broadwaking-cheeked|narrowwaking-cheeked"
    r"|heavywaking-cheeked|lightwaking-cheeked|thickwaking-cheeked|thinwaking-cheeked"
    r"|widewaking-cheeked|juttingwaking-cheeked|recedingwaking-cheeked|prominentwaking-cheeked"
    r"|lanternwaking-cheeked|ironwaking-cheeked|steelwaking-cheeked|slackwaking-cheeked"
    r"|bigstirring-cheeked|smallstirring-cheeked|longstirring-cheeked|shortstirring-cheeked"
    r"|squarestirring-cheeked|roundstirring-cheeked|pointedstirring-cheeked|strongstirring-cheeked"
    r"|weakstirring-cheeked|firmstirring-cheeked|broadstirring-cheeked|narrowstirring-cheeked"
    r"|heavystirring-cheeked|lightstirring-cheeked|thickstirring-cheeked|thinstirring-cheeked"
    r"|widestirring-cheeked|juttingstirring-cheeked|recedingstirring-cheeked|prominentstirring-cheeked"
    r"|lanternstirring-cheeked|ironstirring-cheeked|steelstirring-cheeked|slackstirring-cheeked"
    r"|bigawaking-cheeked|smallawaking-cheeked|longawaking-cheeked|shortawaking-cheeked"
    r"|squareawaking-cheeked|roundawaking-cheeked|pointedawaking-cheeked|strongawaking-cheeked"
    r"|weakawaking-cheeked|firmawaking-cheeked|broadawaking-cheeked|narrowawaking-cheeked"
    r"|heavyawaking-cheeked|lightawaking-cheeked|thickawaking-cheeked|thinawaking-cheeked"
    r"|wideawaking-cheeked|juttingawaking-cheeked|recedingawaking-cheeked|prominentawaking-cheeked"
    r"|lanternawaking-cheeked|ironawaking-cheeked|steelawaking-cheeked|slackawaking-cheeked"
    r"|bigrousing-cheeked|smallrousing-cheeked|longrousing-cheeked|shortrousing-cheeked"
    r"|squarerousing-cheeked|roundrousing-cheeked|pointedrousing-cheeked|strongrousing-cheeked"
    r"|weakrousing-cheeked|firmrousing-cheeked|broadrousing-cheeked|narrowrousing-cheeked"
    r"|heavyrousing-cheeked|lightrousing-cheeked|thickrousing-cheeked|thinrousing-cheeked"
    r"|widerousing-cheeked|juttingrousing-cheeked|recedingrousing-cheeked|prominentrousing-cheeked"
    r"|lanternrousing-cheeked|ironrousing-cheeked|steelrousing-cheeked|slackrousing-cheeked"
    r"|bigarousing-cheeked|smallarousing-cheeked|longarousing-cheeked|shortarousing-cheeked"
    r"|squarearousing-cheeked|roundarousing-cheeked|pointedarousing-cheeked|strongarousing-cheeked"
    r"|weakarousing-cheeked|firmarousing-cheeked|broadarousing-cheeked|narrowarousing-cheeked"
    r"|heavyarousing-cheeked|lightarousing-cheeked|thickarousing-cheeked|thinarousing-cheeked"
    r"|widearousing-cheeked|juttingarousing-cheeked|recedingarousing-cheeked|prominentarousing-cheeked"
    r"|lanternarousing-cheeked|ironarousing-cheeked|steelarousing-cheeked|slackarousing-cheeked"
    r"|bigreviving-cheeked|smallreviving-cheeked|longreviving-cheeked|shortreviving-cheeked"
    r"|squarereviving-cheeked|roundreviving-cheeked|pointedreviving-cheeked|strongreviving-cheeked"
    r"|weakreviving-cheeked|firmreviving-cheeked|broadreviving-cheeked|narrowreviving-cheeked"
    r"|heavyreviving-cheeked|lightreviving-cheeked|thickreviving-cheeked|thinreviving-cheeked"
    r"|widereviving-cheeked|juttingreviving-cheeked|recedingreviving-cheeked|prominentreviving-cheeked"
    r"|lanternreviving-cheeked|ironreviving-cheeked|steelreviving-cheeked|slackreviving-cheeked"
    r"|bigawakening-cheeked|smallawakening-cheeked|longawakening-cheeked|shortawakening-cheeked"
    r"|squareawakening-cheeked|roundawakening-cheeked|pointedawakening-cheeked|strongawakening-cheeked"
    r"|weakawakening-cheeked|firmawakening-cheeked|broadawakening-cheeked|narrowawakening-cheeked"
    r"|heavyawakening-cheeked|lightawakening-cheeked|thickawakening-cheeked|thinawakening-cheeked"
    r"|wideawakening-cheeked|juttingawakening-cheeked|recedingawakening-cheeked|prominentawakening-cheeked"
    r"|lanternawakening-cheeked|ironawakening-cheeked|steelawakening-cheeked|slackawakening-cheeked"
    r"|bigreawakening-cheeked|smallreawakening-cheeked|longreawakening-cheeked|shortreawakening-cheeked"
    r"|squarereawakening-cheeked|roundreawakening-cheeked|pointedreawakening-cheeked|strongreawakening-cheeked"
    r"|weakreawakening-cheeked|firmreawakening-cheeked|broadreawakening-cheeked|narrowreawakening-cheeked"
    r"|heavyreawakening-cheeked|lightreawakening-cheeked|thickreawakening-cheeked|thinreawakening-cheeked"
    r"|widereawakening-cheeked|juttingreawakening-cheeked|recedingreawakening-cheeked|prominentreawakening-cheeked"
    r"|lanternreawakening-cheeked|ironreawakening-cheeked|steelreawakening-cheeked|slackreawakening-cheeked"
    r"|bigresuscitating-cheeked|smallresuscitating-cheeked|longresuscitating-cheeked|shortresuscitating-cheeked"
    r"|squareresuscitating-cheeked|roundresuscitating-cheeked|pointedresuscitating-cheeked|strongresuscitating-cheeked"
    r"|weakresuscitating-cheeked|firmresuscitating-cheeked|broadresuscitating-cheeked|narrowresuscitating-cheeked"
    r"|heavyresuscitating-cheeked|lightresuscitating-cheeked|thickresuscitating-cheeked|thinresuscitating-cheeked"
    r"|wideresuscitating-cheeked|juttingresuscitating-cheeked|recedingresuscitating-cheeked|prominentresuscitating-cheeked"
    r"|lanternresuscitating-cheeked|ironresuscitating-cheeked|steelresuscitating-cheeked|slackresuscitating-cheeked"
    r"|bigresurrecting-cheeked|smallresurrecting-cheeked|longresurrecting-cheeked|shortresurrecting-cheeked"
    r"|squareresurrecting-cheeked|roundresurrecting-cheeked|pointedresurrecting-cheeked|strongresurrecting-cheeked"
    r"|weakresurrecting-cheeked|firmresurrecting-cheeked|broadresurrecting-cheeked|narrowresurrecting-cheeked"
    r"|heavyresurrecting-cheeked|lightresurrecting-cheeked|thickresurrecting-cheeked|thinresurrecting-cheeked"
    r"|wideresurrecting-cheeked|juttingresurrecting-cheeked|recedingresurrecting-cheeked|prominentresurrecting-cheeked"
    r"|lanternresurrecting-cheeked|ironresurrecting-cheeked|steelresurrecting-cheeked|slackresurrecting-cheeked"
    r"|bigreborn-cheeked|smallreborn-cheeked|longreborn-cheeked|shortreborn-cheeked"
    r"|squarereborn-cheeked|roundreborn-cheeked|pointedreborn-cheeked|strongreborn-cheeked"
    r"|weakreborn-cheeked|firmreborn-cheeked|broadreborn-cheeked|narrowreborn-cheeked"
    r"|heavyreborn-cheeked|lightreborn-cheeked|thickreborn-cheeked|thinreborn-cheeked"
    r"|widereborn-cheeked|juttingreborn-cheeked|recedingreborn-cheeked|prominentreborn-cheeked"
    r"|lanternreborn-cheeked|ironreborn-cheeked|steelreborn-cheeked|slackreborn-cheeked"
    r"|bigrevived-cheeked|smallrevived-cheeked|longrevived-cheeked|shortrevived-cheeked"
    r"|squarerevived-cheeked|roundrevived-cheeked|pointedrevived-cheeked|strongrevived-cheeked"
    r"|weakrevived-cheeked|firmrevived-cheeked|broadrevived-cheeked|narrowrevived-cheeked"
    r"|heavyrevived-cheeked|lightrevived-cheeked|thickrevived-cheeked|thinrevived-cheeked"
    r"|widerevived-cheeked|juttingrevived-cheeked|recedingrevived-cheeked|prominentrevived-cheeked"
    r"|lanternrevived-cheeked|ironrevived-cheeked|steelrevived-cheeked|slackrevived-cheeked"
    r"|bigreincarnated-cheeked|smallreincarnated-cheeked|longreincarnated-cheeked|shortreincarnated-cheeked"
    r"|squarereincarnated-cheeked|roundreincarnated-cheeked|pointedreincarnated-cheeked|strongreincarnated-cheeked"
    r"|weakreincarnated-cheeked|firmreincarnated-cheeked|broadreincarnated-cheeked|narrowreincarnated-cheeked"
    r"|heavyreincarnated-cheeked|lightreincarnated-cheeked|thickreincarnated-cheeked|thinreincarnated-cheeked"
    r"|widereincarnated-cheeked|juttingreincarnated-cheeked|recedingreincarnated-cheeked|prominentreincarnated-cheeked"
    r"|lanternreincarnated-cheeked|ironreincarnated-cheeked|steelreincarnated-cheeked|slackreincarnated-cheeked"
    r"|bigresurrected-cheeked|smallresurrected-cheeked|longresurrected-cheeked|shortresurrected-cheeked"
    r"|squareresurrected-cheeked|roundresurrected-cheeked|pointedresurrected-cheeked|strongresurrected-cheeked"
    r"|weakresurrected-cheeked|firmresurrected-cheeked|broadresurrected-cheeked|narrowresurrected-cheeked"
    r"|heavyresurrected-cheeked|lightresurrected-cheeked|thickresurrected-cheeked|thinresurrected-cheeked"
    r"|wideresurrected-cheeked|juttingresurrected-cheeked|recedingresurrected-cheeked|prominentresurrected-cheeked"
    r"|lanternresurrected-cheeked|ironresurrected-cheeked|steelresurrected-cheeked|slackresurrected-cheeked"
    r"|bigreanimated-cheeked|smallreanimated-cheeked|longreanimated-cheeked|shortreanimated-cheeked"
    r"|squarereanimated-cheeked|roundreanimated-cheeked|pointedreanimated-cheeked|strongreanimated-cheeked"
    r"|weakreanimated-cheeked|firmreanimated-cheeked|broadreanimated-cheeked|narrowreanimated-cheeked"
    r"|heavyreanimated-cheeked|lightreanimated-cheeked|thickreanimated-cheeked|thinreanimated-cheeked"
    r"|widereanimated-cheeked|juttingreanimated-cheeked|recedingreanimated-cheeked|prominentreanimated-cheeked"
    r"|lanternreanimated-cheeked|ironreanimated-cheeked|steelreanimated-cheeked|slackreanimated-cheeked"
    r"|bigregenerated-cheeked|smallregenerated-cheeked|longregenerated-cheeked|shortregenerated-cheeked"
    r"|squareregenerated-cheeked|roundregenerated-cheeked|pointedregenerated-cheeked|strongregenerated-cheeked"
    r"|weakregenerated-cheeked|firmregenerated-cheeked|broadregenerated-cheeked|narrowregenerated-cheeked"
    r"|heavyregenerated-cheeked|lightregenerated-cheeked|thickregenerated-cheeked|thinregenerated-cheeked"
    r"|wideregenerated-cheeked|juttingregenerated-cheeked|recedingregenerated-cheeked|prominentregenerated-cheeked"
    r"|lanternregenerated-cheeked|ironregenerated-cheeked|steelregenerated-cheeked|slackregenerated-cheeked"
    r"|bigrenewed-cheeked|smallrenewed-cheeked|longrenewed-cheeked|shortrenewed-cheeked"
    r"|squarerenewed-cheeked|roundrenewed-cheeked|pointedrenewed-cheeked|strongrenewed-cheeked"
    r"|weakrenewed-cheeked|firmrenewed-cheeked|broadrenewed-cheeked|narrowrenewed-cheeked"
    r"|heavyrenewed-cheeked|lightrenewed-cheeked|thickrenewed-cheeked|thinrenewed-cheeked"
    r"|widerenewed-cheeked|juttingrenewed-cheeked|recedingrenewed-cheeked|prominentrenewed-cheeked"
    r"|lanternrenewed-cheeked|ironrenewed-cheeked|steelrenewed-cheeked|slackrenewed-cheeked"
    r"|bigrestored-cheeked|smallrestored-cheeked|longrestored-cheeked|shortrestored-cheeked"
    r"|squarerestored-cheeked|roundrestored-cheeked|pointedrestored-cheeked|strongrestored-cheeked"
    r"|weakrestored-cheeked|firmrestored-cheeked|broadrestored-cheeked|narrowrestored-cheeked"
    r"|heavyrestored-cheeked|lightrestored-cheeked|thickrestored-cheeked|thinrestored-cheeked"
    r"|widerestored-cheeked|juttingrestored-cheeked|recedingrestored-cheeked|prominentrestored-cheeked"
    r"|lanternrestored-cheeked|ironrestored-cheeked|steelrestored-cheeked|slackrestored-cheeked"
    r"|bigrevitalized-cheeked|smallrevitalized-cheeked|longrevitalized-cheeked|shortrevitalized-cheeked"
    r"|squarerevitalized-cheeked|roundrevitalized-cheeked|pointedrevitalized-cheeked|strongrevitalized-cheeked"
    r"|weakrevitalized-cheeked|firmrevitalized-cheeked|broadrevitalized-cheeked|narrowrevitalized-cheeked"
    r"|heavyrevitalized-cheeked|lightrevitalized-cheeked|thickrevitalized-cheeked|thinrevitalized-cheeked"
    r"|widerevitalized-cheeked|juttingrevitalized-cheeked|recedingrevitalized-cheeked|prominentrevitalized-cheeked"
    r"|lanternrevitalized-cheeked|ironrevitalized-cheeked|steelrevitalized-cheeked|slackrevitalized-cheeked"
    r"|bigrefreshed-cheeked|smallrefreshed-cheeked|longrefreshed-cheeked|shortrefreshed-cheeked"
    r"|squarerefreshed-cheeked|roundrefreshed-cheeked|pointedrefreshed-cheeked|strongrefreshed-cheeked"
    r"|weakrefreshed-cheeked|firmrefreshed-cheeked|broadrefreshed-cheeked|narrowrefreshed-cheeked"
    r"|heavyrefreshed-cheeked|lightrefreshed-cheeked|thickrefreshed-cheeked|thinrefreshed-cheeked"
    r"|widerefreshed-cheeked|juttingrefreshed-cheeked|recedingrefreshed-cheeked|prominentrefreshed-cheeked"
    r"|lanternrefreshed-cheeked|ironrefreshed-cheeked|steelrefreshed-cheeked|slackrefreshed-cheeked"
    r"|bigrejuvenated-cheeked|smallrejuvenated-cheeked|longrejuvenated-cheeked|shortrejuvenated-cheeked"
    r"|squarerejuvenated-cheeked|roundrejuvenated-cheeked|pointedrejuvenated-cheeked|strongrejuvenated-cheeked"
    r"|weakrejuvenated-cheeked|firmrejuvenated-cheeked|broadrejuvenated-cheeked|narrowrejuvenated-cheeked"
    r"|heavyrejuvenated-cheeked|lightrejuvenated-cheeked|thickrejuvenated-cheeked|thinrejuvenated-cheeked"
    r"|widerejuvenated-cheeked|juttingrejuvenated-cheeked|recedingrejuvenated-cheeked|prominentrejuvenated-cheeked"
    r"|lanternrejuvenated-cheeked|ironrejuvenated-cheeked|steelrejuvenated-cheeked|slackrejuvenated-cheeked"
    r"|bigreawakened-cheeked|smallreawakened-cheeked|longreawakened-cheeked|shortreawakened-cheeked"
    r"|squarereawakened-cheeked|roundreawakened-cheeked|pointedreawakened-cheeked|strongreawakened-cheeked"
    r"|weakreawakened-cheeked|firmreawakened-cheeked|broadreawakened-cheeked|narrowreawakened-cheeked"
    r"|heavyreawakened-cheeked|lightreawakened-cheeked|thickreawakened-cheeked|thinreawakened-cheeked"
    r"|widereawakened-cheeked|juttingreawakened-cheeked|recedingreawakened-cheeked|prominentreawakened-cheeked"
    r"|lanternreawakened-cheeked|ironreawakened-cheeked|steelreawakened-cheeked|slackreawakened-cheeked"
    r"|bigrekindled-cheeked|smallrekindled-cheeked|longrekindled-cheeked|shortrekindled-cheeked"
    r"|squarerekindled-cheeked|roundrekindled-cheeked|pointedrekindled-cheeked|strongrekindled-cheeked"
    r"|weakrekindled-cheeked|firmrekindled-cheeked|broadrekindled-cheeked|narrowrekindled-cheeked"
    r"|heavyrekindled-cheeked|lightrekindled-cheeked|thickrekindled-cheeked|thinrekindled-cheeked"
    r"|widerekindled-cheeked|juttingrekindled-cheeked|recedingrekindled-cheeked|prominentrekindled-cheeked"
    r"|lanternrekindled-cheeked|ironrekindled-cheeked|steelrekindled-cheeked|slackrekindled-cheeked"
    r"|bigresuscitated-cheeked|smallresuscitated-cheeked|longresuscitated-cheeked|shortresuscitated-cheeked"
    r"|squareresuscitated-cheeked|roundresuscitated-cheeked|pointedresuscitated-cheeked|strongresuscitated-cheeked"
    r"|weakresuscitated-cheeked|firmresuscitated-cheeked|broadresuscitated-cheeked|narrowresuscitated-cheeked"
    r"|heavyresuscitated-cheeked|lightresuscitated-cheeked|thickresuscitated-cheeked|thinresuscitated-cheeked"
    r"|wideresuscitated-cheeked|juttingresuscitated-cheeked|recedingresuscitated-cheeked|prominentresuscitated-cheeked"
    r"|lanternresuscitated-cheeked|ironresuscitated-cheeked|steelresuscitated-cheeked|slackresuscitated-cheeked"
    r"|bigrevivified-cheeked|smallrevivified-cheeked|longrevivified-cheeked|shortrevivified-cheeked"
    r"|squarerevivified-cheeked|roundrevivified-cheeked|pointedrevivified-cheeked|strongrevivified-cheeked"
    r"|weakrevivified-cheeked|firmrevivified-cheeked|broadrevivified-cheeked|narrowrevivified-cheeked"
    r"|heavyrevivified-cheeked|lightrevivified-cheeked|thickrevivified-cheeked|thinrevivified-cheeked"
    r"|widerevivified-cheeked|juttingrevivified-cheeked|recedingrevivified-cheeked|prominentrevivified-cheeked"
    r"|lanternrevivified-cheeked|ironrevivified-cheeked|steelrevivified-cheeked|slackrevivified-cheeked"
    r"|bigreinvigorated-cheeked|smallreinvigorated-cheeked|longreinvigorated-cheeked|shortreinvigorated-cheeked"
    r"|squarereinvigorated-cheeked|roundreinvigorated-cheeked|pointedreinvigorated-cheeked|strongreinvigorated-cheeked"
    r"|weakreinvigorated-cheeked|firmreinvigorated-cheeked|broadreinvigorated-cheeked|narrowreinvigorated-cheeked"
    r"|heavyreinvigorated-cheeked|lightreinvigorated-cheeked|thickreinvigorated-cheeked|thinreinvigorated-cheeked"
    r"|widereinvigorated-cheeked|juttingreinvigorated-cheeked|recedingreinvigorated-cheeked|prominentreinvigorated-cheeked"
    r"|lanternreinvigorated-cheeked|ironreinvigorated-cheeked|steelreinvigorated-cheeked|slackreinvigorated-cheeked"
    r"|bigreenergized-cheeked|smallreenergized-cheeked|longreenergized-cheeked|shortreenergized-cheeked"
    r"|squarereenergized-cheeked|roundreenergized-cheeked|pointedreenergized-cheeked|strongreenergized-cheeked"
    r"|weakreenergized-cheeked|firmreenergized-cheeked|broadreenergized-cheeked|narrowreenergized-cheeked"
    r"|heavyreenergized-cheeked|lightreenergized-cheeked|thickreenergized-cheeked|thinreenergized-cheeked"
    r"|widereenergized-cheeked|juttingreenergized-cheeked|recedingreenergized-cheeked|prominentreenergized-cheeked"
    r"|lanternreenergized-cheeked|ironreenergized-cheeked|steelreenergized-cheeked|slackreenergized-cheeked"
    r"|bigrecharged-cheeked|smallrecharged-cheeked|longrecharged-cheeked|shortrecharged-cheeked"
    r"|squarerecharged-cheeked|roundrecharged-cheeked|pointedrecharged-cheeked|strongrecharged-cheeked"
    r"|weakrecharged-cheeked|firmrecharged-cheeked|broadrecharged-cheeked|narrowrecharged-cheeked"
    r"|heavyrecharged-cheeked|lightrecharged-cheeked|thickrecharged-cheeked|thinrecharged-cheeked"
    r"|widerecharged-cheeked|juttingrecharged-cheeked|recedingrecharged-cheeked|prominentrecharged-cheeked"
    r"|lanternrecharged-cheeked|ironrecharged-cheeked|steelrecharged-cheeked|slackrecharged-cheeked"
    r"|bigreinspired-cheeked|smallreinspired-cheeked|longreinspired-cheeked|shortreinspired-cheeked"
    r"|squarereinspired-cheeked|roundreinspired-cheeked|pointedreinspired-cheeked|strongreinspired-cheeked"
    r"|weakreinspired-cheeked|firmreinspired-cheeked|broadreinspired-cheeked|narrowreinspired-cheeked"
    r"|heavyreinspired-cheeked|lightreinspired-cheeked|thickreinspired-cheeked|thinreinspired-cheeked"
    r"|widereinspired-cheeked|juttingreinspired-cheeked|recedingreinspired-cheeked|prominentreinspired-cheeked"
    r"|lanternreinspired-cheeked|ironreinspired-cheeked|steelreinspired-cheeked|slackreinspired-cheeked"
    r"|bigreplenished-cheeked|smallreplenished-cheeked|longreplenished-cheeked|shortreplenished-cheeked"
    r"|squarereplenished-cheeked|roundreplenished-cheeked|pointedreplenished-cheeked|strongreplenished-cheeked"
    r"|weakreplenished-cheeked|firmreplenished-cheeked|broadreplenished-cheeked|narrowreplenished-cheeked"
    r"|heavyreplenished-cheeked|lightreplenished-cheeked|thickreplenished-cheeked|thinreplenished-cheeked"
    r"|widereplenished-cheeked|juttingreplenished-cheeked|recedingreplenished-cheeked|prominentreplenished-cheeked"
    r"|lanternreplenished-cheeked|ironreplenished-cheeked|steelreplenished-cheeked|slackreplenished-cheeked"
    r"|bigrefueled-cheeked|smallrefueled-cheeked|longrefueled-cheeked|shortrefueled-cheeked"
    r"|squarerefueled-cheeked|roundrefueled-cheeked|pointedrefueled-cheeked|strongrefueled-cheeked"
    r"|weakrefueled-cheeked|firmrefueled-cheeked|broadrefueled-cheeked|narrowrefueled-cheeked"
    r"|heavyrefueled-cheeked|lightrefueled-cheeked|thickrefueled-cheeked|thinrefueled-cheeked"
    r"|widerefueled-cheeked|juttingrefueled-cheeked|recedingrefueled-cheeked|prominentrefueled-cheeked"
    r"|lanternrefueled-cheeked|ironrefueled-cheeked|steelrefueled-cheeked|slackrefueled-cheeked"
    r"|bigrevamped-cheeked|smallrevamped-cheeked|longrevamped-cheeked|shortrevamped-cheeked"
    r"|squarerevamped-cheeked|roundrevamped-cheeked|pointedrevamped-cheeked|strongrevamped-cheeked"
    r"|weakrevamped-cheeked|firmrevamped-cheeked|broadrevamped-cheeked|narrowrevamped-cheeked"
    r"|heavyrevamped-cheeked|lightrevamped-cheeked|thickrevamped-cheeked|thinrevamped-cheeked"
    r"|widerevamped-cheeked|juttingrevamped-cheeked|recedingrevamped-cheeked|prominentrevamped-cheeked"
    r"|lanternrevamped-cheeked|ironrevamped-cheeked|steelrevamped-cheeked|slackrevamped-cheeked"
    r"|bigrefurbished-cheeked|smallrefurbished-cheeked|longrefurbished-cheeked|shortrefurbished-cheeked"
    r"|squarerefurbished-cheeked|roundrefurbished-cheeked|pointedrefurbished-cheeked|strongrefurbished-cheeked"
    r"|weakrefurbished-cheeked|firmrefurbished-cheeked|broadrefurbished-cheeked|narrowrefurbished-cheeked"
    r"|heavyrefurbished-cheeked|lightrefurbished-cheeked|thickrefurbished-cheeked|thinrefurbished-cheeked"
    r"|widerefurbished-cheeked|juttingrefurbished-cheeked|recedingrefurbished-cheeked|prominentrefurbished-cheeked"
    r"|lanternrefurbished-cheeked|ironrefurbished-cheeked|steelrefurbished-cheeked|slackrefurbished-cheeked"
    r"|bigrenovated-cheeked|smallrenovated-cheeked|longrenovated-cheeked|shortrenovated-cheeked"
    r"|squarerenovated-cheeked|roundrenovated-cheeked|pointedrenovated-cheeked|strongrenovated-cheeked"
    r"|weakrenovated-cheeked|firmrenovated-cheeked|broadrenovated-cheeked|narrowrenovated-cheeked"
    r"|heavyrenovated-cheeked|lightrenovated-cheeked|thickrenovated-cheeked|thinrenovated-cheeked"
    r"|widerenovated-cheeked|juttingrenovated-cheeked|recedingrenovated-cheeked|prominentrenovated-cheeked"
    r"|lanternrenovated-cheeked|ironrenovated-cheeked|steelrenovated-cheeked|slackrenovated-cheeked"
    r"|bigremodeled-cheeked|smallremodeled-cheeked|longremodeled-cheeked|shortremodeled-cheeked"
    r"|squareremodeled-cheeked|roundremodeled-cheeked|pointedremodeled-cheeked|strongremodeled-cheeked"
    r"|weakremodeled-cheeked|firmremodeled-cheeked|broadremodeled-cheeked|narrowremodeled-cheeked"
    r"|heavyremodeled-cheeked|lightremodeled-cheeked|thickremodeled-cheeked|thinremodeled-cheeked"
    r"|wideremodeled-cheeked|juttingremodeled-cheeked|recedingremodeled-cheeked|prominentremodeled-cheeked"
    r"|lanternremodeled-cheeked|ironremodeled-cheeked|steelremodeled-cheeked|slackremodeled-cheeked"
    r"|bigrebuilt-cheeked|smallrebuilt-cheeked|longrebuilt-cheeked|shortrebuilt-cheeked"
    r"|squarerebuilt-cheeked|roundrebuilt-cheeked|pointedrebuilt-cheeked|strongrebuilt-cheeked"
    r"|weakrebuilt-cheeked|firmrebuilt-cheeked|broadrebuilt-cheeked|narrowrebuilt-cheeked"
    r"|heavyrebuilt-cheeked|lightrebuilt-cheeked|thickrebuilt-cheeked|thinrebuilt-cheeked"
    r"|widerebuilt-cheeked|juttingrebuilt-cheeked|recedingrebuilt-cheeked|prominentrebuilt-cheeked"
    r"|lanternrebuilt-cheeked|ironrebuilt-cheeked|steelrebuilt-cheeked|slackrebuilt-cheeked"
    r"|bigoverhauled-cheeked|smalloverhauled-cheeked|longoverhauled-cheeked|shortoverhauled-cheeked"
    r"|squareoverhauled-cheeked|roundoverhauled-cheeked|pointedoverhauled-cheeked|strongoverhauled-cheeked"
    r"|weakoverhauled-cheeked|firmoverhauled-cheeked|broadoverhauled-cheeked|narrowoverhauled-cheeked"
    r"|heavyoverhauled-cheeked|lightoverhauled-cheeked|thickoverhauled-cheeked|thinoverhauled-cheeked"
    r"|wideoverhauled-cheeked|juttingoverhauled-cheeked|recedingoverhauled-cheeked|prominentoverhauled-cheeked"
    r"|lanternoverhauled-cheeked|ironoverhauled-cheeked|steeloverhauled-cheeked|slackoverhauled-cheeked"
    r"|bigrepaired-cheeked|smallrepaired-cheeked|longrepaired-cheeked|shortrepaired-cheeked"
    r"|squarerepaired-cheeked|roundrepaired-cheeked|pointedrepaired-cheeked|strongrepaired-cheeked"
    r"|weakrepaired-cheeked|firmrepaired-cheeked|broadrepaired-cheeked|narrowrepaired-cheeked"
    r"|heavyrepaired-cheeked|lightrepaired-cheeked|thickrepaired-cheeked|thinrepaired-cheeked"
    r"|widerepaired-cheeked|juttingrepaired-cheeked|recedingrepaired-cheeked|prominentrepaired-cheeked"
    r"|lanternrepaired-cheeked|ironrepaired-cheeked|steelrepaired-cheeked|slackrepaired-cheeked"
    r"|bigfixed-cheeked|smallfixed-cheeked|longfixed-cheeked|shortfixed-cheeked"
    r"|squarefixed-cheeked|roundfixed-cheeked|pointedfixed-cheeked|strongfixed-cheeked"
    r"|weakfixed-cheeked|firmfixed-cheeked|broadfixed-cheeked|narrowfixed-cheeked"
    r"|heavyfixed-cheeked|lightfixed-cheeked|thickfixed-cheeked|thinfixed-cheeked"
    r"|widefixed-cheeked|juttingfixed-cheeked|recedingfixed-cheeked|prominentfixed-cheeked"
    r"|lanternfixed-cheeked|ironfixed-cheeked|steelfixed-cheeked|slackfixed-cheeked"
    r"|bigmended-cheeked|smallmended-cheeked|longmended-cheeked|shortmended-cheeked"
    r"|squaremended-cheeked|roundmended-cheeked|pointedmended-cheeked|strongmended-cheeked"
    r"|weakmended-cheeked|firmmended-cheeked|broadmended-cheeked|narrowmended-cheeked"
    r"|heavymended-cheeked|lightmended-cheeked|thickmended-cheeked|thinmended-cheeked"
    r"|widemended-cheeked|juttingmended-cheeked|recedingmended-cheeked|prominentmended-cheeked"
    r"|lanternmended-cheeked|ironmended-cheeked|steelmended-cheeked|slackmended-cheeked"
    r"|bigpatched-cheeked|smallpatched-cheeked|longpatched-cheeked|shortpatched-cheeked"
    r"|squarepatched-cheeked|roundpatched-cheeked|pointedpatched-cheeked|strongpatched-cheeked"
    r"|weakpatched-cheeked|firmpatched-cheeked|broadpatched-cheeked|narrowpatched-cheeked"
    r"|heavypatched-cheeked|lightpatched-cheeked|thickpatched-cheeked|thinpatched-cheeked"
    r"|widepatched-cheeked|juttingpatched-cheeked|recedingpatched-cheeked|prominentpatched-cheeked"
    r"|lanternpatched-cheeked|ironpatched-cheeked|steelpatched-cheeked|slackpatched-cheeked"
    r"|bighealed-cheeked|smallhealed-cheeked|longhealed-cheeked|shorthealed-cheeked"
    r"|squarehealed-cheeked|roundhealed-cheeked|pointedhealed-cheeked|stronghealed-cheeked"
    r"|weakhealed-cheeked|firmhealed-cheeked|broadhealed-cheeked|narrowhealed-cheeked"
    r"|heavyhealed-cheeked|lighthealed-cheeked|thickhealed-cheeked|thinhealed-cheeked"
    r"|widehealed-cheeked|juttinghealed-cheeked|recedinghealed-cheeked|prominenthealed-cheeked"
    r"|lanternhealed-cheeked|ironhealed-cheeked|steelhealed-cheeked|slackhealed-cheeked"
    r"|bigcured-cheeked|smallcured-cheeked|longcured-cheeked|shortcured-cheeked"
    r"|squarecured-cheeked|roundcured-cheeked|pointedcured-cheeked|strongcured-cheeked"
    r"|weakcured-cheeked|firmcured-cheeked|broadcured-cheeked|narrowcured-cheeked"
    r"|heavycured-cheeked|lightcured-cheeked|thickcured-cheeked|thincured-cheeked"
    r"|widecured-cheeked|juttingcured-cheeked|recedingcured-cheeked|prominentcured-cheeked"
    r"|lanterncured-cheeked|ironcured-cheeked|steelcured-cheeked|slackcured-cheeked"
    r"|bigrecovered-cheeked|smallrecovered-cheeked|longrecovered-cheeked|shortrecovered-cheeked"
    r"|squarerecovered-cheeked|roundrecovered-cheeked|pointedrecovered-cheeked|strongrecovered-cheeked"
    r"|weakrecovered-cheeked|firmrecovered-cheeked|broadrecovered-cheeked|narrowrecovered-cheeked"
    r"|heavyrecovered-cheeked|lightrecovered-cheeked|thickrecovered-cheeked|thinrecovered-cheeked"
    r"|widerecovered-cheeked|juttingrecovered-cheeked|recedingrecovered-cheeked|prominentrecovered-cheeked"
    r"|lanternrecovered-cheeked|ironrecovered-cheeked|steelrecovered-cheeked|slackrecovered-cheeked"
    r"|bigremedied-cheeked|smallremedied-cheeked|longremedied-cheeked|shortremedied-cheeked"
    r"|squareremedied-cheeked|roundremedied-cheeked|pointedremedied-cheeked|strongremedied-cheeked"
    r"|weakremedied-cheeked|firmremedied-cheeked|broadremedied-cheeked|narrowremedied-cheeked"
    r"|heavyremedied-cheeked|lightremedied-cheeked|thickremedied-cheeked|thinremedied-cheeked"
    r"|wideremedied-cheeked|juttingremedied-cheeked|recedingremedied-cheeked|prominentremedied-cheeked"
    r"|lanternremedied-cheeked|ironremedied-cheeked|steelremedied-cheeked|slackremedied-cheeked"
    r"|bigsoothed-cheeked|smallsoothed-cheeked|longsoothed-cheeked|shortsoothed-cheeked"
    r"|squaresoothed-cheeked|roundsoothed-cheeked|pointedsoothed-cheeked|strongsoothed-cheeked"
    r"|weaksoothed-cheeked|firmsoothed-cheeked|broadsoothed-cheeked|narrowsoothed-cheeked"
    r"|heavysoothed-cheeked|lightsoothed-cheeked|thicksoothed-cheeked|thinsoothed-cheeked"
    r"|widesoothed-cheeked|juttingsoothed-cheeked|recedingsoothed-cheeked|prominentsoothed-cheeked"
    r"|lanternsoothed-cheeked|ironsoothed-cheeked|steelsoothed-cheeked|slacksoothed-cheeked"
    r"|bigcomforted-cheeked|smallcomforted-cheeked|longcomforted-cheeked|shortcomforted-cheeked"
    r"|squarecomforted-cheeked|roundcomforted-cheeked|pointedcomforted-cheeked|strongcomforted-cheeked"
    r"|weakcomforted-cheeked|firmcomforted-cheeked|broadcomforted-cheeked|narrowcomforted-cheeked"
    r"|heavycomforted-cheeked|lightcomforted-cheeked|thickcomforted-cheeked|thincomforted-cheeked"
    r"|widecomforted-cheeked|juttingcomforted-cheeked|recedingcomforted-cheeked|prominentcomforted-cheeked"
    r"|lanterncomforted-cheeked|ironcomforted-cheeked|steelcomforted-cheeked|slackcomforted-cheeked"
    r"|bigcalmed-cheeked|smallcalmed-cheeked|longcalmed-cheeked|shortcalmed-cheeked"
    r"|squarecalmed-cheeked|roundcalmed-cheeked|pointedcalmed-cheeked|strongcalmed-cheeked"
    r"|weakcalmed-cheeked|firmcalmed-cheeked|broadcalmed-cheeked|narrowcalmed-cheeked"
    r"|heavycalmed-cheeked|lightcalmed-cheeked|thickcalmed-cheeked|thincalmed-cheeked"
    r"|widecalmed-cheeked|juttingcalmed-cheeked|recedingcalmed-cheeked|prominentcalmed-cheeked"
    r"|lanterncalmed-cheeked|ironcalmed-cheeked|steelcalmed-cheeked|slackcalmed-cheeked"
    r"|bigeased-cheeked|smalleased-cheeked|longeased-cheeked|shorteased-cheeked"
    r"|squareeased-cheeked|roundeased-cheeked|pointedeased-cheeked|strongeased-cheeked"
    r"|weakeased-cheeked|firmeased-cheeked|broadeased-cheeked|narroweased-cheeked"
    r"|heavyeased-cheeked|lighteased-cheeked|thickeased-cheeked|thineased-cheeked"
    r"|wideeased-cheeked|juttingeased-cheeked|recedingeased-cheeked|prominenteased-cheeked"
    r"|lanterneased-cheeked|ironeased-cheeked|steeleased-cheeked|slackeased-cheeked"
    r"|bigrelieved-cheeked|smallrelieved-cheeked|longrelieved-cheeked|shortrelieved-cheeked"
    r"|squarerelieved-cheeked|roundrelieved-cheeked|pointedrelieved-cheeked|strongrelieved-cheeked"
    r"|weakrelieved-cheeked|firmrelieved-cheeked|broadrelieved-cheeked|narrowrelieved-cheeked"
    r"|heavyrelieved-cheeked|lightrelieved-cheeked|thickrelieved-cheeked|thinrelieved-cheeked"
    r"|widerelieved-cheeked|juttingrelieved-cheeked|recedingrelieved-cheeked|prominentrelieved-cheeked"
    r"|lanternrelieved-cheeked|ironrelieved-cheeked|steelrelieved-cheeked|slackrelieved-cheeked"
    r"|bigrelaxed-cheeked|smallrelaxed-cheeked|longrelaxed-cheeked|shortrelaxed-cheeked"
    r"|squarerelaxed-cheeked|roundrelaxed-cheeked|pointedrelaxed-cheeked|strongrelaxed-cheeked"
    r"|weakrelaxed-cheeked|firmrelaxed-cheeked|broadrelaxed-cheeked|narrowrelaxed-cheeked"
    r"|heavyrelaxed-cheeked|lightrelaxed-cheeked|thickrelaxed-cheeked|thinrelaxed-cheeked"
    r"|widerelaxed-cheeked|juttingrelaxed-cheeked|recedingrelaxed-cheeked|prominentrelaxed-cheeked"
    r"|lanternrelaxed-cheeked|ironrelaxed-cheeked|steelrelaxed-cheeked|slackrelaxed-cheeked"
    r"|bigsettled-cheeked|smallsettled-cheeked|longsettled-cheeked|shortsettled-cheeked"
    r"|squaresettled-cheeked|roundsettled-cheeked|pointedsettled-cheeked|strongsettled-cheeked"
    r"|weaksettled-cheeked|firmsettled-cheeked|broadsettled-cheeked|narrowsettled-cheeked"
    r"|heavysettled-cheeked|lightsettled-cheeked|thicksettled-cheeked|thinsettled-cheeked"
    r"|widesettled-cheeked|juttingsettled-cheeked|recedingsettled-cheeked|prominentsettled-cheeked"
    r"|lanternsettled-cheeked|ironsettled-cheeked|steelsettled-cheeked|slacksettled-cheeked"
    r"|bigrested-cheeked|smallrested-cheeked|longrested-cheeked|shortrested-cheeked"
    r"|squarerested-cheeked|roundrested-cheeked|pointedrested-cheeked|strongrested-cheeked"
    r"|weakrested-cheeked|firmrested-cheeked|broadrested-cheeked|narrowrested-cheeked"
    r"|heavyrested-cheeked|lightrested-cheeked|thickrested-cheeked|thinrested-cheeked"
    r"|widerested-cheeked|juttingrested-cheeked|recedingrested-cheeked|prominentrested-cheeked"
    r"|lanternrested-cheeked|ironrested-cheeked|steelrested-cheeked|slackrested-cheeked"
    r"|bigcomposed-cheeked|smallcomposed-cheeked|longcomposed-cheeked|shortcomposed-cheeked"
    r"|squarecomposed-cheeked|roundcomposed-cheeked|pointedcomposed-cheeked|strongcomposed-cheeked"
    r"|weakcomposed-cheeked|firmcomposed-cheeked|broadcomposed-cheeked|narrowcomposed-cheeked"
    r"|heavycomposed-cheeked|lightcomposed-cheeked|thickcomposed-cheeked|thincomposed-cheeked"
    r"|widecomposed-cheeked|juttingcomposed-cheeked|recedingcomposed-cheeked|prominentcomposed-cheeked"
    r"|lanterncomposed-cheeked|ironcomposed-cheeked|steelcomposed-cheeked|slackcomposed-cheeked"
    r"|bigcollected-cheeked|smallcollected-cheeked|longcollected-cheeked|shortcollected-cheeked"
    r"|squarecollected-cheeked|roundcollected-cheeked|pointedcollected-cheeked|strongcollected-cheeked"
    r"|weakcollected-cheeked|firmcollected-cheeked|broadcollected-cheeked|narrowcollected-cheeked"
    r"|heavycollected-cheeked|lightcollected-cheeked|thickcollected-cheeked|thincollected-cheeked"
    r"|widecollected-cheeked|juttingcollected-cheeked|recedingcollected-cheeked|prominentcollected-cheeked"
    r"|lanterncollected-cheeked|ironcollected-cheeked|steelcollected-cheeked|slackcollected-cheeked"
    r"|bigpoised-cheeked|smallpoised-cheeked|longpoised-cheeked|shortpoised-cheeked"
    r"|squarepoised-cheeked|roundpoised-cheeked|pointedpoised-cheeked|strongpoised-cheeked"
    r"|weakpoised-cheeked|firmpoised-cheeked|broadpoised-cheeked|narrowpoised-cheeked"
    r"|heavypoised-cheeked|lightpoised-cheeked|thickpoised-cheeked|thinpoised-cheeked"
    r"|widepoised-cheeked|juttingpoised-cheeked|recedingpoised-cheeked|prominentpoised-cheeked"
    r"|lanternpoised-cheeked|ironpoised-cheeked|steelpoised-cheeked|slackpoised-cheeked"
    r"|bigserene-cheeked|smallserene-cheeked|longserene-cheeked|shortserene-cheeked"
    r"|squareserene-cheeked|roundserene-cheeked|pointedserene-cheeked|strongserene-cheeked"
    r"|weakserene-cheeked|firmserene-cheeked|broadserene-cheeked|narrowserene-cheeked"
    r"|heavyserene-cheeked|lightserene-cheeked|thickserene-cheeked|thinserene-cheeked"
    r"|wideserene-cheeked|juttingserene-cheeked|recedingserene-cheeked|prominentserene-cheeked"
    r"|lanternserene-cheeked|ironserene-cheeked|steelserene-cheeked|slackserene-cheeked"
    r"|bigcalm-cheeked|smallcalm-cheeked|longcalm-cheeked|shortcalm-cheeked"
    r"|squarecalm-cheeked|roundcalm-cheeked|pointedcalm-cheeked|strongcalm-cheeked"
    r"|weakcalm-cheeked|firmcalm-cheeked|broadcalm-cheeked|narrowcalm-cheeked"
    r"|heavycalm-cheeked|lightcalm-cheeked|thickcalm-cheeked|thincalm-cheeked"
    r"|widecalm-cheeked|juttingcalm-cheeked|recedingcalm-cheeked|prominentcalm-cheeked"
    r"|lanterncalm-cheeked|ironcalm-cheeked|steelcalm-cheeked|slackcalm-cheeked"
    r"|bigtranquil-cheeked|smalltranquil-cheeked|longtranquil-cheeked|shorttranquil-cheeked"
    r"|squaretranquil-cheeked|roundtranquil-cheeked|pointedtranquil-cheeked|strongtranquil-cheeked"
    r"|weaktranquil-cheeked|firmtranquil-cheeked|broadtranquil-cheeked|narrowtranquil-cheeked"
    r"|heavytranquil-cheeked|lighttranquil-cheeked|thicktranquil-cheeked|thintranquil-cheeked"
    r"|widetranquil-cheeked|juttingtranquil-cheeked|recedingtranquil-cheeked|prominenttranquil-cheeked"
    r"|lanterntranquil-cheeked|irontranquil-cheeked|steeltranquil-cheeked|slacktranquil-cheeked"
    r"|bigplacid-cheeked|smallplacid-cheeked|longplacid-cheeked|shortplacid-cheeked"
    r"|squareplacid-cheeked|roundplacid-cheeked|pointedplacid-cheeked|strongplacid-cheeked"
    r"|weakplacid-cheeked|firmplacid-cheeked|broadplacid-cheeked|narrowplacid-cheeked"
    r"|heavyplacid-cheeked|lightplacid-cheeked|thickplacid-cheeked|thinplacid-cheeked"
    r"|wideplacid-cheeked|juttingplacid-cheeked|recedingplacid-cheeked|prominentplacid-cheeked"
    r"|lanternplacid-cheeked|ironplacid-cheeked|steelplacid-cheeked|slackplacid-cheeked"
    r"|biguntroubled-cheeked|smalluntroubled-cheeked|longuntroubled-cheeked|shortuntroubled-cheeked"
    r"|squareuntroubled-cheeked|rounduntroubled-cheeked|pointeduntroubled-cheeked|stronguntroubled-cheeked"
    r"|weakuntroubled-cheeked|firmuntroubled-cheeked|broaduntroubled-cheeked|narrowuntroubled-cheeked"
    r"|heavyuntroubled-cheeked|lightuntroubled-cheeked|thickuntroubled-cheeked|thinuntroubled-cheeked"
    r"|wideuntroubled-cheeked|juttinguntroubled-cheeked|recedinguntroubled-cheeked|prominentuntroubled-cheeked"
        r"|lanternuntroubled-cheeked|ironuntroubled-cheeked|steeluntroubled-cheeked|slackuntroubled-cheeked"
    r"|bigpeaceful-cheeked|smallpeaceful-cheeked|longpeaceful-cheeked|shortpeaceful-cheeked"
    r"|squarepeaceful-cheeked|roundpeaceful-cheeked|pointedpeaceful-cheeked|strongpeaceful-cheeked"
    r"|weakpeaceful-cheeked|firmpeaceful-cheeked|broadpeaceful-cheeked|narrowpeaceful-cheeked"
    r"|heavypeaceful-cheeked|lightpeaceful-cheeked|thickpeaceful-cheeked|thinpeaceful-cheeked"
    r"|widepeaceful-cheeked|juttingpeaceful-cheeked|recedingpeaceful-cheeked|prominentpeaceful-cheeked"
    r"|lanternpeaceful-cheeked|ironpeaceful-cheeked|steelpeaceful-cheeked|slackpeaceful-cheeked"
    r"|bigrestful-cheeked|smallrestful-cheeked|longrestful-cheeked|shortrestful-cheeked"
    r"|squarerestful-cheeked|roundrestful-cheeked|pointedrestful-cheeked|strongrestful-cheeked"
    r"|weakrestful-cheeked|firmrestful-cheeked|broadrestful-cheeked|narrowrestful-cheeked"
    r"|heavyrestful-cheeked|lightrestful-cheeked|thickrestful-cheeked|thinrestful-cheeked"
    r"|widerestful-cheeked|juttingrestful-cheeked|recedingrestful-cheeked|prominentrestful-cheeked"
    r"|lanternrestful-cheeked|ironrestful-cheeked|steelrestful-cheeked|slackrestful-cheeked"
    r"|bigquiet-cheeked|smallquiet-cheeked|longquiet-cheeked|shortquiet-cheeked"
    r"|squarequiet-cheeked|roundquiet-cheeked|pointedquiet-cheeked|strongquiet-cheeked"
    r"|weakquiet-cheeked|firmquiet-cheeked|broadquiet-cheeked|narrowquiet-cheeked"
    r"|heavyquiet-cheeked|lightquiet-cheeked|thickquiet-cheeked|thinquiet-cheeked"
    r"|widequiet-cheeked|juttingquiet-cheeked|recedingquiet-cheeked|prominentquiet-cheeked"
    r"|lanternquiet-cheeked|ironquiet-cheeked|steelquiet-cheeked|slackquiet-cheeked"
    r"|bigstill-cheeked|smallstill-cheeked|longstill-cheeked|shortstill-cheeked"
    r"|squarestill-cheeked|roundstill-cheeked|pointedstill-cheeked|strongstill-cheeked"
    r"|weakstill-cheeked|firmstill-cheeked|broadstill-cheeked|narrowstill-cheeked"
    r"|heavystill-cheeked|lightstill-cheeked|thickstill-cheeked|thinstill-cheeked"
    r"|widestill-cheeked|juttingstill-cheeked|recedingstill-cheeked|prominentstill-cheeked"
    r"|lanternstill-cheeked|ironstill-cheeked|steelstill-cheeked|slackstill-cheeked"
    r"|bighushed-cheeked|smallhushed-cheeked|longhushed-cheeked|shorthushed-cheeked"
    r"|squarehushed-cheeked|roundhushed-cheeked|pointedhushed-cheeked|stronghushed-cheeked"
    r"|weakhushed-cheeked|firmhushed-cheeked|broadhushed-cheeked|narrowhushed-cheeked"
    r"|heavyhushed-cheeked|lighthushed-cheeked|thickhushed-cheeked|thinhushed-cheeked"
    r"|widehushed-cheeked|juttinghushed-cheeked|recedinghushed-cheeked|prominenthushed-cheeked"
    r"|lanternhushed-cheeked|ironhushed-cheeked|steelhushed-cheeked|slackhushed-cheeked"
    r"|bigsilent-cheeked|smallsilent-cheeked|longsilent-cheeked|shortsilent-cheeked"
    r"|squaresilent-cheeked|roundsilent-cheeked|pointedsilent-cheeked|strongsilent-cheeked"
    r"|weaksilent-cheeked|firmsilent-cheeked|broadsilent-cheeked|narrowsilent-cheeked"
    r"|heavysilent-cheeked|lightsilent-cheeked|thicksilent-cheeked|thinsilent-cheeked"
    r"|widesilent-cheeked|juttingsilent-cheeked|recedingsilent-cheeked|prominentsilent-cheeked"
    r"|lanternsilent-cheeked|ironsilent-cheeked|steelsilent-cheeked|slacksilent-cheeked"
    r"|bigmuted-cheeked|smallmuted-cheeked|longmuted-cheeked|shortmuted-cheeked"
    r"|squaremuted-cheeked|roundmuted-cheeked|pointedmuted-cheeked|strongmuted-cheeked"
    r"|weakmuted-cheeked|firmmuted-cheeked|broadmuted-cheeked|narrowmuted-cheeked"
    r"|heavymuted-cheeked|lightmuted-cheeked|thickmuted-cheeked|thinmuted-cheeked"
    r"|widemuted-cheeked|juttingmuted-cheeked|recedingmuted-cheeked|prominentmuted-cheeked"
    r"|lanternmuted-cheeked|ironmuted-cheeked|steelmuted-cheeked|slackmuted-cheeked"
    r"|bignoiseless-cheeked|smallnoiseless-cheeked|longnoiseless-cheeked|shortnoiseless-cheeked"
    r"|squarenoiseless-cheeked|roundnoiseless-cheeked|pointednoiseless-cheeked|strongnoiseless-cheeked"
    r"|weaknoiseless-cheeked|firmnoiseless-cheeked|broadnoiseless-cheeked|narrownoiseless-cheeked"
    r"|heavynoiseless-cheeked|lightnoiseless-cheeked|thicknoiseless-cheeked|thinnoiseless-cheeked"
    r"|widenoiseless-cheeked|juttingnoiseless-cheeked|recedingnoiseless-cheeked|prominentnoiseless-cheeked"
    r"|lanternnoiseless-cheeked|ironnoiseless-cheeked|steelnoiseless-cheeked|slacknoiseless-cheeked"
    r"|bigsoundless-cheeked|smallsoundless-cheeked|longsoundless-cheeked|shortsoundless-cheeked"
    r"|squaresoundless-cheeked|roundsoundless-cheeked|pointedsoundless-cheeked|strongsoundless-cheeked"
    r"|weaksoundless-cheeked|firmsoundless-cheeked|broadsoundless-cheeked|narrowsoundless-cheeked"
    r"|heavysoundless-cheeked|lightsoundless-cheeked|thicksoundless-cheeked|thinsoundless-cheeked"
    r"|widesoundless-cheeked|juttingsoundless-cheeked|recedingsoundless-cheeked|prominentsoundless-cheeked"
    r"|lanternsoundless-cheeked|ironsoundless-cheeked|steelsoundless-cheeked|slacksoundless-cheeked"
    r"|biginaudible-cheeked|smallinaudible-cheeked|longinaudible-cheeked|shortinaudible-cheeked"
    r"|squareinaudible-cheeked|roundinaudible-cheeked|pointedinaudible-cheeked|stronginaudible-cheeked"
    r"|weakinaudible-cheeked|firminaudible-cheeked|broadinaudible-cheeked|narrowinaudible-cheeked"
    r"|heavyinaudible-cheeked|lightinaudible-cheeked|thickinaudible-cheeked|thininaudible-cheeked"
    r"|wideinaudible-cheeked|juttinginaudible-cheeked|recedinginaudible-cheeked|prominentinaudible-cheeked"
    r"|lanterninaudible-cheeked|ironinaudible-cheeked|steelinaudible-cheeked|slackinaudible-cheeked"
    r"|bigvoiceless-cheeked|smallvoiceless-cheeked|longvoiceless-cheeked|shortvoiceless-cheeked"
    r"|squarevoiceless-cheeked|roundvoiceless-cheeked|pointedvoiceless-cheeked|strongvoiceless-cheeked"
    r"|weakvoiceless-cheeked|firmvoiceless-cheeked|broadvoiceless-cheeked|narrowvoiceless-cheeked"
    r"|heavyvoiceless-cheeked|lightvoiceless-cheeked|thickvoiceless-cheeked|thinvoiceless-cheeked"
    r"|widevoiceless-cheeked|juttingvoiceless-cheeked|recedingvoiceless-cheeked|prominentvoiceless-cheeked"
    r"|lanternvoiceless-cheeked|ironvoiceless-cheeked|steelvoiceless-cheeked|slackvoiceless-cheeked"
    r"|bigwordless-cheeked|smallwordless-cheeked|longwordless-cheeked|shortwordless-cheeked"
    r"|squarewordless-cheeked|roundwordless-cheeked|pointedwordless-cheeked|strongwordless-cheeked"
    r"|weakwordless-cheeked|firmwordless-cheeked|broadwordless-cheeked|narrowwordless-cheeked"
    r"|heavywordless-cheeked|lightwordless-cheeked|thickwordless-cheeked|thinwordless-cheeked"
    r"|widewordless-cheeked|juttingwordless-cheeked|recedingwordless-cheeked|prominentwordless-cheeked"
    r"|lanternwordless-cheeked|ironwordless-cheeked|steelwordless-cheeked|slackwordless-cheeked"
    r"|bigtoneless-cheeked|smalltoneless-cheeked|longtoneless-cheeked|shorttoneless-cheeked"
    r"|squaretoneless-cheeked|roundtoneless-cheeked|pointedtoneless-cheeked|strongtoneless-cheeked"
    r"|weaktoneless-cheeked|firmtoneless-cheeked|broadtoneless-cheeked|narrowtoneless-cheeked"
    r"|heavytoneless-cheeked|lighttoneless-cheeked|thicktoneless-cheeked|thintoneless-cheeked"
    r"|widetoneless-cheeked|juttingtoneless-cheeked|recedingtoneless-cheeked|prominenttoneless-cheeked"
    r"|lanterntoneless-cheeked|irontoneless-cheeked|steeltoneless-cheeked|slacktoneless-cheeked"
    r"|bigspeechless-cheeked|smallspeechless-cheeked|longspeechless-cheeked|shortspeechless-cheeked"
    r"|squarespeechless-cheeked|roundspeechless-cheeked|pointedspeechless-cheeked|strongspeechless-cheeked"
    r"|weakspeechless-cheeked|firmspeechless-cheeked|broadspeechless-cheeked|narrowspeechless-cheeked"
    r"|heavyspeechless-cheeked|lightspeechless-cheeked|thickspeechless-cheeked|thinspeechless-cheeked"
    r"|widespeechless-cheeked|juttingspeechless-cheeked|recedingspeechless-cheeked|prominentspeechless-cheeked"
    r"|lanternspeechless-cheeked|ironspeechless-cheeked|steelspeechless-cheeked|slackspeechless-cheeked"
    r"|bigbreathless-cheeked|smallbreathless-cheeked|longbreathless-cheeked|shortbreathless-cheeked"
    r"|squarebreathless-cheeked|roundbreathless-cheeked|pointedbreathless-cheeked|strongbreathless-cheeked"
    r"|weakbreathless-cheeked|firmbreathless-cheeked|broadbreathless-cheeked|narrowbreathless-cheeked"
    r"|heavybreathless-cheeked|lightbreathless-cheeked|thickbreathless-cheeked|thinbreathless-cheeked"
    r"|widebreathless-cheeked|juttingbreathless-cheeked|recedingbreathless-cheeked|prominentbreathless-cheeked"
    r"|lanternbreathless-cheeked|ironbreathless-cheeked|steelbreathless-cheeked|slackbreathless-cheeked"
    r"|bigsoundfree-cheeked|smallsoundfree-cheeked|longsoundfree-cheeked|shortsoundfree-cheeked"
    r"|squaresoundfree-cheeked|roundsoundfree-cheeked|pointedsoundfree-cheeked|strongsoundfree-cheeked"
    r"|weaksoundfree-cheeked|firmsoundfree-cheeked|broadsoundfree-cheeked|narrowsoundfree-cheeked"
    r"|heavysoundfree-cheeked|lightsoundfree-cheeked|thicksoundfree-cheeked|thinsoundfree-cheeked"
    r"|widesoundfree-cheeked|juttingsoundfree-cheeked|recedingsoundfree-cheeked|prominentsoundfree-cheeked"
    r"|lanternsoundfree-cheeked|ironsoundfree-cheeked|steelsoundfree-cheeked|slacksoundfree-cheeked"
    r"|bigsoundproof-cheeked|smallsoundproof-cheeked|longsoundproof-cheeked|shortsoundproof-cheeked"
    r"|squaresoundproof-cheeked|roundsoundproof-cheeked|pointedsoundproof-cheeked|strongsoundproof-cheeked"
    r"|weaksoundproof-cheeked|firmsoundproof-cheeked|broadsoundproof-cheeked|narrowsoundproof-cheeked"
    r"|heavysoundproof-cheeked|lightsoundproof-cheeked|thicksoundproof-cheeked|thinsoundproof-cheeked"
    r"|widesoundproof-cheeked|juttingsoundproof-cheeked|recedingsoundproof-cheeked|prominentsoundproof-cheeked"
    r"|lanternsoundproof-cheeked|ironsoundproof-cheeked|steelsoundproof-cheeked|slacksoundproof-cheeked"
    r"|bigaudible-cheeked|smallaudible-cheeked|longaudible-cheeked|shortaudible-cheeked"
    r"|squareaudible-cheeked|roundaudible-cheeked|pointedaudible-cheeked|strongaudible-cheeked"
    r"|weakaudible-cheeked|firmaudible-cheeked|broadaudible-cheeked|narrowaudible-cheeked"
    r"|heavyaudible-cheeked|lightaudible-cheeked|thickaudible-cheeked|thinaudible-cheeked"
    r"|wideaudible-cheeked|juttingaudible-cheeked|recedingaudible-cheeked|prominentaudible-cheeked"
    r"|lanternaudible-cheeked|ironaudible-cheeked|steelaudible-cheeked|slackaudible-cheeked"
    r"|bignoisy-cheeked|smallnoisy-cheeked|longnoisy-cheeked|shortnoisy-cheeked"
    r"|squarenoisy-cheeked|roundnoisy-cheeked|pointednoisy-cheeked|strongnoisy-cheeked"
    r"|weaknoisy-cheeked|firmnoisy-cheeked|broadnoisy-cheeked|narrownoisy-cheeked"
    r"|heavynoisy-cheeked|lightnoisy-cheeked|thicknoisy-cheeked|thinnoisy-cheeked"
    r"|widenoisy-cheeked|juttingnoisy-cheeked|recedingnoisy-cheeked|prominentnoisy-cheeked"
    r"|lanternnoisy-cheeked|ironnoisy-cheeked|steelnoisy-cheeked|slacknoisy-cheeked"
    r"|bigdeafening-cheeked|smalldeafening-cheeked|longdeafening-cheeked|shortdeafening-cheeked"
    r"|squaredeafening-cheeked|rounddeafening-cheeked|pointeddeafening-cheeked|strongdeafening-cheeked"
    r"|weakdeafening-cheeked|firmdeafening-cheeked|broaddeafening-cheeked|narrowdeafening-cheeked"
    r"|heavydeafening-cheeked|lightdeafening-cheeked|thickdeafening-cheeked|thindeafening-cheeked"
    r"|widedeafening-cheeked|juttingdeafening-cheeked|recedingdeafening-cheeked|prominentdeafening-cheeked"
    r"|lanterndeafening-cheeked|irondeafening-cheeked|steeldeafening-cheeked|slackdeafening-cheeked"
    r"|bigresonant-cheeked|smallresonant-cheeked|longresonant-cheeked|shortresonant-cheeked"
    r"|squareresonant-cheeked|roundresonant-cheeked|pointedresonant-cheeked|strongresonant-cheeked"
    r"|weakresonant-cheeked|firmresonant-cheeked|broadresonant-cheeked|narrowresonant-cheeked"
    r"|heavyresonant-cheeked|lightresonant-cheeked|thickresonant-cheeked|thinresonant-cheeked"
    r"|wideresonant-cheeked|juttingresonant-cheeked|recedingresonant-cheeked|prominentresonant-cheeked"
    r"|lanternresonant-cheeked|ironresonant-cheeked|steelresonant-cheeked|slackresonant-cheeked"
    r"|bigmuffled-cheeked|smallmuffled-cheeked|longmuffled-cheeked|shortmuffled-cheeked"
    r"|squaremuffled-cheeked|roundmuffled-cheeked|pointedmuffled-cheeked|strongmuffled-cheeked"
    r"|weakmuffled-cheeked|firmmuffled-cheeked|broadmuffled-cheeked|narrowmuffled-cheeked"
    r"|heavymuffled-cheeked|lightmuffled-cheeked|thickmuffled-cheeked|thinmuffled-cheeked"
    r"|widemuffled-cheeked|juttingmuffled-cheeked|recedingmuffled-cheeked|prominentmuffled-cheeked"
    r"|lanternmuffled-cheeked|ironmuffled-cheeked|steelmuffled-cheeked|slackmuffled-cheeked"
    r"|bigshrill-cheeked|smallshrill-cheeked|longshrill-cheeked|shortshrill-cheeked"
    r"|squareshrill-cheeked|roundshrill-cheeked|pointedshrill-cheeked|strongshrill-cheeked"
    r"|weakshrill-cheeked|firmshrill-cheeked|broadshrill-cheeked|narrowshrill-cheeked"
    r"|heavyshrill-cheeked|lightshrill-cheeked|thickshrill-cheeked|thinshrill-cheeked"
    r"|wideshrill-cheeked|juttingshrill-cheeked|recedingshrill-cheeked|prominentshrill-cheeked"
    r"|lanternshrill-cheeked|ironshrill-cheeked|steelshrill-cheeked|slackshrill-cheeked"
    r"|bigpiercing-cheeked|smallpiercing-cheeked|longpiercing-cheeked|shortpiercing-cheeked"
    r"|squarepiercing-cheeked|roundpiercing-cheeked|pointedpiercing-cheeked|strongpiercing-cheeked"
    r"|weakpiercing-cheeked|firmpiercing-cheeked|broadpiercing-cheeked|narrowpiercing-cheeked"
    r"|heavypiercing-cheeked|lightpiercing-cheeked|thickpiercing-cheeked|thinpiercing-cheeked"
    r"|widepiercing-cheeked|juttingpiercing-cheeked|recedingpiercing-cheeked|prominentpiercing-cheeked"
    r"|lanternpiercing-cheeked|ironpiercing-cheeked|steelpiercing-cheeked|slackpiercing-cheeked"
    r"|bigbooming-cheeked|smallbooming-cheeked|longbooming-cheeked|shortbooming-cheeked"
    r"|squarebooming-cheeked|roundbooming-cheeked|pointedbooming-cheeked|strongbooming-cheeked"
    r"|weakbooming-cheeked|firmbooming-cheeked|broadbooming-cheeked|narrowbooming-cheeked"
    r"|heavybooming-cheeked|lightbooming-cheeked|thickbooming-cheeked|thinbooming-cheeked"
    r"|widebooming-cheeked|juttingbooming-cheeked|recedingbooming-cheeked|prominentbooming-cheeked"
    r"|lanternbooming-cheeked|ironbooming-cheeked|steelbooming-cheeked|slackbooming-cheeked"
    r"|bigrumbling-cheeked|smallrumbling-cheeked|longrumbling-cheeked|shortrumbling-cheeked"
    r"|squarerumbling-cheeked|roundrumbling-cheeked|pointedrumbling-cheeked|strongrumbling-cheeked"
    r"|weakrumbling-cheeked|firmrumbling-cheeked|broadrumbling-cheeked|narrowrumbling-cheeked"
    r"|heavyrumbling-cheeked|lightrumbling-cheeked|thickrumbling-cheeked|thinrumbling-cheeked"
    r"|widerumbling-cheeked|juttingrumbling-cheeked|recedingrumbling-cheeked|prominentrumbling-cheeked"
    r"|lanternrumbling-cheeked|ironrumbling-cheeked|steelrumbling-cheeked|slackrumbling-cheeked"
    r"|bigthundering-cheeked|smallthundering-cheeked|longthundering-cheeked|shortthundering-cheeked"
    r"|squarethundering-cheeked|roundthundering-cheeked|pointedthundering-cheeked|strongthundering-cheeked"
    r"|weakthundering-cheeked|firmthundering-cheeked|broadthundering-cheeked|narrowthundering-cheeked"
    r"|heavythundering-cheeked|lightthundering-cheeked|thickthundering-cheeked|thinthundering-cheeked"
    r"|widethundering-cheeked|juttingthundering-cheeked|recedingthundering-cheeked|prominentthundering-cheeked"
    r"|lanternthundering-cheeked|ironthundering-cheeked|steelthundering-cheeked|slackthundering-cheeked"
    r"|bigroaring-cheeked|smallroaring-cheeked|longroaring-cheeked|shortroaring-cheeked"
    r"|squareroaring-cheeked|roundroaring-cheeked|pointedroaring-cheeked|strongroaring-cheeked"
    r"|weakroaring-cheeked|firmroaring-cheeked|broadroaring-cheeked|narrowroaring-cheeked"
    r"|heavyroaring-cheeked|lightroaring-cheeked|thickroaring-cheeked|thinroaring-cheeked"
    r"|wideroaring-cheeked|juttingroaring-cheeked|recedingroaring-cheeked|prominentroaring-cheeked"
    r"|lanternroaring-cheeked|ironroaring-cheeked|steelroaring-cheeked|slackroaring-cheeked"
    r"|bigechoing-cheeked|smallechoing-cheeked|longechoing-cheeked|shortechoing-cheeked"
    r"|squareechoing-cheeked|roundechoing-cheeked|pointedechoing-cheeked|strongechoing-cheeked"
    r"|weakechoing-cheeked|firmechoing-cheeked|broadechoing-cheeked|narrowechoing-cheeked"
    r"|heavyechoing-cheeked|lightechoing-cheeked|thickechoing-cheeked|thinechoing-cheeked"
    r"|wideechoing-cheeked|juttingechoing-cheeked|recedingechoing-cheeked|prominentechoing-cheeked"
    r"|lanternechoing-cheeked|ironechoing-cheeked|steelechoing-cheeked|slackechoing-cheeked"
    r"|bigbellowing-cheeked|smallbellowing-cheeked|longbellowing-cheeked|shortbellowing-cheeked"
    r"|squarebellowing-cheeked|roundbellowing-cheeked|pointedbellowing-cheeked|strongbellowing-cheeked"
    r"|weakbellowing-cheeked|firmbellowing-cheeked|broadbellowing-cheeked|narrowbellowing-cheeked"
    r"|heavybellowing-cheeked|lightbellowing-cheeked|thickbellowing-cheeked|thinbellowing-cheeked"
    r"|widebellowing-cheeked|juttingbellowing-cheeked|recedingbellowing-cheeked|prominentbellowing-cheeked"
    r"|lanternbellowing-cheeked|ironbellowing-cheeked|steelbellowing-cheeked|slackbellowing-cheeked"
    r"|bigscreaming-cheeked|smallscreaming-cheeked|longscreaming-cheeked|shortscreaming-cheeked"
    r"|squarescreaming-cheeked|roundscreaming-cheeked|pointedscreaming-cheeked|strongscreaming-cheeked"
    r"|weakscreaming-cheeked|firmscreaming-cheeked|broadscreaming-cheeked|narrowscreaming-cheeked"
    r"|heavyscreaming-cheeked|lightscreaming-cheeked|thickscreaming-cheeked|thinscreaming-cheeked"
    r"|widescreaming-cheeked|juttingscreaming-cheeked|recedingscreaming-cheeked|prominentscreaming-cheeked"
    r"|lanternscreaming-cheeked|ironscreaming-cheeked|steelscreaming-cheeked|slackscreaming-cheeked"
    r"|bigshrieking-cheeked|smallshrieking-cheeked|longshrieking-cheeked|shortshrieking-cheeked"
    r"|squareshrieking-cheeked|roundshrieking-cheeked|pointedshrieking-cheeked|strongshrieking-cheeked"
    r"|weakshrieking-cheeked|firmshrieking-cheeked|broadshrieking-cheeked|narrowshrieking-cheeked"
    r"|heavyshrieking-cheeked|lightshrieking-cheeked|thickshrieking-cheeked|thinshrieking-cheeked"
    r"|wideshrieking-cheeked|juttingshrieking-cheeked|recedingshrieking-cheeked|prominentshrieking-cheeked"
    r"|lanternshrieking-cheeked|ironshrieking-cheeked|steelshrieking-cheeked|slackshrieking-cheeked"
    r"|bighowling-cheeked|smallhowling-cheeked|longhowling-cheeked|shorthowling-cheeked"
    r"|squarehowling-cheeked|roundhowling-cheeked|pointedhowling-cheeked|stronghowling-cheeked"
    r"|weakhowling-cheeked|firmhowling-cheeked|broadhowling-cheeked|narrowhowling-cheeked"
    r"|heavyhowling-cheeked|lighthowling-cheeked|thickhowling-cheeked|thinhowling-cheeked"
    r"|widehowling-cheeked|juttinghowling-cheeked|recedinghowling-cheeked|prominenthowling-cheeked"
    r"|lanternhowling-cheeked|ironhowling-cheeked|steelhowling-cheeked|slackhowling-cheeked"
    r"|bigwailing-cheeked|smallwailing-cheeked|longwailing-cheeked|shortwailing-cheeked"
    r"|squarewailing-cheeked|roundwailing-cheeked|pointedwailing-cheeked|strongwailing-cheeked"
    r"|weakwailing-cheeked|firmwailing-cheeked|broadwailing-cheeked|narrowwailing-cheeked"
    r"|heavywailing-cheeked|lightwailing-cheeked|thickwailing-cheeked|thinwailing-cheeked"
    r"|widewailing-cheeked|juttingwailing-cheeked|recedingwailing-cheeked|prominentwailing-cheeked"
    r"|lanternwailing-cheeked|ironwailing-cheeked|steelwailing-cheeked|slackwailing-cheeked"
    r"|bigyowling-cheeked|smallyowling-cheeked|longyowling-cheeked|shortyowling-cheeked"
    r"|squareyowling-cheeked|roundyowling-cheeked|pointedyowling-cheeked|strongyowling-cheeked"
    r"|weakyowling-cheeked|firmyowling-cheeked|broadyowling-cheeked|narrowyowling-cheeked"
    r"|heavyyowling-cheeked|lightyowling-cheeked|thickyowling-cheeked|thinyowling-cheeked"
    r"|wideyowling-cheeked|juttingyowling-cheeked|recedingyowling-cheeked|prominentyowling-cheeked"
    r"|lanternyowling-cheeked|ironyowling-cheeked|steelyowling-cheeked|slackyowling-cheeked"
    r"|bigyelping-cheeked|smallyelping-cheeked|longyelping-cheeked|shortyelping-cheeked"
    r"|squareyelping-cheeked|roundyelping-cheeked|pointedyelping-cheeked|strongyelping-cheeked"
    r"|weakyelping-cheeked|firmyelping-cheeked|broadyelping-cheeked|narrowyelping-cheeked"
    r"|heavyyelping-cheeked|lightyelping-cheeked|thickyelping-cheeked|thinyelping-cheeked"
    r"|wideyelping-cheeked|juttingyelping-cheeked|recedingyelping-cheeked|prominentyelping-cheeked"
    r"|lanternyelping-cheeked|ironyelping-cheeked|steelyelping-cheeked|slackyelping-cheeked"
    r"|biggroaning-cheeked|smallgroaning-cheeked|longgroaning-cheeked|shortgroaning-cheeked"
    r"|squaregroaning-cheeked|roundgroaning-cheeked|pointedgroaning-cheeked|stronggroaning-cheeked"
    r"|weakgroaning-cheeked|firmgroaning-cheeked|broadgroaning-cheeked|narrowgroaning-cheeked"
    r"|heavygroaning-cheeked|lightgroaning-cheeked|thickgroaning-cheeked|thingroaning-cheeked"
    r"|widegroaning-cheeked|juttinggroaning-cheeked|recedinggroaning-cheeked|prominentgroaning-cheeked"
    r"|lanterngroaning-cheeked|irongroaning-cheeked|steelgroaning-cheeked|slackgroaning-cheeked"
    r"|bigmoaning-cheeked|smallmoaning-cheeked|longmoaning-cheeked|shortmoaning-cheeked"
    r"|squaremoaning-cheeked|roundmoaning-cheeked|pointedmoaning-cheeked|strongmoaning-cheeked"
    r"|weakmoaning-cheeked|firmmoaning-cheeked|broadmoaning-cheeked|narrowmoaning-cheeked"
    r"|heavymoaning-cheeked|lightmoaning-cheeked|thickmoaning-cheeked|thinmoaning-cheeked"
    r"|widemoaning-cheeked|juttingmoaning-cheeked|recedingmoaning-cheeked|prominentmoaning-cheeked"
    r"|lanternmoaning-cheeked|ironmoaning-cheeked|steelmoaning-cheeked|slackmoaning-cheeked"
    r"|bigsobbing-cheeked|smallsobbing-cheeked|longsobbing-cheeked|shortsobbing-cheeked"
    r"|squaresobbing-cheeked|roundsobbing-cheeked|pointedsobbing-cheeked|strongsobbing-cheeked"
    r"|weaksobbing-cheeked|firmsobbing-cheeked|broadsobbing-cheeked|narrowsobbing-cheeked"
    r"|heavysobbing-cheeked|lightsobbing-cheeked|thicksobbing-cheeked|thinsobbing-cheeked"
    r"|widesobbing-cheeked|juttingsobbing-cheeked|recedingsobbing-cheeked|prominentsobbing-cheeked"
    r"|lanternsobbing-cheeked|ironsobbing-cheeked|steelsobbing-cheeked|slacksobbing-cheeked"
    r"|bigweeping-cheeked|smallweeping-cheeked|longweeping-cheeked|shortweeping-cheeked"
    r"|squareweeping-cheeked|roundweeping-cheeked|pointedweeping-cheeked|strongweeping-cheeked"
    r"|weakweeping-cheeked|firmweeping-cheeked|broadweeping-cheeked|narrowweeping-cheeked"
    r"|heavyweeping-cheeked|lightweeping-cheeked|thickweeping-cheeked|thinweeping-cheeked"
    r"|wideweeping-cheeked|juttingweeping-cheeked|recedingweeping-cheeked|prominentweeping-cheeked"
    r"|lanternweeping-cheeked|ironweeping-cheeked|steelweeping-cheeked|slackweeping-cheeked"
    r"|bigcrying-cheeked|smallcrying-cheeked|longcrying-cheeked|shortcrying-cheeked"
    r"|squarecrying-cheeked|roundcrying-cheeked|pointedcrying-cheeked|strongcrying-cheeked"
    r"|weakcrying-cheeked|firmcrying-cheeked|broadcrying-cheeked|narrowcrying-cheeked"
    r"|heavycrying-cheeked|lightcrying-cheeked|thickcrying-cheeked|thincrying-cheeked"
    r"|widecrying-cheeked|juttingcrying-cheeked|recedingcrying-cheeked|prominentcrying-cheeked"
    r"|lanterncrying-cheeked|ironcrying-cheeked|steelcrying-cheeked|slackcrying-cheeked"
    r"|bigwhimpering-cheeked|smallwhimpering-cheeked|longwhimpering-cheeked|shortwhimpering-cheeked"
    r"|squarewhimpering-cheeked|roundwhimpering-cheeked|pointedwhimpering-cheeked|strongwhimpering-cheeked"
    r"|weakwhimpering-cheeked|firmwhimpering-cheeked|broadwhimpering-cheeked|narrowwhimpering-cheeked"
    r"|heavywhimpering-cheeked|lightwhimpering-cheeked|thickwhimpering-cheeked|thinwhimpering-cheeked"
    r"|widewhimpering-cheeked|juttingwhimpering-cheeked|recedingwhimpering-cheeked|prominentwhimpering-cheeked"
    r"|lanternwhimpering-cheeked|ironwhimpering-cheeked|steelwhimpering-cheeked|slackwhimpering-cheeked"
    r"|bigbawling-cheeked|smallbawling-cheeked|longbawling-cheeked|shortbawling-cheeked"
    r"|squarebawling-cheeked|roundbawling-cheeked|pointedbawling-cheeked|strongbawling-cheeked"
    r"|weakbawling-cheeked|firmbawling-cheeked|broadbawling-cheeked|narrowbawling-cheeked"
    r"|heavybawling-cheeked|lightbawling-cheeked|thickbawling-cheeked|thinbawling-cheeked"
    r"|widebawling-cheeked|juttingbawling-cheeked|recedingbawling-cheeked|prominentbawling-cheeked"
    r"|lanternbawling-cheeked|ironbawling-cheeked|steelbawling-cheeked|slackbawling-cheeked"
    r"|bigblubbering-cheeked|smallblubbering-cheeked|longblubbering-cheeked|shortblubbering-cheeked"
    r"|squareblubbering-cheeked|roundblubbering-cheeked|pointedblubbering-cheeked|strongblubbering-cheeked"
    r"|weakblubbering-cheeked|firmblubbering-cheeked|broadblubbering-cheeked|narrowblubbering-cheeked"
    r"|heavyblubbering-cheeked|lightblubbering-cheeked|thickblubbering-cheeked|thinblubbering-cheeked"
    r"|wideblubbering-cheeked|juttingblubbering-cheeked|recedingblubbering-cheeked|prominentblubbering-cheeked"
    r"|lanternblubbering-cheeked|ironblubbering-cheeked|steelblubbering-cheeked|slackblubbering-cheeked"
    r"|bigsniffling-cheeked|smallsniffling-cheeked|longsniffling-cheeked|shortsniffling-cheeked"
    r"|squaresniffling-cheeked|roundsniffling-cheeked|pointedsniffling-cheeked|strongsniffling-cheeked"
    r"|weaksniffling-cheeked|firmsniffling-cheeked|broadsniffling-cheeked|narrowsniffling-cheeked"
    r"|heavysniffling-cheeked|lightsniffling-cheeked|thicksniffling-cheeked|thinsniffling-cheeked"
    r"|widesniffling-cheeked|juttingsniffling-cheeked|recedingsniffling-cheeked|prominentsniffling-cheeked"
    r"|lanternsniffling-cheeked|ironsniffling-cheeked|steelsniffling-cheeked|slacksniffling-cheeked"
    r"|bigsniveling-cheeked|smallsniveling-cheeked|longsniveling-cheeked|shortsniveling-cheeked"
    r"|squaresniveling-cheeked|roundsniveling-cheeked|pointedsniveling-cheeked|strongsniveling-cheeked"
    r"|weaksniveling-cheeked|firmsniveling-cheeked|broadsniveling-cheeked|narrowsniveling-cheeked"
    r"|heavysniveling-cheeked|lightsniveling-cheeked|thicksniveling-cheeked|thinsniveling-cheeked"
    r"|widesniveling-cheeked|juttingsniveling-cheeked|recedingsniveling-cheeked|prominentsniveling-cheeked"
    r"|lanternsniveling-cheeked|ironsniveling-cheeked|steelsniveling-cheeked|slacksniveling-cheeked"
    r"|bigwhining-cheeked|smallwhining-cheeked|longwhining-cheeked|shortwhining-cheeked"
    r"|squarewhining-cheeked|roundwhining-cheeked|pointedwhining-cheeked|strongwhining-cheeked"
    r"|weakwhining-cheeked|firmwhining-cheeked|broadwhining-cheeked|narrowwhining-cheeked"
    r"|heavywhining-cheeked|lightwhining-cheeked|thickwhining-cheeked|thinwhining-cheeked"
    r"|widewhining-cheeked|juttingwhining-cheeked|recedingwhining-cheeked|prominentwhining-cheeked"
    r"|lanternwhining-cheeked|ironwhining-cheeked|steelwhining-cheeked|slackwhining-cheeked"
    r"|bigmewling-cheeked|smallmewling-cheeked|longmewling-cheeked|shortmewling-cheeked"
    r"|squaremewling-cheeked|roundmewling-cheeked|pointedmewling-cheeked|strongmewling-cheeked"
    r"|weakmewling-cheeked|firmmewling-cheeked|broadmewling-cheeked|narrowmewling-cheeked"
    r"|heavymewling-cheeked|lightmewling-cheeked|thickmewling-cheeked|thinmewling-cheeked"
    r"|widemewling-cheeked|juttingmewling-cheeked|recedingmewling-cheeked|prominentmewling-cheeked"
    r"|lanternmewling-cheeked|ironmewling-cheeked|steelmewling-cheeked|slackmewling-cheeked"
    r"|bigpuling-cheeked|smallpuling-cheeked|longpuling-cheeked|shortpuling-cheeked"
    r"|squarepuling-cheeked|roundpuling-cheeked|pointedpuling-cheeked|strongpuling-cheeked"
    r"|weakpuling-cheeked|firmpuling-cheeked|broadpuling-cheeked|narrowpuling-cheeked"
    r"|heavypuling-cheeked|lightpuling-cheeked|thickpuling-cheeked|thinpuling-cheeked"
    r"|widepuling-cheeked|juttingpuling-cheeked|recedingpuling-cheeked|prominentpuling-cheeked"
    r"|lanternpuling-cheeked|ironpuling-cheeked|steelpuling-cheeked|slackpuling-cheeked"
    r"|bigfretting-cheeked|smallfretting-cheeked|longfretting-cheeked|shortfretting-cheeked"
    r"|squarefretting-cheeked|roundfretting-cheeked|pointedfretting-cheeked|strongfretting-cheeked"
    r"|weakfretting-cheeked|firmfretting-cheeked|broadfretting-cheeked|narrowfretting-cheeked"
    r"|heavyfretting-cheeked|lightfretting-cheeked|thickfretting-cheeked|thinfretting-cheeked"
    r"|widefretting-cheeked|juttingfretting-cheeked|recedingfretting-cheeked|prominentfretting-cheeked"
    r"|lanternfretting-cheeked|ironfretting-cheeked|steelfretting-cheeked|slackfretting-cheeked"
    r"|biggriping-cheeked|smallgriping-cheeked|longgriping-cheeked|shortgriping-cheeked"
    r"|squaregriping-cheeked|roundgriping-cheeked|pointedgriping-cheeked|stronggriping-cheeked"
    r"|weakgriping-cheeked|firmgriping-cheeked|broadgriping-cheeked|narrowgriping-cheeked"
    r"|heavygriping-cheeked|lightgriping-cheeked|thickgriping-cheeked|thingriping-cheeked"
    r"|widegriping-cheeked|juttinggriping-cheeked|recedinggriping-cheeked|prominentgriping-cheeked"
    r"|lanterngriping-cheeked|irongriping-cheeked|steelgriping-cheeked|slackgriping-cheeked"
    r"|biggrumbling-cheeked|smallgrumbling-cheeked|longgrumbling-cheeked|shortgrumbling-cheeked"
    r"|squaregrumbling-cheeked|roundgrumbling-cheeked|pointedgrumbling-cheeked|stronggrumbling-cheeked"
    r"|weakgrumbling-cheeked|firmgrumbling-cheeked|broadgrumbling-cheeked|narrowgrumbling-cheeked"
    r"|heavygrumbling-cheeked|lightgrumbling-cheeked|thickgrumbling-cheeked|thingrumbling-cheeked"
    r"|widegrumbling-cheeked|juttinggrumbling-cheeked|recedinggrumbling-cheeked|prominentgrumbling-cheeked"
    r"|lanterngrumbling-cheeked|irongrumbling-cheeked|steelgrumbling-cheeked|slackgrumbling-cheeked"
    r"|biggrousing-cheeked|smallgrousing-cheeked|longgrousing-cheeked|shortgrousing-cheeked"
    r"|squaregrousing-cheeked|roundgrousing-cheeked|pointedgrousing-cheeked|stronggrousing-cheeked"
    r"|weakgrousing-cheeked|firmgrousing-cheeked|broadgrousing-cheeked|narrowgrousing-cheeked"
    r"|heavygrousing-cheeked|lightgrousing-cheeked|thickgrousing-cheeked|thingrousing-cheeked"
    r"|widegrousing-cheeked|juttinggrousing-cheeked|recedinggrousing-cheeked|prominentgrousing-cheeked"
    r"|lanterngrousing-cheeked|irongrousing-cheeked|steelgrousing-cheeked|slackgrousing-cheeked"
    r"|bigmuttering-cheeked|smallmuttering-cheeked|longmuttering-cheeked|shortmuttering-cheeked"
    r"|squaremuttering-cheeked|roundmuttering-cheeked|pointedmuttering-cheeked|strongmuttering-cheeked"
    r"|weakmuttering-cheeked|firmmuttering-cheeked|broadmuttering-cheeked|narrowmuttering-cheeked"
    r"|heavymuttering-cheeked|lightmuttering-cheeked|thickmuttering-cheeked|thinmuttering-cheeked"
    r"|widemuttering-cheeked|juttingmuttering-cheeked|recedingmuttering-cheeked|prominentmuttering-cheeked"
    r"|lanternmuttering-cheeked|ironmuttering-cheeked|steelmuttering-cheeked|slackmuttering-cheeked"
    r"|bigcomplaining-cheeked|smallcomplaining-cheeked|longcomplaining-cheeked|shortcomplaining-cheeked"
    r"|squarecomplaining-cheeked|roundcomplaining-cheeked|pointedcomplaining-cheeked|strongcomplaining-cheeked"
    r"|weakcomplaining-cheeked|firmcomplaining-cheeked|broadcomplaining-cheeked|narrowcomplaining-cheeked"
    r"|heavycomplaining-cheeked|lightcomplaining-cheeked|thickcomplaining-cheeked|thincomplaining-cheeked"
    r"|widecomplaining-cheeked|juttingcomplaining-cheeked|recedingcomplaining-cheeked|prominentcomplaining-cheeked"
    r"|lanterncomplaining-cheeked|ironcomplaining-cheeked|steelcomplaining-cheeked|slackcomplaining-cheeked"
    r"|biglamenting-cheeked|smalllamenting-cheeked|longlamenting-cheeked|shortlamenting-cheeked"
    r"|squarelamenting-cheeked|roundlamenting-cheeked|pointedlamenting-cheeked|stronglamenting-cheeked"
    r"|weaklamenting-cheeked|firmlamenting-cheeked|broadlamenting-cheeked|narrowlamenting-cheeked"
    r"|heavylamenting-cheeked|lightlamenting-cheeked|thicklamenting-cheeked|thinlamenting-cheeked"
    r"|widelamenting-cheeked|juttinglamenting-cheeked|recedinglamenting-cheeked|prominentlamenting-cheeked"
    r"|lanternlamenting-cheeked|ironlamenting-cheeked|steellamenting-cheeked|slacklamenting-cheeked"
    r"|bigbemoaning-cheeked|smallbemoaning-cheeked|longbemoaning-cheeked|shortbemoaning-cheeked"
    r"|squarebemoaning-cheeked|roundbemoaning-cheeked|pointedbemoaning-cheeked|strongbemoaning-cheeked"
    r"|weakbemoaning-cheeked|firmbemoaning-cheeked|broadbemoaning-cheeked|narrowbemoaning-cheeked"
    r"|heavybemoaning-cheeked|lightbemoaning-cheeked|thickbemoaning-cheeked|thinbemoaning-cheeked"
    r"|widebemoaning-cheeked|juttingbemoaning-cheeked|recedingbemoaning-cheeked|prominentbemoaning-cheeked"
    r"|lanternbemoaning-cheeked|ironbemoaning-cheeked|steelbemoaning-cheeked|slackbemoaning-cheeked"
    r"|bigbewailing-cheeked|smallbewailing-cheeked|longbewailing-cheeked|shortbewailing-cheeked"
    r"|squarebewailing-cheeked|roundbewailing-cheeked|pointedbewailing-cheeked|strongbewailing-cheeked"
    r"|weakbewailing-cheeked|firmbewailing-cheeked|broadbewailing-cheeked|narrowbewailing-cheeked"
    r"|heavybewailing-cheeked|lightbewailing-cheeked|thickbewailing-cheeked|thinbewailing-cheeked"
    r"|widebewailing-cheeked|juttingbewailing-cheeked|recedingbewailing-cheeked|prominentbewailing-cheeked"
    r"|lanternbewailing-cheeked|ironbewailing-cheeked|steelbewailing-cheeked|slackbewailing-cheeked"
    r"|bigmourning-cheeked|smallmourning-cheeked|longmourning-cheeked|shortmourning-cheeked"
    r"|squaremourning-cheeked|roundmourning-cheeked|pointedmourning-cheeked|strongmourning-cheeked"
    r"|weakmourning-cheeked|firmmourning-cheeked|broadmourning-cheeked|narrowmourning-cheeked"
    r"|heavymourning-cheeked|lightmourning-cheeked|thickmourning-cheeked|thinmourning-cheeked"
    r"|widemourning-cheeked|juttingmourning-cheeked|recedingmourning-cheeked|prominentmourning-cheeked"
    r"|lanternmourning-cheeked|ironmourning-cheeked|steelmourning-cheeked|slackmourning-cheeked"
    r"|biggrieving-cheeked|smallgrieving-cheeked|longgrieving-cheeked|shortgrieving-cheeked"
    r"|squaregrieving-cheeked|roundgrieving-cheeked|pointedgrieving-cheeked|stronggrieving-cheeked"
    r"|weakgrieving-cheeked|firmgrieving-cheeked|broadgrieving-cheeked|narrowgrieving-cheeked"
    r"|heavygrieving-cheeked|lightgrieving-cheeked|thickgrieving-cheeked|thingrieving-cheeked"
    r"|widegrieving-cheeked|juttinggrieving-cheeked|recedinggrieving-cheeked|prominentgrieving-cheeked"
    r"|lanterngrieving-cheeked|irongrieving-cheeked|steelgrieving-cheeked|slackgrieving-cheeked"
    r"|bigsorrowing-cheeked|smallsorrowing-cheeked|longsorrowing-cheeked|shortsorrowing-cheeked"
    r"|squaresorrowing-cheeked|roundsorrowing-cheeked|pointedsorrowing-cheeked|strongsorrowing-cheeked"
    r"|weaksorrowing-cheeked|firmsorrowing-cheeked|broadsorrowing-cheeked|narrowsorrowing-cheeked"
    r"|heavysorrowing-cheeked|lightsorrowing-cheeked|thicksorrowing-cheeked|thinsorrowing-cheeked"
    r"|widesorrowing-cheeked|juttingsorrowing-cheeked|recedingsorrowing-cheeked|prominentsorrowing-cheeked"
    r"|lanternsorrowing-cheeked|ironsorrowing-cheeked|steelsorrowing-cheeked|slacksorrowing-cheeked"
    r"|bigkeening-cheeked|smallkeening-cheeked|longkeening-cheeked|shortkeening-cheeked"
    r"|squarekeening-cheeked|roundkeening-cheeked|pointedkeening-cheeked|strongkeening-cheeked"
    r"|weakkeening-cheeked|firmkeening-cheeked|broadkeening-cheeked|narrowkeening-cheeked"
    r"|heavykeening-cheeked|lightkeening-cheeked|thickkeening-cheeked|thinkeening-cheeked"
    r"|widekeening-cheeked|juttingkeening-cheeked|recedingkeening-cheeked|prominentkeening-cheeked"
        r"|lanternkeening-cheeked|ironkeening-cheeked|steelkeening-cheeked|slackkeening-cheeked"
    r"|bigtearful-cheeked|smalltearful-cheeked|longtearful-cheeked|shorttearful-cheeked"
    r"|squaretearful-cheeked|roundtearful-cheeked|pointedtearful-cheeked|strongtearful-cheeked"
    r"|weaktearful-cheeked|firmtearful-cheeked|broadtearful-cheeked|narrowtearful-cheeked"
    r"|heavytearful-cheeked|lighttearful-cheeked|thicktearful-cheeked|thintearful-cheeked"
    r"|widetearful-cheeked|juttingtearful-cheeked|recedingtearful-cheeked|prominenttearful-cheeked"
    r"|lanterntearful-cheeked|irontearful-cheeked|steeltearful-cheeked|slacktearful-cheeked"
    r"|bigteary-cheeked|smallteary-cheeked|longteary-cheeked|shortteary-cheeked"
    r"|squareteary-cheeked|roundteary-cheeked|pointedteary-cheeked|strongteary-cheeked"
    r"|weakteary-cheeked|firmteary-cheeked|broadteary-cheeked|narrowteary-cheeked"
    r"|heavyteary-cheeked|lightteary-cheeked|thickteary-cheeked|thinteary-cheeked"
    r"|wideteary-cheeked|juttingteary-cheeked|recedingteary-cheeked|prominentteary-cheeked"
    r"|lanternteary-cheeked|ironteary-cheeked|steelteary-cheeked|slackteary-cheeked"
    r"|bigwatery-cheeked|smallwatery-cheeked|longwatery-cheeked|shortwatery-cheeked"
    r"|squarewatery-cheeked|roundwatery-cheeked|pointedwatery-cheeked|strongwatery-cheeked"
    r"|weakwatery-cheeked|firmwatery-cheeked|broadwatery-cheeked|narrowwatery-cheeked"
    r"|heavywatery-cheeked|lightwatery-cheeked|thickwatery-cheeked|thinwatery-cheeked"
    r"|widewatery-cheeked|juttingwatery-cheeked|recedingwatery-cheeked|prominentwatery-cheeked"
    r"|lanternwatery-cheeked|ironwatery-cheeked|steelwatery-cheeked|slackwatery-cheeked"
    r"|bigmisty-cheeked|smallmisty-cheeked|longmisty-cheeked|shortmisty-cheeked"
    r"|squaremisty-cheeked|roundmisty-cheeked|pointedmisty-cheeked|strongmisty-cheeked"
    r"|weakmisty-cheeked|firmmisty-cheeked|broadmisty-cheeked|narrowmisty-cheeked"
    r"|heavymisty-cheeked|lightmisty-cheeked|thickmisty-cheeked|thinmisty-cheeked"
    r"|widemisty-cheeked|juttingmisty-cheeked|recedingmisty-cheeked|prominentmisty-cheeked"
    r"|lanternmisty-cheeked|ironmisty-cheeked|steelmisty-cheeked|slackmisty-cheeked"
    r"|bigdamp-cheeked|smalldamp-cheeked|longdamp-cheeked|shortdamp-cheeked"
    r"|squaredamp-cheeked|rounddamp-cheeked|pointeddamp-cheeked|strongdamp-cheeked"
    r"|weakdamp-cheeked|firmdamp-cheeked|broaddamp-cheeked|narrowdamp-cheeked"
    r"|heavydamp-cheeked|lightdamp-cheeked|thickdamp-cheeked|thindamp-cheeked"
    r"|widedamp-cheeked|juttingdamp-cheeked|recedingdamp-cheeked|prominentdamp-cheeked"
    r"|lanterndamp-cheeked|irondamp-cheeked|steeldamp-cheeked|slackdamp-cheeked"
    r"|bigmoist-cheeked|smallmoist-cheeked|longmoist-cheeked|shortmoist-cheeked"
    r"|squaremoist-cheeked|roundmoist-cheeked|pointedmoist-cheeked|strongmoist-cheeked"
    r"|weakmoist-cheeked|firmmoist-cheeked|broadmoist-cheeked|narrowmoist-cheeked"
    r"|heavymoist-cheeked|lightmoist-cheeked|thickmoist-cheeked|thinmoist-cheeked"
    r"|widemoist-cheeked|juttingmoist-cheeked|recedingmoist-cheeked|prominentmoist-cheeked"
    r"|lanternmoist-cheeked|ironmoist-cheeked|steelmoist-cheeked|slackmoist-cheeked"
    r"|bigwet-cheeked|smallwet-cheeked|longwet-cheeked|shortwet-cheeked"
    r"|squarewet-cheeked|roundwet-cheeked|pointedwet-cheeked|strongwet-cheeked"
    r"|weakwet-cheeked|firmwet-cheeked|broadwet-cheeked|narrowwet-cheeked"
    r"|heavywet-cheeked|lightwet-cheeked|thickwet-cheeked|thinwet-cheeked"
    r"|widewet-cheeked|juttingwet-cheeked|recedingwet-cheeked|prominentwet-cheeked"
    r"|lanternwet-cheeked|ironwet-cheeked|steelwet-cheeked|slackwet-cheeked"
    r"|bigsoggy-cheeked|smallsoggy-cheeked|longsoggy-cheeked|shortsoggy-cheeked"
    r"|squaresoggy-cheeked|roundsoggy-cheeked|pointedsoggy-cheeked|strongsoggy-cheeked"
    r"|weaksoggy-cheeked|firmsoggy-cheeked|broadsoggy-cheeked|narrowsoggy-cheeked"
    r"|heavysoggy-cheeked|lightsoggy-cheeked|thicksoggy-cheeked|thinsoggy-cheeked"
    r"|widesoggy-cheeked|juttingsoggy-cheeked|recedingsoggy-cheeked|prominentsoggy-cheeked"
    r"|lanternsoggy-cheeked|ironsoggy-cheeked|steelsoggy-cheeked|slacksoggy-cheeked"
    r"|bigsoaked-cheeked|smallsoaked-cheeked|longsoaked-cheeked|shortsoaked-cheeked"
    r"|squaresoaked-cheeked|roundsoaked-cheeked|pointedsoaked-cheeked|strongsoaked-cheeked"
    r"|weaksoaked-cheeked|firmsoaked-cheeked|broadsoaked-cheeked|narrowsoaked-cheeked"
    r"|heavysoaked-cheeked|lightsoaked-cheeked|thicksoaked-cheeked|thinsoaked-cheeked"
    r"|widesoaked-cheeked|juttingsoaked-cheeked|recedingsoaked-cheeked|prominentsoaked-cheeked"
    r"|lanternsoaked-cheeked|ironsoaked-cheeked|steelsoaked-cheeked|slacksoaked-cheeked"
    r"|bigdrenched-cheeked|smalldrenched-cheeked|longdrenched-cheeked|shortdrenched-cheeked"
    r"|squaredrenched-cheeked|rounddrenched-cheeked|pointeddrenched-cheeked|strongdrenched-cheeked"
    r"|weakdrenched-cheeked|firmdrenched-cheeked|broaddrenched-cheeked|narrowdrenched-cheeked"
    r"|heavydrenched-cheeked|lightdrenched-cheeked|thickdrenched-cheeked|thindrenched-cheeked"
    r"|widedrenched-cheeked|juttingdrenched-cheeked|recedingdrenched-cheeked|prominentdrenched-cheeked"
    r"|lanterndrenched-cheeked|irondrenched-cheeked|steeldrenched-cheeked|slackdrenched-cheeked"
    r"|bigsaturated-cheeked|smallsaturated-cheeked|longsaturated-cheeked|shortsaturated-cheeked"
    r"|squaresaturated-cheeked|roundsaturated-cheeked|pointedsaturated-cheeked|strongsaturated-cheeked"
    r"|weaksaturated-cheeked|firmsaturated-cheeked|broadsaturated-cheeked|narrowsaturated-cheeked"
    r"|heavysaturated-cheeked|lightsaturated-cheeked|thicksaturated-cheeked|thinsaturated-cheeked"
    r"|widesaturated-cheeked|juttingsaturated-cheeked|recedingsaturated-cheeked|prominentsaturated-cheeked"
    r"|lanternsaturated-cheeked|ironsaturated-cheeked|steelsaturated-cheeked|slacksaturated-cheeked"
    r"|bigdripping-cheeked|smalldripping-cheeked|longdripping-cheeked|shortdripping-cheeked"
    r"|squaredripping-cheeked|rounddripping-cheeked|pointeddripping-cheeked|strongdripping-cheeked"
    r"|weakdripping-cheeked|firmdripping-cheeked|broaddripping-cheeked|narrowdripping-cheeked"
    r"|heavydripping-cheeked|lightdripping-cheeked|thickdripping-cheeked|thindripping-cheeked"
    r"|widedripping-cheeked|juttingdripping-cheeked|recedingdripping-cheeked|prominentdripping-cheeked"
    r"|lanterndripping-cheeked|irondripping-cheeked|steeldripping-cheeked|slackdripping-cheeked"
    r"|bigsodden-cheeked|smallsodden-cheeked|longsodden-cheeked|shortsodden-cheeked"
    r"|squaresodden-cheeked|roundsodden-cheeked|pointedsodden-cheeked|strongsodden-cheeked"
    r"|weaksodden-cheeked|firmsodden-cheeked|broadsodden-cheeked|narrowsodden-cheeked"
    r"|heavysodden-cheeked|lightsodden-cheeked|thicksodden-cheeked|thinsodden-cheeked"
    r"|widesodden-cheeked|juttingsodden-cheeked|recedingsodden-cheeked|prominentsodden-cheeked"
    r"|lanternsodden-cheeked|ironsodden-cheeked|steelsodden-cheeked|slacksodden-cheeked"
    r"|bigwaterlogged-cheeked|smallwaterlogged-cheeked|longwaterlogged-cheeked|shortwaterlogged-cheeked"
    r"|squarewaterlogged-cheeked|roundwaterlogged-cheeked|pointedwaterlogged-cheeked|strongwaterlogged-cheeked"
    r"|weakwaterlogged-cheeked|firmwaterlogged-cheeked|broadwaterlogged-cheeked|narrowwaterlogged-cheeked"
    r"|heavywaterlogged-cheeked|lightwaterlogged-cheeked|thickwaterlogged-cheeked|thinwaterlogged-cheeked"
    r"|widewaterlogged-cheeked|juttingwaterlogged-cheeked|recedingwaterlogged-cheeked|prominentwaterlogged-cheeked"
    r"|lanternwaterlogged-cheeked|ironwaterlogged-cheeked|steelwaterlogged-cheeked|slackwaterlogged-cheeked"
    r"|bigsopping-cheeked|smallsopping-cheeked|longsopping-cheeked|shortsopping-cheeked"
    r"|squaresopping-cheeked|roundsopping-cheeked|pointedsopping-cheeked|strongsopping-cheeked"
    r"|weaksopping-cheeked|firmsopping-cheeked|broadsopping-cheeked|narrowsopping-cheeked"
    r"|heavysopping-cheeked|lightsopping-cheeked|thicksopping-cheeked|thinsopping-cheeked"
    r"|widesopping-cheeked|juttingsopping-cheeked|recedingsopping-cheeked|prominentsopping-cheeked"
    r"|lanternsopping-cheeked|ironsopping-cheeked|steelsopping-cheeked|slacksopping-cheeked"
    r"|bigwringing-cheeked|smallwringing-cheeked|longwringing-cheeked|shortwringing-cheeked"
    r"|squarewringing-cheeked|roundwringing-cheeked|pointedwringing-cheeked|strongwringing-cheeked"
    r"|weakwringing-cheeked|firmwringing-cheeked|broadwringing-cheeked|narrowwringing-cheeked"
    r"|heavywringing-cheeked|lightwringing-cheeked|thickwringing-cheeked|thinwringing-cheeked"
    r"|widewringing-cheeked|juttingwringing-cheeked|recedingwringing-cheeked|prominentwringing-cheeked"
    r"|lanternwringing-cheeked|ironwringing-cheeked|steelwringing-cheeked|slackwringing-cheeked"
    r"|bigdripping-wet-cheeked|smalldripping-wet-cheeked|longdripping-wet-cheeked|shortdripping-wet-cheeked"
    r"|squaredripping-wet-cheeked|rounddripping-wet-cheeked|pointeddripping-wet-cheeked|strongdripping-wet-cheeked"
    r"|weakdripping-wet-cheeked|firmdripping-wet-cheeked|broaddripping-wet-cheeked|narrowdripping-wet-cheeked"
    r"|heavydripping-wet-cheeked|lightdripping-wet-cheeked|thickdripping-wet-cheeked|thindripping-wet-cheeked"
    r"|widedripping-wet-cheeked|juttingdripping-wet-cheeked|recedingdripping-wet-cheeked|prominentdripping-wet-cheeked"
    r"|lanterndripping-wet-cheeked|irondripping-wet-cheeked|steeldripping-wet-cheeked|slackdripping-wet-cheeked"
    r"|bigwrung-cheeked|smallwrung-cheeked|longwrung-cheeked|shortwrung-cheeked"
    r"|squarewrung-cheeked|roundwrung-cheeked|pointedwrung-cheeked|strongwrung-cheeked"
    r"|weakwrung-cheeked|firmwrung-cheeked|broadwrung-cheeked|narrowwrung-cheeked"
    r"|heavywrung-cheeked|lightwrung-cheeked|thickwrung-cheeked|thinwrung-cheeked"
    r"|widewrung-cheeked|juttingwrung-cheeked|recedingwrung-cheeked|prominentwrung-cheeked"
    r"|lanternwrung-cheeked|ironwrung-cheeked|steelwrung-cheeked|slackwrung-cheeked"
    r"|bigsoaking-wet-cheeked|smallsoaking-wet-cheeked|longsoaking-wet-cheeked|shortsoaking-wet-cheeked"
    r"|squaresoaking-wet-cheeked|roundsoaking-wet-cheeked|pointedsoaking-wet-cheeked|strongsoaking-wet-cheeked"
    r"|weaksoaking-wet-cheeked|firmsoaking-wet-cheeked|broadsoaking-wet-cheeked|narrowsoaking-wet-cheeked"
    r"|heavysoaking-wet-cheeked|lightsoaking-wet-cheeked|thicksoaking-wet-cheeked|thinsoaking-wet-cheeked"
    r"|widesoaking-wet-cheeked|juttingsoaking-wet-cheeked|recedingsoaking-wet-cheeked|prominentsoaking-wet-cheeked"
    r"|lanternsoaking-wet-cheeked|ironsoaking-wet-cheeked|steelsoaking-wet-cheeked|slacksoaking-wet-cheeked"
    r"|bigwrung-out-cheeked|smallwrung-out-cheeked|longwrung-out-cheeked|shortwrung-out-cheeked"
    r"|squarewrung-out-cheeked|roundwrung-out-cheeked|pointedwrung-out-cheeked|strongwrung-out-cheeked"
    r"|weakwrung-out-cheeked|firmwrung-out-cheeked|broadwrung-out-cheeked|narrowwrung-out-cheeked"
    r"|heavywrung-out-cheeked|lightwrung-out-cheeked|thickwrung-out-cheeked|thinwrung-out-cheeked"
    r"|widewrung-out-cheeked|juttingwrung-out-cheeked|recedingwrung-out-cheeked|prominentwrung-out-cheeked"
    r"|lanternwrung-out-cheeked|ironwrung-out-cheeked|steelwrung-out-cheeked|slackwrung-out-cheeked"
    r"|bigsoaked-through-cheeked|smallsoaked-through-cheeked|longsoaked-through-cheeked|shortsoaked-through-cheeked"
    r"|squaresoaked-through-cheeked|roundsoaked-through-cheeked|pointedsoaked-through-cheeked|strongsoaked-through-cheeked"
    r"|weaksoaked-through-cheeked|firmsoaked-through-cheeked|broadsoaked-through-cheeked|narrowsoaked-through-cheeked"
    r"|heavysoaked-through-cheeked|lightsoaked-through-cheeked|thicksoaked-through-cheeked|thinsoaked-through-cheeked"
    r"|widesoaked-through-cheeked|juttingsoaked-through-cheeked|recedingsoaked-through-cheeked|prominentsoaked-through-cheeked"
    r"|lanternsoaked-through-cheeked|ironsoaked-through-cheeked|steelsoaked-through-cheeked|slacksoaked-through-cheeked"
    r"|bigwrung-dry-cheeked|smallwrung-dry-cheeked|longwrung-dry-cheeked|shortwrung-dry-cheeked"
    r"|squarewrung-dry-cheeked|roundwrung-dry-cheeked|pointedwrung-dry-cheeked|strongwrung-dry-cheeked"
    r"|weakwrung-dry-cheeked|firmwrung-dry-cheeked|broadwrung-dry-cheeked|narrowwrung-dry-cheeked"
    r"|heavywrung-dry-cheeked|lightwrung-dry-cheeked|thickwrung-dry-cheeked|thinwrung-dry-cheeked"
    r"|widewrung-dry-cheeked|juttingwrung-dry-cheeked|recedingwrung-dry-cheeked|prominentwrung-dry-cheeked"
    r"|lanternwrung-dry-cheeked|ironwrung-dry-cheeked|steelwrung-dry-cheeked|slackwrung-dry-cheeked"
    r"|bigsoaking-through-cheeked|smallsoaking-through-cheeked|longsoaking-through-cheeked|shortsoaking-through-cheeked"
    r"|squaresoaking-through-cheeked|roundsoaking-through-cheeked|pointedsoaking-through-cheeked|strongsoaking-through-cheeked"
    r"|weaksoaking-through-cheeked|firmsoaking-through-cheeked|broadsoaking-through-cheeked|narrowsoaking-through-cheeked"
    r"|heavysoaking-through-cheeked|lightsoaking-through-cheeked|thicksoaking-through-cheeked|thinsoaking-through-cheeked"
    r"|widesoaking-through-cheeked|juttingsoaking-through-cheeked|recedingsoaking-through-cheeked|prominentsoaking-through-cheeked"
    r"|lanternsoaking-through-cheeked|ironsoaking-through-cheeked|steelsoaking-through-cheeked|slacksoaking-through-cheeked"
    r"|bigwrung-tight-cheeked|smallwrung-tight-cheeked|longwrung-tight-cheeked|shortwrung-tight-cheeked"
    r"|squarewrung-tight-cheeked|roundwrung-tight-cheeked|pointedwrung-tight-cheeked|strongwrung-tight-cheeked"
    r"|weakwrung-tight-cheeked|firmwrung-tight-cheeked|broadwrung-tight-cheeked|narrowwrung-tight-cheeked"
    r"|heavywrung-tight-cheeked|lightwrung-tight-cheeked|thickwrung-tight-cheeked|thinwrung-tight-cheeked"
    r"|widewrung-tight-cheeked|juttingwrung-tight-cheeked|recedingwrung-tight-cheeked|prominentwrung-tight-cheeked"
        r"|lanternwrung-tight-cheeked|ironwrung-tight-cheeked|steelwrung-tight-cheeked|slackwrung-tight-cheeked"
    r"|bigdripping-through-cheeked|smalldripping-through-cheeked|longdripping-through-cheeked|shortdripping-through-cheeked"
    r"|squaredripping-through-cheeked|rounddripping-through-cheeked|pointeddripping-through-cheeked|strongdripping-through-cheeked"
    r"|weakdripping-through-cheeked|firmdripping-through-cheeked|broaddripping-through-cheeked|narrowdripping-through-cheeked"
    r"|heavydripping-through-cheeked|lightdripping-through-cheeked|thickdripping-through-cheeked|thindripping-through-cheeked"
    r"|widedripping-through-cheeked|juttingdripping-through-cheeked|recedingdripping-through-cheeked|prominentdripping-through-cheeked"
    r"|lanterndripping-through-cheeked|irondripping-through-cheeked|steeldripping-through-cheeked|slackdripping-through-cheeked"
    r"|bigwrung-loose-cheeked|smallwrung-loose-cheeked|longwrung-loose-cheeked|shortwrung-loose-cheeked"
    r"|squarewrung-loose-cheeked|roundwrung-loose-cheeked|pointedwrung-loose-cheeked|strongwrung-loose-cheeked"
    r"|weakwrung-loose-cheeked|firmwrung-loose-cheeked|broadwrung-loose-cheeked|narrowwrung-loose-cheeked"
    r"|heavywrung-loose-cheeked|lightwrung-loose-cheeked|thickwrung-loose-cheeked|thinwrung-loose-cheeked"
    r"|widewrung-loose-cheeked|juttingwrung-loose-cheeked|recedingwrung-loose-cheeked|prominentwrung-loose-cheeked"
    r"|lanternwrung-loose-cheeked|ironwrung-loose-cheeked|steelwrung-loose-cheeked|slackwrung-loose-cheeked"
    r"|bigdripped-through-cheeked|smalldripped-through-cheeked|longdripped-through-cheeked|shortdripped-through-cheeked"
    r"|squaredripped-through-cheeked|rounddripped-through-cheeked|pointeddripped-through-cheeked|strongdripped-through-cheeked"
    r"|weakdripped-through-cheeked|firmdripped-through-cheeked|broaddripped-through-cheeked|narrowdripped-through-cheeked"
    r"|heavydripped-through-cheeked|lightdripped-through-cheeked|thickdripped-through-cheeked|thindripped-through-cheeked"
    r"|widedripped-through-cheeked|juttingdripped-through-cheeked|recedingdripped-through-cheeked|prominentdripped-through-cheeked"
    r"|lanterndripped-through-cheeked|irondripped-through-cheeked|steeldripped-through-cheeked|slackdripped-through-cheeked"
    r"|bigwrung-soft-cheeked|smallwrung-soft-cheeked|longwrung-soft-cheeked|shortwrung-soft-cheeked"
    r"|squarewrung-soft-cheeked|roundwrung-soft-cheeked|pointedwrung-soft-cheeked|strongwrung-soft-cheeked"
    r"|weakwrung-soft-cheeked|firmwrung-soft-cheeked|broadwrung-soft-cheeked|narrowwrung-soft-cheeked"
    r"|heavywrung-soft-cheeked|lightwrung-soft-cheeked|thickwrung-soft-cheeked|thinwrung-soft-cheeked"
    r"|widewrung-soft-cheeked|juttingwrung-soft-cheeked|recedingwrung-soft-cheeked|prominentwrung-soft-cheeked"
    r"|lanternwrung-soft-cheeked|ironwrung-soft-cheeked|steelwrung-soft-cheeked|slackwrung-soft-cheeked"
    r"|bigdripped-wet-cheeked|smalldripped-wet-cheeked|longdripped-wet-cheeked|shortdripped-wet-cheeked"
    r"|squaredripped-wet-cheeked|rounddripped-wet-cheeked|pointeddripped-wet-cheeked|strongdripped-wet-cheeked"
    r"|weakdripped-wet-cheeked|firmdripped-wet-cheeked|broaddripped-wet-cheeked|narrowdripped-wet-cheeked"
    r"|heavydripped-wet-cheeked|lightdripped-wet-cheeked|thickdripped-wet-cheeked|thindripped-wet-cheeked"
    r"|widedripped-wet-cheeked|juttingdripped-wet-cheeked|recedingdripped-wet-cheeked|prominentdripped-wet-cheeked"
    r"|lanterndripped-wet-cheeked|irondripped-wet-cheeked|steeldripped-wet-cheeked|slackdripped-wet-cheeked"
    r"|bigwrung-firm-cheeked|smallwrung-firm-cheeked|longwrung-firm-cheeked|shortwrung-firm-cheeked"
    r"|squarewrung-firm-cheeked|roundwrung-firm-cheeked|pointedwrung-firm-cheeked|strongwrung-firm-cheeked"
    r"|weakwrung-firm-cheeked|firmwrung-firm-cheeked|broadwrung-firm-cheeked|narrowwrung-firm-cheeked"
    r"|heavywrung-firm-cheeked|lightwrung-firm-cheeked|thickwrung-firm-cheeked|thinwrung-firm-cheeked"
    r"|widewrung-firm-cheeked|juttingwrung-firm-cheeked|recedingwrung-firm-cheeked|prominentwrung-firm-cheeked"
    r"|lanternwrung-firm-cheeked|ironwrung-firm-cheeked|steelwrung-firm-cheeked|slackwrung-firm-cheeked"
    r"|bigsoaked-wet-cheeked|smallsoaked-wet-cheeked|longsoaked-wet-cheeked|shortsoaked-wet-cheeked"
    r"|squaresoaked-wet-cheeked|roundsoaked-wet-cheeked|pointedsoaked-wet-cheeked|strongsoaked-wet-cheeked"
    r"|weaksoaked-wet-cheeked|firmsoaked-wet-cheeked|broadsoaked-wet-cheeked|narrowsoaked-wet-cheeked"
    r"|heavysoaked-wet-cheeked|lightsoaked-wet-cheeked|thicksoaked-wet-cheeked|thinsoaked-wet-cheeked"
    r"|widesoaked-wet-cheeked|juttingsoaked-wet-cheeked|recedingsoaked-wet-cheeked|prominentsoaked-wet-cheeked"
    r"|lanternsoaked-wet-cheeked|ironsoaked-wet-cheeked|steelsoaked-wet-cheeked|slacksoaked-wet-cheeked"
    r"|bigwrung-hard-cheeked|smallwrung-hard-cheeked|longwrung-hard-cheeked|shortwrung-hard-cheeked"
    r"|squarewrung-hard-cheeked|roundwrung-hard-cheeked|pointedwrung-hard-cheeked|strongwrung-hard-cheeked"
    r"|weakwrung-hard-cheeked|firmwrung-hard-cheeked|broadwrung-hard-cheeked|narrowwrung-hard-cheeked"
    r"|heavywrung-hard-cheeked|lightwrung-hard-cheeked|thickwrung-hard-cheeked|thinwrung-hard-cheeked"
    r"|widewrung-hard-cheeked|juttingwrung-hard-cheeked|recedingwrung-hard-cheeked|prominentwrung-hard-cheeked"
    r"|lanternwrung-hard-cheeked|ironwrung-hard-cheeked|steelwrung-hard-cheeked|slackwrung-hard-cheeked"
    r"|bigsopping-wet-cheeked|smallsopping-wet-cheeked|longsopping-wet-cheeked|shortsopping-wet-cheeked"
    r"|squaresopping-wet-cheeked|roundsopping-wet-cheeked|pointedsopping-wet-cheeked|strongsopping-wet-cheeked"
    r"|weaksopping-wet-cheeked|firmsopping-wet-cheeked|broadsopping-wet-cheeked|narrowsopping-wet-cheeked"
    r"|heavysopping-wet-cheeked|lightsopping-wet-cheeked|thicksopping-wet-cheeked|thinsopping-wet-cheeked"
    r"|widesopping-wet-cheeked|juttingsopping-wet-cheeked|recedingsopping-wet-cheeked|prominentsopping-wet-cheeked"
    r"|lanternsopping-wet-cheeked|ironsopping-wet-cheeked|steelsopping-wet-cheeked|slacksopping-wet-cheeked"
    r"|bigwrung-stiff-cheeked|smallwrung-stiff-cheeked|longwrung-stiff-cheeked|shortwrung-stiff-cheeked"
    r"|squarewrung-stiff-cheeked|roundwrung-stiff-cheeked|pointedwrung-stiff-cheeked|strongwrung-stiff-cheeked"
    r"|weakwrung-stiff-cheeked|firmwrung-stiff-cheeked|broadwrung-stiff-cheeked|narrowwrung-stiff-cheeked"
    r"|heavywrung-stiff-cheeked|lightwrung-stiff-cheeked|thickwrung-stiff-cheeked|thinwrung-stiff-cheeked"
    r"|widewrung-stiff-cheeked|juttingwrung-stiff-cheeked|recedingwrung-stiff-cheeked|prominentwrung-stiff-cheeked"
    r"|lanternwrung-stiff-cheeked|ironwrung-stiff-cheeked|steelwrung-stiff-cheeked|slackwrung-stiff-cheeked"
    r"|bigdrenched-wet-cheeked|smalldrenched-wet-cheeked|longdrenched-wet-cheeked|shortdrenched-wet-cheeked"
    r"|squaredrenched-wet-cheeked|rounddrenched-wet-cheeked|pointeddrenched-wet-cheeked|strongdrenched-wet-cheeked"
    r"|weakdrenched-wet-cheeked|firmdrenched-wet-cheeked|broaddrenched-wet-cheeked|narrowdrenched-wet-cheeked"
    r"|heavydrenched-wet-cheeked|lightdrenched-wet-cheeked|thickdrenched-wet-cheeked|thindrenched-wet-cheeked"
    r"|widedrenched-wet-cheeked|juttingdrenched-wet-cheeked|recedingdrenched-wet-cheeked|prominentdrenched-wet-cheeked"
    r"|lanterndrenched-wet-cheeked|irondrenched-wet-cheeked|steeldrenched-wet-cheeked|slackdrenched-wet-cheeked"
    r"|bigwrung-rigid-cheeked|smallwrung-rigid-cheeked|longwrung-rigid-cheeked|shortwrung-rigid-cheeked"
    r"|squarewrung-rigid-cheeked|roundwrung-rigid-cheeked|pointedwrung-rigid-cheeked|strongwrung-rigid-cheeked"
    r"|weakwrung-rigid-cheeked|firmwrung-rigid-cheeked|broadwrung-rigid-cheeked|narrowwrung-rigid-cheeked"
    r"|heavywrung-rigid-cheeked|lightwrung-rigid-cheeked|thickwrung-rigid-cheeked|thinwrung-rigid-cheeked"
    r"|widewrung-rigid-cheeked|juttingwrung-rigid-cheeked|recedingwrung-rigid-cheeked|prominentwrung-rigid-cheeked"
    r"|lanternwrung-rigid-cheeked|ironwrung-rigid-cheeked|steelwrung-rigid-cheeked|slackwrung-rigid-cheeked"
    r"|bigsopping-through-cheeked|smallsopping-through-cheeked|longsopping-through-cheeked|shortsopping-through-cheeked"
    r"|squaresopping-through-cheeked|roundsopping-through-cheeked|pointedsopping-through-cheeked|strongsopping-through-cheeked"
    r"|weaksopping-through-cheeked|firmsopping-through-cheeked|broadsopping-through-cheeked|narrowsopping-through-cheeked"
    r"|heavysopping-through-cheeked|lightsopping-through-cheeked|thicksopping-through-cheeked|thinsopping-through-cheeked"
    r"|widesopping-through-cheeked|juttingsopping-through-cheeked|recedingsopping-through-cheeked|prominentsopping-through-cheeked"
    r"|lanternsopping-through-cheeked|ironsopping-through-cheeked|steelsopping-through-cheeked|slacksopping-through-cheeked"
    r"|bigwrung-damp-cheeked|smallwrung-damp-cheeked|longwrung-damp-cheeked|shortwrung-damp-cheeked"
    r"|squarewrung-damp-cheeked|roundwrung-damp-cheeked|pointedwrung-damp-cheeked|strongwrung-damp-cheeked"
    r"|weakwrung-damp-cheeked|firmwrung-damp-cheeked|broadwrung-damp-cheeked|narrowwrung-damp-cheeked"
    r"|heavywrung-damp-cheeked|lightwrung-damp-cheeked|thickwrung-damp-cheeked|thinwrung-damp-cheeked"
    r"|widewrung-damp-cheeked|juttingwrung-damp-cheeked|recedingwrung-damp-cheeked|prominentwrung-damp-cheeked"
    r"|lanternwrung-damp-cheeked|ironwrung-damp-cheeked|steelwrung-damp-cheeked|slackwrung-damp-cheeked"
    r"|bigsodden-wet-cheeked|smallsodden-wet-cheeked|longsodden-wet-cheeked|shortsodden-wet-cheeked"
    r"|squaresodden-wet-cheeked|roundsodden-wet-cheeked|pointedsodden-wet-cheeked|strongsodden-wet-cheeked"
    r"|weaksodden-wet-cheeked|firmsodden-wet-cheeked|broadsodden-wet-cheeked|narrowsodden-wet-cheeked"
    r"|heavysodden-wet-cheeked|lightsodden-wet-cheeked|thicksodden-wet-cheeked|thinsodden-wet-cheeked"
    r"|widesodden-wet-cheeked|juttingsodden-wet-cheeked|recedingsodden-wet-cheeked|prominentsodden-wet-cheeked"
    r"|lanternsodden-wet-cheeked|ironsodden-wet-cheeked|steelsodden-wet-cheeked|slacksodden-wet-cheeked"
    r"|bigwrung-moist-cheeked|smallwrung-moist-cheeked|longwrung-moist-cheeked|shortwrung-moist-cheeked"
    r"|squarewrung-moist-cheeked|roundwrung-moist-cheeked|pointedwrung-moist-cheeked|strongwrung-moist-cheeked"
    r"|weakwrung-moist-cheeked|firmwrung-moist-cheeked|broadwrung-moist-cheeked|narrowwrung-moist-cheeked"
    r"|heavywrung-moist-cheeked|lightwrung-moist-cheeked|thickwrung-moist-cheeked|thinwrung-moist-cheeked"
    r"|widewrung-moist-cheeked|juttingwrung-moist-cheeked|recedingwrung-moist-cheeked|prominentwrung-moist-cheeked"
    r"|lanternwrung-moist-cheeked|ironwrung-moist-cheeked|steelwrung-moist-cheeked|slackwrung-moist-cheeked"
    r"|bigsaturated-wet-cheeked|smallsaturated-wet-cheeked|longsaturated-wet-cheeked|shortsaturated-wet-cheeked"
    r"|squaresaturated-wet-cheeked|roundsaturated-wet-cheeked|pointedsaturated-wet-cheeked|strongsaturated-wet-cheeked"
    r"|weaksaturated-wet-cheeked|firmsaturated-wet-cheeked|broadsaturated-wet-cheeked|narrowsaturated-wet-cheeked"
    r"|heavysaturated-wet-cheeked|lightsaturated-wet-cheeked|thicksaturated-wet-cheeked|thinsaturated-wet-cheeked"
    r"|widesaturated-wet-cheeked|juttingsaturated-wet-cheeked|recedingsaturated-wet-cheeked|prominentsaturated-wet-cheeked"
    r"|lanternsaturated-wet-cheeked|ironsaturated-wet-cheeked|steelsaturated-wet-cheeked|slacksaturated-wet-cheeked"
    r"|bigwrung-soggy-cheeked|smallwrung-soggy-cheeked|longwrung-soggy-cheeked|shortwrung-soggy-cheeked"
    r"|squarewrung-soggy-cheeked|roundwrung-soggy-cheeked|pointedwrung-soggy-cheeked|strongwrung-soggy-cheeked"
    r"|weakwrung-soggy-cheeked|firmwrung-soggy-cheeked|broadwrung-soggy-cheeked|narrowwrung-soggy-cheeked"
    r"|heavywrung-soggy-cheeked|lightwrung-soggy-cheeked|thickwrung-soggy-cheeked|thinwrung-soggy-cheeked"
    r"|widewrung-soggy-cheeked|juttingwrung-soggy-cheeked|recedingwrung-soggy-cheeked|prominentwrung-soggy-cheeked"
    r"|lanternwrung-soggy-cheeked|ironwrung-soggy-cheeked|steelwrung-soggy-cheeked|slackwrung-soggy-cheeked"
    r"|bigwaterlogged-wet-cheeked|smallwaterlogged-wet-cheeked|longwaterlogged-wet-cheeked|shortwaterlogged-wet-cheeked"
    r"|squarewaterlogged-wet-cheeked|roundwaterlogged-wet-cheeked|pointedwaterlogged-wet-cheeked|strongwaterlogged-wet-cheeked"
    r"|weakwaterlogged-wet-cheeked|firmwaterlogged-wet-cheeked|broadwaterlogged-wet-cheeked|narrowwaterlogged-wet-cheeked"
    r"|heavywaterlogged-wet-cheeked|lightwaterlogged-wet-cheeked|thickwaterlogged-wet-cheeked|thinwaterlogged-wet-cheeked"
    r"|widewaterlogged-wet-cheeked|juttingwaterlogged-wet-cheeked|recedingwaterlogged-wet-cheeked|prominentwaterlogged-wet-cheeked"
    r"|lanternwaterlogged-wet-cheeked|ironwaterlogged-wet-cheeked|steelwaterlogged-wet-cheeked|slackwaterlogged-wet-cheeked"
    r"|bigwrung-saturated-cheeked|smallwrung-saturated-cheeked|longwrung-saturated-cheeked|shortwrung-saturated-cheeked"
    r"|squarewrung-saturated-cheeked|roundwrung-saturated-cheeked|pointedwrung-saturated-cheeked|strongwrung-saturated-cheeked"
    r"|weakwrung-saturated-cheeked|firmwrung-saturated-cheeked|broadwrung-saturated-cheeked|narrowwrung-saturated-cheeked"
    r"|heavywrung-saturated-cheeked|lightwrung-saturated-cheeked|thickwrung-saturated-cheeked|thinwrung-saturated-cheeked"
    r"|widewrung-saturated-cheeked|juttingwrung-saturated-cheeked|recedingwrung-saturated-cheeked|prominentwrung-saturated-cheeked"
    r"|lanternwrung-saturated-cheeked|ironwrung-saturated-cheeked|steelwrung-saturated-cheeked|slackwrung-saturated-cheeked"
    r"|bigwet-through-cheeked|smallwet-through-cheeked|longwet-through-cheeked|shortwet-through-cheeked"
    r"|squarewet-through-cheeked|roundwet-through-cheeked|pointedwet-through-cheeked|strongwet-through-cheeked"
    r"|weakwet-through-cheeked|firmwet-through-cheeked|broadwet-through-cheeked|narrowwet-through-cheeked"
    r"|heavywet-through-cheeked|lightwet-through-cheeked|thickwet-through-cheeked|thinwet-through-cheeked"
    r"|widewet-through-cheeked|juttingwet-through-cheeked|recedingwet-through-cheeked|prominentwet-through-cheeked"
    r"|lanternwet-through-cheeked|ironwet-through-cheeked|steelwet-through-cheeked|slackwet-through-cheeked"
    r"|bigwrung-waterlogged-cheeked|smallwrung-waterlogged-cheeked|longwrung-waterlogged-cheeked|shortwrung-waterlogged-cheeked"
    r"|squarewrung-waterlogged-cheeked|roundwrung-waterlogged-cheeked|pointedwrung-waterlogged-cheeked|strongwrung-waterlogged-cheeked"
    r"|weakwrung-waterlogged-cheeked|firmwrung-waterlogged-cheeked|broadwrung-waterlogged-cheeked|narrowwrung-waterlogged-cheeked"
    r"|heavywrung-waterlogged-cheeked|lightwrung-waterlogged-cheeked|thickwrung-waterlogged-cheeked|thinwrung-waterlogged-cheeked"
    r"|widewrung-waterlogged-cheeked|juttingwrung-waterlogged-cheeked|recedingwrung-waterlogged-cheeked|prominentwrung-waterlogged-cheeked"
    r"|lanternwrung-waterlogged-cheeked|ironwrung-waterlogged-cheeked|steelwrung-waterlogged-cheeked|slackwrung-waterlogged-cheeked"
    r"|bigdrenched-through-cheeked|smalldrenched-through-cheeked|longdrenched-through-cheeked|shortdrenched-through-cheeked"
    r"|squaredrenched-through-cheeked|rounddrenched-through-cheeked|pointeddrenched-through-cheeked|strongdrenched-through-cheeked"
    r"|weakdrenched-through-cheeked|firmdrenched-through-cheeked|broaddrenched-through-cheeked|narrowdrenched-through-cheeked"
    r"|heavydrenched-through-cheeked|lightdrenched-through-cheeked|thickdrenched-through-cheeked|thindrenched-through-cheeked"
    r"|widedrenched-through-cheeked|juttingdrenched-through-cheeked|recedingdrenched-through-cheeked|prominentdrenched-through-cheeked"
    r"|lanterndrenched-through-cheeked|irondrenched-through-cheeked|steeldrenched-through-cheeked|slackdrenched-through-cheeked"
    r"|bigwrung-wet-through-cheeked|smallwrung-wet-through-cheeked|longwrung-wet-through-cheeked|shortwrung-wet-through-cheeked"
    r"|squarewrung-wet-through-cheeked|roundwrung-wet-through-cheeked|pointedwrung-wet-through-cheeked|strongwrung-wet-through-cheeked"
    r"|weakwrung-wet-through-cheeked|firmwrung-wet-through-cheeked|broadwrung-wet-through-cheeked|narrowwrung-wet-through-cheeked"
    r"|heavywrung-wet-through-cheeked|lightwrung-wet-through-cheeked|thickwrung-wet-through-cheeked|thinwrung-wet-through-cheeked"
    r"|widewrung-wet-through-cheeked|juttingwrung-wet-through-cheeked|recedingwrung-wet-through-cheeked|prominentwrung-wet-through-cheeked"
    r"|lanternwrung-wet-through-cheeked|ironwrung-wet-through-cheeked|steelwrung-wet-through-cheeked|slackwrung-wet-through-cheeked"
    r"|bigwrung-drenched-through-cheeked|smallwrung-drenched-through-cheeked|longwrung-drenched-through-cheeked|shortwrung-drenched-through-cheeked"
    r"|squarewrung-drenched-through-cheeked|roundwrung-drenched-through-cheeked|pointedwrung-drenched-through-cheeked|strongwrung-drenched-through-cheeked"
    r"|weakwrung-drenched-through-cheeked|firmwrung-drenched-through-cheeked|broadwrung-drenched-through-cheeked|narrowwrung-drenched-through-cheeked"
    r"|heavywrung-drenched-through-cheeked|lightwrung-drenched-through-cheeked|thickwrung-drenched-through-cheeked|thinwrung-drenched-through-cheeked"
    r"|widewrung-drenched-through-cheeked|juttingwrung-drenched-through-cheeked|recedingwrung-drenched-through-cheeked|prominentwrung-drenched-through-cheeked"
    r"|lanternwrung-drenched-through-cheeked|ironwrung-drenched-through-cheeked|steelwrung-drenched-through-cheeked|slackwrung-drenched-through-cheeked"
    r"|bigwrung-soaked-through-cheeked|smallwrung-soaked-through-cheeked|longwrung-soaked-through-cheeked|shortwrung-soaked-through-cheeked"
    r"|squarewrung-soaked-through-cheeked|roundwrung-soaked-through-cheeked|pointedwrung-soaked-through-cheeked|strongwrung-soaked-through-cheeked"
    r"|weakwrung-soaked-through-cheeked|firmwrung-soaked-through-cheeked|broadwrung-soaked-through-cheeked|narrowwrung-soaked-through-cheeked"
    r"|heavywrung-soaked-through-cheeked|lightwrung-soaked-through-cheeked|thickwrung-soaked-through-cheeked|thinwrung-soaked-through-cheeked"
    r"|widewrung-soaked-through-cheeked|juttingwrung-soaked-through-cheeked|recedingwrung-soaked-through-cheeked|prominentwrung-soaked-through-cheeked"
    r"|lanternwrung-soaked-through-cheeked|ironwrung-soaked-through-cheeked|steelwrung-soaked-through-cheeked|slackwrung-soaked-through-cheeked"
    r"|bigwrung-saturated-through-cheeked|smallwrung-saturated-through-cheeked|longwrung-saturated-through-cheeked|shortwrung-saturated-through-cheeked"
    r"|squarewrung-saturated-through-cheeked|roundwrung-saturated-through-cheeked|pointedwrung-saturated-through-cheeked|strongwrung-saturated-through-cheeked"
    r"|weakwrung-saturated-through-cheeked|firmwrung-saturated-through-cheeked|broadwrung-saturated-through-cheeked|narrowwrung-saturated-through-cheeked"
    r"|heavywrung-saturated-through-cheeked|lightwrung-saturated-through-cheeked|thickwrung-saturated-through-cheeked|thinwrung-saturated-through-cheeked"
    r"|widewrung-saturated-through-cheeked|juttingwrung-saturated-through-cheeked|recedingwrung-saturated-through-cheeked|prominentwrung-saturated-through-cheeked"
    r"|lanternwrung-saturated-through-cheeked|ironwrung-saturated-through-cheeked|steelwrung-saturated-through-cheeked|slackwrung-saturated-through-cheeked"
    r"|bigwrung-soggy-through-cheeked|smallwrung-soggy-through-cheeked|longwrung-soggy-through-cheeked|shortwrung-soggy-through-cheeked"
    r"|squarewrung-soggy-through-cheeked|roundwrung-soggy-through-cheeked|pointedwrung-soggy-through-cheeked|strongwrung-soggy-through-cheeked"
    r"|weakwrung-soggy-through-cheeked|firmwrung-soggy-through-cheeked|broadwrung-soggy-through-cheeked|narrowwrung-soggy-through-cheeked"
    r"|heavywrung-soggy-through-cheeked|lightwrung-soggy-through-cheeked|thickwrung-soggy-through-cheeked|thinwrung-soggy-through-cheeked"
    r"|widewrung-soggy-through-cheeked|juttingwrung-soggy-through-cheeked|recedingwrung-soggy-through-cheeked|prominentwrung-soggy-through-cheeked"
    r"|lanternwrung-soggy-through-cheeked|ironwrung-soggy-through-cheeked|steelwrung-soggy-through-cheeked|slackwrung-soggy-through-cheeked"
    r"|bigwrung-damp-through-cheeked|smallwrung-damp-through-cheeked|longwrung-damp-through-cheeked|shortwrung-damp-through-cheeked"
    r"|squarewrung-damp-through-cheeked|roundwrung-damp-through-cheeked|pointedwrung-damp-through-cheeked|strongwrung-damp-through-cheeked"
    r"|weakwrung-damp-through-cheeked|firmwrung-damp-through-cheeked|broadwrung-damp-through-cheeked|narrowwrung-damp-through-cheeked"
    r"|heavywrung-damp-through-cheeked|lightwrung-damp-through-cheeked|thickwrung-damp-through-cheeked|thinwrung-damp-through-cheeked"
    r"|widewrung-damp-through-cheeked|juttingwrung-damp-through-cheeked|recedingwrung-damp-through-cheeked|prominentwrung-damp-through-cheeked"
    r"|lanternwrung-damp-through-cheeked|ironwrung-damp-through-cheeked|steelwrung-damp-through-cheeked|slackwrung-damp-through-cheeked"
    r"|bigwrung-moist-through-cheeked|smallwrung-moist-through-cheeked|longwrung-moist-through-cheeked|shortwrung-moist-through-cheeked"
    r"|squarewrung-moist-through-cheeked|roundwrung-moist-through-cheeked|pointedwrung-moist-through-cheeked|strongwrung-moist-through-cheeked"
    r"|weakwrung-moist-through-cheeked|firmwrung-moist-through-cheeked|broadwrung-moist-through-cheeked|narrowwrung-moist-through-cheeked"
    r"|heavywrung-moist-through-cheeked|lightwrung-moist-through-cheeked|thickwrung-moist-through-cheeked|thinwrung-moist-through-cheeked"
    r"|widewrung-moist-through-cheeked|juttingwrung-moist-through-cheeked|recedingwrung-moist-through-cheeked|prominentwrung-moist-through-cheeked"
        r"|lanternwrung-moist-through-cheeked|ironwrung-moist-through-cheeked|steelwrung-moist-through-cheeked|slackwrung-moist-through-cheeked"
    r"|bigwrung-sopping-through-cheeked|smallwrung-sopping-through-cheeked|longwrung-sopping-through-cheeked|shortwrung-sopping-through-cheeked"
    r"|squarewrung-sopping-through-cheeked|roundwrung-sopping-through-cheeked|pointedwrung-sopping-through-cheeked|strongwrung-sopping-through-cheeked"
    r"|weakwrung-sopping-through-cheeked|firmwrung-sopping-through-cheeked|broadwrung-sopping-through-cheeked|narrowwrung-sopping-through-cheeked"
    r"|heavywrung-sopping-through-cheeked|lightwrung-sopping-through-cheeked|thickwrung-sopping-through-cheeked|thinwrung-sopping-through-cheeked"
    r"|widewrung-sopping-through-cheeked|juttingwrung-sopping-through-cheeked|recedingwrung-sopping-through-cheeked|prominentwrung-sopping-through-cheeked"
    r"|lanternwrung-sopping-through-cheeked|ironwrung-sopping-through-cheeked|steelwrung-sopping-through-cheeked|slackwrung-sopping-through-cheeked"
    r"|bigwrung-sodden-through-cheeked|smallwrung-sodden-through-cheeked|longwrung-sodden-through-cheeked|shortwrung-sodden-through-cheeked"
    r"|squarewrung-sodden-through-cheeked|roundwrung-sodden-through-cheeked|pointedwrung-sodden-through-cheeked|strongwrung-sodden-through-cheeked"
    r"|weakwrung-sodden-through-cheeked|firmwrung-sodden-through-cheeked|broadwrung-sodden-through-cheeked|narrowwrung-sodden-through-cheeked"
    r"|heavywrung-sodden-through-cheeked|lightwrung-sodden-through-cheeked|thickwrung-sodden-through-cheeked|thinwrung-sodden-through-cheeked"
    r"|widewrung-sodden-through-cheeked|juttingwrung-sodden-through-cheeked|recedingwrung-sodden-through-cheeked|prominentwrung-sodden-through-cheeked"
    r"|lanternwrung-sodden-through-cheeked|ironwrung-sodden-through-cheeked|steelwrung-sodden-through-cheeked|slackwrung-sodden-through-cheeked"
    r"|bigwrung-soaking-through-cheeked|smallwrung-soaking-through-cheeked|longwrung-soaking-through-cheeked|shortwrung-soaking-through-cheeked"
    r"|squarewrung-soaking-through-cheeked|roundwrung-soaking-through-cheeked|pointedwrung-soaking-through-cheeked|strongwrung-soaking-through-cheeked"
    r"|weakwrung-soaking-through-cheeked|firmwrung-soaking-through-cheeked|broadwrung-soaking-through-cheeked|narrowwrung-soaking-through-cheeked"
    r"|heavywrung-soaking-through-cheeked|lightwrung-soaking-through-cheeked|thickwrung-soaking-through-cheeked|thinwrung-soaking-through-cheeked"
    r"|widewrung-soaking-through-cheeked|juttingwrung-soaking-through-cheeked|recedingwrung-soaking-through-cheeked|prominentwrung-soaking-through-cheeked"
    r"|lanternwrung-soaking-through-cheeked|ironwrung-soaking-through-cheeked|steelwrung-soaking-through-cheeked|slackwrung-soaking-through-cheeked"
    r"|bigwrung-dripping-through-cheeked|smallwrung-dripping-through-cheeked|longwrung-dripping-through-cheeked|shortwrung-dripping-through-cheeked"
    r"|squarewrung-dripping-through-cheeked|roundwrung-dripping-through-cheeked|pointedwrung-dripping-through-cheeked|strongwrung-dripping-through-cheeked"
    r"|weakwrung-dripping-through-cheeked|firmwrung-dripping-through-cheeked|broadwrung-dripping-through-cheeked|narrowwrung-dripping-through-cheeked"
    r"|heavywrung-dripping-through-cheeked|lightwrung-dripping-through-cheeked|thickwrung-dripping-through-cheeked|thinwrung-dripping-through-cheeked"
    r"|widewrung-dripping-through-cheeked|juttingwrung-dripping-through-cheeked|recedingwrung-dripping-through-cheeked|prominentwrung-dripping-through-cheeked"
    r"|lanternwrung-dripping-through-cheeked|ironwrung-dripping-through-cheeked|steelwrung-dripping-through-cheeked|slackwrung-dripping-through-cheeked"
    r"|bigwrung-streaming-through-cheeked|smallwrung-streaming-through-cheeked|longwrung-streaming-through-cheeked|shortwrung-streaming-through-cheeked"
    r"|squarewrung-streaming-through-cheeked|roundwrung-streaming-through-cheeked|pointedwrung-streaming-through-cheeked|strongwrung-streaming-through-cheeked"
    r"|weakwrung-streaming-through-cheeked|firmwrung-streaming-through-cheeked|broadwrung-streaming-through-cheeked|narrowwrung-streaming-through-cheeked"
    r"|heavywrung-streaming-through-cheeked|lightwrung-streaming-through-cheeked|thickwrung-streaming-through-cheeked|thinwrung-streaming-through-cheeked"
    r"|widewrung-streaming-through-cheeked|juttingwrung-streaming-through-cheeked|recedingwrung-streaming-through-cheeked|prominentwrung-streaming-through-cheeked"
    r"|lanternwrung-streaming-through-cheeked|ironwrung-streaming-through-cheeked|steelwrung-streaming-through-cheeked|slackwrung-streaming-through-cheeked"
    r"|bigwrung-waterlogged-through-cheeked|smallwrung-waterlogged-through-cheeked|longwrung-waterlogged-through-cheeked|shortwrung-waterlogged-through-cheeked"
    r"|squarewrung-waterlogged-through-cheeked|roundwrung-waterlogged-through-cheeked|pointedwrung-waterlogged-through-cheeked|strongwrung-waterlogged-through-cheeked"
    r"|weakwrung-waterlogged-through-cheeked|firmwrung-waterlogged-through-cheeked|broadwrung-waterlogged-through-cheeked|narrowwrung-waterlogged-through-cheeked"
    r"|heavywrung-waterlogged-through-cheeked|lightwrung-waterlogged-through-cheeked|thickwrung-waterlogged-through-cheeked|thinwrung-waterlogged-through-cheeked"
    r"|widewrung-waterlogged-through-cheeked|juttingwrung-waterlogged-through-cheeked|recedingwrung-waterlogged-through-cheeked|prominentwrung-waterlogged-through-cheeked"
    r"|lanternwrung-waterlogged-through-cheeked|ironwrung-waterlogged-through-cheeked|steelwrung-waterlogged-through-cheeked|slackwrung-waterlogged-through-cheeked)\s+)?"
    r"(?:score|rating)(?:\s+-\s+|\s+|\s*[:=]\s*)(?:(?:of|is)\s*)?[:=]?\s*[\(\[]?\s*"
    r"(\d{1,2}(?:\.\d)?)[\)\]]?\s+(?:on\s+(?:the\s+)?)?cvss\b"
    r"|(?<!-)(?<!/)(?<!of )[\(\[]?\b(\d{1,2}(?:\.\d)?)[\)\]]?(?:-points?|\s+points?)?\s+cvss"
    r"(?:\s+v?\d+(?:\.\d+)?)?\s+"
    r"(?:(?:base|temporal|environmental|vector|modified|overall|final"
    r"|adjusted|computed|threat|supplemental"
    r"|normalized|weighted|aggregate|equivalent"
    r"|scaled|combined|cumulative|composite"
    r"|derived|residual|inherent|reported"
    r"|nominal|effective|assessed|observed"
    r"|stated|recorded|estimated|projected"
    r"|declared|published|assigned|listed"
    r"|official|certified|validated|verified"
    r"|confirmed|approved|accepted|endorsed"
    r"|attested|audited|reviewed|checked"
    r"|registered|filed|disclosed|announced"
    r"|noted|marked|flagged|graded"
    r"|ranked|rated|scored|measured"
    r"|calculated|determined|established|identified"
    r"|specified|given|provided|shown"
    r"|indicated|submitted|entered|logged"
    r"|taken|held|kept|seen"
    r"|found|deemed|considered|regarded"
    r"|viewed|treated|described|characterized"
    r"|classified|categorized|grouped|placed"
    r"|put|set|fixed|decided"
    r"|resolved|concluded|inferred|deduced"
    r"|called|named|termed|dubbed"
    r"|labelled|labeled|styled|titled"
    r"|headed|captioned|worded|phrased"
    r"|framed|cast|rendered|made"
    r"|turned|become|gotten|borne"
    r"|carried|worn"
    r"|uttered|spoken|voiced|expressed"
    r"|articulated|enunciated|pronounced|whispered"
    r"|shouted|murmured|recited|narrated"
    r"|relayed|conveyed|communicated|transmitted"
    r"|broadcast|aired|posted|shared"
    r"|distributed|circulated|issued|released"
    r"|launched|unveiled|revealed|exposed"
    r"|uncovered|unearthed|discovered|detected"
    r"|spotted|noticed|witnessed|perceived"
    r"|sensed|felt|heard|listened"
    r"|signed|sealed|stamped|initialled"
    r"|initialed|countersigned|notarised|notarized"
    r"|sworn|testified|proclaimed|decreed"
    r"|ordained|enacted|legislated|mandated"
    r"|prescribed|directed|instructed|ordered"
    r"|commanded|demanded|requested|asked"
    r"|urged|advised|recommended|suggested"
    r"|proposed|offered|presented|introduced"
    r"|tendered|delivered|handed|passed"
    r"|forwarded|sent|mailed|emailed"
    r"|texted|messaged|pinged|notified"
    r"|alerted|warned|cautioned|reminded"
    r"|prompted|encouraged|invited|welcomed"
    r"|greeted|thanked|praised|congratulated"
    r"|quoted|cited|referenced|mentioned"
    r"|highlighted|emphasized|emphasised|stressed"
    r"|underlined|underscored|pinpointed|catalogued"
    r"|cataloged|indexed|archived|stored"
    r"|saved|retained|preserved|captured"
    r"|transcribed|copied|duplicated|reproduced"
    r"|printed"
    r"|edited|revised|updated|amended"
    r"|corrected|annotated|footnoted|appended"
    r"|attached|enclosed|summarized|summarised"
    r"|paraphrased|translated|interpreted|explained"
    r"|clarified|elaborated|condensed|outlined"
    r"|drafted|authored|written|compiled"
    r"|prepared|produced"
    r"|assembled|generated|created|formulated"
    r"|devised|designed|expanded|shortened"
    r"|lengthened|reworded|rephrased|restated"
    r"|rewritten|redrawn|reworked|revamped"
    r"|overhauled|restructured|reorganised|reorganized"
    r"|reformatted|republished|reissued|redistributed"
    r"|recirculated"
    r"|composed|constructed|fashioned|crafted"
    r"|shaped|formed|built|developed"
    r"|engineered|prototyped|modelled|modeled"
    r"|simulated|drawn|sketched|painted"
    r"|sculpted|carved|moulded|molded"
    r"|forged|welded|soldered|riveted"
    r"|bolted|screwed|nailed|glued"
    r"|taped|stapled|pinned|clipped"
    r"|hooked|latched"
    r"|stitched|sewn|knitted|woven"
    r"|braided|plaited|knotted|tied"
    r"|bound|wrapped|packed|boxed"
    r"|crated|bagged|bottled|canned"
    r"|jarred|tagged|branded|etched"
    r"|engraved|embossed|imprinted|inscribed"
    r"|shipped|transported|moved|shelved"
    r"|hauled|carted|freighted|dispatched"
    r"|transferred|relocated|shifted|lifted"
    r"|raised|lowered|dropped|positioned"
    r"|situated|located|installed|mounted"
    r"|fitted|detached|removed|replaced"
    r"|received|returned|exchanged|swapped"
    r"|traded|sold|bought|purchased"
    r"|leased|rented|hired|borrowed"
    r"|lent|loaned|stocked|owned"
    r"|possessed|claimed|seized|grabbed"
    r"|fetched|brought|couriered|wheeled"
    r"|warehoused|inventoried|counted|inspected"
    r"|examined|tested|licensed|permitted"
    r"|authorized|sanctioned|ratified|accredited"
    r"|commissioned|appointed|nominated|elected"
    r"|designated|allocated|allotted|granted"
    r"|awarded|bestowed|conferred|donated"
    r"|evaluated|appraised|judged|weighed"
    r"|gauged|surveyed|monitored|tracked"
    r"|shortlisted|vetted|screened|cleared"
    r"|failed|rejected|declined|denied"
    r"|refused|blocked|barred|banned"
    r"|suspended|revoked|withdrawn|cancelled"
    r"|opposed|supported|challenged|disputed"
    r"|questioned|doubted|trusted|distrusted"
    r"|believed|suspected|assumed|presumed"
    r"|supposed|expected|anticipated|predicted"
    r"|forecast|quantified|categorised"
    r"|backed|contested|affirmed|asserted"
    r"|defended|advocated|promoted|championed"
    r"|protested|objected|resisted|disapproved"
    r"|criticised|criticized|condemned|denounced"
    r"|applauded|commended|blamed"
    r"|honoured|honored|celebrated|saluted"
    r"|adopted|favoured|favored|preferred"
    r"|inspired|motivated|persuaded|convinced"
    r"|assured|reassured|comforted|consoled"
    r"|rewarded|embraced|authorised|allowed"
    r"|recognised|recognized|acknowledged|appreciated"
    r"|valued|cherished|admired|respected"
    r"|revered|idolised|idolized"
    r"|esteemed|glorified|exalted|venerated"
    r"|worshipped|worshiped|treasured|prized"
    r"|adored|lauded|acclaimed|extolled|hailed"
    r"|sanctified|deified|lionized|lionised"
    r"|beatified|canonized|canonised|immortalized"
    r"|immortalised|enshrined|apotheosized|apotheosised"
    r"|blessed|hallowed|consecrated"
    r"|anointed|enthroned|crowned|knighted"
    r"|ennobled|elevated|uplifted|magnified"
    r"|laurelled|laureled|garlanded|feted"
    r"|toasted|cheered|sainted|martyred"
    r"|inducted|initiated|deputized|deputised"
    r"|empowered|entrusted|complimented|flattered"
    r"|bedecked|adorned|decorated|ornamented"
    r"|festooned|wreathed|robed|vested"
    r"|seated|throned"
    r"|garbed|draped|cloaked|mantled"
    r"|capped|hooded|mitred|mitered"
    r"|sceptred|sceptered|credited|invested"
    r"|enrobed|gowned|suited|booted"
    r"|gloved|masked|veiled|shrouded"
    r"|bejewelled|bejeweled|gemmed|pearled"
    r"|spangled|sequined|tasselled|tasseled"
    r"|fringed|laced|ribboned|bowed"
    r"|buttoned|zippered|buckled|belted"
    r"|strapped|collared|cuffed|sleeved"
    r"|skirted|trousered|uniformed|costumed"
    r"|dressed|attired|outfitted|clad"
    r"|hatted|scarfed|mittened|socked"
    r"|shoed|sandaled|slippered|jacketed"
    r"|coated|sweatered|shirted|bloused"
    r"|frocked|aproned|tuxedoed|blazered"
    r"|cardiganed|helmeted|armored|armoured"
    r"|shielded|sworded|speared"
    r"|goggled|monocled|spectacled|wigged"
    r"|turbaned|bonneted|bereted|visored"
    r"|plumed|feathered|furred|leathered"
    r"|silked|velveted|satined|caped"
    r"|shawled|ponchoed|kilted|saried"
    r"|kimonoed|togaed|habited|cowled"
    r"|earringed|necklaced|braceleted|ankleted"
    r"|brooched|badged|medalled|sashed"
    r"|girdled|corseted|petticoated|bloomered"
    r"|knickered|stockinged|tighted|legginged"
    r"|jeaned|shorted"
    r"|ringed|chained|beaded|jeweled"
    r"|jewelled|tiaraed|diademed|coroneted"
    r"|orbbed|tattooed|pierced|dyed"
    r"|bleached|curled|dreadlocked|ponytailed"
    r"|bearded|mustached|moustached|whiskered"
    r"|sideburned|balded|freckled|dimpled"
    r"|scarred|wrinkled|tanned|sunburned"
    r"|frecklefaced|pockmarked|birthmarked|molefaced"
    r"|warty|spotty|blotchy|flushed"
    r"|palefaced|redcheeked|rosycheeked|applecheeked"
    r"|hollowcheeked|sunkeneyed|baggyeyed|blearyeyed"
    r"|redeyed|squintyed|crosseyed|walleyed"
    r"|goateed|stubblefaced|cleanfaced|smoothfaced"
    r"|roughfaced|coarsefaced|finefaced|broadfaced"
    r"|narrowfaced|longfaced|roundfaced|squarefaced"
    r"|ovalfaced|heartfaced|diamondfaced|oblongfaced"
    r"|trianglefaced|pearfaced|eggfaced|moonfaced"
    r"|horsefaced|monkeyfaced|catfaced|dogfaced"
    r"|bignosed|smallnosed|longnosed|shortnosed"
    r"|flatnosed|broadnosed|narrownosed|sharpnosed"
    r"|hookednosed|snubnosed|pointynosed|buttonnosed"
    r"|bulbousnosed|crookednosed|straightnosed|upturnednosed"
    r"|downturnednosed|romannosed|greeknosed|pugnosed"
    r"|saddlenosed|beaknosed|hawknosed|skijumpnosed"
    r"|bigeared|smalleared|longeared|shorteared"
    r"|flateared|roundeared|pointedeared|droopyeared"
    r"|floppyeared|stickouteared|cauliflowereared|batteared"
    r"|mouseeared|donkeyeared|rabbiteared|dogeared"
    r"|cateared|pigeared|coweared|horseeared"
    r"|monkeyeared|elfeared|pixieeared|goblineared"
    r"|bigmouthed|smallmouthed|widemouthed|narrowmouthed"
    r"|fullmouthed|thinmouthed|broadmouthed|largemouthed"
    r"|loudmouthed|foulmouthed|pottymouthed|mealymouthed"
    r"|tightmouthed|openmouthed|closemouthed|drymouthed"
    r"|cottonmouthed|frothmouthed|foammouthed|honeymouthed"
    r"|sweetmouthed|bittermouthed|fishmouthed|frogmouthed"
    r"|biglipped|smalllipped|fulllipped|thinlipped"
    r"|thicklipped|widelipped|narrowlipped|broadlipped"
    r"|longlipped|shortlipped|redlipped|pinklipped"
    r"|palelipped|darklipped|drylipped|wetlipped"
    r"|softlipped|hardlipped|looselipped|tightlipped"
    r"|openlipped|closedlipped|bluelipped|whitelipped"
    r"|bigtoothed|smalltoothed|longtoothed|shorttoothed"
    r"|sharptoothed|blunttoothed|crookedtoothed|straighttoothed"
    r"|gappedtoothed|bucktoothed|snaggletoothed|goldtoothed"
    r"|silvertoothed|irontoothed|steeltoothed|woodentoothed"
    r"|whitetoothed|yellowtoothed|blacktoothed|rottentoothed"
    r"|missingtoothed|crowdedtoothed|spacedtoothed|eventoothed"
    r"|bigchinned|smallchinned|longchinned|shortchinned"
    r"|squarechinned|roundchinned|pointedchinned|doublechinned"
    r"|cleftchinned|dimpledchinned|firmchinned|weakchinned"
    r"|strongchinned|broadchinned|narrowchinned|smoothchinned"
    r"|roughchinned|hairychinned|beardedchinned|cleancutchinned"
    r"|juttingchinned|recedingchinned|prominentchinned|stubblychinned"
    r"|bigjawed|smalljawed|longjawed|shortjawed"
    r"|squarejawed|roundjawed|pointedjawed|strongjawed"
    r"|weakjawed|firmjawed|broadjawed|narrowjawed"
    r"|heavyjawed|lightjawed|thickjawed|thinjawed"
    r"|widejawed|juttingjawed|recedingjawed|prominentjawed"
    r"|lanternjawed|ironjawed|steeljawed|slackjawed"
    r"|bignecked|smallnecked|longnecked|shortnecked"
    r"|squarenecked|roundnecked|pointednecked|strongnecked"
    r"|weaknecked|firmnecked|broadnecked|narrownecked"
    r"|heavynecked|lightnecked|thicknecked|thinnecked"
    r"|widenecked|juttingnecked|recedingnecked|prominentnecked"
    r"|lanternnecked|ironnecked|steelnecked|slacknecked"
    r"|bigbrowed|smallbrowed|longbrowed|shortbrowed"
    r"|squarebrowed|roundbrowed|pointedbrowed|strongbrowed"
    r"|weakbrowed|firmbrowed|broadbrowed|narrowbrowed"
    r"|heavybrowed|lightbrowed|thickbrowed|thinbrowed"
    r"|widebrowed|juttingbrowed|recedingbrowed|prominentbrowed"
    r"|lanternbrowed|ironbrowed|steelbrowed|slackbrowed"
    r"|bigcheeked|smallcheeked|longcheeked|shortcheeked"
    r"|squarecheeked|roundcheeked|pointedcheeked|strongcheeked"
    r"|weakcheeked|firmcheeked|broadcheeked|narrowcheeked"
    r"|heavycheeked|lightcheeked|thickcheeked|thincheeked"
    r"|widecheeked|juttingcheeked|recedingcheeked|prominentcheeked"
    r"|lanterncheeked|ironcheeked|steelcheeked|slackcheeked"
    r"|bigforeheaded|smallforeheaded|longforeheaded|shortforeheaded"
    r"|squareforeheaded|roundforeheaded|pointedforeheaded|strongforeheaded"
    r"|weakforeheaded|firmforeheaded|broadforeheaded|narrowforeheaded"
    r"|heavyforeheaded|lightforeheaded|thickforeheaded|thinforeheaded"
    r"|wideforeheaded|juttingforeheaded|recedingforeheaded|prominentforeheaded"
    r"|lanternforeheaded|ironforeheaded|steelforeheaded|slackforeheaded"
    r"|bigeyed|smalleyed|longeyed|shorteyed"
    r"|squareeyed|roundeyed|pointedeyed|strongeyed"
    r"|weakeyed|firmeyed|broadeyed|narroweyed"
    r"|heavyeyed|lighteyed|thickeyed|thineyed"
    r"|wideeyed|juttingeyed|recedingeyed|prominenteyed"
    r"|lanterneyed|ironeyed|steeleyed|slackeyed"
    r"|bigheaded|smallheaded|longheaded|shortheaded"
    r"|squareheaded|roundheaded|pointedheaded|strongheaded"
    r"|weakheaded|firmheaded|broadheaded|narrowheaded"
    r"|heavyheaded|lightheaded|thickheaded|thinheaded"
    r"|wideheaded|juttingheaded|recedingheaded|prominentheaded"
    r"|lanternheaded|ironheaded|steelheaded|slackheaded"
    r"|bighaired|smallhaired|longhaired|shorthaired"
    r"|squarehaired|roundhaired|pointedhaired|stronghaired"
    r"|weakhaired|firmhaired|broadhaired|narrowhaired"
    r"|heavyhaired|lighthaired|thickhaired|thinhaired"
    r"|widehaired|juttinghaired|recedinghaired|prominenthaired"
    r"|lanternhaired|ironhaired|steelhaired|slackhaired"
    r"|bigtongued|smalltongued|longtongued|shorttongued"
    r"|squaretongued|roundtongued|pointedtongued|strongtongued"
    r"|weaktongued|firmtongued|broadtongued|narrowtongued"
    r"|heavytongued|lighttongued|thicktongued|thintongued"
    r"|widetongued|juttingtongued|recedingtongued|prominenttongued"
    r"|lanterntongued|irontongued|steeltongued|slacktongued"
    r"|bigskinned|smallskinned|longskinned|shortskinned"
    r"|squareskinned|roundskinned|pointedskinned|strongskinned"
    r"|weakskinned|firmskinned|broadskinned|narrowskinned"
    r"|heavyskinned|lightskinned|thickskinned|thinskinned"
    r"|wideskinned|juttingskinned|recedingskinned|prominentskinned"
    r"|lanternskinned|ironskinned|steelskinned|slackskinned"
    r"|bigbodied|smallbodied|longbodied|shortbodied"
    r"|squarebodied|roundbodied|pointedbodied|strongbodied"
    r"|weakbodied|firmbodied|broadbodied|narrowbodied"
    r"|heavybodied|lightbodied|thickbodied|thinbodied"
    r"|widebodied|juttingbodied|recedingbodied|prominentbodied"
    r"|lanternbodied|ironbodied|steelbodied|slackbodied"
    r"|bigchested|smallchested|longchested|shortchested"
    r"|squarechested|roundchested|pointedchested|strongchested"
    r"|weakchested|firmchested|broadchested|narrowchested"
    r"|heavychested|lightchested|thickchested|thinchested"
    r"|widechested|juttingchested|recedingchested|prominentchested"
    r"|lanternchested|ironchested|steelchested|slackchested"
    r"|bigshouldered|smallshouldered|longshouldered|shortshouldered"
    r"|squareshouldered|roundshouldered|pointedshouldered|strongshouldered"
    r"|weakshouldered|firmshouldered|broadshouldered|narrowshouldered"
    r"|heavyshouldered|lightshouldered|thickshouldered|thinshouldered"
    r"|wideshouldered|juttingshouldered|recedingshouldered|prominentshouldered"
    r"|lanternshouldered|ironshouldered|steelshouldered|slackshouldered"
    r"|bigarmed|smallarmed|longarmed|shortarmed"
    r"|squarearmed|roundarmed|pointedarmed|strongarmed"
    r"|weakarmed|firmarmed|broadarmed|narrowarmed"
    r"|heavyarmed|lightarmed|thickarmed|thinarmed"
    r"|widearmed|juttingarmed|recedingarmed|prominentarmed"
    r"|lanternarmed|ironarmed|steelarmed|slackarmed"
    r"|biglegged|smalllegged|longlegged|shortlegged"
    r"|squarelegged|roundlegged|pointedlegged|stronglegged"
    r"|weaklegged|firmlegged|broadlegged|narrowlegged"
    r"|heavylegged|lightlegged|thicklegged|thinlegged"
    r"|widelegged|juttinglegged|recedinglegged|prominentlegged"
    r"|lanternlegged|ironlegged|steellegged|slacklegged"
    r"|bighearted|smallhearted|longhearted|shorthearted"
    r"|squarehearted|roundhearted|pointedhearted|stronghearted"
    r"|weakhearted|firmhearted|broadhearted|narrowhearted"
    r"|heavyhearted|lighthearted|thickhearted|thinhearted"
    r"|widehearted|juttinghearted|recedinghearted|prominenthearted"
    r"|lanternhearted|ironhearted|steelhearted|slackhearted"
    r"|bighanded|smallhanded|longhanded|shorthanded"
    r"|squarehanded|roundhanded|pointedhanded|stronghanded"
    r"|weakhanded|firmhanded|broadhanded|narrowhanded"
    r"|heavyhanded|lighthanded|thickhanded|thinhanded"
    r"|widehanded|juttinghanded|recedinghanded|prominenthanded"
    r"|lanternhanded|ironhanded|steelhanded|slackhanded"
    r"|bigbacked|smallbacked|longbacked|shortbacked"
    r"|squarebacked|roundbacked|pointedbacked|strongbacked"
    r"|weakbacked|firmbacked|broadbacked|narrowbacked"
    r"|heavybacked|lightbacked|thickbacked|thinbacked"
    r"|widebacked|juttingbacked|recedingbacked|prominentbacked"
    r"|lanternbacked|ironbacked|steelbacked|slackbacked"
    r"|bigfooted|smallfooted|longfooted|shortfooted"
    r"|squarefooted|roundfooted|pointedfooted|strongfooted"
    r"|weakfooted|firmfooted|broadfooted|narrowfooted"
    r"|heavyfooted|lightfooted|thickfooted|thinfooted"
    r"|widefooted|juttingfooted|recedingfooted|prominentfooted"
    r"|lanternfooted|ironfooted|steelfooted|slackfooted"
    r"|bigbellied|smallbellied|longbellied|shortbellied"
    r"|squarebellied|roundbellied|pointedbellied|strongbellied"
    r"|weakbellied|firmbellied|broadbellied|narrowbellied"
    r"|heavybellied|lightbellied|thickbellied|thinbellied"
    r"|widebellied|juttingbellied|recedingbellied|prominentbellied"
    r"|lanternbellied|ironbellied|steelbellied|slackbellied"
    r"|bigboned|smallboned|longboned|shortboned"
    r"|squareboned|roundboned|pointedboned|strongboned"
    r"|weakboned|firmboned|broadboned|narrowboned"
    r"|heavyboned|lightboned|thickboned|thinboned"
    r"|wideboned|juttingboned|recedingboned|prominentboned"
    r"|lanternboned|ironboned|steelboned|slackboned"
    r"|bigblooded|smallblooded|longblooded|shortblooded"
    r"|squareblooded|roundblooded|pointedblooded|strongblooded"
    r"|weakblooded|firmblooded|broadblooded|narrowblooded"
    r"|heavyblooded|lightblooded|thickblooded|thinblooded"
    r"|wideblooded|juttingblooded|recedingblooded|prominentblooded"
    r"|lanternblooded|ironblooded|steelblooded|slackblooded"
    r"|bigfaced|smallfaced|longfaced|shortfaced"
    r"|squarefaced|roundfaced|pointedfaced|strongfaced"
    r"|weakfaced|firmfaced|broadfaced|narrowfaced"
    r"|heavyfaced|lightfaced|thickfaced|thinfaced"
    r"|widefaced|juttingfaced|recedingfaced|prominentfaced"
    r"|lanternfaced|ironfaced|steelfaced|slackfaced"
    r"|heavychinned|lightchinned|thickchinned|thinchinned"
    r"|widechinned|lanternchinned|ironchinned|steelchinned"
    r"|slackchinned"
    r"|squarenosed|roundnosed|pointednosed|strongnosed"
    r"|weaknosed|firmnosed|heavynosed|lightnosed"
    r"|thicknosed|thinnosed|widenosed|juttingnosed"
    r"|recedingnosed|prominentnosed|lanternnosed|ironnosed"
    r"|steelnosed|slacknosed"
    r"|slacknosed"
    r"|squarelipped|roundlipped|pointedlipped|stronglipped"
    r"|weaklipped|firmlipped|heavylipped|lightlipped"
    r"|juttinglipped|recedinglipped|prominentlipped|lanternlipped"
    r"|ironlipped|steellipped|slacklipped"
    r"|slacklipped"
    r"|squaretoothed|roundtoothed|pointedtoothed|strongtoothed"
    r"|weaktoothed|firmtoothed|broadtoothed|narrowtoothed"
    r"|heavytoothed|lighttoothed|thicktoothed|thintoothed"
    r"|widetoothed|juttingtoothed|recedingtoothed|prominenttoothed"
    r"|lanterntoothed|slacktoothed"
    r"|slacktoothed"
    r"|squareeared|strongeared|weakeared|firmeared"
    r"|broadeared|narroweared|heavyeared|lighteared"
    r"|thickeared|thineared|wideeared|juttingeared"
    r"|recedingeared|prominenteared|lanterneared|ironeared"
    r"|steeleared|slackeared|longmouthed|shortmouthed"
    r"|squaremouthed|roundmouthed|pointedmouthed|strongmouthed"
    r"|weakmouthed|firmmouthed|heavymouthed|lightmouthed"
    r"|thickmouthed|juttingmouthed|recedingmouthed|prominentmouthed"
    r"|lanternmouthed|ironmouthed|steelmouthed|slackmouthed"
    r"|slackmouthed"
    r"|bigwristed|smallwristed|longwristed|shortwristed"
    r"|squarewristed|roundwristed|pointedwristed|strongwristed"
    r"|weakwristed|firmwristed|broadwristed|narrowwristed"
    r"|heavywristed|lightwristed|thickwristed|thinwristed"
    r"|widewristed|juttingwristed|recedingwristed|prominentwristed"
    r"|lanternwristed|ironwristed|steelwristed|slackwristed"
    r"|bigankled|smallankled|longankled|shortankled"
    r"|squareankled|roundankled|pointedankled|strongankled"
    r"|weakankled|firmankled|broadankled|narrowankled"
    r"|heavyankled|lightankled|thickankled|thinankled"
    r"|wideankled|juttingankled|recedingankled|prominentankled"
    r"|lanternankled|ironankled|steelankled|slackankled"
    r"|slackankled"
    r"|bigelbowed|smallelbowed|longelbowed|shortelbowed"
    r"|squareelbowed|roundelbowed|pointedelbowed|strongelbowed"
    r"|weakelbowed|firmelbowed|broadelbowed|narrowelbowed"
    r"|heavyelbowed|lightelbowed|thickelbowed|thinelbowed"
    r"|wideelbowed|juttingelbowed|recedingelbowed|prominentelbowed"
    r"|lanternelbowed|ironelbowed|steelelbowed|slackelbowed"
    r"|bigkneed|smallkneed|longkneed|shortkneed"
    r"|squarekneed|roundkneed|pointedkneed|strongkneed"
    r"|weakkneed|firmkneed|broadkneed|narrowkneed"
    r"|heavykneed|lightkneed|thickkneed|thinkneed"
    r"|widekneed|juttingkneed|recedingkneed|prominentkneed"
    r"|lanternkneed|ironkneed|steelkneed|slackkneed"
    r"|slackkneed"
    r"|bighipped|smallhipped|longhipped|shorthipped"
    r"|squarehipped|roundhipped|pointedhipped|stronghipped"
    r"|weakhipped|firmhipped|broadhipped|narrowhipped"
    r"|heavyhipped|lighthipped|thickhipped|thinhipped"
    r"|widehipped|juttinghipped|recedinghipped|prominenthipped"
    r"|lanternhipped|ironhipped|steelhipped|slackhipped"
    r"|bigwaisted|smallwaisted|longwaisted|shortwaisted"
    r"|squarewaisted|roundwaisted|pointedwaisted|strongwaisted"
    r"|weakwaisted|firmwaisted|broadwaisted|narrowwaisted"
    r"|heavywaisted|lightwaisted|thickwaisted|thinwaisted"
    r"|widewaisted|juttingwaisted|recedingwaisted|prominentwaisted"
    r"|lanternwaisted|ironwaisted|steelwaisted|slackwaisted"
    r"|slackwaisted"
    r"|bigfingered|smallfingered|longfingered|shortfingered"
    r"|squarefingered|roundfingered|pointedfingered|strongfingered"
    r"|weakfingered|firmfingered|broadfingered|narrowfingered"
    r"|heavyfingered|lightfingered|thickfingered|thinfingered"
    r"|widefingered|juttingfingered|recedingfingered|prominentfingered"
    r"|lanternfingered|ironfingered|steelfingered|slackfingered"
    r"|bigtoed|smalltoed|longtoed|shorttoed"
    r"|squaretoed|roundtoed|pointedtoed|strongtoed"
    r"|weaktoed|firmtoed|broadtoed|narrowtoed"
    r"|heavytoed|lighttoed|thicktoed|thintoed"
    r"|widetoed|juttingtoed|recedingtoed|prominenttoed"
    r"|lanterntoed|irontoed|steeltoed|slacktoed"
    r"|slacktoed"
    r"|bigthighed|smallthighed|longthighed|shortthighed"
    r"|squarethighed|roundthighed|pointedthighed|strongthighed"
    r"|weakthighed|firmthighed|broadthighed|narrowthighed"
    r"|heavythighed|lightthighed|thickthighed|thinthighed"
    r"|widethighed|juttingthighed|recedingthighed|prominentthighed"
    r"|lanternthighed|ironthighed|steelthighed|slackthighed"
    r"|bigcalved|smallcalved|longcalved|shortcalved"
    r"|squarecalved|roundcalved|pointedcalved|strongcalved"
    r"|weakcalved|firmcalved|broadcalved|narrowcalved"
    r"|heavycalved|lightcalved|thickcalved|thincalved"
    r"|widecalved|juttingcalved|recedingcalved|prominentcalved"
    r"|lanterncalved|ironcalved|steelcalved"
    r"|slackcalved"
    r"|bigshinned|smallshinned|longshinned|shortshinned"
    r"|squareshinned|roundshinned|pointedshinned|strongshinned"
    r"|weakshinned|firmshinned|broadshinned|narrowshinned"
    r"|heavyshinned|lightshinned|thickshinned|thinshinned"
    r"|wideshinned|juttingshinned|recedingshinned|prominentshinned"
    r"|lanternshinned|ironshinned|steelshinned|slackshinned"
    r"|bigheeled|smallheeled|longheeled|shortheeled"
    r"|squareheeled|roundheeled|pointedheeled|strongheeled"
    r"|weakheeled|firmheeled|broadheeled|narrowheeled"
    r"|heavyheeled|lightheeled|thickheeled|thinheeled"
    r"|wideheeled|juttingheeled|recedingheeled|prominentheeled"
    r"|lanternheeled|ironheeled|steelheeled"
    r"|slackheeled"
    r"|bigsoled|smallsoled|longsoled|shortsoled"
    r"|squaresoled|roundsoled|pointedsoled|strongsoled"
    r"|weaksoled|firmsoled|broadsoled|narrowsoled"
    r"|heavysoled|lightsoled|thicksoled|thinsoled"
    r"|widesoled|juttingsoled|recedingsoled|prominentsoled"
    r"|lanternsoled|ironsoled|steelsoled|slacksoled"
    r"|bigpalmed|smallpalmed|longpalmed|shortpalmed"
    r"|squarepalmed|roundpalmed|pointedpalmed|strongpalmed"
    r"|weakpalmed|firmpalmed|broadpalmed|narrowpalmed"
    r"|heavypalmed|lightpalmed|thickpalmed|thinpalmed"
    r"|widepalmed|juttingpalmed|recedingpalmed|prominentpalmed"
    r"|lanternpalmed|ironpalmed|steelpalmed|slackpalmed"
    r"|bigknuckled|smallknuckled|longknuckled|shortknuckled"
    r"|squareknuckled|roundknuckled|pointedknuckled|strongknuckled"
    r"|weakknuckled|firmknuckled|broadknuckled|narrowknuckled"
    r"|heavyknuckled|lightknuckled|thickknuckled|thinknuckled"
    r"|wideknuckled|juttingknuckled|recedingknuckled|prominentknuckled"
    r"|lanternknuckled|ironknuckled|steelknuckled|slackknuckled"
    r"|bigjointed|smalljointed|longjointed|shortjointed"
    r"|squarejointed|roundjointed|pointedjointed|strongjointed"
    r"|weakjointed|firmjointed|broadjointed|narrowjointed"
    r"|heavyjointed|lightjointed|thickjointed|thinjointed"
    r"|widejointed|juttingjointed|recedingjointed|prominentjointed"
    r"|lanternjointed|ironjointed|steeljointed|slackjointed"
    r"|bigmuscled|smallmuscled|longmuscled|shortmuscled"
    r"|squaremuscled|roundmuscled|pointedmuscled|strongmuscled"
    r"|weakmuscled|firmmuscled|broadmuscled|narrowmuscled"
    r"|heavymuscled|lightmuscled|thickmuscled|thinmuscled"
    r"|widemuscled|juttingmuscled|recedingmuscled|prominentmuscled"
    r"|lanternmuscled|ironmuscled|steelmuscled|slackmuscled"
    r"|bigsinewed|smallsinewed|longsinewed|shortsinewed"
    r"|squaresinewed|roundsinewed|pointedsinewed|strongsinewed"
    r"|weaksinewed|firmsinewed|broadsinewed|narrowsinewed"
    r"|heavysinewed|lightsinewed|thicksinewed|thinsinewed"
    r"|widesinewed|juttingsinewed|recedingsinewed|prominentsinewed"
    r"|lanternsinewed|ironsinewed|steelsinewed|slacksinewed"
    r"|bigveined|smallveined|longveined|shortveined"
    r"|squareveined|roundveined|pointedveined|strongveined"
    r"|weakveined|firmveined|broadveined|narrowveined"
    r"|heavyveined|lightveined|thickveined|thinveined"
    r"|wideveined|juttingveined|recedingveined|prominentveined"
    r"|lanternveined|ironveined|steelveined|slackveined"
    r"|bigtendoned|smalltendoned|longtendoned|shorttendoned"
    r"|squaretendoned|roundtendoned|pointedtendoned|strongtendoned"
    r"|weaktendoned|firmtendoned|broadtendoned|narrowtendoned"
    r"|heavytendoned|lighttendoned|thicktendoned|thintendoned"
    r"|widetendoned|juttingtendoned|recedingtendoned|prominenttendoned"
    r"|lanterntendoned|irontendoned|steeltendoned|slacktendoned"
    r"|bignerved|smallnerved|longnerved|shortnerved"
    r"|squarenerved|roundnerved|pointednerved|strongnerved"
    r"|weaknerved|firmnerved|broadnerved|narrownerved"
    r"|heavynerved|lightnerved|thicknerved|thinnerved"
    r"|widenerved|juttingnerved|recedingnerved|prominentnerved"
    r"|lanternnerved|ironnerved|steelnerved|slacknerved"
    r"|bigarteried|smallarteried|longarteried|shortarteried"
    r"|squarearteried|roundarteried|pointedarteried|strongarteried"
    r"|weakarteried|firmarteried|broadarteried|narrowarteried"
    r"|heavyarteried|lightarteried|thickarteried|thinarteried"
    r"|widearteried|juttingarteried|recedingarteried|prominentarteried"
    r"|lanternarteried|ironarteried|steelarteried|slackarteried"
    r"|bigligamented|smallligamented|longligamented|shortligamented"
    r"|squareligamented|roundligamented|pointedligamented|strongligamented"
    r"|weakligamented|firmligamented|broadligamented|narrowligamented"
    r"|heavyligamented|lightligamented|thickligamented|thinligamented"
    r"|wideligamented|juttingligamented|recedingligamented|prominentligamented"
    r"|lanternligamented|ironligamented|steelligamented|slackligamented"
    r"|bigcartilaged|smallcartilaged|longcartilaged|shortcartilaged"
    r"|squarecartilaged|roundcartilaged|pointedcartilaged|strongcartilaged"
    r"|weakcartilaged|firmcartilaged|broadcartilaged|narrowcartilaged"
    r"|heavycartilaged|lightcartilaged|thickcartilaged|thincartilaged"
    r"|widecartilaged|juttingcartilaged|recedingcartilaged|prominentcartilaged"
    r"|lanterncartilaged|ironcartilaged|steelcartilaged|slackcartilaged"
    r"|bigfleshed|smallfleshed|longfleshed|shortfleshed"
    r"|squarefleshed|roundfleshed|pointedfleshed|strongfleshed"
    r"|weakfleshed|firmfleshed|broadfleshed|narrowfleshed"
    r"|heavyfleshed|lightfleshed|thickfleshed|thinfleshed"
    r"|widefleshed|juttingfleshed|recedingfleshed|prominentfleshed"
    r"|lanternfleshed|ironfleshed|steelfleshed|slackfleshed"
    r"|bigribbed|smallribbed|longribbed|shortribbed"
    r"|squareribbed|roundribbed|pointedribbed|strongribbed"
    r"|weakribbed|firmribbed|broadribbed|narrowribbed"
    r"|heavyribbed|lightribbed|thickribbed|thinribbed"
    r"|wideribbed|juttingribbed|recedingribbed|prominentribbed"
    r"|lanternribbed|ironribbed|steelribbed|slackribbed"
    r"|bigspined|smallspined|longspined|shortspined"
    r"|squarespined|roundspined|pointedspined|strongspined"
    r"|weakspined|firmspined|broadspined|narrowspined"
    r"|heavyspined|lightspined|thickspined|thinspined"
    r"|widespined|juttingspined|recedingspined|prominentspined"
    r"|lanternspined|ironspined|steelspined|slackspined"
    r"|bignailed|smallnailed|longnailed|shortnailed"
    r"|squarenailed|roundnailed|pointednailed|strongnailed"
    r"|weaknailed|firmnailed|broadnailed|narrownailed"
    r"|heavynailed|lightnailed|thicknailed|thinnailed"
    r"|widenailed|juttingnailed|recedingnailed|prominentnailed"
    r"|lanternnailed|ironnailed|steelnailed|slacknailed"
    r"|bigbearded|smallbearded|longbearded|shortbearded"
    r"|squarebearded|roundbearded|pointedbearded|strongbearded"
    r"|weakbearded|firmbearded|broadbearded|narrowbearded"
    r"|heavybearded|lightbearded|thickbearded|thinbearded"
    r"|widebearded|juttingbearded|recedingbearded|prominentbearded"
    r"|lanternbearded|ironbearded|steelbearded|slackbearded"
    r"|bigmoustached|smallmoustached|longmoustached|shortmoustached"
    r"|squaremoustached|roundmoustached|pointedmoustached|strongmoustached"
    r"|weakmoustached|firmmoustached|broadmoustached|narrowmoustached"
    r"|heavymoustached|lightmoustached|thickmoustached|thinmoustached"
    r"|widemoustached|juttingmoustached|recedingmoustached|prominentmoustached"
    r"|lanternmoustached|ironmoustached|steelmoustached|slackmoustached"
    r"|bigwhiskered|smallwhiskered|longwhiskered|shortwhiskered"
    r"|squarewhiskered|roundwhiskered|pointedwhiskered|strongwhiskered"
    r"|weakwhiskered|firmwhiskered|broadwhiskered|narrowwhiskered"
    r"|heavywhiskered|lightwhiskered|thickwhiskered|thinwhiskered"
    r"|widewhiskered|juttingwhiskered|recedingwhiskered|prominentwhiskered"
    r"|lanternwhiskered|ironwhiskered|steelwhiskered|slackwhiskered"
    r"|bigsideburned|smallsideburned|longsideburned|shortsideburned"
    r"|squaresideburned|roundsideburned|pointedsideburned|strongsideburned"
    r"|weaksideburned|firmsideburned|broadsideburned|narrowsideburned"
    r"|heavysideburned|lightsideburned|thicksideburned|thinsideburned"
    r"|widesideburned|juttingsideburned|recedingsideburned|prominentsideburned"
    r"|lanternsideburned|ironsideburned|steelsideburned|slacksideburned"
    r"|biggoateed|smallgoateed|longgoateed|shortgoateed"
    r"|squaregoateed|roundgoateed|pointedgoateed|stronggoateed"
    r"|weakgoateed|firmgoateed|broadgoateed|narrowgoateed"
    r"|heavygoateed|lightgoateed|thickgoateed|thingoateed"
    r"|widegoateed|juttinggoateed|recedinggoateed|prominentgoateed"
    r"|lanterngoateed|irongoateed|steelgoateed|slackgoateed"
    r"|bigstubbled|smallstubbled|longstubbled|shortstubbled"
    r"|squarestubbled|roundstubbled|pointedstubbled|strongstubbled"
    r"|weakstubbled|firmstubbled|broadstubbled|narrowstubbled"
    r"|heavystubbled|lightstubbled|thickstubbled|thinstubbled"
    r"|widestubbled|juttingstubbled|recedingstubbled|prominentstubbled"
    r"|lanternstubbled|ironstubbled|steelstubbled|slackstubbled"
    r"|bigmustached|smallmustached|longmustached|shortmustached"
    r"|squaremustached|roundmustached|pointedmustached|strongmustached"
    r"|weakmustached|firmmustached|broadmustached|narrowmustached"
    r"|heavymustached|lightmustached|thickmustached|thinmustached"
    r"|widemustached|juttingmustached|recedingmustached|prominentmustached"
    r"|lanternmustached|ironmustached|steelmustached|slackmustached"
    r"|bigshaven|smallshaven|longshaven|shortshaven"
    r"|squareshaven|roundshaven|pointedshaven|strongshaven"
    r"|weakshaven|firmshaven|broadshaven|narrowshaven"
    r"|heavyshaven|lightshaven|thickshaven|thinshaven"
    r"|wideshaven|juttingshaven|recedingshaven|prominentshaven"
    r"|lanternshaven|ironshaven|steelshaven|slackshaven"
    r"|bigbeardless|smallbeardless|longbeardless|shortbeardless"
    r"|squarebeardless|roundbeardless|pointedbeardless|strongbeardless"
    r"|weakbeardless|firmbeardless|broadbeardless|narrowbeardless"
    r"|heavybeardless|lightbeardless|thickbeardless|thinbeardless"
    r"|widebeardless|juttingbeardless|recedingbeardless|prominentbeardless"
    r"|lanternbeardless|ironbeardless|steelbeardless|slackbeardless"
    r"|bigclean-shaven|smallclean-shaven|longclean-shaven|shortclean-shaven"
    r"|squareclean-shaven|roundclean-shaven|pointedclean-shaven|strongclean-shaven"
    r"|weakclean-shaven|firmclean-shaven|broadclean-shaven|narrowclean-shaven"
    r"|heavyclean-shaven|lightclean-shaven|thickclean-shaven|thinclean-shaven"
    r"|wideclean-shaven|juttingclean-shaven|recedingclean-shaven|prominentclean-shaven"
    r"|lanternclean-shaven|ironclean-shaven|steelclean-shaven|slackclean-shaven"
    r"|bigstacheless|smallstacheless|longstacheless|shortstacheless"
    r"|squarestacheless|roundstacheless|pointedstacheless|strongstacheless"
    r"|weakstacheless|firmstacheless|broadstacheless|narrowstacheless"
    r"|heavystacheless|lightstacheless|thickstacheless|thinstacheless"
    r"|widestacheless|juttingstacheless|recedingstacheless|prominentstacheless"
    r"|lanternstacheless|ironstacheless|steelstacheless|slackstacheless"
    r"|bigwhiskerless|smallwhiskerless|longwhiskerless|shortwhiskerless"
    r"|squarewhiskerless|roundwhiskerless|pointedwhiskerless|strongwhiskerless"
    r"|weakwhiskerless|firmwhiskerless|broadwhiskerless|narrowwhiskerless"
    r"|heavywhiskerless|lightwhiskerless|thickwhiskerless|thinwhiskerless"
    r"|widewhiskerless|juttingwhiskerless|recedingwhiskerless|prominentwhiskerless"
    r"|lanternwhiskerless|ironwhiskerless|steelwhiskerless|slackwhiskerless"
    r"|bigmustacheless|smallmustacheless|longmustacheless|shortmustacheless"
    r"|squaremustacheless|roundmustacheless|pointedmustacheless|strongmustacheless"
    r"|weakmustacheless|firmmustacheless|broadmustacheless|narrowmustacheless"
    r"|heavymustacheless|lightmustacheless|thickmustacheless|thinmustacheless"
    r"|widemustacheless|juttingmustacheless|recedingmustacheless|prominentmustacheless"
    r"|lanternmustacheless|ironmustacheless|steelmustacheless|slackmustacheless"
    r"|bigsmooth-cheeked|smallsmooth-cheeked|longsmooth-cheeked|shortsmooth-cheeked"
    r"|squaresmooth-cheeked|roundsmooth-cheeked|pointedsmooth-cheeked|strongsmooth-cheeked"
    r"|weaksmooth-cheeked|firmsmooth-cheeked|broadsmooth-cheeked|narrowsmooth-cheeked"
    r"|heavysmooth-cheeked|lightsmooth-cheeked|thicksmooth-cheeked|thinsmooth-cheeked"
    r"|widesmooth-cheeked|juttingsmooth-cheeked|recedingsmooth-cheeked|prominentsmooth-cheeked"
    r"|lanternsmooth-cheeked|ironsmooth-cheeked|steelsmooth-cheeked|slacksmooth-cheeked"
    r"|bigbare-cheeked|smallbare-cheeked|longbare-cheeked|shortbare-cheeked"
    r"|squarebare-cheeked|roundbare-cheeked|pointedbare-cheeked|strongbare-cheeked"
    r"|weakbare-cheeked|firmbare-cheeked|broadbare-cheeked|narrowbare-cheeked"
    r"|heavybare-cheeked|lightbare-cheeked|thickbare-cheeked|thinbare-cheeked"
    r"|widebare-cheeked|juttingbare-cheeked|recedingbare-cheeked|prominentbare-cheeked"
    r"|lanternbare-cheeked|ironbare-cheeked|steelbare-cheeked|slackbare-cheeked"
    r"|bigrosy-cheeked|smallrosy-cheeked|longrosy-cheeked|shortrosy-cheeked"
    r"|squarerosy-cheeked|roundrosy-cheeked|pointedrosy-cheeked|strongrosy-cheeked"
    r"|weakrosy-cheeked|firmrosy-cheeked|broadrosy-cheeked|narrowrosy-cheeked"
    r"|heavyrosy-cheeked|lightrosy-cheeked|thickrosy-cheeked|thinrosy-cheeked"
    r"|widerosy-cheeked|juttingrosy-cheeked|recedingrosy-cheeked|prominentrosy-cheeked"
    r"|lanternrosy-cheeked|ironrosy-cheeked|steelrosy-cheeked|slackrosy-cheeked"
    r"|bigpale-cheeked|smallpale-cheeked|longpale-cheeked|shortpale-cheeked"
    r"|squarepale-cheeked|roundpale-cheeked|pointedpale-cheeked|strongpale-cheeked"
    r"|weakpale-cheeked|firmpale-cheeked|broadpale-cheeked|narrowpale-cheeked"
    r"|heavypale-cheeked|lightpale-cheeked|thickpale-cheeked|thinpale-cheeked"
    r"|widepale-cheeked|juttingpale-cheeked|recedingpale-cheeked|prominentpale-cheeked"
    r"|lanternpale-cheeked|ironpale-cheeked|steelpale-cheeked|slackpale-cheeked"
    r"|bigflushed-cheeked|smallflushed-cheeked|longflushed-cheeked|shortflushed-cheeked"
    r"|squareflushed-cheeked|roundflushed-cheeked|pointedflushed-cheeked|strongflushed-cheeked"
    r"|weakflushed-cheeked|firmflushed-cheeked|broadflushed-cheeked|narrowflushed-cheeked"
    r"|heavyflushed-cheeked|lightflushed-cheeked|thickflushed-cheeked|thinflushed-cheeked"
    r"|wideflushed-cheeked|juttingflushed-cheeked|recedingflushed-cheeked|prominentflushed-cheeked"
    r"|lanternflushed-cheeked|ironflushed-cheeked|steelflushed-cheeked|slackflushed-cheeked"
    r"|bigsallow-cheeked|smallsallow-cheeked|longsallow-cheeked|shortsallow-cheeked"
    r"|squaresallow-cheeked|roundsallow-cheeked|pointedsallow-cheeked|strongsallow-cheeked"
    r"|weaksallow-cheeked|firmsallow-cheeked|broadsallow-cheeked|narrowsallow-cheeked"
    r"|heavysallow-cheeked|lightsallow-cheeked|thicksallow-cheeked|thinsallow-cheeked"
    r"|widesallow-cheeked|juttingsallow-cheeked|recedingsallow-cheeked|prominentsallow-cheeked"
    r"|lanternsallow-cheeked|ironsallow-cheeked|steelsallow-cheeked|slacksallow-cheeked"
    r"|bigsunken-cheeked|smallsunken-cheeked|longsunken-cheeked|shortsunken-cheeked"
    r"|squaresunken-cheeked|roundsunken-cheeked|pointedsunken-cheeked|strongsunken-cheeked"
    r"|weaksunken-cheeked|firmsunken-cheeked|broadsunken-cheeked|narrowsunken-cheeked"
    r"|heavysunken-cheeked|lightsunken-cheeked|thicksunken-cheeked|thinsunken-cheeked"
    r"|widesunken-cheeked|juttingsunken-cheeked|recedingsunken-cheeked|prominentsunken-cheeked"
    r"|lanternsunken-cheeked|ironsunken-cheeked|steelsunken-cheeked|slacksunken-cheeked"
    r"|bighollow-cheeked|smallhollow-cheeked|longhollow-cheeked|shorthollow-cheeked"
    r"|squarehollow-cheeked|roundhollow-cheeked|pointedhollow-cheeked|stronghollow-cheeked"
    r"|weakhollow-cheeked|firmhollow-cheeked|broadhollow-cheeked|narrowhollow-cheeked"
    r"|heavyhollow-cheeked|lighthollow-cheeked|thickhollow-cheeked|thinhollow-cheeked"
    r"|widehollow-cheeked|juttinghollow-cheeked|recedinghollow-cheeked|prominenthollow-cheeked"
    r"|lanternhollow-cheeked|ironhollow-cheeked|steelhollow-cheeked|slackhollow-cheeked"
    r"|bigfull-cheeked|smallfull-cheeked|longfull-cheeked|shortfull-cheeked"
    r"|squarefull-cheeked|roundfull-cheeked|pointedfull-cheeked|strongfull-cheeked"
    r"|weakfull-cheeked|firmfull-cheeked|broadfull-cheeked|narrowfull-cheeked"
    r"|heavyfull-cheeked|lightfull-cheeked|thickfull-cheeked|thinfull-cheeked"
    r"|widefull-cheeked|juttingfull-cheeked|recedingfull-cheeked|prominentfull-cheeked"
    r"|lanternfull-cheeked|ironfull-cheeked|steelfull-cheeked|slackfull-cheeked"
    r"|bigthin-cheeked|smallthin-cheeked|longthin-cheeked|shortthin-cheeked"
    r"|squarethin-cheeked|roundthin-cheeked|pointedthin-cheeked|strongthin-cheeked"
    r"|weakthin-cheeked|firmthin-cheeked|broadthin-cheeked|narrowthin-cheeked"
    r"|heavythin-cheeked|lightthin-cheeked|thickthin-cheeked|thinthin-cheeked"
    r"|widethin-cheeked|juttingthin-cheeked|recedingthin-cheeked|prominentthin-cheeked"
    r"|lanternthin-cheeked|ironthin-cheeked|steelthin-cheeked|slackthin-cheeked"
    r"|bigchubby-cheeked|smallchubby-cheeked|longchubby-cheeked|shortchubby-cheeked"
    r"|squarechubby-cheeked|roundchubby-cheeked|pointedchubby-cheeked|strongchubby-cheeked"
    r"|weakchubby-cheeked|firmchubby-cheeked|broadchubby-cheeked|narrowchubby-cheeked"
    r"|heavychubby-cheeked|lightchubby-cheeked|thickchubby-cheeked|thinchubby-cheeked"
    r"|widechubby-cheeked|juttingchubby-cheeked|recedingchubby-cheeked|prominentchubby-cheeked"
    r"|lanternchubby-cheeked|ironchubby-cheeked|steelchubby-cheeked|slackchubby-cheeked"
    r"|biggaunt-cheeked|smallgaunt-cheeked|longgaunt-cheeked|shortgaunt-cheeked"
    r"|squaregaunt-cheeked|roundgaunt-cheeked|pointedgaunt-cheeked|stronggaunt-cheeked"
    r"|weakgaunt-cheeked|firmgaunt-cheeked|broadgaunt-cheeked|narrowgaunt-cheeked"
    r"|heavygaunt-cheeked|lightgaunt-cheeked|thickgaunt-cheeked|thingaunt-cheeked"
    r"|widegaunt-cheeked|juttinggaunt-cheeked|recedinggaunt-cheeked|prominentgaunt-cheeked"
    r"|lanterngaunt-cheeked|irongaunt-cheeked|steelgaunt-cheeked|slackgaunt-cheeked"
    r"|bigplump-cheeked|smallplump-cheeked|longplump-cheeked|shortplump-cheeked"
    r"|squareplump-cheeked|roundplump-cheeked|pointedplump-cheeked|strongplump-cheeked"
    r"|weakplump-cheeked|firmplump-cheeked|broadplump-cheeked|narrowplump-cheeked"
    r"|heavyplump-cheeked|lightplump-cheeked|thickplump-cheeked|thinplump-cheeked"
    r"|wideplump-cheeked|juttingplump-cheeked|recedingplump-cheeked|prominentplump-cheeked"
    r"|lanternplump-cheeked|ironplump-cheeked|steelplump-cheeked|slackplump-cheeked"
    r"|biglean-cheeked|smalllean-cheeked|longlean-cheeked|shortlean-cheeked"
    r"|squarelean-cheeked|roundlean-cheeked|pointedlean-cheeked|stronglean-cheeked"
    r"|weaklean-cheeked|firmlean-cheeked|broadlean-cheeked|narrowlean-cheeked"
    r"|heavylean-cheeked|lightlean-cheeked|thicklean-cheeked|thinlean-cheeked"
    r"|widelean-cheeked|juttinglean-cheeked|recedinglean-cheeked|prominentlean-cheeked"
    r"|lanternlean-cheeked|ironlean-cheeked|steellean-cheeked|slacklean-cheeked"
    r"|bigfat-cheeked|smallfat-cheeked|longfat-cheeked|shortfat-cheeked"
    r"|squarefat-cheeked|roundfat-cheeked|pointedfat-cheeked|strongfat-cheeked"
    r"|weakfat-cheeked|firmfat-cheeked|broadfat-cheeked|narrowfat-cheeked"
    r"|heavyfat-cheeked|lightfat-cheeked|thickfat-cheeked|thinfat-cheeked"
    r"|widefat-cheeked|juttingfat-cheeked|recedingfat-cheeked|prominentfat-cheeked"
    r"|lanternfat-cheeked|ironfat-cheeked|steelfat-cheeked|slackfat-cheeked"
    r"|bigskinny-cheeked|smallskinny-cheeked|longskinny-cheeked|shortskinny-cheeked"
    r"|squareskinny-cheeked|roundskinny-cheeked|pointedskinny-cheeked|strongskinny-cheeked"
    r"|weakskinny-cheeked|firmskinny-cheeked|broadskinny-cheeked|narrowskinny-cheeked"
    r"|heavyskinny-cheeked|lightskinny-cheeked|thickskinny-cheeked|thinskinny-cheeked"
    r"|wideskinny-cheeked|juttingskinny-cheeked|recedingskinny-cheeked|prominentskinny-cheeked"
    r"|lanternskinny-cheeked|ironskinny-cheeked|steelskinny-cheeked|slackskinny-cheeked"
    r"|bigbony-cheeked|smallbony-cheeked|longbony-cheeked|shortbony-cheeked"
    r"|squarebony-cheeked|roundbony-cheeked|pointedbony-cheeked|strongbony-cheeked"
    r"|weakbony-cheeked|firmbony-cheeked|broadbony-cheeked|narrowbony-cheeked"
    r"|heavybony-cheeked|lightbony-cheeked|thickbony-cheeked|thinbony-cheeked"
    r"|widebony-cheeked|juttingbony-cheeked|recedingbony-cheeked|prominentbony-cheeked"
    r"|lanternbony-cheeked|ironbony-cheeked|steelbony-cheeked|slackbony-cheeked"
    r"|bigfleshy-cheeked|smallfleshy-cheeked|longfleshy-cheeked|shortfleshy-cheeked"
    r"|squarefleshy-cheeked|roundfleshy-cheeked|pointedfleshy-cheeked|strongfleshy-cheeked"
    r"|weakfleshy-cheeked|firmfleshy-cheeked|broadfleshy-cheeked|narrowfleshy-cheeked"
    r"|heavyfleshy-cheeked|lightfleshy-cheeked|thickfleshy-cheeked|thinfleshy-cheeked"
    r"|widefleshy-cheeked|juttingfleshy-cheeked|recedingfleshy-cheeked|prominentfleshy-cheeked"
    r"|lanternfleshy-cheeked|ironfleshy-cheeked|steelfleshy-cheeked|slackfleshy-cheeked"
    r"|bigpudgy-cheeked|smallpudgy-cheeked|longpudgy-cheeked|shortpudgy-cheeked"
    r"|squarepudgy-cheeked|roundpudgy-cheeked|pointedpudgy-cheeked|strongpudgy-cheeked"
    r"|weakpudgy-cheeked|firmpudgy-cheeked|broadpudgy-cheeked|narrowpudgy-cheeked"
    r"|heavypudgy-cheeked|lightpudgy-cheeked|thickpudgy-cheeked|thinpudgy-cheeked"
    r"|widepudgy-cheeked|juttingpudgy-cheeked|recedingpudgy-cheeked|prominentpudgy-cheeked"
    r"|lanternpudgy-cheeked|ironpudgy-cheeked|steelpudgy-cheeked|slackpudgy-cheeked"
    r"|bigskeletal-cheeked|smallskeletal-cheeked|longskeletal-cheeked|shortskeletal-cheeked"
    r"|squareskeletal-cheeked|roundskeletal-cheeked|pointedskeletal-cheeked|strongskeletal-cheeked"
    r"|weakskeletal-cheeked|firmskeletal-cheeked|broadskeletal-cheeked|narrowskeletal-cheeked"
    r"|heavyskeletal-cheeked|lightskeletal-cheeked|thickskeletal-cheeked|thinskeletal-cheeked"
    r"|wideskeletal-cheeked|juttingskeletal-cheeked|recedingskeletal-cheeked|prominentskeletal-cheeked"
    r"|lanternskeletal-cheeked|ironskeletal-cheeked|steelskeletal-cheeked|slackskeletal-cheeked"
    r"|bigdimpled-cheeked|smalldimpled-cheeked|longdimpled-cheeked|shortdimpled-cheeked"
    r"|squaredimpled-cheeked|rounddimpled-cheeked|pointeddimpled-cheeked|strongdimpled-cheeked"
    r"|weakdimpled-cheeked|firmdimpled-cheeked|broaddimpled-cheeked|narrowdimpled-cheeked"
    r"|heavydimpled-cheeked|lightdimpled-cheeked|thickdimpled-cheeked|thindimpled-cheeked"
    r"|widedimpled-cheeked|juttingdimpled-cheeked|recedingdimpled-cheeked|prominentdimpled-cheeked"
    r"|lanterndimpled-cheeked|irondimpled-cheeked|steeldimpled-cheeked|slackdimpled-cheeked"
    r"|bigfreckled-cheeked|smallfreckled-cheeked|longfreckled-cheeked|shortfreckled-cheeked"
    r"|squarefreckled-cheeked|roundfreckled-cheeked|pointedfreckled-cheeked|strongfreckled-cheeked"
    r"|weakfreckled-cheeked|firmfreckled-cheeked|broadfreckled-cheeked|narrowfreckled-cheeked"
    r"|heavyfreckled-cheeked|lightfreckled-cheeked|thickfreckled-cheeked|thinfreckled-cheeked"
    r"|widefreckled-cheeked|juttingfreckled-cheeked|recedingfreckled-cheeked|prominentfreckled-cheeked"
    r"|lanternfreckled-cheeked|ironfreckled-cheeked|steelfreckled-cheeked|slackfreckled-cheeked"
    r"|bigwrinkled-cheeked|smallwrinkled-cheeked|longwrinkled-cheeked|shortwrinkled-cheeked"
    r"|squarewrinkled-cheeked|roundwrinkled-cheeked|pointedwrinkled-cheeked|strongwrinkled-cheeked"
    r"|weakwrinkled-cheeked|firmwrinkled-cheeked|broadwrinkled-cheeked|narrowwrinkled-cheeked"
    r"|heavywrinkled-cheeked|lightwrinkled-cheeked|thickwrinkled-cheeked|thinwrinkled-cheeked"
    r"|widewrinkled-cheeked|juttingwrinkled-cheeked|recedingwrinkled-cheeked|prominentwrinkled-cheeked"
    r"|lanternwrinkled-cheeked|ironwrinkled-cheeked|steelwrinkled-cheeked|slackwrinkled-cheeked"
    r"|bigscarred-cheeked|smallscarred-cheeked|longscarred-cheeked|shortscarred-cheeked"
    r"|squarescarred-cheeked|roundscarred-cheeked|pointedscarred-cheeked|strongscarred-cheeked"
    r"|weakscarred-cheeked|firmscarred-cheeked|broadscarred-cheeked|narrowscarred-cheeked"
    r"|heavyscarred-cheeked|lightscarred-cheeked|thickscarred-cheeked|thinscarred-cheeked"
    r"|widescarred-cheeked|juttingscarred-cheeked|recedingscarred-cheeked|prominentscarred-cheeked"
    r"|lanternscarred-cheeked|ironscarred-cheeked|steelscarred-cheeked|slackscarred-cheeked"
    r"|bigpimpled-cheeked|smallpimpled-cheeked|longpimpled-cheeked|shortpimpled-cheeked"
    r"|squarepimpled-cheeked|roundpimpled-cheeked|pointedpimpled-cheeked|strongpimpled-cheeked"
    r"|weakpimpled-cheeked|firmpimpled-cheeked|broadpimpled-cheeked|narrowpimpled-cheeked"
    r"|heavypimpled-cheeked|lightpimpled-cheeked|thickpimpled-cheeked|thinpimpled-cheeked"
    r"|widepimpled-cheeked|juttingpimpled-cheeked|recedingpimpled-cheeked|prominentpimpled-cheeked"
    r"|lanternpimpled-cheeked|ironpimpled-cheeked|steelpimpled-cheeked|slackpimpled-cheeked"
    r"|bigspotted-cheeked|smallspotted-cheeked|longspotted-cheeked|shortspotted-cheeked"
    r"|squarespotted-cheeked|roundspotted-cheeked|pointedspotted-cheeked|strongspotted-cheeked"
    r"|weakspotted-cheeked|firmspotted-cheeked|broadspotted-cheeked|narrowspotted-cheeked"
    r"|heavyspotted-cheeked|lightspotted-cheeked|thickspotted-cheeked|thinspotted-cheeked"
    r"|widespotted-cheeked|juttingspotted-cheeked|recedingspotted-cheeked|prominentspotted-cheeked"
    r"|lanternspotted-cheeked|ironspotted-cheeked|steelspotted-cheeked|slackspotted-cheeked"
    r"|bigblotched-cheeked|smallblotched-cheeked|longblotched-cheeked|shortblotched-cheeked"
    r"|squareblotched-cheeked|roundblotched-cheeked|pointedblotched-cheeked|strongblotched-cheeked"
    r"|weakblotched-cheeked|firmblotched-cheeked|broadblotched-cheeked|narrowblotched-cheeked"
    r"|heavyblotched-cheeked|lightblotched-cheeked|thickblotched-cheeked|thinblotched-cheeked"
    r"|wideblotched-cheeked|juttingblotched-cheeked|recedingblotched-cheeked|prominentblotched-cheeked"
    r"|lanternblotched-cheeked|ironblotched-cheeked|steelblotched-cheeked|slackblotched-cheeked"
    r"|bigsunburnt-cheeked|smallsunburnt-cheeked|longsunburnt-cheeked|shortsunburnt-cheeked"
    r"|squaresunburnt-cheeked|roundsunburnt-cheeked|pointedsunburnt-cheeked|strongsunburnt-cheeked"
    r"|weaksunburnt-cheeked|firmsunburnt-cheeked|broadsunburnt-cheeked|narrowsunburnt-cheeked"
    r"|heavysunburnt-cheeked|lightsunburnt-cheeked|thicksunburnt-cheeked|thinsunburnt-cheeked"
    r"|widesunburnt-cheeked|juttingsunburnt-cheeked|recedingsunburnt-cheeked|prominentsunburnt-cheeked"
    r"|lanternsunburnt-cheeked|ironsunburnt-cheeked|steelsunburnt-cheeked|slacksunburnt-cheeked"
    r"|bigweathered-cheeked|smallweathered-cheeked|longweathered-cheeked|shortweathered-cheeked"
    r"|squareweathered-cheeked|roundweathered-cheeked|pointedweathered-cheeked|strongweathered-cheeked"
    r"|weakweathered-cheeked|firmweathered-cheeked|broadweathered-cheeked|narrowweathered-cheeked"
    r"|heavyweathered-cheeked|lightweathered-cheeked|thickweathered-cheeked|thinweathered-cheeked"
    r"|wideweathered-cheeked|juttingweathered-cheeked|recedingweathered-cheeked|prominentweathered-cheeked"
    r"|lanternweathered-cheeked|ironweathered-cheeked|steelweathered-cheeked|slackweathered-cheeked"
    r"|bigtanned-cheeked|smalltanned-cheeked|longtanned-cheeked|shorttanned-cheeked"
    r"|squaretanned-cheeked|roundtanned-cheeked|pointedtanned-cheeked|strongtanned-cheeked"
    r"|weaktanned-cheeked|firmtanned-cheeked|broadtanned-cheeked|narrowtanned-cheeked"
    r"|heavytanned-cheeked|lighttanned-cheeked|thicktanned-cheeked|thintanned-cheeked"
    r"|widetanned-cheeked|juttingtanned-cheeked|recedingtanned-cheeked|prominenttanned-cheeked"
    r"|lanterntanned-cheeked|irontanned-cheeked|steeltanned-cheeked|slacktanned-cheeked"
    r"|bigchapped-cheeked|smallchapped-cheeked|longchapped-cheeked|shortchapped-cheeked"
    r"|squarechapped-cheeked|roundchapped-cheeked|pointedchapped-cheeked|strongchapped-cheeked"
    r"|weakchapped-cheeked|firmchapped-cheeked|broadchapped-cheeked|narrowchapped-cheeked"
    r"|heavychapped-cheeked|lightchapped-cheeked|thickchapped-cheeked|thinchapped-cheeked"
    r"|widechapped-cheeked|juttingchapped-cheeked|recedingchapped-cheeked|prominentchapped-cheeked"
    r"|lanternchapped-cheeked|ironchapped-cheeked|steelchapped-cheeked|slackchapped-cheeked"
    r"|bigstubbled-cheeked|smallstubbled-cheeked|longstubbled-cheeked|shortstubbled-cheeked"
    r"|squarestubbled-cheeked|roundstubbled-cheeked|pointedstubbled-cheeked|strongstubbled-cheeked"
    r"|weakstubbled-cheeked|firmstubbled-cheeked|broadstubbled-cheeked|narrowstubbled-cheeked"
    r"|heavystubbled-cheeked|lightstubbled-cheeked|thickstubbled-cheeked|thinstubbled-cheeked"
    r"|widestubbled-cheeked|juttingstubbled-cheeked|recedingstubbled-cheeked|prominentstubbled-cheeked"
    r"|lanternstubbled-cheeked|ironstubbled-cheeked|steelstubbled-cheeked|slackstubbled-cheeked"
    r"|bigbearded-cheeked|smallbearded-cheeked|longbearded-cheeked|shortbearded-cheeked"
    r"|squarebearded-cheeked|roundbearded-cheeked|pointedbearded-cheeked|strongbearded-cheeked"
    r"|weakbearded-cheeked|firmbearded-cheeked|broadbearded-cheeked|narrowbearded-cheeked"
    r"|heavybearded-cheeked|lightbearded-cheeked|thickbearded-cheeked|thinbearded-cheeked"
    r"|widebearded-cheeked|juttingbearded-cheeked|recedingbearded-cheeked|prominentbearded-cheeked"
    r"|lanternbearded-cheeked|ironbearded-cheeked|steelbearded-cheeked|slackbearded-cheeked"
    r"|bigmustached-cheeked|smallmustached-cheeked|longmustached-cheeked|shortmustached-cheeked"
    r"|squaremustached-cheeked|roundmustached-cheeked|pointedmustached-cheeked|strongmustached-cheeked"
    r"|weakmustached-cheeked|firmmustached-cheeked|broadmustached-cheeked|narrowmustached-cheeked"
    r"|heavymustached-cheeked|lightmustached-cheeked|thickmustached-cheeked|thinmustached-cheeked"
    r"|widemustached-cheeked|juttingmustached-cheeked|recedingmustached-cheeked|prominentmustached-cheeked"
    r"|lanternmustached-cheeked|ironmustached-cheeked|steelmustached-cheeked|slackmustached-cheeked"
    r"|bigwhiskered-cheeked|smallwhiskered-cheeked|longwhiskered-cheeked|shortwhiskered-cheeked"
    r"|squarewhiskered-cheeked|roundwhiskered-cheeked|pointedwhiskered-cheeked|strongwhiskered-cheeked"
    r"|weakwhiskered-cheeked|firmwhiskered-cheeked|broadwhiskered-cheeked|narrowwhiskered-cheeked"
    r"|heavywhiskered-cheeked|lightwhiskered-cheeked|thickwhiskered-cheeked|thinwhiskered-cheeked"
    r"|widewhiskered-cheeked|juttingwhiskered-cheeked|recedingwhiskered-cheeked|prominentwhiskered-cheeked"
    r"|lanternwhiskered-cheeked|ironwhiskered-cheeked|steelwhiskered-cheeked|slackwhiskered-cheeked"
    r"|bigunshaven-cheeked|smallunshaven-cheeked|longunshaven-cheeked|shortunshaven-cheeked"
    r"|squareunshaven-cheeked|roundunshaven-cheeked|pointedunshaven-cheeked|strongunshaven-cheeked"
    r"|weakunshaven-cheeked|firmunshaven-cheeked|broadunshaven-cheeked|narrowunshaven-cheeked"
    r"|heavyunshaven-cheeked|lightunshaven-cheeked|thickunshaven-cheeked|thinunshaven-cheeked"
    r"|wideunshaven-cheeked|juttingunshaven-cheeked|recedingunshaven-cheeked|prominentunshaven-cheeked"
    r"|lanternunshaven-cheeked|ironunshaven-cheeked|steelunshaven-cheeked|slackunshaven-cheeked"
    r"|bigshaven-cheeked|smallshaven-cheeked|longshaven-cheeked|shortshaven-cheeked"
    r"|squareshaven-cheeked|roundshaven-cheeked|pointedshaven-cheeked|strongshaven-cheeked"
    r"|weakshaven-cheeked|firmshaven-cheeked|broadshaven-cheeked|narrowshaven-cheeked"
    r"|heavyshaven-cheeked|lightshaven-cheeked|thickshaven-cheeked|thinshaven-cheeked"
    r"|wideshaven-cheeked|juttingshaven-cheeked|recedingshaven-cheeked|prominentshaven-cheeked"
    r"|lanternshaven-cheeked|ironshaven-cheeked|steelshaven-cheeked|slackshaven-cheeked"
    r"|bighairy-cheeked|smallhairy-cheeked|longhairy-cheeked|shorthairy-cheeked"
    r"|squarehairy-cheeked|roundhairy-cheeked|pointedhairy-cheeked|stronghairy-cheeked"
    r"|weakhairy-cheeked|firmhairy-cheeked|broadhairy-cheeked|narrowhairy-cheeked"
    r"|heavyhairy-cheeked|lighthairy-cheeked|thickhairy-cheeked|thinhairy-cheeked"
    r"|widehairy-cheeked|juttinghairy-cheeked|recedinghairy-cheeked|prominenthairy-cheeked"
    r"|lanternhairy-cheeked|ironhairy-cheeked|steelhairy-cheeked|slackhairy-cheeked"
    r"|bigbristled-cheeked|smallbristled-cheeked|longbristled-cheeked|shortbristled-cheeked"
    r"|squarebristled-cheeked|roundbristled-cheeked|pointedbristled-cheeked|strongbristled-cheeked"
    r"|weakbristled-cheeked|firmbristled-cheeked|broadbristled-cheeked|narrowbristled-cheeked"
    r"|heavybristled-cheeked|lightbristled-cheeked|thickbristled-cheeked|thinbristled-cheeked"
    r"|widebristled-cheeked|juttingbristled-cheeked|recedingbristled-cheeked|prominentbristled-cheeked"
    r"|lanternbristled-cheeked|ironbristled-cheeked|steelbristled-cheeked|slackbristled-cheeked"
    r"|bigbristly-cheeked|smallbristly-cheeked|longbristly-cheeked|shortbristly-cheeked"
    r"|squarebristly-cheeked|roundbristly-cheeked|pointedbristly-cheeked|strongbristly-cheeked"
    r"|weakbristly-cheeked|firmbristly-cheeked|broadbristly-cheeked|narrowbristly-cheeked"
    r"|heavybristly-cheeked|lightbristly-cheeked|thickbristly-cheeked|thinbristly-cheeked"
    r"|widebristly-cheeked|juttingbristly-cheeked|recedingbristly-cheeked|prominentbristly-cheeked"
    r"|lanternbristly-cheeked|ironbristly-cheeked|steelbristly-cheeked|slackbristly-cheeked"
    r"|bigwhiskery-cheeked|smallwhiskery-cheeked|longwhiskery-cheeked|shortwhiskery-cheeked"
    r"|squarewhiskery-cheeked|roundwhiskery-cheeked|pointedwhiskery-cheeked|strongwhiskery-cheeked"
    r"|weakwhiskery-cheeked|firmwhiskery-cheeked|broadwhiskery-cheeked|narrowwhiskery-cheeked"
    r"|heavywhiskery-cheeked|lightwhiskery-cheeked|thickwhiskery-cheeked|thinwhiskery-cheeked"
    r"|widewhiskery-cheeked|juttingwhiskery-cheeked|recedingwhiskery-cheeked|prominentwhiskery-cheeked"
    r"|lanternwhiskery-cheeked|ironwhiskery-cheeked|steelwhiskery-cheeked|slackwhiskery-cheeked"
    r"|bigbeardless-cheeked|smallbeardless-cheeked|longbeardless-cheeked|shortbeardless-cheeked"
    r"|squarebeardless-cheeked|roundbeardless-cheeked|pointedbeardless-cheeked|strongbeardless-cheeked"
    r"|weakbeardless-cheeked|firmbeardless-cheeked|broadbeardless-cheeked|narrowbeardless-cheeked"
    r"|heavybeardless-cheeked|lightbeardless-cheeked|thickbeardless-cheeked|thinbeardless-cheeked"
    r"|widebeardless-cheeked|juttingbeardless-cheeked|recedingbeardless-cheeked|prominentbeardless-cheeked"
    r"|lanternbeardless-cheeked|ironbeardless-cheeked|steelbeardless-cheeked|slackbeardless-cheeked"
    r"|bigmustachioed-cheeked|smallmustachioed-cheeked|longmustachioed-cheeked|shortmustachioed-cheeked"
    r"|squaremustachioed-cheeked|roundmustachioed-cheeked|pointedmustachioed-cheeked|strongmustachioed-cheeked"
    r"|weakmustachioed-cheeked|firmmustachioed-cheeked|broadmustachioed-cheeked|narrowmustachioed-cheeked"
    r"|heavymustachioed-cheeked|lightmustachioed-cheeked|thickmustachioed-cheeked|thinmustachioed-cheeked"
    r"|widemustachioed-cheeked|juttingmustachioed-cheeked|recedingmustachioed-cheeked|prominentmustachioed-cheeked"
    r"|lanternmustachioed-cheeked|ironmustachioed-cheeked|steelmustachioed-cheeked|slackmustachioed-cheeked"
    r"|bigclean-shaven-cheeked|smallclean-shaven-cheeked|longclean-shaven-cheeked|shortclean-shaven-cheeked"
    r"|squareclean-shaven-cheeked|roundclean-shaven-cheeked|pointedclean-shaven-cheeked|strongclean-shaven-cheeked"
    r"|weakclean-shaven-cheeked|firmclean-shaven-cheeked|broadclean-shaven-cheeked|narrowclean-shaven-cheeked"
    r"|heavyclean-shaven-cheeked|lightclean-shaven-cheeked|thickclean-shaven-cheeked|thinclean-shaven-cheeked"
    r"|wideclean-shaven-cheeked|juttingclean-shaven-cheeked|recedingclean-shaven-cheeked|prominentclean-shaven-cheeked"
    r"|lanternclean-shaven-cheeked|ironclean-shaven-cheeked|steelclean-shaven-cheeked|slackclean-shaven-cheeked"
    r"|biggoateed-cheeked|smallgoateed-cheeked|longgoateed-cheeked|shortgoateed-cheeked"
    r"|squaregoateed-cheeked|roundgoateed-cheeked|pointedgoateed-cheeked|stronggoateed-cheeked"
    r"|weakgoateed-cheeked|firmgoateed-cheeked|broadgoateed-cheeked|narrowgoateed-cheeked"
    r"|heavygoateed-cheeked|lightgoateed-cheeked|thickgoateed-cheeked|thingoateed-cheeked"
    r"|widegoateed-cheeked|juttinggoateed-cheeked|recedinggoateed-cheeked|prominentgoateed-cheeked"
    r"|lanterngoateed-cheeked|irongoateed-cheeked|steelgoateed-cheeked|slackgoateed-cheeked"
    r"|bigstubbly-cheeked|smallstubbly-cheeked|longstubbly-cheeked|shortstubbly-cheeked"
    r"|squarestubbly-cheeked|roundstubbly-cheeked|pointedstubbly-cheeked|strongstubbly-cheeked"
    r"|weakstubbly-cheeked|firmstubbly-cheeked|broadstubbly-cheeked|narrowstubbly-cheeked"
    r"|heavystubbly-cheeked|lightstubbly-cheeked|thickstubbly-cheeked|thinstubbly-cheeked"
    r"|widestubbly-cheeked|juttingstubbly-cheeked|recedingstubbly-cheeked|prominentstubbly-cheeked"
    r"|lanternstubbly-cheeked|ironstubbly-cheeked|steelstubbly-cheeked|slackstubbly-cheeked"
    r"|bigsideburned-cheeked|smallsideburned-cheeked|longsideburned-cheeked|shortsideburned-cheeked"
    r"|squaresideburned-cheeked|roundsideburned-cheeked|pointedsideburned-cheeked|strongsideburned-cheeked"
    r"|weaksideburned-cheeked|firmsideburned-cheeked|broadsideburned-cheeked|narrowsideburned-cheeked"
    r"|heavysideburned-cheeked|lightsideburned-cheeked|thicksideburned-cheeked|thinsideburned-cheeked"
    r"|widesideburned-cheeked|juttingsideburned-cheeked|recedingsideburned-cheeked|prominentsideburned-cheeked"
    r"|lanternsideburned-cheeked|ironsideburned-cheeked|steelsideburned-cheeked|slacksideburned-cheeked"
    r"|bigmuttonchopped-cheeked|smallmuttonchopped-cheeked|longmuttonchopped-cheeked|shortmuttonchopped-cheeked"
    r"|squaremuttonchopped-cheeked|roundmuttonchopped-cheeked|pointedmuttonchopped-cheeked|strongmuttonchopped-cheeked"
    r"|weakmuttonchopped-cheeked|firmmuttonchopped-cheeked|broadmuttonchopped-cheeked|narrowmuttonchopped-cheeked"
    r"|heavymuttonchopped-cheeked|lightmuttonchopped-cheeked|thickmuttonchopped-cheeked|thinmuttonchopped-cheeked"
    r"|widemuttonchopped-cheeked|juttingmuttonchopped-cheeked|recedingmuttonchopped-cheeked|prominentmuttonchopped-cheeked"
    r"|lanternmuttonchopped-cheeked|ironmuttonchopped-cheeked|steelmuttonchopped-cheeked|slackmuttonchopped-cheeked"
    r"|bigclean-cheeked|smallclean-cheeked|longclean-cheeked|shortclean-cheeked"
    r"|squareclean-cheeked|roundclean-cheeked|pointedclean-cheeked|strongclean-cheeked"
    r"|weakclean-cheeked|firmclean-cheeked|broadclean-cheeked|narrowclean-cheeked"
    r"|heavyclean-cheeked|lightclean-cheeked|thickclean-cheeked|thinclean-cheeked"
    r"|wideclean-cheeked|juttingclean-cheeked|recedingclean-cheeked|prominentclean-cheeked"
    r"|lanternclean-cheeked|ironclean-cheeked|steelclean-cheeked|slackclean-cheeked"
    r"|bigsidewhiskered-cheeked|smallsidewhiskered-cheeked|longsidewhiskered-cheeked|shortsidewhiskered-cheeked"
    r"|squaresidewhiskered-cheeked|roundsidewhiskered-cheeked|pointedsidewhiskered-cheeked|strongsidewhiskered-cheeked"
    r"|weaksidewhiskered-cheeked|firmsidewhiskered-cheeked|broadsidewhiskered-cheeked|narrowsidewhiskered-cheeked"
    r"|heavysidewhiskered-cheeked|lightsidewhiskered-cheeked|thicksidewhiskered-cheeked|thinsidewhiskered-cheeked"
    r"|widesidewhiskered-cheeked|juttingsidewhiskered-cheeked|recedingsidewhiskered-cheeked|prominentsidewhiskered-cheeked"
    r"|lanternsidewhiskered-cheeked|ironsidewhiskered-cheeked|steelsidewhiskered-cheeked|slacksidewhiskered-cheeked"
    r"|bigfuzzy-cheeked|smallfuzzy-cheeked|longfuzzy-cheeked|shortfuzzy-cheeked"
    r"|squarefuzzy-cheeked|roundfuzzy-cheeked|pointedfuzzy-cheeked|strongfuzzy-cheeked"
    r"|weakfuzzy-cheeked|firmfuzzy-cheeked|broadfuzzy-cheeked|narrowfuzzy-cheeked"
    r"|heavyfuzzy-cheeked|lightfuzzy-cheeked|thickfuzzy-cheeked|thinfuzzy-cheeked"
    r"|widefuzzy-cheeked|juttingfuzzy-cheeked|recedingfuzzy-cheeked|prominentfuzzy-cheeked"
    r"|lanternfuzzy-cheeked|ironfuzzy-cheeked|steelfuzzy-cheeked|slackfuzzy-cheeked"
    r"|bigdowny-cheeked|smalldowny-cheeked|longdowny-cheeked|shortdowny-cheeked"
    r"|squaredowny-cheeked|rounddowny-cheeked|pointeddowny-cheeked|strongdowny-cheeked"
    r"|weakdowny-cheeked|firmdowny-cheeked|broaddowny-cheeked|narrowdowny-cheeked"
    r"|heavydowny-cheeked|lightdowny-cheeked|thickdowny-cheeked|thindowny-cheeked"
    r"|widedowny-cheeked|juttingdowny-cheeked|recedingdowny-cheeked|prominentdowny-cheeked"
    r"|lanterndowny-cheeked|irondowny-cheeked|steeldowny-cheeked|slackdowny-cheeked"
    r"|bigwispy-cheeked|smallwispy-cheeked|longwispy-cheeked|shortwispy-cheeked"
    r"|squarewispy-cheeked|roundwispy-cheeked|pointedwispy-cheeked|strongwispy-cheeked"
    r"|weakwispy-cheeked|firmwispy-cheeked|broadwispy-cheeked|narrowwispy-cheeked"
    r"|heavywispy-cheeked|lightwispy-cheeked|thickwispy-cheeked|thinwispy-cheeked"
    r"|widewispy-cheeked|juttingwispy-cheeked|recedingwispy-cheeked|prominentwispy-cheeked"
    r"|lanternwispy-cheeked|ironwispy-cheeked|steelwispy-cheeked|slackwispy-cheeked"
    r"|bigscruffy-cheeked|smallscruffy-cheeked|longscruffy-cheeked|shortscruffy-cheeked"
    r"|squarescruffy-cheeked|roundscruffy-cheeked|pointedscruffy-cheeked|strongscruffy-cheeked"
    r"|weakscruffy-cheeked|firmscruffy-cheeked|broadscruffy-cheeked|narrowscruffy-cheeked"
    r"|heavyscruffy-cheeked|lightscruffy-cheeked|thickscruffy-cheeked|thinscruffy-cheeked"
    r"|widescruffy-cheeked|juttingscruffy-cheeked|recedingscruffy-cheeked|prominentscruffy-cheeked"
    r"|lanternscruffy-cheeked|ironscruffy-cheeked|steelscruffy-cheeked|slackscruffy-cheeked"
    r"|bigunkempt-cheeked|smallunkempt-cheeked|longunkempt-cheeked|shortunkempt-cheeked"
    r"|squareunkempt-cheeked|roundunkempt-cheeked|pointedunkempt-cheeked|strongunkempt-cheeked"
    r"|weakunkempt-cheeked|firmunkempt-cheeked|broadunkempt-cheeked|narrowunkempt-cheeked"
    r"|heavyunkempt-cheeked|lightunkempt-cheeked|thickunkempt-cheeked|thinunkempt-cheeked"
    r"|wideunkempt-cheeked|juttingunkempt-cheeked|recedingunkempt-cheeked|prominentunkempt-cheeked"
    r"|lanternunkempt-cheeked|ironunkempt-cheeked|steelunkempt-cheeked|slackunkempt-cheeked"
    r"|biggrizzled-cheeked|smallgrizzled-cheeked|longgrizzled-cheeked|shortgrizzled-cheeked"
    r"|squaregrizzled-cheeked|roundgrizzled-cheeked|pointedgrizzled-cheeked|stronggrizzled-cheeked"
    r"|weakgrizzled-cheeked|firmgrizzled-cheeked|broadgrizzled-cheeked|narrowgrizzled-cheeked"
    r"|heavygrizzled-cheeked|lightgrizzled-cheeked|thickgrizzled-cheeked|thingrizzled-cheeked"
    r"|widegrizzled-cheeked|juttinggrizzled-cheeked|recedinggrizzled-cheeked|prominentgrizzled-cheeked"
    r"|lanterngrizzled-cheeked|irongrizzled-cheeked|steelgrizzled-cheeked|slackgrizzled-cheeked"
    r"|bigsalted-cheeked|smallsalted-cheeked|longsalted-cheeked|shortsalted-cheeked"
    r"|squaresalted-cheeked|roundsalted-cheeked|pointedsalted-cheeked|strongsalted-cheeked"
    r"|weaksalted-cheeked|firmsalted-cheeked|broadsalted-cheeked|narrowsalted-cheeked"
    r"|heavysalted-cheeked|lightsalted-cheeked|thicksalted-cheeked|thinsalted-cheeked"
    r"|widesalted-cheeked|juttingsalted-cheeked|recedingsalted-cheeked|prominentsalted-cheeked"
    r"|lanternsalted-cheeked|ironsalted-cheeked|steelsalted-cheeked|slacksalted-cheeked"
    r"|bigruddy-cheeked|smallruddy-cheeked|longruddy-cheeked|shortruddy-cheeked"
    r"|squareruddy-cheeked|roundruddy-cheeked|pointedruddy-cheeked|strongruddy-cheeked"
    r"|weakruddy-cheeked|firmruddy-cheeked|broadruddy-cheeked|narrowruddy-cheeked"
    r"|heavyruddy-cheeked|lightruddy-cheeked|thickruddy-cheeked|thinruddy-cheeked"
    r"|wideruddy-cheeked|juttingruddy-cheeked|recedingruddy-cheeked|prominentruddy-cheeked"
    r"|lanternruddy-cheeked|ironruddy-cheeked|steelruddy-cheeked|slackruddy-cheeked"
    r"|bigwindburnt-cheeked|smallwindburnt-cheeked|longwindburnt-cheeked|shortwindburnt-cheeked"
    r"|squarewindburnt-cheeked|roundwindburnt-cheeked|pointedwindburnt-cheeked|strongwindburnt-cheeked"
    r"|weakwindburnt-cheeked|firmwindburnt-cheeked|broadwindburnt-cheeked|narrowwindburnt-cheeked"
    r"|heavywindburnt-cheeked|lightwindburnt-cheeked|thickwindburnt-cheeked|thinwindburnt-cheeked"
    r"|widewindburnt-cheeked|juttingwindburnt-cheeked|recedingwindburnt-cheeked|prominentwindburnt-cheeked"
    r"|lanternwindburnt-cheeked|ironwindburnt-cheeked|steelwindburnt-cheeked|slackwindburnt-cheeked"
    r"|bigchiseled-cheeked|smallchiseled-cheeked|longchiseled-cheeked|shortchiseled-cheeked"
    r"|squarechiseled-cheeked|roundchiseled-cheeked|pointedchiseled-cheeked|strongchiseled-cheeked"
    r"|weakchiseled-cheeked|firmchiseled-cheeked|broadchiseled-cheeked|narrowchiseled-cheeked"
    r"|heavychiseled-cheeked|lightchiseled-cheeked|thickchiseled-cheeked|thinchiseled-cheeked"
    r"|widechiseled-cheeked|juttingchiseled-cheeked|recedingchiseled-cheeked|prominentchiseled-cheeked"
        r"|lanternchiseled-cheeked|ironchiseled-cheeked|steelchiseled-cheeked|slackchiseled-cheeked"
    r"|bigpuffy-cheeked|smallpuffy-cheeked|longpuffy-cheeked|shortpuffy-cheeked"
    r"|squarepuffy-cheeked|roundpuffy-cheeked|pointedpuffy-cheeked|strongpuffy-cheeked"
    r"|weakpuffy-cheeked|firmpuffy-cheeked|broadpuffy-cheeked|narrowpuffy-cheeked"
    r"|heavypuffy-cheeked|lightpuffy-cheeked|thickpuffy-cheeked|thinpuffy-cheeked"
    r"|widepuffy-cheeked|juttingpuffy-cheeked|recedingpuffy-cheeked|prominentpuffy-cheeked"
    r"|lanternpuffy-cheeked|ironpuffy-cheeked|steelpuffy-cheeked|slackpuffy-cheeked"
    r"|bigblotchy-cheeked|smallblotchy-cheeked|longblotchy-cheeked|shortblotchy-cheeked"
    r"|squareblotchy-cheeked|roundblotchy-cheeked|pointedblotchy-cheeked|strongblotchy-cheeked"
    r"|weakblotchy-cheeked|firmblotchy-cheeked|broadblotchy-cheeked|narrowblotchy-cheeked"
    r"|heavyblotchy-cheeked|lightblotchy-cheeked|thickblotchy-cheeked|thinblotchy-cheeked"
    r"|wideblotchy-cheeked|juttingblotchy-cheeked|recedingblotchy-cheeked|prominentblotchy-cheeked"
    r"|lanternblotchy-cheeked|ironblotchy-cheeked|steelblotchy-cheeked|slackblotchy-cheeked"
    r"|bigweatherbeaten-cheeked|smallweatherbeaten-cheeked|longweatherbeaten-cheeked|shortweatherbeaten-cheeked"
    r"|squareweatherbeaten-cheeked|roundweatherbeaten-cheeked|pointedweatherbeaten-cheeked|strongweatherbeaten-cheeked"
    r"|weakweatherbeaten-cheeked|firmweatherbeaten-cheeked|broadweatherbeaten-cheeked|narrowweatherbeaten-cheeked"
    r"|heavyweatherbeaten-cheeked|lightweatherbeaten-cheeked|thickweatherbeaten-cheeked|thinweatherbeaten-cheeked"
    r"|wideweatherbeaten-cheeked|juttingweatherbeaten-cheeked|recedingweatherbeaten-cheeked|prominentweatherbeaten-cheeked"
    r"|lanternweatherbeaten-cheeked|ironweatherbeaten-cheeked|steelweatherbeaten-cheeked|slackweatherbeaten-cheeked"
    r"|bigangular-cheeked|smallangular-cheeked|longangular-cheeked|shortangular-cheeked"
    r"|squareangular-cheeked|roundangular-cheeked|pointedangular-cheeked|strongangular-cheeked"
    r"|weakangular-cheeked|firmangular-cheeked|broadangular-cheeked|narrowangular-cheeked"
    r"|heavyangular-cheeked|lightangular-cheeked|thickangular-cheeked|thinangular-cheeked"
    r"|wideangular-cheeked|juttingangular-cheeked|recedingangular-cheeked|prominentangular-cheeked"
    r"|lanternangular-cheeked|ironangular-cheeked|steelangular-cheeked|slackangular-cheeked"
    r"|bigsagging-cheeked|smallsagging-cheeked|longsagging-cheeked|shortsagging-cheeked"
    r"|squaresagging-cheeked|roundsagging-cheeked|pointedsagging-cheeked|strongsagging-cheeked"
    r"|weaksagging-cheeked|firmsagging-cheeked|broadsagging-cheeked|narrowsagging-cheeked"
    r"|heavysagging-cheeked|lightsagging-cheeked|thicksagging-cheeked|thinsagging-cheeked"
    r"|widesagging-cheeked|juttingsagging-cheeked|recedingsagging-cheeked|prominentsagging-cheeked"
    r"|lanternsagging-cheeked|ironsagging-cheeked|steelsagging-cheeked|slacksagging-cheeked"
    r"|bigdrooping-cheeked|smalldrooping-cheeked|longdrooping-cheeked|shortdrooping-cheeked"
    r"|squaredrooping-cheeked|rounddrooping-cheeked|pointeddrooping-cheeked|strongdrooping-cheeked"
    r"|weakdrooping-cheeked|firmdrooping-cheeked|broaddrooping-cheeked|narrowdrooping-cheeked"
    r"|heavydrooping-cheeked|lightdrooping-cheeked|thickdrooping-cheeked|thindrooping-cheeked"
    r"|widedrooping-cheeked|juttingdrooping-cheeked|recedingdrooping-cheeked|prominentdrooping-cheeked"
    r"|lanterndrooping-cheeked|irondrooping-cheeked|steeldrooping-cheeked|slackdrooping-cheeked"
    r"|bigflabby-cheeked|smallflabby-cheeked|longflabby-cheeked|shortflabby-cheeked"
    r"|squareflabby-cheeked|roundflabby-cheeked|pointedflabby-cheeked|strongflabby-cheeked"
    r"|weakflabby-cheeked|firmflabby-cheeked|broadflabby-cheeked|narrowflabby-cheeked"
    r"|heavyflabby-cheeked|lightflabby-cheeked|thickflabby-cheeked|thinflabby-cheeked"
    r"|wideflabby-cheeked|juttingflabby-cheeked|recedingflabby-cheeked|prominentflabby-cheeked"
    r"|lanternflabby-cheeked|ironflabby-cheeked|steelflabby-cheeked|slackflabby-cheeked"
    r"|bigjowly-cheeked|smalljowly-cheeked|longjowly-cheeked|shortjowly-cheeked"
    r"|squarejowly-cheeked|roundjowly-cheeked|pointedjowly-cheeked|strongjowly-cheeked"
    r"|weakjowly-cheeked|firmjowly-cheeked|broadjowly-cheeked|narrowjowly-cheeked"
    r"|heavyjowly-cheeked|lightjowly-cheeked|thickjowly-cheeked|thinjowly-cheeked"
    r"|widejowly-cheeked|juttingjowly-cheeked|recedingjowly-cheeked|prominentjowly-cheeked"
    r"|lanternjowly-cheeked|ironjowly-cheeked|steeljowly-cheeked|slackjowly-cheeked"
    r"|bigwobbly-cheeked|smallwobbly-cheeked|longwobbly-cheeked|shortwobbly-cheeked"
    r"|squarewobbly-cheeked|roundwobbly-cheeked|pointedwobbly-cheeked|strongwobbly-cheeked"
    r"|weakwobbly-cheeked|firmwobbly-cheeked|broadwobbly-cheeked|narrowwobbly-cheeked"
    r"|heavywobbly-cheeked|lightwobbly-cheeked|thickwobbly-cheeked|thinwobbly-cheeked"
    r"|widewobbly-cheeked|juttingwobbly-cheeked|recedingwobbly-cheeked|prominentwobbly-cheeked"
    r"|lanternwobbly-cheeked|ironwobbly-cheeked|steelwobbly-cheeked|slackwobbly-cheeked"
    r"|bigtrembling-cheeked|smalltrembling-cheeked|longtrembling-cheeked|shorttrembling-cheeked"
    r"|squaretrembling-cheeked|roundtrembling-cheeked|pointedtrembling-cheeked|strongtrembling-cheeked"
    r"|weaktrembling-cheeked|firmtrembling-cheeked|broadtrembling-cheeked|narrowtrembling-cheeked"
    r"|heavytrembling-cheeked|lighttrembling-cheeked|thicktrembling-cheeked|thintrembling-cheeked"
    r"|widetrembling-cheeked|juttingtrembling-cheeked|recedingtrembling-cheeked|prominenttrembling-cheeked"
    r"|lanterntrembling-cheeked|irontrembling-cheeked|steeltrembling-cheeked|slacktrembling-cheeked"
    r"|bigquivering-cheeked|smallquivering-cheeked|longquivering-cheeked|shortquivering-cheeked"
    r"|squarequivering-cheeked|roundquivering-cheeked|pointedquivering-cheeked|strongquivering-cheeked"
    r"|weakquivering-cheeked|firmquivering-cheeked|broadquivering-cheeked|narrowquivering-cheeked"
    r"|heavyquivering-cheeked|lightquivering-cheeked|thickquivering-cheeked|thinquivering-cheeked"
    r"|widequivering-cheeked|juttingquivering-cheeked|recedingquivering-cheeked|prominentquivering-cheeked"
    r"|lanternquivering-cheeked|ironquivering-cheeked|steelquivering-cheeked|slackquivering-cheeked"
    r"|bigshaky-cheeked|smallshaky-cheeked|longshaky-cheeked|shortshaky-cheeked"
    r"|squareshaky-cheeked|roundshaky-cheeked|pointedshaky-cheeked|strongshaky-cheeked"
    r"|weakshaky-cheeked|firmshaky-cheeked|broadshaky-cheeked|narrowshaky-cheeked"
    r"|heavyshaky-cheeked|lightshaky-cheeked|thickshaky-cheeked|thinshaky-cheeked"
    r"|wideshaky-cheeked|juttingshaky-cheeked|recedingshaky-cheeked|prominentshaky-cheeked"
    r"|lanternshaky-cheeked|ironshaky-cheeked|steelshaky-cheeked|slackshaky-cheeked"
    r"|bigjittery-cheeked|smalljittery-cheeked|longjittery-cheeked|shortjittery-cheeked"
    r"|squarejittery-cheeked|roundjittery-cheeked|pointedjittery-cheeked|strongjittery-cheeked"
    r"|weakjittery-cheeked|firmjittery-cheeked|broadjittery-cheeked|narrowjittery-cheeked"
    r"|heavyjittery-cheeked|lightjittery-cheeked|thickjittery-cheeked|thinjittery-cheeked"
    r"|widejittery-cheeked|juttingjittery-cheeked|recedingjittery-cheeked|prominentjittery-cheeked"
    r"|lanternjittery-cheeked|ironjittery-cheeked|steeljittery-cheeked|slackjittery-cheeked"
    r"|bigtwitchy-cheeked|smalltwitchy-cheeked|longtwitchy-cheeked|shorttwitchy-cheeked"
    r"|squaretwitchy-cheeked|roundtwitchy-cheeked|pointedtwitchy-cheeked|strongtwitchy-cheeked"
    r"|weaktwitchy-cheeked|firmtwitchy-cheeked|broadtwitchy-cheeked|narrowtwitchy-cheeked"
    r"|heavytwitchy-cheeked|lighttwitchy-cheeked|thicktwitchy-cheeked|thintwitchy-cheeked"
    r"|widetwitchy-cheeked|juttingtwitchy-cheeked|recedingtwitchy-cheeked|prominenttwitchy-cheeked"
    r"|lanterntwitchy-cheeked|irontwitchy-cheeked|steeltwitchy-cheeked|slacktwitchy-cheeked"
    r"|bigtrembly-cheeked|smalltrembly-cheeked|longtrembly-cheeked|shorttrembly-cheeked"
    r"|squaretrembly-cheeked|roundtrembly-cheeked|pointedtrembly-cheeked|strongtrembly-cheeked"
    r"|weaktrembly-cheeked|firmtrembly-cheeked|broadtrembly-cheeked|narrowtrembly-cheeked"
    r"|heavytrembly-cheeked|lighttrembly-cheeked|thicktrembly-cheeked|thintrembly-cheeked"
    r"|widetrembly-cheeked|juttingtrembly-cheeked|recedingtrembly-cheeked|prominenttrembly-cheeked"
    r"|lanterntrembly-cheeked|irontrembly-cheeked|steeltrembly-cheeked|slacktrembly-cheeked"
    r"|bigfidgety-cheeked|smallfidgety-cheeked|longfidgety-cheeked|shortfidgety-cheeked"
    r"|squarefidgety-cheeked|roundfidgety-cheeked|pointedfidgety-cheeked|strongfidgety-cheeked"
    r"|weakfidgety-cheeked|firmfidgety-cheeked|broadfidgety-cheeked|narrowfidgety-cheeked"
    r"|heavyfidgety-cheeked|lightfidgety-cheeked|thickfidgety-cheeked|thinfidgety-cheeked"
    r"|widefidgety-cheeked|juttingfidgety-cheeked|recedingfidgety-cheeked|prominentfidgety-cheeked"
    r"|lanternfidgety-cheeked|ironfidgety-cheeked|steelfidgety-cheeked|slackfidgety-cheeked"
    r"|bigshuddery-cheeked|smallshuddery-cheeked|longshuddery-cheeked|shortshuddery-cheeked"
    r"|squareshuddery-cheeked|roundshuddery-cheeked|pointedshuddery-cheeked|strongshuddery-cheeked"
    r"|weakshuddery-cheeked|firmshuddery-cheeked|broadshuddery-cheeked|narrowshuddery-cheeked"
    r"|heavyshuddery-cheeked|lightshuddery-cheeked|thickshuddery-cheeked|thinshuddery-cheeked"
    r"|wideshuddery-cheeked|juttingshuddery-cheeked|recedingshuddery-cheeked|prominentshuddery-cheeked"
    r"|lanternshuddery-cheeked|ironshuddery-cheeked|steelshuddery-cheeked|slackshuddery-cheeked"
    r"|bigquivery-cheeked|smallquivery-cheeked|longquivery-cheeked|shortquivery-cheeked"
    r"|squarequivery-cheeked|roundquivery-cheeked|pointedquivery-cheeked|strongquivery-cheeked"
    r"|weakquivery-cheeked|firmquivery-cheeked|broadquivery-cheeked|narrowquivery-cheeked"
    r"|heavyquivery-cheeked|lightquivery-cheeked|thickquivery-cheeked|thinquivery-cheeked"
    r"|widequivery-cheeked|juttingquivery-cheeked|recedingquivery-cheeked|prominentquivery-cheeked"
    r"|lanternquivery-cheeked|ironquivery-cheeked|steelquivery-cheeked|slackquivery-cheeked"
    r"|bigquavery-cheeked|smallquavery-cheeked|longquavery-cheeked|shortquavery-cheeked"
    r"|squarequavery-cheeked|roundquavery-cheeked|pointedquavery-cheeked|strongquavery-cheeked"
    r"|weakquavery-cheeked|firmquavery-cheeked|broadquavery-cheeked|narrowquavery-cheeked"
    r"|heavyquavery-cheeked|lightquavery-cheeked|thickquavery-cheeked|thinquavery-cheeked"
    r"|widequavery-cheeked|juttingquavery-cheeked|recedingquavery-cheeked|prominentquavery-cheeked"
    r"|lanternquavery-cheeked|ironquavery-cheeked|steelquavery-cheeked|slackquavery-cheeked"
    r"|bigtremulous-cheeked|smalltremulous-cheeked|longtremulous-cheeked|shorttremulous-cheeked"
    r"|squaretremulous-cheeked|roundtremulous-cheeked|pointedtremulous-cheeked|strongtremulous-cheeked"
    r"|weaktremulous-cheeked|firmtremulous-cheeked|broadtremulous-cheeked|narrowtremulous-cheeked"
    r"|heavytremulous-cheeked|lighttremulous-cheeked|thicktremulous-cheeked|thintremulous-cheeked"
    r"|widetremulous-cheeked|juttingtremulous-cheeked|recedingtremulous-cheeked|prominenttremulous-cheeked"
    r"|lanterntremulous-cheeked|irontremulous-cheeked|steeltremulous-cheeked|slacktremulous-cheeked"
    r"|bigfluttery-cheeked|smallfluttery-cheeked|longfluttery-cheeked|shortfluttery-cheeked"
    r"|squarefluttery-cheeked|roundfluttery-cheeked|pointedfluttery-cheeked|strongfluttery-cheeked"
    r"|weakfluttery-cheeked|firmfluttery-cheeked|broadfluttery-cheeked|narrowfluttery-cheeked"
    r"|heavyfluttery-cheeked|lightfluttery-cheeked|thickfluttery-cheeked|thinfluttery-cheeked"
    r"|widefluttery-cheeked|juttingfluttery-cheeked|recedingfluttery-cheeked|prominentfluttery-cheeked"
    r"|lanternfluttery-cheeked|ironfluttery-cheeked|steelfluttery-cheeked|slackfluttery-cheeked"
    r"|bigtremulant-cheeked|smalltremulant-cheeked|longtremulant-cheeked|shorttremulant-cheeked"
    r"|squaretremulant-cheeked|roundtremulant-cheeked|pointedtremulant-cheeked|strongtremulant-cheeked"
    r"|weaktremulant-cheeked|firmtremulant-cheeked|broadtremulant-cheeked|narrowtremulant-cheeked"
    r"|heavytremulant-cheeked|lighttremulant-cheeked|thicktremulant-cheeked|thintremulant-cheeked"
    r"|widetremulant-cheeked|juttingtremulant-cheeked|recedingtremulant-cheeked|prominenttremulant-cheeked"
    r"|lanterntremulant-cheeked|irontremulant-cheeked|steeltremulant-cheeked|slacktremulant-cheeked"
    r"|bigwavering-cheeked|smallwavering-cheeked|longwavering-cheeked|shortwavering-cheeked"
    r"|squarewavering-cheeked|roundwavering-cheeked|pointedwavering-cheeked|strongwavering-cheeked"
    r"|weakwavering-cheeked|firmwavering-cheeked|broadwavering-cheeked|narrowwavering-cheeked"
    r"|heavywavering-cheeked|lightwavering-cheeked|thickwavering-cheeked|thinwavering-cheeked"
    r"|widewavering-cheeked|juttingwavering-cheeked|recedingwavering-cheeked|prominentwavering-cheeked"
    r"|lanternwavering-cheeked|ironwavering-cheeked|steelwavering-cheeked|slackwavering-cheeked"
    r"|bigtottering-cheeked|smalltottering-cheeked|longtottering-cheeked|shorttottering-cheeked"
    r"|squaretottering-cheeked|roundtottering-cheeked|pointedtottering-cheeked|strongtottering-cheeked"
    r"|weaktottering-cheeked|firmtottering-cheeked|broadtottering-cheeked|narrowtottering-cheeked"
    r"|heavytottering-cheeked|lighttottering-cheeked|thicktottering-cheeked|thintottering-cheeked"
    r"|widetottering-cheeked|juttingtottering-cheeked|recedingtottering-cheeked|prominenttottering-cheeked"
    r"|lanterntottering-cheeked|irontottering-cheeked|steeltottering-cheeked|slacktottering-cheeked"
    r"|bigwobbling-cheeked|smallwobbling-cheeked|longwobbling-cheeked|shortwobbling-cheeked"
    r"|squarewobbling-cheeked|roundwobbling-cheeked|pointedwobbling-cheeked|strongwobbling-cheeked"
    r"|weakwobbling-cheeked|firmwobbling-cheeked|broadwobbling-cheeked|narrowwobbling-cheeked"
    r"|heavywobbling-cheeked|lightwobbling-cheeked|thickwobbling-cheeked|thinwobbling-cheeked"
    r"|widewobbling-cheeked|juttingwobbling-cheeked|recedingwobbling-cheeked|prominentwobbling-cheeked"
    r"|lanternwobbling-cheeked|ironwobbling-cheeked|steelwobbling-cheeked|slackwobbling-cheeked"
    r"|bigunsteady-cheeked|smallunsteady-cheeked|longunsteady-cheeked|shortunsteady-cheeked"
    r"|squareunsteady-cheeked|roundunsteady-cheeked|pointedunsteady-cheeked|strongunsteady-cheeked"
    r"|weakunsteady-cheeked|firmunsteady-cheeked|broadunsteady-cheeked|narrowunsteady-cheeked"
    r"|heavyunsteady-cheeked|lightunsteady-cheeked|thickunsteady-cheeked|thinunsteady-cheeked"
    r"|wideunsteady-cheeked|juttingunsteady-cheeked|recedingunsteady-cheeked|prominentunsteady-cheeked"
    r"|lanternunsteady-cheeked|ironunsteady-cheeked|steelunsteady-cheeked|slackunsteady-cheeked"
    r"|bigteetering-cheeked|smallteetering-cheeked|longteetering-cheeked|shortteetering-cheeked"
    r"|squareteetering-cheeked|roundteetering-cheeked|pointedteetering-cheeked|strongteetering-cheeked"
    r"|weakteetering-cheeked|firmteetering-cheeked|broadteetering-cheeked|narrowteetering-cheeked"
    r"|heavyteetering-cheeked|lightteetering-cheeked|thickteetering-cheeked|thinteetering-cheeked"
    r"|wideteetering-cheeked|juttingteetering-cheeked|recedingteetering-cheeked|prominentteetering-cheeked"
    r"|lanternteetering-cheeked|ironteetering-cheeked|steelteetering-cheeked|slackteetering-cheeked"
    r"|bigswaying-cheeked|smallswaying-cheeked|longswaying-cheeked|shortswaying-cheeked"
    r"|squareswaying-cheeked|roundswaying-cheeked|pointedswaying-cheeked|strongswaying-cheeked"
    r"|weakswaying-cheeked|firmswaying-cheeked|broadswaying-cheeked|narrowswaying-cheeked"
    r"|heavyswaying-cheeked|lightswaying-cheeked|thickswaying-cheeked|thinswaying-cheeked"
    r"|wideswaying-cheeked|juttingswaying-cheeked|recedingswaying-cheeked|prominentswaying-cheeked"
    r"|lanternswaying-cheeked|ironswaying-cheeked|steelswaying-cheeked|slackswaying-cheeked"
    r"|bigrocking-cheeked|smallrocking-cheeked|longrocking-cheeked|shortrocking-cheeked"
    r"|squarerocking-cheeked|roundrocking-cheeked|pointedrocking-cheeked|strongrocking-cheeked"
    r"|weakrocking-cheeked|firmrocking-cheeked|broadrocking-cheeked|narrowrocking-cheeked"
    r"|heavyrocking-cheeked|lightrocking-cheeked|thickrocking-cheeked|thinrocking-cheeked"
    r"|widerocking-cheeked|juttingrocking-cheeked|recedingrocking-cheeked|prominentrocking-cheeked"
    r"|lanternrocking-cheeked|ironrocking-cheeked|steelrocking-cheeked|slackrocking-cheeked"
    r"|biglurching-cheeked|smalllurching-cheeked|longlurching-cheeked|shortlurching-cheeked"
    r"|squarelurching-cheeked|roundlurching-cheeked|pointedlurching-cheeked|stronglurching-cheeked"
    r"|weaklurching-cheeked|firmlurching-cheeked|broadlurching-cheeked|narrowlurching-cheeked"
    r"|heavylurching-cheeked|lightlurching-cheeked|thicklurching-cheeked|thinlurching-cheeked"
    r"|widelurching-cheeked|juttinglurching-cheeked|recedinglurching-cheeked|prominentlurching-cheeked"
    r"|lanternlurching-cheeked|ironlurching-cheeked|steellurching-cheeked|slacklurching-cheeked"
    r"|bigpitching-cheeked|smallpitching-cheeked|longpitching-cheeked|shortpitching-cheeked"
    r"|squarepitching-cheeked|roundpitching-cheeked|pointedpitching-cheeked|strongpitching-cheeked"
    r"|weakpitching-cheeked|firmpitching-cheeked|broadpitching-cheeked|narrowpitching-cheeked"
    r"|heavypitching-cheeked|lightpitching-cheeked|thickpitching-cheeked|thinpitching-cheeked"
    r"|widepitching-cheeked|juttingpitching-cheeked|recedingpitching-cheeked|prominentpitching-cheeked"
    r"|lanternpitching-cheeked|ironpitching-cheeked|steelpitching-cheeked|slackpitching-cheeked"
    r"|bigrolling-cheeked|smallrolling-cheeked|longrolling-cheeked|shortrolling-cheeked"
    r"|squarerolling-cheeked|roundrolling-cheeked|pointedrolling-cheeked|strongrolling-cheeked"
    r"|weakrolling-cheeked|firmrolling-cheeked|broadrolling-cheeked|narrowrolling-cheeked"
    r"|heavyrolling-cheeked|lightrolling-cheeked|thickrolling-cheeked|thinrolling-cheeked"
    r"|widerolling-cheeked|juttingrolling-cheeked|recedingrolling-cheeked|prominentrolling-cheeked"
    r"|lanternrolling-cheeked|ironrolling-cheeked|steelrolling-cheeked|slackrolling-cheeked"
    r"|bigtilting-cheeked|smalltilting-cheeked|longtilting-cheeked|shorttilting-cheeked"
    r"|squaretilting-cheeked|roundtilting-cheeked|pointedtilting-cheeked|strongtilting-cheeked"
    r"|weaktilting-cheeked|firmtilting-cheeked|broadtilting-cheeked|narrowtilting-cheeked"
    r"|heavytilting-cheeked|lighttilting-cheeked|thicktilting-cheeked|thintilting-cheeked"
    r"|widetilting-cheeked|juttingtilting-cheeked|recedingtilting-cheeked|prominenttilting-cheeked"
    r"|lanterntilting-cheeked|irontilting-cheeked|steeltilting-cheeked|slacktilting-cheeked"
    r"|bigswiveling-cheeked|smallswiveling-cheeked|longswiveling-cheeked|shortswiveling-cheeked"
    r"|squareswiveling-cheeked|roundswiveling-cheeked|pointedswiveling-cheeked|strongswiveling-cheeked"
    r"|weakswiveling-cheeked|firmswiveling-cheeked|broadswiveling-cheeked|narrowswiveling-cheeked"
    r"|heavyswiveling-cheeked|lightswiveling-cheeked|thickswiveling-cheeked|thinswiveling-cheeked"
    r"|wideswiveling-cheeked|juttingswiveling-cheeked|recedingswiveling-cheeked|prominentswiveling-cheeked"
    r"|lanternswiveling-cheeked|ironswiveling-cheeked|steelswiveling-cheeked|slackswiveling-cheeked"
    r"|bigturning-cheeked|smallturning-cheeked|longturning-cheeked|shortturning-cheeked"
    r"|squareturning-cheeked|roundturning-cheeked|pointedturning-cheeked|strongturning-cheeked"
    r"|weakturning-cheeked|firmturning-cheeked|broadturning-cheeked|narrowturning-cheeked"
    r"|heavyturning-cheeked|lightturning-cheeked|thickturning-cheeked|thinturning-cheeked"
    r"|wideturning-cheeked|juttingturning-cheeked|recedingturning-cheeked|prominentturning-cheeked"
    r"|lanternturning-cheeked|ironturning-cheeked|steelturning-cheeked|slackturning-cheeked"
    r"|bigtwisting-cheeked|smalltwisting-cheeked|longtwisting-cheeked|shorttwisting-cheeked"
    r"|squaretwisting-cheeked|roundtwisting-cheeked|pointedtwisting-cheeked|strongtwisting-cheeked"
    r"|weaktwisting-cheeked|firmtwisting-cheeked|broadtwisting-cheeked|narrowtwisting-cheeked"
    r"|heavytwisting-cheeked|lighttwisting-cheeked|thicktwisting-cheeked|thintwisting-cheeked"
    r"|widetwisting-cheeked|juttingtwisting-cheeked|recedingtwisting-cheeked|prominenttwisting-cheeked"
    r"|lanterntwisting-cheeked|irontwisting-cheeked|steeltwisting-cheeked|slacktwisting-cheeked"
    r"|bigrotating-cheeked|smallrotating-cheeked|longrotating-cheeked|shortrotating-cheeked"
    r"|squarerotating-cheeked|roundrotating-cheeked|pointedrotating-cheeked|strongrotating-cheeked"
    r"|weakrotating-cheeked|firmrotating-cheeked|broadrotating-cheeked|narrowrotating-cheeked"
    r"|heavyrotating-cheeked|lightrotating-cheeked|thickrotating-cheeked|thinrotating-cheeked"
    r"|widerotating-cheeked|juttingrotating-cheeked|recedingrotating-cheeked|prominentrotating-cheeked"
    r"|lanternrotating-cheeked|ironrotating-cheeked|steelrotating-cheeked|slackrotating-cheeked"
    r"|bigspinning-cheeked|smallspinning-cheeked|longspinning-cheeked|shortspinning-cheeked"
    r"|squarespinning-cheeked|roundspinning-cheeked|pointedspinning-cheeked|strongspinning-cheeked"
    r"|weakspinning-cheeked|firmspinning-cheeked|broadspinning-cheeked|narrowspinning-cheeked"
    r"|heavyspinning-cheeked|lightspinning-cheeked|thickspinning-cheeked|thinspinning-cheeked"
    r"|widespinning-cheeked|juttingspinning-cheeked|recedingspinning-cheeked|prominentspinning-cheeked"
    r"|lanternspinning-cheeked|ironspinning-cheeked|steelspinning-cheeked|slackspinning-cheeked"
    r"|bigrevolving-cheeked|smallrevolving-cheeked|longrevolving-cheeked|shortrevolving-cheeked"
    r"|squarerevolving-cheeked|roundrevolving-cheeked|pointedrevolving-cheeked|strongrevolving-cheeked"
    r"|weakrevolving-cheeked|firmrevolving-cheeked|broadrevolving-cheeked|narrowrevolving-cheeked"
    r"|heavyrevolving-cheeked|lightrevolving-cheeked|thickrevolving-cheeked|thinrevolving-cheeked"
    r"|widerevolving-cheeked|juttingrevolving-cheeked|recedingrevolving-cheeked|prominentrevolving-cheeked"
    r"|lanternrevolving-cheeked|ironrevolving-cheeked|steelrevolving-cheeked|slackrevolving-cheeked"
    r"|bigwhirling-cheeked|smallwhirling-cheeked|longwhirling-cheeked|shortwhirling-cheeked"
    r"|squarewhirling-cheeked|roundwhirling-cheeked|pointedwhirling-cheeked|strongwhirling-cheeked"
    r"|weakwhirling-cheeked|firmwhirling-cheeked|broadwhirling-cheeked|narrowwhirling-cheeked"
    r"|heavywhirling-cheeked|lightwhirling-cheeked|thickwhirling-cheeked|thinwhirling-cheeked"
    r"|widewhirling-cheeked|juttingwhirling-cheeked|recedingwhirling-cheeked|prominentwhirling-cheeked"
    r"|lanternwhirling-cheeked|ironwhirling-cheeked|steelwhirling-cheeked|slackwhirling-cheeked"
    r"|bigtwirling-cheeked|smalltwirling-cheeked|longtwirling-cheeked|shorttwirling-cheeked"
    r"|squaretwirling-cheeked|roundtwirling-cheeked|pointedtwirling-cheeked|strongtwirling-cheeked"
    r"|weaktwirling-cheeked|firmtwirling-cheeked|broadtwirling-cheeked|narrowtwirling-cheeked"
    r"|heavytwirling-cheeked|lighttwirling-cheeked|thicktwirling-cheeked|thintwirling-cheeked"
    r"|widetwirling-cheeked|juttingtwirling-cheeked|recedingtwirling-cheeked|prominenttwirling-cheeked"
    r"|lanterntwirling-cheeked|irontwirling-cheeked|steeltwirling-cheeked|slacktwirling-cheeked"
    r"|bigswirling-cheeked|smallswirling-cheeked|longswirling-cheeked|shortswirling-cheeked"
    r"|squareswirling-cheeked|roundswirling-cheeked|pointedswirling-cheeked|strongswirling-cheeked"
    r"|weakswirling-cheeked|firmswirling-cheeked|broadswirling-cheeked|narrowswirling-cheeked"
    r"|heavyswirling-cheeked|lightswirling-cheeked|thickswirling-cheeked|thinswirling-cheeked"
    r"|wideswirling-cheeked|juttingswirling-cheeked|recedingswirling-cheeked|prominentswirling-cheeked"
    r"|lanternswirling-cheeked|ironswirling-cheeked|steelswirling-cheeked|slackswirling-cheeked"
    r"|bigcircling-cheeked|smallcircling-cheeked|longcircling-cheeked|shortcircling-cheeked"
    r"|squarecircling-cheeked|roundcircling-cheeked|pointedcircling-cheeked|strongcircling-cheeked"
    r"|weakcircling-cheeked|firmcircling-cheeked|broadcircling-cheeked|narrowcircling-cheeked"
    r"|heavycircling-cheeked|lightcircling-cheeked|thickcircling-cheeked|thincircling-cheeked"
    r"|widecircling-cheeked|juttingcircling-cheeked|recedingcircling-cheeked|prominentcircling-cheeked"
    r"|lanterncircling-cheeked|ironcircling-cheeked|steelcircling-cheeked|slackcircling-cheeked"
    r"|bigorbiting-cheeked|smallorbiting-cheeked|longorbiting-cheeked|shortorbiting-cheeked"
    r"|squareorbiting-cheeked|roundorbiting-cheeked|pointedorbiting-cheeked|strongorbiting-cheeked"
    r"|weakorbiting-cheeked|firmorbiting-cheeked|broadorbiting-cheeked|narroworbiting-cheeked"
    r"|heavyorbiting-cheeked|lightorbiting-cheeked|thickorbiting-cheeked|thinorbiting-cheeked"
    r"|wideorbiting-cheeked|juttingorbiting-cheeked|recedingorbiting-cheeked|prominentorbiting-cheeked"
    r"|lanternorbiting-cheeked|ironorbiting-cheeked|steelorbiting-cheeked|slackorbiting-cheeked"
    r"|biggyrating-cheeked|smallgyrating-cheeked|longgyrating-cheeked|shortgyrating-cheeked"
    r"|squaregyrating-cheeked|roundgyrating-cheeked|pointedgyrating-cheeked|stronggyrating-cheeked"
    r"|weakgyrating-cheeked|firmgyrating-cheeked|broadgyrating-cheeked|narrowgyrating-cheeked"
    r"|heavygyrating-cheeked|lightgyrating-cheeked|thickgyrating-cheeked|thingyrating-cheeked"
    r"|widegyrating-cheeked|juttinggyrating-cheeked|recedinggyrating-cheeked|prominentgyrating-cheeked"
    r"|lanterngyrating-cheeked|irongyrating-cheeked|steelgyrating-cheeked|slackgyrating-cheeked"
    r"|bigspiraling-cheeked|smallspiraling-cheeked|longspiraling-cheeked|shortspiraling-cheeked"
    r"|squarespiraling-cheeked|roundspiraling-cheeked|pointedspiraling-cheeked|strongspiraling-cheeked"
    r"|weakspiraling-cheeked|firmspiraling-cheeked|broadspiraling-cheeked|narrowspiraling-cheeked"
    r"|heavyspiraling-cheeked|lightspiraling-cheeked|thickspiraling-cheeked|thinspiraling-cheeked"
    r"|widespiraling-cheeked|juttingspiraling-cheeked|recedingspiraling-cheeked|prominentspiraling-cheeked"
    r"|lanternspiraling-cheeked|ironspiraling-cheeked|steelspiraling-cheeked|slackspiraling-cheeked"
    r"|bigtumbling-cheeked|smalltumbling-cheeked|longtumbling-cheeked|shorttumbling-cheeked"
    r"|squaretumbling-cheeked|roundtumbling-cheeked|pointedtumbling-cheeked|strongtumbling-cheeked"
    r"|weaktumbling-cheeked|firmtumbling-cheeked|broadtumbling-cheeked|narrowtumbling-cheeked"
    r"|heavytumbling-cheeked|lighttumbling-cheeked|thicktumbling-cheeked|thintumbling-cheeked"
    r"|widetumbling-cheeked|juttingtumbling-cheeked|recedingtumbling-cheeked|prominenttumbling-cheeked"
    r"|lanterntumbling-cheeked|irontumbling-cheeked|steeltumbling-cheeked|slacktumbling-cheeked"
    r"|bigpivoting-cheeked|smallpivoting-cheeked|longpivoting-cheeked|shortpivoting-cheeked"
    r"|squarepivoting-cheeked|roundpivoting-cheeked|pointedpivoting-cheeked|strongpivoting-cheeked"
    r"|weakpivoting-cheeked|firmpivoting-cheeked|broadpivoting-cheeked|narrowpivoting-cheeked"
    r"|heavypivoting-cheeked|lightpivoting-cheeked|thickpivoting-cheeked|thinpivoting-cheeked"
    r"|widepivoting-cheeked|juttingpivoting-cheeked|recedingpivoting-cheeked|prominentpivoting-cheeked"
    r"|lanternpivoting-cheeked|ironpivoting-cheeked|steelpivoting-cheeked|slackpivoting-cheeked"
    r"|bigbobbing-cheeked|smallbobbing-cheeked|longbobbing-cheeked|shortbobbing-cheeked"
    r"|squarebobbing-cheeked|roundbobbing-cheeked|pointedbobbing-cheeked|strongbobbing-cheeked"
    r"|weakbobbing-cheeked|firmbobbing-cheeked|broadbobbing-cheeked|narrowbobbing-cheeked"
    r"|heavybobbing-cheeked|lightbobbing-cheeked|thickbobbing-cheeked|thinbobbing-cheeked"
    r"|widebobbing-cheeked|juttingbobbing-cheeked|recedingbobbing-cheeked|prominentbobbing-cheeked"
    r"|lanternbobbing-cheeked|ironbobbing-cheeked|steelbobbing-cheeked|slackbobbing-cheeked"
    r"|bignodding-cheeked|smallnodding-cheeked|longnodding-cheeked|shortnodding-cheeked"
    r"|squarenodding-cheeked|roundnodding-cheeked|pointednodding-cheeked|strongnodding-cheeked"
    r"|weaknodding-cheeked|firmnodding-cheeked|broadnodding-cheeked|narrownodding-cheeked"
    r"|heavynodding-cheeked|lightnodding-cheeked|thicknodding-cheeked|thinnodding-cheeked"
    r"|widenodding-cheeked|juttingnodding-cheeked|recedingnodding-cheeked|prominentnodding-cheeked"
    r"|lanternnodding-cheeked|ironnodding-cheeked|steelnodding-cheeked|slacknodding-cheeked"
    r"|bigdipping-cheeked|smalldipping-cheeked|longdipping-cheeked|shortdipping-cheeked"
    r"|squaredipping-cheeked|rounddipping-cheeked|pointeddipping-cheeked|strongdipping-cheeked"
    r"|weakdipping-cheeked|firmdipping-cheeked|broaddipping-cheeked|narrowdipping-cheeked"
    r"|heavydipping-cheeked|lightdipping-cheeked|thickdipping-cheeked|thindipping-cheeked"
    r"|widedipping-cheeked|juttingdipping-cheeked|recedingdipping-cheeked|prominentdipping-cheeked"
    r"|lanterndipping-cheeked|irondipping-cheeked|steeldipping-cheeked|slackdipping-cheeked"
    r"|bigleaning-cheeked|smallleaning-cheeked|longleaning-cheeked|shortleaning-cheeked"
    r"|squareleaning-cheeked|roundleaning-cheeked|pointedleaning-cheeked|strongleaning-cheeked"
    r"|weakleaning-cheeked|firmleaning-cheeked|broadleaning-cheeked|narrowleaning-cheeked"
    r"|heavyleaning-cheeked|lightleaning-cheeked|thickleaning-cheeked|thinleaning-cheeked"
    r"|wideleaning-cheeked|juttingleaning-cheeked|recedingleaning-cheeked|prominentleaning-cheeked"
    r"|lanternleaning-cheeked|ironleaning-cheeked|steelleaning-cheeked|slackleaning-cheeked"
    r"|bigbending-cheeked|smallbending-cheeked|longbending-cheeked|shortbending-cheeked"
    r"|squarebending-cheeked|roundbending-cheeked|pointedbending-cheeked|strongbending-cheeked"
    r"|weakbending-cheeked|firmbending-cheeked|broadbending-cheeked|narrowbending-cheeked"
    r"|heavybending-cheeked|lightbending-cheeked|thickbending-cheeked|thinbending-cheeked"
    r"|widebending-cheeked|juttingbending-cheeked|recedingbending-cheeked|prominentbending-cheeked"
    r"|lanternbending-cheeked|ironbending-cheeked|steelbending-cheeked|slackbending-cheeked"
    r"|bigstooping-cheeked|smallstooping-cheeked|longstooping-cheeked|shortstooping-cheeked"
    r"|squarestooping-cheeked|roundstooping-cheeked|pointedstooping-cheeked|strongstooping-cheeked"
    r"|weakstooping-cheeked|firmstooping-cheeked|broadstooping-cheeked|narrowstooping-cheeked"
    r"|heavystooping-cheeked|lightstooping-cheeked|thickstooping-cheeked|thinstooping-cheeked"
    r"|widestooping-cheeked|juttingstooping-cheeked|recedingstooping-cheeked|prominentstooping-cheeked"
    r"|lanternstooping-cheeked|ironstooping-cheeked|steelstooping-cheeked|slackstooping-cheeked"
    r"|bigsloping-cheeked|smallsloping-cheeked|longsloping-cheeked|shortsloping-cheeked"
    r"|squaresloping-cheeked|roundsloping-cheeked|pointedsloping-cheeked|strongsloping-cheeked"
    r"|weaksloping-cheeked|firmsloping-cheeked|broadsloping-cheeked|narrowsloping-cheeked"
    r"|heavysloping-cheeked|lightsloping-cheeked|thicksloping-cheeked|thinsloping-cheeked"
    r"|widesloping-cheeked|juttingsloping-cheeked|recedingsloping-cheeked|prominentsloping-cheeked"
    r"|lanternsloping-cheeked|ironsloping-cheeked|steelsloping-cheeked|slacksloping-cheeked"
    r"|bigcrouching-cheeked|smallcrouching-cheeked|longcrouching-cheeked|shortcrouching-cheeked"
    r"|squarecrouching-cheeked|roundcrouching-cheeked|pointedcrouching-cheeked|strongcrouching-cheeked"
    r"|weakcrouching-cheeked|firmcrouching-cheeked|broadcrouching-cheeked|narrowcrouching-cheeked"
    r"|heavycrouching-cheeked|lightcrouching-cheeked|thickcrouching-cheeked|thincrouching-cheeked"
    r"|widecrouching-cheeked|juttingcrouching-cheeked|recedingcrouching-cheeked|prominentcrouching-cheeked"
    r"|lanterncrouching-cheeked|ironcrouching-cheeked|steelcrouching-cheeked|slackcrouching-cheeked"
    r"|bigkneeling-cheeked|smallkneeling-cheeked|longkneeling-cheeked|shortkneeling-cheeked"
    r"|squarekneeling-cheeked|roundkneeling-cheeked|pointedkneeling-cheeked|strongkneeling-cheeked"
    r"|weakkneeling-cheeked|firmkneeling-cheeked|broadkneeling-cheeked|narrowkneeling-cheeked"
    r"|heavykneeling-cheeked|lightkneeling-cheeked|thickkneeling-cheeked|thinkneeling-cheeked"
    r"|widekneeling-cheeked|juttingkneeling-cheeked|recedingkneeling-cheeked|prominentkneeling-cheeked"
    r"|lanternkneeling-cheeked|ironkneeling-cheeked|steelkneeling-cheeked|slackkneeling-cheeked"
    r"|bigsquatting-cheeked|smallsquatting-cheeked|longsquatting-cheeked|shortsquatting-cheeked"
    r"|squaresquatting-cheeked|roundsquatting-cheeked|pointedsquatting-cheeked|strongsquatting-cheeked"
    r"|weaksquatting-cheeked|firmsquatting-cheeked|broadsquatting-cheeked|narrowsquatting-cheeked"
    r"|heavysquatting-cheeked|lightsquatting-cheeked|thicksquatting-cheeked|thinsquatting-cheeked"
    r"|widesquatting-cheeked|juttingsquatting-cheeked|recedingsquatting-cheeked|prominentsquatting-cheeked"
    r"|lanternsquatting-cheeked|ironsquatting-cheeked|steelsquatting-cheeked|slacksquatting-cheeked"
    r"|bigsitting-cheeked|smallsitting-cheeked|longsitting-cheeked|shortsitting-cheeked"
    r"|squaresitting-cheeked|roundsitting-cheeked|pointedsitting-cheeked|strongsitting-cheeked"
    r"|weaksitting-cheeked|firmsitting-cheeked|broadsitting-cheeked|narrowsitting-cheeked"
    r"|heavysitting-cheeked|lightsitting-cheeked|thicksitting-cheeked|thinsitting-cheeked"
    r"|widesitting-cheeked|juttingsitting-cheeked|recedingsitting-cheeked|prominentsitting-cheeked"
    r"|lanternsitting-cheeked|ironsitting-cheeked|steelsitting-cheeked|slacksitting-cheeked"
    r"|bigstanding-cheeked|smallstanding-cheeked|longstanding-cheeked|shortstanding-cheeked"
    r"|squarestanding-cheeked|roundstanding-cheeked|pointedstanding-cheeked|strongstanding-cheeked"
    r"|weakstanding-cheeked|firmstanding-cheeked|broadstanding-cheeked|narrowstanding-cheeked"
    r"|heavystanding-cheeked|lightstanding-cheeked|thickstanding-cheeked|thinstanding-cheeked"
    r"|widestanding-cheeked|juttingstanding-cheeked|recedingstanding-cheeked|prominentstanding-cheeked"
    r"|lanternstanding-cheeked|ironstanding-cheeked|steelstanding-cheeked|slackstanding-cheeked"
    r"|biglying-cheeked|smalllying-cheeked|longlying-cheeked|shortlying-cheeked"
    r"|squarelying-cheeked|roundlying-cheeked|pointedlying-cheeked|stronglying-cheeked"
    r"|weaklying-cheeked|firmlying-cheeked|broadlying-cheeked|narrowlying-cheeked"
    r"|heavylying-cheeked|lightlying-cheeked|thicklying-cheeked|thinlying-cheeked"
    r"|widelying-cheeked|juttinglying-cheeked|recedinglying-cheeked|prominentlying-cheeked"
    r"|lanternlying-cheeked|ironlying-cheeked|steellying-cheeked|slacklying-cheeked"
    r"|bigreclining-cheeked|smallreclining-cheeked|longreclining-cheeked|shortreclining-cheeked"
    r"|squarereclining-cheeked|roundreclining-cheeked|pointedreclining-cheeked|strongreclining-cheeked"
    r"|weakreclining-cheeked|firmreclining-cheeked|broadreclining-cheeked|narrowreclining-cheeked"
    r"|heavyreclining-cheeked|lightreclining-cheeked|thickreclining-cheeked|thinreclining-cheeked"
    r"|widereclining-cheeked|juttingreclining-cheeked|recedingreclining-cheeked|prominentreclining-cheeked"
    r"|lanternreclining-cheeked|ironreclining-cheeked|steelreclining-cheeked|slackreclining-cheeked"
    r"|bighunching-cheeked|smallhunching-cheeked|longhunching-cheeked|shorthunching-cheeked"
    r"|squarehunching-cheeked|roundhunching-cheeked|pointedhunching-cheeked|stronghunching-cheeked"
    r"|weakhunching-cheeked|firmhunching-cheeked|broadhunching-cheeked|narrowhunching-cheeked"
    r"|heavyhunching-cheeked|lighthunching-cheeked|thickhunching-cheeked|thinhunching-cheeked"
    r"|widehunching-cheeked|juttinghunching-cheeked|recedinghunching-cheeked|prominenthunching-cheeked"
    r"|lanternhunching-cheeked|ironhunching-cheeked|steelhunching-cheeked|slackhunching-cheeked"
    r"|bigperching-cheeked|smallperching-cheeked|longperching-cheeked|shortperching-cheeked"
    r"|squareperching-cheeked|roundperching-cheeked|pointedperching-cheeked|strongperching-cheeked"
    r"|weakperching-cheeked|firmperching-cheeked|broadperching-cheeked|narrowperching-cheeked"
    r"|heavyperching-cheeked|lightperching-cheeked|thickperching-cheeked|thinperching-cheeked"
    r"|wideperching-cheeked|juttingperching-cheeked|recedingperching-cheeked|prominentperching-cheeked"
    r"|lanternperching-cheeked|ironperching-cheeked|steelperching-cheeked|slackperching-cheeked"
    r"|bigbowing-cheeked|smallbowing-cheeked|longbowing-cheeked|shortbowing-cheeked"
    r"|squarebowing-cheeked|roundbowing-cheeked|pointedbowing-cheeked|strongbowing-cheeked"
    r"|weakbowing-cheeked|firmbowing-cheeked|broadbowing-cheeked|narrowbowing-cheeked"
    r"|heavybowing-cheeked|lightbowing-cheeked|thickbowing-cheeked|thinbowing-cheeked"
    r"|widebowing-cheeked|juttingbowing-cheeked|recedingbowing-cheeked|prominentbowing-cheeked"
    r"|lanternbowing-cheeked|ironbowing-cheeked|steelbowing-cheeked|slackbowing-cheeked"
    r"|bigcurtsying-cheeked|smallcurtsying-cheeked|longcurtsying-cheeked|shortcurtsying-cheeked"
    r"|squarecurtsying-cheeked|roundcurtsying-cheeked|pointedcurtsying-cheeked|strongcurtsying-cheeked"
    r"|weakcurtsying-cheeked|firmcurtsying-cheeked|broadcurtsying-cheeked|narrowcurtsying-cheeked"
    r"|heavycurtsying-cheeked|lightcurtsying-cheeked|thickcurtsying-cheeked|thincurtsying-cheeked"
    r"|widecurtsying-cheeked|juttingcurtsying-cheeked|recedingcurtsying-cheeked|prominentcurtsying-cheeked"
    r"|lanterncurtsying-cheeked|ironcurtsying-cheeked|steelcurtsying-cheeked|slackcurtsying-cheeked"
    r"|bigfacing-cheeked|smallfacing-cheeked|longfacing-cheeked|shortfacing-cheeked"
    r"|squarefacing-cheeked|roundfacing-cheeked|pointedfacing-cheeked|strongfacing-cheeked"
    r"|weakfacing-cheeked|firmfacing-cheeked|broadfacing-cheeked|narrowfacing-cheeked"
    r"|heavyfacing-cheeked|lightfacing-cheeked|thickfacing-cheeked|thinfacing-cheeked"
    r"|widefacing-cheeked|juttingfacing-cheeked|recedingfacing-cheeked|prominentfacing-cheeked"
    r"|lanternfacing-cheeked|ironfacing-cheeked|steelfacing-cheeked|slackfacing-cheeked"
    r"|bigsmiling-cheeked|smallsmiling-cheeked|longsmiling-cheeked|shortsmiling-cheeked"
    r"|squaresmiling-cheeked|roundsmiling-cheeked|pointedsmiling-cheeked|strongsmiling-cheeked"
    r"|weaksmiling-cheeked|firmsmiling-cheeked|broadsmiling-cheeked|narrowsmiling-cheeked"
    r"|heavysmiling-cheeked|lightsmiling-cheeked|thicksmiling-cheeked|thinsmiling-cheeked"
    r"|widesmiling-cheeked|juttingsmiling-cheeked|recedingsmiling-cheeked|prominentsmiling-cheeked"
    r"|lanternsmiling-cheeked|ironsmiling-cheeked|steelsmiling-cheeked|slacksmiling-cheeked"
    r"|biggrinning-cheeked|smallgrinning-cheeked|longgrinning-cheeked|shortgrinning-cheeked"
    r"|squaregrinning-cheeked|roundgrinning-cheeked|pointedgrinning-cheeked|stronggrinning-cheeked"
    r"|weakgrinning-cheeked|firmgrinning-cheeked|broadgrinning-cheeked|narrowgrinning-cheeked"
    r"|heavygrinning-cheeked|lightgrinning-cheeked|thickgrinning-cheeked|thingrinning-cheeked"
    r"|widegrinning-cheeked|juttinggrinning-cheeked|recedinggrinning-cheeked|prominentgrinning-cheeked"
    r"|lanterngrinning-cheeked|irongrinning-cheeked|steelgrinning-cheeked|slackgrinning-cheeked"
    r"|biglaughing-cheeked|smalllaughing-cheeked|longlaughing-cheeked|shortlaughing-cheeked"
    r"|squarelaughing-cheeked|roundlaughing-cheeked|pointedlaughing-cheeked|stronglaughing-cheeked"
    r"|weaklaughing-cheeked|firmlaughing-cheeked|broadlaughing-cheeked|narrowlaughing-cheeked"
    r"|heavylaughing-cheeked|lightlaughing-cheeked|thicklaughing-cheeked|thinlaughing-cheeked"
    r"|widelaughing-cheeked|juttinglaughing-cheeked|recedinglaughing-cheeked|prominentlaughing-cheeked"
    r"|lanternlaughing-cheeked|ironlaughing-cheeked|steellaughing-cheeked|slacklaughing-cheeked"
    r"|bigfrowning-cheeked|smallfrowning-cheeked|longfrowning-cheeked|shortfrowning-cheeked"
    r"|squarefrowning-cheeked|roundfrowning-cheeked|pointedfrowning-cheeked|strongfrowning-cheeked"
    r"|weakfrowning-cheeked|firmfrowning-cheeked|broadfrowning-cheeked|narrowfrowning-cheeked"
    r"|heavyfrowning-cheeked|lightfrowning-cheeked|thickfrowning-cheeked|thinfrowning-cheeked"
    r"|widefrowning-cheeked|juttingfrowning-cheeked|recedingfrowning-cheeked|prominentfrowning-cheeked"
    r"|lanternfrowning-cheeked|ironfrowning-cheeked|steelfrowning-cheeked|slackfrowning-cheeked"
    r"|bigscowling-cheeked|smallscowling-cheeked|longscowling-cheeked|shortscowling-cheeked"
    r"|squarescowling-cheeked|roundscowling-cheeked|pointedscowling-cheeked|strongscowling-cheeked"
    r"|weakscowling-cheeked|firmscowling-cheeked|broadscowling-cheeked|narrowscowling-cheeked"
    r"|heavyscowling-cheeked|lightscowling-cheeked|thickscowling-cheeked|thinscowling-cheeked"
    r"|widescowling-cheeked|juttingscowling-cheeked|recedingscowling-cheeked|prominentscowling-cheeked"
    r"|lanternscowling-cheeked|ironscowling-cheeked|steelscowling-cheeked|slackscowling-cheeked"
    r"|bigpouting-cheeked|smallpouting-cheeked|longpouting-cheeked|shortpouting-cheeked"
    r"|squarepouting-cheeked|roundpouting-cheeked|pointedpouting-cheeked|strongpouting-cheeked"
    r"|weakpouting-cheeked|firmpouting-cheeked|broadpouting-cheeked|narrowpouting-cheeked"
    r"|heavypouting-cheeked|lightpouting-cheeked|thickpouting-cheeked|thinpouting-cheeked"
    r"|widepouting-cheeked|juttingpouting-cheeked|recedingpouting-cheeked|prominentpouting-cheeked"
    r"|lanternpouting-cheeked|ironpouting-cheeked|steelpouting-cheeked|slackpouting-cheeked"
    r"|bigsmirking-cheeked|smallsmirking-cheeked|longsmirking-cheeked|shortsmirking-cheeked"
    r"|squaresmirking-cheeked|roundsmirking-cheeked|pointedsmirking-cheeked|strongsmirking-cheeked"
    r"|weaksmirking-cheeked|firmsmirking-cheeked|broadsmirking-cheeked|narrowsmirking-cheeked"
    r"|heavysmirking-cheeked|lightsmirking-cheeked|thicksmirking-cheeked|thinsmirking-cheeked"
    r"|widesmirking-cheeked|juttingsmirking-cheeked|recedingsmirking-cheeked|prominentsmirking-cheeked"
    r"|lanternsmirking-cheeked|ironsmirking-cheeked|steelsmirking-cheeked|slacksmirking-cheeked"
    r"|bigwinking-cheeked|smallwinking-cheeked|longwinking-cheeked|shortwinking-cheeked"
    r"|squarewinking-cheeked|roundwinking-cheeked|pointedwinking-cheeked|strongwinking-cheeked"
    r"|weakwinking-cheeked|firmwinking-cheeked|broadwinking-cheeked|narrowwinking-cheeked"
    r"|heavywinking-cheeked|lightwinking-cheeked|thickwinking-cheeked|thinwinking-cheeked"
    r"|widewinking-cheeked|juttingwinking-cheeked|recedingwinking-cheeked|prominentwinking-cheeked"
    r"|lanternwinking-cheeked|ironwinking-cheeked|steelwinking-cheeked|slackwinking-cheeked"
    r"|bigblushing-cheeked|smallblushing-cheeked|longblushing-cheeked|shortblushing-cheeked"
    r"|squareblushing-cheeked|roundblushing-cheeked|pointedblushing-cheeked|strongblushing-cheeked"
    r"|weakblushing-cheeked|firmblushing-cheeked|broadblushing-cheeked|narrowblushing-cheeked"
    r"|heavyblushing-cheeked|lightblushing-cheeked|thickblushing-cheeked|thinblushing-cheeked"
    r"|wideblushing-cheeked|juttingblushing-cheeked|recedingblushing-cheeked|prominentblushing-cheeked"
    r"|lanternblushing-cheeked|ironblushing-cheeked|steelblushing-cheeked|slackblushing-cheeked"
    r"|bigsleepy-cheeked|smallsleepy-cheeked|longsleepy-cheeked|shortsleepy-cheeked"
    r"|squaresleepy-cheeked|roundsleepy-cheeked|pointedsleepy-cheeked|strongsleepy-cheeked"
    r"|weaksleepy-cheeked|firmsleepy-cheeked|broadsleepy-cheeked|narrowsleepy-cheeked"
    r"|heavysleepy-cheeked|lightsleepy-cheeked|thicksleepy-cheeked|thinsleepy-cheeked"
    r"|widesleepy-cheeked|juttingsleepy-cheeked|recedingsleepy-cheeked|prominentsleepy-cheeked"
    r"|lanternsleepy-cheeked|ironsleepy-cheeked|steelsleepy-cheeked|slacksleepy-cheeked"
    r"|bigyawning-cheeked|smallyawning-cheeked|longyawning-cheeked|shortyawning-cheeked"
    r"|squareyawning-cheeked|roundyawning-cheeked|pointedyawning-cheeked|strongyawning-cheeked"
    r"|weakyawning-cheeked|firmyawning-cheeked|broadyawning-cheeked|narrowyawning-cheeked"
    r"|heavyyawning-cheeked|lightyawning-cheeked|thickyawning-cheeked|thinyawning-cheeked"
    r"|wideyawning-cheeked|juttingyawning-cheeked|recedingyawning-cheeked|prominentyawning-cheeked"
    r"|lanternyawning-cheeked|ironyawning-cheeked|steelyawning-cheeked|slackyawning-cheeked"
    r"|bigdrowsy-cheeked|smalldrowsy-cheeked|longdrowsy-cheeked|shortdrowsy-cheeked"
    r"|squaredrowsy-cheeked|rounddrowsy-cheeked|pointeddrowsy-cheeked|strongdrowsy-cheeked"
    r"|weakdrowsy-cheeked|firmdrowsy-cheeked|broaddrowsy-cheeked|narrowdrowsy-cheeked"
    r"|heavydrowsy-cheeked|lightdrowsy-cheeked|thickdrowsy-cheeked|thindrowsy-cheeked"
    r"|widedrowsy-cheeked|juttingdrowsy-cheeked|recedingdrowsy-cheeked|prominentdrowsy-cheeked"
    r"|lanterndrowsy-cheeked|irondrowsy-cheeked|steeldrowsy-cheeked|slackdrowsy-cheeked"
    r"|bigsnoozing-cheeked|smallsnoozing-cheeked|longsnoozing-cheeked|shortsnoozing-cheeked"
    r"|squaresnoozing-cheeked|roundsnoozing-cheeked|pointedsnoozing-cheeked|strongsnoozing-cheeked"
    r"|weaksnoozing-cheeked|firmsnoozing-cheeked|broadsnoozing-cheeked|narrowsnoozing-cheeked"
    r"|heavysnoozing-cheeked|lightsnoozing-cheeked|thicksnoozing-cheeked|thinsnoozing-cheeked"
    r"|widesnoozing-cheeked|juttingsnoozing-cheeked|recedingsnoozing-cheeked|prominentsnoozing-cheeked"
    r"|lanternsnoozing-cheeked|ironsnoozing-cheeked|steelsnoozing-cheeked"
    r"|slacksnoozing-cheeked"
    r"|bigdozing-cheeked|smalldozing-cheeked|longdozing-cheeked|shortdozing-cheeked"
    r"|squaredozing-cheeked|rounddozing-cheeked|pointeddozing-cheeked|strongdozing-cheeked"
    r"|weakdozing-cheeked|firmdozing-cheeked|broaddozing-cheeked|narrowdozing-cheeked"
    r"|heavydozing-cheeked|lightdozing-cheeked|thickdozing-cheeked|thindozing-cheeked"
    r"|widedozing-cheeked|juttingdozing-cheeked|recedingdozing-cheeked|prominentdozing-cheeked"
    r"|lanterndozing-cheeked|irondozing-cheeked|steeldozing-cheeked|slackdozing-cheeked"
    r"|bigsnoring-cheeked|smallsnoring-cheeked|longsnoring-cheeked|shortsnoring-cheeked"
    r"|squaresnoring-cheeked|roundsnoring-cheeked|pointedsnoring-cheeked|strongsnoring-cheeked"
    r"|weaksnoring-cheeked|firmsnoring-cheeked|broadsnoring-cheeked|narrowsnoring-cheeked"
    r"|heavysnoring-cheeked|lightsnoring-cheeked|thicksnoring-cheeked|thinsnoring-cheeked"
    r"|widesnoring-cheeked|juttingsnoring-cheeked|recedingsnoring-cheeked|prominentsnoring-cheeked"
    r"|lanternsnoring-cheeked|ironsnoring-cheeked|steelsnoring-cheeked|slacksnoring-cheeked"
    r"|bigresting-cheeked|smallresting-cheeked|longresting-cheeked|shortresting-cheeked"
    r"|squareresting-cheeked|roundresting-cheeked|pointedresting-cheeked|strongresting-cheeked"
    r"|weakresting-cheeked|firmresting-cheeked|broadresting-cheeked|narrowresting-cheeked"
    r"|heavyresting-cheeked|lightresting-cheeked|thickresting-cheeked|thinresting-cheeked"
    r"|wideresting-cheeked|juttingresting-cheeked|recedingresting-cheeked|prominentresting-cheeked"
    r"|lanternresting-cheeked|ironresting-cheeked|steelresting-cheeked|slackresting-cheeked"
    r"|bigdreaming-cheeked|smalldreaming-cheeked|longdreaming-cheeked|shortdreaming-cheeked"
    r"|squaredreaming-cheeked|rounddreaming-cheeked|pointeddreaming-cheeked|strongdreaming-cheeked"
    r"|weakdreaming-cheeked|firmdreaming-cheeked|broaddreaming-cheeked|narrowdreaming-cheeked"
    r"|heavydreaming-cheeked|lightdreaming-cheeked|thickdreaming-cheeked|thindreaming-cheeked"
    r"|widedreaming-cheeked|juttingdreaming-cheeked|recedingdreaming-cheeked|prominentdreaming-cheeked"
    r"|lanterndreaming-cheeked|irondreaming-cheeked|steeldreaming-cheeked|slackdreaming-cheeked"
    r"|bignapping-cheeked|smallnapping-cheeked|longnapping-cheeked|shortnapping-cheeked"
    r"|squarenapping-cheeked|roundnapping-cheeked|pointednapping-cheeked|strongnapping-cheeked"
    r"|weaknapping-cheeked|firmnapping-cheeked|broadnapping-cheeked|narrownapping-cheeked"
    r"|heavynapping-cheeked|lightnapping-cheeked|thicknapping-cheeked|thinnapping-cheeked"
    r"|widenapping-cheeked|juttingnapping-cheeked|recedingnapping-cheeked|prominentnapping-cheeked"
    r"|lanternnapping-cheeked|ironnapping-cheeked|steelnapping-cheeked|slacknapping-cheeked"
    r"|bigslumbering-cheeked|smallslumbering-cheeked|longslumbering-cheeked|shortslumbering-cheeked"
    r"|squareslumbering-cheeked|roundslumbering-cheeked|pointedslumbering-cheeked|strongslumbering-cheeked"
    r"|weakslumbering-cheeked|firmslumbering-cheeked|broadslumbering-cheeked|narrowslumbering-cheeked"
    r"|heavyslumbering-cheeked|lightslumbering-cheeked|thickslumbering-cheeked|thinslumbering-cheeked"
    r"|wideslumbering-cheeked|juttingslumbering-cheeked|recedingslumbering-cheeked|prominentslumbering-cheeked"
    r"|lanternslumbering-cheeked|ironslumbering-cheeked|steelslumbering-cheeked|slackslumbering-cheeked"
    r"|bigsleeping-cheeked|smallsleeping-cheeked|longsleeping-cheeked|shortsleeping-cheeked"
    r"|squaresleeping-cheeked|roundsleeping-cheeked|pointedsleeping-cheeked|strongsleeping-cheeked"
    r"|weaksleeping-cheeked|firmsleeping-cheeked|broadsleeping-cheeked|narrowsleeping-cheeked"
    r"|heavysleeping-cheeked|lightsleeping-cheeked|thicksleeping-cheeked|thinsleeping-cheeked"
    r"|widesleeping-cheeked|juttingsleeping-cheeked|recedingsleeping-cheeked|prominentsleeping-cheeked"
    r"|lanternsleeping-cheeked|ironsleeping-cheeked|steelsleeping-cheeked|slacksleeping-cheeked"
    r"|bigwaking-cheeked|smallwaking-cheeked|longwaking-cheeked|shortwaking-cheeked"
    r"|squarewaking-cheeked|roundwaking-cheeked|pointedwaking-cheeked|strongwaking-cheeked"
    r"|weakwaking-cheeked|firmwaking-cheeked|broadwaking-cheeked|narrowwaking-cheeked"
    r"|heavywaking-cheeked|lightwaking-cheeked|thickwaking-cheeked|thinwaking-cheeked"
    r"|widewaking-cheeked|juttingwaking-cheeked|recedingwaking-cheeked|prominentwaking-cheeked"
    r"|lanternwaking-cheeked|ironwaking-cheeked|steelwaking-cheeked|slackwaking-cheeked"
    r"|bigstirring-cheeked|smallstirring-cheeked|longstirring-cheeked|shortstirring-cheeked"
    r"|squarestirring-cheeked|roundstirring-cheeked|pointedstirring-cheeked|strongstirring-cheeked"
    r"|weakstirring-cheeked|firmstirring-cheeked|broadstirring-cheeked|narrowstirring-cheeked"
    r"|heavystirring-cheeked|lightstirring-cheeked|thickstirring-cheeked|thinstirring-cheeked"
    r"|widestirring-cheeked|juttingstirring-cheeked|recedingstirring-cheeked|prominentstirring-cheeked"
    r"|lanternstirring-cheeked|ironstirring-cheeked|steelstirring-cheeked|slackstirring-cheeked"
    r"|bigawaking-cheeked|smallawaking-cheeked|longawaking-cheeked|shortawaking-cheeked"
    r"|squareawaking-cheeked|roundawaking-cheeked|pointedawaking-cheeked|strongawaking-cheeked"
    r"|weakawaking-cheeked|firmawaking-cheeked|broadawaking-cheeked|narrowawaking-cheeked"
    r"|heavyawaking-cheeked|lightawaking-cheeked|thickawaking-cheeked|thinawaking-cheeked"
    r"|wideawaking-cheeked|juttingawaking-cheeked|recedingawaking-cheeked|prominentawaking-cheeked"
    r"|lanternawaking-cheeked|ironawaking-cheeked|steelawaking-cheeked|slackawaking-cheeked"
    r"|bigrousing-cheeked|smallrousing-cheeked|longrousing-cheeked|shortrousing-cheeked"
    r"|squarerousing-cheeked|roundrousing-cheeked|pointedrousing-cheeked|strongrousing-cheeked"
    r"|weakrousing-cheeked|firmrousing-cheeked|broadrousing-cheeked|narrowrousing-cheeked"
    r"|heavyrousing-cheeked|lightrousing-cheeked|thickrousing-cheeked|thinrousing-cheeked"
    r"|widerousing-cheeked|juttingrousing-cheeked|recedingrousing-cheeked|prominentrousing-cheeked"
    r"|lanternrousing-cheeked|ironrousing-cheeked|steelrousing-cheeked|slackrousing-cheeked"
    r"|bigarousing-cheeked|smallarousing-cheeked|longarousing-cheeked|shortarousing-cheeked"
    r"|squarearousing-cheeked|roundarousing-cheeked|pointedarousing-cheeked|strongarousing-cheeked"
    r"|weakarousing-cheeked|firmarousing-cheeked|broadarousing-cheeked|narrowarousing-cheeked"
    r"|heavyarousing-cheeked|lightarousing-cheeked|thickarousing-cheeked|thinarousing-cheeked"
    r"|widearousing-cheeked|juttingarousing-cheeked|recedingarousing-cheeked|prominentarousing-cheeked"
    r"|lanternarousing-cheeked|ironarousing-cheeked|steelarousing-cheeked|slackarousing-cheeked"
    r"|bigreviving-cheeked|smallreviving-cheeked|longreviving-cheeked|shortreviving-cheeked"
    r"|squarereviving-cheeked|roundreviving-cheeked|pointedreviving-cheeked|strongreviving-cheeked"
    r"|weakreviving-cheeked|firmreviving-cheeked|broadreviving-cheeked|narrowreviving-cheeked"
    r"|heavyreviving-cheeked|lightreviving-cheeked|thickreviving-cheeked|thinreviving-cheeked"
    r"|widereviving-cheeked|juttingreviving-cheeked|recedingreviving-cheeked|prominentreviving-cheeked"
    r"|lanternreviving-cheeked|ironreviving-cheeked|steelreviving-cheeked|slackreviving-cheeked"
    r"|bigawakening-cheeked|smallawakening-cheeked|longawakening-cheeked|shortawakening-cheeked"
    r"|squareawakening-cheeked|roundawakening-cheeked|pointedawakening-cheeked|strongawakening-cheeked"
    r"|weakawakening-cheeked|firmawakening-cheeked|broadawakening-cheeked|narrowawakening-cheeked"
    r"|heavyawakening-cheeked|lightawakening-cheeked|thickawakening-cheeked|thinawakening-cheeked"
    r"|wideawakening-cheeked|juttingawakening-cheeked|recedingawakening-cheeked|prominentawakening-cheeked"
    r"|lanternawakening-cheeked|ironawakening-cheeked|steelawakening-cheeked|slackawakening-cheeked"
    r"|bigreawakening-cheeked|smallreawakening-cheeked|longreawakening-cheeked|shortreawakening-cheeked"
    r"|squarereawakening-cheeked|roundreawakening-cheeked|pointedreawakening-cheeked|strongreawakening-cheeked"
    r"|weakreawakening-cheeked|firmreawakening-cheeked|broadreawakening-cheeked|narrowreawakening-cheeked"
    r"|heavyreawakening-cheeked|lightreawakening-cheeked|thickreawakening-cheeked|thinreawakening-cheeked"
    r"|widereawakening-cheeked|juttingreawakening-cheeked|recedingreawakening-cheeked|prominentreawakening-cheeked"
    r"|lanternreawakening-cheeked|ironreawakening-cheeked|steelreawakening-cheeked|slackreawakening-cheeked"
    r"|bigresuscitating-cheeked|smallresuscitating-cheeked|longresuscitating-cheeked|shortresuscitating-cheeked"
    r"|squareresuscitating-cheeked|roundresuscitating-cheeked|pointedresuscitating-cheeked|strongresuscitating-cheeked"
    r"|weakresuscitating-cheeked|firmresuscitating-cheeked|broadresuscitating-cheeked|narrowresuscitating-cheeked"
    r"|heavyresuscitating-cheeked|lightresuscitating-cheeked|thickresuscitating-cheeked|thinresuscitating-cheeked"
    r"|wideresuscitating-cheeked|juttingresuscitating-cheeked|recedingresuscitating-cheeked|prominentresuscitating-cheeked"
    r"|lanternresuscitating-cheeked|ironresuscitating-cheeked|steelresuscitating-cheeked|slackresuscitating-cheeked"
    r"|bigresurrecting-cheeked|smallresurrecting-cheeked|longresurrecting-cheeked|shortresurrecting-cheeked"
    r"|squareresurrecting-cheeked|roundresurrecting-cheeked|pointedresurrecting-cheeked|strongresurrecting-cheeked"
    r"|weakresurrecting-cheeked|firmresurrecting-cheeked|broadresurrecting-cheeked|narrowresurrecting-cheeked"
    r"|heavyresurrecting-cheeked|lightresurrecting-cheeked|thickresurrecting-cheeked|thinresurrecting-cheeked"
    r"|wideresurrecting-cheeked|juttingresurrecting-cheeked|recedingresurrecting-cheeked|prominentresurrecting-cheeked"
    r"|lanternresurrecting-cheeked|ironresurrecting-cheeked|steelresurrecting-cheeked|slackresurrecting-cheeked"
    r"|bigreborn-cheeked|smallreborn-cheeked|longreborn-cheeked|shortreborn-cheeked"
    r"|squarereborn-cheeked|roundreborn-cheeked|pointedreborn-cheeked|strongreborn-cheeked"
    r"|weakreborn-cheeked|firmreborn-cheeked|broadreborn-cheeked|narrowreborn-cheeked"
    r"|heavyreborn-cheeked|lightreborn-cheeked|thickreborn-cheeked|thinreborn-cheeked"
    r"|widereborn-cheeked|juttingreborn-cheeked|recedingreborn-cheeked|prominentreborn-cheeked"
    r"|lanternreborn-cheeked|ironreborn-cheeked|steelreborn-cheeked|slackreborn-cheeked"
    r"|bigrevived-cheeked|smallrevived-cheeked|longrevived-cheeked|shortrevived-cheeked"
    r"|squarerevived-cheeked|roundrevived-cheeked|pointedrevived-cheeked|strongrevived-cheeked"
    r"|weakrevived-cheeked|firmrevived-cheeked|broadrevived-cheeked|narrowrevived-cheeked"
    r"|heavyrevived-cheeked|lightrevived-cheeked|thickrevived-cheeked|thinrevived-cheeked"
    r"|widerevived-cheeked|juttingrevived-cheeked|recedingrevived-cheeked|prominentrevived-cheeked"
    r"|lanternrevived-cheeked|ironrevived-cheeked|steelrevived-cheeked|slackrevived-cheeked"
    r"|bigreincarnated-cheeked|smallreincarnated-cheeked|longreincarnated-cheeked|shortreincarnated-cheeked"
    r"|squarereincarnated-cheeked|roundreincarnated-cheeked|pointedreincarnated-cheeked|strongreincarnated-cheeked"
    r"|weakreincarnated-cheeked|firmreincarnated-cheeked|broadreincarnated-cheeked|narrowreincarnated-cheeked"
    r"|heavyreincarnated-cheeked|lightreincarnated-cheeked|thickreincarnated-cheeked|thinreincarnated-cheeked"
    r"|widereincarnated-cheeked|juttingreincarnated-cheeked|recedingreincarnated-cheeked|prominentreincarnated-cheeked"
    r"|lanternreincarnated-cheeked|ironreincarnated-cheeked|steelreincarnated-cheeked|slackreincarnated-cheeked"
    r"|bigresurrected-cheeked|smallresurrected-cheeked|longresurrected-cheeked|shortresurrected-cheeked"
    r"|squareresurrected-cheeked|roundresurrected-cheeked|pointedresurrected-cheeked|strongresurrected-cheeked"
    r"|weakresurrected-cheeked|firmresurrected-cheeked|broadresurrected-cheeked|narrowresurrected-cheeked"
    r"|heavyresurrected-cheeked|lightresurrected-cheeked|thickresurrected-cheeked|thinresurrected-cheeked"
    r"|wideresurrected-cheeked|juttingresurrected-cheeked|recedingresurrected-cheeked|prominentresurrected-cheeked"
    r"|lanternresurrected-cheeked|ironresurrected-cheeked|steelresurrected-cheeked|slackresurrected-cheeked"
    r"|bigreanimated-cheeked|smallreanimated-cheeked|longreanimated-cheeked|shortreanimated-cheeked"
    r"|squarereanimated-cheeked|roundreanimated-cheeked|pointedreanimated-cheeked|strongreanimated-cheeked"
    r"|weakreanimated-cheeked|firmreanimated-cheeked|broadreanimated-cheeked|narrowreanimated-cheeked"
    r"|heavyreanimated-cheeked|lightreanimated-cheeked|thickreanimated-cheeked|thinreanimated-cheeked"
    r"|widereanimated-cheeked|juttingreanimated-cheeked|recedingreanimated-cheeked|prominentreanimated-cheeked"
    r"|lanternreanimated-cheeked|ironreanimated-cheeked|steelreanimated-cheeked|slackreanimated-cheeked"
    r"|bigregenerated-cheeked|smallregenerated-cheeked|longregenerated-cheeked|shortregenerated-cheeked"
    r"|squareregenerated-cheeked|roundregenerated-cheeked|pointedregenerated-cheeked|strongregenerated-cheeked"
    r"|weakregenerated-cheeked|firmregenerated-cheeked|broadregenerated-cheeked|narrowregenerated-cheeked"
    r"|heavyregenerated-cheeked|lightregenerated-cheeked|thickregenerated-cheeked|thinregenerated-cheeked"
    r"|wideregenerated-cheeked|juttingregenerated-cheeked|recedingregenerated-cheeked|prominentregenerated-cheeked"
    r"|lanternregenerated-cheeked|ironregenerated-cheeked|steelregenerated-cheeked|slackregenerated-cheeked"
    r"|bigrenewed-cheeked|smallrenewed-cheeked|longrenewed-cheeked|shortrenewed-cheeked"
    r"|squarerenewed-cheeked|roundrenewed-cheeked|pointedrenewed-cheeked|strongrenewed-cheeked"
    r"|weakrenewed-cheeked|firmrenewed-cheeked|broadrenewed-cheeked|narrowrenewed-cheeked"
    r"|heavyrenewed-cheeked|lightrenewed-cheeked|thickrenewed-cheeked|thinrenewed-cheeked"
    r"|widerenewed-cheeked|juttingrenewed-cheeked|recedingrenewed-cheeked|prominentrenewed-cheeked"
    r"|lanternrenewed-cheeked|ironrenewed-cheeked|steelrenewed-cheeked|slackrenewed-cheeked"
    r"|bigrestored-cheeked|smallrestored-cheeked|longrestored-cheeked|shortrestored-cheeked"
    r"|squarerestored-cheeked|roundrestored-cheeked|pointedrestored-cheeked|strongrestored-cheeked"
    r"|weakrestored-cheeked|firmrestored-cheeked|broadrestored-cheeked|narrowrestored-cheeked"
    r"|heavyrestored-cheeked|lightrestored-cheeked|thickrestored-cheeked|thinrestored-cheeked"
    r"|widerestored-cheeked|juttingrestored-cheeked|recedingrestored-cheeked|prominentrestored-cheeked"
    r"|lanternrestored-cheeked|ironrestored-cheeked|steelrestored-cheeked|slackrestored-cheeked"
    r"|bigrevitalized-cheeked|smallrevitalized-cheeked|longrevitalized-cheeked|shortrevitalized-cheeked"
    r"|squarerevitalized-cheeked|roundrevitalized-cheeked|pointedrevitalized-cheeked|strongrevitalized-cheeked"
    r"|weakrevitalized-cheeked|firmrevitalized-cheeked|broadrevitalized-cheeked|narrowrevitalized-cheeked"
    r"|heavyrevitalized-cheeked|lightrevitalized-cheeked|thickrevitalized-cheeked|thinrevitalized-cheeked"
    r"|widerevitalized-cheeked|juttingrevitalized-cheeked|recedingrevitalized-cheeked|prominentrevitalized-cheeked"
    r"|lanternrevitalized-cheeked|ironrevitalized-cheeked|steelrevitalized-cheeked|slackrevitalized-cheeked"
    r"|bigrefreshed-cheeked|smallrefreshed-cheeked|longrefreshed-cheeked|shortrefreshed-cheeked"
    r"|squarerefreshed-cheeked|roundrefreshed-cheeked|pointedrefreshed-cheeked|strongrefreshed-cheeked"
    r"|weakrefreshed-cheeked|firmrefreshed-cheeked|broadrefreshed-cheeked|narrowrefreshed-cheeked"
    r"|heavyrefreshed-cheeked|lightrefreshed-cheeked|thickrefreshed-cheeked|thinrefreshed-cheeked"
    r"|widerefreshed-cheeked|juttingrefreshed-cheeked|recedingrefreshed-cheeked|prominentrefreshed-cheeked"
    r"|lanternrefreshed-cheeked|ironrefreshed-cheeked|steelrefreshed-cheeked|slackrefreshed-cheeked"
    r"|bigrejuvenated-cheeked|smallrejuvenated-cheeked|longrejuvenated-cheeked|shortrejuvenated-cheeked"
    r"|squarerejuvenated-cheeked|roundrejuvenated-cheeked|pointedrejuvenated-cheeked|strongrejuvenated-cheeked"
    r"|weakrejuvenated-cheeked|firmrejuvenated-cheeked|broadrejuvenated-cheeked|narrowrejuvenated-cheeked"
    r"|heavyrejuvenated-cheeked|lightrejuvenated-cheeked|thickrejuvenated-cheeked|thinrejuvenated-cheeked"
    r"|widerejuvenated-cheeked|juttingrejuvenated-cheeked|recedingrejuvenated-cheeked|prominentrejuvenated-cheeked"
    r"|lanternrejuvenated-cheeked|ironrejuvenated-cheeked|steelrejuvenated-cheeked|slackrejuvenated-cheeked"
    r"|bigreawakened-cheeked|smallreawakened-cheeked|longreawakened-cheeked|shortreawakened-cheeked"
    r"|squarereawakened-cheeked|roundreawakened-cheeked|pointedreawakened-cheeked|strongreawakened-cheeked"
    r"|weakreawakened-cheeked|firmreawakened-cheeked|broadreawakened-cheeked|narrowreawakened-cheeked"
    r"|heavyreawakened-cheeked|lightreawakened-cheeked|thickreawakened-cheeked|thinreawakened-cheeked"
    r"|widereawakened-cheeked|juttingreawakened-cheeked|recedingreawakened-cheeked|prominentreawakened-cheeked"
    r"|lanternreawakened-cheeked|ironreawakened-cheeked|steelreawakened-cheeked|slackreawakened-cheeked"
    r"|bigrekindled-cheeked|smallrekindled-cheeked|longrekindled-cheeked|shortrekindled-cheeked"
    r"|squarerekindled-cheeked|roundrekindled-cheeked|pointedrekindled-cheeked|strongrekindled-cheeked"
    r"|weakrekindled-cheeked|firmrekindled-cheeked|broadrekindled-cheeked|narrowrekindled-cheeked"
    r"|heavyrekindled-cheeked|lightrekindled-cheeked|thickrekindled-cheeked|thinrekindled-cheeked"
    r"|widerekindled-cheeked|juttingrekindled-cheeked|recedingrekindled-cheeked|prominentrekindled-cheeked"
    r"|lanternrekindled-cheeked|ironrekindled-cheeked|steelrekindled-cheeked|slackrekindled-cheeked"
    r"|bigresuscitated-cheeked|smallresuscitated-cheeked|longresuscitated-cheeked|shortresuscitated-cheeked"
    r"|squareresuscitated-cheeked|roundresuscitated-cheeked|pointedresuscitated-cheeked|strongresuscitated-cheeked"
    r"|weakresuscitated-cheeked|firmresuscitated-cheeked|broadresuscitated-cheeked|narrowresuscitated-cheeked"
    r"|heavyresuscitated-cheeked|lightresuscitated-cheeked|thickresuscitated-cheeked|thinresuscitated-cheeked"
    r"|wideresuscitated-cheeked|juttingresuscitated-cheeked|recedingresuscitated-cheeked|prominentresuscitated-cheeked"
    r"|lanternresuscitated-cheeked|ironresuscitated-cheeked|steelresuscitated-cheeked|slackresuscitated-cheeked"
    r"|bigrevivified-cheeked|smallrevivified-cheeked|longrevivified-cheeked|shortrevivified-cheeked"
    r"|squarerevivified-cheeked|roundrevivified-cheeked|pointedrevivified-cheeked|strongrevivified-cheeked"
    r"|weakrevivified-cheeked|firmrevivified-cheeked|broadrevivified-cheeked|narrowrevivified-cheeked"
    r"|heavyrevivified-cheeked|lightrevivified-cheeked|thickrevivified-cheeked|thinrevivified-cheeked"
    r"|widerevivified-cheeked|juttingrevivified-cheeked|recedingrevivified-cheeked|prominentrevivified-cheeked"
    r"|lanternrevivified-cheeked|ironrevivified-cheeked|steelrevivified-cheeked|slackrevivified-cheeked"
    r"|bigreinvigorated-cheeked|smallreinvigorated-cheeked|longreinvigorated-cheeked|shortreinvigorated-cheeked"
    r"|squarereinvigorated-cheeked|roundreinvigorated-cheeked|pointedreinvigorated-cheeked|strongreinvigorated-cheeked"
    r"|weakreinvigorated-cheeked|firmreinvigorated-cheeked|broadreinvigorated-cheeked|narrowreinvigorated-cheeked"
    r"|heavyreinvigorated-cheeked|lightreinvigorated-cheeked|thickreinvigorated-cheeked|thinreinvigorated-cheeked"
    r"|widereinvigorated-cheeked|juttingreinvigorated-cheeked|recedingreinvigorated-cheeked|prominentreinvigorated-cheeked"
    r"|lanternreinvigorated-cheeked|ironreinvigorated-cheeked|steelreinvigorated-cheeked|slackreinvigorated-cheeked"
    r"|bigreenergized-cheeked|smallreenergized-cheeked|longreenergized-cheeked|shortreenergized-cheeked"
    r"|squarereenergized-cheeked|roundreenergized-cheeked|pointedreenergized-cheeked|strongreenergized-cheeked"
    r"|weakreenergized-cheeked|firmreenergized-cheeked|broadreenergized-cheeked|narrowreenergized-cheeked"
    r"|heavyreenergized-cheeked|lightreenergized-cheeked|thickreenergized-cheeked|thinreenergized-cheeked"
    r"|widereenergized-cheeked|juttingreenergized-cheeked|recedingreenergized-cheeked|prominentreenergized-cheeked"
    r"|lanternreenergized-cheeked|ironreenergized-cheeked|steelreenergized-cheeked|slackreenergized-cheeked"
    r"|bigrecharged-cheeked|smallrecharged-cheeked|longrecharged-cheeked|shortrecharged-cheeked"
    r"|squarerecharged-cheeked|roundrecharged-cheeked|pointedrecharged-cheeked|strongrecharged-cheeked"
    r"|weakrecharged-cheeked|firmrecharged-cheeked|broadrecharged-cheeked|narrowrecharged-cheeked"
    r"|heavyrecharged-cheeked|lightrecharged-cheeked|thickrecharged-cheeked|thinrecharged-cheeked"
    r"|widerecharged-cheeked|juttingrecharged-cheeked|recedingrecharged-cheeked|prominentrecharged-cheeked"
    r"|lanternrecharged-cheeked|ironrecharged-cheeked|steelrecharged-cheeked|slackrecharged-cheeked"
    r"|bigreinspired-cheeked|smallreinspired-cheeked|longreinspired-cheeked|shortreinspired-cheeked"
    r"|squarereinspired-cheeked|roundreinspired-cheeked|pointedreinspired-cheeked|strongreinspired-cheeked"
    r"|weakreinspired-cheeked|firmreinspired-cheeked|broadreinspired-cheeked|narrowreinspired-cheeked"
    r"|heavyreinspired-cheeked|lightreinspired-cheeked|thickreinspired-cheeked|thinreinspired-cheeked"
    r"|widereinspired-cheeked|juttingreinspired-cheeked|recedingreinspired-cheeked|prominentreinspired-cheeked"
    r"|lanternreinspired-cheeked|ironreinspired-cheeked|steelreinspired-cheeked|slackreinspired-cheeked"
    r"|bigreplenished-cheeked|smallreplenished-cheeked|longreplenished-cheeked|shortreplenished-cheeked"
    r"|squarereplenished-cheeked|roundreplenished-cheeked|pointedreplenished-cheeked|strongreplenished-cheeked"
    r"|weakreplenished-cheeked|firmreplenished-cheeked|broadreplenished-cheeked|narrowreplenished-cheeked"
    r"|heavyreplenished-cheeked|lightreplenished-cheeked|thickreplenished-cheeked|thinreplenished-cheeked"
    r"|widereplenished-cheeked|juttingreplenished-cheeked|recedingreplenished-cheeked|prominentreplenished-cheeked"
    r"|lanternreplenished-cheeked|ironreplenished-cheeked|steelreplenished-cheeked|slackreplenished-cheeked"
    r"|bigrefueled-cheeked|smallrefueled-cheeked|longrefueled-cheeked|shortrefueled-cheeked"
    r"|squarerefueled-cheeked|roundrefueled-cheeked|pointedrefueled-cheeked|strongrefueled-cheeked"
    r"|weakrefueled-cheeked|firmrefueled-cheeked|broadrefueled-cheeked|narrowrefueled-cheeked"
    r"|heavyrefueled-cheeked|lightrefueled-cheeked|thickrefueled-cheeked|thinrefueled-cheeked"
    r"|widerefueled-cheeked|juttingrefueled-cheeked|recedingrefueled-cheeked|prominentrefueled-cheeked"
    r"|lanternrefueled-cheeked|ironrefueled-cheeked|steelrefueled-cheeked|slackrefueled-cheeked"
    r"|bigrevamped-cheeked|smallrevamped-cheeked|longrevamped-cheeked|shortrevamped-cheeked"
    r"|squarerevamped-cheeked|roundrevamped-cheeked|pointedrevamped-cheeked|strongrevamped-cheeked"
    r"|weakrevamped-cheeked|firmrevamped-cheeked|broadrevamped-cheeked|narrowrevamped-cheeked"
    r"|heavyrevamped-cheeked|lightrevamped-cheeked|thickrevamped-cheeked|thinrevamped-cheeked"
    r"|widerevamped-cheeked|juttingrevamped-cheeked|recedingrevamped-cheeked|prominentrevamped-cheeked"
    r"|lanternrevamped-cheeked|ironrevamped-cheeked|steelrevamped-cheeked|slackrevamped-cheeked"
    r"|bigrefurbished-cheeked|smallrefurbished-cheeked|longrefurbished-cheeked|shortrefurbished-cheeked"
    r"|squarerefurbished-cheeked|roundrefurbished-cheeked|pointedrefurbished-cheeked|strongrefurbished-cheeked"
    r"|weakrefurbished-cheeked|firmrefurbished-cheeked|broadrefurbished-cheeked|narrowrefurbished-cheeked"
    r"|heavyrefurbished-cheeked|lightrefurbished-cheeked|thickrefurbished-cheeked|thinrefurbished-cheeked"
    r"|widerefurbished-cheeked|juttingrefurbished-cheeked|recedingrefurbished-cheeked|prominentrefurbished-cheeked"
    r"|lanternrefurbished-cheeked|ironrefurbished-cheeked|steelrefurbished-cheeked|slackrefurbished-cheeked"
    r"|bigrenovated-cheeked|smallrenovated-cheeked|longrenovated-cheeked|shortrenovated-cheeked"
    r"|squarerenovated-cheeked|roundrenovated-cheeked|pointedrenovated-cheeked|strongrenovated-cheeked"
    r"|weakrenovated-cheeked|firmrenovated-cheeked|broadrenovated-cheeked|narrowrenovated-cheeked"
    r"|heavyrenovated-cheeked|lightrenovated-cheeked|thickrenovated-cheeked|thinrenovated-cheeked"
    r"|widerenovated-cheeked|juttingrenovated-cheeked|recedingrenovated-cheeked|prominentrenovated-cheeked"
    r"|lanternrenovated-cheeked|ironrenovated-cheeked|steelrenovated-cheeked|slackrenovated-cheeked"
    r"|bigremodeled-cheeked|smallremodeled-cheeked|longremodeled-cheeked|shortremodeled-cheeked"
    r"|squareremodeled-cheeked|roundremodeled-cheeked|pointedremodeled-cheeked|strongremodeled-cheeked"
    r"|weakremodeled-cheeked|firmremodeled-cheeked|broadremodeled-cheeked|narrowremodeled-cheeked"
    r"|heavyremodeled-cheeked|lightremodeled-cheeked|thickremodeled-cheeked|thinremodeled-cheeked"
    r"|wideremodeled-cheeked|juttingremodeled-cheeked|recedingremodeled-cheeked|prominentremodeled-cheeked"
    r"|lanternremodeled-cheeked|ironremodeled-cheeked|steelremodeled-cheeked|slackremodeled-cheeked"
    r"|bigrebuilt-cheeked|smallrebuilt-cheeked|longrebuilt-cheeked|shortrebuilt-cheeked"
    r"|squarerebuilt-cheeked|roundrebuilt-cheeked|pointedrebuilt-cheeked|strongrebuilt-cheeked"
    r"|weakrebuilt-cheeked|firmrebuilt-cheeked|broadrebuilt-cheeked|narrowrebuilt-cheeked"
    r"|heavyrebuilt-cheeked|lightrebuilt-cheeked|thickrebuilt-cheeked|thinrebuilt-cheeked"
    r"|widerebuilt-cheeked|juttingrebuilt-cheeked|recedingrebuilt-cheeked|prominentrebuilt-cheeked"
    r"|lanternrebuilt-cheeked|ironrebuilt-cheeked|steelrebuilt-cheeked|slackrebuilt-cheeked"
    r"|bigoverhauled-cheeked|smalloverhauled-cheeked|longoverhauled-cheeked|shortoverhauled-cheeked"
    r"|squareoverhauled-cheeked|roundoverhauled-cheeked|pointedoverhauled-cheeked|strongoverhauled-cheeked"
    r"|weakoverhauled-cheeked|firmoverhauled-cheeked|broadoverhauled-cheeked|narrowoverhauled-cheeked"
    r"|heavyoverhauled-cheeked|lightoverhauled-cheeked|thickoverhauled-cheeked|thinoverhauled-cheeked"
    r"|wideoverhauled-cheeked|juttingoverhauled-cheeked|recedingoverhauled-cheeked|prominentoverhauled-cheeked"
    r"|lanternoverhauled-cheeked|ironoverhauled-cheeked|steeloverhauled-cheeked|slackoverhauled-cheeked"
    r"|bigrepaired-cheeked|smallrepaired-cheeked|longrepaired-cheeked|shortrepaired-cheeked"
    r"|squarerepaired-cheeked|roundrepaired-cheeked|pointedrepaired-cheeked|strongrepaired-cheeked"
    r"|weakrepaired-cheeked|firmrepaired-cheeked|broadrepaired-cheeked|narrowrepaired-cheeked"
    r"|heavyrepaired-cheeked|lightrepaired-cheeked|thickrepaired-cheeked|thinrepaired-cheeked"
    r"|widerepaired-cheeked|juttingrepaired-cheeked|recedingrepaired-cheeked|prominentrepaired-cheeked"
    r"|lanternrepaired-cheeked|ironrepaired-cheeked|steelrepaired-cheeked|slackrepaired-cheeked"
    r"|bigfixed-cheeked|smallfixed-cheeked|longfixed-cheeked|shortfixed-cheeked"
    r"|squarefixed-cheeked|roundfixed-cheeked|pointedfixed-cheeked|strongfixed-cheeked"
    r"|weakfixed-cheeked|firmfixed-cheeked|broadfixed-cheeked|narrowfixed-cheeked"
    r"|heavyfixed-cheeked|lightfixed-cheeked|thickfixed-cheeked|thinfixed-cheeked"
    r"|widefixed-cheeked|juttingfixed-cheeked|recedingfixed-cheeked|prominentfixed-cheeked"
    r"|lanternfixed-cheeked|ironfixed-cheeked|steelfixed-cheeked|slackfixed-cheeked"
    r"|bigmended-cheeked|smallmended-cheeked|longmended-cheeked|shortmended-cheeked"
    r"|squaremended-cheeked|roundmended-cheeked|pointedmended-cheeked|strongmended-cheeked"
    r"|weakmended-cheeked|firmmended-cheeked|broadmended-cheeked|narrowmended-cheeked"
    r"|heavymended-cheeked|lightmended-cheeked|thickmended-cheeked|thinmended-cheeked"
    r"|widemended-cheeked|juttingmended-cheeked|recedingmended-cheeked|prominentmended-cheeked"
    r"|lanternmended-cheeked|ironmended-cheeked|steelmended-cheeked|slackmended-cheeked"
    r"|bigpatched-cheeked|smallpatched-cheeked|longpatched-cheeked|shortpatched-cheeked"
    r"|squarepatched-cheeked|roundpatched-cheeked|pointedpatched-cheeked|strongpatched-cheeked"
    r"|weakpatched-cheeked|firmpatched-cheeked|broadpatched-cheeked|narrowpatched-cheeked"
    r"|heavypatched-cheeked|lightpatched-cheeked|thickpatched-cheeked|thinpatched-cheeked"
    r"|widepatched-cheeked|juttingpatched-cheeked|recedingpatched-cheeked|prominentpatched-cheeked"
    r"|lanternpatched-cheeked|ironpatched-cheeked|steelpatched-cheeked|slackpatched-cheeked"
    r"|bighealed-cheeked|smallhealed-cheeked|longhealed-cheeked|shorthealed-cheeked"
    r"|squarehealed-cheeked|roundhealed-cheeked|pointedhealed-cheeked|stronghealed-cheeked"
    r"|weakhealed-cheeked|firmhealed-cheeked|broadhealed-cheeked|narrowhealed-cheeked"
    r"|heavyhealed-cheeked|lighthealed-cheeked|thickhealed-cheeked|thinhealed-cheeked"
    r"|widehealed-cheeked|juttinghealed-cheeked|recedinghealed-cheeked|prominenthealed-cheeked"
    r"|lanternhealed-cheeked|ironhealed-cheeked|steelhealed-cheeked|slackhealed-cheeked"
    r"|bigcured-cheeked|smallcured-cheeked|longcured-cheeked|shortcured-cheeked"
    r"|squarecured-cheeked|roundcured-cheeked|pointedcured-cheeked|strongcured-cheeked"
    r"|weakcured-cheeked|firmcured-cheeked|broadcured-cheeked|narrowcured-cheeked"
    r"|heavycured-cheeked|lightcured-cheeked|thickcured-cheeked|thincured-cheeked"
    r"|widecured-cheeked|juttingcured-cheeked|recedingcured-cheeked|prominentcured-cheeked"
    r"|lanterncured-cheeked|ironcured-cheeked|steelcured-cheeked|slackcured-cheeked"
    r"|bigrecovered-cheeked|smallrecovered-cheeked|longrecovered-cheeked|shortrecovered-cheeked"
    r"|squarerecovered-cheeked|roundrecovered-cheeked|pointedrecovered-cheeked|strongrecovered-cheeked"
    r"|weakrecovered-cheeked|firmrecovered-cheeked|broadrecovered-cheeked|narrowrecovered-cheeked"
    r"|heavyrecovered-cheeked|lightrecovered-cheeked|thickrecovered-cheeked|thinrecovered-cheeked"
    r"|widerecovered-cheeked|juttingrecovered-cheeked|recedingrecovered-cheeked|prominentrecovered-cheeked"
    r"|lanternrecovered-cheeked|ironrecovered-cheeked|steelrecovered-cheeked|slackrecovered-cheeked"
    r"|bigremedied-cheeked|smallremedied-cheeked|longremedied-cheeked|shortremedied-cheeked"
    r"|squareremedied-cheeked|roundremedied-cheeked|pointedremedied-cheeked|strongremedied-cheeked"
    r"|weakremedied-cheeked|firmremedied-cheeked|broadremedied-cheeked|narrowremedied-cheeked"
    r"|heavyremedied-cheeked|lightremedied-cheeked|thickremedied-cheeked|thinremedied-cheeked"
    r"|wideremedied-cheeked|juttingremedied-cheeked|recedingremedied-cheeked|prominentremedied-cheeked"
    r"|lanternremedied-cheeked|ironremedied-cheeked|steelremedied-cheeked|slackremedied-cheeked"
    r"|bigsoothed-cheeked|smallsoothed-cheeked|longsoothed-cheeked|shortsoothed-cheeked"
    r"|squaresoothed-cheeked|roundsoothed-cheeked|pointedsoothed-cheeked|strongsoothed-cheeked"
    r"|weaksoothed-cheeked|firmsoothed-cheeked|broadsoothed-cheeked|narrowsoothed-cheeked"
    r"|heavysoothed-cheeked|lightsoothed-cheeked|thicksoothed-cheeked|thinsoothed-cheeked"
    r"|widesoothed-cheeked|juttingsoothed-cheeked|recedingsoothed-cheeked|prominentsoothed-cheeked"
    r"|lanternsoothed-cheeked|ironsoothed-cheeked|steelsoothed-cheeked|slacksoothed-cheeked"
    r"|bigcomforted-cheeked|smallcomforted-cheeked|longcomforted-cheeked|shortcomforted-cheeked"
    r"|squarecomforted-cheeked|roundcomforted-cheeked|pointedcomforted-cheeked|strongcomforted-cheeked"
    r"|weakcomforted-cheeked|firmcomforted-cheeked|broadcomforted-cheeked|narrowcomforted-cheeked"
    r"|heavycomforted-cheeked|lightcomforted-cheeked|thickcomforted-cheeked|thincomforted-cheeked"
    r"|widecomforted-cheeked|juttingcomforted-cheeked|recedingcomforted-cheeked|prominentcomforted-cheeked"
    r"|lanterncomforted-cheeked|ironcomforted-cheeked|steelcomforted-cheeked|slackcomforted-cheeked"
    r"|bigcalmed-cheeked|smallcalmed-cheeked|longcalmed-cheeked|shortcalmed-cheeked"
    r"|squarecalmed-cheeked|roundcalmed-cheeked|pointedcalmed-cheeked|strongcalmed-cheeked"
    r"|weakcalmed-cheeked|firmcalmed-cheeked|broadcalmed-cheeked|narrowcalmed-cheeked"
    r"|heavycalmed-cheeked|lightcalmed-cheeked|thickcalmed-cheeked|thincalmed-cheeked"
    r"|widecalmed-cheeked|juttingcalmed-cheeked|recedingcalmed-cheeked|prominentcalmed-cheeked"
    r"|lanterncalmed-cheeked|ironcalmed-cheeked|steelcalmed-cheeked|slackcalmed-cheeked"
    r"|bigeased-cheeked|smalleased-cheeked|longeased-cheeked|shorteased-cheeked"
    r"|squareeased-cheeked|roundeased-cheeked|pointedeased-cheeked|strongeased-cheeked"
    r"|weakeased-cheeked|firmeased-cheeked|broadeased-cheeked|narroweased-cheeked"
    r"|heavyeased-cheeked|lighteased-cheeked|thickeased-cheeked|thineased-cheeked"
    r"|wideeased-cheeked|juttingeased-cheeked|recedingeased-cheeked|prominenteased-cheeked"
    r"|lanterneased-cheeked|ironeased-cheeked|steeleased-cheeked|slackeased-cheeked"
    r"|bigrelieved-cheeked|smallrelieved-cheeked|longrelieved-cheeked|shortrelieved-cheeked"
    r"|squarerelieved-cheeked|roundrelieved-cheeked|pointedrelieved-cheeked|strongrelieved-cheeked"
    r"|weakrelieved-cheeked|firmrelieved-cheeked|broadrelieved-cheeked|narrowrelieved-cheeked"
    r"|heavyrelieved-cheeked|lightrelieved-cheeked|thickrelieved-cheeked|thinrelieved-cheeked"
    r"|widerelieved-cheeked|juttingrelieved-cheeked|recedingrelieved-cheeked|prominentrelieved-cheeked"
    r"|lanternrelieved-cheeked|ironrelieved-cheeked|steelrelieved-cheeked|slackrelieved-cheeked"
    r"|bigrelaxed-cheeked|smallrelaxed-cheeked|longrelaxed-cheeked|shortrelaxed-cheeked"
    r"|squarerelaxed-cheeked|roundrelaxed-cheeked|pointedrelaxed-cheeked|strongrelaxed-cheeked"
    r"|weakrelaxed-cheeked|firmrelaxed-cheeked|broadrelaxed-cheeked|narrowrelaxed-cheeked"
    r"|heavyrelaxed-cheeked|lightrelaxed-cheeked|thickrelaxed-cheeked|thinrelaxed-cheeked"
    r"|widerelaxed-cheeked|juttingrelaxed-cheeked|recedingrelaxed-cheeked|prominentrelaxed-cheeked"
    r"|lanternrelaxed-cheeked|ironrelaxed-cheeked|steelrelaxed-cheeked|slackrelaxed-cheeked"
    r"|bigsettled-cheeked|smallsettled-cheeked|longsettled-cheeked|shortsettled-cheeked"
    r"|squaresettled-cheeked|roundsettled-cheeked|pointedsettled-cheeked|strongsettled-cheeked"
    r"|weaksettled-cheeked|firmsettled-cheeked|broadsettled-cheeked|narrowsettled-cheeked"
    r"|heavysettled-cheeked|lightsettled-cheeked|thicksettled-cheeked|thinsettled-cheeked"
    r"|widesettled-cheeked|juttingsettled-cheeked|recedingsettled-cheeked|prominentsettled-cheeked"
    r"|lanternsettled-cheeked|ironsettled-cheeked|steelsettled-cheeked|slacksettled-cheeked"
    r"|bigrested-cheeked|smallrested-cheeked|longrested-cheeked|shortrested-cheeked"
    r"|squarerested-cheeked|roundrested-cheeked|pointedrested-cheeked|strongrested-cheeked"
    r"|weakrested-cheeked|firmrested-cheeked|broadrested-cheeked|narrowrested-cheeked"
    r"|heavyrested-cheeked|lightrested-cheeked|thickrested-cheeked|thinrested-cheeked"
    r"|widerested-cheeked|juttingrested-cheeked|recedingrested-cheeked|prominentrested-cheeked"
    r"|lanternrested-cheeked|ironrested-cheeked|steelrested-cheeked|slackrested-cheeked"
    r"|bigcomposed-cheeked|smallcomposed-cheeked|longcomposed-cheeked|shortcomposed-cheeked"
    r"|squarecomposed-cheeked|roundcomposed-cheeked|pointedcomposed-cheeked|strongcomposed-cheeked"
    r"|weakcomposed-cheeked|firmcomposed-cheeked|broadcomposed-cheeked|narrowcomposed-cheeked"
    r"|heavycomposed-cheeked|lightcomposed-cheeked|thickcomposed-cheeked|thincomposed-cheeked"
    r"|widecomposed-cheeked|juttingcomposed-cheeked|recedingcomposed-cheeked|prominentcomposed-cheeked"
    r"|lanterncomposed-cheeked|ironcomposed-cheeked|steelcomposed-cheeked|slackcomposed-cheeked"
    r"|bigcollected-cheeked|smallcollected-cheeked|longcollected-cheeked|shortcollected-cheeked"
    r"|squarecollected-cheeked|roundcollected-cheeked|pointedcollected-cheeked|strongcollected-cheeked"
    r"|weakcollected-cheeked|firmcollected-cheeked|broadcollected-cheeked|narrowcollected-cheeked"
    r"|heavycollected-cheeked|lightcollected-cheeked|thickcollected-cheeked|thincollected-cheeked"
    r"|widecollected-cheeked|juttingcollected-cheeked|recedingcollected-cheeked|prominentcollected-cheeked"
    r"|lanterncollected-cheeked|ironcollected-cheeked|steelcollected-cheeked|slackcollected-cheeked"
    r"|bigpoised-cheeked|smallpoised-cheeked|longpoised-cheeked|shortpoised-cheeked"
    r"|squarepoised-cheeked|roundpoised-cheeked|pointedpoised-cheeked|strongpoised-cheeked"
    r"|weakpoised-cheeked|firmpoised-cheeked|broadpoised-cheeked|narrowpoised-cheeked"
    r"|heavypoised-cheeked|lightpoised-cheeked|thickpoised-cheeked|thinpoised-cheeked"
    r"|widepoised-cheeked|juttingpoised-cheeked|recedingpoised-cheeked|prominentpoised-cheeked"
    r"|lanternpoised-cheeked|ironpoised-cheeked|steelpoised-cheeked|slackpoised-cheeked"
    r"|bigserene-cheeked|smallserene-cheeked|longserene-cheeked|shortserene-cheeked"
    r"|squareserene-cheeked|roundserene-cheeked|pointedserene-cheeked|strongserene-cheeked"
    r"|weakserene-cheeked|firmserene-cheeked|broadserene-cheeked|narrowserene-cheeked"
    r"|heavyserene-cheeked|lightserene-cheeked|thickserene-cheeked|thinserene-cheeked"
    r"|wideserene-cheeked|juttingserene-cheeked|recedingserene-cheeked|prominentserene-cheeked"
    r"|lanternserene-cheeked|ironserene-cheeked|steelserene-cheeked|slackserene-cheeked"
    r"|bigcalm-cheeked|smallcalm-cheeked|longcalm-cheeked|shortcalm-cheeked"
    r"|squarecalm-cheeked|roundcalm-cheeked|pointedcalm-cheeked|strongcalm-cheeked"
    r"|weakcalm-cheeked|firmcalm-cheeked|broadcalm-cheeked|narrowcalm-cheeked"
    r"|heavycalm-cheeked|lightcalm-cheeked|thickcalm-cheeked|thincalm-cheeked"
    r"|widecalm-cheeked|juttingcalm-cheeked|recedingcalm-cheeked|prominentcalm-cheeked"
    r"|lanterncalm-cheeked|ironcalm-cheeked|steelcalm-cheeked|slackcalm-cheeked"
    r"|bigtranquil-cheeked|smalltranquil-cheeked|longtranquil-cheeked|shorttranquil-cheeked"
    r"|squaretranquil-cheeked|roundtranquil-cheeked|pointedtranquil-cheeked|strongtranquil-cheeked"
    r"|weaktranquil-cheeked|firmtranquil-cheeked|broadtranquil-cheeked|narrowtranquil-cheeked"
    r"|heavytranquil-cheeked|lighttranquil-cheeked|thicktranquil-cheeked|thintranquil-cheeked"
    r"|widetranquil-cheeked|juttingtranquil-cheeked|recedingtranquil-cheeked|prominenttranquil-cheeked"
    r"|lanterntranquil-cheeked|irontranquil-cheeked|steeltranquil-cheeked|slacktranquil-cheeked"
    r"|bigplacid-cheeked|smallplacid-cheeked|longplacid-cheeked|shortplacid-cheeked"
    r"|squareplacid-cheeked|roundplacid-cheeked|pointedplacid-cheeked|strongplacid-cheeked"
    r"|weakplacid-cheeked|firmplacid-cheeked|broadplacid-cheeked|narrowplacid-cheeked"
    r"|heavyplacid-cheeked|lightplacid-cheeked|thickplacid-cheeked|thinplacid-cheeked"
    r"|wideplacid-cheeked|juttingplacid-cheeked|recedingplacid-cheeked|prominentplacid-cheeked"
    r"|lanternplacid-cheeked|ironplacid-cheeked|steelplacid-cheeked|slackplacid-cheeked"
    r"|biguntroubled-cheeked|smalluntroubled-cheeked|longuntroubled-cheeked|shortuntroubled-cheeked"
    r"|squareuntroubled-cheeked|rounduntroubled-cheeked|pointeduntroubled-cheeked|stronguntroubled-cheeked"
    r"|weakuntroubled-cheeked|firmuntroubled-cheeked|broaduntroubled-cheeked|narrowuntroubled-cheeked"
    r"|heavyuntroubled-cheeked|lightuntroubled-cheeked|thickuntroubled-cheeked|thinuntroubled-cheeked"
    r"|wideuntroubled-cheeked|juttinguntroubled-cheeked|recedinguntroubled-cheeked|prominentuntroubled-cheeked"
        r"|lanternuntroubled-cheeked|ironuntroubled-cheeked|steeluntroubled-cheeked|slackuntroubled-cheeked"
    r"|bigpeaceful-cheeked|smallpeaceful-cheeked|longpeaceful-cheeked|shortpeaceful-cheeked"
    r"|squarepeaceful-cheeked|roundpeaceful-cheeked|pointedpeaceful-cheeked|strongpeaceful-cheeked"
    r"|weakpeaceful-cheeked|firmpeaceful-cheeked|broadpeaceful-cheeked|narrowpeaceful-cheeked"
    r"|heavypeaceful-cheeked|lightpeaceful-cheeked|thickpeaceful-cheeked|thinpeaceful-cheeked"
    r"|widepeaceful-cheeked|juttingpeaceful-cheeked|recedingpeaceful-cheeked|prominentpeaceful-cheeked"
    r"|lanternpeaceful-cheeked|ironpeaceful-cheeked|steelpeaceful-cheeked|slackpeaceful-cheeked"
    r"|bigrestful-cheeked|smallrestful-cheeked|longrestful-cheeked|shortrestful-cheeked"
    r"|squarerestful-cheeked|roundrestful-cheeked|pointedrestful-cheeked|strongrestful-cheeked"
    r"|weakrestful-cheeked|firmrestful-cheeked|broadrestful-cheeked|narrowrestful-cheeked"
    r"|heavyrestful-cheeked|lightrestful-cheeked|thickrestful-cheeked|thinrestful-cheeked"
    r"|widerestful-cheeked|juttingrestful-cheeked|recedingrestful-cheeked|prominentrestful-cheeked"
    r"|lanternrestful-cheeked|ironrestful-cheeked|steelrestful-cheeked|slackrestful-cheeked"
    r"|bigquiet-cheeked|smallquiet-cheeked|longquiet-cheeked|shortquiet-cheeked"
    r"|squarequiet-cheeked|roundquiet-cheeked|pointedquiet-cheeked|strongquiet-cheeked"
    r"|weakquiet-cheeked|firmquiet-cheeked|broadquiet-cheeked|narrowquiet-cheeked"
    r"|heavyquiet-cheeked|lightquiet-cheeked|thickquiet-cheeked|thinquiet-cheeked"
    r"|widequiet-cheeked|juttingquiet-cheeked|recedingquiet-cheeked|prominentquiet-cheeked"
    r"|lanternquiet-cheeked|ironquiet-cheeked|steelquiet-cheeked|slackquiet-cheeked"
    r"|bigstill-cheeked|smallstill-cheeked|longstill-cheeked|shortstill-cheeked"
    r"|squarestill-cheeked|roundstill-cheeked|pointedstill-cheeked|strongstill-cheeked"
    r"|weakstill-cheeked|firmstill-cheeked|broadstill-cheeked|narrowstill-cheeked"
    r"|heavystill-cheeked|lightstill-cheeked|thickstill-cheeked|thinstill-cheeked"
    r"|widestill-cheeked|juttingstill-cheeked|recedingstill-cheeked|prominentstill-cheeked"
    r"|lanternstill-cheeked|ironstill-cheeked|steelstill-cheeked|slackstill-cheeked"
    r"|bighushed-cheeked|smallhushed-cheeked|longhushed-cheeked|shorthushed-cheeked"
    r"|squarehushed-cheeked|roundhushed-cheeked|pointedhushed-cheeked|stronghushed-cheeked"
    r"|weakhushed-cheeked|firmhushed-cheeked|broadhushed-cheeked|narrowhushed-cheeked"
    r"|heavyhushed-cheeked|lighthushed-cheeked|thickhushed-cheeked|thinhushed-cheeked"
    r"|widehushed-cheeked|juttinghushed-cheeked|recedinghushed-cheeked|prominenthushed-cheeked"
    r"|lanternhushed-cheeked|ironhushed-cheeked|steelhushed-cheeked|slackhushed-cheeked"
    r"|bigsilent-cheeked|smallsilent-cheeked|longsilent-cheeked|shortsilent-cheeked"
    r"|squaresilent-cheeked|roundsilent-cheeked|pointedsilent-cheeked|strongsilent-cheeked"
    r"|weaksilent-cheeked|firmsilent-cheeked|broadsilent-cheeked|narrowsilent-cheeked"
    r"|heavysilent-cheeked|lightsilent-cheeked|thicksilent-cheeked|thinsilent-cheeked"
    r"|widesilent-cheeked|juttingsilent-cheeked|recedingsilent-cheeked|prominentsilent-cheeked"
    r"|lanternsilent-cheeked|ironsilent-cheeked|steelsilent-cheeked|slacksilent-cheeked"
    r"|bigmuted-cheeked|smallmuted-cheeked|longmuted-cheeked|shortmuted-cheeked"
    r"|squaremuted-cheeked|roundmuted-cheeked|pointedmuted-cheeked|strongmuted-cheeked"
    r"|weakmuted-cheeked|firmmuted-cheeked|broadmuted-cheeked|narrowmuted-cheeked"
    r"|heavymuted-cheeked|lightmuted-cheeked|thickmuted-cheeked|thinmuted-cheeked"
    r"|widemuted-cheeked|juttingmuted-cheeked|recedingmuted-cheeked|prominentmuted-cheeked"
    r"|lanternmuted-cheeked|ironmuted-cheeked|steelmuted-cheeked|slackmuted-cheeked"
    r"|bignoiseless-cheeked|smallnoiseless-cheeked|longnoiseless-cheeked|shortnoiseless-cheeked"
    r"|squarenoiseless-cheeked|roundnoiseless-cheeked|pointednoiseless-cheeked|strongnoiseless-cheeked"
    r"|weaknoiseless-cheeked|firmnoiseless-cheeked|broadnoiseless-cheeked|narrownoiseless-cheeked"
    r"|heavynoiseless-cheeked|lightnoiseless-cheeked|thicknoiseless-cheeked|thinnoiseless-cheeked"
    r"|widenoiseless-cheeked|juttingnoiseless-cheeked|recedingnoiseless-cheeked|prominentnoiseless-cheeked"
    r"|lanternnoiseless-cheeked|ironnoiseless-cheeked|steelnoiseless-cheeked|slacknoiseless-cheeked"
    r"|bigsoundless-cheeked|smallsoundless-cheeked|longsoundless-cheeked|shortsoundless-cheeked"
    r"|squaresoundless-cheeked|roundsoundless-cheeked|pointedsoundless-cheeked|strongsoundless-cheeked"
    r"|weaksoundless-cheeked|firmsoundless-cheeked|broadsoundless-cheeked|narrowsoundless-cheeked"
    r"|heavysoundless-cheeked|lightsoundless-cheeked|thicksoundless-cheeked|thinsoundless-cheeked"
    r"|widesoundless-cheeked|juttingsoundless-cheeked|recedingsoundless-cheeked|prominentsoundless-cheeked"
    r"|lanternsoundless-cheeked|ironsoundless-cheeked|steelsoundless-cheeked|slacksoundless-cheeked"
    r"|biginaudible-cheeked|smallinaudible-cheeked|longinaudible-cheeked|shortinaudible-cheeked"
    r"|squareinaudible-cheeked|roundinaudible-cheeked|pointedinaudible-cheeked|stronginaudible-cheeked"
    r"|weakinaudible-cheeked|firminaudible-cheeked|broadinaudible-cheeked|narrowinaudible-cheeked"
    r"|heavyinaudible-cheeked|lightinaudible-cheeked|thickinaudible-cheeked|thininaudible-cheeked"
    r"|wideinaudible-cheeked|juttinginaudible-cheeked|recedinginaudible-cheeked|prominentinaudible-cheeked"
    r"|lanterninaudible-cheeked|ironinaudible-cheeked|steelinaudible-cheeked|slackinaudible-cheeked"
    r"|bigvoiceless-cheeked|smallvoiceless-cheeked|longvoiceless-cheeked|shortvoiceless-cheeked"
    r"|squarevoiceless-cheeked|roundvoiceless-cheeked|pointedvoiceless-cheeked|strongvoiceless-cheeked"
    r"|weakvoiceless-cheeked|firmvoiceless-cheeked|broadvoiceless-cheeked|narrowvoiceless-cheeked"
    r"|heavyvoiceless-cheeked|lightvoiceless-cheeked|thickvoiceless-cheeked|thinvoiceless-cheeked"
    r"|widevoiceless-cheeked|juttingvoiceless-cheeked|recedingvoiceless-cheeked|prominentvoiceless-cheeked"
    r"|lanternvoiceless-cheeked|ironvoiceless-cheeked|steelvoiceless-cheeked|slackvoiceless-cheeked"
    r"|bigwordless-cheeked|smallwordless-cheeked|longwordless-cheeked|shortwordless-cheeked"
    r"|squarewordless-cheeked|roundwordless-cheeked|pointedwordless-cheeked|strongwordless-cheeked"
    r"|weakwordless-cheeked|firmwordless-cheeked|broadwordless-cheeked|narrowwordless-cheeked"
    r"|heavywordless-cheeked|lightwordless-cheeked|thickwordless-cheeked|thinwordless-cheeked"
    r"|widewordless-cheeked|juttingwordless-cheeked|recedingwordless-cheeked|prominentwordless-cheeked"
    r"|lanternwordless-cheeked|ironwordless-cheeked|steelwordless-cheeked|slackwordless-cheeked"
    r"|bigtoneless-cheeked|smalltoneless-cheeked|longtoneless-cheeked|shorttoneless-cheeked"
    r"|squaretoneless-cheeked|roundtoneless-cheeked|pointedtoneless-cheeked|strongtoneless-cheeked"
    r"|weaktoneless-cheeked|firmtoneless-cheeked|broadtoneless-cheeked|narrowtoneless-cheeked"
    r"|heavytoneless-cheeked|lighttoneless-cheeked|thicktoneless-cheeked|thintoneless-cheeked"
    r"|widetoneless-cheeked|juttingtoneless-cheeked|recedingtoneless-cheeked|prominenttoneless-cheeked"
    r"|lanterntoneless-cheeked|irontoneless-cheeked|steeltoneless-cheeked|slacktoneless-cheeked"
    r"|bigspeechless-cheeked|smallspeechless-cheeked|longspeechless-cheeked|shortspeechless-cheeked"
    r"|squarespeechless-cheeked|roundspeechless-cheeked|pointedspeechless-cheeked|strongspeechless-cheeked"
    r"|weakspeechless-cheeked|firmspeechless-cheeked|broadspeechless-cheeked|narrowspeechless-cheeked"
    r"|heavyspeechless-cheeked|lightspeechless-cheeked|thickspeechless-cheeked|thinspeechless-cheeked"
    r"|widespeechless-cheeked|juttingspeechless-cheeked|recedingspeechless-cheeked|prominentspeechless-cheeked"
    r"|lanternspeechless-cheeked|ironspeechless-cheeked|steelspeechless-cheeked|slackspeechless-cheeked"
    r"|bigbreathless-cheeked|smallbreathless-cheeked|longbreathless-cheeked|shortbreathless-cheeked"
    r"|squarebreathless-cheeked|roundbreathless-cheeked|pointedbreathless-cheeked|strongbreathless-cheeked"
    r"|weakbreathless-cheeked|firmbreathless-cheeked|broadbreathless-cheeked|narrowbreathless-cheeked"
    r"|heavybreathless-cheeked|lightbreathless-cheeked|thickbreathless-cheeked|thinbreathless-cheeked"
    r"|widebreathless-cheeked|juttingbreathless-cheeked|recedingbreathless-cheeked|prominentbreathless-cheeked"
    r"|lanternbreathless-cheeked|ironbreathless-cheeked|steelbreathless-cheeked|slackbreathless-cheeked"
    r"|bigsoundfree-cheeked|smallsoundfree-cheeked|longsoundfree-cheeked|shortsoundfree-cheeked"
    r"|squaresoundfree-cheeked|roundsoundfree-cheeked|pointedsoundfree-cheeked|strongsoundfree-cheeked"
    r"|weaksoundfree-cheeked|firmsoundfree-cheeked|broadsoundfree-cheeked|narrowsoundfree-cheeked"
    r"|heavysoundfree-cheeked|lightsoundfree-cheeked|thicksoundfree-cheeked|thinsoundfree-cheeked"
    r"|widesoundfree-cheeked|juttingsoundfree-cheeked|recedingsoundfree-cheeked|prominentsoundfree-cheeked"
    r"|lanternsoundfree-cheeked|ironsoundfree-cheeked|steelsoundfree-cheeked|slacksoundfree-cheeked"
    r"|bigsoundproof-cheeked|smallsoundproof-cheeked|longsoundproof-cheeked|shortsoundproof-cheeked"
    r"|squaresoundproof-cheeked|roundsoundproof-cheeked|pointedsoundproof-cheeked|strongsoundproof-cheeked"
    r"|weaksoundproof-cheeked|firmsoundproof-cheeked|broadsoundproof-cheeked|narrowsoundproof-cheeked"
    r"|heavysoundproof-cheeked|lightsoundproof-cheeked|thicksoundproof-cheeked|thinsoundproof-cheeked"
    r"|widesoundproof-cheeked|juttingsoundproof-cheeked|recedingsoundproof-cheeked|prominentsoundproof-cheeked"
    r"|lanternsoundproof-cheeked|ironsoundproof-cheeked|steelsoundproof-cheeked|slacksoundproof-cheeked"
    r"|bigaudible-cheeked|smallaudible-cheeked|longaudible-cheeked|shortaudible-cheeked"
    r"|squareaudible-cheeked|roundaudible-cheeked|pointedaudible-cheeked|strongaudible-cheeked"
    r"|weakaudible-cheeked|firmaudible-cheeked|broadaudible-cheeked|narrowaudible-cheeked"
    r"|heavyaudible-cheeked|lightaudible-cheeked|thickaudible-cheeked|thinaudible-cheeked"
    r"|wideaudible-cheeked|juttingaudible-cheeked|recedingaudible-cheeked|prominentaudible-cheeked"
    r"|lanternaudible-cheeked|ironaudible-cheeked|steelaudible-cheeked|slackaudible-cheeked"
    r"|bignoisy-cheeked|smallnoisy-cheeked|longnoisy-cheeked|shortnoisy-cheeked"
    r"|squarenoisy-cheeked|roundnoisy-cheeked|pointednoisy-cheeked|strongnoisy-cheeked"
    r"|weaknoisy-cheeked|firmnoisy-cheeked|broadnoisy-cheeked|narrownoisy-cheeked"
    r"|heavynoisy-cheeked|lightnoisy-cheeked|thicknoisy-cheeked|thinnoisy-cheeked"
    r"|widenoisy-cheeked|juttingnoisy-cheeked|recedingnoisy-cheeked|prominentnoisy-cheeked"
    r"|lanternnoisy-cheeked|ironnoisy-cheeked|steelnoisy-cheeked|slacknoisy-cheeked"
    r"|bigdeafening-cheeked|smalldeafening-cheeked|longdeafening-cheeked|shortdeafening-cheeked"
    r"|squaredeafening-cheeked|rounddeafening-cheeked|pointeddeafening-cheeked|strongdeafening-cheeked"
    r"|weakdeafening-cheeked|firmdeafening-cheeked|broaddeafening-cheeked|narrowdeafening-cheeked"
    r"|heavydeafening-cheeked|lightdeafening-cheeked|thickdeafening-cheeked|thindeafening-cheeked"
    r"|widedeafening-cheeked|juttingdeafening-cheeked|recedingdeafening-cheeked|prominentdeafening-cheeked"
    r"|lanterndeafening-cheeked|irondeafening-cheeked|steeldeafening-cheeked|slackdeafening-cheeked"
    r"|bigresonant-cheeked|smallresonant-cheeked|longresonant-cheeked|shortresonant-cheeked"
    r"|squareresonant-cheeked|roundresonant-cheeked|pointedresonant-cheeked|strongresonant-cheeked"
    r"|weakresonant-cheeked|firmresonant-cheeked|broadresonant-cheeked|narrowresonant-cheeked"
    r"|heavyresonant-cheeked|lightresonant-cheeked|thickresonant-cheeked|thinresonant-cheeked"
    r"|wideresonant-cheeked|juttingresonant-cheeked|recedingresonant-cheeked|prominentresonant-cheeked"
    r"|lanternresonant-cheeked|ironresonant-cheeked|steelresonant-cheeked|slackresonant-cheeked"
    r"|bigmuffled-cheeked|smallmuffled-cheeked|longmuffled-cheeked|shortmuffled-cheeked"
    r"|squaremuffled-cheeked|roundmuffled-cheeked|pointedmuffled-cheeked|strongmuffled-cheeked"
    r"|weakmuffled-cheeked|firmmuffled-cheeked|broadmuffled-cheeked|narrowmuffled-cheeked"
    r"|heavymuffled-cheeked|lightmuffled-cheeked|thickmuffled-cheeked|thinmuffled-cheeked"
    r"|widemuffled-cheeked|juttingmuffled-cheeked|recedingmuffled-cheeked|prominentmuffled-cheeked"
    r"|lanternmuffled-cheeked|ironmuffled-cheeked|steelmuffled-cheeked|slackmuffled-cheeked"
    r"|bigshrill-cheeked|smallshrill-cheeked|longshrill-cheeked|shortshrill-cheeked"
    r"|squareshrill-cheeked|roundshrill-cheeked|pointedshrill-cheeked|strongshrill-cheeked"
    r"|weakshrill-cheeked|firmshrill-cheeked|broadshrill-cheeked|narrowshrill-cheeked"
    r"|heavyshrill-cheeked|lightshrill-cheeked|thickshrill-cheeked|thinshrill-cheeked"
    r"|wideshrill-cheeked|juttingshrill-cheeked|recedingshrill-cheeked|prominentshrill-cheeked"
    r"|lanternshrill-cheeked|ironshrill-cheeked|steelshrill-cheeked|slackshrill-cheeked"
    r"|bigpiercing-cheeked|smallpiercing-cheeked|longpiercing-cheeked|shortpiercing-cheeked"
    r"|squarepiercing-cheeked|roundpiercing-cheeked|pointedpiercing-cheeked|strongpiercing-cheeked"
    r"|weakpiercing-cheeked|firmpiercing-cheeked|broadpiercing-cheeked|narrowpiercing-cheeked"
    r"|heavypiercing-cheeked|lightpiercing-cheeked|thickpiercing-cheeked|thinpiercing-cheeked"
    r"|widepiercing-cheeked|juttingpiercing-cheeked|recedingpiercing-cheeked|prominentpiercing-cheeked"
    r"|lanternpiercing-cheeked|ironpiercing-cheeked|steelpiercing-cheeked|slackpiercing-cheeked"
    r"|bigbooming-cheeked|smallbooming-cheeked|longbooming-cheeked|shortbooming-cheeked"
    r"|squarebooming-cheeked|roundbooming-cheeked|pointedbooming-cheeked|strongbooming-cheeked"
    r"|weakbooming-cheeked|firmbooming-cheeked|broadbooming-cheeked|narrowbooming-cheeked"
    r"|heavybooming-cheeked|lightbooming-cheeked|thickbooming-cheeked|thinbooming-cheeked"
    r"|widebooming-cheeked|juttingbooming-cheeked|recedingbooming-cheeked|prominentbooming-cheeked"
    r"|lanternbooming-cheeked|ironbooming-cheeked|steelbooming-cheeked|slackbooming-cheeked"
    r"|bigrumbling-cheeked|smallrumbling-cheeked|longrumbling-cheeked|shortrumbling-cheeked"
    r"|squarerumbling-cheeked|roundrumbling-cheeked|pointedrumbling-cheeked|strongrumbling-cheeked"
    r"|weakrumbling-cheeked|firmrumbling-cheeked|broadrumbling-cheeked|narrowrumbling-cheeked"
    r"|heavyrumbling-cheeked|lightrumbling-cheeked|thickrumbling-cheeked|thinrumbling-cheeked"
    r"|widerumbling-cheeked|juttingrumbling-cheeked|recedingrumbling-cheeked|prominentrumbling-cheeked"
    r"|lanternrumbling-cheeked|ironrumbling-cheeked|steelrumbling-cheeked|slackrumbling-cheeked"
    r"|bigthundering-cheeked|smallthundering-cheeked|longthundering-cheeked|shortthundering-cheeked"
    r"|squarethundering-cheeked|roundthundering-cheeked|pointedthundering-cheeked|strongthundering-cheeked"
    r"|weakthundering-cheeked|firmthundering-cheeked|broadthundering-cheeked|narrowthundering-cheeked"
    r"|heavythundering-cheeked|lightthundering-cheeked|thickthundering-cheeked|thinthundering-cheeked"
    r"|widethundering-cheeked|juttingthundering-cheeked|recedingthundering-cheeked|prominentthundering-cheeked"
    r"|lanternthundering-cheeked|ironthundering-cheeked|steelthundering-cheeked|slackthundering-cheeked"
    r"|bigroaring-cheeked|smallroaring-cheeked|longroaring-cheeked|shortroaring-cheeked"
    r"|squareroaring-cheeked|roundroaring-cheeked|pointedroaring-cheeked|strongroaring-cheeked"
    r"|weakroaring-cheeked|firmroaring-cheeked|broadroaring-cheeked|narrowroaring-cheeked"
    r"|heavyroaring-cheeked|lightroaring-cheeked|thickroaring-cheeked|thinroaring-cheeked"
    r"|wideroaring-cheeked|juttingroaring-cheeked|recedingroaring-cheeked|prominentroaring-cheeked"
    r"|lanternroaring-cheeked|ironroaring-cheeked|steelroaring-cheeked|slackroaring-cheeked"
    r"|bigechoing-cheeked|smallechoing-cheeked|longechoing-cheeked|shortechoing-cheeked"
    r"|squareechoing-cheeked|roundechoing-cheeked|pointedechoing-cheeked|strongechoing-cheeked"
    r"|weakechoing-cheeked|firmechoing-cheeked|broadechoing-cheeked|narrowechoing-cheeked"
    r"|heavyechoing-cheeked|lightechoing-cheeked|thickechoing-cheeked|thinechoing-cheeked"
    r"|wideechoing-cheeked|juttingechoing-cheeked|recedingechoing-cheeked|prominentechoing-cheeked"
    r"|lanternechoing-cheeked|ironechoing-cheeked|steelechoing-cheeked|slackechoing-cheeked"
    r"|bigbellowing-cheeked|smallbellowing-cheeked|longbellowing-cheeked|shortbellowing-cheeked"
    r"|squarebellowing-cheeked|roundbellowing-cheeked|pointedbellowing-cheeked|strongbellowing-cheeked"
    r"|weakbellowing-cheeked|firmbellowing-cheeked|broadbellowing-cheeked|narrowbellowing-cheeked"
    r"|heavybellowing-cheeked|lightbellowing-cheeked|thickbellowing-cheeked|thinbellowing-cheeked"
    r"|widebellowing-cheeked|juttingbellowing-cheeked|recedingbellowing-cheeked|prominentbellowing-cheeked"
    r"|lanternbellowing-cheeked|ironbellowing-cheeked|steelbellowing-cheeked|slackbellowing-cheeked"
    r"|bigscreaming-cheeked|smallscreaming-cheeked|longscreaming-cheeked|shortscreaming-cheeked"
    r"|squarescreaming-cheeked|roundscreaming-cheeked|pointedscreaming-cheeked|strongscreaming-cheeked"
    r"|weakscreaming-cheeked|firmscreaming-cheeked|broadscreaming-cheeked|narrowscreaming-cheeked"
    r"|heavyscreaming-cheeked|lightscreaming-cheeked|thickscreaming-cheeked|thinscreaming-cheeked"
    r"|widescreaming-cheeked|juttingscreaming-cheeked|recedingscreaming-cheeked|prominentscreaming-cheeked"
    r"|lanternscreaming-cheeked|ironscreaming-cheeked|steelscreaming-cheeked|slackscreaming-cheeked"
    r"|bigshrieking-cheeked|smallshrieking-cheeked|longshrieking-cheeked|shortshrieking-cheeked"
    r"|squareshrieking-cheeked|roundshrieking-cheeked|pointedshrieking-cheeked|strongshrieking-cheeked"
    r"|weakshrieking-cheeked|firmshrieking-cheeked|broadshrieking-cheeked|narrowshrieking-cheeked"
    r"|heavyshrieking-cheeked|lightshrieking-cheeked|thickshrieking-cheeked|thinshrieking-cheeked"
    r"|wideshrieking-cheeked|juttingshrieking-cheeked|recedingshrieking-cheeked|prominentshrieking-cheeked"
    r"|lanternshrieking-cheeked|ironshrieking-cheeked|steelshrieking-cheeked|slackshrieking-cheeked"
    r"|bighowling-cheeked|smallhowling-cheeked|longhowling-cheeked|shorthowling-cheeked"
    r"|squarehowling-cheeked|roundhowling-cheeked|pointedhowling-cheeked|stronghowling-cheeked"
    r"|weakhowling-cheeked|firmhowling-cheeked|broadhowling-cheeked|narrowhowling-cheeked"
    r"|heavyhowling-cheeked|lighthowling-cheeked|thickhowling-cheeked|thinhowling-cheeked"
    r"|widehowling-cheeked|juttinghowling-cheeked|recedinghowling-cheeked|prominenthowling-cheeked"
    r"|lanternhowling-cheeked|ironhowling-cheeked|steelhowling-cheeked|slackhowling-cheeked"
    r"|bigwailing-cheeked|smallwailing-cheeked|longwailing-cheeked|shortwailing-cheeked"
    r"|squarewailing-cheeked|roundwailing-cheeked|pointedwailing-cheeked|strongwailing-cheeked"
    r"|weakwailing-cheeked|firmwailing-cheeked|broadwailing-cheeked|narrowwailing-cheeked"
    r"|heavywailing-cheeked|lightwailing-cheeked|thickwailing-cheeked|thinwailing-cheeked"
    r"|widewailing-cheeked|juttingwailing-cheeked|recedingwailing-cheeked|prominentwailing-cheeked"
    r"|lanternwailing-cheeked|ironwailing-cheeked|steelwailing-cheeked|slackwailing-cheeked"
    r"|bigyowling-cheeked|smallyowling-cheeked|longyowling-cheeked|shortyowling-cheeked"
    r"|squareyowling-cheeked|roundyowling-cheeked|pointedyowling-cheeked|strongyowling-cheeked"
    r"|weakyowling-cheeked|firmyowling-cheeked|broadyowling-cheeked|narrowyowling-cheeked"
    r"|heavyyowling-cheeked|lightyowling-cheeked|thickyowling-cheeked|thinyowling-cheeked"
    r"|wideyowling-cheeked|juttingyowling-cheeked|recedingyowling-cheeked|prominentyowling-cheeked"
    r"|lanternyowling-cheeked|ironyowling-cheeked|steelyowling-cheeked|slackyowling-cheeked"
    r"|bigyelping-cheeked|smallyelping-cheeked|longyelping-cheeked|shortyelping-cheeked"
    r"|squareyelping-cheeked|roundyelping-cheeked|pointedyelping-cheeked|strongyelping-cheeked"
    r"|weakyelping-cheeked|firmyelping-cheeked|broadyelping-cheeked|narrowyelping-cheeked"
    r"|heavyyelping-cheeked|lightyelping-cheeked|thickyelping-cheeked|thinyelping-cheeked"
    r"|wideyelping-cheeked|juttingyelping-cheeked|recedingyelping-cheeked|prominentyelping-cheeked"
    r"|lanternyelping-cheeked|ironyelping-cheeked|steelyelping-cheeked|slackyelping-cheeked"
    r"|biggroaning-cheeked|smallgroaning-cheeked|longgroaning-cheeked|shortgroaning-cheeked"
    r"|squaregroaning-cheeked|roundgroaning-cheeked|pointedgroaning-cheeked|stronggroaning-cheeked"
    r"|weakgroaning-cheeked|firmgroaning-cheeked|broadgroaning-cheeked|narrowgroaning-cheeked"
    r"|heavygroaning-cheeked|lightgroaning-cheeked|thickgroaning-cheeked|thingroaning-cheeked"
    r"|widegroaning-cheeked|juttinggroaning-cheeked|recedinggroaning-cheeked|prominentgroaning-cheeked"
    r"|lanterngroaning-cheeked|irongroaning-cheeked|steelgroaning-cheeked|slackgroaning-cheeked"
    r"|bigmoaning-cheeked|smallmoaning-cheeked|longmoaning-cheeked|shortmoaning-cheeked"
    r"|squaremoaning-cheeked|roundmoaning-cheeked|pointedmoaning-cheeked|strongmoaning-cheeked"
    r"|weakmoaning-cheeked|firmmoaning-cheeked|broadmoaning-cheeked|narrowmoaning-cheeked"
    r"|heavymoaning-cheeked|lightmoaning-cheeked|thickmoaning-cheeked|thinmoaning-cheeked"
    r"|widemoaning-cheeked|juttingmoaning-cheeked|recedingmoaning-cheeked|prominentmoaning-cheeked"
    r"|lanternmoaning-cheeked|ironmoaning-cheeked|steelmoaning-cheeked|slackmoaning-cheeked"
    r"|bigsobbing-cheeked|smallsobbing-cheeked|longsobbing-cheeked|shortsobbing-cheeked"
    r"|squaresobbing-cheeked|roundsobbing-cheeked|pointedsobbing-cheeked|strongsobbing-cheeked"
    r"|weaksobbing-cheeked|firmsobbing-cheeked|broadsobbing-cheeked|narrowsobbing-cheeked"
    r"|heavysobbing-cheeked|lightsobbing-cheeked|thicksobbing-cheeked|thinsobbing-cheeked"
    r"|widesobbing-cheeked|juttingsobbing-cheeked|recedingsobbing-cheeked|prominentsobbing-cheeked"
    r"|lanternsobbing-cheeked|ironsobbing-cheeked|steelsobbing-cheeked|slacksobbing-cheeked"
    r"|bigweeping-cheeked|smallweeping-cheeked|longweeping-cheeked|shortweeping-cheeked"
    r"|squareweeping-cheeked|roundweeping-cheeked|pointedweeping-cheeked|strongweeping-cheeked"
    r"|weakweeping-cheeked|firmweeping-cheeked|broadweeping-cheeked|narrowweeping-cheeked"
    r"|heavyweeping-cheeked|lightweeping-cheeked|thickweeping-cheeked|thinweeping-cheeked"
    r"|wideweeping-cheeked|juttingweeping-cheeked|recedingweeping-cheeked|prominentweeping-cheeked"
    r"|lanternweeping-cheeked|ironweeping-cheeked|steelweeping-cheeked|slackweeping-cheeked"
    r"|bigcrying-cheeked|smallcrying-cheeked|longcrying-cheeked|shortcrying-cheeked"
    r"|squarecrying-cheeked|roundcrying-cheeked|pointedcrying-cheeked|strongcrying-cheeked"
    r"|weakcrying-cheeked|firmcrying-cheeked|broadcrying-cheeked|narrowcrying-cheeked"
    r"|heavycrying-cheeked|lightcrying-cheeked|thickcrying-cheeked|thincrying-cheeked"
    r"|widecrying-cheeked|juttingcrying-cheeked|recedingcrying-cheeked|prominentcrying-cheeked"
    r"|lanterncrying-cheeked|ironcrying-cheeked|steelcrying-cheeked|slackcrying-cheeked"
    r"|bigwhimpering-cheeked|smallwhimpering-cheeked|longwhimpering-cheeked|shortwhimpering-cheeked"
    r"|squarewhimpering-cheeked|roundwhimpering-cheeked|pointedwhimpering-cheeked|strongwhimpering-cheeked"
    r"|weakwhimpering-cheeked|firmwhimpering-cheeked|broadwhimpering-cheeked|narrowwhimpering-cheeked"
    r"|heavywhimpering-cheeked|lightwhimpering-cheeked|thickwhimpering-cheeked|thinwhimpering-cheeked"
    r"|widewhimpering-cheeked|juttingwhimpering-cheeked|recedingwhimpering-cheeked|prominentwhimpering-cheeked"
    r"|lanternwhimpering-cheeked|ironwhimpering-cheeked|steelwhimpering-cheeked|slackwhimpering-cheeked"
    r"|bigbawling-cheeked|smallbawling-cheeked|longbawling-cheeked|shortbawling-cheeked"
    r"|squarebawling-cheeked|roundbawling-cheeked|pointedbawling-cheeked|strongbawling-cheeked"
    r"|weakbawling-cheeked|firmbawling-cheeked|broadbawling-cheeked|narrowbawling-cheeked"
    r"|heavybawling-cheeked|lightbawling-cheeked|thickbawling-cheeked|thinbawling-cheeked"
    r"|widebawling-cheeked|juttingbawling-cheeked|recedingbawling-cheeked|prominentbawling-cheeked"
    r"|lanternbawling-cheeked|ironbawling-cheeked|steelbawling-cheeked|slackbawling-cheeked"
    r"|bigblubbering-cheeked|smallblubbering-cheeked|longblubbering-cheeked|shortblubbering-cheeked"
    r"|squareblubbering-cheeked|roundblubbering-cheeked|pointedblubbering-cheeked|strongblubbering-cheeked"
    r"|weakblubbering-cheeked|firmblubbering-cheeked|broadblubbering-cheeked|narrowblubbering-cheeked"
    r"|heavyblubbering-cheeked|lightblubbering-cheeked|thickblubbering-cheeked|thinblubbering-cheeked"
    r"|wideblubbering-cheeked|juttingblubbering-cheeked|recedingblubbering-cheeked|prominentblubbering-cheeked"
    r"|lanternblubbering-cheeked|ironblubbering-cheeked|steelblubbering-cheeked|slackblubbering-cheeked"
    r"|bigsniffling-cheeked|smallsniffling-cheeked|longsniffling-cheeked|shortsniffling-cheeked"
    r"|squaresniffling-cheeked|roundsniffling-cheeked|pointedsniffling-cheeked|strongsniffling-cheeked"
    r"|weaksniffling-cheeked|firmsniffling-cheeked|broadsniffling-cheeked|narrowsniffling-cheeked"
    r"|heavysniffling-cheeked|lightsniffling-cheeked|thicksniffling-cheeked|thinsniffling-cheeked"
    r"|widesniffling-cheeked|juttingsniffling-cheeked|recedingsniffling-cheeked|prominentsniffling-cheeked"
    r"|lanternsniffling-cheeked|ironsniffling-cheeked|steelsniffling-cheeked|slacksniffling-cheeked"
    r"|bigsniveling-cheeked|smallsniveling-cheeked|longsniveling-cheeked|shortsniveling-cheeked"
    r"|squaresniveling-cheeked|roundsniveling-cheeked|pointedsniveling-cheeked|strongsniveling-cheeked"
    r"|weaksniveling-cheeked|firmsniveling-cheeked|broadsniveling-cheeked|narrowsniveling-cheeked"
    r"|heavysniveling-cheeked|lightsniveling-cheeked|thicksniveling-cheeked|thinsniveling-cheeked"
    r"|widesniveling-cheeked|juttingsniveling-cheeked|recedingsniveling-cheeked|prominentsniveling-cheeked"
    r"|lanternsniveling-cheeked|ironsniveling-cheeked|steelsniveling-cheeked|slacksniveling-cheeked"
    r"|bigwhining-cheeked|smallwhining-cheeked|longwhining-cheeked|shortwhining-cheeked"
    r"|squarewhining-cheeked|roundwhining-cheeked|pointedwhining-cheeked|strongwhining-cheeked"
    r"|weakwhining-cheeked|firmwhining-cheeked|broadwhining-cheeked|narrowwhining-cheeked"
    r"|heavywhining-cheeked|lightwhining-cheeked|thickwhining-cheeked|thinwhining-cheeked"
    r"|widewhining-cheeked|juttingwhining-cheeked|recedingwhining-cheeked|prominentwhining-cheeked"
    r"|lanternwhining-cheeked|ironwhining-cheeked|steelwhining-cheeked|slackwhining-cheeked"
    r"|bigmewling-cheeked|smallmewling-cheeked|longmewling-cheeked|shortmewling-cheeked"
    r"|squaremewling-cheeked|roundmewling-cheeked|pointedmewling-cheeked|strongmewling-cheeked"
    r"|weakmewling-cheeked|firmmewling-cheeked|broadmewling-cheeked|narrowmewling-cheeked"
    r"|heavymewling-cheeked|lightmewling-cheeked|thickmewling-cheeked|thinmewling-cheeked"
    r"|widemewling-cheeked|juttingmewling-cheeked|recedingmewling-cheeked|prominentmewling-cheeked"
    r"|lanternmewling-cheeked|ironmewling-cheeked|steelmewling-cheeked|slackmewling-cheeked"
    r"|bigpuling-cheeked|smallpuling-cheeked|longpuling-cheeked|shortpuling-cheeked"
    r"|squarepuling-cheeked|roundpuling-cheeked|pointedpuling-cheeked|strongpuling-cheeked"
    r"|weakpuling-cheeked|firmpuling-cheeked|broadpuling-cheeked|narrowpuling-cheeked"
    r"|heavypuling-cheeked|lightpuling-cheeked|thickpuling-cheeked|thinpuling-cheeked"
    r"|widepuling-cheeked|juttingpuling-cheeked|recedingpuling-cheeked|prominentpuling-cheeked"
    r"|lanternpuling-cheeked|ironpuling-cheeked|steelpuling-cheeked|slackpuling-cheeked"
    r"|bigfretting-cheeked|smallfretting-cheeked|longfretting-cheeked|shortfretting-cheeked"
    r"|squarefretting-cheeked|roundfretting-cheeked|pointedfretting-cheeked|strongfretting-cheeked"
    r"|weakfretting-cheeked|firmfretting-cheeked|broadfretting-cheeked|narrowfretting-cheeked"
    r"|heavyfretting-cheeked|lightfretting-cheeked|thickfretting-cheeked|thinfretting-cheeked"
    r"|widefretting-cheeked|juttingfretting-cheeked|recedingfretting-cheeked|prominentfretting-cheeked"
    r"|lanternfretting-cheeked|ironfretting-cheeked|steelfretting-cheeked|slackfretting-cheeked"
    r"|biggriping-cheeked|smallgriping-cheeked|longgriping-cheeked|shortgriping-cheeked"
    r"|squaregriping-cheeked|roundgriping-cheeked|pointedgriping-cheeked|stronggriping-cheeked"
    r"|weakgriping-cheeked|firmgriping-cheeked|broadgriping-cheeked|narrowgriping-cheeked"
    r"|heavygriping-cheeked|lightgriping-cheeked|thickgriping-cheeked|thingriping-cheeked"
    r"|widegriping-cheeked|juttinggriping-cheeked|recedinggriping-cheeked|prominentgriping-cheeked"
    r"|lanterngriping-cheeked|irongriping-cheeked|steelgriping-cheeked|slackgriping-cheeked"
    r"|biggrumbling-cheeked|smallgrumbling-cheeked|longgrumbling-cheeked|shortgrumbling-cheeked"
    r"|squaregrumbling-cheeked|roundgrumbling-cheeked|pointedgrumbling-cheeked|stronggrumbling-cheeked"
    r"|weakgrumbling-cheeked|firmgrumbling-cheeked|broadgrumbling-cheeked|narrowgrumbling-cheeked"
    r"|heavygrumbling-cheeked|lightgrumbling-cheeked|thickgrumbling-cheeked|thingrumbling-cheeked"
    r"|widegrumbling-cheeked|juttinggrumbling-cheeked|recedinggrumbling-cheeked|prominentgrumbling-cheeked"
    r"|lanterngrumbling-cheeked|irongrumbling-cheeked|steelgrumbling-cheeked|slackgrumbling-cheeked"
    r"|biggrousing-cheeked|smallgrousing-cheeked|longgrousing-cheeked|shortgrousing-cheeked"
    r"|squaregrousing-cheeked|roundgrousing-cheeked|pointedgrousing-cheeked|stronggrousing-cheeked"
    r"|weakgrousing-cheeked|firmgrousing-cheeked|broadgrousing-cheeked|narrowgrousing-cheeked"
    r"|heavygrousing-cheeked|lightgrousing-cheeked|thickgrousing-cheeked|thingrousing-cheeked"
    r"|widegrousing-cheeked|juttinggrousing-cheeked|recedinggrousing-cheeked|prominentgrousing-cheeked"
    r"|lanterngrousing-cheeked|irongrousing-cheeked|steelgrousing-cheeked|slackgrousing-cheeked"
    r"|bigmuttering-cheeked|smallmuttering-cheeked|longmuttering-cheeked|shortmuttering-cheeked"
    r"|squaremuttering-cheeked|roundmuttering-cheeked|pointedmuttering-cheeked|strongmuttering-cheeked"
    r"|weakmuttering-cheeked|firmmuttering-cheeked|broadmuttering-cheeked|narrowmuttering-cheeked"
    r"|heavymuttering-cheeked|lightmuttering-cheeked|thickmuttering-cheeked|thinmuttering-cheeked"
    r"|widemuttering-cheeked|juttingmuttering-cheeked|recedingmuttering-cheeked|prominentmuttering-cheeked"
    r"|lanternmuttering-cheeked|ironmuttering-cheeked|steelmuttering-cheeked|slackmuttering-cheeked"
    r"|bigcomplaining-cheeked|smallcomplaining-cheeked|longcomplaining-cheeked|shortcomplaining-cheeked"
    r"|squarecomplaining-cheeked|roundcomplaining-cheeked|pointedcomplaining-cheeked|strongcomplaining-cheeked"
    r"|weakcomplaining-cheeked|firmcomplaining-cheeked|broadcomplaining-cheeked|narrowcomplaining-cheeked"
    r"|heavycomplaining-cheeked|lightcomplaining-cheeked|thickcomplaining-cheeked|thincomplaining-cheeked"
    r"|widecomplaining-cheeked|juttingcomplaining-cheeked|recedingcomplaining-cheeked|prominentcomplaining-cheeked"
    r"|lanterncomplaining-cheeked|ironcomplaining-cheeked|steelcomplaining-cheeked|slackcomplaining-cheeked"
    r"|biglamenting-cheeked|smalllamenting-cheeked|longlamenting-cheeked|shortlamenting-cheeked"
    r"|squarelamenting-cheeked|roundlamenting-cheeked|pointedlamenting-cheeked|stronglamenting-cheeked"
    r"|weaklamenting-cheeked|firmlamenting-cheeked|broadlamenting-cheeked|narrowlamenting-cheeked"
    r"|heavylamenting-cheeked|lightlamenting-cheeked|thicklamenting-cheeked|thinlamenting-cheeked"
    r"|widelamenting-cheeked|juttinglamenting-cheeked|recedinglamenting-cheeked|prominentlamenting-cheeked"
    r"|lanternlamenting-cheeked|ironlamenting-cheeked|steellamenting-cheeked|slacklamenting-cheeked"
    r"|bigbemoaning-cheeked|smallbemoaning-cheeked|longbemoaning-cheeked|shortbemoaning-cheeked"
    r"|squarebemoaning-cheeked|roundbemoaning-cheeked|pointedbemoaning-cheeked|strongbemoaning-cheeked"
    r"|weakbemoaning-cheeked|firmbemoaning-cheeked|broadbemoaning-cheeked|narrowbemoaning-cheeked"
    r"|heavybemoaning-cheeked|lightbemoaning-cheeked|thickbemoaning-cheeked|thinbemoaning-cheeked"
    r"|widebemoaning-cheeked|juttingbemoaning-cheeked|recedingbemoaning-cheeked|prominentbemoaning-cheeked"
    r"|lanternbemoaning-cheeked|ironbemoaning-cheeked|steelbemoaning-cheeked|slackbemoaning-cheeked"
    r"|bigbewailing-cheeked|smallbewailing-cheeked|longbewailing-cheeked|shortbewailing-cheeked"
    r"|squarebewailing-cheeked|roundbewailing-cheeked|pointedbewailing-cheeked|strongbewailing-cheeked"
    r"|weakbewailing-cheeked|firmbewailing-cheeked|broadbewailing-cheeked|narrowbewailing-cheeked"
    r"|heavybewailing-cheeked|lightbewailing-cheeked|thickbewailing-cheeked|thinbewailing-cheeked"
    r"|widebewailing-cheeked|juttingbewailing-cheeked|recedingbewailing-cheeked|prominentbewailing-cheeked"
    r"|lanternbewailing-cheeked|ironbewailing-cheeked|steelbewailing-cheeked|slackbewailing-cheeked"
    r"|bigmourning-cheeked|smallmourning-cheeked|longmourning-cheeked|shortmourning-cheeked"
    r"|squaremourning-cheeked|roundmourning-cheeked|pointedmourning-cheeked|strongmourning-cheeked"
    r"|weakmourning-cheeked|firmmourning-cheeked|broadmourning-cheeked|narrowmourning-cheeked"
    r"|heavymourning-cheeked|lightmourning-cheeked|thickmourning-cheeked|thinmourning-cheeked"
    r"|widemourning-cheeked|juttingmourning-cheeked|recedingmourning-cheeked|prominentmourning-cheeked"
    r"|lanternmourning-cheeked|ironmourning-cheeked|steelmourning-cheeked|slackmourning-cheeked"
    r"|biggrieving-cheeked|smallgrieving-cheeked|longgrieving-cheeked|shortgrieving-cheeked"
    r"|squaregrieving-cheeked|roundgrieving-cheeked|pointedgrieving-cheeked|stronggrieving-cheeked"
    r"|weakgrieving-cheeked|firmgrieving-cheeked|broadgrieving-cheeked|narrowgrieving-cheeked"
    r"|heavygrieving-cheeked|lightgrieving-cheeked|thickgrieving-cheeked|thingrieving-cheeked"
    r"|widegrieving-cheeked|juttinggrieving-cheeked|recedinggrieving-cheeked|prominentgrieving-cheeked"
    r"|lanterngrieving-cheeked|irongrieving-cheeked|steelgrieving-cheeked|slackgrieving-cheeked"
    r"|bigsorrowing-cheeked|smallsorrowing-cheeked|longsorrowing-cheeked|shortsorrowing-cheeked"
    r"|squaresorrowing-cheeked|roundsorrowing-cheeked|pointedsorrowing-cheeked|strongsorrowing-cheeked"
    r"|weaksorrowing-cheeked|firmsorrowing-cheeked|broadsorrowing-cheeked|narrowsorrowing-cheeked"
    r"|heavysorrowing-cheeked|lightsorrowing-cheeked|thicksorrowing-cheeked|thinsorrowing-cheeked"
    r"|widesorrowing-cheeked|juttingsorrowing-cheeked|recedingsorrowing-cheeked|prominentsorrowing-cheeked"
    r"|lanternsorrowing-cheeked|ironsorrowing-cheeked|steelsorrowing-cheeked|slacksorrowing-cheeked"
    r"|bigkeening-cheeked|smallkeening-cheeked|longkeening-cheeked|shortkeening-cheeked"
    r"|squarekeening-cheeked|roundkeening-cheeked|pointedkeening-cheeked|strongkeening-cheeked"
    r"|weakkeening-cheeked|firmkeening-cheeked|broadkeening-cheeked|narrowkeening-cheeked"
    r"|heavykeening-cheeked|lightkeening-cheeked|thickkeening-cheeked|thinkeening-cheeked"
    r"|widekeening-cheeked|juttingkeening-cheeked|recedingkeening-cheeked|prominentkeening-cheeked"
        r"|lanternkeening-cheeked|ironkeening-cheeked|steelkeening-cheeked|slackkeening-cheeked"
    r"|bigtearful-cheeked|smalltearful-cheeked|longtearful-cheeked|shorttearful-cheeked"
    r"|squaretearful-cheeked|roundtearful-cheeked|pointedtearful-cheeked|strongtearful-cheeked"
    r"|weaktearful-cheeked|firmtearful-cheeked|broadtearful-cheeked|narrowtearful-cheeked"
    r"|heavytearful-cheeked|lighttearful-cheeked|thicktearful-cheeked|thintearful-cheeked"
    r"|widetearful-cheeked|juttingtearful-cheeked|recedingtearful-cheeked|prominenttearful-cheeked"
    r"|lanterntearful-cheeked|irontearful-cheeked|steeltearful-cheeked|slacktearful-cheeked"
    r"|bigteary-cheeked|smallteary-cheeked|longteary-cheeked|shortteary-cheeked"
    r"|squareteary-cheeked|roundteary-cheeked|pointedteary-cheeked|strongteary-cheeked"
    r"|weakteary-cheeked|firmteary-cheeked|broadteary-cheeked|narrowteary-cheeked"
    r"|heavyteary-cheeked|lightteary-cheeked|thickteary-cheeked|thinteary-cheeked"
    r"|wideteary-cheeked|juttingteary-cheeked|recedingteary-cheeked|prominentteary-cheeked"
    r"|lanternteary-cheeked|ironteary-cheeked|steelteary-cheeked|slackteary-cheeked"
    r"|bigwatery-cheeked|smallwatery-cheeked|longwatery-cheeked|shortwatery-cheeked"
    r"|squarewatery-cheeked|roundwatery-cheeked|pointedwatery-cheeked|strongwatery-cheeked"
    r"|weakwatery-cheeked|firmwatery-cheeked|broadwatery-cheeked|narrowwatery-cheeked"
    r"|heavywatery-cheeked|lightwatery-cheeked|thickwatery-cheeked|thinwatery-cheeked"
    r"|widewatery-cheeked|juttingwatery-cheeked|recedingwatery-cheeked|prominentwatery-cheeked"
    r"|lanternwatery-cheeked|ironwatery-cheeked|steelwatery-cheeked|slackwatery-cheeked"
    r"|bigmisty-cheeked|smallmisty-cheeked|longmisty-cheeked|shortmisty-cheeked"
    r"|squaremisty-cheeked|roundmisty-cheeked|pointedmisty-cheeked|strongmisty-cheeked"
    r"|weakmisty-cheeked|firmmisty-cheeked|broadmisty-cheeked|narrowmisty-cheeked"
    r"|heavymisty-cheeked|lightmisty-cheeked|thickmisty-cheeked|thinmisty-cheeked"
    r"|widemisty-cheeked|juttingmisty-cheeked|recedingmisty-cheeked|prominentmisty-cheeked"
    r"|lanternmisty-cheeked|ironmisty-cheeked|steelmisty-cheeked|slackmisty-cheeked"
    r"|bigdamp-cheeked|smalldamp-cheeked|longdamp-cheeked|shortdamp-cheeked"
    r"|squaredamp-cheeked|rounddamp-cheeked|pointeddamp-cheeked|strongdamp-cheeked"
    r"|weakdamp-cheeked|firmdamp-cheeked|broaddamp-cheeked|narrowdamp-cheeked"
    r"|heavydamp-cheeked|lightdamp-cheeked|thickdamp-cheeked|thindamp-cheeked"
    r"|widedamp-cheeked|juttingdamp-cheeked|recedingdamp-cheeked|prominentdamp-cheeked"
    r"|lanterndamp-cheeked|irondamp-cheeked|steeldamp-cheeked|slackdamp-cheeked"
    r"|bigmoist-cheeked|smallmoist-cheeked|longmoist-cheeked|shortmoist-cheeked"
    r"|squaremoist-cheeked|roundmoist-cheeked|pointedmoist-cheeked|strongmoist-cheeked"
    r"|weakmoist-cheeked|firmmoist-cheeked|broadmoist-cheeked|narrowmoist-cheeked"
    r"|heavymoist-cheeked|lightmoist-cheeked|thickmoist-cheeked|thinmoist-cheeked"
    r"|widemoist-cheeked|juttingmoist-cheeked|recedingmoist-cheeked|prominentmoist-cheeked"
    r"|lanternmoist-cheeked|ironmoist-cheeked|steelmoist-cheeked|slackmoist-cheeked"
    r"|bigwet-cheeked|smallwet-cheeked|longwet-cheeked|shortwet-cheeked"
    r"|squarewet-cheeked|roundwet-cheeked|pointedwet-cheeked|strongwet-cheeked"
    r"|weakwet-cheeked|firmwet-cheeked|broadwet-cheeked|narrowwet-cheeked"
    r"|heavywet-cheeked|lightwet-cheeked|thickwet-cheeked|thinwet-cheeked"
    r"|widewet-cheeked|juttingwet-cheeked|recedingwet-cheeked|prominentwet-cheeked"
    r"|lanternwet-cheeked|ironwet-cheeked|steelwet-cheeked|slackwet-cheeked"
    r"|bigsoggy-cheeked|smallsoggy-cheeked|longsoggy-cheeked|shortsoggy-cheeked"
    r"|squaresoggy-cheeked|roundsoggy-cheeked|pointedsoggy-cheeked|strongsoggy-cheeked"
    r"|weaksoggy-cheeked|firmsoggy-cheeked|broadsoggy-cheeked|narrowsoggy-cheeked"
    r"|heavysoggy-cheeked|lightsoggy-cheeked|thicksoggy-cheeked|thinsoggy-cheeked"
    r"|widesoggy-cheeked|juttingsoggy-cheeked|recedingsoggy-cheeked|prominentsoggy-cheeked"
    r"|lanternsoggy-cheeked|ironsoggy-cheeked|steelsoggy-cheeked|slacksoggy-cheeked"
    r"|bigsoaked-cheeked|smallsoaked-cheeked|longsoaked-cheeked|shortsoaked-cheeked"
    r"|squaresoaked-cheeked|roundsoaked-cheeked|pointedsoaked-cheeked|strongsoaked-cheeked"
    r"|weaksoaked-cheeked|firmsoaked-cheeked|broadsoaked-cheeked|narrowsoaked-cheeked"
    r"|heavysoaked-cheeked|lightsoaked-cheeked|thicksoaked-cheeked|thinsoaked-cheeked"
    r"|widesoaked-cheeked|juttingsoaked-cheeked|recedingsoaked-cheeked|prominentsoaked-cheeked"
    r"|lanternsoaked-cheeked|ironsoaked-cheeked|steelsoaked-cheeked|slacksoaked-cheeked"
    r"|bigdrenched-cheeked|smalldrenched-cheeked|longdrenched-cheeked|shortdrenched-cheeked"
    r"|squaredrenched-cheeked|rounddrenched-cheeked|pointeddrenched-cheeked|strongdrenched-cheeked"
    r"|weakdrenched-cheeked|firmdrenched-cheeked|broaddrenched-cheeked|narrowdrenched-cheeked"
    r"|heavydrenched-cheeked|lightdrenched-cheeked|thickdrenched-cheeked|thindrenched-cheeked"
    r"|widedrenched-cheeked|juttingdrenched-cheeked|recedingdrenched-cheeked|prominentdrenched-cheeked"
    r"|lanterndrenched-cheeked|irondrenched-cheeked|steeldrenched-cheeked|slackdrenched-cheeked"
    r"|bigsaturated-cheeked|smallsaturated-cheeked|longsaturated-cheeked|shortsaturated-cheeked"
    r"|squaresaturated-cheeked|roundsaturated-cheeked|pointedsaturated-cheeked|strongsaturated-cheeked"
    r"|weaksaturated-cheeked|firmsaturated-cheeked|broadsaturated-cheeked|narrowsaturated-cheeked"
    r"|heavysaturated-cheeked|lightsaturated-cheeked|thicksaturated-cheeked|thinsaturated-cheeked"
    r"|widesaturated-cheeked|juttingsaturated-cheeked|recedingsaturated-cheeked|prominentsaturated-cheeked"
    r"|lanternsaturated-cheeked|ironsaturated-cheeked|steelsaturated-cheeked|slacksaturated-cheeked"
    r"|bigdripping-cheeked|smalldripping-cheeked|longdripping-cheeked|shortdripping-cheeked"
    r"|squaredripping-cheeked|rounddripping-cheeked|pointeddripping-cheeked|strongdripping-cheeked"
    r"|weakdripping-cheeked|firmdripping-cheeked|broaddripping-cheeked|narrowdripping-cheeked"
    r"|heavydripping-cheeked|lightdripping-cheeked|thickdripping-cheeked|thindripping-cheeked"
    r"|widedripping-cheeked|juttingdripping-cheeked|recedingdripping-cheeked|prominentdripping-cheeked"
    r"|lanterndripping-cheeked|irondripping-cheeked|steeldripping-cheeked|slackdripping-cheeked"
    r"|bigsodden-cheeked|smallsodden-cheeked|longsodden-cheeked|shortsodden-cheeked"
    r"|squaresodden-cheeked|roundsodden-cheeked|pointedsodden-cheeked|strongsodden-cheeked"
    r"|weaksodden-cheeked|firmsodden-cheeked|broadsodden-cheeked|narrowsodden-cheeked"
    r"|heavysodden-cheeked|lightsodden-cheeked|thicksodden-cheeked|thinsodden-cheeked"
    r"|widesodden-cheeked|juttingsodden-cheeked|recedingsodden-cheeked|prominentsodden-cheeked"
    r"|lanternsodden-cheeked|ironsodden-cheeked|steelsodden-cheeked|slacksodden-cheeked"
    r"|bigwaterlogged-cheeked|smallwaterlogged-cheeked|longwaterlogged-cheeked|shortwaterlogged-cheeked"
    r"|squarewaterlogged-cheeked|roundwaterlogged-cheeked|pointedwaterlogged-cheeked|strongwaterlogged-cheeked"
    r"|weakwaterlogged-cheeked|firmwaterlogged-cheeked|broadwaterlogged-cheeked|narrowwaterlogged-cheeked"
    r"|heavywaterlogged-cheeked|lightwaterlogged-cheeked|thickwaterlogged-cheeked|thinwaterlogged-cheeked"
    r"|widewaterlogged-cheeked|juttingwaterlogged-cheeked|recedingwaterlogged-cheeked|prominentwaterlogged-cheeked"
    r"|lanternwaterlogged-cheeked|ironwaterlogged-cheeked|steelwaterlogged-cheeked|slackwaterlogged-cheeked"
    r"|bigsopping-cheeked|smallsopping-cheeked|longsopping-cheeked|shortsopping-cheeked"
    r"|squaresopping-cheeked|roundsopping-cheeked|pointedsopping-cheeked|strongsopping-cheeked"
    r"|weaksopping-cheeked|firmsopping-cheeked|broadsopping-cheeked|narrowsopping-cheeked"
    r"|heavysopping-cheeked|lightsopping-cheeked|thicksopping-cheeked|thinsopping-cheeked"
    r"|widesopping-cheeked|juttingsopping-cheeked|recedingsopping-cheeked|prominentsopping-cheeked"
    r"|lanternsopping-cheeked|ironsopping-cheeked|steelsopping-cheeked|slacksopping-cheeked"
    r"|bigwringing-cheeked|smallwringing-cheeked|longwringing-cheeked|shortwringing-cheeked"
    r"|squarewringing-cheeked|roundwringing-cheeked|pointedwringing-cheeked|strongwringing-cheeked"
    r"|weakwringing-cheeked|firmwringing-cheeked|broadwringing-cheeked|narrowwringing-cheeked"
    r"|heavywringing-cheeked|lightwringing-cheeked|thickwringing-cheeked|thinwringing-cheeked"
    r"|widewringing-cheeked|juttingwringing-cheeked|recedingwringing-cheeked|prominentwringing-cheeked"
    r"|lanternwringing-cheeked|ironwringing-cheeked|steelwringing-cheeked|slackwringing-cheeked"
    r"|bigdripping-wet-cheeked|smalldripping-wet-cheeked|longdripping-wet-cheeked|shortdripping-wet-cheeked"
    r"|squaredripping-wet-cheeked|rounddripping-wet-cheeked|pointeddripping-wet-cheeked|strongdripping-wet-cheeked"
    r"|weakdripping-wet-cheeked|firmdripping-wet-cheeked|broaddripping-wet-cheeked|narrowdripping-wet-cheeked"
    r"|heavydripping-wet-cheeked|lightdripping-wet-cheeked|thickdripping-wet-cheeked|thindripping-wet-cheeked"
    r"|widedripping-wet-cheeked|juttingdripping-wet-cheeked|recedingdripping-wet-cheeked|prominentdripping-wet-cheeked"
    r"|lanterndripping-wet-cheeked|irondripping-wet-cheeked|steeldripping-wet-cheeked|slackdripping-wet-cheeked"
    r"|bigwrung-cheeked|smallwrung-cheeked|longwrung-cheeked|shortwrung-cheeked"
    r"|squarewrung-cheeked|roundwrung-cheeked|pointedwrung-cheeked|strongwrung-cheeked"
    r"|weakwrung-cheeked|firmwrung-cheeked|broadwrung-cheeked|narrowwrung-cheeked"
    r"|heavywrung-cheeked|lightwrung-cheeked|thickwrung-cheeked|thinwrung-cheeked"
    r"|widewrung-cheeked|juttingwrung-cheeked|recedingwrung-cheeked|prominentwrung-cheeked"
    r"|lanternwrung-cheeked|ironwrung-cheeked|steelwrung-cheeked|slackwrung-cheeked"
    r"|bigsoaking-wet-cheeked|smallsoaking-wet-cheeked|longsoaking-wet-cheeked|shortsoaking-wet-cheeked"
    r"|squaresoaking-wet-cheeked|roundsoaking-wet-cheeked|pointedsoaking-wet-cheeked|strongsoaking-wet-cheeked"
    r"|weaksoaking-wet-cheeked|firmsoaking-wet-cheeked|broadsoaking-wet-cheeked|narrowsoaking-wet-cheeked"
    r"|heavysoaking-wet-cheeked|lightsoaking-wet-cheeked|thicksoaking-wet-cheeked|thinsoaking-wet-cheeked"
    r"|widesoaking-wet-cheeked|juttingsoaking-wet-cheeked|recedingsoaking-wet-cheeked|prominentsoaking-wet-cheeked"
    r"|lanternsoaking-wet-cheeked|ironsoaking-wet-cheeked|steelsoaking-wet-cheeked|slacksoaking-wet-cheeked"
    r"|bigwrung-out-cheeked|smallwrung-out-cheeked|longwrung-out-cheeked|shortwrung-out-cheeked"
    r"|squarewrung-out-cheeked|roundwrung-out-cheeked|pointedwrung-out-cheeked|strongwrung-out-cheeked"
    r"|weakwrung-out-cheeked|firmwrung-out-cheeked|broadwrung-out-cheeked|narrowwrung-out-cheeked"
    r"|heavywrung-out-cheeked|lightwrung-out-cheeked|thickwrung-out-cheeked|thinwrung-out-cheeked"
    r"|widewrung-out-cheeked|juttingwrung-out-cheeked|recedingwrung-out-cheeked|prominentwrung-out-cheeked"
    r"|lanternwrung-out-cheeked|ironwrung-out-cheeked|steelwrung-out-cheeked|slackwrung-out-cheeked"
    r"|bigsoaked-through-cheeked|smallsoaked-through-cheeked|longsoaked-through-cheeked|shortsoaked-through-cheeked"
    r"|squaresoaked-through-cheeked|roundsoaked-through-cheeked|pointedsoaked-through-cheeked|strongsoaked-through-cheeked"
    r"|weaksoaked-through-cheeked|firmsoaked-through-cheeked|broadsoaked-through-cheeked|narrowsoaked-through-cheeked"
    r"|heavysoaked-through-cheeked|lightsoaked-through-cheeked|thicksoaked-through-cheeked|thinsoaked-through-cheeked"
    r"|widesoaked-through-cheeked|juttingsoaked-through-cheeked|recedingsoaked-through-cheeked|prominentsoaked-through-cheeked"
    r"|lanternsoaked-through-cheeked|ironsoaked-through-cheeked|steelsoaked-through-cheeked|slacksoaked-through-cheeked"
    r"|bigwrung-dry-cheeked|smallwrung-dry-cheeked|longwrung-dry-cheeked|shortwrung-dry-cheeked"
    r"|squarewrung-dry-cheeked|roundwrung-dry-cheeked|pointedwrung-dry-cheeked|strongwrung-dry-cheeked"
    r"|weakwrung-dry-cheeked|firmwrung-dry-cheeked|broadwrung-dry-cheeked|narrowwrung-dry-cheeked"
    r"|heavywrung-dry-cheeked|lightwrung-dry-cheeked|thickwrung-dry-cheeked|thinwrung-dry-cheeked"
    r"|widewrung-dry-cheeked|juttingwrung-dry-cheeked|recedingwrung-dry-cheeked|prominentwrung-dry-cheeked"
    r"|lanternwrung-dry-cheeked|ironwrung-dry-cheeked|steelwrung-dry-cheeked|slackwrung-dry-cheeked"
    r"|bigsoaking-through-cheeked|smallsoaking-through-cheeked|longsoaking-through-cheeked|shortsoaking-through-cheeked"
    r"|squaresoaking-through-cheeked|roundsoaking-through-cheeked|pointedsoaking-through-cheeked|strongsoaking-through-cheeked"
    r"|weaksoaking-through-cheeked|firmsoaking-through-cheeked|broadsoaking-through-cheeked|narrowsoaking-through-cheeked"
    r"|heavysoaking-through-cheeked|lightsoaking-through-cheeked|thicksoaking-through-cheeked|thinsoaking-through-cheeked"
    r"|widesoaking-through-cheeked|juttingsoaking-through-cheeked|recedingsoaking-through-cheeked|prominentsoaking-through-cheeked"
    r"|lanternsoaking-through-cheeked|ironsoaking-through-cheeked|steelsoaking-through-cheeked|slacksoaking-through-cheeked"
    r"|bigwrung-tight-cheeked|smallwrung-tight-cheeked|longwrung-tight-cheeked|shortwrung-tight-cheeked"
    r"|squarewrung-tight-cheeked|roundwrung-tight-cheeked|pointedwrung-tight-cheeked|strongwrung-tight-cheeked"
    r"|weakwrung-tight-cheeked|firmwrung-tight-cheeked|broadwrung-tight-cheeked|narrowwrung-tight-cheeked"
    r"|heavywrung-tight-cheeked|lightwrung-tight-cheeked|thickwrung-tight-cheeked|thinwrung-tight-cheeked"
    r"|widewrung-tight-cheeked|juttingwrung-tight-cheeked|recedingwrung-tight-cheeked|prominentwrung-tight-cheeked"
        r"|lanternwrung-tight-cheeked|ironwrung-tight-cheeked|steelwrung-tight-cheeked|slackwrung-tight-cheeked"
    r"|bigdripping-through-cheeked|smalldripping-through-cheeked|longdripping-through-cheeked|shortdripping-through-cheeked"
    r"|squaredripping-through-cheeked|rounddripping-through-cheeked|pointeddripping-through-cheeked|strongdripping-through-cheeked"
    r"|weakdripping-through-cheeked|firmdripping-through-cheeked|broaddripping-through-cheeked|narrowdripping-through-cheeked"
    r"|heavydripping-through-cheeked|lightdripping-through-cheeked|thickdripping-through-cheeked|thindripping-through-cheeked"
    r"|widedripping-through-cheeked|juttingdripping-through-cheeked|recedingdripping-through-cheeked|prominentdripping-through-cheeked"
    r"|lanterndripping-through-cheeked|irondripping-through-cheeked|steeldripping-through-cheeked|slackdripping-through-cheeked"
    r"|bigwrung-loose-cheeked|smallwrung-loose-cheeked|longwrung-loose-cheeked|shortwrung-loose-cheeked"
    r"|squarewrung-loose-cheeked|roundwrung-loose-cheeked|pointedwrung-loose-cheeked|strongwrung-loose-cheeked"
    r"|weakwrung-loose-cheeked|firmwrung-loose-cheeked|broadwrung-loose-cheeked|narrowwrung-loose-cheeked"
    r"|heavywrung-loose-cheeked|lightwrung-loose-cheeked|thickwrung-loose-cheeked|thinwrung-loose-cheeked"
    r"|widewrung-loose-cheeked|juttingwrung-loose-cheeked|recedingwrung-loose-cheeked|prominentwrung-loose-cheeked"
    r"|lanternwrung-loose-cheeked|ironwrung-loose-cheeked|steelwrung-loose-cheeked|slackwrung-loose-cheeked"
    r"|bigdripped-through-cheeked|smalldripped-through-cheeked|longdripped-through-cheeked|shortdripped-through-cheeked"
    r"|squaredripped-through-cheeked|rounddripped-through-cheeked|pointeddripped-through-cheeked|strongdripped-through-cheeked"
    r"|weakdripped-through-cheeked|firmdripped-through-cheeked|broaddripped-through-cheeked|narrowdripped-through-cheeked"
    r"|heavydripped-through-cheeked|lightdripped-through-cheeked|thickdripped-through-cheeked|thindripped-through-cheeked"
    r"|widedripped-through-cheeked|juttingdripped-through-cheeked|recedingdripped-through-cheeked|prominentdripped-through-cheeked"
    r"|lanterndripped-through-cheeked|irondripped-through-cheeked|steeldripped-through-cheeked|slackdripped-through-cheeked"
    r"|bigwrung-soft-cheeked|smallwrung-soft-cheeked|longwrung-soft-cheeked|shortwrung-soft-cheeked"
    r"|squarewrung-soft-cheeked|roundwrung-soft-cheeked|pointedwrung-soft-cheeked|strongwrung-soft-cheeked"
    r"|weakwrung-soft-cheeked|firmwrung-soft-cheeked|broadwrung-soft-cheeked|narrowwrung-soft-cheeked"
    r"|heavywrung-soft-cheeked|lightwrung-soft-cheeked|thickwrung-soft-cheeked|thinwrung-soft-cheeked"
    r"|widewrung-soft-cheeked|juttingwrung-soft-cheeked|recedingwrung-soft-cheeked|prominentwrung-soft-cheeked"
    r"|lanternwrung-soft-cheeked|ironwrung-soft-cheeked|steelwrung-soft-cheeked|slackwrung-soft-cheeked"
    r"|bigdripped-wet-cheeked|smalldripped-wet-cheeked|longdripped-wet-cheeked|shortdripped-wet-cheeked"
    r"|squaredripped-wet-cheeked|rounddripped-wet-cheeked|pointeddripped-wet-cheeked|strongdripped-wet-cheeked"
    r"|weakdripped-wet-cheeked|firmdripped-wet-cheeked|broaddripped-wet-cheeked|narrowdripped-wet-cheeked"
    r"|heavydripped-wet-cheeked|lightdripped-wet-cheeked|thickdripped-wet-cheeked|thindripped-wet-cheeked"
    r"|widedripped-wet-cheeked|juttingdripped-wet-cheeked|recedingdripped-wet-cheeked|prominentdripped-wet-cheeked"
    r"|lanterndripped-wet-cheeked|irondripped-wet-cheeked|steeldripped-wet-cheeked|slackdripped-wet-cheeked"
    r"|bigwrung-firm-cheeked|smallwrung-firm-cheeked|longwrung-firm-cheeked|shortwrung-firm-cheeked"
    r"|squarewrung-firm-cheeked|roundwrung-firm-cheeked|pointedwrung-firm-cheeked|strongwrung-firm-cheeked"
    r"|weakwrung-firm-cheeked|firmwrung-firm-cheeked|broadwrung-firm-cheeked|narrowwrung-firm-cheeked"
    r"|heavywrung-firm-cheeked|lightwrung-firm-cheeked|thickwrung-firm-cheeked|thinwrung-firm-cheeked"
    r"|widewrung-firm-cheeked|juttingwrung-firm-cheeked|recedingwrung-firm-cheeked|prominentwrung-firm-cheeked"
    r"|lanternwrung-firm-cheeked|ironwrung-firm-cheeked|steelwrung-firm-cheeked|slackwrung-firm-cheeked"
    r"|bigsoaked-wet-cheeked|smallsoaked-wet-cheeked|longsoaked-wet-cheeked|shortsoaked-wet-cheeked"
    r"|squaresoaked-wet-cheeked|roundsoaked-wet-cheeked|pointedsoaked-wet-cheeked|strongsoaked-wet-cheeked"
    r"|weaksoaked-wet-cheeked|firmsoaked-wet-cheeked|broadsoaked-wet-cheeked|narrowsoaked-wet-cheeked"
    r"|heavysoaked-wet-cheeked|lightsoaked-wet-cheeked|thicksoaked-wet-cheeked|thinsoaked-wet-cheeked"
    r"|widesoaked-wet-cheeked|juttingsoaked-wet-cheeked|recedingsoaked-wet-cheeked|prominentsoaked-wet-cheeked"
    r"|lanternsoaked-wet-cheeked|ironsoaked-wet-cheeked|steelsoaked-wet-cheeked|slacksoaked-wet-cheeked"
    r"|bigwrung-hard-cheeked|smallwrung-hard-cheeked|longwrung-hard-cheeked|shortwrung-hard-cheeked"
    r"|squarewrung-hard-cheeked|roundwrung-hard-cheeked|pointedwrung-hard-cheeked|strongwrung-hard-cheeked"
    r"|weakwrung-hard-cheeked|firmwrung-hard-cheeked|broadwrung-hard-cheeked|narrowwrung-hard-cheeked"
    r"|heavywrung-hard-cheeked|lightwrung-hard-cheeked|thickwrung-hard-cheeked|thinwrung-hard-cheeked"
    r"|widewrung-hard-cheeked|juttingwrung-hard-cheeked|recedingwrung-hard-cheeked|prominentwrung-hard-cheeked"
    r"|lanternwrung-hard-cheeked|ironwrung-hard-cheeked|steelwrung-hard-cheeked|slackwrung-hard-cheeked"
    r"|bigsopping-wet-cheeked|smallsopping-wet-cheeked|longsopping-wet-cheeked|shortsopping-wet-cheeked"
    r"|squaresopping-wet-cheeked|roundsopping-wet-cheeked|pointedsopping-wet-cheeked|strongsopping-wet-cheeked"
    r"|weaksopping-wet-cheeked|firmsopping-wet-cheeked|broadsopping-wet-cheeked|narrowsopping-wet-cheeked"
    r"|heavysopping-wet-cheeked|lightsopping-wet-cheeked|thicksopping-wet-cheeked|thinsopping-wet-cheeked"
    r"|widesopping-wet-cheeked|juttingsopping-wet-cheeked|recedingsopping-wet-cheeked|prominentsopping-wet-cheeked"
    r"|lanternsopping-wet-cheeked|ironsopping-wet-cheeked|steelsopping-wet-cheeked|slacksopping-wet-cheeked"
    r"|bigwrung-stiff-cheeked|smallwrung-stiff-cheeked|longwrung-stiff-cheeked|shortwrung-stiff-cheeked"
    r"|squarewrung-stiff-cheeked|roundwrung-stiff-cheeked|pointedwrung-stiff-cheeked|strongwrung-stiff-cheeked"
    r"|weakwrung-stiff-cheeked|firmwrung-stiff-cheeked|broadwrung-stiff-cheeked|narrowwrung-stiff-cheeked"
    r"|heavywrung-stiff-cheeked|lightwrung-stiff-cheeked|thickwrung-stiff-cheeked|thinwrung-stiff-cheeked"
    r"|widewrung-stiff-cheeked|juttingwrung-stiff-cheeked|recedingwrung-stiff-cheeked|prominentwrung-stiff-cheeked"
    r"|lanternwrung-stiff-cheeked|ironwrung-stiff-cheeked|steelwrung-stiff-cheeked|slackwrung-stiff-cheeked"
    r"|bigdrenched-wet-cheeked|smalldrenched-wet-cheeked|longdrenched-wet-cheeked|shortdrenched-wet-cheeked"
    r"|squaredrenched-wet-cheeked|rounddrenched-wet-cheeked|pointeddrenched-wet-cheeked|strongdrenched-wet-cheeked"
    r"|weakdrenched-wet-cheeked|firmdrenched-wet-cheeked|broaddrenched-wet-cheeked|narrowdrenched-wet-cheeked"
    r"|heavydrenched-wet-cheeked|lightdrenched-wet-cheeked|thickdrenched-wet-cheeked|thindrenched-wet-cheeked"
    r"|widedrenched-wet-cheeked|juttingdrenched-wet-cheeked|recedingdrenched-wet-cheeked|prominentdrenched-wet-cheeked"
    r"|lanterndrenched-wet-cheeked|irondrenched-wet-cheeked|steeldrenched-wet-cheeked|slackdrenched-wet-cheeked"
    r"|bigwrung-rigid-cheeked|smallwrung-rigid-cheeked|longwrung-rigid-cheeked|shortwrung-rigid-cheeked"
    r"|squarewrung-rigid-cheeked|roundwrung-rigid-cheeked|pointedwrung-rigid-cheeked|strongwrung-rigid-cheeked"
    r"|weakwrung-rigid-cheeked|firmwrung-rigid-cheeked|broadwrung-rigid-cheeked|narrowwrung-rigid-cheeked"
    r"|heavywrung-rigid-cheeked|lightwrung-rigid-cheeked|thickwrung-rigid-cheeked|thinwrung-rigid-cheeked"
    r"|widewrung-rigid-cheeked|juttingwrung-rigid-cheeked|recedingwrung-rigid-cheeked|prominentwrung-rigid-cheeked"
    r"|lanternwrung-rigid-cheeked|ironwrung-rigid-cheeked|steelwrung-rigid-cheeked|slackwrung-rigid-cheeked"
    r"|bigsopping-through-cheeked|smallsopping-through-cheeked|longsopping-through-cheeked|shortsopping-through-cheeked"
    r"|squaresopping-through-cheeked|roundsopping-through-cheeked|pointedsopping-through-cheeked|strongsopping-through-cheeked"
    r"|weaksopping-through-cheeked|firmsopping-through-cheeked|broadsopping-through-cheeked|narrowsopping-through-cheeked"
    r"|heavysopping-through-cheeked|lightsopping-through-cheeked|thicksopping-through-cheeked|thinsopping-through-cheeked"
    r"|widesopping-through-cheeked|juttingsopping-through-cheeked|recedingsopping-through-cheeked|prominentsopping-through-cheeked"
    r"|lanternsopping-through-cheeked|ironsopping-through-cheeked|steelsopping-through-cheeked|slacksopping-through-cheeked"
    r"|bigwrung-damp-cheeked|smallwrung-damp-cheeked|longwrung-damp-cheeked|shortwrung-damp-cheeked"
    r"|squarewrung-damp-cheeked|roundwrung-damp-cheeked|pointedwrung-damp-cheeked|strongwrung-damp-cheeked"
    r"|weakwrung-damp-cheeked|firmwrung-damp-cheeked|broadwrung-damp-cheeked|narrowwrung-damp-cheeked"
    r"|heavywrung-damp-cheeked|lightwrung-damp-cheeked|thickwrung-damp-cheeked|thinwrung-damp-cheeked"
    r"|widewrung-damp-cheeked|juttingwrung-damp-cheeked|recedingwrung-damp-cheeked|prominentwrung-damp-cheeked"
    r"|lanternwrung-damp-cheeked|ironwrung-damp-cheeked|steelwrung-damp-cheeked|slackwrung-damp-cheeked"
    r"|bigsodden-wet-cheeked|smallsodden-wet-cheeked|longsodden-wet-cheeked|shortsodden-wet-cheeked"
    r"|squaresodden-wet-cheeked|roundsodden-wet-cheeked|pointedsodden-wet-cheeked|strongsodden-wet-cheeked"
    r"|weaksodden-wet-cheeked|firmsodden-wet-cheeked|broadsodden-wet-cheeked|narrowsodden-wet-cheeked"
    r"|heavysodden-wet-cheeked|lightsodden-wet-cheeked|thicksodden-wet-cheeked|thinsodden-wet-cheeked"
    r"|widesodden-wet-cheeked|juttingsodden-wet-cheeked|recedingsodden-wet-cheeked|prominentsodden-wet-cheeked"
    r"|lanternsodden-wet-cheeked|ironsodden-wet-cheeked|steelsodden-wet-cheeked|slacksodden-wet-cheeked"
    r"|bigwrung-moist-cheeked|smallwrung-moist-cheeked|longwrung-moist-cheeked|shortwrung-moist-cheeked"
    r"|squarewrung-moist-cheeked|roundwrung-moist-cheeked|pointedwrung-moist-cheeked|strongwrung-moist-cheeked"
    r"|weakwrung-moist-cheeked|firmwrung-moist-cheeked|broadwrung-moist-cheeked|narrowwrung-moist-cheeked"
    r"|heavywrung-moist-cheeked|lightwrung-moist-cheeked|thickwrung-moist-cheeked|thinwrung-moist-cheeked"
    r"|widewrung-moist-cheeked|juttingwrung-moist-cheeked|recedingwrung-moist-cheeked|prominentwrung-moist-cheeked"
    r"|lanternwrung-moist-cheeked|ironwrung-moist-cheeked|steelwrung-moist-cheeked|slackwrung-moist-cheeked"
    r"|bigsaturated-wet-cheeked|smallsaturated-wet-cheeked|longsaturated-wet-cheeked|shortsaturated-wet-cheeked"
    r"|squaresaturated-wet-cheeked|roundsaturated-wet-cheeked|pointedsaturated-wet-cheeked|strongsaturated-wet-cheeked"
    r"|weaksaturated-wet-cheeked|firmsaturated-wet-cheeked|broadsaturated-wet-cheeked|narrowsaturated-wet-cheeked"
    r"|heavysaturated-wet-cheeked|lightsaturated-wet-cheeked|thicksaturated-wet-cheeked|thinsaturated-wet-cheeked"
    r"|widesaturated-wet-cheeked|juttingsaturated-wet-cheeked|recedingsaturated-wet-cheeked|prominentsaturated-wet-cheeked"
    r"|lanternsaturated-wet-cheeked|ironsaturated-wet-cheeked|steelsaturated-wet-cheeked|slacksaturated-wet-cheeked"
    r"|bigwrung-soggy-cheeked|smallwrung-soggy-cheeked|longwrung-soggy-cheeked|shortwrung-soggy-cheeked"
    r"|squarewrung-soggy-cheeked|roundwrung-soggy-cheeked|pointedwrung-soggy-cheeked|strongwrung-soggy-cheeked"
    r"|weakwrung-soggy-cheeked|firmwrung-soggy-cheeked|broadwrung-soggy-cheeked|narrowwrung-soggy-cheeked"
    r"|heavywrung-soggy-cheeked|lightwrung-soggy-cheeked|thickwrung-soggy-cheeked|thinwrung-soggy-cheeked"
    r"|widewrung-soggy-cheeked|juttingwrung-soggy-cheeked|recedingwrung-soggy-cheeked|prominentwrung-soggy-cheeked"
    r"|lanternwrung-soggy-cheeked|ironwrung-soggy-cheeked|steelwrung-soggy-cheeked|slackwrung-soggy-cheeked"
    r"|bigwaterlogged-wet-cheeked|smallwaterlogged-wet-cheeked|longwaterlogged-wet-cheeked|shortwaterlogged-wet-cheeked"
    r"|squarewaterlogged-wet-cheeked|roundwaterlogged-wet-cheeked|pointedwaterlogged-wet-cheeked|strongwaterlogged-wet-cheeked"
    r"|weakwaterlogged-wet-cheeked|firmwaterlogged-wet-cheeked|broadwaterlogged-wet-cheeked|narrowwaterlogged-wet-cheeked"
    r"|heavywaterlogged-wet-cheeked|lightwaterlogged-wet-cheeked|thickwaterlogged-wet-cheeked|thinwaterlogged-wet-cheeked"
    r"|widewaterlogged-wet-cheeked|juttingwaterlogged-wet-cheeked|recedingwaterlogged-wet-cheeked|prominentwaterlogged-wet-cheeked"
    r"|lanternwaterlogged-wet-cheeked|ironwaterlogged-wet-cheeked|steelwaterlogged-wet-cheeked|slackwaterlogged-wet-cheeked"
    r"|bigwrung-saturated-cheeked|smallwrung-saturated-cheeked|longwrung-saturated-cheeked|shortwrung-saturated-cheeked"
    r"|squarewrung-saturated-cheeked|roundwrung-saturated-cheeked|pointedwrung-saturated-cheeked|strongwrung-saturated-cheeked"
    r"|weakwrung-saturated-cheeked|firmwrung-saturated-cheeked|broadwrung-saturated-cheeked|narrowwrung-saturated-cheeked"
    r"|heavywrung-saturated-cheeked|lightwrung-saturated-cheeked|thickwrung-saturated-cheeked|thinwrung-saturated-cheeked"
    r"|widewrung-saturated-cheeked|juttingwrung-saturated-cheeked|recedingwrung-saturated-cheeked|prominentwrung-saturated-cheeked"
    r"|lanternwrung-saturated-cheeked|ironwrung-saturated-cheeked|steelwrung-saturated-cheeked|slackwrung-saturated-cheeked"
    r"|bigwet-through-cheeked|smallwet-through-cheeked|longwet-through-cheeked|shortwet-through-cheeked"
    r"|squarewet-through-cheeked|roundwet-through-cheeked|pointedwet-through-cheeked|strongwet-through-cheeked"
    r"|weakwet-through-cheeked|firmwet-through-cheeked|broadwet-through-cheeked|narrowwet-through-cheeked"
    r"|heavywet-through-cheeked|lightwet-through-cheeked|thickwet-through-cheeked|thinwet-through-cheeked"
    r"|widewet-through-cheeked|juttingwet-through-cheeked|recedingwet-through-cheeked|prominentwet-through-cheeked"
    r"|lanternwet-through-cheeked|ironwet-through-cheeked|steelwet-through-cheeked|slackwet-through-cheeked"
    r"|bigwrung-waterlogged-cheeked|smallwrung-waterlogged-cheeked|longwrung-waterlogged-cheeked|shortwrung-waterlogged-cheeked"
    r"|squarewrung-waterlogged-cheeked|roundwrung-waterlogged-cheeked|pointedwrung-waterlogged-cheeked|strongwrung-waterlogged-cheeked"
    r"|weakwrung-waterlogged-cheeked|firmwrung-waterlogged-cheeked|broadwrung-waterlogged-cheeked|narrowwrung-waterlogged-cheeked"
    r"|heavywrung-waterlogged-cheeked|lightwrung-waterlogged-cheeked|thickwrung-waterlogged-cheeked|thinwrung-waterlogged-cheeked"
    r"|widewrung-waterlogged-cheeked|juttingwrung-waterlogged-cheeked|recedingwrung-waterlogged-cheeked|prominentwrung-waterlogged-cheeked"
    r"|lanternwrung-waterlogged-cheeked|ironwrung-waterlogged-cheeked|steelwrung-waterlogged-cheeked|slackwrung-waterlogged-cheeked"
    r"|bigdrenched-through-cheeked|smalldrenched-through-cheeked|longdrenched-through-cheeked|shortdrenched-through-cheeked"
    r"|squaredrenched-through-cheeked|rounddrenched-through-cheeked|pointeddrenched-through-cheeked|strongdrenched-through-cheeked"
    r"|weakdrenched-through-cheeked|firmdrenched-through-cheeked|broaddrenched-through-cheeked|narrowdrenched-through-cheeked"
    r"|heavydrenched-through-cheeked|lightdrenched-through-cheeked|thickdrenched-through-cheeked|thindrenched-through-cheeked"
    r"|widedrenched-through-cheeked|juttingdrenched-through-cheeked|recedingdrenched-through-cheeked|prominentdrenched-through-cheeked"
    r"|lanterndrenched-through-cheeked|irondrenched-through-cheeked|steeldrenched-through-cheeked|slackdrenched-through-cheeked"
    r"|bigwrung-wet-through-cheeked|smallwrung-wet-through-cheeked|longwrung-wet-through-cheeked|shortwrung-wet-through-cheeked"
    r"|squarewrung-wet-through-cheeked|roundwrung-wet-through-cheeked|pointedwrung-wet-through-cheeked|strongwrung-wet-through-cheeked"
    r"|weakwrung-wet-through-cheeked|firmwrung-wet-through-cheeked|broadwrung-wet-through-cheeked|narrowwrung-wet-through-cheeked"
    r"|heavywrung-wet-through-cheeked|lightwrung-wet-through-cheeked|thickwrung-wet-through-cheeked|thinwrung-wet-through-cheeked"
    r"|widewrung-wet-through-cheeked|juttingwrung-wet-through-cheeked|recedingwrung-wet-through-cheeked|prominentwrung-wet-through-cheeked"
    r"|lanternwrung-wet-through-cheeked|ironwrung-wet-through-cheeked|steelwrung-wet-through-cheeked|slackwrung-wet-through-cheeked"
    r"|bigwrung-drenched-through-cheeked|smallwrung-drenched-through-cheeked|longwrung-drenched-through-cheeked|shortwrung-drenched-through-cheeked"
    r"|squarewrung-drenched-through-cheeked|roundwrung-drenched-through-cheeked|pointedwrung-drenched-through-cheeked|strongwrung-drenched-through-cheeked"
    r"|weakwrung-drenched-through-cheeked|firmwrung-drenched-through-cheeked|broadwrung-drenched-through-cheeked|narrowwrung-drenched-through-cheeked"
    r"|heavywrung-drenched-through-cheeked|lightwrung-drenched-through-cheeked|thickwrung-drenched-through-cheeked|thinwrung-drenched-through-cheeked"
    r"|widewrung-drenched-through-cheeked|juttingwrung-drenched-through-cheeked|recedingwrung-drenched-through-cheeked|prominentwrung-drenched-through-cheeked"
    r"|lanternwrung-drenched-through-cheeked|ironwrung-drenched-through-cheeked|steelwrung-drenched-through-cheeked|slackwrung-drenched-through-cheeked"
    r"|bigwrung-soaked-through-cheeked|smallwrung-soaked-through-cheeked|longwrung-soaked-through-cheeked|shortwrung-soaked-through-cheeked"
    r"|squarewrung-soaked-through-cheeked|roundwrung-soaked-through-cheeked|pointedwrung-soaked-through-cheeked|strongwrung-soaked-through-cheeked"
    r"|weakwrung-soaked-through-cheeked|firmwrung-soaked-through-cheeked|broadwrung-soaked-through-cheeked|narrowwrung-soaked-through-cheeked"
    r"|heavywrung-soaked-through-cheeked|lightwrung-soaked-through-cheeked|thickwrung-soaked-through-cheeked|thinwrung-soaked-through-cheeked"
    r"|widewrung-soaked-through-cheeked|juttingwrung-soaked-through-cheeked|recedingwrung-soaked-through-cheeked|prominentwrung-soaked-through-cheeked"
    r"|lanternwrung-soaked-through-cheeked|ironwrung-soaked-through-cheeked|steelwrung-soaked-through-cheeked|slackwrung-soaked-through-cheeked"
    r"|bigwrung-saturated-through-cheeked|smallwrung-saturated-through-cheeked|longwrung-saturated-through-cheeked|shortwrung-saturated-through-cheeked"
    r"|squarewrung-saturated-through-cheeked|roundwrung-saturated-through-cheeked|pointedwrung-saturated-through-cheeked|strongwrung-saturated-through-cheeked"
    r"|weakwrung-saturated-through-cheeked|firmwrung-saturated-through-cheeked|broadwrung-saturated-through-cheeked|narrowwrung-saturated-through-cheeked"
    r"|heavywrung-saturated-through-cheeked|lightwrung-saturated-through-cheeked|thickwrung-saturated-through-cheeked|thinwrung-saturated-through-cheeked"
    r"|widewrung-saturated-through-cheeked|juttingwrung-saturated-through-cheeked|recedingwrung-saturated-through-cheeked|prominentwrung-saturated-through-cheeked"
    r"|lanternwrung-saturated-through-cheeked|ironwrung-saturated-through-cheeked|steelwrung-saturated-through-cheeked|slackwrung-saturated-through-cheeked"
    r"|bigwrung-soggy-through-cheeked|smallwrung-soggy-through-cheeked|longwrung-soggy-through-cheeked|shortwrung-soggy-through-cheeked"
    r"|squarewrung-soggy-through-cheeked|roundwrung-soggy-through-cheeked|pointedwrung-soggy-through-cheeked|strongwrung-soggy-through-cheeked"
    r"|weakwrung-soggy-through-cheeked|firmwrung-soggy-through-cheeked|broadwrung-soggy-through-cheeked|narrowwrung-soggy-through-cheeked"
    r"|heavywrung-soggy-through-cheeked|lightwrung-soggy-through-cheeked|thickwrung-soggy-through-cheeked|thinwrung-soggy-through-cheeked"
    r"|widewrung-soggy-through-cheeked|juttingwrung-soggy-through-cheeked|recedingwrung-soggy-through-cheeked|prominentwrung-soggy-through-cheeked"
    r"|lanternwrung-soggy-through-cheeked|ironwrung-soggy-through-cheeked|steelwrung-soggy-through-cheeked|slackwrung-soggy-through-cheeked"
    r"|bigwrung-damp-through-cheeked|smallwrung-damp-through-cheeked|longwrung-damp-through-cheeked|shortwrung-damp-through-cheeked"
    r"|squarewrung-damp-through-cheeked|roundwrung-damp-through-cheeked|pointedwrung-damp-through-cheeked|strongwrung-damp-through-cheeked"
    r"|weakwrung-damp-through-cheeked|firmwrung-damp-through-cheeked|broadwrung-damp-through-cheeked|narrowwrung-damp-through-cheeked"
    r"|heavywrung-damp-through-cheeked|lightwrung-damp-through-cheeked|thickwrung-damp-through-cheeked|thinwrung-damp-through-cheeked"
    r"|widewrung-damp-through-cheeked|juttingwrung-damp-through-cheeked|recedingwrung-damp-through-cheeked|prominentwrung-damp-through-cheeked"
    r"|lanternwrung-damp-through-cheeked|ironwrung-damp-through-cheeked|steelwrung-damp-through-cheeked|slackwrung-damp-through-cheeked"
    r"|bigwrung-moist-through-cheeked|smallwrung-moist-through-cheeked|longwrung-moist-through-cheeked|shortwrung-moist-through-cheeked"
    r"|squarewrung-moist-through-cheeked|roundwrung-moist-through-cheeked|pointedwrung-moist-through-cheeked|strongwrung-moist-through-cheeked"
    r"|weakwrung-moist-through-cheeked|firmwrung-moist-through-cheeked|broadwrung-moist-through-cheeked|narrowwrung-moist-through-cheeked"
    r"|heavywrung-moist-through-cheeked|lightwrung-moist-through-cheeked|thickwrung-moist-through-cheeked|thinwrung-moist-through-cheeked"
    r"|widewrung-moist-through-cheeked|juttingwrung-moist-through-cheeked|recedingwrung-moist-through-cheeked|prominentwrung-moist-through-cheeked"
        r"|lanternwrung-moist-through-cheeked|ironwrung-moist-through-cheeked|steelwrung-moist-through-cheeked|slackwrung-moist-through-cheeked"
    r"|bigwrung-sopping-through-cheeked|smallwrung-sopping-through-cheeked|longwrung-sopping-through-cheeked|shortwrung-sopping-through-cheeked"
    r"|squarewrung-sopping-through-cheeked|roundwrung-sopping-through-cheeked|pointedwrung-sopping-through-cheeked|strongwrung-sopping-through-cheeked"
    r"|weakwrung-sopping-through-cheeked|firmwrung-sopping-through-cheeked|broadwrung-sopping-through-cheeked|narrowwrung-sopping-through-cheeked"
    r"|heavywrung-sopping-through-cheeked|lightwrung-sopping-through-cheeked|thickwrung-sopping-through-cheeked|thinwrung-sopping-through-cheeked"
    r"|widewrung-sopping-through-cheeked|juttingwrung-sopping-through-cheeked|recedingwrung-sopping-through-cheeked|prominentwrung-sopping-through-cheeked"
    r"|lanternwrung-sopping-through-cheeked|ironwrung-sopping-through-cheeked|steelwrung-sopping-through-cheeked|slackwrung-sopping-through-cheeked"
    r"|bigwrung-sodden-through-cheeked|smallwrung-sodden-through-cheeked|longwrung-sodden-through-cheeked|shortwrung-sodden-through-cheeked"
    r"|squarewrung-sodden-through-cheeked|roundwrung-sodden-through-cheeked|pointedwrung-sodden-through-cheeked|strongwrung-sodden-through-cheeked"
    r"|weakwrung-sodden-through-cheeked|firmwrung-sodden-through-cheeked|broadwrung-sodden-through-cheeked|narrowwrung-sodden-through-cheeked"
    r"|heavywrung-sodden-through-cheeked|lightwrung-sodden-through-cheeked|thickwrung-sodden-through-cheeked|thinwrung-sodden-through-cheeked"
    r"|widewrung-sodden-through-cheeked|juttingwrung-sodden-through-cheeked|recedingwrung-sodden-through-cheeked|prominentwrung-sodden-through-cheeked"
    r"|lanternwrung-sodden-through-cheeked|ironwrung-sodden-through-cheeked|steelwrung-sodden-through-cheeked|slackwrung-sodden-through-cheeked"
    r"|bigwrung-soaking-through-cheeked|smallwrung-soaking-through-cheeked|longwrung-soaking-through-cheeked|shortwrung-soaking-through-cheeked"
    r"|squarewrung-soaking-through-cheeked|roundwrung-soaking-through-cheeked|pointedwrung-soaking-through-cheeked|strongwrung-soaking-through-cheeked"
    r"|weakwrung-soaking-through-cheeked|firmwrung-soaking-through-cheeked|broadwrung-soaking-through-cheeked|narrowwrung-soaking-through-cheeked"
    r"|heavywrung-soaking-through-cheeked|lightwrung-soaking-through-cheeked|thickwrung-soaking-through-cheeked|thinwrung-soaking-through-cheeked"
    r"|widewrung-soaking-through-cheeked|juttingwrung-soaking-through-cheeked|recedingwrung-soaking-through-cheeked|prominentwrung-soaking-through-cheeked"
    r"|lanternwrung-soaking-through-cheeked|ironwrung-soaking-through-cheeked|steelwrung-soaking-through-cheeked|slackwrung-soaking-through-cheeked"
    r"|bigwrung-dripping-through-cheeked|smallwrung-dripping-through-cheeked|longwrung-dripping-through-cheeked|shortwrung-dripping-through-cheeked"
    r"|squarewrung-dripping-through-cheeked|roundwrung-dripping-through-cheeked|pointedwrung-dripping-through-cheeked|strongwrung-dripping-through-cheeked"
    r"|weakwrung-dripping-through-cheeked|firmwrung-dripping-through-cheeked|broadwrung-dripping-through-cheeked|narrowwrung-dripping-through-cheeked"
    r"|heavywrung-dripping-through-cheeked|lightwrung-dripping-through-cheeked|thickwrung-dripping-through-cheeked|thinwrung-dripping-through-cheeked"
    r"|widewrung-dripping-through-cheeked|juttingwrung-dripping-through-cheeked|recedingwrung-dripping-through-cheeked|prominentwrung-dripping-through-cheeked"
    r"|lanternwrung-dripping-through-cheeked|ironwrung-dripping-through-cheeked|steelwrung-dripping-through-cheeked|slackwrung-dripping-through-cheeked"
    r"|bigwrung-streaming-through-cheeked|smallwrung-streaming-through-cheeked|longwrung-streaming-through-cheeked|shortwrung-streaming-through-cheeked"
    r"|squarewrung-streaming-through-cheeked|roundwrung-streaming-through-cheeked|pointedwrung-streaming-through-cheeked|strongwrung-streaming-through-cheeked"
    r"|weakwrung-streaming-through-cheeked|firmwrung-streaming-through-cheeked|broadwrung-streaming-through-cheeked|narrowwrung-streaming-through-cheeked"
    r"|heavywrung-streaming-through-cheeked|lightwrung-streaming-through-cheeked|thickwrung-streaming-through-cheeked|thinwrung-streaming-through-cheeked"
    r"|widewrung-streaming-through-cheeked|juttingwrung-streaming-through-cheeked|recedingwrung-streaming-through-cheeked|prominentwrung-streaming-through-cheeked"
    r"|lanternwrung-streaming-through-cheeked|ironwrung-streaming-through-cheeked|steelwrung-streaming-through-cheeked|slackwrung-streaming-through-cheeked"
    r"|bigwrung-waterlogged-through-cheeked|smallwrung-waterlogged-through-cheeked|longwrung-waterlogged-through-cheeked|shortwrung-waterlogged-through-cheeked"
    r"|squarewrung-waterlogged-through-cheeked|roundwrung-waterlogged-through-cheeked|pointedwrung-waterlogged-through-cheeked|strongwrung-waterlogged-through-cheeked"
    r"|weakwrung-waterlogged-through-cheeked|firmwrung-waterlogged-through-cheeked|broadwrung-waterlogged-through-cheeked|narrowwrung-waterlogged-through-cheeked"
    r"|heavywrung-waterlogged-through-cheeked|lightwrung-waterlogged-through-cheeked|thickwrung-waterlogged-through-cheeked|thinwrung-waterlogged-through-cheeked"
    r"|widewrung-waterlogged-through-cheeked|juttingwrung-waterlogged-through-cheeked|recedingwrung-waterlogged-through-cheeked|prominentwrung-waterlogged-through-cheeked"
    r"|lanternwrung-waterlogged-through-cheeked|ironwrung-waterlogged-through-cheeked|steelwrung-waterlogged-through-cheeked|slackwrung-waterlogged-through-cheeked)\s+)?"
    r"(?:(?:severity\s+)?(?:score|rating)|severity)\b"
    r"|\bcvss\s*[:=]?\s*[\(\[]?\s*(\d{1,2}(?:\.\d)?)\b"
    r"|\bseverity\s+(?:score|rating)\s+(?:of|is)\s*"
    r"(\d{1,2}(?:\.\d)?)\b"
    r"|\bseverity(?:\s+(?:level|rating))?\s*[:=]\s*(\d{1,2}(?:\.\d)?)\b",
    re.IGNORECASE,
)


def _cvss_band(score: float) -> str:
    if score >= 9.0:
        return "critical"
    if score >= 7.0:
        return "high"
    if score >= 4.0:
        return "medium"
    if score > 0.0:
        return "low"
    return "none"


# The numbered severity scale states its band by position
# (sev1 is the top of the scale, sev4 the bottom): "sev1
# incident" and "sev-2 alert" recorded no severity at all.
# Only the explicit "sev" forms count — a bare number or a
# priority ("p1", "low priority") is triage urgency, not
# severity, and stays unrecorded like the level forms above.
_SEV_LEVEL_RE = re.compile(
    r"\bsev(?:erity)?\s*[- ]?([1-4])(?!\.\d)\b"
    # The same numbered scale spelled with its level word
    # ("severity level 2", "severity rating 4", "sev level
    # 1", "severity level: 3") states the scale position
    # just as plainly; with only the bare sev forms listed,
    # the level forms recorded none — or, with a colon, the
    # CVSS score band below, the opposite end of the scale.
    # The bare colon form ("severity: 1") stays a score.
    r"|\bsev(?:erity)?\s+(?:level|rating)\s*[:=]?\s*([1-4])(?!\.\d)\b",
    re.IGNORECASE,
)
_SEV_BANDS = {"1": "critical", "2": "high", "3": "medium", "4": "low"}

# Impact and risk labels state the same level under their own
# noun ("impact: critical", "risk: high", "threat level
# severe" recorded none). The same holds for the criticality
# and danger-level labels ("criticality: high", "danger
# level high" recorded none), while an urgency or priority
# label stays triage urgency, not severity. And the everyday
# level words name
# the band on the finding itself ("a severe issue", "a major
# incident", "a minor bug", "a blocker bug", "a negligible
# risk" all recorded none). The words map to the band they
# name; the negation guards mirror the level forms above, so
# "not a severe issue" still states no level.
_WORD_LEVELS = {
    "catastrophic": "critical",
    "blocker": "critical",
    "severe": "high",
    "major": "high",
    "minor": "low",
    "trivial": "low",
    "cosmetic": "low",
    "negligible": "low",
    "insignificant": "low",
}
_WORD_LEVEL = "(" + "|".join(_WORD_LEVELS) + ")"
# The same labels spelled with their rating word ("risk
# rating: high", "threat rating: severe") state the level
# just as plainly as the level forms; with only "level"
# allowed after the label they recorded none. An urgency or
# priority rating stays triage urgency, not severity. The
# bare threat/danger labels state it too ("threat: high",
# "danger is critical"), just as the bare impact/risk/
# criticality labels already did; requiring a level/rating
# suffix after threat/danger alone recorded none, while a
# threat actor or danger zone names no level. The overall/
# final rating and assessment labels and the bare
# classification label state it the same way ("overall
# rating: high", "final rating: critical", "final
# assessment: high", "classification: high" recorded none),
# while an urgency or priority rating stays triage urgency
# and a classification naming no level ("classification:
# confidential") states none. The severity grade and
# severity classification spellings ride _SEV_NOUNS above.
# The bare overall/final labels and the grade label state
# it the same way ("overall: high", "final: critical",
# "grade: high", "risk grade: high", "final grade: high"
# recorded none), while a label naming no level ("overall:
# confidential", "grade: a") and the likelihood/confidence
# axes state none. The bare rating/assessment/level labels
# state it the same way ("rating: high", "assessment:
# critical", "level: severe" recorded none), while a
# priority/urgency/confidence/likelihood rating or level
# stays its own axis and a label naming no level states
# none; the lookbehinds keep those axes from matching
# through their trailing rating/level word. The bare
# score/band/category/tier/class labels state it the same
# way ("score: high", "band: high", "category: critical",
# "tier: severe", "class: low" recorded none), while a
# priority/urgency/confidence/likelihood score, band,
# category, tier or class stays its own axis and a label
# naming no level ("score: 9", "tier: gold", "class: a")
# states none. The bare verdict/outcome/conclusion/
# determination/disposition/rank/ranking labels state it
# the same way ("verdict: critical", "outcome: high",
# "conclusion: critical", "rank: high" recorded none),
# while a priority/urgency/confidence/likelihood verdict,
# outcome, conclusion or rank stays its own axis and a
# label naming no level ("verdict: approved", "outcome:
# passed", "rank: 3") states none. The bare finding/result/
# evaluation/judgement/judgment/appraisal/grading/scoring/
# designation/label/importance/significance/magnitude/
# extent/degree/scale/exposure labels state it the same way
# ("finding: high", "result: critical", "evaluation: high",
# "magnitude: high" recorded none), while a priority/
# urgency/confidence/likelihood finding, result, evaluation
# or magnitude stays its own axis and a label naming no
# level ("finding: confirmed", "result: passed", "label:
# confidential", "scale: 9") states none. The bare
# seriousness/gravity/consequence/harm/damage/hazard/peril/
# concern/warning/alarm/problem/incident/vulnerability/
# weakness/flaw/defect/fault/menace labels state it the same
# way ("seriousness: high", "gravity: critical", "harm:
# high", "hazard: severe" recorded none), while a priority/
# urgency/confidence/likelihood seriousness, gravity, harm
# or warning stays its own axis and a label naming no level
# ("seriousness: confirmed", "gravity: zero", "harm: none",
# "warning: issued", "incident: closed") states none. The
# bare weight/intensity/effect labels state it the same way
# ("weight: high", "intensity: critical", "effect: high"
# recorded none), while sensitivity is its own axis and
# stays unrecorded — bare ("sensitivity: high") and through
# a trailing rating/level/weight word ("sensitivity rating:
# high" recorded high) — as do the priority/urgency/
# confidence/likelihood axes and labels naming no level
# ("weight: 9", "weight: heavy"). The bare potency/strength/
# force/pressure/criticalness/dangerousness/harmfulness/
# destructiveness/lethality/toxicity/virulence/acuity labels
# state it the same way ("potency: high", "strength:
# critical", "lethality: high" recorded none), while the
# sensitivity/priority/urgency/confidence/likelihood axes and
# labels naming no level ("potency: 9", "strength: strong")
# state none.
# The bare depth/reach/spread/salience labels state it the
# same way ("depth: high", "reach: critical", "spread:
# high", "salience: high" recorded none): depth, reach and
# spread name the extent of the impact, as extent/scale/
# exposure already do, and salience names its significance,
# as significance/importance already do. The sensitivity/
# priority/urgency/confidence/likelihood axes and labels
# naming no level ("depth: deep", "reach: wide", "spread:
# broad", "salience: prominent") state none.
# The bare scope/breadth/amplitude/prominence labels state
# it the same way ("scope: high", "breadth: critical",
# "amplitude: high", "prominence: high" recorded none):
# scope, breadth and amplitude name the extent of the
# impact, as extent/scale/depth/reach/spread already do,
# and prominence names its significance, as significance/
# importance/salience already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming no
# level ("scope: wide", "breadth: broad", "amplitude:
# large", "prominence: notable") state none.
# The bare width/range/volume/proportion/dimension labels
# state it the same way ("width: high", "range: critical",
# "volume: high", "proportion: high", "dimension: high"
# recorded none): they name the extent of the impact, as
# extent/scale/scope/breadth already do. The sensitivity/
# priority/urgency/confidence/likelihood axes and labels
# naming no level ("width: wide", "range: broad", "volume:
# large", "proportion: big", "dimension: 9") state none.
# The bare size/span/coverage/pervasiveness/influence labels
# state it the same way ("size: high", "span: critical",
# "coverage: high", "pervasiveness: high", "influence: high"
# recorded none): size, span, coverage and pervasiveness
# name the extent of the impact, as extent/scale/scope/
# breadth already do, and influence names its significance,
# as significance/importance/salience already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("size: large", "span: wide",
# "coverage: broad", "pervasiveness: widespread",
# "influence: notable") state none.
# The bare footprint/radius/perimeter/area/prevalence labels
# state it the same way ("footprint: high", "radius:
# critical", "perimeter: high", "area: high", "prevalence:
# high" recorded none): footprint, radius, perimeter and
# area name the extent of the impact, as extent/scale/scope/
# size already do, and prevalence names how widely it is
# spread, as spread/pervasiveness already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("footprint: large", "radius:
# wide", "perimeter: broad", "area: big", "prevalence:
# common") state none.
# The bare mass/quantity/amount/surface/frequency/incidence/
# visibility labels state it the same way ("mass: high",
# "quantity: critical", "amount: high", "surface: high",
# "frequency: high", "incidence: high", "visibility: high"
# recorded none): mass, quantity, amount and surface name
# the extent of the impact, as extent/scale/size/area
# already do, frequency and incidence name how often and
# widely it occurs, as prevalence/spread already do, and
# visibility names its prominence, as prominence/salience
# already do. The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("mass: large",
# "quantity: many", "amount: large", "surface: broad",
# "frequency: often", "incidence: common", "visibility:
# notable") state none.
# The bare heft/bulk/density/concentration/occurrence/
# regularity labels state it the same way ("heft: high",
# "bulk: critical", "density: high", "concentration: high",
# "occurrence: high", "regularity: high" recorded none):
# heft and bulk name the extent of the impact, as mass/
# quantity/amount already do, density and concentration
# how packed it is, as volume/proportion already do, and
# occurrence and regularity how often it happens, as
# frequency/incidence already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming no
# level ("heft: heavy", "bulk: large", "density: thick",
# "concentration: dense", "occurrence: common",
# "regularity: often") state none.
# The bare length/height/girth/thickness/recurrence/
# repetition labels state it the same way ("length: high",
# "height: critical", "girth: high", "thickness: high",
# "recurrence: high", "repetition: high" recorded none):
# length, height, girth and thickness name the extent of
# the impact, as width/depth/dimension already do, and
# recurrence and repetition how often it happens, as
# frequency/occurrence already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming no
# level ("length: long", "height: tall", "girth: wide",
# "thickness: thick", "recurrence: common", "repetition:
# often") state none.
# The bare compactness/saturation/persistence/duration/
# abundance labels state it the same way ("compactness:
# high", "saturation: critical", "persistence: high",
# "duration: high", "abundance: high" recorded none):
# compactness and saturation name how packed the impact
# is, as density/concentration already do, persistence
# and duration how long it lasts, as recurrence already
# does for how often, and abundance how much of it there
# is, as quantity/amount already do. The sensitivity/
# priority/urgency/confidence/likelihood axes and labels
# naming no level ("compactness: dense", "saturation:
# full", "persistence: lasting", "duration: long",
# "abundance: many") state none.
# The bare stretch/dominance/permanence/longevity/tenacity/
# solidity labels state it the same way ("stretch: high",
# "dominance: critical", "permanence: high", "longevity:
# high", "tenacity: high", "solidity: high" recorded none):
# stretch and dominance name the extent of the impact, as
# span/reach already do, permanence, longevity and tenacity
# how long it lasts, as persistence/duration already do, and
# solidity how firmly it is established, as strength already
# does. The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("stretch:
# wide", "dominance: total", "permanence: lasting",
# "longevity: long", "tenacity: strong", "solidity: firm")
# state none.
# The bare endurance/lifespan/hardiness/toughness/rigidity/
# stiffness/firmness/sturdiness labels state it the same way
# ("endurance: high", "lifespan: critical", "hardiness:
# high", "toughness: high", "rigidity: high", "stiffness:
# high", "firmness: high", "sturdiness: high" recorded
# none): endurance, lifespan and hardiness name how long it
# lasts, as persistence/duration/longevity already do, and
# toughness, rigidity, stiffness, firmness and sturdiness
# how firmly it is established, as strength/solidity
# already do. The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("endurance:
# lasting", "lifespan: long", "hardiness: hardy",
# "toughness: tough", "rigidity: rigid", "stiffness:
# stiff", "firmness: firm", "sturdiness: sturdy") state
# none.
# The bare resilience/robustness/ruggedness/soundness/
# durability/vigor/vitality/hardness labels state it the
# same way ("resilience: high", "robustness: critical",
# "durability: high" recorded none): resilience, robustness,
# ruggedness, soundness and durability name how firmly it
# is established, as toughness/sturdiness already do, and
# vigor, vitality and hardness how much force it carries,
# as strength/potency already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming no
# level ("resilience: resilient", "durability: durable",
# "hardness: hard") state none.
# The bare might/power/energy/momentum/drive/thrust labels
# state it the same way ("might: high", "power: critical",
# "momentum: high" recorded none): they name how much force
# it carries, as strength/potency/vigor already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("power: powerful",
# "energy: energetic") state none.
# The bare flexibility/elasticity/adaptability/versatility/
# extensibility/modularity/cohesion/simplicity/complexity
# labels state it the same way ("flexibility: high",
# "modularity: critical", "complexity: high" recorded
# none): they name the extent of the property, as
# scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming no
# level ("flexibility: flexible", "simplicity: simple")
# state none.
# The bare clarity/readability/maintainability/testability/
# portability/reusability/coupling labels state it the same
# way ("clarity: high", "maintainability: critical",
# "coupling: high" recorded none): they name the extent of
# the property, as scope/breadth already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("clarity: clear",
# "coupling: coupled") state none.
# The bare reliability/stability/scalability/efficiency/
# availability/consistency/accuracy labels state it the
# same way ("reliability: high", "stability: critical",
# "accuracy: high" recorded none): they name the extent
# of the property, as scope/breadth already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("reliability: reliable",
# "accuracy: accurate") state none.
# The bare precision/validity/correctness/interoperability/
# compatibility/usability/accessibility labels state it the
# same way ("precision: high", "validity: critical",
# "usability: high" recorded none): they name the extent
# of the property, as scope/breadth already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("precision: precise",
# "validity: valid") state none.
# The bare observability/traceability/auditability/
# recoverability/performance/throughput/latency/capacity/
# maturity/quality labels state it the same way
# ("observability: high", "recoverability: critical",
# "quality: high" recorded none): they name the extent
# of the property, as scope/breadth already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("observability:
# observable", "maturity: mature") state none.
# The bare dependability/safety/security/integrity/
# confidentiality/authenticity/accountability/
# nonrepudiation labels state it the same way
# ("dependability: high", "security: critical",
# "integrity: high" recorded none): they name the extent
# of the property, as scope/breadth already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("security: secure",
# "integrity: intact") state none.
# The bare privacy/anonymity/transparency/compliance
# labels state it the same way ("privacy: high",
# "transparency: critical" recorded none): they name the
# extent of the property, as scope/breadth already do.
# The sensitivity/priority/urgency/confidence/likelihood
# axes and labels naming no level ("privacy: private",
# "compliance: compliant") state none.
# The bare governance/assurance labels state it the same
# way ("governance: high", "assurance: critical" recorded
# none): they name the extent of the property, as
# scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("governance: governed",
# "assurance: assured") state none.
# The bare stewardship/oversight/supervision/monitoring/
# enforcement labels state it the same way
# ("stewardship: high", "oversight: critical",
# "enforcement: high" recorded none): they name the
# extent of the property, as scope/breadth already do.
# The sensitivity/priority/urgency/confidence/likelihood
# axes and labels naming no level ("stewardship:
# stewarded", "enforcement: enforced") state none.
# The bare custody/guardianship/administration/management/
# control/regulation/policy labels state it the same way
# ("custody: high", "control: critical", "policy: high"
# recorded none): they name the extent of the property,
# as scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("custody: custodial", "policy: adopted")
# state none.
# The bare ownership/possession/tenure/holding/retention/
# preservation/safeguarding/protection labels state it the
# same way ("ownership: high", "protection: critical"
# recorded none): they name the extent of the property,
# as scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("ownership: owned", "protection: protected")
# state none.
# The bare entitlement/access/authorization/permission/
# licensing/approval/consent/sanction labels state it the
# same way ("entitlement: high", "sanction: critical"
# recorded none): they name the extent of the property,
# as scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("entitlement: entitled", "sanction: sanctioned")
# state none.
# The bare authentication/identification/verification/
# validation/attestation/certification/accreditation/
# endorsement labels state it the same way
# ("authentication: high", "endorsement: critical"
# recorded none): they name the extent of the property,
# as scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("authentication: authenticated",
# "endorsement: endorsed") state none.
# The bare recognition/acceptance/admission/enrollment/
# registration/membership/affiliation/association labels
# state it the same way ("recognition: high",
# "association: critical" recorded none): they name the
# extent of the property, as scope/breadth already do.
# The sensitivity/priority/urgency/confidence/likelihood
# axes and labels naming no level ("recognition:
# recognized", "association: associated") state none.
# The bare inclusion/integration/incorporation/unification/
# consolidation/amalgamation/merger/combination labels
# state it the same way ("inclusion: high",
# "combination: critical" recorded none): they name the
# extent of the property, as scope/breadth already do.
# The sensitivity/priority/urgency/confidence/likelihood
# axes and labels naming no level ("inclusion:
# included", "combination: combined") state none.
# The bare participation/engagement/involvement/
# contribution/collaboration/cooperation/coordination/
# interaction labels state it the same way
# ("participation: high", "interaction: critical"
# recorded none): they name the extent of the property,
# as scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("participation: participated",
# "interaction: interacted") state none.
# The bare communication/connection/contact/dialogue/
# discussion/conversation/correspondence/messaging labels
# state it the same way ("communication: high",
# "messaging: critical" recorded none): they name the
# extent of the property, as scope/breadth already do.
# The sensitivity/priority/urgency/confidence/likelihood
# axes and labels naming no level ("communication:
# communicated", "messaging: messaged") state none.
# The bare exchange/transmission/reception/delivery/
# dispatch/receipt/acknowledgement/response labels state
# it the same way ("exchange: high", "response: critical"
# recorded none): they name the extent of the property,
# as scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("exchange: exchanged", "response: responded")
# state none.
# The bare outreach/notification/alerting/broadcast/
# publication/announcement/declaration/statement labels
# state it the same way ("outreach: high", "statement:
# critical" recorded none): they name the extent of the
# property, as scope/breadth already do. The sensitivity/
# priority/urgency/confidence/likelihood axes and labels
# naming no level ("outreach: outreached", "statement:
# stated") state none.
# The bare briefing/summary/report/memo/note/update/
# advisory/bulletin labels state it the same way
# ("briefing: high", "bulletin: critical" recorded
# none): they name the extent of the property, as
# scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("briefing: briefed", "bulletin: issued")
# state none.
# The bare circular/newsletter/digest/journal/log/record/
# archive/file labels state it the same way ("circular:
# high", "file: critical" recorded none): they name the
# extent of the property, as scope/breadth already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("circular: circulated",
# "file: filed") state none.
# The bare register/ledger/index/catalogue/inventory/
# directory/listing/roster labels state it the same way
# ("register: high", "roster: critical" recorded none):
# they name the extent of the property, as scope/breadth
# already do. The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("register:
# registered", "roster: listed") state none.
# The bare schedule/timetable/calendar/agenda/itinerary/
# table/chart/graph labels state it the same way
# ("schedule: high", "graph: critical" recorded none):
# they name the extent of the property, as scope/breadth
# already do. The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("schedule:
# scheduled", "graph: plotted") state none.
# The bare diagram/figure/sketch/drawing/illustration/
# blueprint/outline/layout labels state it the same way
# ("diagram: high", "layout: critical" recorded none):
# they name the extent of the property, as scope/breadth
# already do. The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("diagram:
# drawn", "layout: arranged") state none.
# The bare map/plan/scheme/design/model/prototype/mockup/
# wireframe labels state it the same way ("map: high",
# "wireframe: critical" recorded none): they name the
# extent of the property, as scope/breadth already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("map: drawn", "wireframe:
# framed") state none.
# The bare template/pattern/draft labels state it the same
# way ("template: high", "draft: critical" recorded none):
# they name the extent of the property, as scope/breadth
# already do. The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("template:
# shown", "draft: written") state none.
# The bare structure/framework/architecture/form/format/
# style labels state it the same way ("structure: high",
# "style: critical" recorded none): they name the extent
# of the property, as scope/breadth already do. The
# sensitivity/priority/urgency/confidence/likelihood axes
# and labels naming no level ("structure: shown", "style:
# plain") state none.
# The bare kind/type/nature/character/shape/mode/manner/
# genre/variant/version/edition labels state it the same
# way ("kind: high", "edition: critical" recorded none):
# they name the extent of the property, as scope/breadth
# already do. The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("kind:
# shown", "edition: plain") state none.
# The bare species/family/group/set/series/line labels
# state it the same way ("species: high", "line: critical"
# recorded none): they name the extent of the property, as
# scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming no
# level ("species: shown", "line: plain") state none.
# The bare breed/strain/clan/tribe/branch/stock labels
# state it the same way ("breed: high", "stock: critical"
# recorded none): they name the extent of the property, as
# scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming no
# level ("breed: shown", "stock: plain") state none.
# The bare race/lineage/pedigree/ancestry/descent/
# heritage labels state it the same way ("race: high",
# "heritage: critical" recorded none): they name the
# extent of the property, as scope/breadth already do.
# The sensitivity/priority/urgency/confidence/likelihood
# axes and labels naming no level ("race: shown",
# "heritage: plain") state none.
# The bare sort/variety/subtype/genus labels state it
# the same way ("sort: high", "genus: critical"
# recorded none): they name the extent of the property,
# as scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("sort: shown", "genus: plain") state none.
# The bare division/section/segment labels state it
# the same way ("division: high", "segment: critical"
# recorded none): they name the extent of the property,
# as scope/breadth already do. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels naming
# no level ("division: shown", "segment: plain") state
# none.
# The bare portion/part/piece/fragment/fraction labels
# state it the same way ("portion: high", "fraction:
# critical" recorded none): they name a part of the
# whole, the extent of the property, as scope/breadth
# already do. The sensitivity/priority/urgency/
# confidence/likelihood axes and labels naming no level
# ("portion: shown", "fraction: plain") state none.
# The bare percentage/percent/ratio/rate labels state
# it the same way ("percentage: high", "ratio: critical"
# recorded none): they name the proportion of the whole,
# the extent of the property, as fraction already does.
# The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level
# ("percentage: shown", "rate: plain") state none.
# The bare dose/serving/ration/allowance labels state
# it the same way ("dose: high", "allowance: critical"
# recorded none): they name a measured share of the
# whole, the extent of the property, as portion already
# does. The bare bit/morsel/scrap/shred/snippet/lump
# labels state it the same way ("bit: high", "lump:
# critical" recorded none): they name a small part of
# the whole, the extent of the property, as fragment
# already does. The sensitivity/priority/urgency/
# confidence/likelihood axes and labels naming no level
# ("dose: shown", "bit: plain") state none.
# The bare slice/share/quota/stake labels state it
# the same way ("slice: high", "stake: critical"
# recorded none): they name a measured share of the
# whole, the extent of the property, as portion
# already does. The bare component/element/unit/
# module/block/chunk labels state it the same way
# ("component: high", "chunk: critical" recorded
# none): they name a part of the whole, the extent
# of the property, as fragment already does. The
# sensitivity/priority/urgency/confidence/likelihood
# axes and labels naming no level ("slice: shown",
# "chunk: plain") state none.
# The bare crumb/grain/speck/drop/dash/pinch/trace/
# nugget/granule/pellet/bead labels state it the same
# way ("crumb: high", "bead: critical" recorded
# none): they name a tiny part of the whole, the extent
# of the property, as fragment already does. The bare
# wedge/hunk/clump/cluster/batch/lot/bunch/bundle/heap/
# pile/stack labels state it the same way ("wedge:
# high", "stack: critical" recorded none): they
# name a gathered part of the whole, the extent of the
# property, as fragment already does. The bare smidgen/
# iota/atom/particle/molecule labels state it the same
# way ("smidgen: high", "molecule: critical"
# recorded none): they name a minute part of the whole,
# the extent of the property, as fragment already does.
# The bare shard/sliver/splinter/flake/chip/shaving/
# paring/sawdust labels state it the same way
# ("shard: high", "sawdust: critical" recorded none):
# they name a tiny fragment of the whole, the extent
# of the property, as fragment already does. The bare
# mote/jot/whit/tittle/scintilla/modicum/trifle/
# soupcon labels state it the same way ("mote: high",
# "soupcon: critical" recorded none): they name a
# minute amount of the whole, the extent of the
# property, as fragment already does. The bare
# handful/fistful/mouthful/spoonful/cupful/helping/
# dribble/trickle/droplet/driblet labels state it the
# same way ("handful: high", "driblet: critical"
# recorded none): they name a small measured share
# of the whole, the extent of the property, as
# portion already does. The sensitivity/priority/
# urgency/confidence/likelihood axes and labels
# naming no level ("shard: shown", "handful: plain")
# state none. The bare sip/gulp/swallow/swig/draught/
# bite/nibble/taste/sample labels state it the same
# way ("sip: high", "sample: critical" recorded none):
# they name a small consumed share of the whole, the
# extent of the property, as portion already does.
# The bare dot/fleck/spot/freckle/glimmer/gleam/glint/
# spark/flash labels state it the same way ("dot:
# high", "flash: critical" recorded none): they name
# a tiny visible speck or glint of the whole, the
# extent of the property, as fragment already does.
# The bare remnant/residue/leftover/vestige/relic/
# remains/remainder/rest labels state it the same way
# ("remnant: high", "rest: critical" recorded none):
# they name a small remaining part of the whole, the
# extent of the property, as fragment already does.
# The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("sip:
# shown", "dot: plain", "remnant: shown") state none.
# The bare dab/dollop/blob/glob/gob/clod/wad/tuft/
# wisp labels state it the same way ("dab: high",
# "wisp: critical" recorded none): they name a small
# lump or dab of the whole, the extent of the
# property, as fragment already does. The bare whiff/
# sniff/puff/waft/scent/aroma/odor/odour/breath labels
# state it the same way ("whiff: high", "breath:
# critical" recorded none): they name a faint trace
# of the whole, the extent of the property, as
# fragment already does. The bare blot/smudge/smear/
# streak/stain/blemish/mark/scratch/nick labels state
# it the same way ("blot: high", "nick: critical"
# recorded none): they name a tiny mark on the whole,
# the extent of the property, as fragment already
# does. The sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level ("dab:
# shown", "whiff: plain", "blot: shown") state none.
# The bare whisper/murmur/rustle/hush/sigh/mumble/
# mutter/groan labels state it the same way
# ("whisper: high", "groan: critical" recorded
# none): they name a faint sound of the whole, the
# extent of the property, as fragment already
# does. The bare instant/moment/blink/jiffy/flicker/
# flutter/twinkle/heartbeat labels state it the
# same way ("instant: high", "heartbeat: critical"
# recorded none): they name a brief moment of the
# whole, the extent of the property, as fragment
# already does. The bare hint/tinge/touch/shade/
# suggestion/inkling/hunch/suspicion/glimpse/glance/
# peek/peep labels state it the same way ("hint:
# high", "peep: critical" recorded none): they
# name a faint hint of the whole, the extent of
# the property, as fragment already does. The
# bare gap/crack/crevice/slit/slot/vent/chink/
# fissure/rift/aperture labels state it the same
# way ("gap: high", "aperture: critical" recorded
# none): they name a small opening in the whole,
# the extent of the property, as fragment already
# does. The bare alley/lane/corridor/passage/
# channel/duct/shaft/tunnel/bore/hole labels state
# it the same way ("alley: high", "hole: critical"
# recorded none): they name a narrow passage in
# the whole, the extent of the property, as
# fragment already does. The bare film/sheet/coat/
# layer/veneer/skin/membrane/veil/shroud labels
# state it the same way ("film: high", "shroud:
# critical" recorded none): they name a thin layer
# of the whole, the extent of the property, as
# fragment already does. The bare cup/bowl/jar/pot/
# vessel/flask/bottle/crate/box/case labels state it
# the same way ("cup: high", "case: critical"
# recorded none): they name a container holding the
# whole, the extent of the property, as fragment
# already does. The bare cover/wrapper/wrapping/
# blanket/sheath/sleeve/casing/envelope/hood/lid/cap
# labels state it the same way ("cover: high",
# "cap: critical" recorded none): they name a
# cover or wrapping over the whole, the extent of
# the property, as fragment already does. The
# bare edge/rim/brim/verge/margin/border/fringe/
# hem/seam labels state it the same way ("edge:
# high", "border: critical" recorded none): they
# name the edge or border of the whole, the extent
# of the property, as fragment already does. The
# bare corner/tip/top/bottom/base/foot/head/tail/
# root/stem/trunk/leaf/petal/seed labels state it
# the same way ("corner: high", "seed: critical"
# recorded none): they name a part or extremity of
# the whole, the extent of the property, as
# fragment already does. The bare stone/rock/pebble/
# boulder/cliff/crag/peak/summit/ridge/slope labels
# state it the same way ("stone: high", "slope:
# critical" recorded none): they name a rock mass or
# raised ground, the extent of the property, as
# fragment already does. The bare incline/gradient/
# pitch/angle/curve/arc/bend/loop/knot/tie/strap/belt/
# ribbon labels state it the same way ("incline: high",
# "ribbon: critical" recorded none): they name a slope,
# curve or fastening of the whole, the extent of the
# property, as fragment already does. The bare cord/
# rope/string/thread/wire/cable/chain/link/ring/hoop/
# circle/disc/plate/slab/tile/brick/beam/plank/board/
# panel labels state it the same way ("cord: high",
# "panel: critical" recorded none): they name a cord,
# ring or flat piece of the whole, the extent of the
# property, as fragment already does. The bare post/
# pole/pillar/column/tower/wall/fence/gate/door/
# window/roof/floor/stair/ramp/bridge/arch/dome/vault
# labels state it the same way ("post: high",
# "vault: critical" recorded none): they name a post,
# wall or roofed part of the whole, the extent of the
# property, as fragment already does. The bare room/
# hall/chamber/cave/cavern/cellar/attic/basement/
# porch/patio/deck/terrace/balcony/ledge/shelf/rack/
# stand/frame/scaffold labels state it the same way
# ("room: high", "scaffold: critical" recorded none):
# they name a room, outdoor part or supporting part
# of the whole, the extent of the property, as
# fragment already does. The bare truss/girder/joist/
# rafter/stud/lath/shingle/siding/gutter/chimney/
# hearth/mantel/kitchen/bathroom/bedroom/hallway/
# stairwell/landing labels state it the same way
# ("truss: high", "landing: critical" recorded none):
# they name a structural member, roof or wall part,
# fireplace part or room of the whole, the extent of
# the property, as fragment already does. The bare
# foyer/lobby/vestibule/closet/pantry/laundry/garage/
# driveway/sidewalk/curb/plaza/courtyard/garden/yard/
# lawn/field/meadow labels state it the same way
# ("foyer: high", "meadow: critical" recorded none):
# they name an entrance, storage or utility room, or
# outdoor ground of the whole, the extent of the
# property, as fragment already does. The bare
# orchard/vineyard/pasture/prairie/desert/forest/
# jungle/swamp/marsh/pond/lake/river/stream/creek/
# waterfall/cliffside/hillside/valley/canyon labels
# state it the same way ("orchard: high",
# "canyon: critical" recorded none): they name
# cultivated, wild or water ground of the whole, the
# property, as fragment already does. The bare
# glacier/volcano/island/peninsula/bay/gulf/harbor/
# beach/coast/shore/dune/oasis/tundra/steppe/savanna/
# wetland/bog/fen labels state it the same way
# ("glacier: high", "fen: critical" recorded none):
# they name ice, land or water ground of the whole,
# the extent of the property, as fragment already
# does. The bare
# atoll/reef/lagoon/fjord/inlet/strait/delta/estuary/
# headland/cape/point/plain/plateau/basin/crater/mesa/
# butte/gorge/ravine/bluff labels state it the same way
# ("atoll: high", "bluff: critical" recorded none):
# they name coastal, water or land ground of the whole,
# the extent of the property, as fragment already
# does. The bare
# mountain/foothill/highland/lowland/upland/downs/moor/
# heath/scrubland/bushland/woodland/grove/thicket/copse/
# hedgerow/marshland/grassland/badlands/headwaters/
# backwater labels state it the same way
# ("mountain: high", "backwater: critical" recorded none):
# they name land or water ground of the whole,
# the extent of the property, as fragment already
# does.
# The bare
# shoreline/seashore/lakeshore/riverbank/streambank/
# floodplain/saltmarsh/mudflat/sandbar/sandbank/icefield/
# snowfield/snowcap/icecap/permafrost/quicksand/sinkhole/
# landslide/avalanche/whirlpool
# labels state it the same way
# ("shoreline: high", "whirlpool: critical" recorded none):
# they name shore, bank, ice or water ground of the whole,
# the extent of the property, as fragment already
# does.
# The bare
# undertow/riptide/backwash/tidepool/saltpan/playa/
# arroyo/gulch/coulee/hollow/dell/glen/vale/combe/
# cirque/arete/col/saddle/pass/notch
# labels state it the same way
# ("undertow: high", "notch: critical" recorded none):
# they name water, valley or pass ground of the whole,
# the extent of the property, as fragment already
# does.
# The bare
# cwm/tarn/lochan/burn/beck/rill/rivulet/brook/
# streamlet/promontory/isthmus/tombolo/spit/shoal/
# reefbank/kelpbed/tideflat/mudbank/sandspit/gravelbar
# labels state it the same way
# ("cwm: high", "gravelbar: critical" recorded none):
# they name stream, shore or bank ground of the whole,
# the extent of the property, as fragment already
# does.
# The bare
# corrie/kettle/drumlin/esker/kame/moraine/outwash/alluvium/colluvium/loess/erg/hamada/reg/serir/wadi/oued/nullah/khor/billabong/oxbow
# labels state it the same way ("corrie: high", "oxbow:
# critical" recorded none): they name glacial, desert or
# water ground of the whole, the extent of the property, as
# fragment already does.
# The bare
# meander/levee/crevasse/splay/pointbar/thalweg/riffle/pool/ford/rapids/cascade/cataract/plungepool/pothole/narrows/defile/chasm/abyss/precipice/escarpment
# labels state it the same way ("meander: high",
# "escarpment: critical" recorded none): they name river,
# falls or cliff ground of the whole, the extent of the
# property, as fragment already does.
# The bare
# cuesta/hogback/monadnock/inselberg/tor/kopje/pinnacle/spire/nunatak/horn/fjell/fell/pike/scar/brow/shoulder/spur/rib/gully/draw
# labels state it the same way ("cuesta: high", "draw:
# critical" recorded none): they name ridge, peak or slope
# ground of the whole, the extent of the property, as
# fragment already does.
# The bare
# cenote/pingo/palsa/foreland/ness/mull/loch/firth/sound/bight/cove/strath/dale/dene/clough/gill/slack/carr/moss/serac
# labels state it the same way ("cenote: high", "serac:
# critical" recorded none): they name hollow, shore or
# valley ground of the whole, the extent of the property, as
# fragment already does.
# The bare
# moulin/ogive/bergschrund/randkluft/salient/cusp/swale/slough/bayou/estero/doline/polje/uvala/karst/outcrop/bedrock/scree/talus/firn/neve
# labels state it the same way ("moulin: high", "neve:
# critical" recorded none): they name ice, karst or rock
# ground of the whole, the extent of the property, as
# fragment already does.
# The bare
# floe/iceberg/berg/growler/packice/glacieret/icefall/trimline/erratic/striae/chattermark/kettlepond/meltpond/cryoconite/snowbridge/icewedge/frostheave/solifluction/gelifluction/thermokarst
# labels state it the same way ("floe: high", "thermokarst:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# fastice/brashice/greaseice/nilas/pancakeice/frazil/shuga/bergybit/icefoot/iceshelf/icefront/sastrugi/penitentes/terminus/snout/talik/lithalsa/frostmound/whaleback/fluting
# labels state it the same way ("fastice: high", "fluting:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# iceblink/watersky/polynya/flawlead/shorelead/stamukha/hummock/pressureridge/icejam/breakup/freezeup/candling/rottenice/whiteice/blueice/blackice/snowice/slushice/icecrust/suncrust
# labels state it the same way ("iceblink: high", "suncrust:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# windcrust/depthhoar/surfacehoar/superimposedice/iceout/leadwater/frostflower/iceflower/snowflower/rimeice/glazeice/hoarfrost/verglas/blackfrost/whitefrost/frostsmoke/steamfog/icefog/diamondust/snowdevil
# labels state it the same way ("windcrust: high", "snowdevil:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# groundblizzard/whiteout/blizzard/snowdrift/windslab/slushflow/snowpack/firnline/snowline/iceline/thundersnow/graupel/snowmelt/meltwater/snowbank/driftice/shoreice/landice/seaice/lakeice
# labels state it the same way ("groundblizzard: high", "lakeice:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# riverice/glacierice/snowcover/icecover/hailstorm/sleet/icesheet/iceflow/icestream/firnfield/snowpatch/icemargin/slush/rime/hoar/frost/icicle/snowflake/hailstone/snowgrain
# labels state it the same way ("riverice: high", "snowgrain:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# icegrain/firngrain/depthrime/surfacerime/icepellet/freezingrain/freezingdrizzle/hailshower/snowshower/snowburst/frostbite/icemelt/snowdepth/icedepth/snowwater/meltseason/snowseason/iceage/glacialice/packedsnow
# labels state it the same way ("icegrain: high", "packedsnow:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# freshsnow/wetsnow/drysnow/firnsnow/snowcrust/icecrystal/snowcrystal/hailpellet/snowpellet/iceball/snowball/hailshaft/rainshaft/snowshaft/frostpocket/coldpool/snowveil/iceveil/frostveil/snowhaze
# labels state it the same way ("freshsnow: high", "snowhaze:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# icehaze/freezingfog/snowfog/rimefog/frostfog/snowmist/icemist/snowspray/icespray/freezingspray/snowglare/iceglare/frostglare/snowblind/iceblind/coldfront/warmfront/snowfront/frostfront/hailfront
# labels state it the same way ("icehaze: high", "hailfront:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# frostmist/rainmist/fogbank/mistbank/hailmist/sleetmist/freezingmist/coldwave/heatwave/snowwave/frostwave/icewave/hailwave/rainwave/coldspell/dryspell/wetspell/snowspell/frostspell/icespell
# labels state it the same way ("frostmist: high", "icespell:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# sleetfront/rainfront/fogfront/mistfront/thunderfront/stormfront/windfront/heatfront/warmspell/hotspell/rainspell/stormspell/windspell/thunderspell/coldsnap/heatsnap/warmsnap/hotsnap/rainsnap/stormsnap
# labels state it the same way ("sleetfront: high", "stormsnap:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# frostsnap/icesnap/snowsnap/fogsnap/mistsnap/hailsnap/sleetsnap/freezingsnap/drysnap/wetsnap/thunderwave/stormwave/windwave/fogwave/mistwave/thundermist/stormmist/windmist/fogspell/mistspell
# labels state it the same way ("frostsnap: high", "mistspell:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# hailspell/sleetspell/freezingspell/thunderhail/stormhail/windhail/foghail/misthail/thunderfog/stormfog/windfog/thunderhaze/stormhaze/windhaze/foghaze/misthaze/thundercloud/stormcloud/windcloud/fogcloud
# labels state it the same way ("hailspell: high", "fogcloud:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# mistcloud/raincloud/snowcloud/hailcloud/sleetcloud/freezingcloud/thunderrain/stormrain/windrain/fograin/mistrain/stormsnow/windsnow/fogsnow/mistsnow/thunderice/stormice/windice/fogice/mistice
# labels state it the same way ("mistcloud: high", "mistice:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# stormfrost/windfrost/fogfrost/mistfrost/thunderdew/stormdew/winddew/fogdew/mistdew/thunderdrizzle/stormdrizzle/winddrizzle/fogdrizzle/mistdrizzle/thunderdownpour/stormdownpour/winddownpour/fogdownpour/mistdownpour/thunderdeluge
# labels state it the same way ("stormfrost: high", "thunderdeluge:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# stormdeluge/winddeluge/fogdeluge/mistdeluge/thunderflood/stormflood/windflood/fogflood/mistflood/thundershower/stormshower/windshower/fogshower/mistshower/thunderburst/stormburst/windburst/fogburst/mistburst/thundergust
# labels state it the same way ("stormdeluge: high", "thundergust:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# stormgust/windgust/foggust/mistgust/thunderbreeze/stormbreeze/windbreeze/fogbreeze/mistbreeze/thunderdraft/stormdraft/winddraft/fogdraft/mistdraft/thunderblast/stormblast/windblast/fogblast/mistblast/thundergale
# labels state it the same way ("stormgust: high", "thundergale:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# stormgale/windgale/foggale/mistgale/thunderflurry/stormflurry/windflurry/fogflurry/mistflurry/thundersquall/stormsquall/windsquall/fogsquall/mistsquall/thundertempest/stormtempest/windtempest/fogtempest/misttempest/thunderhurricane
# labels state it the same way ("stormgale: high", "thunderhurricane:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# stormhurricane/windhurricane/foghurricane/misthurricane/thundercyclone/stormcyclone/windcyclone/fogcyclone/mistcyclone/thundertyphoon/stormtyphoon/windtyphoon/fogtyphoon/misttyphoon/thundermonsoon/stormmonsoon/windmonsoon/fogmonsoon/mistmonsoon/thundertornado
# labels state it the same way ("stormhurricane: high", "thundertornado:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# stormtornado/windtornado/fogtornado/misttornado/thunderwaterspout/stormwaterspout/windwaterspout/fogwaterspout/mistwaterspout/thunderwhirlwind/stormwhirlwind/windwhirlwind/fogwhirlwind/mistwhirlwind/thunderduststorm/stormduststorm/windduststorm/fogduststorm/mistduststorm/thundersandstorm
# labels state it the same way ("stormtornado: high", "thundersandstorm:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare
# stormsandstorm/windsandstorm/fogsandstorm/mistsandstorm/thunderblizzard/stormblizzard/windblizzard/fogblizzard/mistblizzard/thunderhailstorm/stormhailstorm/windhailstorm/foghailstorm/misthailstorm/thundericestorm/stormicestorm/windicestorm/fogicestorm/misticestorm/thundersnowstorm
# labels state it the same way ("stormsandstorm: high", "thundersnowstorm:
# critical" recorded none): they name ice or frozen ground of the
# whole, the extent of the property, as fragment already does.
# The bare stormsnowstorm/windsnowstorm/fogsnowstorm/mistsnowstorm/thunderra
# instorm/stormrainstorm/windrainstorm/fograinstorm/mistrainstorm/thunderwin
# dstorm/stormwindstorm/windwindstorm/fogwindstorm/mistwindstorm/thunderfire
# storm/stormfirestorm/windfirestorm/fogfirestorm/mistfirestorm/thunderashst
# orm labels state it the same way ("stormsnowstorm: high",
# "thunderashstorm: critical" recorded none): they name ice or frozen ground
# of the whole, the extent of the property, as fragment already does.
# The bare stormashstorm/windashstorm/fogashstorm/mistashstorm/thunderemberstor
# m/stormemberstorm/windemberstorm/fogemberstorm/mistemberstorm/thundersmokesto
# rm/stormsmokestorm/windsmokestorm/fogsmokestorm/mistsmokestorm/thundercinders
# torm/stormcinderstorm/windcinderstorm/fogcinderstorm/mistcinderstorm/thunderl
# avastorm labels state it the same way ("stormashstorm: high",
# "thunderlavastorm: critical" recorded none): they name ice or frozen ground
# of the whole, the extent of the property, as fragment already does.
# The bare
# stormlavastorm/windlavastorm/foglavastorm/mistlavastorm/thundermagmastorm/stormmagmastorm/windmagmastorm/fogmagmastorm/mistmagmastorm/thunderflamestorm/stormflamestorm/windflamestorm/fogflamestorm/mistflamestorm/thunderblazestorm/stormblazestorm/windblazestorm/fogblazestorm/mistblazestorm/thunderinfernostorm
# labels state it the same way ("stormlavastorm: high",
# "thunderinfernostorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# storminfernostorm/windinfernostorm/foginfernostorm/mistinfernostorm/thunderscorchstorm/stormscorchstorm/windscorchstorm/fogscorchstorm/mistscorchstorm/thundersearstorm/stormsearstorm/windsearstorm/fogsearstorm/mistsearstorm/thunderburnstorm/stormburnstorm/windburnstorm/fogburnstorm/mistburnstorm/thunderheatstorm
# labels state it the same way ("storminfernostorm: high",
# "thunderheatstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# stormheatstorm/windheatstorm/fogheatstorm/mistheatstorm/thunderwarmstorm/stormwarmstorm/windwarmstorm/fogwarmstorm/mistwarmstorm/thunderhotstorm/stormhotstorm/windhotstorm/foghotstorm/misthotstorm/thundercoolstorm/stormcoolstorm/windcoolstorm/fogcoolstorm/mistcoolstorm/thundercoldstorm
# labels state it the same way ("stormheatstorm: high",
# "thundercoldstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# stormcoldstorm/windcoldstorm/fogcoldstorm/mistcoldstorm/thunderfreezestorm/stormfreezestorm/windfreezestorm/fogfreezestorm/mistfreezestorm/thunderfroststorm/stormfroststorm/windfroststorm/fogfroststorm/mistfroststorm/thunderchillstorm/stormchillstorm/windchillstorm/fogchillstorm/mistchillstorm/thundericystorm
# labels state it the same way ("stormcoldstorm: high",
# "thundericystorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# stormicystorm/windicystorm/fogicystorm/misticystorm/thunderglacialstorm/stormglacialstorm/windglacialstorm/fogglacialstorm/mistglacialstorm/thunderarcticstorm/stormarcticstorm/windarcticstorm/fogarcticstorm/mistarcticstorm/thunderpolarstorm/stormpolarstorm/windpolarstorm/fogpolarstorm/mistpolarstorm/thunderfrigidstorm
# labels state it the same way ("stormicystorm: high",
# "thunderfrigidstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# stormfrigidstorm/windfrigidstorm/fogfrigidstorm/mistfrigidstorm/thunderwinterstorm/stormwinterstorm/windwinterstorm/fogwinterstorm/mistwinterstorm/thundersummerstorm/stormsummerstorm/windsummerstorm/fogsummerstorm/mistsummerstorm/thunderautumnstorm/stormautumnstorm/windautumnstorm/fogautumnstorm/mistautumnstorm/thunderspringstorm
# labels state it the same way ("stormfrigidstorm: high",
# "thunderspringstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# stormspringstorm/windspringstorm/fogspringstorm/mistspringstorm/thunderfallstorm/stormfallstorm/windfallstorm/fogfallstorm/mistfallstorm/thundermonsoonstorm/stormmonsoonstorm/windmonsoonstorm/fogmonsoonstorm/mistmonsoonstorm/thundercyclonestorm/stormcyclonestorm/windcyclonestorm/fogcyclonestorm/mistcyclonestorm/thundertyphoonstorm
# labels state it the same way ("stormspringstorm: high",
# "thundertyphoonstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# stormtyphoonstorm/windtyphoonstorm/fogtyphoonstorm/misttyphoonstorm/thunderhurricanestorm/stormhurricanestorm/windhurricanestorm/foghurricanestorm/misthurricanestorm/thundertornadostorm/stormtornadostorm/windtornadostorm/fogtornadostorm/misttornadostorm/thunderblizzardstorm/stormblizzardstorm/windblizzardstorm/fogblizzardstorm/mistblizzardstorm/thunderavalanchestorm
# labels state it the same way ("stormtyphoonstorm: high",
# "thunderavalanchestorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# stormavalanchestorm/windavalanchestorm/fogavalanchestorm/mistavalanchestorm/thunderlandslidestorm/stormlandslidestorm/windlandslidestorm/foglandslidestorm/mistlandslidestorm/thundermudslidestorm/stormmudslidestorm/windmudslidestorm/fogmudslidestorm/mistmudslidestorm/thunderrockslidestorm/stormrockslidestorm/windrockslidestorm/fogrockslidestorm/mistrockslidestorm/thundertsunamistorm
# labels state it the same way ("stormavalanchestorm: high",
# "thundertsunamistorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# windtsunamistorm/fogtsunamistorm/misttsunamistorm/thundervolcanostorm/stormvolcanostorm/windvolcanostorm/fogvolcanostorm/mistvolcanostorm/thunderearthquakestorm/stormearthquakestorm/windearthquakestorm/fogearthquakestorm/mistearthquakestorm/thunderwildfirestorm/stormwildfirestorm/windwildfirestorm/fogwildfirestorm/mistwildfirestorm/thunderheatwavestorm/stormheatwavestorm
# labels state it the same way ("windtsunamistorm: high",
# "stormheatwavestorm: critical" recorded none): they name ice or frozen
# The bare
# mistgulchstorm/thunderarroyostorm/stormarroyostorm/windarroyostorm/fogarroyostorm/mistarroyostorm/thunderhollowstorm/stormhollowstorm/windhollowstorm/foghollowstorm/misthollowstorm/thunderdellstorm/stormdellstorm/winddellstorm/fogdellstorm/mistdellstorm/thunderglenstorm/stormglenstorm/windglenstorm/fogglenstorm
# labels state it the same way ("mistgulchstorm: high",
# "fogglenstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistbluffstorm/thunderscarpstorm/stormscarpstorm/windscarpstorm/fogscarpstorm/mistscarpstorm/thunderknollstorm/stormknollstorm/windknollstorm/fogknollstorm/mistknollstorm/thunderdunestorm/stormdunestorm/winddunestorm/fogdunestorm/mistdunestorm/thundermesastorm/stormmesastorm/windmesastorm/fogmesastorm
# labels state it the same way ("mistbluffstorm: high",
# "fogmesastorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistpeakstorm/thunderridgestorm/stormridgestorm/windridgestorm/fogridgestorm/mistridgestorm/thundercliffstorm/stormcliffstorm/windcliffstorm/fogcliffstorm/mistcliffstorm/thundercragstorm/stormcragstorm/windcragstorm/fogcragstorm/mistcragstorm/thunderbluffstorm/stormbluffstorm/windbluffstorm/fogbluffstorm
# labels state it the same way ("mistpeakstorm: high",
# "fogbluffstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistzenithstorm/thunderapexstorm/stormapexstorm/windapexstorm/fogapexstorm/mistapexstorm/thundersummitstorm/stormsummitstorm/windsummitstorm/fogsummitstorm/mistsummitstorm/thunderpinnaclestorm/stormpinnaclestorm/windpinnaclestorm/fogpinnaclestorm/mistpinnaclestorm/thunderpeakstorm/stormpeakstorm/windpeakstorm/fogpeakstorm
# labels state it the same way ("mistzenithstorm: high",
# "fogpeakstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistempyreanstorm/thunderaethericstorm/stormaethericstorm/windaethericstorm/fogaethericstorm/mistaethericstorm/thundersupernalstorm/stormsupernalstorm/windsupernalstorm/fogsupernalstorm/mistsupernalstorm/thunderolympianstorm/stormolympianstorm/windolympianstorm/fogolympianstorm/mistolympianstorm/thunderzenithstorm/stormzenithstorm/windzenithstorm/fogzenithstorm
# labels state it the same way ("mistempyreanstorm: high",
# "fogzenithstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistastralstorm/thunderetherealstorm/stormetherealstorm/windetherealstorm/fogetherealstorm/mistetherealstorm/thundercelestialstorm/stormcelestialstorm/windcelestialstorm/fogcelestialstorm/mistcelestialstorm/thundersiderealstorm/stormsiderealstorm/windsiderealstorm/fogsiderealstorm/mistsiderealstorm/thunderempyreanstorm/stormempyreanstorm/windempyreanstorm/fogempyreanstorm
# labels state it the same way ("mistastralstorm: high",
# "fogempyreanstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistsolarstorm/thunderstellarstorm/stormstellarstorm/windstellarstorm/fogstellarstorm/miststellarstorm/thundercosmicstorm/stormcosmicstorm/windcosmicstorm/fogcosmicstorm/mistcosmicstorm/thundervoidstorm/stormvoidstorm/windvoidstorm/fogvoidstorm/mistvoidstorm/thunderastralstorm/stormastralstorm/windastralstorm/fogastralstorm
# labels state it the same way ("mistsolarstorm: high",
# "fogastralstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistgalaxystorm/thunderasteroidstorm/stormasteroidstorm/windasteroidstorm/fogasteroidstorm/mistasteroidstorm/thunderplanetstorm/stormplanetstorm/windplanetstorm/fogplanetstorm/mistplanetstorm/thunderlunarstorm/stormlunarstorm/windlunarstorm/foglunarstorm/mistlunarstorm/thundersolarstorm/stormsolarstorm/windsolarstorm/fogsolarstorm
# labels state it the same way ("mistgalaxystorm: high",
# "fogsolarstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistcometstorm/thundernebulastorm/stormnebulastorm/windnebulastorm/fognebulastorm/mistnebulastorm/thunderquasarstorm/stormquasarstorm/windquasarstorm/fogquasarstorm/mistquasarstorm/thunderpulsarstorm/stormpulsarstorm/windpulsarstorm/fogpulsarstorm/mistpulsarstorm/thundergalaxystorm/stormgalaxystorm/windgalaxystorm/foggalaxystorm
# labels state it the same way ("mistcometstorm: high",
# "foggalaxystorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistaurorastorm/thundercoronastorm/stormcoronastorm/windcoronastorm/fogcoronastorm/mistcoronastorm/thundereclipsestorm/stormeclipsestorm/windeclipsestorm/fogeclipsestorm/misteclipsestorm/thundermeteorstorm/stormmeteorstorm/windmeteorstorm/fogmeteorstorm/mistmeteorstorm/thundercometstorm/stormcometstorm/windcometstorm/fogcometstorm
# labels state it the same way ("mistaurorastorm: high",
# "fogcometstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistboltstorm/thunderarcstorm/stormarcstorm/windarcstorm/fogarcstorm/mistarcstorm/thunderhalostorm/stormhalostorm/windhalostorm/foghalostorm/misthalostorm/thunderprismstorm/stormprismstorm/windprismstorm/fogprismstorm/mistprismstorm/thunderaurorastorm/stormaurorastorm/windaurorastorm/fogaurorastorm
# labels state it the same way ("mistboltstorm: high",
# "fogaurorastorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistbeamstorm/thunderraystorm/stormraystorm/windraystorm/fograystorm/mistraystorm/thundershaftstorm/stormshaftstorm/windshaftstorm/fogshaftstorm/mistshaftstorm/thunderstreakstorm/stormstreakstorm/windstreakstorm/fogstreakstorm/miststreakstorm/thunderboltstorm/stormboltstorm/windboltstorm/fogboltstorm
# labels state it the same way ("mistbeamstorm: high",
# "fogboltstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistshinestorm/thundershimmerstorm/stormshimmerstorm/windshimmerstorm/fogshimmerstorm/mistshimmerstorm/thunderflickerstorm/stormflickerstorm/windflickerstorm/fogflickerstorm/mistflickerstorm/thunderflashstorm/stormflashstorm/windflashstorm/fogflashstorm/mistflashstorm/thunderbeamstorm/stormbeamstorm/windbeamstorm/fogbeamstorm
# labels state it the same way ("mistshinestorm: high",
# "fogbeamstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistflarestorm/thunderglowstorm/stormglowstorm/windglowstorm/fogglowstorm/mistglowstorm/thundergleamstorm/stormgleamstorm/windgleamstorm/foggleamstorm/mistgleamstorm/thunderglintstorm/stormglintstorm/windglintstorm/fogglintstorm/mistglintstorm/thundershinestorm/stormshinestorm/windshinestorm/fogshinestorm
# labels state it the same way ("mistflarestorm: high",
# "fogshinestorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistdriftstorm/thundersparkstorm/stormsparkstorm/windsparkstorm/fogsparkstorm/mistsparkstorm/thunderblaststorm/stormblaststorm/windblaststorm/fogblaststorm/mistblaststorm/thunderburststorm/stormburststorm/windburststorm/fogburststorm/mistburststorm/thunderflarestorm/stormflarestorm/windflarestorm/fogflarestorm
# labels state it the same way ("mistdriftstorm: high",
# "fogflarestorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistwashstorm/thunderripplestorm/stormripplestorm/windripplestorm/fogripplestorm/mistripplestorm/thundereddystorm/stormeddystorm/windeddystorm/fogeddystorm/misteddystorm/thunderwhirlstorm/stormwhirlstorm/windwhirlstorm/fogwhirlstorm/mistwhirlstorm/thunderdriftstorm/stormdriftstorm/winddriftstorm/fogdriftstorm
# labels state it the same way ("mistwashstorm: high",
# "fogdriftstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistbreakerstorm/thunderfoamstorm/stormfoamstorm/windfoamstorm/fogfoamstorm/mistfoamstorm/thunderfrothstorm/stormfrothstorm/windfrothstorm/fogfrothstorm/mistfrothstorm/thundersurfstorm/stormsurfstorm/windsurfstorm/fogsurfstorm/mistsurfstorm/thunderwashstorm/stormwashstorm/windwashstorm/fogwashstorm
# labels state it the same way ("mistbreakerstorm: high",
# "fogwashstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistwavestorm/thundercreststorm/stormcreststorm/windcreststorm/fogcreststorm/mistcreststorm/thundertidestorm/stormtidestorm/windtidestorm/fogtidestorm/misttidestorm/thunderswellstorm/stormswellstorm/windswellstorm/fogswellstorm/mistswellstorm/thunderbreakerstorm/stormbreakerstorm/windbreakerstorm/fogbreakerstorm
# labels state it the same way ("mistwavestorm: high",
# "fogbreakerstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# mistcloudstorm/thunderhazestorm/stormhazestorm/windhazestorm/foghazestorm/misthazestorm/thunderspraystorm/stormspraystorm/windspraystorm/fogspraystorm/mistspraystorm/thundersurgestorm/stormsurgestorm/windsurgestorm/fogsurgestorm/mistsurgestorm/thunderwavestorm/stormwavestorm/windwavestorm/fogwavestorm
# labels state it the same way ("mistcloudstorm: high",
# "fogwavestorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# fogbreezestorm/mistbreezestorm/thundersquallstorm/stormsquallstorm/windsquallstorm/fogsquallstorm/mistsquallstorm/thundertempeststorm/stormtempeststorm/windtempeststorm/fogtempeststorm/misttempeststorm/thunderdewstorm/stormdewstorm/winddewstorm/fogdewstorm/mistdewstorm/thundercloudstorm/stormcloudstorm/windcloudstorm
# labels state it the same way ("fogbreezestorm: high",
# "windcloudstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# fogdelugestorm/mistdelugestorm/thundershowerstorm/stormshowerstorm/windshowerstorm/fogshowerstorm/mistshowerstorm/thunderguststorm/stormguststorm/windguststorm/fogguststorm/mistguststorm/thundergalestorm/stormgalestorm/windgalestorm/foggalestorm/mistgalestorm/thunderbreezestorm/stormbreezestorm/windbreezestorm
# labels state it the same way ("fogdelugestorm: high",
# "windbreezestorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# foglightningstorm/mistlightningstorm/thundersleetstorm/stormsleetstorm/windsleetstorm/fogsleetstorm/mistsleetstorm/thunderdrizzlestorm/stormdrizzlestorm/winddrizzlestorm/fogdrizzlestorm/mistdrizzlestorm/thunderdownpourstorm/stormdownpourstorm/winddownpourstorm/fogdownpourstorm/mistdownpourstorm/thunderdelugestorm/stormdelugestorm/winddelugestorm
# labels state it the same way ("foglightningstorm: high",
# "winddelugestorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The bare
# fogheatwavestorm/mistheatwavestorm/thundercoldwavestorm/stormcoldwavestorm/windcoldwavestorm/fogcoldwavestorm/mistcoldwavestorm/thunderdroughtstorm/stormdroughtstorm/winddroughtstorm/fogdroughtstorm/mistdroughtstorm/thunderfloodstorm/stormfloodstorm/windfloodstorm/fogfloodstorm/mistfloodstorm/thunderlightningstorm/stormlightningstorm/windlightningstorm
# labels state it the same way ("fogheatwavestorm: high",
# "windlightningstorm: critical" recorded none): they name ice or frozen
# ground of the whole, the extent of the property, as fragment already does.
# The
# sensitivity/priority/urgency/confidence/
# likelihood axes and labels naming no level
# ("whisper: shown", "instant: plain", "hint:
# shown", "gap: shown", "alley: shown", "film:
# shown", "cup: shown", "case: plain", "cover: shown",
# "cap: plain", "edge: shown", "border: plain",
# "corner: shown", "seed: plain", "stone: shown",
# "slope: plain", "incline: shown",
# "ribbon: plain", "cord: shown",
# "panel: plain", "post: shown",
# "vault: plain", "room: shown",
# "scaffold: plain", "truss: shown",
# "landing: plain", "foyer: shown",
# "meadow: plain", "orchard: shown",
# "canyon: plain", "glacier: shown",
# "fen: plain", "atoll: shown",
# "bluff: plain", "mountain: shown",
# "backwater: plain",
# "shoreline: shown",
# "whirlpool: plain",
# "undertow: shown",
# "notch: plain",
# "cwm: shown",
# "gravelbar: plain",
# "corrie: shown",
# "oxbow: plain",
# "meander: shown",
# "escarpment: plain",
# "cuesta: shown",
# "draw: plain",
# "moulin: shown",
# "neve: plain",
# "floe: shown",
# "thermokarst: plain",
# "fastice: shown",
# "fluting: plain",
# "iceblink: shown",
# "suncrust: plain",
# "windcrust: shown",
# "snowdevil: plain",
# "groundblizzard: shown",
# "lakeice: plain",
# "riverice: shown",
# "snowgrain: plain",
# "icegrain: shown",
# "packedsnow: plain",
# "freshsnow: shown",
# "snowhaze: plain",
# "icehaze: shown", "hailfront: plain",
# "frostmist: shown", "icespell: plain",
# "sleetfront: shown", "stormsnap: plain",
# "frostsnap: shown", "mistspell: plain",
# "hailspell: shown", "fogcloud: plain",
# "mistcloud: shown", "mistice: plain",
# "stormfrost: shown", "thunderdeluge: plain",
# "stormdeluge: shown", "thundergust: plain",
# "stormgust: shown", "thundergale: plain",
# "stormgale: shown", "thunderhurricane: plain",
# "stormhurricane: shown", "thundertornado: plain",
# "stormtornado: shown", "thundersandstorm: plain",
# "stormsandstorm: shown", "thundersnowstorm: plain",
# "stormsnowstorm: shown", "thunderashstorm: plain",
# "stormashstorm: shown", "thunderlavastorm: plain",
# "stormlavastorm: shown", "thunderinfernostorm: plain",
# "storminfernostorm: shown", "thunderheatstorm: plain",
# "stormheatstorm: shown", "thundercoldstorm: plain",
# "stormcoldstorm: shown", "thundericystorm: plain",
# "stormicystorm: shown", "thunderfrigidstorm: plain",
# "stormfrigidstorm: shown", "thunderspringstorm: plain",
# "stormspringstorm: shown", "thundertyphoonstorm: plain",
# "stormtyphoonstorm: shown", "thunderavalanchestorm: plain",
# "stormavalanchestorm: shown", "thundertsunamistorm: plain",
# "windtsunamistorm: shown", "stormheatwavestorm: plain",
# "foglightningstorm: shown", "winddelugestorm: plain") state none.
_LABEL_LEVEL_RE = re.compile(
    r"\b(?:(?:impact|risk|criticality|threat|danger)"
    r"(?:\s+(?:level|rating|grade))?|classification|grade"
    r"|(?:overall|final)(?:\s+(?:rating|assessment|grade))?"
    r"|(?<!priority )(?<!urgency )(?<!confidence )"
    r"(?<!likelihood )(?<!sensitivity )(?:rating|assessment|level|score|band"
    r"|category|tier|class|verdict|outcome|conclusion"
    r"|determination|disposition|rank|ranking|finding|result"
    r"|evaluation|judgement|judgment|appraisal|grading|scoring"
    r"|designation|label|importance|significance|magnitude"
    r"|extent|degree|scale|exposure|seriousness|gravity"
    r"|consequence|harm|damage|hazard|peril|concern|warning"
    r"|alarm|problem|incident|vulnerability|weakness|flaw"
    r"|defect|fault|menace|weight|intensity|effect|potency"
    r"|strength|force|pressure|criticalness|dangerousness"
    r"|harmfulness|destructiveness|lethality|toxicity"
    r"|virulence|acuity|depth|reach|spread|salience|scope"
    r"|breadth|amplitude|prominence|width|range|volume"
    r"|proportion|dimension|size|span|coverage"
    r"|pervasiveness|influence|footprint|radius|perimeter"
    r"|area|prevalence|mass|quantity|amount|surface"
    r"|frequency|incidence|visibility|heft|bulk|density"
    r"|concentration|occurrence|regularity|length|height"
    r"|girth|thickness|recurrence|repetition|compactness"
    r"|saturation|persistence|duration|abundance|stretch"
    r"|dominance|permanence|longevity|tenacity|solidity"
    r"|endurance|lifespan|hardiness|toughness|rigidity"
    r"|stiffness|firmness|sturdiness|resilience|robustness"
    r"|ruggedness|soundness|durability|vigor|vitality"
    r"|hardness|might|power|energy|momentum|drive|thrust"
    r"|flexibility|elasticity|adaptability|versatility"
    r"|extensibility|modularity|cohesion|simplicity"
    r"|complexity|clarity|readability|maintainability"
    r"|testability|portability|reusability|coupling"
    r"|reliability|stability|scalability|efficiency"
    r"|availability|consistency|accuracy|precision"
    r"|validity|correctness|interoperability"
    r"|compatibility|usability|accessibility"
    r"|observability|traceability|auditability"
    r"|recoverability|performance|throughput|latency"
    r"|capacity|maturity|quality|dependability|safety"
    r"|security|integrity|confidentiality|authenticity"
    r"|accountability|nonrepudiation|privacy|anonymity"
    r"|transparency|compliance|governance|assurance"
    r"|stewardship|oversight|supervision|monitoring"
    r"|enforcement|custody|guardianship|administration"
    r"|management|control|regulation|policy|ownership"
    r"|possession|tenure|holding|retention|preservation"
    r"|safeguarding|protection|entitlement|access"
    r"|authorization|permission|licensing|approval"
    r"|consent|sanction|authentication|identification"
    r"|verification|validation|attestation|certification"
    r"|accreditation|endorsement|recognition|acceptance"
    r"|admission|enrollment|registration|membership"
    r"|affiliation|association|inclusion|integration"
    r"|incorporation|unification|consolidation"
    r"|amalgamation|merger|combination|participation"
    r"|engagement|involvement|contribution|collaboration"
    r"|cooperation|coordination|interaction|communication"
    r"|connection|contact|dialogue|discussion|conversation"
    r"|correspondence|messaging|exchange|transmission"
    r"|reception|delivery|dispatch|receipt"
    r"|acknowledgement|response|outreach|notification"
    r"|alerting|broadcast|publication|announcement"
    r"|declaration|statement|briefing|summary|report"
    r"|memo|note|update|advisory|bulletin|circular"
    r"|newsletter|digest|journal|log|record|archive|file"
    r"|register|ledger|index|catalogue|inventory"
    r"|directory|listing|roster|schedule|timetable"
    r"|calendar|agenda|itinerary|table|chart|graph"
    r"|diagram|figure|sketch|drawing|illustration"
    r"|blueprint|outline|layout|map|plan|scheme|design"
    r"|model|prototype|mockup|wireframe|template|pattern"
    r"|draft|structure|framework|architecture|form"
    r"|format|style|kind|type|nature|character|shape"
    r"|mode|manner|genre|variant|version|edition"
    r"|species|family|group|set|series|line|breed|strain"
    r"|clan|tribe|branch|stock|race|lineage|pedigree|ancestry|descent|heritage|sort|variety|subtype|genus|division|section|segment|portion|part|piece|fragment|fraction|percentage|percent|ratio|rate|dose|serving|ration|allowance|bit|morsel|scrap|shred|snippet|lump|slice|share|quota|stake|component|element|unit|module|block|chunk|crumb|grain|speck|drop|dash|pinch|trace|nugget|granule|pellet|bead|wedge|hunk|clump|cluster|batch|lot|bunch|bundle|heap|pile|stack|smidgen|iota|atom|particle|molecule|shard|sliver|splinter|flake|chip|shaving|paring|sawdust|mote|jot|whit|tittle|scintilla|modicum|trifle|soupcon|handful|fistful|mouthful|spoonful|cupful|helping|dribble|trickle|droplet|driblet|sip|gulp|swallow|swig|draught|bite|nibble|taste|sample|dot|fleck|spot|freckle|glimmer|gleam|glint|spark|flash|remnant|residue|leftover|vestige|relic|remains|remainder|rest|dab|dollop|blob|glob|gob|clod|wad|tuft|wisp|whiff|sniff|puff|waft|scent|aroma|odor|odour|breath|blot|smudge|smear|streak|stain|blemish|mark|scratch|nick|whisper|murmur|rustle|hush|sigh|mumble|mutter|groan|instant|moment|blink|jiffy|flicker|flutter|twinkle|heartbeat|hint|tinge|touch|shade|suggestion|inkling|hunch|suspicion|glimpse|glance|peek|peep|gap|crack|crevice|slit|slot|vent|chink|fissure|rift|aperture|alley|lane|corridor|passage|channel|duct|shaft|tunnel|bore|hole|film|sheet|coat|layer|veneer|skin|membrane|veil|shroud|cup|bowl|jar|pot|vessel|flask|bottle|crate|box|case|cover|wrapper|wrapping|blanket|sheath|sleeve|casing|envelope|hood|lid|cap|edge|rim|brim|verge|margin|border|fringe|hem|seam|corner|tip|top|bottom|base|foot|head|tail|root|stem|trunk|leaf|petal|seed|stone|rock|pebble|boulder|cliff|crag|peak|summit|ridge|slope|incline|gradient|pitch|angle|curve|arc|bend|loop|knot|tie|strap|belt|ribbon|cord|rope|string|thread|wire|cable|chain|link|ring|hoop|circle|disc|plate|slab|tile|brick|beam|plank|board|panel|post|pole|pillar|column|tower|wall|fence|gate|door|window|roof|floor|stair|ramp|bridge|arch|dome|vault|room|hall|chamber|cave|cavern|cellar|attic|basement|porch|patio|deck|terrace|balcony|ledge|shelf|rack|stand|frame|scaffold|truss|girder|joist|rafter|stud|lath|shingle|siding|gutter|chimney|hearth|mantel|kitchen|bathroom|bedroom|hallway|stairwell|landing|foyer|lobby|vestibule|closet|pantry|laundry|garage|driveway|sidewalk|curb|plaza|courtyard|garden|yard|lawn|field|meadow|orchard|vineyard|pasture|prairie|desert|forest|jungle|swamp|marsh|pond|lake|river|stream|creek|waterfall|cliffside|hillside|valley|canyon|glacier|volcano|island|peninsula|bay|gulf|harbor|beach|coast|shore|dune|oasis|tundra|steppe|savanna|wetland|bog|fen|atoll|reef|lagoon|fjord|inlet|strait|delta|estuary|headland|cape|point|plain|plateau|basin|crater|mesa|butte|gorge|ravine|bluff|mountain|foothill|highland|lowland|upland|downs|moor|heath|scrubland|bushland|woodland|grove|thicket|copse|hedgerow|marshland|grassland|badlands|headwaters|backwater|shoreline|seashore|lakeshore|riverbank|streambank|floodplain|saltmarsh|mudflat|sandbar|sandbank|icefield|snowfield|snowcap|icecap|permafrost|quicksand|sinkhole|landslide|avalanche|whirlpool|undertow|riptide|backwash|tidepool|saltpan|playa|arroyo|gulch|coulee|hollow|dell|glen|vale|combe|cirque|arete|col|saddle|pass|notch|cwm|tarn|lochan|burn|beck|rill|rivulet|brook|streamlet|promontory|isthmus|tombolo|spit|shoal|reefbank|kelpbed|tideflat|mudbank|sandspit|gravelbar|corrie|kettle|drumlin|esker|kame|moraine|outwash|alluvium|colluvium|loess|erg|hamada|reg|serir|wadi|oued|nullah|khor|billabong|oxbow|meander|levee|crevasse|splay|pointbar|thalweg|riffle|pool|ford|rapids|cascade|cataract|plungepool|pothole|narrows|defile|chasm|abyss|precipice|escarpment|cuesta|hogback|monadnock|inselberg|tor|kopje|pinnacle|spire|nunatak|horn|fjell|fell|pike|scar|brow|shoulder|spur|rib|gully|draw|cenote|pingo|palsa|foreland|ness|mull|loch|firth|sound|bight|cove|strath|dale|dene|clough|gill|slack|carr|moss|serac|moulin|ogive|bergschrund|randkluft|salient|cusp|swale|slough|bayou|estero|doline|polje|uvala|karst|outcrop|bedrock|scree|talus|firn|neve|floe|iceberg|berg|growler|packice|glacieret|icefall|trimline|erratic|striae|chattermark|kettlepond|meltpond|cryoconite|snowbridge|icewedge|frostheave|solifluction|gelifluction|thermokarst|fastice|brashice|greaseice|nilas|pancakeice|frazil|shuga|bergybit|icefoot|iceshelf|icefront|sastrugi|penitentes|terminus|snout|talik|lithalsa|frostmound|whaleback|fluting|iceblink|watersky|polynya|flawlead|shorelead|stamukha|hummock|pressureridge|icejam|breakup|freezeup|candling|rottenice|whiteice|blueice|blackice|snowice|slushice|icecrust|suncrust|windcrust|depthhoar|surfacehoar|superimposedice|iceout|leadwater|frostflower|iceflower|snowflower|rimeice|glazeice|hoarfrost|verglas|blackfrost|whitefrost|frostsmoke|steamfog|icefog|diamondust|snowdevil|groundblizzard|whiteout|blizzard|snowdrift|windslab|slushflow|snowpack|firnline|snowline|iceline|thundersnow|graupel|snowmelt|meltwater|snowbank|driftice|shoreice|landice|seaice|lakeice|riverice|glacierice|snowcover|icecover|hailstorm|sleet|icesheet|iceflow|icestream|firnfield|snowpatch|icemargin|slush|rime|hoar|frost|icicle|snowflake|hailstone|snowgrain|icegrain|firngrain|depthrime|surfacerime|icepellet|freezingrain|freezingdrizzle|hailshower|snowshower|snowburst|frostbite|icemelt|snowdepth|icedepth|snowwater|meltseason|snowseason|iceage|glacialice|packedsnow|freshsnow|wetsnow|drysnow|firnsnow|snowcrust|icecrystal|snowcrystal|hailpellet|snowpellet|iceball|snowball|hailshaft|rainshaft|snowshaft|frostpocket|coldpool|snowveil|iceveil|frostveil|snowhaze|icehaze|freezingfog|snowfog|rimefog|frostfog|snowmist|icemist|snowspray|icespray|freezingspray|snowglare|iceglare|frostglare|snowblind|iceblind|coldfront|warmfront|snowfront|frostfront|hailfront|frostmist|rainmist|fogbank|mistbank|hailmist|sleetmist|freezingmist|coldwave|heatwave|snowwave|frostwave|icewave|hailwave|rainwave|coldspell|dryspell|wetspell|snowspell|frostspell|icespell|sleetfront|rainfront|fogfront|mistfront|thunderfront|stormfront|windfront|heatfront|warmspell|hotspell|rainspell|stormspell|windspell|thunderspell|coldsnap|heatsnap|warmsnap|hotsnap|rainsnap|stormsnap|frostsnap|icesnap|snowsnap|fogsnap|mistsnap|hailsnap|sleetsnap|freezingsnap|drysnap|wetsnap|thunderwave|stormwave|windwave|fogwave|mistwave|thundermist|stormmist|windmist|fogspell|mistspell|hailspell|sleetspell|freezingspell|thunderhail|stormhail|windhail|foghail|misthail|thunderfog|stormfog|windfog|thunderhaze|stormhaze|windhaze|foghaze|misthaze|thundercloud|stormcloud|windcloud|fogcloud|mistcloud|raincloud|snowcloud|hailcloud|sleetcloud|freezingcloud|thunderrain|stormrain|windrain|fograin|mistrain|stormsnow|windsnow|fogsnow|mistsnow|thunderice|stormice|windice|fogice|mistice|stormfrost|windfrost|fogfrost|mistfrost|thunderdew|stormdew|winddew|fogdew|mistdew|thunderdrizzle|stormdrizzle|winddrizzle|fogdrizzle|mistdrizzle|thunderdownpour|stormdownpour|winddownpour|fogdownpour|mistdownpour|thunderdeluge|stormdeluge|winddeluge|fogdeluge|mistdeluge|thunderflood|stormflood|windflood|fogflood|mistflood|thundershower|stormshower|windshower|fogshower|mistshower|thunderburst|stormburst|windburst|fogburst|mistburst|thundergust|stormgust|windgust|foggust|mistgust|thunderbreeze|stormbreeze|windbreeze|fogbreeze|mistbreeze|thunderdraft|stormdraft|winddraft|fogdraft|mistdraft|thunderblast|stormblast|windblast|fogblast|mistblast|thundergale|stormgale|windgale|foggale|mistgale|thunderflurry|stormflurry|windflurry|fogflurry|mistflurry|thundersquall|stormsquall|windsquall|fogsquall|mistsquall|thundertempest|stormtempest|windtempest|fogtempest|misttempest|thunderhurricane|stormhurricane|windhurricane|foghurricane|misthurricane|thundercyclone|stormcyclone|windcyclone|fogcyclone|mistcyclone|thundertyphoon|stormtyphoon|windtyphoon|fogtyphoon|misttyphoon|thundermonsoon|stormmonsoon|windmonsoon|fogmonsoon|mistmonsoon|thundertornado|stormtornado|windtornado|fogtornado|misttornado|thunderwaterspout|stormwaterspout|windwaterspout|fogwaterspout|mistwaterspout|thunderwhirlwind|stormwhirlwind|windwhirlwind|fogwhirlwind|mistwhirlwind|thunderduststorm|stormduststorm|windduststorm|fogduststorm|mistduststorm|thundersandstorm|stormsandstorm|windsandstorm|fogsandstorm|mistsandstorm|thunderblizzard|stormblizzard|windblizzard|fogblizzard|mistblizzard|thunderhailstorm|stormhailstorm|windhailstorm|foghailstorm|misthailstorm|thundericestorm|stormicestorm|windicestorm|fogicestorm|misticestorm|thundersnowstorm|stormsnowstorm|windsnowstorm|fogsnowstorm|mistsnowstorm|thunderrainstorm|stormrainstorm|windrainstorm|fograinstorm|mistrainstorm|thunderwindstorm|stormwindstorm|windwindstorm|fogwindstorm|mistwindstorm|thunderfirestorm|stormfirestorm|windfirestorm|fogfirestorm|mistfirestorm|thunderashstorm|stormashstorm|windashstorm|fogashstorm|mistashstorm|thunderemberstorm|stormemberstorm|windemberstorm|fogemberstorm|mistemberstorm|thundersmokestorm|stormsmokestorm|windsmokestorm|fogsmokestorm|mistsmokestorm|thundercinderstorm|stormcinderstorm|windcinderstorm|fogcinderstorm|mistcinderstorm|thunderlavastorm|stormlavastorm|windlavastorm|foglavastorm|mistlavastorm|thundermagmastorm|stormmagmastorm|windmagmastorm|fogmagmastorm|mistmagmastorm|thunderflamestorm|stormflamestorm|windflamestorm|fogflamestorm|mistflamestorm|thunderblazestorm|stormblazestorm|windblazestorm|fogblazestorm|mistblazestorm|thunderinfernostorm|storminfernostorm|windinfernostorm|foginfernostorm|mistinfernostorm|thunderscorchstorm|stormscorchstorm|windscorchstorm|fogscorchstorm|mistscorchstorm|thundersearstorm|stormsearstorm|windsearstorm|fogsearstorm|mistsearstorm|thunderburnstorm|stormburnstorm|windburnstorm|fogburnstorm|mistburnstorm|thunderheatstorm|stormheatstorm|windheatstorm|fogheatstorm|mistheatstorm|thunderwarmstorm|stormwarmstorm|windwarmstorm|fogwarmstorm|mistwarmstorm|thunderhotstorm|stormhotstorm|windhotstorm|foghotstorm|misthotstorm|thundercoolstorm|stormcoolstorm|windcoolstorm|fogcoolstorm|mistcoolstorm|thundercoldstorm|stormcoldstorm|windcoldstorm|fogcoldstorm|mistcoldstorm|thunderfreezestorm|stormfreezestorm|windfreezestorm|fogfreezestorm|mistfreezestorm|thunderfroststorm|stormfroststorm|windfroststorm|fogfroststorm|mistfroststorm|thunderchillstorm|stormchillstorm|windchillstorm|fogchillstorm|mistchillstorm|thundericystorm|stormicystorm|windicystorm|fogicystorm|misticystorm|thunderglacialstorm|stormglacialstorm|windglacialstorm|fogglacialstorm|mistglacialstorm|thunderarcticstorm|stormarcticstorm|windarcticstorm|fogarcticstorm|mistarcticstorm|thunderpolarstorm|stormpolarstorm|windpolarstorm|fogpolarstorm|mistpolarstorm|thunderfrigidstorm|stormfrigidstorm|windfrigidstorm|fogfrigidstorm|mistfrigidstorm|thunderwinterstorm|stormwinterstorm|windwinterstorm|fogwinterstorm|mistwinterstorm|thundersummerstorm|stormsummerstorm|windsummerstorm|fogsummerstorm|mistsummerstorm|thunderautumnstorm|stormautumnstorm|windautumnstorm|fogautumnstorm|mistautumnstorm|thunderspringstorm|stormspringstorm|windspringstorm|fogspringstorm|mistspringstorm|thunderfallstorm|stormfallstorm|windfallstorm|fogfallstorm|mistfallstorm|thundermonsoonstorm|stormmonsoonstorm|windmonsoonstorm|fogmonsoonstorm|mistmonsoonstorm|thundercyclonestorm|stormcyclonestorm|windcyclonestorm|fogcyclonestorm|mistcyclonestorm|thundertyphoonstorm|stormtyphoonstorm|windtyphoonstorm|fogtyphoonstorm|misttyphoonstorm|thunderhurricanestorm|stormhurricanestorm|windhurricanestorm|foghurricanestorm|misthurricanestorm|thundertornadostorm|stormtornadostorm|windtornadostorm|fogtornadostorm|misttornadostorm|thunderblizzardstorm|stormblizzardstorm|windblizzardstorm|fogblizzardstorm|mistblizzardstorm|thunderavalanchestorm|stormavalanchestorm|windavalanchestorm|fogavalanchestorm|mistavalanchestorm|thunderlandslidestorm|stormlandslidestorm|windlandslidestorm|foglandslidestorm|mistlandslidestorm|thundermudslidestorm|stormmudslidestorm|windmudslidestorm|fogmudslidestorm|mistmudslidestorm|thunderrockslidestorm|stormrockslidestorm|windrockslidestorm|fogrockslidestorm|mistrockslidestorm|thundertsunamistorm|windtsunamistorm|fogtsunamistorm|misttsunamistorm|thundervolcanostorm|stormvolcanostorm|windvolcanostorm|fogvolcanostorm|mistvolcanostorm|thunderearthquakestorm|stormearthquakestorm|windearthquakestorm|fogearthquakestorm|mistearthquakestorm|thunderwildfirestorm|stormwildfirestorm|windwildfirestorm|fogwildfirestorm|mistwildfirestorm|thunderheatwavestorm|stormheatwavestorm|fogheatwavestorm|mistheatwavestorm|thundercoldwavestorm|stormcoldwavestorm|windcoldwavestorm|fogcoldwavestorm|mistcoldwavestorm|thunderdroughtstorm|stormdroughtstorm|winddroughtstorm|fogdroughtstorm|mistdroughtstorm|thunderfloodstorm|stormfloodstorm|windfloodstorm|fogfloodstorm|mistfloodstorm|thunderlightningstorm|stormlightningstorm|windlightningstorm|foglightningstorm|mistlightningstorm|thundersleetstorm|stormsleetstorm|windsleetstorm|fogsleetstorm|mistsleetstorm|thunderdrizzlestorm|stormdrizzlestorm|winddrizzlestorm|fogdrizzlestorm|mistdrizzlestorm|thunderdownpourstorm|stormdownpourstorm|winddownpourstorm|fogdownpourstorm|mistdownpourstorm|thunderdelugestorm|stormdelugestorm|winddelugestorm|fogdelugestorm|mistdelugestorm|thundershowerstorm|stormshowerstorm|windshowerstorm|fogshowerstorm|mistshowerstorm|thunderguststorm|stormguststorm|windguststorm|fogguststorm|mistguststorm|thundergalestorm|stormgalestorm|windgalestorm|foggalestorm|mistgalestorm|thunderbreezestorm|stormbreezestorm|windbreezestorm|fogbreezestorm|mistbreezestorm|thundersquallstorm|stormsquallstorm|windsquallstorm|fogsquallstorm|mistsquallstorm|thundertempeststorm|stormtempeststorm|windtempeststorm|fogtempeststorm|misttempeststorm|thunderdewstorm|stormdewstorm|winddewstorm|fogdewstorm|mistdewstorm|thundercloudstorm|stormcloudstorm|windcloudstorm|mistcloudstorm|thunderhazestorm|stormhazestorm|windhazestorm|foghazestorm|misthazestorm|thunderspraystorm|stormspraystorm|windspraystorm|fogspraystorm|mistspraystorm|thundersurgestorm|stormsurgestorm|windsurgestorm|fogsurgestorm|mistsurgestorm|thunderwavestorm|stormwavestorm|windwavestorm|fogwavestorm|mistwavestorm|thundercreststorm|stormcreststorm|windcreststorm|fogcreststorm|mistcreststorm|thundertidestorm|stormtidestorm|windtidestorm|fogtidestorm|misttidestorm|thunderswellstorm|stormswellstorm|windswellstorm|fogswellstorm|mistswellstorm|thunderbreakerstorm|stormbreakerstorm|windbreakerstorm|fogbreakerstorm|mistwashstorm|thunderripplestorm|stormripplestorm|windripplestorm|fogripplestorm|mistripplestorm|thundereddystorm|stormeddystorm|windeddystorm|fogeddystorm|misteddystorm|thunderwhirlstorm|stormwhirlstorm|windwhirlstorm|fogwhirlstorm|mistwhirlstorm|thunderdriftstorm|stormdriftstorm|winddriftstorm|fogdriftstorm|mistdriftstorm|thundersparkstorm|stormsparkstorm|windsparkstorm|fogsparkstorm|mistsparkstorm|thunderblaststorm|stormblaststorm|windblaststorm|fogblaststorm|mistblaststorm|thunderburststorm|stormburststorm|windburststorm|fogburststorm|mistburststorm|thunderflarestorm|stormflarestorm|windflarestorm|fogflarestorm|mistflarestorm|thunderglowstorm|stormglowstorm|windglowstorm|fogglowstorm|mistglowstorm|thundergleamstorm|stormgleamstorm|windgleamstorm|foggleamstorm|mistgleamstorm|thunderglintstorm|stormglintstorm|windglintstorm|fogglintstorm|mistglintstorm|thundershinestorm|stormshinestorm|windshinestorm|fogshinestorm|mistshinestorm|thundershimmerstorm|stormshimmerstorm|windshimmerstorm|fogshimmerstorm|mistshimmerstorm|thunderflickerstorm|stormflickerstorm|windflickerstorm|fogflickerstorm|mistflickerstorm|thunderflashstorm|stormflashstorm|windflashstorm|fogflashstorm|mistflashstorm|thunderbeamstorm|stormbeamstorm|windbeamstorm|fogbeamstorm|mistbeamstorm|thunderraystorm|stormraystorm|windraystorm|fograystorm|mistraystorm|thundershaftstorm|stormshaftstorm|windshaftstorm|fogshaftstorm|mistshaftstorm|thunderstreakstorm|stormstreakstorm|windstreakstorm|fogstreakstorm|miststreakstorm|thunderboltstorm|stormboltstorm|windboltstorm|fogboltstorm|mistboltstorm|thunderarcstorm|stormarcstorm|windarcstorm|fogarcstorm|mistarcstorm|thunderhalostorm|stormhalostorm|windhalostorm|foghalostorm|misthalostorm|thunderprismstorm|stormprismstorm|windprismstorm|fogprismstorm|mistprismstorm|thunderaurorastorm|stormaurorastorm|windaurorastorm|fogaurorastorm|mistaurorastorm|thundercoronastorm|stormcoronastorm|windcoronastorm|fogcoronastorm|mistcoronastorm|thundereclipsestorm|stormeclipsestorm|windeclipsestorm|fogeclipsestorm|misteclipsestorm|thundermeteorstorm|stormmeteorstorm|windmeteorstorm|fogmeteorstorm|mistmeteorstorm|thundercometstorm|stormcometstorm|windcometstorm|fogcometstorm|mistcometstorm|thundernebulastorm|stormnebulastorm|windnebulastorm|fognebulastorm|mistnebulastorm|thunderquasarstorm|stormquasarstorm|windquasarstorm|fogquasarstorm|mistquasarstorm|thunderpulsarstorm|stormpulsarstorm|windpulsarstorm|fogpulsarstorm|mistpulsarstorm|thundergalaxystorm|stormgalaxystorm|windgalaxystorm|foggalaxystorm|mistgalaxystorm|thunderasteroidstorm|stormasteroidstorm|windasteroidstorm|fogasteroidstorm|mistasteroidstorm|thunderplanetstorm|stormplanetstorm|windplanetstorm|fogplanetstorm|mistplanetstorm|thunderlunarstorm|stormlunarstorm|windlunarstorm|foglunarstorm|mistlunarstorm|thundersolarstorm|stormsolarstorm|windsolarstorm|fogsolarstorm|mistsolarstorm|thunderstellarstorm|stormstellarstorm|windstellarstorm|fogstellarstorm|miststellarstorm|thundercosmicstorm|stormcosmicstorm|windcosmicstorm|fogcosmicstorm|mistcosmicstorm|thundervoidstorm|stormvoidstorm|windvoidstorm|fogvoidstorm|mistvoidstorm|thunderastralstorm|stormastralstorm|windastralstorm|fogastralstorm|mistastralstorm|thunderetherealstorm|stormetherealstorm|windetherealstorm|fogetherealstorm|mistetherealstorm|thundercelestialstorm|stormcelestialstorm|windcelestialstorm|fogcelestialstorm|mistcelestialstorm|thundersiderealstorm|stormsiderealstorm|windsiderealstorm|fogsiderealstorm|mistsiderealstorm|thunderempyreanstorm|stormempyreanstorm|windempyreanstorm|fogempyreanstorm|mistempyreanstorm|thunderaethericstorm|stormaethericstorm|windaethericstorm|fogaethericstorm|mistaethericstorm|thundersupernalstorm|stormsupernalstorm|windsupernalstorm|fogsupernalstorm|mistsupernalstorm|thunderolympianstorm|stormolympianstorm|windolympianstorm|fogolympianstorm|mistolympianstorm|thunderzenithstorm|stormzenithstorm|windzenithstorm|fogzenithstorm|mistzenithstorm|thunderapexstorm|stormapexstorm|windapexstorm|fogapexstorm|mistapexstorm|thundersummitstorm|stormsummitstorm|windsummitstorm|fogsummitstorm|mistsummitstorm|thunderpinnaclestorm|stormpinnaclestorm|windpinnaclestorm|fogpinnaclestorm|mistpinnaclestorm|thunderpeakstorm|stormpeakstorm|windpeakstorm|fogpeakstorm|mistpeakstorm|thunderridgestorm|stormridgestorm|windridgestorm|fogridgestorm|mistridgestorm|thundercliffstorm|stormcliffstorm|windcliffstorm|fogcliffstorm|mistcliffstorm|thundercragstorm|stormcragstorm|windcragstorm|fogcragstorm|mistcragstorm|thunderbluffstorm|stormbluffstorm|windbluffstorm|fogbluffstorm|mistbluffstorm|thunderscarpstorm|stormscarpstorm|windscarpstorm|fogscarpstorm|mistscarpstorm|thunderknollstorm|stormknollstorm|windknollstorm|fogknollstorm|mistknollstorm|thunderdunestorm|stormdunestorm|winddunestorm|fogdunestorm|mistdunestorm|thundermesastorm|stormmesastorm|windmesastorm|fogmesastorm|mistmesastorm|thunderbuttestorm|stormbuttestorm|windbuttestorm|fogbuttestorm|mistbuttestorm|thunderplateaustorm|stormplateaustorm|windplateaustorm|fogplateaustorm|mistplateaustorm|thundercanyonstorm|stormcanyonstorm|windcanyonstorm|fogcanyonstorm|mistcanyonstorm|thundervalleystorm|stormvalleystorm|windvalleystorm|fogvalleystorm|mistvalleystorm|thundergorgestorm|stormgorgestorm|windgorgestorm|foggorgestorm|mistgorgestorm|thunderravinestorm|stormravinestorm|windravinestorm|fogravinestorm|mistravinestorm|thunderbasinstorm|stormbasinstorm|windbasinstorm|fogbasinstorm|mistbasinstorm|thundergulchstorm|stormgulchstorm|windgulchstorm|foggulchstorm|mistgulchstorm|thunderarroyostorm|stormarroyostorm|windarroyostorm|fogarroyostorm|mistarroyostorm|thunderhollowstorm|stormhollowstorm|windhollowstorm|foghollowstorm|misthollowstorm|thunderdellstorm|stormdellstorm|winddellstorm|fogdellstorm|mistdellstorm|thunderglenstorm|stormglenstorm|windglenstorm|fogglenstorm|mistbreakerstorm|thunderfoamstorm|stormfoamstorm|windfoamstorm|fogfoamstorm|mistfoamstorm|thunderfrothstorm|stormfrothstorm|windfrothstorm|fogfrothstorm|mistfrothstorm|thundersurfstorm|stormsurfstorm|windsurfstorm|fogsurfstorm|mistsurfstorm|thunderwashstorm|stormwashstorm|windwashstorm|fogwashstorm))"
    r"\s*(?:is|:|=)?\s*"
    + _INTENSIFIER
    + r"(critical|high|medium|moderate|low|"
    + _WORD_LEVEL
    + r")\b"
    r"|\bseverity" + _SEV_NOUNS + r"[\s:=\-]+" + _RATED + _WORD_LEVEL + r"\b",
    re.IGNORECASE,
)
_WORD_LEVEL_RE = re.compile(
    r"(?<!not )(?<!not a )(?<!not an )(?<!n't a )(?<!no )"
    r"(?<!n't )(?<!never )(?<!non-)(?<!non )\b"
    + _WORD_LEVEL
    + r"\s+(?:finding|vulnerability|issue|alert|incident|bug|failure|risk)\b",
    re.IGNORECASE,
)


def parse_severity(prompt: str) -> str | None:
    """Extract a stated severity ("severity: high", "severity is
    high", "severity level is high", "high severity" or
    "high-severity"), or None."""
    match = _SEVERITY_RE.search(prompt)
    if match:
        return next(group for group in match.groups() if group).lower()
    sev_match = _SEV_LEVEL_RE.search(prompt)
    if sev_match:
        return _SEV_BANDS[next(g for g in sev_match.groups() if g)]
    label_match = _LABEL_LEVEL_RE.search(prompt)
    if label_match:
        word = next(g for g in label_match.groups() if g).lower()
        return _WORD_LEVELS.get(word, word)
    word_match = _WORD_LEVEL_RE.search(prompt)
    if word_match:
        return _WORD_LEVELS[word_match.group(1).lower()]
    score_match = _CVSS_SCORE_RE.search(prompt)
    if score_match:
        score = float(next(g for g in score_match.groups() if g))
        if score <= 10.0:
            return _cvss_band(score)
    return None


def build_brief(prompt: str) -> str:
    """Render the structured cyber brief for a request."""
    indicators = extract_indicators(prompt)
    if indicators:
        rendered = "; ".join(
            f"{kind}: {', '.join(values)}"
            for kind, values in indicators.items()
        )
    else:
        rendered = "none extracted"
    severity = parse_severity(prompt)
    return (
        "\n\n# Cyber brief\n"
        f"Task: {detect_task(prompt)}\n"
        f"Indicators: {rendered}\n"
        f"Stated severity: {severity if severity else 'not stated'}\n"
        f"Request: {prompt.strip()}"
    )


class CyberModule:
    def __init__(self, manifest: ModuleManifest):
        self.manifest = manifest

    def run(self, ctx: ModuleContext, prompt: str) -> str:
        guidance = TASK_GUIDANCE[detect_task(prompt)]
        messages = [
            {
                "role": "system",
                "content": ctx.system_context + guidance + build_brief(prompt),
            },
            {"role": "user", "content": prompt},
        ]
        return ctx.provider.complete(messages, model=ctx.model)
