from pathlib import Path

import pytest

from gravion_ai.errors import ModuleError, ModuleTamperError
from gravion_ai.licensing.modules_sig import (
    build_manifest,
    sign_manifest,
    verify_module,
    write_signed_manifest,
)
from gravion_ai.modules.cyber.module import (
    TASK_ANALYSE,
    TASK_REPORT,
    TASK_TRIAGE,
    build_brief,
    detect_task,
    extract_indicators,
    parse_severity,
)
from gravion_ai.providers import GravionCoreProvider
from gravion_ai.registry import ModuleContext, default_registry
from gravion_ai.runtime import GravionRuntime

SHA256 = "a" * 64


class RecordingProvider:
    name = "recording"

    def __init__(self):
        self.calls = []

    def complete(self, messages, model=None):
        self.calls.append((list(messages), model))
        return "recorded reply"


def _ctx(provider, model="gravion-shield"):
    return ModuleContext("You are Gravion, an AI assistant for Acme.", provider, model=model)


def test_cyber_instantiates_and_answers():
    module = default_registry().instantiate("cyber")
    out = module.run(_ctx(GravionCoreProvider()), "analyse this firewall log excerpt")
    assert "analyse this firewall log excerpt" in out


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("triage: alert from the IDS about 10.0.0.8", TASK_TRIAGE),
        ("Triage this alert: repeated logins from one IP", TASK_TRIAGE),
        ("please triage the phishing report", TASK_TRIAGE),
        ("report: CVE-2024-1234 in our VPN gateway", TASK_REPORT),
        ("write up this finding for the client", TASK_REPORT),
        ("write a report on the incident", TASK_REPORT),
        ("analyse this firewall log excerpt", TASK_ANALYSE),
        ("what does this config do?", TASK_ANALYSE),
        # Natural phrasings that used to fall through to analyse:
        ("can you triage this alert?", TASK_TRIAGE),
        ("could you triage the phishing report?", TASK_TRIAGE),
        ("could you write up this finding?", TASK_REPORT),
        ("can you report this incident?", TASK_REPORT),
        ("please write a report on the incident", TASK_REPORT),
        # Analysis openers win over later report/triage nouns:
        ("analyse this triage report", TASK_ANALYSE),
        ("explain the triage process", TASK_ANALYSE),
        # Regression: a triage/report verb aimed straight at a
        # named indicator fell through to analysis because the
        # item list only named "this alert" style targets.
        ("triage CVE-2026-12345", TASK_TRIAGE),
        ("can you triage CVE-2026-12345?", TASK_TRIAGE),
        ("triage 10.0.0.8", TASK_TRIAGE),
        ("report CVE-2026-12345", TASK_REPORT),
        ("explain triage for CVE-2026-12345", TASK_ANALYSE),
        ("analyse CVE-2026-12345", TASK_ANALYSE),
        # Regression: "report"/"triage" as nouns (a determiner
        # directly before them) discuss an existing artefact;
        # they do not request one, even with an indicator later
        # in the sentence.
        ("the report mentions CVE-2026-12345, what does it mean?", TASK_ANALYSE),
        ("the report for 10.0.0.8 is unclear", TASK_ANALYSE),
        ("this triage report covers CVE-2026-12345", TASK_ANALYSE),
        ("the triage of CVE-2026-12345 took hours", TASK_ANALYSE),
        # A creation verb still requests a report.
        ("file a report about the incident", TASK_REPORT),
        ("draft the report on CVE-2026-12345", TASK_REPORT),
        # A verb aimed at an MD5 hash targets an item too.
        ("triage " + "b" * 32, TASK_TRIAGE),
        # Regression: a negated task verb rules its task out;
        # recording "do not triage this alert" as a triage
        # brief handed the model the opposite task.
        ("do not triage this alert, just analyse it", TASK_ANALYSE),
        ("don't report this finding yet, analyse it first", TASK_ANALYSE),
        ("no need to triage this alert", TASK_ANALYSE),
        ("never report this incident", TASK_ANALYSE),
        ("please do not write up this finding", TASK_ANALYSE),
        ("do not write a report on the incident", TASK_ANALYSE),
        # A negator in an earlier clause does not cancel a
        # later live verb.
        ("do not ignore this alert, triage this alert now", TASK_TRIAGE),
        # Regression: a pronoun object aims the verb at the
        # item under discussion, but "triage it" named no
        # listed item and fell through to analysis.
        ("don't write a report, just triage it", TASK_TRIAGE),
        ("triage it now", TASK_TRIAGE),
        ("report it to the team", TASK_REPORT),
        ("do not triage it, analyse it first", TASK_ANALYSE),
        # Regression (14 Dec 2026 cyber sprint): a severity
        # ask or validity verdict aimed at a named plugin
        # finding fell through to analysis, so the brief
        # never asked for the triage verdict.
        ("how severe is this unauthenticated option update", TASK_TRIAGE),
        ("what severity is this idor", TASK_TRIAGE),
        ("rate the severity of this finding", TASK_TRIAGE),
        ("assess the severity of this webhook replay issue", TASK_TRIAGE),
        ("score this finding", TASK_TRIAGE),
        ("is this finding valid", TASK_TRIAGE),
        ("validate this broken access control finding", TASK_TRIAGE),
        # A vendor disclosure write-up is a report.
        ("prepare a vendor disclosure for this finding", TASK_REPORT),
        ("write a disclosure for this idor", TASK_REPORT),
        ("summarise this finding for the vendor", TASK_REPORT),
        # General questions name no item and stay analysis.
        ("what is a severity rating", TASK_ANALYSE),
        ("explain how severe stored xss can be", TASK_ANALYSE),
        ("explain the disclosure process", TASK_ANALYSE),
        ("summarise this finding", TASK_ANALYSE),
        ("validate input handling in this plugin", TASK_ANALYSE),
        (
            "do not rate the severity of this finding, just explain it",
            TASK_ANALYSE,
        ),
    ],
)
def test_detect_task(prompt, expected):
    assert detect_task(prompt) == expected


def test_extract_indicators_by_kind():
    prompt = (
        "host 10.0.0.8 fetched https://evil.example/payload and "
        "dropped hash " + SHA256 + " — relates to cve-2024-1234"
    )
    indicators = extract_indicators(prompt)
    assert indicators["ipv4"] == ["10.0.0.8"]
    assert indicators["url"] == ["https://evil.example/payload"]
    assert indicators["sha256"] == [SHA256]
    assert indicators["cve"] == ["CVE-2024-1234"]


def test_extract_indicators_dedupes_and_validates():
    prompt = "10.0.0.8 10.0.0.8 999.1.1.1 and 10.0.0.9"
    indicators = extract_indicators(prompt)
    # The duplicate collapses; the invalid octet (999) is refused.
    assert indicators["ipv4"] == ["10.0.0.8", "10.0.0.9"]
    assert extract_indicators("a plain question about passwords") == {}


def test_extract_indicators_rejects_fragments_and_strips_punctuation():
    # Regression: a version string yielded a phantom IPv4, an
    # eight-digit CVE sequence was truncated to seven digits,
    # and sentence punctuation was recorded as part of a URL.
    assert "ipv4" not in extract_indicators("version 1.2.3.4.5 released")
    assert extract_indicators("from 10.0.0.8.")["ipv4"] == ["10.0.0.8"]
    assert extract_indicators("CVE-2024-12345678 found")["cve"] == [
        "CVE-2024-12345678"
    ]
    assert extract_indicators("see https://example.com/path. Next")["url"] == [
        "https://example.com/path"
    ]
    # Regression: a URL whose path carries a balanced paren pair
    # was truncated at the closing paren, recording a near-miss
    # artefact; a sentence's own closing paren is still trimmed.
    assert extract_indicators(
        "see https://example.com/wiki/Buffer_(computer_science) for details"
    )["url"] == ["https://example.com/wiki/Buffer_(computer_science)"]
    assert extract_indicators("(see https://example.com/path)")["url"] == [
        "https://example.com/path"
    ]
    assert extract_indicators("host http://[2001:db8::1]/status up")["url"] == [
        "http://[2001:db8::1]/status"
    ]


def test_extract_indicators_ipv6_validates_and_normalises():
    # IPv6 addresses are recorded in compressed form and
    # deduplicated across spellings; lookalikes sharing the
    # colon-hex shape (MAC addresses, clock readings, overlong
    # groups) record nothing.
    indicators = extract_indicators(
        "hosts 2001:db8::1 and 2001:0db8:0000:0000:0000:ff00:0042:8329 "
        "plus loopback ::1 and mapped ::ffff:192.0.2.1"
    )
    assert indicators["ipv6"][:3] == [
        "2001:db8::1",
        "2001:db8::ff00:42:8329",
        "::1",
    ]
    # The stdlib renders an IPv4-mapped address in dotted form
    # on Python 3.11 and hex form on 3.12; both name the same
    # address, and dedupe within one runtime is unaffected.
    assert indicators["ipv6"][3] in {"::ffff:192.0.2.1", "::ffff:c000:201"}
    assert extract_indicators("2001:0db8::1 then 2001:db8::1")["ipv6"] == [
        "2001:db8::1"
    ]
    assert extract_indicators("traffic from 2001:db8::1. Next")["ipv6"] == [
        "2001:db8::1"
    ]
    assert "ipv6" not in extract_indicators("mac aa:bb:cc:dd:ee:ff seen")
    assert "ipv6" not in extract_indicators("at 1:05:30 values")
    assert "ipv6" not in extract_indicators("bad 12345::1 here")
    # A triage verb aimed at an IPv6 indicator is triage; a
    # determiner before "report" still marks the noun.
    assert detect_task("triage 2001:db8::1") == TASK_TRIAGE
    assert detect_task("the report mentions 2001:db8::1") == TASK_ANALYSE


def test_extract_indicators_refangs_defanged_forms():
    # Defanged indicators are how artefacts arrive in shared
    # defensive reporting: extracted nowhere, a triage request
    # naming one recorded no indicator and was misread as
    # analysis. They are refanged, validated and recorded in
    # canonical form, deduplicated against the plain spelling.
    indicators = extract_indicators(
        "triage 10[.]0[.]0[.]8 and 192(.)168(.)1(.)1 plus 10.0.0.8"
    )
    assert indicators["ipv4"] == ["10.0.0.8", "192.168.1.1"]
    assert "ipv4" not in extract_indicators("bad 999[.]1[.]1[.]1 here")
    assert extract_indicators("see hxxp://evil[.]example.com/path")["url"] == [
        "http://evil.example.com/path"
    ]
    assert extract_indicators("see hxxps://example.com/a")["url"] == [
        "https://example.com/a"
    ]
    assert extract_indicators("see https://evil[.]example.com/a")["url"] == [
        "https://evil.example.com/a"
    ]
    assert detect_task("triage 10[.]0[.]0[.]8") == TASK_TRIAGE
    assert detect_task("triage hxxp://evil.example.com") == TASK_TRIAGE
    assert detect_task("the report mentions 10[.]0[.]0[.]8") == TASK_ANALYSE


def test_extract_indicators_partial_defanging_and_url_case():
    # Regression: partial defanging ("10[.]0.0.8" — only the
    # first dot neutralised) matched neither the plain nor the
    # fully-defanged pattern, so the indicator vanished; and
    # an uppercase URL scheme recorded no URL at all. Scheme
    # and host are case-insensitive, so URLs are recorded in
    # canonical lower case and dedupe across spellings, while
    # the case-sensitive path keeps its case.
    indicators = extract_indicators("hosts 10[.]0.0.8 and 192.168[.]1.1 seen")
    assert indicators["ipv4"] == ["10.0.0.8", "192.168.1.1"]
    assert "ipv4" not in extract_indicators("chain 1[.]2[.]3[.]4[.]5 here")
    assert "ipv4" not in extract_indicators("bad 999[.]1.1.1 here")
    assert detect_task("triage 10[.]0.0.8") == TASK_TRIAGE
    assert extract_indicators("see HTTPS://Evil.Example.COM/Path")["url"] == [
        "https://evil.example.com/Path"
    ]
    assert extract_indicators(
        "HTTPS://example.com/a and https://example.com/a"
    )["url"] == ["https://example.com/a"]
    assert extract_indicators("see Http://EXAMPLE.com/x?Q=AbC")["url"] == [
        "http://example.com/x?Q=AbC"
    ]


def test_extract_indicators_refangs_dot_word_defanging():
    # Regression: the word spellings of defanged dots
    # ("10[dot]0[dot]0[dot]8", "admin[at]evil[dot]example.com")
    # recorded no indicator at all, and a URL carrying them
    # was recorded with "[dot]" still in its host. They
    # refang to the same canonical records as the bracket
    # spellings, and a five-group chain still yields nothing.
    assert extract_indicators("seen 10[dot]0[dot]0[dot]8 here")["ipv4"] == [
        "10.0.0.8"
    ]
    assert extract_indicators("seen 192(dot)168(dot)1(dot)1 here")["ipv4"] == [
        "192.168.1.1"
    ]
    assert "ipv4" not in extract_indicators("chain 1[dot]2[dot]3[dot]4[dot]5")
    assert "ipv4" not in extract_indicators("bad 999[dot]1[dot]1[dot]1")
    assert extract_indicators("see hxxp://evil[dot]example.com/x")["url"] == [
        "http://evil.example.com/x"
    ]
    assert extract_indicators("contact admin[at]evil[dot]example.com") == {
        "email": ["admin@evil.example.com"]
    }
    # The spaced forms shared reporting uses refang too.
    assert extract_indicators("contact admin [at] evil [dot] example.com") == {
        "email": ["admin@evil.example.com"]
    }
    assert detect_task("triage 10[dot]0[dot]0[dot]8") == TASK_TRIAGE
    assert detect_task("triage admin[at]evil[dot]example.com") == TASK_TRIAGE
    # Regression: the spaced word spelling ("10 dot 0 dot 0
    # dot 8") recorded no indicator, and an email domain
    # spelled with spaced dots ("admin@evil dot example dot
    # com") recorded no sender. A five-group spaced chain
    # still yields no four-group window, and the bare word
    # "at" states no sender.
    assert extract_indicators("seen 10 dot 0 dot 0 dot 8 here")["ipv4"] == [
        "10.0.0.8"
    ]
    assert "ipv4" not in extract_indicators("chain 1 dot 2 dot 3 dot 4 dot 5")
    assert "ipv4" not in extract_indicators("bad 999 dot 1 dot 1 dot 1")
    assert extract_indicators("contact admin@evil dot example dot com") == {
        "email": ["admin@evil.example.com"]
    }
    assert extract_indicators("look at evil dot com") == {}
    assert detect_task("triage 10 dot 0 dot 0 dot 8") == TASK_TRIAGE


def test_extract_indicators_hash_lengths_do_not_overlap():
    # MD5 and SHA-1 hashes are recorded under their own kinds,
    # and no shorter pattern matches inside a longer hash.
    indicators = extract_indicators(
        "md5 " + "b" * 32 + " sha1 " + "c" * 40 + " sha256 " + SHA256
    )
    assert indicators["md5"] == ["b" * 32]
    assert indicators["sha1"] == ["c" * 40]
    assert indicators["sha256"] == [SHA256]
    only_sha256 = extract_indicators("hash " + SHA256)
    assert "md5" not in only_sha256
    assert "sha1" not in only_sha256


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("severity: high — IDS alert", "high"),
        ("Severity: Critical, host isolated", "critical"),
        ("an alert of medium severity: noted", "medium"),
        # Regression: hyphenated and copula forms state a level
        # just as plainly, but were recorded as not stated.
        ("a high-severity alert on the host", "high"),
        ("severity is critical for this host", "critical"),
        ("severity was low, now closed", "low"),
        # The same statement with a "level" noun, an "of" or an
        # "=" separator, and "moderate" recorded verbatim.
        ("severity level is high for this host", "high"),
        ("severity of high, host isolated", "high"),
        ("severity=high — IDS alert", "high"),
        ("severity: moderate — IDS alert", "moderate"),
        ("a moderate severity alert on the host", "moderate"),
        # A parenthesised level, a copula with a short noun
        # phrase in between, and the informational level state
        # a severity just as plainly.
        ("severity (high) — IDS alert", "high"),
        ("severity of the finding is high, host isolated", "high"),
        ("severity: informational — IDS alert", "informational"),
        ("an info severity note on the host", "info"),
        # A "rating" noun and a rating verb state a level just
        # as plainly as the "level" forms.
        ("severity rating: high — IDS alert", "high"),
        ("severity rating is critical for this host", "critical"),
        ("severity-rating: medium — IDS alert", "medium"),
        ("severity is rated high, host isolated", "high"),
        ("severity is assessed as low, just noise", "low"),
        ("severity of the finding is rated high, host isolated", "high"),
        # A negated level states no severity; never guess one.
        ("severity is not high, just noisy", None),
        ("severity level is not high, just noisy", None),
        ("severity rating is not high, just noisy", None),
        ("severity is not rated high, just noisy", None),
        # The level-first form carries the same guard: "not
        # high severity" was recorded as high.
        ("this is not high severity, just noisy", None),
        ("Not high severity, just noisy", None),
        ("isn't high severity, just noisy", None),
        # "never" negates just as directly as "not".
        ("this is never high severity, just noisy", None),
        # An intensifier between the copula and the level
        # still states that level; a negation still refuses.
        ("severity is quite high for this host", "high"),
        ("severity is very critical, host isolated", "critical"),
        ("severity is not quite high, just noisy", None),
        # Regression: "rated as" and the wider intensifiers
        # state a level just as plainly; both recorded none.
        ("severity is rated as high, host isolated", "high"),
        ("severity is extremely high for this host", "high"),
        ("severity is somewhat low, just noise", "low"),
        ("severity is not extremely high, just noisy", None),
        ("a high severity alert on the host", "high"),
        ("a routine alert", None),
        # Regression: a rating verb or a level named on the
        # finding states the level without the word
        # "severity"; both recorded none. A priority is
        # triage urgency, not severity, and stays unrecorded.
        ("this finding is rated high, host isolated", "high"),
        ("the issue is assessed as critical", "critical"),
        ("an informational finding on the host", "informational"),
        ("a critical vulnerability in the login page", "critical"),
        ("is not rated high, just noisy", None),
        ("not a critical finding, just noisy", None),
        ("a low priority issue on the host", None),
        # Regression: "non-critical" recorded critical, the
        # opposite of the level it states, and a level named
        # on an alert recorded none.
        ("a non-critical issue on the host", None),
        ("non-critical severity, just noisy", None),
        ("severity is non-critical, just noisy", None),
        ("this is a critical alert", "critical"),
        ("a high incident on the host", "high"),
    ],
)
def test_parse_severity(prompt, expected):
    assert parse_severity(prompt) == expected


def test_brief_records_task_indicators_severity_and_request():
    brief = build_brief("triage: alert from 10.0.0.8, severity: high")
    assert "Task: triage" in brief
    assert "ipv4: 10.0.0.8" in brief
    assert "Stated severity: high" in brief
    brief = build_brief("analyse this config")
    assert "Task: analyse" in brief
    assert "Indicators: none extracted" in brief
    assert "Stated severity: not stated" in brief


@pytest.mark.parametrize(
    "prompt,marker",
    [
        ("analyse this log", "Cyber task: analyse"),
        ("triage: IDS alert", "Cyber task: triage"),
        ("report: finding in the VPN", "Cyber task: report"),
    ],
)
def test_cyber_guidance_and_brief_reach_the_provider(prompt, marker):
    provider = RecordingProvider()
    module = default_registry().instantiate("cyber")
    out = module.run(_ctx(provider), prompt)
    assert out == "recorded reply"
    (messages, model), = provider.calls
    assert model == "gravion-shield"
    assert messages[0]["role"] == "system"
    assert messages[0]["content"].startswith("You are Gravion")
    assert marker in messages[0]["content"]
    assert "# Cyber brief" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": prompt}


def test_cyber_runtime_dev_end_to_end_with_gravion_shield(make_config):
    runtime = GravionRuntime(make_config(mode="development", model="gravion-shield"))
    assert runtime.resolve_model("cyber") == "gravion-shield"
    out = runtime.cyber("triage: alert from 10.0.0.8")
    assert "Triage: count the failures" in out


def test_cyber_runtime_rejects_model_without_cyber_capability(make_config):
    runtime = GravionRuntime(make_config(mode="development", model="gravion-core"))
    with pytest.raises(ModuleError, match="does not serve"):
        runtime.cyber("analyse this log")


def test_cyber_manifest_signs_and_verifies(issuer, cyber_module_copy):
    payload = build_manifest(
        cyber_module_copy,
        name="cyber",
        module_type="cyber",
        version="0.1.0",
        entrypoint="gravion_ai.modules.cyber.module:CyberModule",
    )
    write_signed_manifest(cyber_module_copy, sign_manifest(payload, issuer))
    verified = verify_module(cyber_module_copy, issuer)
    assert verified["name"] == "cyber"
    assert verified["type"] == "cyber"
    assert "module.py" in verified["files"]


def test_bundled_cyber_manifest_is_unsigned(issuer):
    import gravion_ai.modules.cyber as cyber_pkg

    with pytest.raises(ModuleTamperError):
        verify_module(Path(cyber_pkg.__file__).parent, issuer)


def test_letter_glued_version_quad_is_not_an_ipv4():
    # Regression: "v1.2.3.4" yielded the phantom address 1.2.3.4
    # and even classified "triage v1.2.3.4" as an indicator
    # triage; a version label is not an indicator.
    assert extract_indicators("analyze v1.2.3.4") == {}
    assert extract_indicators("version v2.0.1.9 released") == {}
    assert detect_task("triage v1.2.3.4") == TASK_ANALYSE
    # Real addresses still extract, including sentence-final and
    # URL-host forms.
    assert extract_indicators("from 10.0.0.8.") == {"ipv4": ["10.0.0.8"]}
    assert extract_indicators("see https://10.0.0.8/path")["ipv4"] == ["10.0.0.8"]
    assert detect_task("triage 10.0.0.8") == TASK_TRIAGE


def test_extract_indicators_records_email_addresses():
    # Regression: a phishing sender was extracted nowhere, so
    # "phishing email from admin@evil.example.com" recorded no
    # indicator at all and the brief left the one artefact that
    # mattered to paraphrase.
    assert extract_indicators(
        "phishing email from admin@evil.example.com today"
    ) == {"email": ["admin@evil.example.com"]}
    assert extract_indicators(
        "sender: support@bank-secure.example.org, check it"
    ) == {"email": ["support@bank-secure.example.org"]}
    assert extract_indicators("mail first.last+tag@example.co.in please") == {
        "email": ["first.last+tag@example.co.in"]
    }
    # Defanged spellings refang to the same record.
    assert extract_indicators("contact admin[at]evil[.]example.com now") == {
        "email": ["admin@evil.example.com"]
    }
    assert extract_indicators("mail admin(at)evil.example.com now") == {
        "email": ["admin@evil.example.com"]
    }
    # The domain lowercases; the local part keeps its case.
    assert extract_indicators("from Admin@EVIL.Example.COM") == {
        "email": ["Admin@evil.example.com"]
    }
    # No dotted TLD states no address, and a dotted local part
    # with consecutive dots is not an address either.
    assert extract_indicators("not an email: hello@world") == {}
    assert extract_indicators("bad first..last@example.com here") == {}
    # An address inside a URL's authority belongs to the URL
    # record, not to a separate email record.
    assert extract_indicators("see https://user@example.com/path") == {
        "url": ["https://user@example.com/path"]
    }
    # A verb aimed at a named sender triages it, like any other
    # named indicator.
    assert detect_task("triage admin@evil.example.com") == TASK_TRIAGE
    assert detect_task("report admin@evil.example.com") == TASK_REPORT


def test_triage_verbs_and_writeup_shapes_detect():
    # Regression: the triage decision arrived by its own
    # verbs (prioritise, dismiss, mark as false positive)
    # and the report ask by its write-up spellings, yet
    # every one fell through to analysis; plural items
    # ("triage these alerts") fell through the same way.
    assert detect_task("prioritise this alert") == TASK_TRIAGE
    assert detect_task("rank these alerts") == TASK_TRIAGE
    assert detect_task("escalate this incident") == TASK_TRIAGE
    assert detect_task("dismiss this alert") == TASK_TRIAGE
    assert detect_task("close this alert") == TASK_TRIAGE
    assert detect_task("assign this alert to me") == TASK_TRIAGE
    # Regression: the same triage verbs aimed straight at a
    # named indicator ask for the verdict on that artefact,
    # like the bare "triage" verb; with only item objects
    # listed they fell through to analysis.
    assert detect_task("prioritize CVE-2026-12345") == TASK_TRIAGE
    assert detect_task("escalate 10.0.0.8") == TASK_TRIAGE
    assert detect_task("dismiss CVE-2026-12345") == TASK_TRIAGE
    assert detect_task("assign 10.0.0.8 to SOC") == TASK_TRIAGE
    assert detect_task("do not escalate 10.0.0.8, analyse it") == TASK_ANALYSE
    assert detect_task("mark this as a false positive") == TASK_TRIAGE
    assert detect_task("is this a false positive?") == TASK_TRIAGE
    assert detect_task("triage these alerts") == TASK_TRIAGE
    assert detect_task("prepare a writeup of this finding") == TASK_REPORT
    assert detect_task("writeup this alert") == TASK_REPORT
    assert detect_task("write-up this incident") == TASK_REPORT
    assert detect_task("document this finding") == TASK_REPORT
    assert detect_task("file a ticket for this alert") == TASK_REPORT
    # Negated verbs still rule their task out, and a
    # priority question opening with "what" stays analysis.
    assert detect_task("do not close this alert, analyse it") == TASK_ANALYSE
    assert detect_task("what is the priority of this alert?") == TASK_ANALYSE


def test_severity_negation_through_article_and_cvss_bands():
    # Regression: "not a high severity issue" negates
    # through the article, which the bare "not " guard
    # cannot see — it recorded high, the opposite of the
    # level stated.
    assert parse_severity("this is not a high severity issue") is None
    assert parse_severity("this isn't a critical alert") is None
    assert parse_severity("this is a high severity issue") == "high"
    # A CVSS base score states its band by definition.
    assert parse_severity("cvss 9.8") == "critical"
    assert parse_severity("cvss score: 7.5") == "high"
    assert parse_severity("severity: 5.0") == "medium"
    assert parse_severity("cvss 2.1") == "low"
    assert parse_severity("cvss 0.0") == "none"
    assert parse_severity("cvss 11.5") is None
    assert parse_severity("score of 7.5") is None


def test_severity_numbered_scale_labels_and_word_levels():
    # Regression: the numbered scale ("sev1 incident"),
    # impact/risk labels ("impact: critical") and the
    # everyday level words ("a severe issue", "a minor
    # bug") stated a level yet recorded none.
    assert parse_severity("sev1 incident") == "critical"
    assert parse_severity("sev-2 alert") == "high"
    assert parse_severity("sev 3") == "medium"
    assert parse_severity("sev4") == "low"
    assert parse_severity("severity: 1") == "low"
    assert parse_severity("impact: critical") == "critical"
    assert parse_severity("risk: high") == "high"
    assert parse_severity("threat level severe") == "high"
    assert parse_severity("severity: severe") == "high"
    assert parse_severity("a severe issue") == "high"
    assert parse_severity("a major incident") == "high"
    assert parse_severity("a minor bug") == "low"
    assert parse_severity("a blocker bug") == "critical"
    assert parse_severity("a catastrophic failure") == "critical"
    assert parse_severity("a negligible risk") == "low"
    assert parse_severity("not a severe issue") is None
    # A priority is triage urgency, not severity.
    assert parse_severity("p1 incident") is None
    assert parse_severity("low priority") is None
    # Regression: the criticality and danger-level labels
    # state the same level as impact/risk yet recorded
    # none, while urgency stays triage urgency.
    assert parse_severity("criticality: high") == "high"
    assert parse_severity("criticality is critical") == "critical"
    assert parse_severity("danger level high") == "high"
    assert parse_severity("danger level: low") == "low"
    assert parse_severity("urgency: high") is None
    assert parse_severity("priority is critical") is None


def test_defanged_bare_domain_indicator():
    # Regression: a defanged bare domain states an
    # indicator on its own yet recorded nothing.
    assert extract_indicators("evil[.]com contacted")["domain"] == ["evil.com"]
    assert extract_indicators("sub[.]evil-site[dot]co[.]uk seen")["domain"] == [
        "sub.evil-site.co.uk"
    ]
    # A plain dotted word in prose states no domain
    # artefact, and a defanged IPv4 stays an address only.
    assert "domain" not in extract_indicators("visit evil.com today")
    assert "domain" not in extract_indicators("triage 10[.]0[.]0[.]8")
    # A domain inside a URL or email belongs to that record.
    indicators = extract_indicators("see hxxp://evil[.]example.com/path")
    assert "domain" not in indicators
    indicators = extract_indicators("from admin[at]evil[.]example.com")
    assert "domain" not in indicators


def test_severity_numbered_scale_level_word_forms():
    # Regression: the numbered scale spelled with its level
    # word ("severity level 2") recorded none, and with a
    # colon ("severity level: 3") recorded the CVSS score
    # band, the opposite end of the scale. The bare colon
    # form stays a score and a priority stays unrecorded.
    assert parse_severity("severity level 2 incident") == "high"
    assert parse_severity("severity rating 4") == "low"
    assert parse_severity("sev level 1") == "critical"
    assert parse_severity("severity level: 3") == "medium"
    assert parse_severity("severity: 1") == "low"
    assert parse_severity("severity: 7.5") == "high"
    assert parse_severity("p1 incident") is None


def test_severity_label_rating_forms():
    # Regression: the impact/risk/threat/danger/criticality
    # labels spelled with their rating word ("risk rating:
    # high") recorded no severity, while the level forms did.
    # An urgency or priority rating stays triage urgency.
    assert parse_severity("risk rating: high") == "high"
    assert parse_severity("impact rating high") == "high"
    assert parse_severity("threat rating: severe") == "high"
    assert parse_severity("criticality rating: low") == "low"
    assert parse_severity("danger rating medium") == "medium"
    assert parse_severity("risk rating is critical") == "critical"
    assert parse_severity("urgency rating: high") is None
    assert parse_severity("priority rating: high") is None
    assert parse_severity("the risk rating process is documented") is None


def test_severity_bare_threat_danger_labels():
    # Regression: the bare threat/danger labels ("threat:
    # high", "danger is critical") recorded no severity,
    # while the bare impact/risk/criticality labels did.
    # Urgency/priority stay triage urgency, and a threat
    # actor or danger zone names no level.
    assert parse_severity("threat: high") == "high"
    assert parse_severity("danger: high") == "high"
    assert parse_severity("threat is critical") == "critical"
    assert parse_severity("threat: severe") == "high"
    assert parse_severity("danger rating medium") == "medium"
    assert parse_severity("urgency: high") is None
    assert parse_severity("priority: high") is None
    assert parse_severity("threat actor: unknown") is None
    assert parse_severity("danger zone: high") is None
    assert parse_severity("the threat is documented") is None


def test_severity_overall_final_and_classification_labels():
    # Regression: the overall/final rating and assessment
    # labels and the classification label ("overall rating:
    # high", "final rating: critical", "classification:
    # high", "severity grade: high") recorded no severity.
    # Urgency/priority ratings stay triage urgency, and a
    # classification naming no level states none.
    assert parse_severity("overall rating: high") == "high"
    assert parse_severity("final rating: critical") == "critical"
    assert parse_severity("final assessment: high") == "high"
    assert parse_severity("overall assessment is medium") == "medium"
    assert parse_severity("classification: high") == "high"
    assert parse_severity("severity classification: critical") == "critical"
    assert parse_severity("severity grade: high") == "high"
    assert parse_severity("overall rating: severe") == "high"
    assert parse_severity("urgency rating: high") is None
    assert parse_severity("priority rating: high") is None
    assert parse_severity("classification: confidential") is None
    assert parse_severity("overall rating is excellent") is None
    assert parse_severity("final rating pending") is None


def test_severity_bare_overall_final_and_grade_labels():
    # Regression: the bare overall/final labels and the grade
    # label ("overall: high", "final: critical", "grade:
    # high", "risk grade: high") recorded no severity, while
    # the rating/assessment spellings did. A label naming no
    # level and the likelihood/confidence axes state none.
    assert parse_severity("overall: high") == "high"
    assert parse_severity("final: critical") == "critical"
    assert parse_severity("grade: high") == "high"
    assert parse_severity("overall is high") == "high"
    assert parse_severity("final is low") == "low"
    assert parse_severity("grade is severe") == "high"
    assert parse_severity("risk grade: high") == "high"
    assert parse_severity("impact grade: medium") == "medium"
    assert parse_severity("final grade: high") == "high"
    assert parse_severity("overall grade: critical") == "critical"
    assert parse_severity("overall: confidential") is None
    assert parse_severity("grade: a") is None
    assert parse_severity("likelihood: high") is None
    assert parse_severity("confidence: high") is None
    assert parse_severity("urgency: high") is None
    assert parse_severity("priority: high") is None


def test_severity_bare_rating_assessment_and_level_labels():
    # Regression: the bare rating/assessment/level labels
    # ("rating: high", "assessment: critical", "level:
    # severe") recorded no severity, while the overall/final
    # spellings did. Priority/urgency/confidence/likelihood
    # axes and labels naming no level state none.
    assert parse_severity("rating: high") == "high"
    assert parse_severity("rating is high") == "high"
    assert parse_severity("assessment: high") == "high"
    assert parse_severity("assessment is critical") == "critical"
    assert parse_severity("level: high") == "high"
    assert parse_severity("level is severe") == "high"
    assert parse_severity("rating: severe") == "high"
    assert parse_severity("priority rating: high") is None
    assert parse_severity("urgency rating: high") is None
    assert parse_severity("priority level: high") is None
    assert parse_severity("urgency level: high") is None
    assert parse_severity("confidence level: high") is None
    assert parse_severity("confidence rating: high") is None
    assert parse_severity("likelihood rating: high") is None
    assert parse_severity("likelihood: high") is None
    assert parse_severity("rating: confidential") is None
    assert parse_severity("assessment: pending") is None
    assert parse_severity("level: 3") is None


def test_severity_bare_score_band_category_tier_class_labels():
    # Regression: the bare score/band/category/tier/class
    # labels ("score: high", "band: high", "category:
    # critical", "tier: severe", "class: low") recorded no
    # severity. Priority/urgency/confidence/likelihood axes
    # and labels naming no level state none.
    assert parse_severity("score: high") == "high"
    assert parse_severity("score is critical") == "critical"
    assert parse_severity("band: high") == "high"
    assert parse_severity("band is severe") == "high"
    assert parse_severity("category: critical") == "critical"
    assert parse_severity("tier: severe") == "high"
    assert parse_severity("class: low") == "low"
    assert parse_severity("risk score: high") == "high"
    assert parse_severity("priority score: high") is None
    assert parse_severity("urgency band: high") is None
    assert parse_severity("confidence category: high") is None
    assert parse_severity("likelihood tier: high") is None
    assert parse_severity("priority class: high") is None
    assert parse_severity("confidence score: high") is None
    assert parse_severity("score: 9") is None
    assert parse_severity("band: 3") is None
    assert parse_severity("category: confidential") is None
    assert parse_severity("tier: gold") is None
    assert parse_severity("class: a") is None


def test_severity_bare_verdict_outcome_conclusion_rank_labels():
    # Regression: the bare verdict/outcome/conclusion/
    # determination/disposition/rank/ranking labels
    # ("verdict: critical", "outcome: high", "conclusion:
    # critical", "rank: high") recorded no severity.
    # Priority/urgency/confidence/likelihood axes and labels
    # naming no level state none.
    assert parse_severity("verdict: critical") == "critical"
    assert parse_severity("verdict is severe") == "high"
    assert parse_severity("outcome: high") == "high"
    assert parse_severity("conclusion: critical") == "critical"
    assert parse_severity("determination: high") == "high"
    assert parse_severity("disposition: severe") == "high"
    assert parse_severity("rank: high") == "high"
    assert parse_severity("ranking: low") == "low"
    assert parse_severity("priority verdict: high") is None
    assert parse_severity("urgency outcome: high") is None
    assert parse_severity("confidence conclusion: high") is None
    assert parse_severity("likelihood determination: high") is None
    assert parse_severity("priority rank: high") is None
    assert parse_severity("verdict: approved") is None
    assert parse_severity("outcome: passed") is None
    assert parse_severity("conclusion: pending") is None
    assert parse_severity("rank: 3") is None
    assert parse_severity("disposition: closed") is None


def test_severity_bare_finding_result_evaluation_labels():
    # Regression: the bare finding/result/evaluation/
    # judgement/judgment/appraisal/grading/scoring/
    # designation/label/importance/significance/magnitude/
    # extent/degree/scale/exposure labels ("finding: high",
    # "result: critical", "evaluation: high", "magnitude:
    # high") recorded no severity. Priority/urgency/
    # confidence/likelihood axes and labels naming no level
    # state none.
    assert parse_severity("finding: high") == "high"
    assert parse_severity("result: critical") == "critical"
    assert parse_severity("evaluation: high") == "high"
    assert parse_severity("judgement: high") == "high"
    assert parse_severity("judgment: critical") == "critical"
    assert parse_severity("appraisal: high") == "high"
    assert parse_severity("grading: severe") == "high"
    assert parse_severity("scoring: high") == "high"
    assert parse_severity("designation: critical") == "critical"
    assert parse_severity("label: high") == "high"
    assert parse_severity("importance: high") == "high"
    assert parse_severity("significance: critical") == "critical"
    assert parse_severity("magnitude: high") == "high"
    assert parse_severity("extent: severe") == "high"
    assert parse_severity("degree: high") == "high"
    assert parse_severity("scale: critical") == "critical"
    assert parse_severity("exposure: high") == "high"
    assert parse_severity("priority finding: high") is None
    assert parse_severity("urgency result: high") is None
    assert parse_severity("confidence evaluation: high") is None
    assert parse_severity("likelihood magnitude: high") is None
    assert parse_severity("finding: confirmed") is None
    assert parse_severity("result: passed") is None
    assert parse_severity("evaluation: pending") is None
    assert parse_severity("label: confidential") is None
    assert parse_severity("importance: urgent") is None
    assert parse_severity("scale: 9") is None
    assert parse_severity("degree: bachelor") is None


def test_severity_bare_seriousness_gravity_harm_labels():
    # Regression: the bare seriousness/gravity/consequence/
    # harm/damage/hazard/peril/concern/warning/alarm/problem/
    # incident/vulnerability/weakness/flaw/defect/fault/menace
    # labels ("seriousness: high", "gravity: critical",
    # "harm: high", "hazard: severe") recorded no severity.
    # Priority/urgency/confidence/likelihood axes and labels
    # naming no level state none.
    assert parse_severity("seriousness: high") == "high"
    assert parse_severity("gravity: critical") == "critical"
    assert parse_severity("consequence: high") == "high"
    assert parse_severity("harm: high") == "high"
    assert parse_severity("damage: severe") == "high"
    assert parse_severity("hazard: severe") == "high"
    assert parse_severity("peril: high") == "high"
    assert parse_severity("concern: critical") == "critical"
    assert parse_severity("warning: high") == "high"
    assert parse_severity("alarm: high") == "high"
    assert parse_severity("problem: high") == "high"
    assert parse_severity("incident: critical") == "critical"
    assert parse_severity("vulnerability: high") == "high"
    assert parse_severity("weakness: high") == "high"
    assert parse_severity("flaw: severe") == "high"
    assert parse_severity("defect: high") == "high"
    assert parse_severity("fault: high") == "high"
    assert parse_severity("menace: low") == "low"
    assert parse_severity("priority seriousness: high") is None
    assert parse_severity("confidence gravity: high") is None
    assert parse_severity("likelihood harm: high") is None
    assert parse_severity("urgency warning: high") is None
    assert parse_severity("seriousness: confirmed") is None
    assert parse_severity("gravity: zero") is None
    assert parse_severity("harm: none") is None
    assert parse_severity("warning: issued") is None
    assert parse_severity("incident: closed") is None
    assert parse_severity("defect: open") is None
    assert parse_severity("alarm: raised") is None


def test_severity_bare_weight_intensity_effect_labels():
    # Regression: the bare weight/intensity/effect labels
    # ("weight: high", "intensity: critical", "effect: high")
    # recorded no severity. Sensitivity is its own axis and
    # stays unrecorded, bare and through a trailing
    # rating/level/weight word, as do the priority/urgency/
    # confidence/likelihood axes and labels naming no level.
    assert parse_severity("weight: high") == "high"
    assert parse_severity("weight: critical") == "critical"
    assert parse_severity("weight: severe") == "high"
    assert parse_severity("weight: low") == "low"
    assert parse_severity("weight is high") == "high"
    assert parse_severity("intensity: critical") == "critical"
    assert parse_severity("effect: high") == "high"
    assert parse_severity("sensitivity: high") is None
    assert parse_severity("sensitivity rating: high") is None
    assert parse_severity("sensitivity level: high") is None
    assert parse_severity("sensitivity weight: high") is None
    assert parse_severity("priority weight: high") is None
    assert parse_severity("urgency weight: high") is None
    assert parse_severity("confidence weight: high") is None
    assert parse_severity("likelihood weight: high") is None
    assert parse_severity("weight: 9") is None
    assert parse_severity("weight: heavy") is None
    assert parse_severity("intensity: bright") is None
    assert parse_severity("effect: none") is None


def test_severity_bare_potency_strength_lethality_labels():
    # Regression: the bare potency/strength/force/pressure/
    # criticalness/dangerousness/harmfulness/destructiveness/
    # lethality/toxicity/virulence/acuity labels ("potency:
    # high", "strength: critical", "lethality: high")
    # recorded no severity. Sensitivity/priority/urgency/
    # confidence/likelihood axes and labels naming no level
    # state none.
    assert parse_severity("potency: high") == "high"
    assert parse_severity("strength: critical") == "critical"
    assert parse_severity("force: high") == "high"
    assert parse_severity("pressure: severe") == "high"
    assert parse_severity("criticalness: high") == "high"
    assert parse_severity("dangerousness: high") == "high"
    assert parse_severity("harmfulness: high") == "high"
    assert parse_severity("destructiveness: critical") == "critical"
    assert parse_severity("lethality: high") == "high"
    assert parse_severity("toxicity: high") == "high"
    assert parse_severity("virulence: low") == "low"
    assert parse_severity("acuity: high") == "high"
    assert parse_severity("sensitivity potency: high") is None
    assert parse_severity("priority strength: high") is None
    assert parse_severity("urgency force: high") is None
    assert parse_severity("confidence lethality: high") is None
    assert parse_severity("likelihood toxicity: high") is None
    assert parse_severity("potency: 9") is None
    assert parse_severity("strength: strong") is None
    assert parse_severity("acuity: sharp") is None


def test_severity_bare_depth_reach_spread_salience_labels():
    # Regression: the bare depth/reach/spread/salience labels
    # ("depth: high", "reach: critical", "spread: high",
    # "salience: high") recorded no severity; depth/reach/
    # spread name the extent of the impact and salience its
    # significance. Sensitivity/priority/urgency/confidence/
    # likelihood axes and labels naming no level state none.
    assert parse_severity("depth: high") == "high"
    assert parse_severity("reach: critical") == "critical"
    assert parse_severity("spread: high") == "high"
    assert parse_severity("salience: high") == "high"
    assert parse_severity("depth: severe") == "high"
    assert parse_severity("sensitivity depth: high") is None
    assert parse_severity("priority reach: high") is None
    assert parse_severity("urgency spread: high") is None
    assert parse_severity("confidence salience: high") is None
    assert parse_severity("likelihood depth: high") is None
    assert parse_severity("depth: deep") is None
    assert parse_severity("reach: wide") is None
    assert parse_severity("spread: broad") is None
    assert parse_severity("salience: prominent") is None
    assert parse_severity("depth: 9") is None


def test_severity_bare_scope_breadth_amplitude_prominence_labels():
    # Regression: the bare scope/breadth/amplitude/prominence
    # labels ("scope: high", "breadth: critical", "amplitude:
    # high", "prominence: high") recorded no severity; scope,
    # breadth and amplitude name the extent of the impact and
    # prominence its significance. Sensitivity/priority/
    # urgency/confidence/likelihood axes and labels naming no
    # level state none.
    assert parse_severity("scope: high") == "high"
    assert parse_severity("breadth: critical") == "critical"
    assert parse_severity("amplitude: high") == "high"
    assert parse_severity("prominence: high") == "high"
    assert parse_severity("scope: severe") == "high"
    assert parse_severity("sensitivity scope: high") is None
    assert parse_severity("priority breadth: high") is None
    assert parse_severity("urgency amplitude: high") is None
    assert parse_severity("confidence prominence: high") is None
    assert parse_severity("likelihood scope: high") is None
    assert parse_severity("scope: wide") is None
    assert parse_severity("breadth: broad") is None
    assert parse_severity("amplitude: large") is None
    assert parse_severity("prominence: notable") is None
    assert parse_severity("scope: 9") is None


def test_severity_bare_width_range_volume_proportion_dimension_labels():
    # Regression: the bare width/range/volume/proportion/
    # dimension labels ("width: high", "range: critical",
    # "volume: high", "proportion: high", "dimension: high")
    # recorded no severity; they name the extent of the
    # impact. Sensitivity/priority/urgency/confidence/
    # likelihood axes and labels naming no level state none.
    assert parse_severity("width: high") == "high"
    assert parse_severity("range: critical") == "critical"
    assert parse_severity("volume: high") == "high"
    assert parse_severity("proportion: high") == "high"
    assert parse_severity("dimension: high") == "high"
    assert parse_severity("width: severe") == "high"
    assert parse_severity("sensitivity width: high") is None
    assert parse_severity("priority range: high") is None
    assert parse_severity("urgency volume: high") is None
    assert parse_severity("confidence proportion: high") is None
    assert parse_severity("likelihood dimension: high") is None
    assert parse_severity("width: wide") is None
    assert parse_severity("range: broad") is None
    assert parse_severity("volume: large") is None
    assert parse_severity("proportion: big") is None
    assert parse_severity("dimension: 9") is None


def test_severity_bare_size_span_coverage_pervasiveness_influence_labels():
    # Regression: the bare size/span/coverage/pervasiveness/
    # influence labels ("size: high", "span: critical",
    # "coverage: high", "pervasiveness: high", "influence:
    # high") recorded no severity; size, span, coverage and
    # pervasiveness name the extent of the impact and
    # influence its significance. Sensitivity/priority/
    # urgency/confidence/likelihood axes and labels naming
    # no level state none.
    assert parse_severity("size: high") == "high"
    assert parse_severity("span: critical") == "critical"
    assert parse_severity("coverage: high") == "high"
    assert parse_severity("pervasiveness: high") == "high"
    assert parse_severity("influence: high") == "high"
    assert parse_severity("size: severe") == "high"
    assert parse_severity("sensitivity size: high") is None
    assert parse_severity("priority span: high") is None
    assert parse_severity("urgency coverage: high") is None
    assert parse_severity("confidence pervasiveness: high") is None
    assert parse_severity("likelihood influence: high") is None
    assert parse_severity("size: large") is None
    assert parse_severity("span: wide") is None
    assert parse_severity("coverage: broad") is None
    assert parse_severity("pervasiveness: widespread") is None
    assert parse_severity("influence: notable") is None
    assert parse_severity("size: 9") is None


def test_severity_bare_footprint_radius_perimeter_area_prevalence_labels():
    # Regression: the bare footprint/radius/perimeter/area/
    # prevalence labels ("footprint: high", "radius:
    # critical", "perimeter: high", "area: high",
    # "prevalence: high") recorded no severity; footprint,
    # radius, perimeter and area name the extent of the
    # impact and prevalence how widely it is spread.
    # Sensitivity/priority/urgency/confidence/likelihood
    # axes and labels naming no level state none.
    assert parse_severity("footprint: high") == "high"
    assert parse_severity("radius: critical") == "critical"
    assert parse_severity("perimeter: high") == "high"
    assert parse_severity("area: high") == "high"
    assert parse_severity("prevalence: high") == "high"
    assert parse_severity("footprint: severe") == "high"
    assert parse_severity("sensitivity footprint: high") is None
    assert parse_severity("priority radius: high") is None
    assert parse_severity("urgency perimeter: high") is None
    assert parse_severity("confidence area: high") is None
    assert parse_severity("likelihood prevalence: high") is None
    assert parse_severity("footprint: large") is None
    assert parse_severity("radius: wide") is None
    assert parse_severity("perimeter: broad") is None
    assert parse_severity("area: big") is None
    assert parse_severity("prevalence: common") is None
    assert parse_severity("area: 9") is None


def test_severity_bare_mass_quantity_amount_surface_frequency_incidence_visibility_labels():
    # Regression: the bare mass/quantity/amount/surface/
    # frequency/incidence/visibility labels ("mass: high",
    # "quantity: critical", "amount: high", "surface: high",
    # "frequency: high", "incidence: high", "visibility:
    # high") recorded no severity; mass, quantity, amount and
    # surface name the extent of the impact, frequency and
    # incidence how often and widely it occurs, and visibility
    # its prominence. Sensitivity/priority/urgency/confidence/
    # likelihood axes and labels naming no level state none.
    assert parse_severity("mass: high") == "high"
    assert parse_severity("quantity: critical") == "critical"
    assert parse_severity("amount: high") == "high"
    assert parse_severity("surface: high") == "high"
    assert parse_severity("frequency: high") == "high"
    assert parse_severity("incidence: high") == "high"
    assert parse_severity("visibility: high") == "high"
    assert parse_severity("mass: severe") == "high"
    assert parse_severity("sensitivity mass: high") is None
    assert parse_severity("priority quantity: high") is None
    assert parse_severity("urgency amount: high") is None
    assert parse_severity("confidence surface: high") is None
    assert parse_severity("likelihood frequency: high") is None
    assert parse_severity("sensitivity incidence: high") is None
    assert parse_severity("priority visibility: high") is None
    assert parse_severity("mass: large") is None
    assert parse_severity("quantity: many") is None
    assert parse_severity("amount: large") is None
    assert parse_severity("surface: broad") is None
    assert parse_severity("frequency: often") is None
    assert parse_severity("incidence: common") is None
    assert parse_severity("visibility: notable") is None
    assert parse_severity("amount: 9") is None


def test_severity_bare_heft_bulk_density_concentration_occurrence_regularity_labels():
    # Regression: the bare heft/bulk/density/concentration/
    # occurrence/regularity labels ("heft: high", "bulk:
    # critical", "density: high", "concentration: high",
    # "occurrence: high", "regularity: high") recorded no
    # severity; heft and bulk name the extent of the impact,
    # density and concentration how packed it is, and
    # occurrence and regularity how often it happens.
    # Sensitivity/priority/urgency/confidence/likelihood axes
    # and labels naming no level state none.
    assert parse_severity("heft: high") == "high"
    assert parse_severity("bulk: critical") == "critical"
    assert parse_severity("density: high") == "high"
    assert parse_severity("concentration: high") == "high"
    assert parse_severity("occurrence: high") == "high"
    assert parse_severity("regularity: high") == "high"
    assert parse_severity("heft: severe") == "high"
    assert parse_severity("sensitivity heft: high") is None
    assert parse_severity("priority bulk: high") is None
    assert parse_severity("urgency density: high") is None
    assert parse_severity("confidence concentration: high") is None
    assert parse_severity("likelihood occurrence: high") is None
    assert parse_severity("sensitivity regularity: high") is None
    assert parse_severity("heft: heavy") is None
    assert parse_severity("bulk: large") is None
    assert parse_severity("density: thick") is None
    assert parse_severity("concentration: dense") is None
    assert parse_severity("occurrence: common") is None
    assert parse_severity("regularity: often") is None
    assert parse_severity("bulk: 9") is None


def test_severity_bare_length_height_girth_thickness_recurrence_repetition_labels():
    # Regression: bare length/height/girth/thickness/
    # recurrence/repetition labels recorded no severity;
    # length/height/girth/thickness name extent, recurrence/
    # repetition how often it happens. Other axes and labels
    # naming no level state none.
    assert parse_severity("length: high") == "high"
    assert parse_severity("height: critical") == "critical"
    assert parse_severity("girth: high") == "high"
    assert parse_severity("thickness: high") == "high"
    assert parse_severity("recurrence: high") == "high"
    assert parse_severity("repetition: high") == "high"
    assert parse_severity("length: severe") == "high"
    assert parse_severity("sensitivity length: high") is None
    assert parse_severity("priority height: high") is None
    assert parse_severity("urgency girth: high") is None
    assert parse_severity("confidence thickness: high") is None
    assert parse_severity("likelihood recurrence: high") is None
    assert parse_severity("sensitivity repetition: high") is None
    assert parse_severity("length: long") is None
    assert parse_severity("height: tall") is None
    assert parse_severity("girth: wide") is None
    assert parse_severity("thickness: thick") is None
    assert parse_severity("recurrence: common") is None
    assert parse_severity("repetition: often") is None
    assert parse_severity("girth: 9") is None


def test_severity_bare_compactness_saturation_persistence_duration_abundance_labels():
    # Regression: bare compactness/saturation/persistence/
    # duration/abundance labels recorded no severity;
    # compactness/saturation name how packed it is,
    # persistence/duration how long it lasts, abundance
    # how much there is. Other axes and labels naming no
    # level state none.
    assert parse_severity("compactness: high") == "high"
    assert parse_severity("saturation: critical") == "critical"
    assert parse_severity("persistence: high") == "high"
    assert parse_severity("duration: high") == "high"
    assert parse_severity("abundance: high") == "high"
    assert parse_severity("persistence: severe") == "high"
    assert parse_severity("sensitivity compactness: high") is None
    assert parse_severity("priority saturation: high") is None
    assert parse_severity("urgency persistence: high") is None
    assert parse_severity("confidence duration: high") is None
    assert parse_severity("likelihood abundance: high") is None
    assert parse_severity("compactness: dense") is None
    assert parse_severity("saturation: full") is None
    assert parse_severity("persistence: lasting") is None
    assert parse_severity("duration: long") is None
    assert parse_severity("abundance: many") is None
    assert parse_severity("duration: 9") is None



def test_severity_bare_stretch_dominance_permanence_longevity_tenacity_solidity_labels():
    # Regression: bare stretch/dominance/permanence/
    # longevity/tenacity/solidity labels recorded no
    # severity; stretch/dominance name the extent,
    # permanence/longevity/tenacity how long it lasts,
    # solidity how firmly it is established. Other axes and
    # labels naming no level state none.
    assert parse_severity("stretch: high") == "high"
    assert parse_severity("dominance: critical") == "critical"
    assert parse_severity("permanence: high") == "high"
    assert parse_severity("longevity: high") == "high"
    assert parse_severity("tenacity: high") == "high"
    assert parse_severity("solidity: high") == "high"
    assert parse_severity("permanence: severe") == "high"
    assert parse_severity("sensitivity stretch: high") is None
    assert parse_severity("priority dominance: high") is None
    assert parse_severity("urgency permanence: high") is None
    assert parse_severity("confidence longevity: high") is None
    assert parse_severity("likelihood tenacity: high") is None
    assert parse_severity("sensitivity solidity: high") is None
    assert parse_severity("stretch: wide") is None
    assert parse_severity("dominance: total") is None
    assert parse_severity("permanence: lasting") is None
    assert parse_severity("longevity: long") is None
    assert parse_severity("tenacity: strong") is None
    assert parse_severity("solidity: firm") is None
    assert parse_severity("solidity: 9") is None


def test_severity_bare_endurance_lifespan_hardiness_toughness_rigidity_stiffness_firmness_sturdiness_labels():
    # Regression: bare endurance/lifespan/hardiness/
    # toughness/rigidity/stiffness/firmness/sturdiness labels
    # recorded no severity; endurance/lifespan/hardiness name
    # how long it lasts, toughness/rigidity/stiffness/
    # firmness/sturdiness how firmly it is established.
    # Other axes and labels naming no level state none.
    assert parse_severity("endurance: high") == "high"
    assert parse_severity("lifespan: critical") == "critical"
    assert parse_severity("hardiness: high") == "high"
    assert parse_severity("toughness: high") == "high"
    assert parse_severity("rigidity: high") == "high"
    assert parse_severity("stiffness: high") == "high"
    assert parse_severity("firmness: high") == "high"
    assert parse_severity("sturdiness: high") == "high"
    assert parse_severity("endurance: severe") == "high"
    assert parse_severity("sensitivity endurance: high") is None
    assert parse_severity("priority lifespan: high") is None
    assert parse_severity("urgency hardiness: high") is None
    assert parse_severity("confidence toughness: high") is None
    assert parse_severity("likelihood rigidity: high") is None
    assert parse_severity("sensitivity stiffness: high") is None
    assert parse_severity("priority firmness: high") is None
    assert parse_severity("urgency sturdiness: high") is None
    assert parse_severity("endurance: lasting") is None
    assert parse_severity("lifespan: long") is None
    assert parse_severity("hardiness: hardy") is None
    assert parse_severity("toughness: tough") is None
    assert parse_severity("rigidity: rigid") is None
    assert parse_severity("stiffness: stiff") is None
    assert parse_severity("firmness: firm") is None
    assert parse_severity("sturdiness: sturdy") is None
    assert parse_severity("sturdiness: 9") is None


def test_severity_bare_resilience_robustness_ruggedness_soundness_durability_vigor_vitality_hardness_labels():
    # Regression: bare resilience/robustness/ruggedness/
    # soundness/durability/vigor/vitality/hardness labels
    # recorded no severity. Other axes and labels naming
    # no level state none.
    assert parse_severity("resilience: high") == "high"
    assert parse_severity("robustness: critical") == "critical"
    assert parse_severity("ruggedness: high") == "high"
    assert parse_severity("soundness: high") == "high"
    assert parse_severity("durability: high") == "high"
    assert parse_severity("vigor: high") == "high"
    assert parse_severity("vitality: high") == "high"
    assert parse_severity("hardness: high") == "high"
    assert parse_severity("resilience: severe") == "high"
    assert parse_severity("sensitivity resilience: high") is None
    assert parse_severity("priority robustness: high") is None
    assert parse_severity("urgency ruggedness: high") is None
    assert parse_severity("confidence soundness: high") is None
    assert parse_severity("likelihood durability: high") is None
    assert parse_severity("sensitivity vigor: high") is None
    assert parse_severity("priority vitality: high") is None
    assert parse_severity("urgency hardness: high") is None
    assert parse_severity("resilience: resilient") is None
    assert parse_severity("robustness: robust") is None
    assert parse_severity("ruggedness: rugged") is None
    assert parse_severity("soundness: sound") is None
    assert parse_severity("durability: durable") is None
    assert parse_severity("vigor: vigorous") is None
    assert parse_severity("vitality: vital") is None
    assert parse_severity("hardness: hard") is None
    assert parse_severity("hardness: 9") is None


def test_severity_bare_might_power_energy_momentum_drive_thrust_labels():
    # Regression: bare might/power/energy/momentum/drive/
    # thrust labels recorded no severity; they name how much
    # force it carries, as strength/potency/vigor already do.
    # Other axes and labels naming no level state none.
    assert parse_severity("might: high") == "high"
    assert parse_severity("power: critical") == "critical"
    assert parse_severity("energy: high") == "high"
    assert parse_severity("momentum: high") == "high"
    assert parse_severity("drive: high") == "high"
    assert parse_severity("thrust: high") == "high"
    assert parse_severity("power: severe") == "high"
    assert parse_severity("sensitivity might: high") is None
    assert parse_severity("priority power: high") is None
    assert parse_severity("urgency energy: high") is None
    assert parse_severity("confidence momentum: high") is None
    assert parse_severity("likelihood drive: high") is None
    assert parse_severity("sensitivity thrust: high") is None
    assert parse_severity("might: mighty") is None
    assert parse_severity("power: powerful") is None
    assert parse_severity("energy: energetic") is None
    assert parse_severity("momentum: moving") is None
    assert parse_severity("drive: driven") is None
    assert parse_severity("thrust: thrusting") is None
    assert parse_severity("thrust: 9") is None


def test_severity_bare_flexibility_elasticity_adaptability_versatility_extensibility_modularity_cohesion_simplicity_complexity_labels():
    # Regression: bare flexibility/elasticity/adaptability/
    # versatility/extensibility/modularity/cohesion/
    # simplicity/complexity labels recorded no severity; they
    # name the extent of the property, as scope/breadth
    # already do. Other axes and labels naming no level
    # state none.
    assert parse_severity("flexibility: high") == "high"
    assert parse_severity("elasticity: critical") == "critical"
    assert parse_severity("adaptability: high") == "high"
    assert parse_severity("versatility: high") == "high"
    assert parse_severity("extensibility: high") == "high"
    assert parse_severity("modularity: critical") == "critical"
    assert parse_severity("cohesion: high") == "high"
    assert parse_severity("simplicity: high") == "high"
    assert parse_severity("complexity: high") == "high"
    assert parse_severity("complexity: severe") == "high"
    assert parse_severity("sensitivity flexibility: high") is None
    assert parse_severity("priority elasticity: high") is None
    assert parse_severity("urgency adaptability: high") is None
    assert parse_severity("confidence versatility: high") is None
    assert parse_severity("likelihood extensibility: high") is None
    assert parse_severity("sensitivity modularity: high") is None
    assert parse_severity("priority cohesion: high") is None
    assert parse_severity("urgency simplicity: high") is None
    assert parse_severity("confidence complexity: high") is None
    assert parse_severity("flexibility: flexible") is None
    assert parse_severity("elasticity: elastic") is None
    assert parse_severity("adaptability: adaptable") is None
    assert parse_severity("versatility: versatile") is None
    assert parse_severity("extensibility: extensible") is None
    assert parse_severity("modularity: modular") is None
    assert parse_severity("cohesion: cohesive") is None
    assert parse_severity("simplicity: simple") is None
    assert parse_severity("complexity: complex") is None
    assert parse_severity("complexity: 9") is None



def test_severity_bare_clarity_readability_maintainability_testability_portability_reusability_coupling_labels():
    # Regression: bare clarity/readability/maintainability/
    # testability/portability/reusability/coupling labels
    # recorded no severity; they name the extent of the
    # property, as scope/breadth already do. Other axes and
    # labels naming no level state none.
    assert parse_severity("clarity: high") == "high"
    assert parse_severity("readability: critical") == "critical"
    assert parse_severity("maintainability: high") == "high"
    assert parse_severity("testability: high") == "high"
    assert parse_severity("portability: high") == "high"
    assert parse_severity("reusability: critical") == "critical"
    assert parse_severity("coupling: high") == "high"
    assert parse_severity("coupling: severe") == "high"
    assert parse_severity("sensitivity clarity: high") is None
    assert parse_severity("priority readability: high") is None
    assert parse_severity("urgency maintainability: high") is None
    assert parse_severity("confidence testability: high") is None
    assert parse_severity("likelihood portability: high") is None
    assert parse_severity("sensitivity reusability: high") is None
    assert parse_severity("priority coupling: high") is None
    assert parse_severity("clarity: clear") is None
    assert parse_severity("readability: readable") is None
    assert parse_severity("maintainability: maintainable") is None
    assert parse_severity("testability: testable") is None
    assert parse_severity("portability: portable") is None
    assert parse_severity("reusability: reusable") is None
    assert parse_severity("coupling: coupled") is None
    assert parse_severity("coupling: 9") is None


def test_severity_bare_reliability_stability_scalability_efficiency_availability_consistency_accuracy_labels():
    # Regression: bare reliability/stability/scalability/
    # efficiency/availability/consistency/accuracy labels
    # recorded no severity; they name the extent of the
    # property, as scope/breadth already do. Other axes and
    # labels naming no level state none.
    assert parse_severity("reliability: high") == "high"
    assert parse_severity("stability: critical") == "critical"
    assert parse_severity("scalability: high") == "high"
    assert parse_severity("efficiency: high") == "high"
    assert parse_severity("availability: high") == "high"
    assert parse_severity("consistency: critical") == "critical"
    assert parse_severity("accuracy: high") == "high"
    assert parse_severity("reliability: severe") == "high"
    assert parse_severity("sensitivity reliability: high") is None
    assert parse_severity("priority stability: high") is None
    assert parse_severity("urgency scalability: high") is None
    assert parse_severity("confidence efficiency: high") is None
    assert parse_severity("likelihood availability: high") is None
    assert parse_severity("sensitivity consistency: high") is None
    assert parse_severity("priority accuracy: high") is None
    assert parse_severity("reliability: reliable") is None
    assert parse_severity("stability: stable") is None
    assert parse_severity("scalability: scalable") is None
    assert parse_severity("efficiency: efficient") is None
    assert parse_severity("availability: available") is None
    assert parse_severity("consistency: consistent") is None
    assert parse_severity("accuracy: accurate") is None
    assert parse_severity("accuracy: 9") is None


def test_severity_bare_precision_validity_correctness_interoperability_compatibility_usability_accessibility_labels():
    # Regression: bare precision/validity/correctness/
    # interoperability/compatibility/usability/
    # accessibility labels recorded no severity; they
    # name the extent of the property, as scope/breadth
    # already do. Other axes and labels naming no level
    # state none.
    assert parse_severity("precision: high") == "high"
    assert parse_severity("validity: critical") == "critical"
    assert parse_severity("correctness: high") == "high"
    assert parse_severity("interoperability: high") == "high"
    assert parse_severity("compatibility: high") == "high"
    assert parse_severity("usability: critical") == "critical"
    assert parse_severity("accessibility: high") == "high"
    assert parse_severity("precision: severe") == "high"
    assert parse_severity("sensitivity precision: high") is None
    assert parse_severity("priority validity: high") is None
    assert parse_severity("urgency correctness: high") is None
    assert parse_severity("confidence interoperability: high") is None
    assert parse_severity("likelihood compatibility: high") is None
    assert parse_severity("sensitivity usability: high") is None
    assert parse_severity("priority accessibility: high") is None
    assert parse_severity("precision: precise") is None
    assert parse_severity("validity: valid") is None
    assert parse_severity("correctness: correct") is None
    assert parse_severity("interoperability: interoperable") is None
    assert parse_severity("compatibility: compatible") is None
    assert parse_severity("usability: usable") is None
    assert parse_severity("accessibility: accessible") is None
    assert parse_severity("precision: 9") is None


def test_severity_bare_observability_traceability_auditability_recoverability_performance_throughput_latency_capacity_maturity_quality_labels():
    # Regression: bare observability/traceability/
    # auditability/recoverability/performance/throughput/
    # latency/capacity/maturity/quality labels recorded
    # no severity; they name the extent of the property,
    # as scope/breadth already do. Other axes and labels
    # naming no level state none.
    assert parse_severity("observability: high") == "high"
    assert parse_severity("traceability: high") == "high"
    assert parse_severity("auditability: high") == "high"
    assert parse_severity("recoverability: critical") == "critical"
    assert parse_severity("performance: high") == "high"
    assert parse_severity("throughput: high") == "high"
    assert parse_severity("latency: high") == "high"
    assert parse_severity("capacity: high") == "high"
    assert parse_severity("maturity: critical") == "critical"
    assert parse_severity("quality: high") == "high"
    assert parse_severity("observability: severe") == "high"
    assert parse_severity("sensitivity observability: high") is None
    assert parse_severity("priority traceability: high") is None
    assert parse_severity("urgency auditability: high") is None
    assert parse_severity("confidence recoverability: high") is None
    assert parse_severity("likelihood performance: high") is None
    assert parse_severity("sensitivity throughput: high") is None
    assert parse_severity("priority latency: high") is None
    assert parse_severity("urgency capacity: high") is None
    assert parse_severity("confidence maturity: high") is None
    assert parse_severity("likelihood quality: high") is None
    assert parse_severity("observability: observable") is None
    assert parse_severity("traceability: traceable") is None
    assert parse_severity("auditability: auditable") is None
    assert parse_severity("recoverability: recoverable") is None
    assert parse_severity("performance: performant") is None
    assert parse_severity("throughput: fast") is None
    assert parse_severity("latency: slow") is None
    assert parse_severity("capacity: large") is None
    assert parse_severity("maturity: mature") is None
    assert parse_severity("quality: good") is None
    assert parse_severity("quality: 9") is None


def test_severity_bare_dependability_safety_security_integrity_confidentiality_authenticity_accountability_nonrepudiation_labels():
    # Regression: bare dependability/safety/security/
    # integrity/confidentiality/authenticity/
    # accountability/nonrepudiation labels recorded no
    # severity; they name the extent of the property,
    # as scope/breadth already do. Other axes and labels
    # naming no level state none.
    assert parse_severity("dependability: high") == "high"
    assert parse_severity("safety: high") == "high"
    assert parse_severity("security: critical") == "critical"
    assert parse_severity("integrity: high") == "high"
    assert parse_severity("confidentiality: high") == "high"
    assert parse_severity("authenticity: high") == "high"
    assert parse_severity("accountability: high") == "high"
    assert parse_severity("nonrepudiation: critical") == "critical"
    assert parse_severity("security: severe") == "high"
    assert parse_severity("sensitivity dependability: high") is None
    assert parse_severity("priority safety: high") is None
    assert parse_severity("urgency security: high") is None
    assert parse_severity("confidence integrity: high") is None
    assert parse_severity("likelihood confidentiality: high") is None
    assert parse_severity("sensitivity authenticity: high") is None
    assert parse_severity("priority accountability: high") is None
    assert parse_severity("urgency nonrepudiation: high") is None
    assert parse_severity("dependability: dependable") is None
    assert parse_severity("safety: safe") is None
    assert parse_severity("security: secure") is None
    assert parse_severity("integrity: intact") is None
    assert parse_severity("confidentiality: confidential") is None
    assert parse_severity("authenticity: authentic") is None
    assert parse_severity("accountability: accountable") is None
    assert parse_severity("nonrepudiation: proven") is None
    assert parse_severity("security: 9") is None


def test_severity_bare_privacy_anonymity_transparency_compliance_labels():
    # Regression: bare privacy/anonymity/transparency/
    # compliance labels recorded no severity; they name
    # the extent of the property, as scope/breadth already
    # do. Other axes and labels naming no level state none.
    assert parse_severity("privacy: high") == "high"
    assert parse_severity("anonymity: high") == "high"
    assert parse_severity("transparency: critical") == "critical"
    assert parse_severity("compliance: high") == "high"
    assert parse_severity("privacy: severe") == "high"
    assert parse_severity("sensitivity privacy: high") is None
    assert parse_severity("priority anonymity: high") is None
    assert parse_severity("urgency transparency: high") is None
    assert parse_severity("confidence compliance: high") is None
    assert parse_severity("likelihood privacy: high") is None
    assert parse_severity("privacy: private") is None
    assert parse_severity("anonymity: anonymous") is None
    assert parse_severity("transparency: transparent") is None
    assert parse_severity("compliance: compliant") is None
    assert parse_severity("privacy: 9") is None
    assert parse_severity("security: high") == "high"


def test_severity_bare_governance_assurance_labels():
    # Regression: bare governance/assurance labels
    # recorded no severity; they name the extent of the
    # property, as scope/breadth already do. Other axes
    # and labels naming no level state none.
    assert parse_severity("governance: high") == "high"
    assert parse_severity("assurance: high") == "high"
    assert parse_severity("governance: critical") == "critical"
    assert parse_severity("assurance: severe") == "high"
    assert parse_severity("sensitivity governance: high") is None
    assert parse_severity("priority assurance: high") is None
    assert parse_severity("urgency governance: high") is None
    assert parse_severity("confidence assurance: high") is None
    assert parse_severity("likelihood governance: high") is None
    assert parse_severity("governance: governed") is None
    assert parse_severity("assurance: assured") is None
    assert parse_severity("governance: 9") is None
    assert parse_severity("privacy: high") == "high"


def test_severity_bare_stewardship_oversight_supervision_monitoring_enforcement_labels():
    # Regression: bare stewardship/oversight/supervision/
    # monitoring/enforcement labels recorded no severity;
    # they name the extent of the property, as scope/
    # breadth already do. Other axes and labels naming
    # no level state none.
    assert parse_severity("stewardship: high") == "high"
    assert parse_severity("oversight: high") == "high"
    assert parse_severity("supervision: critical") == "critical"
    assert parse_severity("monitoring: severe") == "high"
    assert parse_severity("enforcement: high") == "high"
    assert parse_severity("sensitivity stewardship: high") is None
    assert parse_severity("priority oversight: high") is None
    assert parse_severity("urgency supervision: high") is None
    assert parse_severity("confidence monitoring: high") is None
    assert parse_severity("likelihood enforcement: high") is None
    assert parse_severity("stewardship: stewarded") is None
    assert parse_severity("oversight: overseen") is None
    assert parse_severity("supervision: supervised") is None
    assert parse_severity("monitoring: monitored") is None
    assert parse_severity("enforcement: enforced") is None
    assert parse_severity("stewardship: 9") is None
    assert parse_severity("governance: high") == "high"


def test_severity_bare_custody_guardianship_administration_management_control_regulation_policy_labels():
    # Regression: bare custody/guardianship/administration/
    # management/control/regulation/policy labels recorded
    # no severity; they name the extent of the property, as
    # scope/breadth already do. Other axes and labels naming
    # no level state none.
    assert parse_severity("custody: high") == "high"
    assert parse_severity("guardianship: high") == "high"
    assert parse_severity("administration: critical") == "critical"
    assert parse_severity("management: severe") == "high"
    assert parse_severity("control: high") == "high"
    assert parse_severity("regulation: high") == "high"
    assert parse_severity("policy: high") == "high"
    assert parse_severity("sensitivity custody: high") is None
    assert parse_severity("priority guardianship: high") is None
    assert parse_severity("urgency administration: high") is None
    assert parse_severity("confidence management: high") is None
    assert parse_severity("likelihood control: high") is None
    assert parse_severity("sensitivity regulation: high") is None
    assert parse_severity("priority policy: high") is None
    assert parse_severity("custody: custodial") is None
    assert parse_severity("guardianship: guarded") is None
    assert parse_severity("administration: administered") is None
    assert parse_severity("management: managed") is None
    assert parse_severity("control: controlled") is None
    assert parse_severity("regulation: regulated") is None
    assert parse_severity("policy: adopted") is None
    assert parse_severity("custody: 9") is None
    assert parse_severity("stewardship: high") == "high"


def test_severity_bare_ownership_possession_tenure_holding_retention_preservation_safeguarding_protection_labels():
    # Regression: bare ownership/possession/tenure/holding/
    # retention/preservation/safeguarding/protection labels
    # recorded no severity; they name the extent of the
    # property, as scope/breadth already do. Other axes and
    # labels naming no level state none.
    assert parse_severity("ownership: high") == "high"
    assert parse_severity("possession: high") == "high"
    assert parse_severity("tenure: critical") == "critical"
    assert parse_severity("holding: severe") == "high"
    assert parse_severity("retention: high") == "high"
    assert parse_severity("preservation: high") == "high"
    assert parse_severity("safeguarding: high") == "high"
    assert parse_severity("protection: high") == "high"
    assert parse_severity("sensitivity ownership: high") is None
    assert parse_severity("priority possession: high") is None
    assert parse_severity("urgency tenure: high") is None
    assert parse_severity("confidence holding: high") is None
    assert parse_severity("likelihood retention: high") is None
    assert parse_severity("sensitivity preservation: high") is None
    assert parse_severity("priority safeguarding: high") is None
    assert parse_severity("urgency protection: high") is None
    assert parse_severity("ownership: owned") is None
    assert parse_severity("possession: possessed") is None
    assert parse_severity("tenure: tenured") is None
    assert parse_severity("holding: held") is None
    assert parse_severity("retention: retained") is None
    assert parse_severity("preservation: preserved") is None
    assert parse_severity("safeguarding: safeguarded") is None
    assert parse_severity("protection: protected") is None
    assert parse_severity("ownership: 9") is None
    assert parse_severity("custody: high") == "high"


def test_severity_bare_entitlement_access_authorization_permission_licensing_approval_consent_sanction_labels():
    # Regression: bare entitlement/access/authorization/
    # permission/licensing/approval/consent/sanction labels
    # recorded no severity; they name the extent of the
    # property, as scope/breadth already do. Other axes and
    # labels naming no level state none.
    assert parse_severity("entitlement: high") == "high"
    assert parse_severity("access: high") == "high"
    assert parse_severity("authorization: critical") == "critical"
    assert parse_severity("permission: severe") == "high"
    assert parse_severity("licensing: high") == "high"
    assert parse_severity("approval: high") == "high"
    assert parse_severity("consent: high") == "high"
    assert parse_severity("sanction: high") == "high"
    assert parse_severity("sensitivity entitlement: high") is None
    assert parse_severity("priority access: high") is None
    assert parse_severity("urgency authorization: high") is None
    assert parse_severity("confidence permission: high") is None
    assert parse_severity("likelihood licensing: high") is None
    assert parse_severity("sensitivity approval: high") is None
    assert parse_severity("priority consent: high") is None
    assert parse_severity("urgency sanction: high") is None
    assert parse_severity("entitlement: entitled") is None
    assert parse_severity("access: accessed") is None
    assert parse_severity("authorization: authorized") is None
    assert parse_severity("permission: permitted") is None
    assert parse_severity("licensing: licensed") is None
    assert parse_severity("approval: approved") is None
    assert parse_severity("consent: consented") is None
    assert parse_severity("sanction: sanctioned") is None
    assert parse_severity("entitlement: 9") is None
    assert parse_severity("ownership: high") == "high"


def test_severity_bare_authentication_identification_verification_validation_attestation_certification_accreditation_endorsement_labels():
    # Regression: bare authentication/identification/
    # verification/validation/attestation/certification/
    # accreditation/endorsement labels recorded no severity;
    # they name the extent of the property, as scope/breadth
    # already do. Other axes and labels naming no level
    # state none.
    assert parse_severity("authentication: high") == "high"
    assert parse_severity("identification: high") == "high"
    assert parse_severity("verification: critical") == "critical"
    assert parse_severity("validation: severe") == "high"
    assert parse_severity("attestation: high") == "high"
    assert parse_severity("certification: high") == "high"
    assert parse_severity("accreditation: high") == "high"
    assert parse_severity("endorsement: high") == "high"
    assert parse_severity("sensitivity authentication: high") is None
    assert parse_severity("priority identification: high") is None
    assert parse_severity("urgency verification: high") is None
    assert parse_severity("confidence validation: high") is None
    assert parse_severity("likelihood attestation: high") is None
    assert parse_severity("sensitivity certification: high") is None
    assert parse_severity("priority accreditation: high") is None
    assert parse_severity("urgency endorsement: high") is None
    assert parse_severity("authentication: authenticated") is None
    assert parse_severity("identification: identified") is None
    assert parse_severity("verification: verified") is None
    assert parse_severity("validation: validated") is None
    assert parse_severity("attestation: attested") is None
    assert parse_severity("certification: certified") is None
    assert parse_severity("accreditation: accredited") is None
    assert parse_severity("endorsement: endorsed") is None
    assert parse_severity("authentication: 9") is None
    assert parse_severity("entitlement: high") == "high"


def test_severity_bare_recognition_acceptance_admission_enrollment_registration_membership_affiliation_association_labels():
    # Regression: bare recognition/acceptance/admission/
    # enrollment/registration/membership/affiliation/
    # association labels recorded no severity; they name
    # the extent of the property, as scope/breadth already
    # do. Other axes and labels naming no level state none.
    assert parse_severity("recognition: high") == "high"
    assert parse_severity("acceptance: high") == "high"
    assert parse_severity("admission: critical") == "critical"
    assert parse_severity("enrollment: severe") == "high"
    assert parse_severity("registration: high") == "high"
    assert parse_severity("membership: high") == "high"
    assert parse_severity("affiliation: high") == "high"
    assert parse_severity("association: high") == "high"
    assert parse_severity("sensitivity recognition: high") is None
    assert parse_severity("priority acceptance: high") is None
    assert parse_severity("urgency admission: high") is None
    assert parse_severity("confidence enrollment: high") is None
    assert parse_severity("likelihood registration: high") is None
    assert parse_severity("sensitivity membership: high") is None
    assert parse_severity("priority affiliation: high") is None
    assert parse_severity("urgency association: high") is None
    assert parse_severity("recognition: recognized") is None
    assert parse_severity("acceptance: accepted") is None
    assert parse_severity("admission: admitted") is None
    assert parse_severity("enrollment: enrolled") is None
    assert parse_severity("registration: registered") is None
    assert parse_severity("membership: member") is None
    assert parse_severity("affiliation: affiliated") is None
    assert parse_severity("association: associated") is None
    assert parse_severity("recognition: 9") is None
    assert parse_severity("authentication: high") == "high"


def test_severity_bare_inclusion_integration_incorporation_unification_consolidation_amalgamation_merger_combination_labels():
    # Regression: bare inclusion/integration/incorporation/
    # unification/consolidation/amalgamation/merger/
    # combination labels recorded no severity; they name
    # the extent of the property, as scope/breadth already
    # do. Other axes and labels naming no level state none.
    assert parse_severity("inclusion: high") == "high"
    assert parse_severity("integration: high") == "high"
    assert parse_severity("incorporation: critical") == "critical"
    assert parse_severity("unification: severe") == "high"
    assert parse_severity("consolidation: high") == "high"
    assert parse_severity("amalgamation: high") == "high"
    assert parse_severity("merger: high") == "high"
    assert parse_severity("combination: high") == "high"
    assert parse_severity("sensitivity inclusion: high") is None
    assert parse_severity("priority integration: high") is None
    assert parse_severity("urgency incorporation: high") is None
    assert parse_severity("confidence unification: high") is None
    assert parse_severity("likelihood consolidation: high") is None
    assert parse_severity("sensitivity amalgamation: high") is None
    assert parse_severity("priority merger: high") is None
    assert parse_severity("urgency combination: high") is None
    assert parse_severity("inclusion: included") is None
    assert parse_severity("integration: integrated") is None
    assert parse_severity("incorporation: incorporated") is None
    assert parse_severity("unification: unified") is None
    assert parse_severity("consolidation: consolidated") is None
    assert parse_severity("amalgamation: amalgamated") is None
    assert parse_severity("merger: merged") is None
    assert parse_severity("combination: combined") is None
    assert parse_severity("inclusion: 9") is None
    assert parse_severity("recognition: high") == "high"


def test_severity_bare_participation_engagement_involvement_contribution_collaboration_cooperation_coordination_interaction_labels():
    # Regression: bare participation/engagement/involvement/
    # contribution/collaboration/cooperation/coordination/
    # interaction labels recorded no severity; they name
    # the extent of the property, as scope/breadth already
    # do. Other axes and labels naming no level state none.
    assert parse_severity("participation: high") == "high"
    assert parse_severity("engagement: high") == "high"
    assert parse_severity("involvement: critical") == "critical"
    assert parse_severity("contribution: severe") == "high"
    assert parse_severity("collaboration: high") == "high"
    assert parse_severity("cooperation: high") == "high"
    assert parse_severity("coordination: high") == "high"
    assert parse_severity("interaction: high") == "high"
    assert parse_severity("sensitivity participation: high") is None
    assert parse_severity("priority engagement: high") is None
    assert parse_severity("urgency involvement: high") is None
    assert parse_severity("confidence contribution: high") is None
    assert parse_severity("likelihood collaboration: high") is None
    assert parse_severity("sensitivity cooperation: high") is None
    assert parse_severity("priority coordination: high") is None
    assert parse_severity("urgency interaction: high") is None
    assert parse_severity("participation: participated") is None
    assert parse_severity("engagement: engaged") is None
    assert parse_severity("involvement: involved") is None
    assert parse_severity("contribution: contributed") is None
    assert parse_severity("collaboration: collaborated") is None
    assert parse_severity("cooperation: cooperated") is None
    assert parse_severity("coordination: coordinated") is None
    assert parse_severity("interaction: interacted") is None
    assert parse_severity("participation: 9") is None
    assert parse_severity("inclusion: high") == "high"

def test_severity_bare_communication_connection_contact_dialogue_discussion_conversation_correspondence_messaging_labels():
    # Regression: bare communication/connection/contact/
    # dialogue/discussion/conversation/correspondence/
    # messaging labels recorded no severity; they name
    # the extent of the property, as scope/breadth already
    # do. Other axes and labels naming no level state none.
    assert parse_severity("communication: high") == "high"
    assert parse_severity("connection: high") == "high"
    assert parse_severity("contact: critical") == "critical"
    assert parse_severity("dialogue: severe") == "high"
    assert parse_severity("discussion: high") == "high"
    assert parse_severity("conversation: high") == "high"
    assert parse_severity("correspondence: high") == "high"
    assert parse_severity("messaging: high") == "high"
    assert parse_severity("sensitivity communication: high") is None
    assert parse_severity("priority connection: high") is None
    assert parse_severity("urgency contact: high") is None
    assert parse_severity("confidence dialogue: high") is None
    assert parse_severity("likelihood discussion: high") is None
    assert parse_severity("sensitivity conversation: high") is None
    assert parse_severity("priority correspondence: high") is None
    assert parse_severity("urgency messaging: high") is None
    assert parse_severity("communication: communicated") is None
    assert parse_severity("connection: connected") is None
    assert parse_severity("contact: contacted") is None
    assert parse_severity("dialogue: dialogued") is None
    assert parse_severity("discussion: discussed") is None
    assert parse_severity("conversation: conversed") is None
    assert parse_severity("correspondence: corresponded") is None
    assert parse_severity("messaging: messaged") is None
    assert parse_severity("communication: 9") is None
    assert parse_severity("participation: high") == "high"

def test_severity_bare_exchange_transmission_reception_delivery_dispatch_receipt_acknowledgement_response_labels():
    # Regression: bare exchange/transmission/reception/
    # delivery/dispatch/receipt/acknowledgement/response
    # labels recorded no severity; they name the extent
    # of the property, as scope/breadth already do. Other
    # axes and labels naming no level state none.
    assert parse_severity("exchange: high") == "high"
    assert parse_severity("transmission: high") == "high"
    assert parse_severity("reception: critical") == "critical"
    assert parse_severity("delivery: severe") == "high"
    assert parse_severity("dispatch: high") == "high"
    assert parse_severity("receipt: high") == "high"
    assert parse_severity("acknowledgement: high") == "high"
    assert parse_severity("response: high") == "high"
    assert parse_severity("sensitivity exchange: high") is None
    assert parse_severity("priority transmission: high") is None
    assert parse_severity("urgency reception: high") is None
    assert parse_severity("confidence delivery: high") is None
    assert parse_severity("likelihood dispatch: high") is None
    assert parse_severity("sensitivity receipt: high") is None
    assert parse_severity("priority acknowledgement: high") is None
    assert parse_severity("urgency response: high") is None
    assert parse_severity("exchange: exchanged") is None
    assert parse_severity("transmission: transmitted") is None
    assert parse_severity("reception: received") is None
    assert parse_severity("delivery: delivered") is None
    assert parse_severity("dispatch: dispatched") is None
    assert parse_severity("receipt: received") is None
    assert parse_severity("acknowledgement: acknowledged") is None
    assert parse_severity("response: responded") is None
    assert parse_severity("exchange: 9") is None
    assert parse_severity("communication: high") == "high"

def test_severity_bare_outreach_notification_alerting_broadcast_publication_announcement_declaration_statement_labels():
    # Regression: bare outreach/notification/alerting/
    # broadcast/publication/announcement/declaration/
    # statement labels recorded no severity; they name
    # the extent of the property, as scope/breadth
    # already do. Other axes and labels naming no level
    # state none.
    assert parse_severity("outreach: high") == "high"
    assert parse_severity("notification: high") == "high"
    assert parse_severity("alerting: critical") == "critical"
    assert parse_severity("broadcast: severe") == "high"
    assert parse_severity("publication: high") == "high"
    assert parse_severity("announcement: high") == "high"
    assert parse_severity("declaration: high") == "high"
    assert parse_severity("statement: high") == "high"
    assert parse_severity("sensitivity outreach: high") is None
    assert parse_severity("priority notification: high") is None
    assert parse_severity("urgency alerting: high") is None
    assert parse_severity("confidence broadcast: high") is None
    assert parse_severity("likelihood publication: high") is None
    assert parse_severity("sensitivity announcement: high") is None
    assert parse_severity("priority declaration: high") is None
    assert parse_severity("urgency statement: high") is None
    assert parse_severity("outreach: outreached") is None
    assert parse_severity("notification: notified") is None
    assert parse_severity("alerting: alerted") is None
    assert parse_severity("broadcast: broadcasted") is None
    assert parse_severity("publication: published") is None
    assert parse_severity("announcement: announced") is None
    assert parse_severity("declaration: declared") is None
    assert parse_severity("statement: stated") is None
    assert parse_severity("outreach: 9") is None
    assert parse_severity("exchange: high") == "high"

def test_severity_bare_briefing_summary_report_memo_note_update_advisory_bulletin_labels():
    # Regression: bare briefing/summary/report/memo/
    # note/update/advisory/bulletin labels recorded no
    # severity; they name the extent of the property,
    # as scope/breadth already do. Other axes and labels
    # naming no level state none.
    assert parse_severity("briefing: high") == "high"
    assert parse_severity("summary: high") == "high"
    assert parse_severity("report: critical") == "critical"
    assert parse_severity("memo: severe") == "high"
    assert parse_severity("note: high") == "high"
    assert parse_severity("update: high") == "high"
    assert parse_severity("advisory: high") == "high"
    assert parse_severity("bulletin: high") == "high"
    assert parse_severity("sensitivity briefing: high") is None
    assert parse_severity("priority summary: high") is None
    assert parse_severity("urgency report: high") is None
    assert parse_severity("confidence memo: high") is None
    assert parse_severity("likelihood note: high") is None
    assert parse_severity("sensitivity update: high") is None
    assert parse_severity("priority advisory: high") is None
    assert parse_severity("urgency bulletin: high") is None
    assert parse_severity("briefing: briefed") is None
    assert parse_severity("summary: summarized") is None
    assert parse_severity("report: reported") is None
    assert parse_severity("memo: written") is None
    assert parse_severity("note: noted") is None
    assert parse_severity("update: updated") is None
    assert parse_severity("advisory: advised") is None
    assert parse_severity("bulletin: issued") is None
    assert parse_severity("briefing: 9") is None
    assert parse_severity("outreach: high") == "high"

def test_severity_bare_circular_newsletter_digest_journal_log_record_archive_file_labels():
    # Regression: bare circular/newsletter/digest/journal/
    # log/record/archive/file labels recorded no severity;
    # they name the extent of the property, as scope/breadth
    # already do. Other axes and labels naming no level
    # state none.
    assert parse_severity("circular: high") == "high"
    assert parse_severity("newsletter: high") == "high"
    assert parse_severity("digest: critical") == "critical"
    assert parse_severity("journal: severe") == "high"
    assert parse_severity("log: high") == "high"
    assert parse_severity("record: high") == "high"
    assert parse_severity("archive: high") == "high"
    assert parse_severity("file: high") == "high"
    assert parse_severity("sensitivity circular: high") is None
    assert parse_severity("priority newsletter: high") is None
    assert parse_severity("urgency digest: high") is None
    assert parse_severity("confidence journal: high") is None
    assert parse_severity("likelihood log: high") is None
    assert parse_severity("sensitivity record: high") is None
    assert parse_severity("priority archive: high") is None
    assert parse_severity("urgency file: high") is None
    assert parse_severity("circular: circulated") is None
    assert parse_severity("newsletter: sent") is None
    assert parse_severity("digest: digested") is None
    assert parse_severity("journal: written") is None
    assert parse_severity("log: logged") is None
    assert parse_severity("record: recorded") is None
    assert parse_severity("archive: archived") is None
    assert parse_severity("file: filed") is None
    assert parse_severity("circular: 9") is None
    assert parse_severity("briefing: high") == "high"

def test_severity_bare_register_ledger_index_catalogue_inventory_directory_listing_roster_labels():
    # Regression: bare register/ledger/index/catalogue/
    # inventory/directory/listing/roster labels recorded
    # no severity; they name the extent of the property,
    # as scope/breadth already do. Other axes and labels
    # naming no level state none.
    assert parse_severity("register: high") == "high"
    assert parse_severity("ledger: high") == "high"
    assert parse_severity("index: critical") == "critical"
    assert parse_severity("catalogue: severe") == "high"
    assert parse_severity("inventory: high") == "high"
    assert parse_severity("directory: high") == "high"
    assert parse_severity("listing: high") == "high"
    assert parse_severity("roster: high") == "high"
    assert parse_severity("sensitivity register: high") is None
    assert parse_severity("priority ledger: high") is None
    assert parse_severity("urgency index: high") is None
    assert parse_severity("confidence catalogue: high") is None
    assert parse_severity("likelihood inventory: high") is None
    assert parse_severity("sensitivity directory: high") is None
    assert parse_severity("priority listing: high") is None
    assert parse_severity("urgency roster: high") is None
    assert parse_severity("register: registered") is None
    assert parse_severity("ledger: kept") is None
    assert parse_severity("index: indexed") is None
    assert parse_severity("catalogue: catalogued") is None
    assert parse_severity("inventory: counted") is None
    assert parse_severity("directory: listed") is None
    assert parse_severity("listing: listed") is None
    assert parse_severity("roster: listed") is None
    assert parse_severity("register: 9") is None
    assert parse_severity("circular: high") == "high"

def test_severity_bare_schedule_timetable_calendar_agenda_itinerary_table_chart_graph_labels():
    # Regression: bare schedule/timetable/calendar/agenda/
    # itinerary/table/chart/graph labels recorded no
    # severity; they name the extent of the property, as
    # scope/breadth already do. Other axes and labels
    # naming no level state none.
    assert parse_severity("schedule: high") == "high"
    assert parse_severity("timetable: high") == "high"
    assert parse_severity("calendar: critical") == "critical"
    assert parse_severity("agenda: severe") == "high"
    assert parse_severity("itinerary: high") == "high"
    assert parse_severity("table: high") == "high"
    assert parse_severity("chart: high") == "high"
    assert parse_severity("graph: high") == "high"
    assert parse_severity("sensitivity schedule: high") is None
    assert parse_severity("priority timetable: high") is None
    assert parse_severity("urgency calendar: high") is None
    assert parse_severity("confidence agenda: high") is None
    assert parse_severity("likelihood itinerary: high") is None
    assert parse_severity("sensitivity table: high") is None
    assert parse_severity("priority chart: high") is None
    assert parse_severity("urgency graph: high") is None
    assert parse_severity("schedule: scheduled") is None
    assert parse_severity("timetable: timed") is None
    assert parse_severity("calendar: dated") is None
    assert parse_severity("agenda: listed") is None
    assert parse_severity("itinerary: planned") is None
    assert parse_severity("table: tabulated") is None
    assert parse_severity("chart: charted") is None
    assert parse_severity("graph: plotted") is None
    assert parse_severity("schedule: 9") is None
    assert parse_severity("register: high") == "high"

def test_severity_bare_diagram_figure_sketch_drawing_illustration_blueprint_outline_layout_labels():
    # Regression: bare diagram/figure/sketch/drawing/
    # illustration/blueprint/outline/layout labels recorded
    # no severity; they name the extent of the property, as
    # scope/breadth already do. Other axes and labels
    # naming no level state none.
    assert parse_severity("diagram: high") == "high"
    assert parse_severity("figure: high") == "high"
    assert parse_severity("sketch: critical") == "critical"
    assert parse_severity("drawing: severe") == "high"
    assert parse_severity("illustration: high") == "high"
    assert parse_severity("blueprint: high") == "high"
    assert parse_severity("outline: high") == "high"
    assert parse_severity("layout: high") == "high"
    assert parse_severity("sensitivity diagram: high") is None
    assert parse_severity("priority figure: high") is None
    assert parse_severity("urgency sketch: high") is None
    assert parse_severity("confidence drawing: high") is None
    assert parse_severity("likelihood illustration: high") is None
    assert parse_severity("sensitivity blueprint: high") is None
    assert parse_severity("priority outline: high") is None
    assert parse_severity("urgency layout: high") is None
    assert parse_severity("diagram: drawn") is None
    assert parse_severity("figure: numbered") is None
    assert parse_severity("sketch: rough") is None
    assert parse_severity("drawing: sketched") is None
    assert parse_severity("illustration: shown") is None
    assert parse_severity("blueprint: drafted") is None
    assert parse_severity("outline: listed") is None
    assert parse_severity("layout: arranged") is None
    assert parse_severity("diagram: 9") is None
    assert parse_severity("schedule: high") == "high"

def test_severity_bare_map_plan_scheme_design_model_prototype_mockup_wireframe_labels():
    # Regression: bare map/plan/scheme/design/model/
    # prototype/mockup/wireframe labels recorded no
    # severity; they name the extent of the property, as
    # scope/breadth already do. Other axes and labels
    # naming no level state none.
    assert parse_severity("map: high") == "high"
    assert parse_severity("plan: high") == "high"
    assert parse_severity("scheme: critical") == "critical"
    assert parse_severity("design: severe") == "high"
    assert parse_severity("model: high") == "high"
    assert parse_severity("prototype: high") == "high"
    assert parse_severity("mockup: high") == "high"
    assert parse_severity("wireframe: high") == "high"
    assert parse_severity("sensitivity map: high") is None
    assert parse_severity("priority plan: high") is None
    assert parse_severity("urgency scheme: high") is None
    assert parse_severity("confidence design: high") is None
    assert parse_severity("likelihood model: high") is None
    assert parse_severity("sensitivity prototype: high") is None
    assert parse_severity("priority mockup: high") is None
    assert parse_severity("urgency wireframe: high") is None
    assert parse_severity("map: drawn") is None
    assert parse_severity("plan: drafted") is None
    assert parse_severity("scheme: devised") is None
    assert parse_severity("design: sketched") is None
    assert parse_severity("model: built") is None
    assert parse_severity("prototype: tested") is None
    assert parse_severity("mockup: shown") is None
    assert parse_severity("wireframe: framed") is None
    assert parse_severity("map: 9") is None
    assert parse_severity("diagram: high") == "high"


def test_severity_bare_template_pattern_draft_labels():
    # Regression: bare template/pattern/draft labels
    # recorded no severity; they name the extent of the
    # property, as scope/breadth already do. Other axes and
    # labels naming no level state none.
    assert parse_severity("template: high") == "high"
    assert parse_severity("pattern: critical") == "critical"
    assert parse_severity("draft: severe") == "high"
    assert parse_severity("sensitivity template: high") is None
    assert parse_severity("priority pattern: high") is None
    assert parse_severity("urgency draft: high") is None
    assert parse_severity("confidence template: high") is None
    assert parse_severity("likelihood pattern: high") is None
    assert parse_severity("sensitivity draft: high") is None
    assert parse_severity("template: shown") is None
    assert parse_severity("pattern: repeated") is None
    assert parse_severity("draft: written") is None
    assert parse_severity("template: 9") is None
    assert parse_severity("wireframe: high") == "high"


def test_severity_bare_structure_framework_architecture_form_format_style_labels():
    # Regression: bare structure/framework/architecture/
    # form/format/style labels recorded no severity; they
    # name the extent of the property, as scope/breadth
    # already do. Other axes and labels naming no level
    # state none.
    assert parse_severity("structure: high") == "high"
    assert parse_severity("framework: critical") == "critical"
    assert parse_severity("architecture: severe") == "high"
    assert parse_severity("form: medium") == "medium"
    assert parse_severity("format: low") == "low"
    assert parse_severity("style: moderate") == "moderate"
    assert parse_severity("sensitivity structure: high") is None
    assert parse_severity("priority framework: high") is None
    assert parse_severity("urgency architecture: high") is None
    assert parse_severity("confidence form: high") is None
    assert parse_severity("likelihood format: high") is None
    assert parse_severity("sensitivity style: high") is None
    assert parse_severity("structure: shown") is None
    assert parse_severity("framework: named") is None
    assert parse_severity("architecture: drawn") is None
    assert parse_severity("form: filled") is None
    assert parse_severity("format: plain") is None
    assert parse_severity("style: plain") is None
    assert parse_severity("structure: 9") is None
    assert parse_severity("draft: high") == "high"


def test_severity_bare_kind_type_nature_character_shape_mode_manner_genre_variant_version_edition_labels():
    # Regression: bare kind/type/nature/character/shape/mode/
    # manner/genre/variant/version/edition labels recorded no
    # severity; they name the extent of the property, as
    # scope/breadth already do. Other axes and labels naming
    # no level state none.
    assert parse_severity("kind: high") == "high"
    assert parse_severity("type: critical") == "critical"
    assert parse_severity("nature: severe") == "high"
    assert parse_severity("character: medium") == "medium"
    assert parse_severity("shape: low") == "low"
    assert parse_severity("mode: moderate") == "moderate"
    assert parse_severity("manner: high") == "high"
    assert parse_severity("genre: critical") == "critical"
    assert parse_severity("variant: medium") == "medium"
    assert parse_severity("version: low") == "low"
    assert parse_severity("edition: moderate") == "moderate"
    assert parse_severity("sensitivity kind: high") is None
    assert parse_severity("priority type: high") is None
    assert parse_severity("urgency nature: high") is None
    assert parse_severity("confidence character: high") is None
    assert parse_severity("likelihood shape: high") is None
    assert parse_severity("sensitivity mode: high") is None
    assert parse_severity("priority manner: high") is None
    assert parse_severity("urgency genre: high") is None
    assert parse_severity("confidence variant: high") is None
    assert parse_severity("likelihood version: high") is None
    assert parse_severity("sensitivity edition: high") is None
    assert parse_severity("kind: shown") is None
    assert parse_severity("type: named") is None
    assert parse_severity("nature: drawn") is None
    assert parse_severity("character: plain") is None
    assert parse_severity("shape: plain") is None
    assert parse_severity("mode: plain") is None
    assert parse_severity("manner: plain") is None
    assert parse_severity("genre: named") is None
    assert parse_severity("variant: named") is None
    assert parse_severity("version: plain") is None
    assert parse_severity("edition: plain") is None
    assert parse_severity("kind: 9") is None
    assert parse_severity("style: high") == "high"


def test_severity_bare_species_family_group_set_series_line_labels():
    # Regression: bare species/family/group/set/series/line
    # labels recorded no severity; they name the extent of
    # the property, as scope/breadth already do. Other axes
    # and labels naming no level state none.
    assert parse_severity("species: high") == "high"
    assert parse_severity("family: critical") == "critical"
    assert parse_severity("group: severe") == "high"
    assert parse_severity("set: medium") == "medium"
    assert parse_severity("series: low") == "low"
    assert parse_severity("line: moderate") == "moderate"
    assert parse_severity("sensitivity species: high") is None
    assert parse_severity("priority family: high") is None
    assert parse_severity("urgency group: high") is None
    assert parse_severity("confidence set: high") is None
    assert parse_severity("likelihood series: high") is None
    assert parse_severity("sensitivity line: high") is None
    assert parse_severity("species: shown") is None
    assert parse_severity("family: named") is None
    assert parse_severity("group: named") is None
    assert parse_severity("set: plain") is None
    assert parse_severity("series: plain") is None
    assert parse_severity("line: plain") is None
    assert parse_severity("species: 9") is None
    assert parse_severity("kind: high") == "high"


def test_severity_bare_breed_strain_clan_tribe_branch_stock_labels():
    # Regression: bare breed/strain/clan/tribe/branch/stock
    # labels recorded no severity; they name the extent of
    # the property, as scope/breadth already do. Other axes
    # and labels naming no level state none.
    assert parse_severity("breed: high") == "high"
    assert parse_severity("strain: critical") == "critical"
    assert parse_severity("clan: severe") == "high"
    assert parse_severity("tribe: medium") == "medium"
    assert parse_severity("branch: low") == "low"
    assert parse_severity("stock: moderate") == "moderate"
    assert parse_severity("sensitivity breed: high") is None
    assert parse_severity("priority strain: high") is None
    assert parse_severity("urgency clan: high") is None
    assert parse_severity("confidence tribe: high") is None
    assert parse_severity("likelihood branch: high") is None
    assert parse_severity("sensitivity stock: high") is None
    assert parse_severity("breed: shown") is None
    assert parse_severity("strain: named") is None
    assert parse_severity("clan: named") is None
    assert parse_severity("tribe: plain") is None
    assert parse_severity("branch: plain") is None
    assert parse_severity("stock: plain") is None
    assert parse_severity("breed: 9") is None
    assert parse_severity("species: high") == "high"


def test_severity_bare_race_lineage_pedigree_ancestry_descent_heritage_labels():
    # Regression: bare race/lineage/pedigree/ancestry/
    # descent/heritage labels recorded no severity; they
    # name the extent of the property, as scope/breadth
    # already do. Other axes and labels naming no level
    # state none.
    assert parse_severity("race: high") == "high"
    assert parse_severity("lineage: critical") == "critical"
    assert parse_severity("pedigree: severe") == "high"
    assert parse_severity("ancestry: medium") == "medium"
    assert parse_severity("descent: low") == "low"
    assert parse_severity("heritage: moderate") == "moderate"
    assert parse_severity("sensitivity race: high") is None
    assert parse_severity("priority lineage: high") is None
    assert parse_severity("urgency pedigree: high") is None
    assert parse_severity("confidence ancestry: high") is None
    assert parse_severity("likelihood descent: high") is None
    assert parse_severity("sensitivity heritage: high") is None
    assert parse_severity("race: shown") is None
    assert parse_severity("lineage: named") is None
    assert parse_severity("pedigree: named") is None
    assert parse_severity("ancestry: plain") is None
    assert parse_severity("descent: plain") is None
    assert parse_severity("heritage: plain") is None
    assert parse_severity("race: 9") is None
    assert parse_severity("breed: high") == "high"


def test_severity_bare_sort_variety_subtype_genus_labels():
    # Regression: bare sort/variety/subtype/genus labels
    # recorded no severity; they name the extent of the
    # property, as scope/breadth already do. Other axes
    # and labels naming no level state none.
    assert parse_severity("sort: high") == "high"
    assert parse_severity("variety: critical") == "critical"
    assert parse_severity("subtype: severe") == "high"
    assert parse_severity("genus: medium") == "medium"
    assert parse_severity("sort: low") == "low"
    assert parse_severity("variety: moderate") == "moderate"
    assert parse_severity("sensitivity sort: high") is None
    assert parse_severity("priority variety: high") is None
    assert parse_severity("urgency subtype: high") is None
    assert parse_severity("confidence genus: high") is None
    assert parse_severity("likelihood sort: high") is None
    assert parse_severity("sensitivity genus: high") is None
    assert parse_severity("sort: shown") is None
    assert parse_severity("variety: named") is None
    assert parse_severity("subtype: named") is None
    assert parse_severity("genus: plain") is None
    assert parse_severity("sort: plain") is None
    assert parse_severity("variety: plain") is None
    assert parse_severity("sort: 9") is None
    assert parse_severity("race: high") == "high"


def test_severity_bare_division_section_segment_labels():
    # Regression: bare division/section/segment labels
    # recorded no severity; they name the extent of the
    # property, as scope/breadth already do. Other axes
    # and labels naming no level state none.
    assert parse_severity("division: high") == "high"
    assert parse_severity("section: critical") == "critical"
    assert parse_severity("segment: severe") == "high"
    assert parse_severity("division: medium") == "medium"
    assert parse_severity("section: low") == "low"
    assert parse_severity("segment: moderate") == "moderate"
    assert parse_severity("sensitivity division: high") is None
    assert parse_severity("priority section: high") is None
    assert parse_severity("urgency segment: high") is None
    assert parse_severity("confidence division: high") is None
    assert parse_severity("likelihood section: high") is None
    assert parse_severity("sensitivity segment: high") is None
    assert parse_severity("division: shown") is None
    assert parse_severity("section: named") is None
    assert parse_severity("segment: named") is None
    assert parse_severity("division: plain") is None
    assert parse_severity("section: plain") is None
    assert parse_severity("segment: plain") is None
    assert parse_severity("division: 9") is None
    assert parse_severity("sort: high") == "high"


def test_severity_bare_portion_part_piece_fragment_fraction_labels():
    # Regression: bare portion/part/piece/fragment/
    # fraction labels recorded no severity; they name a
    # part of the whole, the extent of the property, as
    # scope/breadth already do. Other axes and labels
    # naming no level state none.
    assert parse_severity("portion: high") == "high"
    assert parse_severity("part: critical") == "critical"
    assert parse_severity("piece: severe") == "high"
    assert parse_severity("fragment: medium") == "medium"
    assert parse_severity("fraction: low") == "low"
    assert parse_severity("portion: moderate") == "moderate"
    assert parse_severity("sensitivity portion: high") is None
    assert parse_severity("priority part: high") is None
    assert parse_severity("urgency piece: high") is None
    assert parse_severity("confidence fragment: high") is None
    assert parse_severity("likelihood fraction: high") is None
    assert parse_severity("sensitivity part: high") is None
    assert parse_severity("portion: shown") is None
    assert parse_severity("part: named") is None
    assert parse_severity("piece: named") is None
    assert parse_severity("fragment: plain") is None
    assert parse_severity("fraction: plain") is None
    assert parse_severity("portion: 9") is None
    assert parse_severity("division: high") == "high"


def test_severity_bare_percentage_percent_ratio_rate_labels():
    # Regression: bare percentage/percent/ratio/rate
    # labels recorded no severity; they name the
    # proportion of the whole, the extent of the
    # property, as fraction already does. Other axes
    # and labels naming no level state none.
    assert parse_severity("percentage: high") == "high"
    assert parse_severity("percent: critical") == "critical"
    assert parse_severity("ratio: severe") == "high"
    assert parse_severity("rate: medium") == "medium"
    assert parse_severity("percentage: low") == "low"
    assert parse_severity("ratio: moderate") == "moderate"
    assert parse_severity("sensitivity percentage: high") is None
    assert parse_severity("priority percent: high") is None
    assert parse_severity("urgency ratio: high") is None
    assert parse_severity("confidence rate: high") is None
    assert parse_severity("likelihood percentage: high") is None
    assert parse_severity("sensitivity ratio: high") is None
    assert parse_severity("percentage: shown") is None
    assert parse_severity("percent: named") is None
    assert parse_severity("ratio: plain") is None
    assert parse_severity("rate: plain") is None
    assert parse_severity("percentage: 9") is None
    assert parse_severity("fraction: high") == "high"


def test_severity_bare_dose_serving_ration_allowance_bit_morsel_scrap_shred_snippet_lump_labels():
    # Regression: bare dose/serving/ration/allowance
    # and bit/morsel/scrap/shred/snippet/lump labels
    # recorded no severity; they name a measured share
    # and a small part of the whole, the extent of the
    # property, as portion/fragment already do. Other
    # axes and labels naming no level state none.
    assert parse_severity("dose: high") == "high"
    assert parse_severity("serving: critical") == "critical"
    assert parse_severity("ration: severe") == "high"
    assert parse_severity("allowance: medium") == "medium"
    assert parse_severity("bit: high") == "high"
    assert parse_severity("morsel: critical") == "critical"
    assert parse_severity("scrap: severe") == "high"
    assert parse_severity("shred: medium") == "medium"
    assert parse_severity("snippet: low") == "low"
    assert parse_severity("lump: moderate") == "moderate"
    assert parse_severity("sensitivity dose: high") is None
    assert parse_severity("priority serving: high") is None
    assert parse_severity("urgency ration: high") is None
    assert parse_severity("confidence allowance: high") is None
    assert parse_severity("likelihood bit: high") is None
    assert parse_severity("sensitivity morsel: high") is None
    assert parse_severity("dose: shown") is None
    assert parse_severity("serving: named") is None
    assert parse_severity("ration: plain") is None
    assert parse_severity("allowance: plain") is None
    assert parse_severity("bit: shown") is None
    assert parse_severity("morsel: plain") is None
    assert parse_severity("scrap: plain") is None
    assert parse_severity("shred: plain") is None
    assert parse_severity("snippet: plain") is None
    assert parse_severity("lump: plain") is None
    assert parse_severity("dose: 9") is None
    assert parse_severity("bit: 9") is None
    assert parse_severity("percentage: high") == "high"
    assert parse_severity("fraction: high") == "high"


def test_severity_bare_slice_share_quota_stake_component_element_unit_module_block_chunk_labels():
    # Regression: bare slice/share/quota/stake and
    # component/element/unit/module/block/chunk labels
    # recorded no severity; they name a measured share
    # and a part of the whole, the extent of the
    # property, as portion/fragment already do. Other
    # axes and labels naming no level state none.
    assert parse_severity("slice: high") == "high"
    assert parse_severity("share: critical") == "critical"
    assert parse_severity("quota: severe") == "high"
    assert parse_severity("stake: medium") == "medium"
    assert parse_severity("component: high") == "high"
    assert parse_severity("element: critical") == "critical"
    assert parse_severity("unit: severe") == "high"
    assert parse_severity("module: medium") == "medium"
    assert parse_severity("block: low") == "low"
    assert parse_severity("chunk: moderate") == "moderate"
    assert parse_severity("sensitivity slice: high") is None
    assert parse_severity("priority share: high") is None
    assert parse_severity("urgency quota: high") is None
    assert parse_severity("confidence stake: high") is None
    assert parse_severity("likelihood component: high") is None
    assert parse_severity("sensitivity chunk: high") is None
    assert parse_severity("slice: shown") is None
    assert parse_severity("share: named") is None
    assert parse_severity("quota: plain") is None
    assert parse_severity("stake: plain") is None
    assert parse_severity("component: shown") is None
    assert parse_severity("element: plain") is None
    assert parse_severity("unit: plain") is None
    assert parse_severity("module: plain") is None
    assert parse_severity("block: plain") is None
    assert parse_severity("chunk: plain") is None
    assert parse_severity("slice: 9") is None
    assert parse_severity("chunk: 9") is None
    assert parse_severity("dose: high") == "high"
    assert parse_severity("bit: high") == "high"


def test_severity_bare_crumb_grain_speck_drop_dash_pinch_trace_nugget_granule_pellet_bead_wedge_hunk_clump_cluster_batch_lot_bunch_bundle_heap_pile_stack_smidgen_iota_atom_particle_molecule_labels():
    # Regression: bare crumb/grain/speck/drop/dash/pinch/
    # trace/nugget/granule/pellet/bead, wedge/hunk/clump/
    # cluster/batch/lot/bunch/bundle/heap/pile/stack and
    # smidgen/iota/atom/particle/molecule labels recorded
    # no severity; they name a tiny, gathered or minute
    # part of the whole, the extent of the property, as
    # fragment already does. Other axes and labels naming
    # no level state none.
    assert parse_severity("crumb: high") == "high"
    assert parse_severity("grain: critical") == "critical"
    assert parse_severity("speck: severe") == "high"
    assert parse_severity("drop: medium") == "medium"
    assert parse_severity("dash: low") == "low"
    assert parse_severity("pinch: moderate") == "moderate"
    assert parse_severity("trace: high") == "high"
    assert parse_severity("nugget: critical") == "critical"
    assert parse_severity("granule: severe") == "high"
    assert parse_severity("pellet: medium") == "medium"
    assert parse_severity("bead: low") == "low"
    assert parse_severity("wedge: high") == "high"
    assert parse_severity("hunk: critical") == "critical"
    assert parse_severity("clump: severe") == "high"
    assert parse_severity("cluster: medium") == "medium"
    assert parse_severity("batch: low") == "low"
    assert parse_severity("lot: moderate") == "moderate"
    assert parse_severity("bunch: high") == "high"
    assert parse_severity("bundle: critical") == "critical"
    assert parse_severity("heap: severe") == "high"
    assert parse_severity("pile: medium") == "medium"
    assert parse_severity("stack: low") == "low"
    assert parse_severity("smidgen: high") == "high"
    assert parse_severity("iota: critical") == "critical"
    assert parse_severity("atom: severe") == "high"
    assert parse_severity("particle: medium") == "medium"
    assert parse_severity("molecule: low") == "low"
    assert parse_severity("sensitivity crumb: high") is None
    assert parse_severity("priority grain: high") is None
    assert parse_severity("urgency wedge: high") is None
    assert parse_severity("confidence stack: high") is None
    assert parse_severity("likelihood molecule: high") is None
    assert parse_severity("sensitivity smidgen: high") is None
    assert parse_severity("crumb: shown") is None
    assert parse_severity("grain: named") is None
    assert parse_severity("drop: plain") is None
    assert parse_severity("trace: plain") is None
    assert parse_severity("wedge: shown") is None
    assert parse_severity("cluster: plain") is None
    assert parse_severity("stack: plain") is None
    assert parse_severity("smidgen: shown") is None
    assert parse_severity("atom: plain") is None
    assert parse_severity("molecule: plain") is None
    assert parse_severity("crumb: 9") is None
    assert parse_severity("stack: 9") is None
    assert parse_severity("slice: high") == "high"
    assert parse_severity("chunk: high") == "high"


def test_severity_bare_shard_sliver_splinter_flake_chip_shaving_paring_sawdust_mote_jot_whit_tittle_scintilla_modicum_trifle_soupcon_handful_fistful_mouthful_spoonful_cupful_helping_dribble_trickle_droplet_driblet_labels():
    # Regression: bare shard/sliver/splinter/flake/chip/
    # shaving/paring/sawdust, mote/jot/whit/tittle/
    # scintilla/modicum/trifle/soupcon and handful/
    # fistful/mouthful/spoonful/cupful/helping/dribble/
    # trickle/droplet/driblet labels recorded no
    # severity; they name a tiny fragment, a minute
    # amount or a small measured share of the whole,
    # the extent of the property, as fragment and
    # portion already do. Other axes and labels naming
    # no level state none.
    assert parse_severity("shard: high") == "high"
    assert parse_severity("sliver: critical") == "critical"
    assert parse_severity("splinter: severe") == "high"
    assert parse_severity("flake: medium") == "medium"
    assert parse_severity("chip: low") == "low"
    assert parse_severity("shaving: moderate") == "moderate"
    assert parse_severity("paring: high") == "high"
    assert parse_severity("sawdust: critical") == "critical"
    assert parse_severity("mote: high") == "high"
    assert parse_severity("jot: critical") == "critical"
    assert parse_severity("whit: severe") == "high"
    assert parse_severity("tittle: medium") == "medium"
    assert parse_severity("scintilla: low") == "low"
    assert parse_severity("modicum: moderate") == "moderate"
    assert parse_severity("trifle: high") == "high"
    assert parse_severity("soupcon: critical") == "critical"
    assert parse_severity("handful: high") == "high"
    assert parse_severity("fistful: critical") == "critical"
    assert parse_severity("mouthful: severe") == "high"
    assert parse_severity("spoonful: medium") == "medium"
    assert parse_severity("cupful: low") == "low"
    assert parse_severity("helping: moderate") == "moderate"
    assert parse_severity("dribble: high") == "high"
    assert parse_severity("trickle: critical") == "critical"
    assert parse_severity("droplet: severe") == "high"
    assert parse_severity("driblet: low") == "low"
    assert parse_severity("sensitivity shard: high") is None
    assert parse_severity("priority mote: high") is None
    assert parse_severity("urgency handful: high") is None
    assert parse_severity("confidence droplet: high") is None
    assert parse_severity("likelihood soupcon: high") is None
    assert parse_severity("sensitivity sliver: high") is None
    assert parse_severity("shard: shown") is None
    assert parse_severity("sliver: named") is None
    assert parse_severity("flake: plain") is None
    assert parse_severity("mote: shown") is None
    assert parse_severity("jot: plain") is None
    assert parse_severity("handful: shown") is None
    assert parse_severity("spoonful: plain") is None
    assert parse_severity("dribble: plain") is None
    assert parse_severity("droplet: plain") is None
    assert parse_severity("shard: 9") is None
    assert parse_severity("handful: 9") is None
    assert parse_severity("crumb: high") == "high"
    assert parse_severity("stack: high") == "high"


def test_severity_bare_sip_gulp_swallow_swig_draught_bite_nibble_taste_sample_dot_fleck_spot_freckle_glimmer_gleam_glint_spark_flash_remnant_residue_leftover_vestige_relic_remains_remainder_rest_labels():
    # Regression: bare sip/gulp/swallow/swig/draught/
    # bite/nibble/taste/sample, dot/fleck/spot/freckle/
    # glimmer/gleam/glint/spark/flash and remnant/
    # residue/leftover/vestige/relic/remains/remainder/
    # rest labels recorded no severity; they name a small
    # consumed share, a tiny visible speck or glint, or
    # a small remaining part of the whole, the extent of
    # the property, as portion and fragment already do.
    # Other axes and labels naming no level state none.
    assert parse_severity("sip: high") == "high"
    assert parse_severity("gulp: critical") == "critical"
    assert parse_severity("swallow: severe") == "high"
    assert parse_severity("swig: medium") == "medium"
    assert parse_severity("draught: low") == "low"
    assert parse_severity("bite: moderate") == "moderate"
    assert parse_severity("nibble: high") == "high"
    assert parse_severity("taste: critical") == "critical"
    assert parse_severity("sample: severe") == "high"
    assert parse_severity("dot: high") == "high"
    assert parse_severity("fleck: critical") == "critical"
    assert parse_severity("spot: severe") == "high"
    assert parse_severity("freckle: medium") == "medium"
    assert parse_severity("glimmer: low") == "low"
    assert parse_severity("gleam: moderate") == "moderate"
    assert parse_severity("glint: high") == "high"
    assert parse_severity("spark: critical") == "critical"
    assert parse_severity("flash: severe") == "high"
    assert parse_severity("remnant: high") == "high"
    assert parse_severity("residue: critical") == "critical"
    assert parse_severity("leftover: severe") == "high"
    assert parse_severity("vestige: medium") == "medium"
    assert parse_severity("relic: low") == "low"
    assert parse_severity("remains: moderate") == "moderate"
    assert parse_severity("remainder: high") == "high"
    assert parse_severity("rest: critical") == "critical"
    assert parse_severity("sensitivity sip: high") is None
    assert parse_severity("priority dot: high") is None
    assert parse_severity("urgency remnant: high") is None
    assert parse_severity("confidence sample: high") is None
    assert parse_severity("likelihood flash: high") is None
    assert parse_severity("sensitivity gulp: high") is None
    assert parse_severity("sip: shown") is None
    assert parse_severity("dot: named") is None
    assert parse_severity("flash: plain") is None
    assert parse_severity("remnant: shown") is None
    assert parse_severity("taste: plain") is None
    assert parse_severity("rest: shown") is None
    assert parse_severity("sample: plain") is None
    assert parse_severity("gleam: plain") is None
    assert parse_severity("relic: plain") is None
    assert parse_severity("sip: 9") is None
    assert parse_severity("dot: 9") is None
    assert parse_severity("remnant: 9") is None
    assert parse_severity("shard: high") == "high"
    assert parse_severity("crumb: high") == "high"


def test_severity_bare_dab_dollop_blob_glob_gob_clod_wad_tuft_wisp_whiff_sniff_puff_waft_scent_aroma_odor_odour_breath_blot_smudge_smear_streak_stain_blemish_mark_scratch_nick_labels():
    # Regression: bare dab/dollop/blob/glob/gob/clod/
    # wad/tuft/wisp, whiff/sniff/puff/waft/scent/aroma/
    # odor/odour/breath and blot/smudge/smear/streak/
    # stain/blemish/mark/scratch/nick labels recorded no
    # severity; they name a small lump or dab, a faint
    # trace, or a tiny mark of the whole, the extent of
    # the property, as fragment and portion already do.
    # Other axes and labels naming no level state none.
    assert parse_severity("dab: high") == "high"
    assert parse_severity("dollop: critical") == "critical"
    assert parse_severity("blob: severe") == "high"
    assert parse_severity("glob: medium") == "medium"
    assert parse_severity("gob: low") == "low"
    assert parse_severity("clod: moderate") == "moderate"
    assert parse_severity("wad: high") == "high"
    assert parse_severity("tuft: critical") == "critical"
    assert parse_severity("wisp: severe") == "high"
    assert parse_severity("whiff: high") == "high"
    assert parse_severity("sniff: critical") == "critical"
    assert parse_severity("puff: severe") == "high"
    assert parse_severity("waft: medium") == "medium"
    assert parse_severity("scent: low") == "low"
    assert parse_severity("aroma: moderate") == "moderate"
    assert parse_severity("odor: high") == "high"
    assert parse_severity("odour: critical") == "critical"
    assert parse_severity("breath: severe") == "high"
    assert parse_severity("blot: high") == "high"
    assert parse_severity("smudge: critical") == "critical"
    assert parse_severity("smear: severe") == "high"
    assert parse_severity("streak: medium") == "medium"
    assert parse_severity("stain: low") == "low"
    assert parse_severity("blemish: moderate") == "moderate"
    assert parse_severity("mark: high") == "high"
    assert parse_severity("scratch: critical") == "critical"
    assert parse_severity("nick: severe") == "high"
    assert parse_severity("sensitivity dab: high") is None
    assert parse_severity("priority whiff: high") is None
    assert parse_severity("urgency blot: high") is None
    assert parse_severity("confidence blob: high") is None
    assert parse_severity("likelihood wisp: high") is None
    assert parse_severity("sensitivity puff: high") is None
    assert parse_severity("dab: shown") is None
    assert parse_severity("whiff: named") is None
    assert parse_severity("blot: plain") is None
    assert parse_severity("glob: shown") is None
    assert parse_severity("scent: plain") is None
    assert parse_severity("mark: shown") is None
    assert parse_severity("tuft: plain") is None
    assert parse_severity("aroma: plain") is None
    assert parse_severity("nick: plain") is None
    assert parse_severity("dab: 9") is None
    assert parse_severity("whiff: 9") is None
    assert parse_severity("blot: 9") is None
    assert parse_severity("sip: high") == "high"
    assert parse_severity("crumb: high") == "high"


def test_severity_bare_whisper_murmur_rustle_hush_sigh_mumble_mutter_groan_instant_moment_blink_jiffy_flicker_flutter_twinkle_heartbeat_hint_tinge_touch_shade_suggestion_inkling_hunch_suspicion_glimpse_glance_peek_peep_labels():
    # Regression: bare whisper/murmur/rustle/hush/sigh/
    # mumble/mutter/groan, instant/moment/blink/jiffy/
    # flicker/flutter/twinkle/heartbeat and hint/tinge/
    # touch/shade/suggestion/inkling/hunch/suspicion/
    # glimpse/glance/peek/peep labels recorded no
    # severity; they name a faint sound, a brief
    # moment, or a faint hint of the whole, the extent
    # of the property, as fragment and portion already
    # do. Other axes and labels naming no level state
    # none.
    assert parse_severity("whisper: high") == "high"
    assert parse_severity("murmur: critical") == "critical"
    assert parse_severity("rustle: severe") == "high"
    assert parse_severity("hush: medium") == "medium"
    assert parse_severity("sigh: low") == "low"
    assert parse_severity("mumble: moderate") == "moderate"
    assert parse_severity("mutter: high") == "high"
    assert parse_severity("groan: critical") == "critical"
    assert parse_severity("instant: high") == "high"
    assert parse_severity("moment: critical") == "critical"
    assert parse_severity("blink: severe") == "high"
    assert parse_severity("jiffy: medium") == "medium"
    assert parse_severity("flicker: low") == "low"
    assert parse_severity("flutter: moderate") == "moderate"
    assert parse_severity("twinkle: high") == "high"
    assert parse_severity("heartbeat: critical") == "critical"
    assert parse_severity("hint: high") == "high"
    assert parse_severity("tinge: critical") == "critical"
    assert parse_severity("touch: severe") == "high"
    assert parse_severity("shade: medium") == "medium"
    assert parse_severity("suggestion: low") == "low"
    assert parse_severity("inkling: moderate") == "moderate"
    assert parse_severity("hunch: high") == "high"
    assert parse_severity("suspicion: critical") == "critical"
    assert parse_severity("glimpse: severe") == "high"
    assert parse_severity("glance: medium") == "medium"
    assert parse_severity("peek: low") == "low"
    assert parse_severity("peep: moderate") == "moderate"
    assert parse_severity("sensitivity whisper: high") is None
    assert parse_severity("priority instant: high") is None
    assert parse_severity("urgency hint: high") is None
    assert parse_severity("confidence murmur: high") is None
    assert parse_severity("likelihood moment: high") is None
    assert parse_severity("sensitivity rustle: high") is None
    assert parse_severity("whisper: shown") is None
    assert parse_severity("instant: named") is None
    assert parse_severity("hint: plain") is None
    assert parse_severity("groan: shown") is None
    assert parse_severity("heartbeat: plain") is None
    assert parse_severity("peep: shown") is None
    assert parse_severity("murmur: plain") is None
    assert parse_severity("moment: plain") is None
    assert parse_severity("touch: plain") is None
    assert parse_severity("whisper: 9") is None
    assert parse_severity("instant: 9") is None
    assert parse_severity("hint: 9") is None
    assert parse_severity("dab: high") == "high"
    assert parse_severity("blot: high") == "high"


def test_severity_bare_gap_crack_crevice_slit_slot_vent_chink_fissure_rift_aperture_labels():
    # Regression: bare gap/crack/crevice/slit/slot/vent/
    # chink/fissure/rift/aperture labels recorded no
    # severity; they name a small opening in the whole,
    # the extent of the property, as fragment and
    # portion already do. Other axes and labels naming
    # no level state none.
    assert parse_severity("gap: high") == "high"
    assert parse_severity("crack: critical") == "critical"
    assert parse_severity("crevice: severe") == "high"
    assert parse_severity("slit: medium") == "medium"
    assert parse_severity("slot: low") == "low"
    assert parse_severity("vent: moderate") == "moderate"
    assert parse_severity("chink: high") == "high"
    assert parse_severity("fissure: critical") == "critical"
    assert parse_severity("rift: severe") == "high"
    assert parse_severity("aperture: medium") == "medium"
    assert parse_severity("sensitivity gap: high") is None
    assert parse_severity("priority crack: high") is None
    assert parse_severity("urgency vent: high") is None
    assert parse_severity("confidence slit: high") is None
    assert parse_severity("likelihood aperture: high") is None
    assert parse_severity("sensitivity fissure: high") is None
    assert parse_severity("gap: shown") is None
    assert parse_severity("crack: named") is None
    assert parse_severity("vent: plain") is None
    assert parse_severity("rift: shown") is None
    assert parse_severity("aperture: plain") is None
    assert parse_severity("slot: shown") is None
    assert parse_severity("chink: plain") is None
    assert parse_severity("crevice: plain") is None
    assert parse_severity("slit: plain") is None
    assert parse_severity("gap: 9") is None
    assert parse_severity("vent: 9") is None
    assert parse_severity("aperture: 9") is None
    assert parse_severity("whisper: high") == "high"
    assert parse_severity("hint: high") == "high"


def test_severity_bare_alley_lane_corridor_passage_channel_duct_shaft_tunnel_bore_hole_labels():
    # Regression: bare alley/lane/corridor/passage/
    # channel/duct/shaft/tunnel/bore/hole labels
    # recorded no severity; they name a narrow passage
    # in the whole, the extent of the property, as
    # fragment and portion already do. Other axes and
    # labels naming no level state none.
    assert parse_severity("alley: high") == "high"
    assert parse_severity("lane: critical") == "critical"
    assert parse_severity("corridor: severe") == "high"
    assert parse_severity("passage: medium") == "medium"
    assert parse_severity("channel: low") == "low"
    assert parse_severity("duct: moderate") == "moderate"
    assert parse_severity("shaft: high") == "high"
    assert parse_severity("tunnel: critical") == "critical"
    assert parse_severity("bore: severe") == "high"
    assert parse_severity("hole: medium") == "medium"
    assert parse_severity("sensitivity alley: high") is None
    assert parse_severity("priority lane: high") is None
    assert parse_severity("urgency duct: high") is None
    assert parse_severity("confidence shaft: high") is None
    assert parse_severity("likelihood hole: high") is None
    assert parse_severity("sensitivity tunnel: high") is None
    assert parse_severity("alley: shown") is None
    assert parse_severity("corridor: named") is None
    assert parse_severity("duct: plain") is None
    assert parse_severity("tunnel: shown") is None
    assert parse_severity("hole: plain") is None
    assert parse_severity("lane: shown") is None
    assert parse_severity("channel: plain") is None
    assert parse_severity("shaft: plain") is None
    assert parse_severity("bore: plain") is None
    assert parse_severity("passage: 9") is None
    assert parse_severity("duct: 9") is None
    assert parse_severity("hole: 9") is None
    assert parse_severity("gap: high") == "high"
    assert parse_severity("aperture: high") == "high"


def test_severity_bare_film_sheet_coat_layer_veneer_skin_membrane_veil_shroud_labels():
    # Regression: bare film/sheet/coat/layer/veneer/
    # skin/membrane/veil/shroud labels recorded no
    # severity; they name a thin layer of the whole,
    # the extent of the property, as fragment and
    # portion already do. Other axes and labels naming
    # no level state none.
    assert parse_severity("film: high") == "high"
    assert parse_severity("sheet: critical") == "critical"
    assert parse_severity("coat: severe") == "high"
    assert parse_severity("layer: medium") == "medium"
    assert parse_severity("veneer: low") == "low"
    assert parse_severity("skin: moderate") == "moderate"
    assert parse_severity("membrane: high") == "high"
    assert parse_severity("veil: critical") == "critical"
    assert parse_severity("shroud: severe") == "high"
    assert parse_severity("sensitivity film: high") is None
    assert parse_severity("priority sheet: high") is None
    assert parse_severity("urgency coat: high") is None
    assert parse_severity("confidence layer: high") is None
    assert parse_severity("likelihood veneer: high") is None
    assert parse_severity("sensitivity shroud: high") is None
    assert parse_severity("film: shown") is None
    assert parse_severity("sheet: named") is None
    assert parse_severity("coat: plain") is None
    assert parse_severity("layer: shown") is None
    assert parse_severity("veneer: plain") is None
    assert parse_severity("skin: shown") is None
    assert parse_severity("membrane: plain") is None
    assert parse_severity("veil: shown") is None
    assert parse_severity("shroud: plain") is None
    assert parse_severity("film: 9") is None
    assert parse_severity("layer: 9") is None
    assert parse_severity("shroud: 9") is None
    assert parse_severity("alley: high") == "high"
    assert parse_severity("hole: high") == "high"


def test_severity_bare_cup_bowl_jar_pot_vessel_flask_bottle_crate_box_case_labels():
    # Regression: bare cup/bowl/jar/pot/vessel/flask/
    # bottle/crate/box/case labels recorded no
    # severity; they name a container holding the
    # whole, the extent of the property, as fragment
    # and portion already do. Other axes and labels
    # naming no level state none.
    assert parse_severity("cup: high") == "high"
    assert parse_severity("bowl: critical") == "critical"
    assert parse_severity("jar: severe") == "high"
    assert parse_severity("pot: medium") == "medium"
    assert parse_severity("vessel: low") == "low"
    assert parse_severity("flask: moderate") == "moderate"
    assert parse_severity("bottle: high") == "high"
    assert parse_severity("crate: critical") == "critical"
    assert parse_severity("box: severe") == "high"
    assert parse_severity("case: high") == "high"
    assert parse_severity("sensitivity cup: high") is None
    assert parse_severity("priority bowl: high") is None
    assert parse_severity("urgency jar: high") is None
    assert parse_severity("confidence pot: high") is None
    assert parse_severity("likelihood vessel: high") is None
    assert parse_severity("sensitivity case: high") is None
    assert parse_severity("cup: shown") is None
    assert parse_severity("bowl: named") is None
    assert parse_severity("jar: plain") is None
    assert parse_severity("pot: shown") is None
    assert parse_severity("vessel: plain") is None
    assert parse_severity("flask: shown") is None
    assert parse_severity("bottle: plain") is None
    assert parse_severity("crate: shown") is None
    assert parse_severity("box: plain") is None
    assert parse_severity("case: shown") is None
    assert parse_severity("cup: 9") is None
    assert parse_severity("box: 9") is None
    assert parse_severity("case: 9") is None
    assert parse_severity("film: high") == "high"
    assert parse_severity("shroud: high") == "high"


def test_severity_bare_cover_wrapper_wrapping_blanket_sheath_sleeve_casing_envelope_hood_lid_cap_labels():
    # Regression: bare cover/wrapper/wrapping/blanket/
    # sheath/sleeve/casing/envelope/hood/lid/cap labels
    # recorded no severity; they name a cover or
    # wrapping over the whole, the extent of the
    # property, as fragment and portion already do.
    # Other axes and labels naming no level state none.
    assert parse_severity("cover: high") == "high"
    assert parse_severity("wrapper: critical") == "critical"
    assert parse_severity("wrapping: severe") == "high"
    assert parse_severity("blanket: medium") == "medium"
    assert parse_severity("sheath: low") == "low"
    assert parse_severity("sleeve: moderate") == "moderate"
    assert parse_severity("casing: high") == "high"
    assert parse_severity("envelope: critical") == "critical"
    assert parse_severity("hood: severe") == "high"
    assert parse_severity("lid: high") == "high"
    assert parse_severity("cap: critical") == "critical"
    assert parse_severity("sensitivity cover: high") is None
    assert parse_severity("priority wrapper: high") is None
    assert parse_severity("urgency wrapping: high") is None
    assert parse_severity("confidence blanket: high") is None
    assert parse_severity("likelihood sheath: high") is None
    assert parse_severity("sensitivity cap: high") is None
    assert parse_severity("cover: shown") is None
    assert parse_severity("wrapper: named") is None
    assert parse_severity("wrapping: plain") is None
    assert parse_severity("blanket: shown") is None
    assert parse_severity("sheath: plain") is None
    assert parse_severity("sleeve: shown") is None
    assert parse_severity("casing: plain") is None
    assert parse_severity("envelope: shown") is None
    assert parse_severity("hood: plain") is None
    assert parse_severity("lid: shown") is None
    assert parse_severity("cap: plain") is None
    assert parse_severity("cover: 9") is None
    assert parse_severity("lid: 9") is None
    assert parse_severity("cap: 9") is None
    assert parse_severity("cup: high") == "high"
    assert parse_severity("film: high") == "high"


def test_severity_bare_edge_rim_brim_verge_margin_border_fringe_hem_seam_labels():
    # Regression: bare edge/rim/brim/verge/margin/
    # border/fringe/hem/seam labels recorded no
    # severity; they name the edge or border of the
    # whole, the extent of the property, as fragment
    # already does. Other axes and labels naming no
    # level state none.
    assert parse_severity("edge: high") == "high"
    assert parse_severity("rim: critical") == "critical"
    assert parse_severity("brim: severe") == "high"
    assert parse_severity("verge: medium") == "medium"
    assert parse_severity("margin: low") == "low"
    assert parse_severity("border: moderate") == "moderate"
    assert parse_severity("fringe: high") == "high"
    assert parse_severity("hem: critical") == "critical"
    assert parse_severity("seam: severe") == "high"
    assert parse_severity("sensitivity edge: high") is None
    assert parse_severity("priority rim: high") is None
    assert parse_severity("urgency verge: high") is None
    assert parse_severity("confidence margin: high") is None
    assert parse_severity("likelihood border: high") is None
    assert parse_severity("sensitivity seam: high") is None
    assert parse_severity("edge: shown") is None
    assert parse_severity("rim: named") is None
    assert parse_severity("brim: plain") is None
    assert parse_severity("verge: shown") is None
    assert parse_severity("margin: plain") is None
    assert parse_severity("border: shown") is None
    assert parse_severity("fringe: plain") is None
    assert parse_severity("hem: shown") is None
    assert parse_severity("seam: plain") is None
    assert parse_severity("edge: 9") is None
    assert parse_severity("border: 9") is None
    assert parse_severity("seam: 9") is None
    assert parse_severity("cover: high") == "high"
    assert parse_severity("cup: high") == "high"


def test_severity_bare_corner_tip_top_bottom_base_foot_head_tail_root_stem_trunk_leaf_petal_seed_labels():
    # Regression: bare corner/tip/top/bottom/base/foot/
    # head/tail/root/stem/trunk/leaf/petal/seed labels
    # recorded no severity; they name a part or
    # extremity of the whole, the extent of the
    # property, as fragment already does. Other axes
    # and labels naming no level state none.
    assert parse_severity("corner: high") == "high"
    assert parse_severity("tip: critical") == "critical"
    assert parse_severity("top: severe") == "high"
    assert parse_severity("bottom: medium") == "medium"
    assert parse_severity("base: low") == "low"
    assert parse_severity("foot: moderate") == "moderate"
    assert parse_severity("head: high") == "high"
    assert parse_severity("tail: critical") == "critical"
    assert parse_severity("root: severe") == "high"
    assert parse_severity("stem: medium") == "medium"
    assert parse_severity("trunk: low") == "low"
    assert parse_severity("leaf: moderate") == "moderate"
    assert parse_severity("petal: high") == "high"
    assert parse_severity("seed: critical") == "critical"
    assert parse_severity("sensitivity corner: high") is None
    assert parse_severity("priority tip: high") is None
    assert parse_severity("urgency top: high") is None
    assert parse_severity("confidence bottom: high") is None
    assert parse_severity("likelihood base: high") is None
    assert parse_severity("sensitivity seed: high") is None
    assert parse_severity("corner: shown") is None
    assert parse_severity("tip: named") is None
    assert parse_severity("top: plain") is None
    assert parse_severity("bottom: shown") is None
    assert parse_severity("base: plain") is None
    assert parse_severity("foot: shown") is None
    assert parse_severity("head: plain") is None
    assert parse_severity("tail: shown") is None
    assert parse_severity("root: plain") is None
    assert parse_severity("stem: shown") is None
    assert parse_severity("trunk: plain") is None
    assert parse_severity("leaf: shown") is None
    assert parse_severity("petal: plain") is None
    assert parse_severity("seed: shown") is None
    assert parse_severity("corner: 9") is None
    assert parse_severity("base: 9") is None
    assert parse_severity("seed: 9") is None
    assert parse_severity("edge: high") == "high"
    assert parse_severity("cover: high") == "high"


def test_severity_bare_stone_rock_pebble_boulder_cliff_crag_peak_summit_ridge_slope_labels():
    # Regression: bare stone/rock/pebble/boulder/cliff/
    # crag/peak/summit/ridge/slope labels recorded no
    # severity; they name a rock mass or raised ground,
    # the extent of the property, as fragment already
    # does. Other axes and labels naming no level
    # state none.
    assert parse_severity("stone: high") == "high"
    assert parse_severity("rock: critical") == "critical"
    assert parse_severity("pebble: severe") == "high"
    assert parse_severity("boulder: medium") == "medium"
    assert parse_severity("cliff: low") == "low"
    assert parse_severity("crag: moderate") == "moderate"
    assert parse_severity("peak: high") == "high"
    assert parse_severity("summit: critical") == "critical"
    assert parse_severity("ridge: severe") == "high"
    assert parse_severity("slope: medium") == "medium"
    assert parse_severity("sensitivity stone: high") is None
    assert parse_severity("priority rock: high") is None
    assert parse_severity("urgency pebble: high") is None
    assert parse_severity("confidence boulder: high") is None
    assert parse_severity("likelihood cliff: high") is None
    assert parse_severity("sensitivity slope: high") is None
    assert parse_severity("stone: shown") is None
    assert parse_severity("rock: named") is None
    assert parse_severity("pebble: plain") is None
    assert parse_severity("boulder: shown") is None
    assert parse_severity("cliff: plain") is None
    assert parse_severity("crag: shown") is None
    assert parse_severity("peak: plain") is None
    assert parse_severity("summit: shown") is None
    assert parse_severity("ridge: plain") is None
    assert parse_severity("slope: shown") is None
    assert parse_severity("stone: 9") is None
    assert parse_severity("cliff: 9") is None
    assert parse_severity("slope: 9") is None
    assert parse_severity("corner: high") == "high"
    assert parse_severity("edge: high") == "high"


def test_severity_bare_incline_gradient_pitch_angle_curve_arc_bend_loop_knot_tie_strap_belt_ribbon_labels():
    # Regression: bare incline/gradient/pitch/angle/curve/
    # arc/bend/loop/knot/tie/strap/belt/ribbon labels
    # recorded no severity; they name a slope, curve or
    # fastening of the whole, the extent of the property,
    # as fragment already does. Other axes and labels
    # naming no level state none.
    assert parse_severity("incline: high") == "high"
    assert parse_severity("gradient: critical") == "critical"
    assert parse_severity("pitch: severe") == "high"
    assert parse_severity("angle: medium") == "medium"
    assert parse_severity("curve: low") == "low"
    assert parse_severity("arc: moderate") == "moderate"
    assert parse_severity("bend: high") == "high"
    assert parse_severity("loop: critical") == "critical"
    assert parse_severity("knot: severe") == "high"
    assert parse_severity("tie: medium") == "medium"
    assert parse_severity("strap: low") == "low"
    assert parse_severity("belt: moderate") == "moderate"
    assert parse_severity("ribbon: high") == "high"
    assert parse_severity("sensitivity incline: high") is None
    assert parse_severity("priority gradient: high") is None
    assert parse_severity("urgency pitch: high") is None
    assert parse_severity("confidence angle: high") is None
    assert parse_severity("likelihood curve: high") is None
    assert parse_severity("sensitivity ribbon: high") is None
    assert parse_severity("incline: shown") is None
    assert parse_severity("gradient: named") is None
    assert parse_severity("pitch: plain") is None
    assert parse_severity("angle: shown") is None
    assert parse_severity("curve: named") is None
    assert parse_severity("arc: plain") is None
    assert parse_severity("bend: shown") is None
    assert parse_severity("loop: named") is None
    assert parse_severity("knot: plain") is None
    assert parse_severity("tie: shown") is None
    assert parse_severity("strap: named") is None
    assert parse_severity("belt: plain") is None
    assert parse_severity("ribbon: shown") is None
    assert parse_severity("incline: 9") is None
    assert parse_severity("angle: 9") is None
    assert parse_severity("ribbon: 9") is None
    assert parse_severity("stone: high") == "high"
    assert parse_severity("corner: high") == "high"


def test_severity_bare_cord_rope_string_thread_wire_cable_chain_link_ring_hoop_circle_disc_plate_slab_tile_brick_beam_plank_board_panel_labels():
    # Regression: bare cord/rope/string/thread/wire/
    # cable/chain/link/ring/hoop/circle/disc/plate/slab/
    # tile/brick/beam/plank/board/panel labels recorded
    # no severity; they name a cord, ring or flat piece
    # of the whole, the extent of the property, as
    # fragment already does. Other axes and labels
    # naming no level state none.
    assert parse_severity("cord: high") == "high"
    assert parse_severity("rope: critical") == "critical"
    assert parse_severity("string: severe") == "high"
    assert parse_severity("thread: medium") == "medium"
    assert parse_severity("wire: low") == "low"
    assert parse_severity("cable: moderate") == "moderate"
    assert parse_severity("chain: high") == "high"
    assert parse_severity("link: critical") == "critical"
    assert parse_severity("ring: severe") == "high"
    assert parse_severity("hoop: medium") == "medium"
    assert parse_severity("circle: low") == "low"
    assert parse_severity("disc: moderate") == "moderate"
    assert parse_severity("plate: high") == "high"
    assert parse_severity("slab: critical") == "critical"
    assert parse_severity("tile: severe") == "high"
    assert parse_severity("brick: medium") == "medium"
    assert parse_severity("beam: low") == "low"
    assert parse_severity("plank: moderate") == "moderate"
    assert parse_severity("board: high") == "high"
    assert parse_severity("panel: critical") == "critical"
    assert parse_severity("sensitivity cord: high") is None
    assert parse_severity("priority rope: high") is None
    assert parse_severity("urgency string: high") is None
    assert parse_severity("confidence thread: high") is None
    assert parse_severity("likelihood wire: high") is None
    assert parse_severity("sensitivity panel: high") is None
    assert parse_severity("cord: shown") is None
    assert parse_severity("rope: named") is None
    assert parse_severity("string: plain") is None
    assert parse_severity("thread: shown") is None
    assert parse_severity("wire: named") is None
    assert parse_severity("cable: plain") is None
    assert parse_severity("chain: shown") is None
    assert parse_severity("link: named") is None
    assert parse_severity("ring: plain") is None
    assert parse_severity("hoop: shown") is None
    assert parse_severity("circle: named") is None
    assert parse_severity("disc: plain") is None
    assert parse_severity("plate: shown") is None
    assert parse_severity("slab: named") is None
    assert parse_severity("tile: plain") is None
    assert parse_severity("brick: shown") is None
    assert parse_severity("beam: named") is None
    assert parse_severity("plank: plain") is None
    assert parse_severity("board: shown") is None
    assert parse_severity("panel: named") is None
    assert parse_severity("cord: 9") is None
    assert parse_severity("circle: 9") is None
    assert parse_severity("panel: 9") is None
    assert parse_severity("ribbon: high") == "high"
    assert parse_severity("stone: high") == "high"


def test_severity_bare_post_pole_pillar_column_tower_wall_fence_gate_door_window_roof_floor_stair_ramp_bridge_arch_dome_vault_labels():
    # Regression: bare post/pole/pillar/column/tower/
    # wall/fence/gate/door/window/roof/floor/stair/
    # ramp/bridge/arch/dome/vault labels recorded no
    # severity; they name a post, wall or roofed part
    # of the whole, the extent of the property, as
    # fragment already does. Other axes and labels
    # naming no level state none.
    assert parse_severity("post: high") == "high"
    assert parse_severity("pole: critical") == "critical"
    assert parse_severity("pillar: severe") == "high"
    assert parse_severity("column: medium") == "medium"
    assert parse_severity("tower: low") == "low"
    assert parse_severity("wall: moderate") == "moderate"
    assert parse_severity("fence: high") == "high"
    assert parse_severity("gate: critical") == "critical"
    assert parse_severity("door: severe") == "high"
    assert parse_severity("window: medium") == "medium"
    assert parse_severity("roof: low") == "low"
    assert parse_severity("floor: moderate") == "moderate"
    assert parse_severity("stair: high") == "high"
    assert parse_severity("ramp: critical") == "critical"
    assert parse_severity("bridge: severe") == "high"
    assert parse_severity("arch: medium") == "medium"
    assert parse_severity("dome: low") == "low"
    assert parse_severity("vault: moderate") == "moderate"
    assert parse_severity("sensitivity post: high") is None
    assert parse_severity("priority column: high") is None
    assert parse_severity("urgency fence: high") is None
    assert parse_severity("confidence window: high") is None
    assert parse_severity("likelihood stair: high") is None
    assert parse_severity("sensitivity vault: high") is None
    assert parse_severity("post: shown") is None
    assert parse_severity("pole: named") is None
    assert parse_severity("pillar: plain") is None
    assert parse_severity("column: shown") is None
    assert parse_severity("tower: named") is None
    assert parse_severity("wall: plain") is None
    assert parse_severity("fence: shown") is None
    assert parse_severity("gate: named") is None
    assert parse_severity("door: plain") is None
    assert parse_severity("window: shown") is None
    assert parse_severity("roof: named") is None
    assert parse_severity("floor: plain") is None
    assert parse_severity("stair: shown") is None
    assert parse_severity("ramp: named") is None
    assert parse_severity("bridge: plain") is None
    assert parse_severity("arch: shown") is None
    assert parse_severity("dome: named") is None
    assert parse_severity("vault: plain") is None
    assert parse_severity("post: 9") is None
    assert parse_severity("roof: 9") is None
    assert parse_severity("vault: 9") is None
    assert parse_severity("panel: high") == "high"
    assert parse_severity("cord: high") == "high"


def test_severity_bare_room_hall_chamber_cave_cavern_cellar_attic_basement_porch_patio_deck_terrace_balcony_ledge_shelf_rack_stand_frame_scaffold_labels():
    # Regression: bare room/hall/chamber/cave/cavern/
    # cellar/attic/basement/porch/patio/deck/terrace/
    # balcony/ledge/shelf/rack/stand/frame/scaffold
    # labels recorded no severity; they name a room,
    # outdoor part or supporting part of the whole, the
    # extent of the property, as fragment already does.
    # Other axes and labels naming no level state none.
    assert parse_severity("room: high") == "high"
    assert parse_severity("hall: critical") == "critical"
    assert parse_severity("chamber: severe") == "high"
    assert parse_severity("cave: medium") == "medium"
    assert parse_severity("cavern: low") == "low"
    assert parse_severity("cellar: moderate") == "moderate"
    assert parse_severity("attic: high") == "high"
    assert parse_severity("basement: critical") == "critical"
    assert parse_severity("porch: severe") == "high"
    assert parse_severity("patio: medium") == "medium"
    assert parse_severity("deck: low") == "low"
    assert parse_severity("terrace: moderate") == "moderate"
    assert parse_severity("balcony: high") == "high"
    assert parse_severity("ledge: critical") == "critical"
    assert parse_severity("shelf: severe") == "high"
    assert parse_severity("rack: medium") == "medium"
    assert parse_severity("stand: low") == "low"
    assert parse_severity("frame: moderate") == "moderate"
    assert parse_severity("scaffold: high") == "high"
    assert parse_severity("sensitivity room: high") is None
    assert parse_severity("priority chamber: high") is None
    assert parse_severity("urgency basement: high") is None
    assert parse_severity("confidence terrace: high") is None
    assert parse_severity("likelihood rack: high") is None
    assert parse_severity("sensitivity scaffold: high") is None
    assert parse_severity("room: shown") is None
    assert parse_severity("hall: named") is None
    assert parse_severity("chamber: plain") is None
    assert parse_severity("cave: shown") is None
    assert parse_severity("cavern: named") is None
    assert parse_severity("cellar: plain") is None
    assert parse_severity("attic: shown") is None
    assert parse_severity("basement: named") is None
    assert parse_severity("porch: plain") is None
    assert parse_severity("patio: shown") is None
    assert parse_severity("deck: named") is None
    assert parse_severity("terrace: plain") is None
    assert parse_severity("balcony: shown") is None
    assert parse_severity("ledge: named") is None
    assert parse_severity("shelf: plain") is None
    assert parse_severity("rack: shown") is None
    assert parse_severity("stand: named") is None
    assert parse_severity("frame: plain") is None
    assert parse_severity("scaffold: shown") is None
    assert parse_severity("room: 9") is None
    assert parse_severity("deck: 9") is None
    assert parse_severity("scaffold: 9") is None
    assert parse_severity("vault: high") == "high"
    assert parse_severity("post: high") == "high"


def test_severity_bare_truss_girder_joist_rafter_stud_lath_shingle_siding_gutter_chimney_hearth_mantel_kitchen_bathroom_bedroom_hallway_stairwell_landing_labels():
    # Regression: bare truss/girder/joist/rafter/stud/lath/s
    # hingle/siding/gutter/chimney/hearth/mantel/kitchen/bat
    # hroom/bedroom/hallway/stairwell/landing labels
    # recorded no severity; they name a structural member,
    # roof or wall part, fireplace part or room of the
    # whole, the extent of the property, as fragment already
    # does. Other axes and labels naming no level state
    # none.
    assert parse_severity("truss: high") == "high"
    assert parse_severity("girder: critical") == "critical"
    assert parse_severity("joist: severe") == "high"
    assert parse_severity("rafter: medium") == "medium"
    assert parse_severity("stud: low") == "low"
    assert parse_severity("lath: moderate") == "moderate"
    assert parse_severity("shingle: high") == "high"
    assert parse_severity("siding: critical") == "critical"
    assert parse_severity("gutter: severe") == "high"
    assert parse_severity("chimney: medium") == "medium"
    assert parse_severity("hearth: low") == "low"
    assert parse_severity("mantel: moderate") == "moderate"
    assert parse_severity("kitchen: high") == "high"
    assert parse_severity("bathroom: critical") == "critical"
    assert parse_severity("bedroom: severe") == "high"
    assert parse_severity("hallway: medium") == "medium"
    assert parse_severity("stairwell: low") == "low"
    assert parse_severity("landing: moderate") == "moderate"
    assert parse_severity("sensitivity truss: high") is None
    assert parse_severity("priority joist: high") is None
    assert parse_severity("urgency gutter: high") is None
    assert parse_severity("confidence chimney: high") is None
    assert parse_severity("likelihood kitchen: high") is None
    assert parse_severity("sensitivity landing: high") is None
    assert parse_severity("truss: shown") is None
    assert parse_severity("girder: named") is None
    assert parse_severity("joist: plain") is None
    assert parse_severity("rafter: shown") is None
    assert parse_severity("stud: named") is None
    assert parse_severity("lath: plain") is None
    assert parse_severity("shingle: shown") is None
    assert parse_severity("siding: named") is None
    assert parse_severity("gutter: plain") is None
    assert parse_severity("chimney: shown") is None
    assert parse_severity("hearth: named") is None
    assert parse_severity("mantel: plain") is None
    assert parse_severity("kitchen: shown") is None
    assert parse_severity("bathroom: named") is None
    assert parse_severity("bedroom: plain") is None
    assert parse_severity("hallway: shown") is None
    assert parse_severity("stairwell: named") is None
    assert parse_severity("landing: plain") is None
    assert parse_severity("truss: 9") is None
    assert parse_severity("gutter: 9") is None
    assert parse_severity("landing: 9") is None
    assert parse_severity("scaffold: high") == "high"
    assert parse_severity("room: high") == "high"


def test_severity_bare_foyer_lobby_vestibule_closet_pantry_laundry_garage_driveway_sidewalk_curb_plaza_courtyard_garden_yard_lawn_field_meadow_labels():
    # Regression: bare
    # foyer/lobby/vestibule/closet/pantry/laundry/garage/driveway/sidewalk/curb/plaza/courtyard/garden/yard/lawn/field/meadow
    # labels recorded no severity; they name an entrance,
    # storage or utility room, or outdoor ground of the
    # whole, the extent of the property, as fragment
    # already does. Other axes and labels naming no level
    # state none.
    assert parse_severity("foyer: high") == "high"
    assert parse_severity("lobby: critical") == "critical"
    assert parse_severity("vestibule: severe") == "high"
    assert parse_severity("closet: medium") == "medium"
    assert parse_severity("pantry: low") == "low"
    assert parse_severity("laundry: moderate") == "moderate"
    assert parse_severity("garage: high") == "high"
    assert parse_severity("driveway: critical") == "critical"
    assert parse_severity("sidewalk: severe") == "high"
    assert parse_severity("curb: medium") == "medium"
    assert parse_severity("plaza: low") == "low"
    assert parse_severity("courtyard: moderate") == "moderate"
    assert parse_severity("garden: high") == "high"
    assert parse_severity("yard: critical") == "critical"
    assert parse_severity("lawn: severe") == "high"
    assert parse_severity("field: medium") == "medium"
    assert parse_severity("meadow: low") == "low"
    assert parse_severity("sensitivity foyer: high") is None
    assert parse_severity("priority closet: high") is None
    assert parse_severity("urgency garage: high") is None
    assert parse_severity("confidence plaza: high") is None
    assert parse_severity("likelihood garden: high") is None
    assert parse_severity("sensitivity meadow: high") is None
    assert parse_severity("foyer: shown") is None
    assert parse_severity("lobby: named") is None
    assert parse_severity("vestibule: plain") is None
    assert parse_severity("closet: shown") is None
    assert parse_severity("pantry: named") is None
    assert parse_severity("laundry: plain") is None
    assert parse_severity("garage: shown") is None
    assert parse_severity("driveway: named") is None
    assert parse_severity("sidewalk: plain") is None
    assert parse_severity("curb: shown") is None
    assert parse_severity("plaza: named") is None
    assert parse_severity("courtyard: plain") is None
    assert parse_severity("garden: shown") is None
    assert parse_severity("yard: named") is None
    assert parse_severity("lawn: plain") is None
    assert parse_severity("field: shown") is None
    assert parse_severity("meadow: named") is None
    assert parse_severity("foyer: 9") is None
    assert parse_severity("garage: 9") is None
    assert parse_severity("meadow: 9") is None
    assert parse_severity("landing: high") == "high"
    assert parse_severity("scaffold: high") == "high"


def test_severity_bare_orchard_vineyard_pasture_prairie_desert_forest_jungle_swamp_marsh_pond_lake_river_stream_creek_waterfall_cliffside_hillside_valley_canyon_labels():
    # Regression: bare
    # orchard/vineyard/pasture/prairie/desert/forest/jungle/swamp/marsh/pond/lake/river/stream/creek/waterfall/cliffside/hillside/valley/canyon
    # labels recorded no severity; they name cultivated,
    # wild or water ground of the whole, the extent of
    # the property, as fragment already does. Other axes
    # and labels naming no level state none.
    assert parse_severity("orchard: high") == "high"
    assert parse_severity("vineyard: critical") == "critical"
    assert parse_severity("pasture: severe") == "high"
    assert parse_severity("prairie: medium") == "medium"
    assert parse_severity("desert: low") == "low"
    assert parse_severity("forest: moderate") == "moderate"
    assert parse_severity("jungle: high") == "high"
    assert parse_severity("swamp: critical") == "critical"
    assert parse_severity("marsh: severe") == "high"
    assert parse_severity("pond: medium") == "medium"
    assert parse_severity("lake: low") == "low"
    assert parse_severity("river: moderate") == "moderate"
    assert parse_severity("stream: high") == "high"
    assert parse_severity("creek: critical") == "critical"
    assert parse_severity("waterfall: severe") == "high"
    assert parse_severity("cliffside: medium") == "medium"
    assert parse_severity("hillside: low") == "low"
    assert parse_severity("valley: moderate") == "moderate"
    assert parse_severity("canyon: high") == "high"
    assert parse_severity("sensitivity orchard: high") is None
    assert parse_severity("priority pasture: high") is None
    assert parse_severity("urgency forest: high") is None
    assert parse_severity("confidence pond: high") is None
    assert parse_severity("likelihood river: high") is None
    assert parse_severity("sensitivity canyon: high") is None
    assert parse_severity("orchard: shown") is None
    assert parse_severity("vineyard: named") is None
    assert parse_severity("pasture: plain") is None
    assert parse_severity("prairie: shown") is None
    assert parse_severity("desert: named") is None
    assert parse_severity("forest: plain") is None
    assert parse_severity("jungle: shown") is None
    assert parse_severity("swamp: named") is None
    assert parse_severity("marsh: plain") is None
    assert parse_severity("pond: shown") is None
    assert parse_severity("lake: named") is None
    assert parse_severity("river: plain") is None
    assert parse_severity("stream: shown") is None
    assert parse_severity("creek: named") is None
    assert parse_severity("waterfall: plain") is None
    assert parse_severity("cliffside: shown") is None
    assert parse_severity("hillside: named") is None
    assert parse_severity("valley: plain") is None
    assert parse_severity("canyon: shown") is None
    assert parse_severity("orchard: 9") is None
    assert parse_severity("forest: 9") is None
    assert parse_severity("canyon: 9") is None
    assert parse_severity("meadow: high") == "high"
    assert parse_severity("scaffold: high") == "high"


def test_severity_bare_glacier_volcano_island_peninsula_bay_gulf_harbor_beach_coast_shore_dune_oasis_tundra_steppe_savanna_wetland_bog_fen_labels():

    # Regression: bare
    # glacier/volcano/island/peninsula/bay/gulf/harbor/beach/coast/shore/dune/oasis/tundra/steppe/savanna/wetland/bog/fen
    # labels recorded no severity; they name ice, land or
    # water ground of the whole, the extent of the
    # property, as fragment already does. Other axes and
    # labels naming no level state none.
    assert parse_severity("glacier: high") == "high"
    assert parse_severity("volcano: critical") == "critical"
    assert parse_severity("island: severe") == "high"
    assert parse_severity("peninsula: medium") == "medium"
    assert parse_severity("bay: low") == "low"
    assert parse_severity("gulf: moderate") == "moderate"
    assert parse_severity("harbor: high") == "high"
    assert parse_severity("beach: critical") == "critical"
    assert parse_severity("coast: severe") == "high"
    assert parse_severity("shore: medium") == "medium"
    assert parse_severity("dune: low") == "low"
    assert parse_severity("oasis: moderate") == "moderate"
    assert parse_severity("tundra: high") == "high"
    assert parse_severity("steppe: critical") == "critical"
    assert parse_severity("savanna: severe") == "high"
    assert parse_severity("wetland: medium") == "medium"
    assert parse_severity("bog: low") == "low"
    assert parse_severity("fen: moderate") == "moderate"
    assert parse_severity("sensitivity glacier: high") is None
    assert parse_severity("priority island: high") is None
    assert parse_severity("urgency harbor: high") is None
    assert parse_severity("confidence shore: high") is None
    assert parse_severity("likelihood tundra: high") is None
    assert parse_severity("sensitivity fen: high") is None
    assert parse_severity("glacier: shown") is None
    assert parse_severity("volcano: named") is None
    assert parse_severity("island: plain") is None
    assert parse_severity("peninsula: shown") is None
    assert parse_severity("bay: named") is None
    assert parse_severity("gulf: plain") is None
    assert parse_severity("harbor: shown") is None
    assert parse_severity("beach: named") is None
    assert parse_severity("coast: plain") is None
    assert parse_severity("shore: shown") is None
    assert parse_severity("dune: named") is None
    assert parse_severity("oasis: plain") is None
    assert parse_severity("tundra: shown") is None
    assert parse_severity("steppe: named") is None
    assert parse_severity("savanna: plain") is None
    assert parse_severity("wetland: shown") is None
    assert parse_severity("bog: named") is None
    assert parse_severity("fen: plain") is None
    assert parse_severity("glacier: 9") is None
    assert parse_severity("harbor: 9") is None
    assert parse_severity("fen: 9") is None
    assert parse_severity("canyon: high") == "high"
    assert parse_severity("meadow: high") == "high"


def test_severity_bare_atoll_reef_lagoon_fjord_inlet_strait_delta_estuary_headland_cape_point_plain_plateau_basin_crater_mesa_butte_gorge_ravine_bluff_labels():

    # Regression: bare
    # atoll/reef/lagoon/fjord/inlet/strait/delta/estuary/headland/cape/point/plain/plateau/basin/crater/mesa/butte/gorge/ravine/bluff
    # labels recorded no severity; they name coastal, water
    # or land ground of the whole, the extent of the
    # property, as fragment already does. Other axes and
    # labels naming no level state none.
    assert parse_severity("atoll: high") == "high"
    assert parse_severity("reef: critical") == "critical"
    assert parse_severity("lagoon: severe") == "high"
    assert parse_severity("fjord: medium") == "medium"
    assert parse_severity("inlet: low") == "low"
    assert parse_severity("strait: moderate") == "moderate"
    assert parse_severity("delta: high") == "high"
    assert parse_severity("estuary: critical") == "critical"
    assert parse_severity("headland: severe") == "high"
    assert parse_severity("cape: medium") == "medium"
    assert parse_severity("point: low") == "low"
    assert parse_severity("plain: moderate") == "moderate"
    assert parse_severity("plateau: high") == "high"
    assert parse_severity("basin: critical") == "critical"
    assert parse_severity("crater: severe") == "high"
    assert parse_severity("mesa: medium") == "medium"
    assert parse_severity("butte: low") == "low"
    assert parse_severity("gorge: moderate") == "moderate"
    assert parse_severity("ravine: high") == "high"
    assert parse_severity("bluff: critical") == "critical"
    assert parse_severity("sensitivity atoll: high") is None
    assert parse_severity("priority fjord: high") is None
    assert parse_severity("urgency delta: high") is None
    assert parse_severity("confidence cape: high") is None
    assert parse_severity("likelihood plateau: high") is None
    assert parse_severity("sensitivity bluff: high") is None
    assert parse_severity("atoll: shown") is None
    assert parse_severity("reef: named") is None
    assert parse_severity("lagoon: plain") is None
    assert parse_severity("fjord: shown") is None
    assert parse_severity("inlet: named") is None
    assert parse_severity("strait: plain") is None
    assert parse_severity("delta: shown") is None
    assert parse_severity("estuary: named") is None
    assert parse_severity("headland: plain") is None
    assert parse_severity("cape: shown") is None
    assert parse_severity("point: named") is None
    assert parse_severity("plain: plain") is None
    assert parse_severity("plateau: shown") is None
    assert parse_severity("basin: named") is None
    assert parse_severity("crater: plain") is None
    assert parse_severity("mesa: shown") is None
    assert parse_severity("butte: named") is None
    assert parse_severity("gorge: plain") is None
    assert parse_severity("ravine: shown") is None
    assert parse_severity("bluff: named") is None
    assert parse_severity("atoll: 9") is None
    assert parse_severity("point: 9") is None
    assert parse_severity("bluff: 9") is None
    assert parse_severity("glacier: high") == "high"
    assert parse_severity("fen: high") == "high"


def test_severity_bare_mountain_foothill_highland_lowland_upland_downs_moor_heath_scrubland_bushland_woodland_grove_thicket_copse_hedgerow_marshland_grassland_badlands_headwaters_backwater_labels():

    # Regression: bare
    # mountain/foothill/highland/lowland/upland/downs/moor/heath/scrubland/bushland/woodland/grove/thicket/copse/hedgerow/marshland/grassland/badlands/headwaters/backwater
    # labels recorded no severity; they name land or water
    # ground of the whole, the extent of the property, as
    # fragment already does. Other axes and labels naming no
    # level state none.
    assert parse_severity("mountain: high") == "high"
    assert parse_severity("foothill: critical") == "critical"
    assert parse_severity("highland: severe") == "high"
    assert parse_severity("lowland: medium") == "medium"
    assert parse_severity("upland: low") == "low"
    assert parse_severity("downs: moderate") == "moderate"
    assert parse_severity("moor: high") == "high"
    assert parse_severity("heath: critical") == "critical"
    assert parse_severity("scrubland: severe") == "high"
    assert parse_severity("bushland: medium") == "medium"
    assert parse_severity("woodland: low") == "low"
    assert parse_severity("grove: moderate") == "moderate"
    assert parse_severity("thicket: high") == "high"
    assert parse_severity("copse: critical") == "critical"
    assert parse_severity("hedgerow: severe") == "high"
    assert parse_severity("marshland: medium") == "medium"
    assert parse_severity("grassland: low") == "low"
    assert parse_severity("badlands: moderate") == "moderate"
    assert parse_severity("headwaters: high") == "high"
    assert parse_severity("backwater: critical") == "critical"
    assert parse_severity("sensitivity mountain: high") is None
    assert parse_severity("priority moor: high") is None
    assert parse_severity("urgency woodland: high") is None
    assert parse_severity("confidence grove: high") is None
    assert parse_severity("likelihood grassland: high") is None
    assert parse_severity("sensitivity backwater: high") is None
    assert parse_severity("mountain: shown") is None
    assert parse_severity("foothill: named") is None
    assert parse_severity("highland: plain") is None
    assert parse_severity("lowland: shown") is None
    assert parse_severity("upland: named") is None
    assert parse_severity("downs: plain") is None
    assert parse_severity("moor: shown") is None
    assert parse_severity("heath: named") is None
    assert parse_severity("scrubland: plain") is None
    assert parse_severity("bushland: shown") is None
    assert parse_severity("woodland: named") is None
    assert parse_severity("grove: plain") is None
    assert parse_severity("thicket: shown") is None
    assert parse_severity("copse: named") is None
    assert parse_severity("hedgerow: plain") is None
    assert parse_severity("marshland: shown") is None
    assert parse_severity("grassland: named") is None
    assert parse_severity("badlands: plain") is None
    assert parse_severity("headwaters: shown") is None
    assert parse_severity("backwater: named") is None
    assert parse_severity("mountain: 9") is None
    assert parse_severity("downs: 9") is None
    assert parse_severity("backwater: 9") is None
    assert parse_severity("atoll: high") == "high"
    assert parse_severity("bluff: high") == "high"

def test_severity_bare_shoreline_seashore_lakeshore_riverbank_streambank_floodplain_saltmarsh_mudflat_sandbar_sandbank_icefield_snowfield_snowcap_icecap_permafrost_quicksand_sinkhole_landslide_avalanche_whirlpool_labels():

    # Regression: bare
    # shoreline/seashore/lakeshore/riverbank/streambank/floodplain/saltmarsh/mudflat/sandbar/sandbank/icefield/snowfield/snowcap/icecap/permafrost/quicksand/sinkhole/landslide/avalanche/whirlpool
    # labels recorded no severity; they name shore, bank, ice
    # or water ground of the whole, the extent of the
    # property, as fragment already does. Other axes and
    # labels naming no level state none.
    assert parse_severity("shoreline: high") == "high"
    assert parse_severity("seashore: critical") == "critical"
    assert parse_severity("lakeshore: severe") == "high"
    assert parse_severity("riverbank: medium") == "medium"
    assert parse_severity("streambank: low") == "low"
    assert parse_severity("floodplain: moderate") == "moderate"
    assert parse_severity("saltmarsh: high") == "high"
    assert parse_severity("mudflat: critical") == "critical"
    assert parse_severity("sandbar: severe") == "high"
    assert parse_severity("sandbank: medium") == "medium"
    assert parse_severity("icefield: low") == "low"
    assert parse_severity("snowfield: moderate") == "moderate"
    assert parse_severity("snowcap: high") == "high"
    assert parse_severity("icecap: critical") == "critical"
    assert parse_severity("permafrost: severe") == "high"
    assert parse_severity("quicksand: medium") == "medium"
    assert parse_severity("sinkhole: low") == "low"
    assert parse_severity("landslide: moderate") == "moderate"
    assert parse_severity("avalanche: high") == "high"
    assert parse_severity("whirlpool: critical") == "critical"
    assert parse_severity("sensitivity shoreline: high") is None
    assert parse_severity("priority mudflat: high") is None
    assert parse_severity("urgency sandbar: high") is None
    assert parse_severity("confidence icefield: high") is None
    assert parse_severity("likelihood snowcap: high") is None
    assert parse_severity("sensitivity whirlpool: high") is None
    assert parse_severity("shoreline: shown") is None
    assert parse_severity("seashore: named") is None
    assert parse_severity("lakeshore: plain") is None
    assert parse_severity("riverbank: shown") is None
    assert parse_severity("streambank: named") is None
    assert parse_severity("floodplain: plain") is None
    assert parse_severity("saltmarsh: shown") is None
    assert parse_severity("mudflat: named") is None
    assert parse_severity("sandbar: plain") is None
    assert parse_severity("sandbank: shown") is None
    assert parse_severity("icefield: named") is None
    assert parse_severity("snowfield: plain") is None
    assert parse_severity("snowcap: shown") is None
    assert parse_severity("icecap: named") is None
    assert parse_severity("permafrost: plain") is None
    assert parse_severity("quicksand: shown") is None
    assert parse_severity("sinkhole: named") is None
    assert parse_severity("landslide: plain") is None
    assert parse_severity("avalanche: shown") is None
    assert parse_severity("whirlpool: named") is None
    assert parse_severity("shoreline: 9") is None
    assert parse_severity("sandbank: 9") is None
    assert parse_severity("whirlpool: 9") is None
    assert parse_severity("mountain: high") == "high"
    assert parse_severity("backwater: high") == "high"


def test_severity_bare_undertow_riptide_backwash_tidepool_saltpan_playa_arroyo_gulch_coulee_hollow_dell_glen_vale_combe_cirque_arete_col_saddle_pass_notch_labels():

    # Regression: bare
    # undertow/riptide/backwash/tidepool/saltpan/playa/arroyo/gulch/coulee/hollow/dell/glen/vale/combe/cirque/arete/col/saddle/pass/notch
    # labels recorded no severity; they name water, valley
    # or pass ground of the whole, the extent of the
    # property, as fragment already does. Other axes and
    # labels naming no level state none.
    assert parse_severity("undertow: high") == "high"
    assert parse_severity("riptide: critical") == "critical"
    assert parse_severity("backwash: severe") == "high"
    assert parse_severity("tidepool: medium") == "medium"
    assert parse_severity("saltpan: low") == "low"
    assert parse_severity("playa: moderate") == "moderate"
    assert parse_severity("arroyo: high") == "high"
    assert parse_severity("gulch: critical") == "critical"
    assert parse_severity("coulee: severe") == "high"
    assert parse_severity("hollow: medium") == "medium"
    assert parse_severity("dell: low") == "low"
    assert parse_severity("glen: moderate") == "moderate"
    assert parse_severity("vale: high") == "high"
    assert parse_severity("combe: critical") == "critical"
    assert parse_severity("cirque: severe") == "high"
    assert parse_severity("arete: medium") == "medium"
    assert parse_severity("col: low") == "low"
    assert parse_severity("saddle: moderate") == "moderate"
    assert parse_severity("pass: high") == "high"
    assert parse_severity("notch: critical") == "critical"
    assert parse_severity("sensitivity undertow: high") is None
    assert parse_severity("priority tidepool: high") is None
    assert parse_severity("urgency playa: high") is None
    assert parse_severity("confidence hollow: high") is None
    assert parse_severity("likelihood combe: high") is None
    assert parse_severity("sensitivity notch: high") is None
    assert parse_severity("undertow: shown") is None
    assert parse_severity("riptide: named") is None
    assert parse_severity("backwash: plain") is None
    assert parse_severity("tidepool: shown") is None
    assert parse_severity("saltpan: named") is None
    assert parse_severity("playa: plain") is None
    assert parse_severity("arroyo: shown") is None
    assert parse_severity("gulch: named") is None
    assert parse_severity("coulee: plain") is None
    assert parse_severity("hollow: shown") is None
    assert parse_severity("dell: named") is None
    assert parse_severity("glen: plain") is None
    assert parse_severity("vale: shown") is None
    assert parse_severity("combe: named") is None
    assert parse_severity("cirque: plain") is None
    assert parse_severity("arete: shown") is None
    assert parse_severity("col: named") is None
    assert parse_severity("saddle: plain") is None
    assert parse_severity("pass: shown") is None
    assert parse_severity("notch: named") is None
    assert parse_severity("undertow: 9") is None
    assert parse_severity("saltpan: 9") is None
    assert parse_severity("notch: 9") is None
    assert parse_severity("shoreline: high") == "high"
    assert parse_severity("whirlpool: high") == "high"


def test_severity_bare_cwm_tarn_lochan_burn_beck_rill_rivulet_brook_streamlet_promontory_isthmus_tombolo_spit_shoal_reefbank_kelpbed_tideflat_mudbank_sandspit_gravelbar_labels():

    # Regression: bare
    # cwm/tarn/lochan/burn/beck/rill/rivulet/brook/streamlet/promontory/isthmus/tombolo/spit/shoal/reefbank/kelpbed/tideflat/mudbank/sandspit/gravelbar
    # labels recorded no severity; they name stream, shore
    # or bank ground of the whole, the extent of the
    # property, as fragment already does. Other axes and
    # labels naming no level state none.
    assert parse_severity("cwm: high") == "high"
    assert parse_severity("tarn: critical") == "critical"
    assert parse_severity("lochan: severe") == "high"
    assert parse_severity("burn: medium") == "medium"
    assert parse_severity("beck: low") == "low"
    assert parse_severity("rill: moderate") == "moderate"
    assert parse_severity("rivulet: high") == "high"
    assert parse_severity("brook: critical") == "critical"
    assert parse_severity("streamlet: severe") == "high"
    assert parse_severity("promontory: medium") == "medium"
    assert parse_severity("isthmus: low") == "low"
    assert parse_severity("tombolo: moderate") == "moderate"
    assert parse_severity("spit: high") == "high"
    assert parse_severity("shoal: critical") == "critical"
    assert parse_severity("reefbank: severe") == "high"
    assert parse_severity("kelpbed: medium") == "medium"
    assert parse_severity("tideflat: low") == "low"
    assert parse_severity("mudbank: moderate") == "moderate"
    assert parse_severity("sandspit: high") == "high"
    assert parse_severity("gravelbar: critical") == "critical"
    assert parse_severity("sensitivity cwm: high") is None
    assert parse_severity("priority lochan: high") is None
    assert parse_severity("urgency rivulet: high") is None
    assert parse_severity("confidence promontory: high") is None
    assert parse_severity("likelihood shoal: high") is None
    assert parse_severity("sensitivity gravelbar: high") is None
    assert parse_severity("cwm: shown") is None
    assert parse_severity("tarn: named") is None
    assert parse_severity("lochan: plain") is None
    assert parse_severity("burn: shown") is None
    assert parse_severity("beck: named") is None
    assert parse_severity("rill: plain") is None
    assert parse_severity("rivulet: shown") is None
    assert parse_severity("brook: named") is None
    assert parse_severity("streamlet: plain") is None
    assert parse_severity("promontory: shown") is None
    assert parse_severity("isthmus: named") is None
    assert parse_severity("tombolo: plain") is None
    assert parse_severity("spit: shown") is None
    assert parse_severity("shoal: named") is None
    assert parse_severity("reefbank: plain") is None
    assert parse_severity("kelpbed: shown") is None
    assert parse_severity("tideflat: named") is None
    assert parse_severity("mudbank: plain") is None
    assert parse_severity("sandspit: shown") is None
    assert parse_severity("gravelbar: named") is None
    assert parse_severity("cwm: 9") is None
    assert parse_severity("tombolo: 9") is None
    assert parse_severity("gravelbar: 9") is None
    assert parse_severity("undertow: high") == "high"
    assert parse_severity("notch: high") == "high"

def test_severity_bare_corrie_kettle_drumlin_esker_kame_moraine_outwash_alluvium_colluvium_loess_erg_hamada_reg_serir_wadi_oued_nullah_khor_billabong_oxbow_labels():

    # Regression: bare
    # corrie/kettle/drumlin/esker/kame/moraine/outwash/alluvium/colluvium/loess/erg/hamada/reg/serir/wadi/oued/nullah/khor/billabong/oxbow
    # labels recorded no severity; they name glacial, desert or water ground
    # of the whole, the extent of the property, as fragment already does.
    # Other axes and labels naming no level state none.
    assert parse_severity("corrie: high") == "high"
    assert parse_severity("kettle: critical") == "critical"
    assert parse_severity("drumlin: severe") == "high"
    assert parse_severity("esker: medium") == "medium"
    assert parse_severity("kame: low") == "low"
    assert parse_severity("moraine: moderate") == "moderate"
    assert parse_severity("outwash: high") == "high"
    assert parse_severity("alluvium: critical") == "critical"
    assert parse_severity("colluvium: severe") == "high"
    assert parse_severity("loess: medium") == "medium"
    assert parse_severity("erg: low") == "low"
    assert parse_severity("hamada: moderate") == "moderate"
    assert parse_severity("reg: high") == "high"
    assert parse_severity("serir: critical") == "critical"
    assert parse_severity("wadi: severe") == "high"
    assert parse_severity("oued: medium") == "medium"
    assert parse_severity("nullah: low") == "low"
    assert parse_severity("khor: moderate") == "moderate"
    assert parse_severity("billabong: high") == "high"
    assert parse_severity("oxbow: critical") == "critical"
    assert parse_severity("sensitivity corrie: high") is None
    assert parse_severity("priority drumlin: high") is None
    assert parse_severity("urgency outwash: high") is None
    assert parse_severity("confidence loess: high") is None
    assert parse_severity("likelihood serir: high") is None
    assert parse_severity("sensitivity oxbow: high") is None
    assert parse_severity("corrie: shown") is None
    assert parse_severity("kettle: named") is None
    assert parse_severity("drumlin: plain") is None
    assert parse_severity("esker: shown") is None
    assert parse_severity("kame: named") is None
    assert parse_severity("moraine: plain") is None
    assert parse_severity("outwash: shown") is None
    assert parse_severity("alluvium: named") is None
    assert parse_severity("colluvium: plain") is None
    assert parse_severity("loess: shown") is None
    assert parse_severity("erg: named") is None
    assert parse_severity("hamada: plain") is None
    assert parse_severity("reg: shown") is None
    assert parse_severity("serir: named") is None
    assert parse_severity("wadi: plain") is None
    assert parse_severity("oued: shown") is None
    assert parse_severity("nullah: named") is None
    assert parse_severity("khor: plain") is None
    assert parse_severity("billabong: shown") is None
    assert parse_severity("oxbow: named") is None
    assert parse_severity("corrie: 9") is None
    assert parse_severity("erg: 9") is None
    assert parse_severity("oxbow: 9") is None
    assert parse_severity("cwm: high") == "high"
    assert parse_severity("gravelbar: high") == "high"

def test_severity_bare_meander_levee_crevasse_splay_pointbar_thalweg_riffle_pool_ford_rapids_cascade_cataract_plungepool_pothole_narrows_defile_chasm_abyss_precipice_escarpment_labels():

    # Regression: bare
    # meander/levee/crevasse/splay/pointbar/thalweg/riffle/pool/ford/rapids/cascade/cataract/plungepool/pothole/narrows/defile/chasm/abyss/precipice/escarpment
    # labels recorded no severity; they name river, falls or cliff ground
    # of the whole, the extent of the property, as fragment already does.
    # Other axes and labels naming no level state none.
    assert parse_severity("meander: high") == "high"
    assert parse_severity("levee: critical") == "critical"
    assert parse_severity("crevasse: severe") == "high"
    assert parse_severity("splay: medium") == "medium"
    assert parse_severity("pointbar: low") == "low"
    assert parse_severity("thalweg: moderate") == "moderate"
    assert parse_severity("riffle: high") == "high"
    assert parse_severity("pool: critical") == "critical"
    assert parse_severity("ford: severe") == "high"
    assert parse_severity("rapids: medium") == "medium"
    assert parse_severity("cascade: low") == "low"
    assert parse_severity("cataract: moderate") == "moderate"
    assert parse_severity("plungepool: high") == "high"
    assert parse_severity("pothole: critical") == "critical"
    assert parse_severity("narrows: severe") == "high"
    assert parse_severity("defile: medium") == "medium"
    assert parse_severity("chasm: low") == "low"
    assert parse_severity("abyss: moderate") == "moderate"
    assert parse_severity("precipice: high") == "high"
    assert parse_severity("escarpment: critical") == "critical"
    assert parse_severity("sensitivity meander: high") is None
    assert parse_severity("priority pointbar: high") is None
    assert parse_severity("urgency ford: high") is None
    assert parse_severity("confidence plungepool: high") is None
    assert parse_severity("likelihood chasm: high") is None
    assert parse_severity("sensitivity escarpment: high") is None
    assert parse_severity("meander: shown") is None
    assert parse_severity("levee: named") is None
    assert parse_severity("crevasse: plain") is None
    assert parse_severity("splay: shown") is None
    assert parse_severity("pointbar: named") is None
    assert parse_severity("thalweg: plain") is None
    assert parse_severity("riffle: shown") is None
    assert parse_severity("pool: named") is None
    assert parse_severity("ford: plain") is None
    assert parse_severity("rapids: shown") is None
    assert parse_severity("cascade: named") is None
    assert parse_severity("cataract: plain") is None
    assert parse_severity("plungepool: shown") is None
    assert parse_severity("pothole: named") is None
    assert parse_severity("narrows: plain") is None
    assert parse_severity("defile: shown") is None
    assert parse_severity("chasm: named") is None
    assert parse_severity("abyss: plain") is None
    assert parse_severity("precipice: shown") is None
    assert parse_severity("escarpment: named") is None
    assert parse_severity("meander: 9") is None
    assert parse_severity("cascade: 9") is None
    assert parse_severity("escarpment: 9") is None
    assert parse_severity("corrie: high") == "high"
    assert parse_severity("oxbow: high") == "high"

def test_severity_bare_cuesta_hogback_monadnock_inselberg_tor_kopje_pinnacle_spire_nunatak_horn_fjell_fell_pike_scar_brow_shoulder_spur_rib_gully_draw_labels():

    # Regression: bare
    # cuesta/hogback/monadnock/inselberg/tor/kopje/pinnacle/spire/nunatak/horn/fjell/fell/pike/scar/brow/shoulder/spur/rib/gully/draw
    # labels recorded no severity; they name ridge, peak or slope ground
    # of the whole, the extent of the property, as fragment already does.
    # Other axes and labels naming no level state none.
    assert parse_severity("cuesta: high") == "high"
    assert parse_severity("hogback: critical") == "critical"
    assert parse_severity("monadnock: severe") == "high"
    assert parse_severity("inselberg: medium") == "medium"
    assert parse_severity("tor: low") == "low"
    assert parse_severity("kopje: moderate") == "moderate"
    assert parse_severity("pinnacle: high") == "high"
    assert parse_severity("spire: critical") == "critical"
    assert parse_severity("nunatak: severe") == "high"
    assert parse_severity("horn: medium") == "medium"
    assert parse_severity("fjell: low") == "low"
    assert parse_severity("fell: moderate") == "moderate"
    assert parse_severity("pike: high") == "high"
    assert parse_severity("scar: critical") == "critical"
    assert parse_severity("brow: severe") == "high"
    assert parse_severity("shoulder: medium") == "medium"
    assert parse_severity("spur: low") == "low"
    assert parse_severity("rib: moderate") == "moderate"
    assert parse_severity("gully: high") == "high"
    assert parse_severity("draw: critical") == "critical"
    assert parse_severity("sensitivity cuesta: high") is None
    assert parse_severity("priority inselberg: high") is None
    assert parse_severity("urgency kopje: high") is None
    assert parse_severity("confidence nunatak: high") is None
    assert parse_severity("likelihood fjell: high") is None
    assert parse_severity("sensitivity draw: high") is None
    assert parse_severity("cuesta: shown") is None
    assert parse_severity("hogback: named") is None
    assert parse_severity("monadnock: plain") is None
    assert parse_severity("inselberg: shown") is None
    assert parse_severity("tor: named") is None
    assert parse_severity("kopje: plain") is None
    assert parse_severity("pinnacle: shown") is None
    assert parse_severity("spire: named") is None
    assert parse_severity("nunatak: plain") is None
    assert parse_severity("horn: shown") is None
    assert parse_severity("fjell: named") is None
    assert parse_severity("fell: plain") is None
    assert parse_severity("pike: shown") is None
    assert parse_severity("scar: named") is None
    assert parse_severity("brow: plain") is None
    assert parse_severity("shoulder: shown") is None
    assert parse_severity("spur: named") is None
    assert parse_severity("rib: plain") is None
    assert parse_severity("gully: shown") is None
    assert parse_severity("draw: named") is None
    assert parse_severity("cuesta: 9") is None
    assert parse_severity("nunatak: 9") is None
    assert parse_severity("draw: 9") is None
    assert parse_severity("meander: high") == "high"
    assert parse_severity("escarpment: high") == "high"


def test_severity_bare_cenote_pingo_palsa_foreland_ness_mull_loch_firth_sound_bight_cove_strath_dale_dene_clough_gill_slack_carr_moss_serac_labels():

    # Regression: bare
    # cenote/pingo/palsa/foreland/ness/mull/loch/firth/sound/bight/cove/strath/dale/dene/clough/gill/slack/carr/moss/serac
    # labels recorded no severity; they name hollow, shore or
    # valley ground of the whole, the extent of the property, as fragment already does.
    # Other axes and labels naming no level state none.
    assert parse_severity("cenote: high") == "high"
    assert parse_severity("pingo: critical") == "critical"
    assert parse_severity("palsa: severe") == "high"
    assert parse_severity("foreland: medium") == "medium"
    assert parse_severity("ness: low") == "low"
    assert parse_severity("mull: moderate") == "moderate"
    assert parse_severity("loch: high") == "high"
    assert parse_severity("firth: critical") == "critical"
    assert parse_severity("sound: severe") == "high"
    assert parse_severity("bight: medium") == "medium"
    assert parse_severity("cove: low") == "low"
    assert parse_severity("strath: moderate") == "moderate"
    assert parse_severity("dale: high") == "high"
    assert parse_severity("dene: critical") == "critical"
    assert parse_severity("clough: severe") == "high"
    assert parse_severity("gill: medium") == "medium"
    assert parse_severity("slack: low") == "low"
    assert parse_severity("carr: moderate") == "moderate"
    assert parse_severity("moss: high") == "high"
    assert parse_severity("serac: critical") == "critical"
    assert parse_severity("sensitivity cenote: high") is None
    assert parse_severity("priority foreland: high") is None
    assert parse_severity("urgency loch: high") is None
    assert parse_severity("confidence cove: high") is None
    assert parse_severity("likelihood dale: high") is None
    assert parse_severity("sensitivity serac: high") is None
    assert parse_severity("cenote: shown") is None
    assert parse_severity("pingo: named") is None
    assert parse_severity("palsa: plain") is None
    assert parse_severity("foreland: shown") is None
    assert parse_severity("ness: named") is None
    assert parse_severity("mull: plain") is None
    assert parse_severity("loch: shown") is None
    assert parse_severity("firth: named") is None
    assert parse_severity("sound: plain") is None
    assert parse_severity("bight: shown") is None
    assert parse_severity("cove: named") is None
    assert parse_severity("strath: plain") is None
    assert parse_severity("dale: shown") is None
    assert parse_severity("dene: named") is None
    assert parse_severity("clough: plain") is None
    assert parse_severity("gill: shown") is None
    assert parse_severity("slack: named") is None
    assert parse_severity("carr: plain") is None
    assert parse_severity("moss: shown") is None
    assert parse_severity("serac: named") is None
    assert parse_severity("cenote: 9") is None
    assert parse_severity("cove: 9") is None
    assert parse_severity("serac: 9") is None
    assert parse_severity("cuesta: high") == "high"
    assert parse_severity("draw: high") == "high"


def test_severity_bare_moulin_ogive_bergschrund_randkluft_salient_cusp_swale_slough_bayou_estero_doline_polje_uvala_karst_outcrop_bedrock_scree_talus_firn_neve_labels():

    # Regression: bare
    # moulin/ogive/bergschrund/randkluft/salient/cusp/swale/slough/bayou/estero/doline/polje/uvala/karst/outcrop/bedrock/scree/talus/firn/neve
    # labels recorded no severity; they name ice, karst or rock
    # ground of the whole, the extent of the property, as fragment already does.
    # Other axes and labels naming no level state none.
    assert parse_severity("moulin: high") == "high"
    assert parse_severity("ogive: critical") == "critical"
    assert parse_severity("bergschrund: severe") == "high"
    assert parse_severity("randkluft: medium") == "medium"
    assert parse_severity("salient: low") == "low"
    assert parse_severity("cusp: moderate") == "moderate"
    assert parse_severity("swale: high") == "high"
    assert parse_severity("slough: critical") == "critical"
    assert parse_severity("bayou: severe") == "high"
    assert parse_severity("estero: medium") == "medium"
    assert parse_severity("doline: low") == "low"
    assert parse_severity("polje: moderate") == "moderate"
    assert parse_severity("uvala: high") == "high"
    assert parse_severity("karst: critical") == "critical"
    assert parse_severity("outcrop: severe") == "high"
    assert parse_severity("bedrock: medium") == "medium"
    assert parse_severity("scree: low") == "low"
    assert parse_severity("talus: moderate") == "moderate"
    assert parse_severity("firn: high") == "high"
    assert parse_severity("neve: critical") == "critical"
    assert parse_severity("sensitivity moulin: high") is None
    assert parse_severity("priority salient: high") is None
    assert parse_severity("urgency bayou: high") is None
    assert parse_severity("confidence karst: high") is None
    assert parse_severity("likelihood scree: high") is None
    assert parse_severity("sensitivity neve: high") is None
    assert parse_severity("moulin: shown") is None
    assert parse_severity("ogive: named") is None
    assert parse_severity("bergschrund: plain") is None
    assert parse_severity("randkluft: shown") is None
    assert parse_severity("salient: named") is None
    assert parse_severity("cusp: plain") is None
    assert parse_severity("swale: shown") is None
    assert parse_severity("slough: named") is None
    assert parse_severity("bayou: plain") is None
    assert parse_severity("estero: shown") is None
    assert parse_severity("doline: named") is None
    assert parse_severity("polje: plain") is None
    assert parse_severity("uvala: shown") is None
    assert parse_severity("karst: named") is None
    assert parse_severity("outcrop: plain") is None
    assert parse_severity("bedrock: shown") is None
    assert parse_severity("scree: named") is None
    assert parse_severity("talus: plain") is None
    assert parse_severity("firn: shown") is None
    assert parse_severity("neve: named") is None
    assert parse_severity("moulin: 9") is None
    assert parse_severity("karst: 9") is None
    assert parse_severity("neve: 9") is None
    assert parse_severity("cenote: high") == "high"
    assert parse_severity("serac: high") == "high"


def test_severity_bare_floe_iceberg_berg_growler_packice_glacieret_icefall_trimline_erratic_striae_chattermark_kettlepond_meltpond_cryoconite_snowbridge_icewedge_frostheave_solifluction_gelifluction_thermokarst_labels():

    # Regression: bare
    # floe/iceberg/berg/growler/packice/glacieret/icefall/trimline/erratic/striae/chattermark/kettlepond/meltpond/cryoconite/snowbridge/icewedge/frostheave/solifluction/gelifluction/thermokarst
    # labels recorded no severity; they name ice or frozen
    # ground of the whole, the extent of the property, as fragment already does.
    # Other axes and labels naming no level state none.
    assert parse_severity("floe: high") == "high"
    assert parse_severity("iceberg: critical") == "critical"
    assert parse_severity("berg: severe") == "high"
    assert parse_severity("growler: medium") == "medium"
    assert parse_severity("packice: low") == "low"
    assert parse_severity("glacieret: moderate") == "moderate"
    assert parse_severity("icefall: high") == "high"
    assert parse_severity("trimline: critical") == "critical"
    assert parse_severity("erratic: severe") == "high"
    assert parse_severity("striae: medium") == "medium"
    assert parse_severity("chattermark: low") == "low"
    assert parse_severity("kettlepond: moderate") == "moderate"
    assert parse_severity("meltpond: high") == "high"
    assert parse_severity("cryoconite: critical") == "critical"
    assert parse_severity("snowbridge: severe") == "high"
    assert parse_severity("icewedge: medium") == "medium"
    assert parse_severity("frostheave: low") == "low"
    assert parse_severity("solifluction: moderate") == "moderate"
    assert parse_severity("gelifluction: high") == "high"
    assert parse_severity("thermokarst: critical") == "critical"
    assert parse_severity("sensitivity floe: high") is None
    assert parse_severity("priority packice: high") is None
    assert parse_severity("urgency erratic: high") is None
    assert parse_severity("confidence meltpond: high") is None
    assert parse_severity("likelihood frostheave: high") is None
    assert parse_severity("sensitivity thermokarst: high") is None
    assert parse_severity("floe: shown") is None
    assert parse_severity("iceberg: named") is None
    assert parse_severity("berg: plain") is None
    assert parse_severity("growler: shown") is None
    assert parse_severity("packice: named") is None
    assert parse_severity("glacieret: plain") is None
    assert parse_severity("icefall: shown") is None
    assert parse_severity("trimline: named") is None
    assert parse_severity("erratic: plain") is None
    assert parse_severity("striae: shown") is None
    assert parse_severity("chattermark: named") is None
    assert parse_severity("kettlepond: plain") is None
    assert parse_severity("meltpond: shown") is None
    assert parse_severity("cryoconite: named") is None
    assert parse_severity("snowbridge: plain") is None
    assert parse_severity("icewedge: shown") is None
    assert parse_severity("frostheave: named") is None
    assert parse_severity("solifluction: plain") is None
    assert parse_severity("gelifluction: shown") is None
    assert parse_severity("thermokarst: named") is None
    assert parse_severity("floe: 9") is None
    assert parse_severity("chattermark: 9") is None
    assert parse_severity("thermokarst: 9") is None
    assert parse_severity("moulin: high") == "high"
    assert parse_severity("neve: high") == "high"


def test_severity_bare_fastice_brashice_greaseice_nilas_pancakeice_frazil_shuga_bergybit_icefoot_iceshelf_icefront_sastrugi_penitentes_terminus_snout_talik_lithalsa_frostmound_whaleback_fluting_labels():

    # Regression: bare
    # fastice/brashice/greaseice/nilas/pancakeice/frazil/shuga/bergybit/icefoot/iceshelf/icefront/sastrugi/penitentes/terminus/snout/talik/lithalsa/frostmound/whaleback/fluting
    # labels recorded no severity; they name ice or frozen
    # ground of the whole, the extent of the property, as fragment already does.
    assert parse_severity("fastice: high") == "high"
    assert parse_severity("brashice: critical") == "critical"
    assert parse_severity("greaseice: severe") == "high"
    assert parse_severity("nilas: medium") == "medium"
    assert parse_severity("pancakeice: low") == "low"
    assert parse_severity("frazil: moderate") == "moderate"
    assert parse_severity("shuga: high") == "high"
    assert parse_severity("bergybit: critical") == "critical"
    assert parse_severity("icefoot: severe") == "high"
    assert parse_severity("iceshelf: medium") == "medium"
    assert parse_severity("icefront: low") == "low"
    assert parse_severity("sastrugi: moderate") == "moderate"
    assert parse_severity("penitentes: high") == "high"
    assert parse_severity("terminus: critical") == "critical"
    assert parse_severity("snout: severe") == "high"
    assert parse_severity("talik: medium") == "medium"
    assert parse_severity("lithalsa: low") == "low"
    assert parse_severity("frostmound: moderate") == "moderate"
    assert parse_severity("whaleback: high") == "high"
    assert parse_severity("fluting: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity fastice: high") is None
    assert parse_severity("priority pancakeice: high") is None
    assert parse_severity("urgency icefoot: high") is None
    assert parse_severity("confidence penitentes: high") is None
    assert parse_severity("likelihood lithalsa: high") is None
    assert parse_severity("sensitivity fluting: high") is None
    assert parse_severity("fastice: shown") is None
    assert parse_severity("brashice: named") is None
    assert parse_severity("greaseice: plain") is None
    assert parse_severity("nilas: shown") is None
    assert parse_severity("pancakeice: named") is None
    assert parse_severity("frazil: plain") is None
    assert parse_severity("shuga: shown") is None
    assert parse_severity("bergybit: named") is None
    assert parse_severity("icefoot: plain") is None
    assert parse_severity("iceshelf: shown") is None
    assert parse_severity("icefront: named") is None
    assert parse_severity("sastrugi: plain") is None
    assert parse_severity("penitentes: shown") is None
    assert parse_severity("terminus: named") is None
    assert parse_severity("snout: plain") is None
    assert parse_severity("talik: shown") is None
    assert parse_severity("lithalsa: named") is None
    assert parse_severity("frostmound: plain") is None
    assert parse_severity("whaleback: shown") is None
    assert parse_severity("fluting: named") is None
    assert parse_severity("fastice: 9") is None
    assert parse_severity("icefront: 9") is None
    assert parse_severity("fluting: 9") is None
    assert parse_severity("floe: high") == "high"
    assert parse_severity("thermokarst: high") == "high"


def test_severity_bare_iceblink_watersky_polynya_flawlead_shorelead_stamukha_hummock_pressureridge_icejam_breakup_freezeup_candling_rottenice_whiteice_blueice_blackice_snowice_slushice_icecrust_suncrust_labels():

    # Regression: bare
    # iceblink/watersky/polynya/flawlead/shorelead/stamukha/hummock/pressureridge/icejam/breakup/freezeup/candling/rottenice/whiteice/blueice/blackice/snowice/slushice/icecrust/suncrust
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already
    # does.
    assert parse_severity("iceblink: high") == "high"
    assert parse_severity("watersky: critical") == "critical"
    assert parse_severity("polynya: severe") == "high"
    assert parse_severity("flawlead: medium") == "medium"
    assert parse_severity("shorelead: low") == "low"
    assert parse_severity("stamukha: moderate") == "moderate"
    assert parse_severity("hummock: high") == "high"
    assert parse_severity("pressureridge: critical") == "critical"
    assert parse_severity("icejam: severe") == "high"
    assert parse_severity("breakup: medium") == "medium"
    assert parse_severity("freezeup: low") == "low"
    assert parse_severity("candling: moderate") == "moderate"
    assert parse_severity("rottenice: high") == "high"
    assert parse_severity("whiteice: critical") == "critical"
    assert parse_severity("blueice: severe") == "high"
    assert parse_severity("blackice: medium") == "medium"
    assert parse_severity("snowice: low") == "low"
    assert parse_severity("slushice: moderate") == "moderate"
    assert parse_severity("icecrust: high") == "high"
    assert parse_severity("suncrust: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity iceblink: high") is None
    assert parse_severity("priority freezeup: high") is None
    assert parse_severity("urgency blackice: high") is None
    assert parse_severity("confidence stamukha: high") is None
    assert parse_severity("likelihood slushice: high") is None
    assert parse_severity("sensitivity suncrust: high") is None
    assert parse_severity("iceblink: shown") is None
    assert parse_severity("watersky: named") is None
    assert parse_severity("polynya: plain") is None
    assert parse_severity("flawlead: shown") is None
    assert parse_severity("shorelead: named") is None
    assert parse_severity("stamukha: plain") is None
    assert parse_severity("hummock: shown") is None
    assert parse_severity("pressureridge: named") is None
    assert parse_severity("icejam: plain") is None
    assert parse_severity("breakup: shown") is None
    assert parse_severity("freezeup: named") is None
    assert parse_severity("candling: plain") is None
    assert parse_severity("rottenice: shown") is None
    assert parse_severity("whiteice: named") is None
    assert parse_severity("blueice: plain") is None
    assert parse_severity("blackice: shown") is None
    assert parse_severity("snowice: named") is None
    assert parse_severity("slushice: plain") is None
    assert parse_severity("icecrust: shown") is None
    assert parse_severity("suncrust: named") is None
    assert parse_severity("iceblink: 9") is None
    assert parse_severity("candling: 9") is None
    assert parse_severity("suncrust: 9") is None
    assert parse_severity("fastice: high") == "high"
    assert parse_severity("fluting: high") == "high"


def test_severity_bare_windcrust_depthhoar_surfacehoar_superimposedice_iceout_leadwater_frostflower_iceflower_snowflower_rimeice_glazeice_hoarfrost_verglas_blackfrost_whitefrost_frostsmoke_steamfog_icefog_diamondust_snowdevil_labels():

    # Regression: bare
    # windcrust/depthhoar/surfacehoar/superimposedice/iceout/leadwater/frostflower/iceflower/snowflower/rimeice/glazeice/hoarfrost/verglas/blackfrost/whitefrost/frostsmoke/steamfog/icefog/diamondust/snowdevil
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already
    # does.
    assert parse_severity("windcrust: high") == "high"
    assert parse_severity("depthhoar: critical") == "critical"
    assert parse_severity("surfacehoar: severe") == "high"
    assert parse_severity("superimposedice: medium") == "medium"
    assert parse_severity("iceout: low") == "low"
    assert parse_severity("leadwater: moderate") == "moderate"
    assert parse_severity("frostflower: high") == "high"
    assert parse_severity("iceflower: critical") == "critical"
    assert parse_severity("snowflower: severe") == "high"
    assert parse_severity("rimeice: medium") == "medium"
    assert parse_severity("glazeice: low") == "low"
    assert parse_severity("hoarfrost: moderate") == "moderate"
    assert parse_severity("verglas: high") == "high"
    assert parse_severity("blackfrost: critical") == "critical"
    assert parse_severity("whitefrost: severe") == "high"
    assert parse_severity("frostsmoke: medium") == "medium"
    assert parse_severity("steamfog: low") == "low"
    assert parse_severity("icefog: moderate") == "moderate"
    assert parse_severity("diamondust: high") == "high"
    assert parse_severity("snowdevil: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity windcrust: high") is None
    assert parse_severity("priority glazeice: high") is None
    assert parse_severity("urgency verglas: high") is None
    assert parse_severity("confidence leadwater: high") is None
    assert parse_severity("likelihood icefog: high") is None
    assert parse_severity("sensitivity snowdevil: high") is None
    assert parse_severity("windcrust: shown") is None
    assert parse_severity("depthhoar: named") is None
    assert parse_severity("surfacehoar: plain") is None
    assert parse_severity("superimposedice: shown") is None
    assert parse_severity("iceout: named") is None
    assert parse_severity("leadwater: plain") is None
    assert parse_severity("frostflower: shown") is None
    assert parse_severity("iceflower: named") is None
    assert parse_severity("snowflower: plain") is None
    assert parse_severity("rimeice: shown") is None
    assert parse_severity("glazeice: named") is None
    assert parse_severity("hoarfrost: plain") is None
    assert parse_severity("verglas: shown") is None
    assert parse_severity("blackfrost: named") is None
    assert parse_severity("whitefrost: plain") is None
    assert parse_severity("frostsmoke: shown") is None
    assert parse_severity("steamfog: named") is None
    assert parse_severity("icefog: plain") is None
    assert parse_severity("diamondust: shown") is None
    assert parse_severity("snowdevil: named") is None
    assert parse_severity("windcrust: 9") is None
    assert parse_severity("glazeice: 9") is None
    assert parse_severity("snowdevil: 9") is None
    assert parse_severity("iceblink: high") == "high"
    assert parse_severity("suncrust: high") == "high"


def test_severity_bare_groundblizzard_whiteout_blizzard_snowdrift_windslab_slushflow_snowpack_firnline_snowline_iceline_thundersnow_graupel_snowmelt_meltwater_snowbank_driftice_shoreice_landice_seaice_lakeice_labels():

    # Regression: bare
    # groundblizzard/whiteout/blizzard/snowdrift/windslab/slushflow/snowpack/firnline/snowline/iceline/thundersnow/graupel/snowmelt/meltwater/snowbank/driftice/shoreice/landice/seaice/lakeice
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already
    # does.
    assert parse_severity("groundblizzard: high") == "high"
    assert parse_severity("whiteout: critical") == "critical"
    assert parse_severity("blizzard: severe") == "high"
    assert parse_severity("snowdrift: medium") == "medium"
    assert parse_severity("windslab: low") == "low"
    assert parse_severity("slushflow: moderate") == "moderate"
    assert parse_severity("snowpack: high") == "high"
    assert parse_severity("firnline: critical") == "critical"
    assert parse_severity("snowline: severe") == "high"
    assert parse_severity("iceline: medium") == "medium"
    assert parse_severity("thundersnow: low") == "low"
    assert parse_severity("graupel: moderate") == "moderate"
    assert parse_severity("snowmelt: high") == "high"
    assert parse_severity("meltwater: critical") == "critical"
    assert parse_severity("snowbank: severe") == "high"
    assert parse_severity("driftice: medium") == "medium"
    assert parse_severity("shoreice: low") == "low"
    assert parse_severity("landice: moderate") == "moderate"
    assert parse_severity("seaice: high") == "high"
    assert parse_severity("lakeice: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity groundblizzard: high") is None
    assert parse_severity("priority snowpack: high") is None
    assert parse_severity("urgency graupel: high") is None
    assert parse_severity("confidence meltwater: high") is None
    assert parse_severity("likelihood seaice: high") is None
    assert parse_severity("sensitivity lakeice: high") is None
    assert parse_severity("groundblizzard: shown") is None
    assert parse_severity("whiteout: named") is None
    assert parse_severity("blizzard: plain") is None
    assert parse_severity("snowdrift: shown") is None
    assert parse_severity("windslab: named") is None
    assert parse_severity("slushflow: plain") is None
    assert parse_severity("snowpack: shown") is None
    assert parse_severity("firnline: named") is None
    assert parse_severity("snowline: plain") is None
    assert parse_severity("iceline: shown") is None
    assert parse_severity("thundersnow: named") is None
    assert parse_severity("graupel: plain") is None
    assert parse_severity("snowmelt: shown") is None
    assert parse_severity("meltwater: named") is None
    assert parse_severity("snowbank: plain") is None
    assert parse_severity("driftice: shown") is None
    assert parse_severity("shoreice: named") is None
    assert parse_severity("landice: plain") is None
    assert parse_severity("seaice: shown") is None
    assert parse_severity("lakeice: named") is None
    assert parse_severity("groundblizzard: 9") is None
    assert parse_severity("snowpack: 9") is None
    assert parse_severity("lakeice: 9") is None
    assert parse_severity("windcrust: high") == "high"
    assert parse_severity("snowdevil: high") == "high"


def test_severity_bare_riverice_glacierice_snowcover_icecover_hailstorm_sleet_icesheet_iceflow_icestream_firnfield_snowpatch_icemargin_slush_rime_hoar_frost_icicle_snowflake_hailstone_snowgrain_labels():

    # Regression: bare
    # riverice/glacierice/snowcover/icecover/hailstorm/sleet/icesheet/iceflow/icestream/firnfield/snowpatch/icemargin/slush/rime/hoar/frost/icicle/snowflake/hailstone/snowgrain
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already
    # does.
    assert parse_severity("riverice: high") == "high"
    assert parse_severity("glacierice: critical") == "critical"
    assert parse_severity("snowcover: severe") == "high"
    assert parse_severity("icecover: medium") == "medium"
    assert parse_severity("hailstorm: low") == "low"
    assert parse_severity("sleet: moderate") == "moderate"
    assert parse_severity("icesheet: high") == "high"
    assert parse_severity("iceflow: critical") == "critical"
    assert parse_severity("icestream: severe") == "high"
    assert parse_severity("firnfield: medium") == "medium"
    assert parse_severity("snowpatch: low") == "low"
    assert parse_severity("icemargin: moderate") == "moderate"
    assert parse_severity("slush: high") == "high"
    assert parse_severity("rime: critical") == "critical"
    assert parse_severity("hoar: severe") == "high"
    assert parse_severity("frost: medium") == "medium"
    assert parse_severity("icicle: low") == "low"
    assert parse_severity("snowflake: moderate") == "moderate"
    assert parse_severity("hailstone: high") == "high"
    assert parse_severity("snowgrain: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity riverice: high") is None
    assert parse_severity("priority icesheet: high") is None
    assert parse_severity("urgency icemargin: high") is None
    assert parse_severity("confidence rime: high") is None
    assert parse_severity("likelihood hailstone: high") is None
    assert parse_severity("sensitivity snowgrain: high") is None
    assert parse_severity("riverice: shown") is None
    assert parse_severity("glacierice: named") is None
    assert parse_severity("snowcover: plain") is None
    assert parse_severity("icecover: shown") is None
    assert parse_severity("hailstorm: named") is None
    assert parse_severity("sleet: plain") is None
    assert parse_severity("icesheet: shown") is None
    assert parse_severity("iceflow: named") is None
    assert parse_severity("icestream: plain") is None
    assert parse_severity("firnfield: shown") is None
    assert parse_severity("snowpatch: named") is None
    assert parse_severity("icemargin: plain") is None
    assert parse_severity("slush: shown") is None
    assert parse_severity("rime: named") is None
    assert parse_severity("hoar: plain") is None
    assert parse_severity("frost: shown") is None
    assert parse_severity("icicle: named") is None
    assert parse_severity("snowflake: plain") is None
    assert parse_severity("hailstone: shown") is None
    assert parse_severity("snowgrain: named") is None
    assert parse_severity("riverice: 9") is None
    assert parse_severity("icesheet: 9") is None
    assert parse_severity("snowgrain: 9") is None
    assert parse_severity("groundblizzard: high") == "high"
    assert parse_severity("lakeice: high") == "high"


def test_severity_bare_icegrain_firngrain_depthrime_surfacerime_icepellet_freezingrain_freezingdrizzle_hailshower_snowshower_snowburst_frostbite_icemelt_snowdepth_icedepth_snowwater_meltseason_snowseason_iceage_glacialice_packedsnow_labels():

    # Regression: bare
    # icegrain/firngrain/depthrime/surfacerime/icepellet/freezingrain/freezingdrizzle/hailshower/snowshower/snowburst/frostbite/icemelt/snowdepth/icedepth/snowwater/meltseason/snowseason/iceage/glacialice/packedsnow
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already
    # does.
    assert parse_severity("icegrain: high") == "high"
    assert parse_severity("firngrain: critical") == "critical"
    assert parse_severity("depthrime: severe") == "high"
    assert parse_severity("surfacerime: medium") == "medium"
    assert parse_severity("icepellet: low") == "low"
    assert parse_severity("freezingrain: moderate") == "moderate"
    assert parse_severity("freezingdrizzle: high") == "high"
    assert parse_severity("hailshower: critical") == "critical"
    assert parse_severity("snowshower: severe") == "high"
    assert parse_severity("snowburst: medium") == "medium"
    assert parse_severity("frostbite: low") == "low"
    assert parse_severity("icemelt: moderate") == "moderate"
    assert parse_severity("snowdepth: high") == "high"
    assert parse_severity("icedepth: critical") == "critical"
    assert parse_severity("snowwater: severe") == "high"
    assert parse_severity("meltseason: medium") == "medium"
    assert parse_severity("snowseason: low") == "low"
    assert parse_severity("iceage: moderate") == "moderate"
    assert parse_severity("glacialice: high") == "high"
    assert parse_severity("packedsnow: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity icegrain: high") is None
    assert parse_severity("priority hailshower: high") is None
    assert parse_severity("urgency snowdepth: high") is None
    assert parse_severity("confidence iceage: high") is None
    assert parse_severity("likelihood glacialice: high") is None
    assert parse_severity("sensitivity packedsnow: high") is None
    assert parse_severity("icegrain: shown") is None
    assert parse_severity("firngrain: named") is None
    assert parse_severity("depthrime: plain") is None
    assert parse_severity("surfacerime: shown") is None
    assert parse_severity("icepellet: named") is None
    assert parse_severity("freezingrain: plain") is None
    assert parse_severity("freezingdrizzle: shown") is None
    assert parse_severity("hailshower: named") is None
    assert parse_severity("snowshower: plain") is None
    assert parse_severity("snowburst: shown") is None
    assert parse_severity("frostbite: named") is None
    assert parse_severity("icemelt: plain") is None
    assert parse_severity("snowdepth: shown") is None
    assert parse_severity("icedepth: named") is None
    assert parse_severity("snowwater: plain") is None
    assert parse_severity("meltseason: shown") is None
    assert parse_severity("snowseason: named") is None
    assert parse_severity("iceage: plain") is None
    assert parse_severity("glacialice: shown") is None
    assert parse_severity("packedsnow: named") is None
    assert parse_severity("icegrain: 9") is None
    assert parse_severity("hailshower: 9") is None
    assert parse_severity("packedsnow: 9") is None
    assert parse_severity("riverice: high") == "high"
    assert parse_severity("snowgrain: high") == "high"


def test_severity_bare_freshsnow_wetsnow_drysnow_firnsnow_snowcrust_icecrystal_snowcrystal_hailpellet_snowpellet_iceball_snowball_hailshaft_rainshaft_snowshaft_frostpocket_coldpool_snowveil_iceveil_frostveil_snowhaze_labels():

    # Regression: bare freshsnow/wetsnow/drysnow/firnsnow/snowcrust/
    # icecrystal/snowcrystal/hailpellet/snowpellet/iceball/snowball/
    # hailshaft/rainshaft/snowshaft/frostpocket/coldpool/snowveil/ic
    # eveil/frostveil/snowhaze labels recorded no severity; they
    # name ice or frozen ground of the whole, the extent of the
    # property, as fragment already does.
    assert parse_severity("freshsnow: high") == "high"
    assert parse_severity("wetsnow: critical") == "critical"
    assert parse_severity("drysnow: severe") == "high"
    assert parse_severity("firnsnow: medium") == "medium"
    assert parse_severity("snowcrust: low") == "low"
    assert parse_severity("icecrystal: moderate") == "moderate"
    assert parse_severity("snowcrystal: high") == "high"
    assert parse_severity("hailpellet: critical") == "critical"
    assert parse_severity("snowpellet: severe") == "high"
    assert parse_severity("iceball: medium") == "medium"
    assert parse_severity("snowball: low") == "low"
    assert parse_severity("hailshaft: moderate") == "moderate"
    assert parse_severity("rainshaft: high") == "high"
    assert parse_severity("snowshaft: critical") == "critical"
    assert parse_severity("frostpocket: severe") == "high"
    assert parse_severity("coldpool: medium") == "medium"
    assert parse_severity("snowveil: low") == "low"
    assert parse_severity("iceveil: moderate") == "moderate"
    assert parse_severity("frostveil: high") == "high"
    assert parse_severity("snowhaze: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity freshsnow: high") is None
    assert parse_severity("priority snowball: high") is None
    assert parse_severity("urgency coldpool: high") is None
    assert parse_severity("confidence snowhaze: high") is None
    assert parse_severity("likelihood iceveil: high") is None
    assert parse_severity("sensitivity frostveil: high") is None
    assert parse_severity("freshsnow: shown") is None
    assert parse_severity("wetsnow: named") is None
    assert parse_severity("drysnow: plain") is None
    assert parse_severity("firnsnow: shown") is None
    assert parse_severity("snowcrust: named") is None
    assert parse_severity("icecrystal: plain") is None
    assert parse_severity("snowcrystal: shown") is None
    assert parse_severity("hailpellet: named") is None
    assert parse_severity("snowpellet: plain") is None
    assert parse_severity("iceball: shown") is None
    assert parse_severity("snowball: named") is None
    assert parse_severity("hailshaft: plain") is None
    assert parse_severity("rainshaft: shown") is None
    assert parse_severity("snowshaft: named") is None
    assert parse_severity("frostpocket: plain") is None
    assert parse_severity("coldpool: shown") is None
    assert parse_severity("snowveil: named") is None
    assert parse_severity("iceveil: plain") is None
    assert parse_severity("frostveil: shown") is None
    assert parse_severity("snowhaze: named") is None
    assert parse_severity("freshsnow: 9") is None
    assert parse_severity("snowball: 9") is None
    assert parse_severity("snowhaze: 9") is None
    assert parse_severity("icegrain: high") == "high"
    assert parse_severity("packedsnow: high") == "high"


def test_severity_bare_icehaze_freezingfog_snowfog_rimefog_frostfog_snowmist_icemist_snowspray_icespray_freezingspray_snowglare_iceglare_frostglare_snowblind_iceblind_coldfront_warmfront_snowfront_frostfront_hailfront_labels():

    # Regression: bare icehaze/freezingfog/snowfog/rimefog/frostfog/snowmist/icemist/snowspray/icespray/freezingspray/snowglare/iceglare/frostglare/snowblind/iceblind/coldfront/warmfront/snowfront/frostfront/hailfront labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("icehaze: high") == "high"
    assert parse_severity("freezingfog: critical") == "critical"
    assert parse_severity("snowfog: severe") == "high"
    assert parse_severity("rimefog: medium") == "medium"
    assert parse_severity("frostfog: low") == "low"
    assert parse_severity("snowmist: moderate") == "moderate"
    assert parse_severity("icemist: high") == "high"
    assert parse_severity("snowspray: critical") == "critical"
    assert parse_severity("icespray: severe") == "high"
    assert parse_severity("freezingspray: medium") == "medium"
    assert parse_severity("snowglare: low") == "low"
    assert parse_severity("iceglare: moderate") == "moderate"
    assert parse_severity("frostglare: high") == "high"
    assert parse_severity("snowblind: critical") == "critical"
    assert parse_severity("iceblind: severe") == "high"
    assert parse_severity("coldfront: medium") == "medium"
    assert parse_severity("warmfront: low") == "low"
    assert parse_severity("snowfront: moderate") == "moderate"
    assert parse_severity("frostfront: high") == "high"
    assert parse_severity("hailfront: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity icehaze: high") is None
    assert parse_severity("priority freezingspray: high") is None
    assert parse_severity("urgency iceblind: high") is None
    assert parse_severity("confidence hailfront: high") is None
    assert parse_severity("likelihood snowglare: high") is None
    assert parse_severity("sensitivity warmfront: high") is None
    assert parse_severity("icehaze: shown") is None
    assert parse_severity("freezingfog: named") is None
    assert parse_severity("snowfog: plain") is None
    assert parse_severity("rimefog: shown") is None
    assert parse_severity("frostfog: named") is None
    assert parse_severity("snowmist: plain") is None
    assert parse_severity("icemist: shown") is None
    assert parse_severity("snowspray: named") is None
    assert parse_severity("icespray: plain") is None
    assert parse_severity("freezingspray: shown") is None
    assert parse_severity("snowglare: named") is None
    assert parse_severity("iceglare: plain") is None
    assert parse_severity("frostglare: shown") is None
    assert parse_severity("snowblind: named") is None
    assert parse_severity("iceblind: plain") is None
    assert parse_severity("coldfront: shown") is None
    assert parse_severity("warmfront: named") is None
    assert parse_severity("snowfront: plain") is None
    assert parse_severity("frostfront: shown") is None
    assert parse_severity("hailfront: named") is None
    assert parse_severity("icehaze: 9") is None
    assert parse_severity("freezingspray: 9") is None
    assert parse_severity("hailfront: 9") is None
    assert parse_severity("freshsnow: high") == "high"
    assert parse_severity("snowhaze: high") == "high"


def test_severity_bare_frostmist_rainmist_fogbank_mistbank_hailmist_sleetmist_freezingmist_coldwave_heatwave_snowwave_frostwave_icewave_hailwave_rainwave_coldspell_dryspell_wetspell_snowspell_frostspell_icespell_labels():

    # Regression: bare frostmist/rainmist/fogbank/mistbank/hailmist/sleetmist/freezingmist/coldwave/heatwave/snowwave/frostwave/icewave/hailwave/rainwave/coldspell/dryspell/wetspell/snowspell/frostspell/icespell labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("frostmist: high") == "high"
    assert parse_severity("rainmist: critical") == "critical"
    assert parse_severity("fogbank: severe") == "high"
    assert parse_severity("mistbank: medium") == "medium"
    assert parse_severity("hailmist: low") == "low"
    assert parse_severity("sleetmist: moderate") == "moderate"
    assert parse_severity("freezingmist: high") == "high"
    assert parse_severity("coldwave: critical") == "critical"
    assert parse_severity("heatwave: severe") == "high"
    assert parse_severity("snowwave: medium") == "medium"
    assert parse_severity("frostwave: low") == "low"
    assert parse_severity("icewave: moderate") == "moderate"
    assert parse_severity("hailwave: high") == "high"
    assert parse_severity("rainwave: critical") == "critical"
    assert parse_severity("coldspell: severe") == "high"
    assert parse_severity("dryspell: medium") == "medium"
    assert parse_severity("wetspell: low") == "low"
    assert parse_severity("snowspell: moderate") == "moderate"
    assert parse_severity("frostspell: high") == "high"
    assert parse_severity("icespell: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity frostmist: high") is None
    assert parse_severity("priority freezingmist: high") is None
    assert parse_severity("urgency coldwave: high") is None
    assert parse_severity("confidence icespell: high") is None
    assert parse_severity("likelihood hailwave: high") is None
    assert parse_severity("sensitivity heatwave: high") is None
    assert parse_severity("frostmist: shown") is None
    assert parse_severity("rainmist: named") is None
    assert parse_severity("fogbank: plain") is None
    assert parse_severity("mistbank: shown") is None
    assert parse_severity("hailmist: named") is None
    assert parse_severity("sleetmist: plain") is None
    assert parse_severity("freezingmist: shown") is None
    assert parse_severity("coldwave: named") is None
    assert parse_severity("heatwave: plain") is None
    assert parse_severity("snowwave: shown") is None
    assert parse_severity("frostwave: named") is None
    assert parse_severity("icewave: plain") is None
    assert parse_severity("hailwave: shown") is None
    assert parse_severity("rainwave: named") is None
    assert parse_severity("coldspell: plain") is None
    assert parse_severity("dryspell: shown") is None
    assert parse_severity("wetspell: named") is None
    assert parse_severity("snowspell: plain") is None
    assert parse_severity("frostspell: shown") is None
    assert parse_severity("icespell: named") is None
    assert parse_severity("frostmist: 9") is None
    assert parse_severity("freezingmist: 9") is None
    assert parse_severity("icespell: 9") is None
    assert parse_severity("icehaze: high") == "high"
    assert parse_severity("hailfront: high") == "high"


def test_severity_bare_sleetfront_rainfront_fogfront_mistfront_thunderfront_stormfront_windfront_heatfront_warmspell_hotspell_rainspell_stormspell_windspell_thunderspell_coldsnap_heatsnap_warmsnap_hotsnap_rainsnap_stormsnap_labels():

    # Regression: bare sleetfront/rainfront/fogfront/mistfront/thunderfront/stormfront/windfront/heatfront/warmspell/hotspell/rainspell/stormspell/windspell/thunderspell/coldsnap/heatsnap/warmsnap/hotsnap/rainsnap/stormsnap labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("sleetfront: high") == "high"
    assert parse_severity("rainfront: critical") == "critical"
    assert parse_severity("fogfront: severe") == "high"
    assert parse_severity("mistfront: medium") == "medium"
    assert parse_severity("thunderfront: low") == "low"
    assert parse_severity("stormfront: moderate") == "moderate"
    assert parse_severity("windfront: high") == "high"
    assert parse_severity("heatfront: critical") == "critical"
    assert parse_severity("warmspell: severe") == "high"
    assert parse_severity("hotspell: medium") == "medium"
    assert parse_severity("rainspell: low") == "low"
    assert parse_severity("stormspell: moderate") == "moderate"
    assert parse_severity("windspell: high") == "high"
    assert parse_severity("thunderspell: critical") == "critical"
    assert parse_severity("coldsnap: severe") == "high"
    assert parse_severity("heatsnap: medium") == "medium"
    assert parse_severity("warmsnap: low") == "low"
    assert parse_severity("hotsnap: moderate") == "moderate"
    assert parse_severity("rainsnap: high") == "high"
    assert parse_severity("stormsnap: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity sleetfront: high") is None
    assert parse_severity("priority windfront: high") is None
    assert parse_severity("urgency windspell: high") is None
    assert parse_severity("confidence stormsnap: high") is None
    assert parse_severity("likelihood thunderspell: high") is None
    assert parse_severity("sensitivity warmspell: high") is None
    assert parse_severity("sleetfront: shown") is None
    assert parse_severity("rainfront: named") is None
    assert parse_severity("fogfront: plain") is None
    assert parse_severity("mistfront: shown") is None
    assert parse_severity("thunderfront: named") is None
    assert parse_severity("stormfront: plain") is None
    assert parse_severity("windfront: shown") is None
    assert parse_severity("heatfront: named") is None
    assert parse_severity("warmspell: plain") is None
    assert parse_severity("hotspell: shown") is None
    assert parse_severity("rainspell: named") is None
    assert parse_severity("stormspell: plain") is None
    assert parse_severity("windspell: shown") is None
    assert parse_severity("thunderspell: named") is None
    assert parse_severity("coldsnap: plain") is None
    assert parse_severity("heatsnap: shown") is None
    assert parse_severity("warmsnap: named") is None
    assert parse_severity("hotsnap: plain") is None
    assert parse_severity("rainsnap: shown") is None
    assert parse_severity("stormsnap: named") is None
    assert parse_severity("sleetfront: 9") is None
    assert parse_severity("windfront: 9") is None
    assert parse_severity("stormsnap: 9") is None
    assert parse_severity("frostmist: high") == "high"
    assert parse_severity("icespell: high") == "high"


def test_severity_bare_frostsnap_icesnap_snowsnap_fogsnap_mistsnap_hailsnap_sleetsnap_freezingsnap_drysnap_wetsnap_thunderwave_stormwave_windwave_fogwave_mistwave_thundermist_stormmist_windmist_fogspell_mistspell_labels():

    # Regression: bare frostsnap/icesnap/snowsnap/fogsnap/mistsnap/hailsnap/sleetsnap/freezingsnap/drysnap/wetsnap/thunderwave/stormwave/windwave/fogwave/mistwave/thundermist/stormmist/windmist/fogspell/mistspell labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("frostsnap: high") == "high"
    assert parse_severity("icesnap: critical") == "critical"
    assert parse_severity("snowsnap: severe") == "high"
    assert parse_severity("fogsnap: medium") == "medium"
    assert parse_severity("mistsnap: low") == "low"
    assert parse_severity("hailsnap: moderate") == "moderate"
    assert parse_severity("sleetsnap: high") == "high"
    assert parse_severity("freezingsnap: critical") == "critical"
    assert parse_severity("drysnap: severe") == "high"
    assert parse_severity("wetsnap: medium") == "medium"
    assert parse_severity("thunderwave: low") == "low"
    assert parse_severity("stormwave: moderate") == "moderate"
    assert parse_severity("windwave: high") == "high"
    assert parse_severity("fogwave: critical") == "critical"
    assert parse_severity("mistwave: severe") == "high"
    assert parse_severity("thundermist: medium") == "medium"
    assert parse_severity("stormmist: low") == "low"
    assert parse_severity("windmist: moderate") == "moderate"
    assert parse_severity("fogspell: high") == "high"
    assert parse_severity("mistspell: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity frostsnap: high") is None
    assert parse_severity("priority thunderwave: high") is None
    assert parse_severity("urgency fogspell: high") is None
    assert parse_severity("confidence mistspell: high") is None
    assert parse_severity("likelihood thundermist: high") is None
    assert parse_severity("sensitivity drysnap: high") is None
    assert parse_severity("frostsnap: shown") is None
    assert parse_severity("icesnap: named") is None
    assert parse_severity("snowsnap: plain") is None
    assert parse_severity("fogsnap: shown") is None
    assert parse_severity("mistsnap: named") is None
    assert parse_severity("hailsnap: plain") is None
    assert parse_severity("sleetsnap: shown") is None
    assert parse_severity("freezingsnap: named") is None
    assert parse_severity("drysnap: plain") is None
    assert parse_severity("wetsnap: shown") is None
    assert parse_severity("thunderwave: named") is None
    assert parse_severity("stormwave: plain") is None
    assert parse_severity("windwave: shown") is None
    assert parse_severity("fogwave: named") is None
    assert parse_severity("mistwave: plain") is None
    assert parse_severity("thundermist: shown") is None
    assert parse_severity("stormmist: named") is None
    assert parse_severity("windmist: plain") is None
    assert parse_severity("fogspell: shown") is None
    assert parse_severity("mistspell: named") is None
    assert parse_severity("frostsnap: 9") is None
    assert parse_severity("thunderwave: 9") is None
    assert parse_severity("mistspell: 9") is None
    assert parse_severity("sleetfront: high") == "high"
    assert parse_severity("stormsnap: high") == "high"


def test_severity_bare_hailspell_sleetspell_freezingspell_thunderhail_stormhail_windhail_foghail_misthail_thunderfog_stormfog_windfog_thunderhaze_stormhaze_windhaze_foghaze_misthaze_thundercloud_stormcloud_windcloud_fogcloud_labels():

    # Regression: bare hailspell/sleetspell/freezingspell/thunderhail/stormhail/windhail/foghail/misthail/thunderfog/stormfog/windfog/thunderhaze/stormhaze/windhaze/foghaze/misthaze/thundercloud/stormcloud/windcloud/fogcloud labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("hailspell: high") == "high"
    assert parse_severity("sleetspell: critical") == "critical"
    assert parse_severity("freezingspell: severe") == "high"
    assert parse_severity("thunderhail: medium") == "medium"
    assert parse_severity("stormhail: low") == "low"
    assert parse_severity("windhail: moderate") == "moderate"
    assert parse_severity("foghail: high") == "high"
    assert parse_severity("misthail: critical") == "critical"
    assert parse_severity("thunderfog: severe") == "high"
    assert parse_severity("stormfog: medium") == "medium"
    assert parse_severity("windfog: low") == "low"
    assert parse_severity("thunderhaze: moderate") == "moderate"
    assert parse_severity("stormhaze: high") == "high"
    assert parse_severity("windhaze: critical") == "critical"
    assert parse_severity("foghaze: severe") == "high"
    assert parse_severity("misthaze: medium") == "medium"
    assert parse_severity("thundercloud: low") == "low"
    assert parse_severity("stormcloud: moderate") == "moderate"
    assert parse_severity("windcloud: high") == "high"
    assert parse_severity("fogcloud: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity hailspell: high") is None
    assert parse_severity("priority thunderhail: high") is None
    assert parse_severity("urgency foghail: high") is None
    assert parse_severity("confidence fogcloud: high") is None
    assert parse_severity("likelihood stormfog: high") is None
    assert parse_severity("sensitivity freezingspell: high") is None
    assert parse_severity("hailspell: shown") is None
    assert parse_severity("sleetspell: named") is None
    assert parse_severity("freezingspell: plain") is None
    assert parse_severity("thunderhail: shown") is None
    assert parse_severity("stormhail: named") is None
    assert parse_severity("windhail: plain") is None
    assert parse_severity("foghail: shown") is None
    assert parse_severity("misthail: named") is None
    assert parse_severity("thunderfog: plain") is None
    assert parse_severity("stormfog: shown") is None
    assert parse_severity("windfog: named") is None
    assert parse_severity("thunderhaze: plain") is None
    assert parse_severity("stormhaze: shown") is None
    assert parse_severity("windhaze: named") is None
    assert parse_severity("foghaze: plain") is None
    assert parse_severity("misthaze: shown") is None
    assert parse_severity("thundercloud: named") is None
    assert parse_severity("stormcloud: plain") is None
    assert parse_severity("windcloud: shown") is None
    assert parse_severity("fogcloud: named") is None
    assert parse_severity("hailspell: 9") is None
    assert parse_severity("windfog: 9") is None
    assert parse_severity("fogcloud: 9") is None
    assert parse_severity("frostsnap: high") == "high"
    assert parse_severity("mistspell: high") == "high"


def test_severity_bare_mistcloud_raincloud_snowcloud_hailcloud_sleetcloud_freezingcloud_thunderrain_stormrain_windrain_fograin_mistrain_stormsnow_windsnow_fogsnow_mistsnow_thunderice_stormice_windice_fogice_mistice_labels():

    # Regression: bare mistcloud/raincloud/snowcloud/hailcloud/sleetcloud/freezingcloud/thunderrain/stormrain/windrain/fograin/mistrain/stormsnow/windsnow/fogsnow/mistsnow/thunderice/stormice/windice/fogice/mistice labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("mistcloud: high") == "high"
    assert parse_severity("raincloud: critical") == "critical"
    assert parse_severity("snowcloud: severe") == "high"
    assert parse_severity("hailcloud: medium") == "medium"
    assert parse_severity("sleetcloud: low") == "low"
    assert parse_severity("freezingcloud: moderate") == "moderate"
    assert parse_severity("thunderrain: high") == "high"
    assert parse_severity("stormrain: critical") == "critical"
    assert parse_severity("windrain: severe") == "high"
    assert parse_severity("fograin: medium") == "medium"
    assert parse_severity("mistrain: low") == "low"
    assert parse_severity("stormsnow: moderate") == "moderate"
    assert parse_severity("windsnow: high") == "high"
    assert parse_severity("fogsnow: critical") == "critical"
    assert parse_severity("mistsnow: severe") == "high"
    assert parse_severity("thunderice: medium") == "medium"
    assert parse_severity("stormice: low") == "low"
    assert parse_severity("windice: moderate") == "moderate"
    assert parse_severity("fogice: high") == "high"
    assert parse_severity("mistice: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity mistcloud: high") is None
    assert parse_severity("priority thunderrain: high") is None
    assert parse_severity("urgency fograin: high") is None
    assert parse_severity("confidence mistice: high") is None
    assert parse_severity("likelihood stormsnow: high") is None
    assert parse_severity("sensitivity freezingcloud: high") is None
    assert parse_severity("mistcloud: shown") is None
    assert parse_severity("raincloud: named") is None
    assert parse_severity("snowcloud: plain") is None
    assert parse_severity("hailcloud: shown") is None
    assert parse_severity("sleetcloud: named") is None
    assert parse_severity("freezingcloud: plain") is None
    assert parse_severity("thunderrain: shown") is None
    assert parse_severity("stormrain: named") is None
    assert parse_severity("windrain: plain") is None
    assert parse_severity("fograin: shown") is None
    assert parse_severity("mistrain: named") is None
    assert parse_severity("stormsnow: plain") is None
    assert parse_severity("windsnow: shown") is None
    assert parse_severity("fogsnow: named") is None
    assert parse_severity("mistsnow: plain") is None
    assert parse_severity("thunderice: shown") is None
    assert parse_severity("stormice: named") is None
    assert parse_severity("windice: plain") is None
    assert parse_severity("fogice: shown") is None
    assert parse_severity("mistice: named") is None
    assert parse_severity("mistcloud: 9") is None
    assert parse_severity("mistrain: 9") is None
    assert parse_severity("mistice: 9") is None
    assert parse_severity("hailspell: high") == "high"
    assert parse_severity("fogcloud: high") == "high"


def test_severity_bare_stormfrost_windfrost_fogfrost_mistfrost_thunderdew_stormdew_winddew_fogdew_mistdew_thunderdrizzle_stormdrizzle_winddrizzle_fogdrizzle_mistdrizzle_thunderdownpour_stormdownpour_winddownpour_fogdownpour_mistdownpour_thunderdeluge_labels():

    # Regression: bare stormfrost/windfrost/fogfrost/mistfrost/thunderdew/stormdew/winddew/fogdew/mistdew/thunderdrizzle/stormdrizzle/winddrizzle/fogdrizzle/mistdrizzle/thunderdownpour/stormdownpour/winddownpour/fogdownpour/mistdownpour/thunderdeluge labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormfrost: high") == "high"
    assert parse_severity("windfrost: critical") == "critical"
    assert parse_severity("fogfrost: severe") == "high"
    assert parse_severity("mistfrost: medium") == "medium"
    assert parse_severity("thunderdew: low") == "low"
    assert parse_severity("stormdew: moderate") == "moderate"
    assert parse_severity("winddew: high") == "high"
    assert parse_severity("fogdew: critical") == "critical"
    assert parse_severity("mistdew: severe") == "high"
    assert parse_severity("thunderdrizzle: medium") == "medium"
    assert parse_severity("stormdrizzle: low") == "low"
    assert parse_severity("winddrizzle: moderate") == "moderate"
    assert parse_severity("fogdrizzle: high") == "high"
    assert parse_severity("mistdrizzle: critical") == "critical"
    assert parse_severity("thunderdownpour: severe") == "high"
    assert parse_severity("stormdownpour: medium") == "medium"
    assert parse_severity("winddownpour: low") == "low"
    assert parse_severity("fogdownpour: moderate") == "moderate"
    assert parse_severity("mistdownpour: high") == "high"
    assert parse_severity("thunderdeluge: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormfrost: high") is None
    assert parse_severity("priority thunderdew: high") is None
    assert parse_severity("urgency fogdew: high") is None
    assert parse_severity("confidence thunderdeluge: high") is None
    assert parse_severity("likelihood stormdrizzle: high") is None
    assert parse_severity("sensitivity mistfrost: high") is None
    assert parse_severity("stormfrost: shown") is None
    assert parse_severity("windfrost: named") is None
    assert parse_severity("fogfrost: plain") is None
    assert parse_severity("mistfrost: shown") is None
    assert parse_severity("thunderdew: named") is None
    assert parse_severity("stormdew: plain") is None
    assert parse_severity("winddew: shown") is None
    assert parse_severity("fogdew: named") is None
    assert parse_severity("mistdew: plain") is None
    assert parse_severity("thunderdrizzle: shown") is None
    assert parse_severity("stormdrizzle: named") is None
    assert parse_severity("winddrizzle: plain") is None
    assert parse_severity("fogdrizzle: shown") is None
    assert parse_severity("mistdrizzle: named") is None
    assert parse_severity("thunderdownpour: plain") is None
    assert parse_severity("stormdownpour: shown") is None
    assert parse_severity("winddownpour: named") is None
    assert parse_severity("fogdownpour: plain") is None
    assert parse_severity("mistdownpour: shown") is None
    assert parse_severity("thunderdeluge: named") is None
    assert parse_severity("stormfrost: 9") is None
    assert parse_severity("thunderdew: 9") is None
    assert parse_severity("thunderdeluge: 9") is None
    assert parse_severity("mistcloud: high") == "high"
    assert parse_severity("mistice: high") == "high"


def test_severity_bare_stormdeluge_winddeluge_fogdeluge_mistdeluge_thunderflood_stormflood_windflood_fogflood_mistflood_thundershower_stormshower_windshower_fogshower_mistshower_thunderburst_stormburst_windburst_fogburst_mistburst_thundergust_labels():

    # Regression: bare stormdeluge/winddeluge/fogdeluge/mistdeluge/thunderflood/stormflood/windflood/fogflood/mistflood/thundershower/stormshower/windshower/fogshower/mistshower/thunderburst/stormburst/windburst/fogburst/mistburst/thundergust labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormdeluge: high") == "high"
    assert parse_severity("winddeluge: critical") == "critical"
    assert parse_severity("fogdeluge: severe") == "high"
    assert parse_severity("mistdeluge: medium") == "medium"
    assert parse_severity("thunderflood: low") == "low"
    assert parse_severity("stormflood: moderate") == "moderate"
    assert parse_severity("windflood: high") == "high"
    assert parse_severity("fogflood: critical") == "critical"
    assert parse_severity("mistflood: severe") == "high"
    assert parse_severity("thundershower: medium") == "medium"
    assert parse_severity("stormshower: low") == "low"
    assert parse_severity("windshower: moderate") == "moderate"
    assert parse_severity("fogshower: high") == "high"
    assert parse_severity("mistshower: critical") == "critical"
    assert parse_severity("thunderburst: severe") == "high"
    assert parse_severity("stormburst: medium") == "medium"
    assert parse_severity("windburst: low") == "low"
    assert parse_severity("fogburst: moderate") == "moderate"
    assert parse_severity("mistburst: high") == "high"
    assert parse_severity("thundergust: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormdeluge: high") is None
    assert parse_severity("priority thunderflood: high") is None
    assert parse_severity("urgency fogflood: high") is None
    assert parse_severity("confidence thundergust: high") is None
    assert parse_severity("likelihood fogshower: high") is None
    assert parse_severity("sensitivity mistdeluge: high") is None
    assert parse_severity("stormdeluge: shown") is None
    assert parse_severity("winddeluge: named") is None
    assert parse_severity("fogdeluge: plain") is None
    assert parse_severity("mistdeluge: shown") is None
    assert parse_severity("thunderflood: named") is None
    assert parse_severity("stormflood: plain") is None
    assert parse_severity("windflood: shown") is None
    assert parse_severity("fogflood: named") is None
    assert parse_severity("mistflood: plain") is None
    assert parse_severity("thundershower: shown") is None
    assert parse_severity("stormshower: named") is None
    assert parse_severity("windshower: plain") is None
    assert parse_severity("fogshower: shown") is None
    assert parse_severity("mistshower: named") is None
    assert parse_severity("thunderburst: plain") is None
    assert parse_severity("stormburst: shown") is None
    assert parse_severity("windburst: named") is None
    assert parse_severity("fogburst: plain") is None
    assert parse_severity("mistburst: shown") is None
    assert parse_severity("thundergust: named") is None
    assert parse_severity("stormdeluge: 9") is None
    assert parse_severity("thunderflood: 9") is None
    assert parse_severity("thundergust: 9") is None
    assert parse_severity("stormfrost: high") == "high"
    assert parse_severity("thunderdeluge: high") == "high"


def test_severity_bare_stormgust_windgust_foggust_mistgust_thunderbreeze_stormbreeze_windbreeze_fogbreeze_mistbreeze_thunderdraft_stormdraft_winddraft_fogdraft_mistdraft_thunderblast_stormblast_windblast_fogblast_mistblast_thundergale_labels():

    # Regression: bare stormgust/windgust/foggust/mistgust/thunderbreeze/stormbreeze/windbreeze/fogbreeze/mistbreeze/thunderdraft/stormdraft/winddraft/fogdraft/mistdraft/thunderblast/stormblast/windblast/fogblast/mistblast/thundergale labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormgust: high") == "high"
    assert parse_severity("windgust: critical") == "critical"
    assert parse_severity("foggust: severe") == "high"
    assert parse_severity("mistgust: medium") == "medium"
    assert parse_severity("thunderbreeze: low") == "low"
    assert parse_severity("stormbreeze: moderate") == "moderate"
    assert parse_severity("windbreeze: high") == "high"
    assert parse_severity("fogbreeze: critical") == "critical"
    assert parse_severity("mistbreeze: severe") == "high"
    assert parse_severity("thunderdraft: medium") == "medium"
    assert parse_severity("stormdraft: low") == "low"
    assert parse_severity("winddraft: moderate") == "moderate"
    assert parse_severity("fogdraft: high") == "high"
    assert parse_severity("mistdraft: critical") == "critical"
    assert parse_severity("thunderblast: severe") == "high"
    assert parse_severity("stormblast: medium") == "medium"
    assert parse_severity("windblast: low") == "low"
    assert parse_severity("fogblast: moderate") == "moderate"
    assert parse_severity("mistblast: high") == "high"
    assert parse_severity("thundergale: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormgust: high") is None
    assert parse_severity("priority thunderbreeze: high") is None
    assert parse_severity("urgency fogbreeze: high") is None
    assert parse_severity("confidence thundergale: high") is None
    assert parse_severity("likelihood fogdraft: high") is None
    assert parse_severity("sensitivity mistgust: high") is None
    assert parse_severity("stormgust: shown") is None
    assert parse_severity("windgust: named") is None
    assert parse_severity("foggust: plain") is None
    assert parse_severity("mistgust: shown") is None
    assert parse_severity("thunderbreeze: named") is None
    assert parse_severity("stormbreeze: plain") is None
    assert parse_severity("windbreeze: shown") is None
    assert parse_severity("fogbreeze: named") is None
    assert parse_severity("mistbreeze: plain") is None
    assert parse_severity("thunderdraft: shown") is None
    assert parse_severity("stormdraft: named") is None
    assert parse_severity("winddraft: plain") is None
    assert parse_severity("fogdraft: shown") is None
    assert parse_severity("mistdraft: named") is None
    assert parse_severity("thunderblast: plain") is None
    assert parse_severity("stormblast: shown") is None
    assert parse_severity("windblast: named") is None
    assert parse_severity("fogblast: plain") is None
    assert parse_severity("mistblast: shown") is None
    assert parse_severity("thundergale: named") is None
    assert parse_severity("stormgust: 9") is None
    assert parse_severity("thunderbreeze: 9") is None
    assert parse_severity("thundergale: 9") is None
    assert parse_severity("stormdeluge: high") == "high"
    assert parse_severity("thundergust: high") == "high"


def test_severity_bare_stormgale_windgale_foggale_mistgale_thunderflurry_stormflurry_windflurry_fogflurry_mistflurry_thundersquall_stormsquall_windsquall_fogsquall_mistsquall_thundertempest_stormtempest_windtempest_fogtempest_misttempest_thunderhurricane_labels():

    # Regression: bare stormgale/windgale/foggale/mistgale/thunderflurry/stormflurry/windflurry/fogflurry/mistflurry/thundersquall/stormsquall/windsquall/fogsquall/mistsquall/thundertempest/stormtempest/windtempest/fogtempest/misttempest/thunderhurricane labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormgale: high") == "high"
    assert parse_severity("windgale: critical") == "critical"
    assert parse_severity("foggale: severe") == "high"
    assert parse_severity("mistgale: medium") == "medium"
    assert parse_severity("thunderflurry: low") == "low"
    assert parse_severity("stormflurry: moderate") == "moderate"
    assert parse_severity("windflurry: high") == "high"
    assert parse_severity("fogflurry: critical") == "critical"
    assert parse_severity("mistflurry: severe") == "high"
    assert parse_severity("thundersquall: medium") == "medium"
    assert parse_severity("stormsquall: low") == "low"
    assert parse_severity("windsquall: moderate") == "moderate"
    assert parse_severity("fogsquall: high") == "high"
    assert parse_severity("mistsquall: critical") == "critical"
    assert parse_severity("thundertempest: severe") == "high"
    assert parse_severity("stormtempest: medium") == "medium"
    assert parse_severity("windtempest: low") == "low"
    assert parse_severity("fogtempest: moderate") == "moderate"
    assert parse_severity("misttempest: high") == "high"
    assert parse_severity("thunderhurricane: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormgale: high") is None
    assert parse_severity("priority thunderflurry: high") is None
    assert parse_severity("urgency windflurry: high") is None
    assert parse_severity("confidence thunderhurricane: high") is None
    assert parse_severity("likelihood fogsquall: high") is None
    assert parse_severity("sensitivity mistgale: high") is None
    assert parse_severity("stormgale: shown") is None
    assert parse_severity("windgale: named") is None
    assert parse_severity("foggale: plain") is None
    assert parse_severity("mistgale: shown") is None
    assert parse_severity("thunderflurry: named") is None
    assert parse_severity("stormflurry: plain") is None
    assert parse_severity("windflurry: shown") is None
    assert parse_severity("fogflurry: named") is None
    assert parse_severity("mistflurry: plain") is None
    assert parse_severity("thundersquall: shown") is None
    assert parse_severity("stormsquall: named") is None
    assert parse_severity("windsquall: plain") is None
    assert parse_severity("fogsquall: shown") is None
    assert parse_severity("mistsquall: named") is None
    assert parse_severity("thundertempest: plain") is None
    assert parse_severity("stormtempest: shown") is None
    assert parse_severity("windtempest: named") is None
    assert parse_severity("fogtempest: plain") is None
    assert parse_severity("misttempest: shown") is None
    assert parse_severity("thunderhurricane: named") is None
    assert parse_severity("stormgale: 9") is None
    assert parse_severity("thunderflurry: 9") is None
    assert parse_severity("thunderhurricane: 9") is None
    assert parse_severity("stormgust: high") == "high"
    assert parse_severity("thundergale: high") == "high"


def test_severity_bare_stormhurricane_windhurricane_foghurricane_misthurricane_thundercyclone_stormcyclone_windcyclone_fogcyclone_mistcyclone_thundertyphoon_stormtyphoon_windtyphoon_fogtyphoon_misttyphoon_thundermonsoon_stormmonsoon_windmonsoon_fogmonsoon_mistmonsoon_thundertornado_labels():

    # Regression: bare stormhurricane/windhurricane/foghurricane/misthurricane/thundercyclone/stormcyclone/windcyclone/fogcyclone/mistcyclone/thundertyphoon/stormtyphoon/windtyphoon/fogtyphoon/misttyphoon/thundermonsoon/stormmonsoon/windmonsoon/fogmonsoon/mistmonsoon/thundertornado labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormhurricane: high") == "high"
    assert parse_severity("windhurricane: critical") == "critical"
    assert parse_severity("foghurricane: severe") == "high"
    assert parse_severity("misthurricane: medium") == "medium"
    assert parse_severity("thundercyclone: low") == "low"
    assert parse_severity("stormcyclone: moderate") == "moderate"
    assert parse_severity("windcyclone: high") == "high"
    assert parse_severity("fogcyclone: critical") == "critical"
    assert parse_severity("mistcyclone: severe") == "high"
    assert parse_severity("thundertyphoon: medium") == "medium"
    assert parse_severity("stormtyphoon: low") == "low"
    assert parse_severity("windtyphoon: moderate") == "moderate"
    assert parse_severity("fogtyphoon: high") == "high"
    assert parse_severity("misttyphoon: critical") == "critical"
    assert parse_severity("thundermonsoon: severe") == "high"
    assert parse_severity("stormmonsoon: medium") == "medium"
    assert parse_severity("windmonsoon: low") == "low"
    assert parse_severity("fogmonsoon: moderate") == "moderate"
    assert parse_severity("mistmonsoon: high") == "high"
    assert parse_severity("thundertornado: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormhurricane: high") is None
    assert parse_severity("priority thundercyclone: high") is None
    assert parse_severity("urgency windcyclone: high") is None
    assert parse_severity("confidence thundertornado: high") is None
    assert parse_severity("likelihood fogtyphoon: high") is None
    assert parse_severity("sensitivity misthurricane: high") is None
    assert parse_severity("stormhurricane: shown") is None
    assert parse_severity("windhurricane: named") is None
    assert parse_severity("foghurricane: plain") is None
    assert parse_severity("misthurricane: shown") is None
    assert parse_severity("thundercyclone: named") is None
    assert parse_severity("stormcyclone: plain") is None
    assert parse_severity("windcyclone: shown") is None
    assert parse_severity("fogcyclone: named") is None
    assert parse_severity("mistcyclone: plain") is None
    assert parse_severity("thundertyphoon: shown") is None
    assert parse_severity("stormtyphoon: named") is None
    assert parse_severity("windtyphoon: plain") is None
    assert parse_severity("fogtyphoon: shown") is None
    assert parse_severity("misttyphoon: named") is None
    assert parse_severity("thundermonsoon: plain") is None
    assert parse_severity("stormmonsoon: shown") is None
    assert parse_severity("windmonsoon: named") is None
    assert parse_severity("fogmonsoon: plain") is None
    assert parse_severity("mistmonsoon: shown") is None
    assert parse_severity("thundertornado: named") is None
    assert parse_severity("stormhurricane: 9") is None
    assert parse_severity("thundercyclone: 9") is None
    assert parse_severity("thundertornado: 9") is None
    assert parse_severity("stormgale: high") == "high"
    assert parse_severity("thunderhurricane: high") == "high"


def test_severity_bare_stormtornado_windtornado_fogtornado_misttornado_thunderwaterspout_stormwaterspout_windwaterspout_fogwaterspout_mistwaterspout_thunderwhirlwind_stormwhirlwind_windwhirlwind_fogwhirlwind_mistwhirlwind_thunderduststorm_stormduststorm_windduststorm_fogduststorm_mistduststorm_thundersandstorm_labels():

    # Regression: bare stormtornado/windtornado/fogtornado/misttornado/thunderwaterspout/stormwaterspout/windwaterspout/fogwaterspout/mistwaterspout/thunderwhirlwind/stormwhirlwind/windwhirlwind/fogwhirlwind/mistwhirlwind/thunderduststorm/stormduststorm/windduststorm/fogduststorm/mistduststorm/thundersandstorm labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormtornado: high") == "high"
    assert parse_severity("windtornado: critical") == "critical"
    assert parse_severity("fogtornado: severe") == "high"
    assert parse_severity("misttornado: medium") == "medium"
    assert parse_severity("thunderwaterspout: low") == "low"
    assert parse_severity("stormwaterspout: moderate") == "moderate"
    assert parse_severity("windwaterspout: high") == "high"
    assert parse_severity("fogwaterspout: critical") == "critical"
    assert parse_severity("mistwaterspout: severe") == "high"
    assert parse_severity("thunderwhirlwind: medium") == "medium"
    assert parse_severity("stormwhirlwind: low") == "low"
    assert parse_severity("windwhirlwind: moderate") == "moderate"
    assert parse_severity("fogwhirlwind: high") == "high"
    assert parse_severity("mistwhirlwind: critical") == "critical"
    assert parse_severity("thunderduststorm: severe") == "high"
    assert parse_severity("stormduststorm: medium") == "medium"
    assert parse_severity("windduststorm: low") == "low"
    assert parse_severity("fogduststorm: moderate") == "moderate"
    assert parse_severity("mistduststorm: high") == "high"
    assert parse_severity("thundersandstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormtornado: high") is None
    assert parse_severity("priority thunderwaterspout: high") is None
    assert parse_severity("urgency stormwaterspout: high") is None
    assert parse_severity("confidence thundersandstorm: high") is None
    assert parse_severity("likelihood fogwhirlwind: high") is None
    assert parse_severity("sensitivity misttornado: high") is None
    assert parse_severity("stormtornado: shown") is None
    assert parse_severity("windtornado: named") is None
    assert parse_severity("fogtornado: plain") is None
    assert parse_severity("misttornado: shown") is None
    assert parse_severity("thunderwaterspout: named") is None
    assert parse_severity("stormwaterspout: plain") is None
    assert parse_severity("windwaterspout: shown") is None
    assert parse_severity("fogwaterspout: named") is None
    assert parse_severity("mistwaterspout: plain") is None
    assert parse_severity("thunderwhirlwind: shown") is None
    assert parse_severity("stormwhirlwind: named") is None
    assert parse_severity("windwhirlwind: plain") is None
    assert parse_severity("fogwhirlwind: shown") is None
    assert parse_severity("mistwhirlwind: named") is None
    assert parse_severity("thunderduststorm: plain") is None
    assert parse_severity("stormduststorm: shown") is None
    assert parse_severity("windduststorm: named") is None
    assert parse_severity("fogduststorm: plain") is None
    assert parse_severity("mistduststorm: shown") is None
    assert parse_severity("thundersandstorm: named") is None
    assert parse_severity("stormtornado: 9") is None
    assert parse_severity("thunderwaterspout: 9") is None
    assert parse_severity("thundersandstorm: 9") is None
    assert parse_severity("stormhurricane: high") == "high"
    assert parse_severity("thundertornado: high") == "high"


def test_severity_bare_stormsandstorm_windsandstorm_fogsandstorm_mistsandstorm_thunderblizzard_stormblizzard_windblizzard_fogblizzard_mistblizzard_thunderhailstorm_stormhailstorm_windhailstorm_foghailstorm_misthailstorm_thundericestorm_stormicestorm_windicestorm_fogicestorm_misticestorm_thundersnowstorm_labels():

    # Regression: bare stormsandstorm/windsandstorm/fogsandstorm/mistsandstorm/thunderblizzard/stormblizzard/windblizzard/fogblizzard/mistblizzard/thunderhailstorm/stormhailstorm/windhailstorm/foghailstorm/misthailstorm/thundericestorm/stormicestorm/windicestorm/fogicestorm/misticestorm/thundersnowstorm labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormsandstorm: high") == "high"
    assert parse_severity("windsandstorm: critical") == "critical"
    assert parse_severity("fogsandstorm: severe") == "high"
    assert parse_severity("mistsandstorm: medium") == "medium"
    assert parse_severity("thunderblizzard: low") == "low"
    assert parse_severity("stormblizzard: moderate") == "moderate"
    assert parse_severity("windblizzard: high") == "high"
    assert parse_severity("fogblizzard: critical") == "critical"
    assert parse_severity("mistblizzard: severe") == "high"
    assert parse_severity("thunderhailstorm: medium") == "medium"
    assert parse_severity("stormhailstorm: low") == "low"
    assert parse_severity("windhailstorm: moderate") == "moderate"
    assert parse_severity("foghailstorm: high") == "high"
    assert parse_severity("misthailstorm: critical") == "critical"
    assert parse_severity("thundericestorm: severe") == "high"
    assert parse_severity("stormicestorm: medium") == "medium"
    assert parse_severity("windicestorm: low") == "low"
    assert parse_severity("fogicestorm: moderate") == "moderate"
    assert parse_severity("misticestorm: high") == "high"
    assert parse_severity("thundersnowstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormsandstorm: high") is None
    assert parse_severity("priority thunderblizzard: high") is None
    assert parse_severity("urgency stormblizzard: high") is None
    assert parse_severity("confidence thundersnowstorm: high") is None
    assert parse_severity("likelihood mistblizzard: high") is None
    assert parse_severity("sensitivity mistsandstorm: high") is None
    assert parse_severity("stormsandstorm: shown") is None
    assert parse_severity("windsandstorm: named") is None
    assert parse_severity("fogsandstorm: plain") is None
    assert parse_severity("mistsandstorm: shown") is None
    assert parse_severity("thunderblizzard: named") is None
    assert parse_severity("stormblizzard: plain") is None
    assert parse_severity("windblizzard: shown") is None
    assert parse_severity("fogblizzard: named") is None
    assert parse_severity("mistblizzard: plain") is None
    assert parse_severity("thunderhailstorm: shown") is None
    assert parse_severity("stormhailstorm: named") is None
    assert parse_severity("windhailstorm: plain") is None
    assert parse_severity("foghailstorm: shown") is None
    assert parse_severity("misthailstorm: named") is None
    assert parse_severity("thundericestorm: plain") is None
    assert parse_severity("stormicestorm: shown") is None
    assert parse_severity("windicestorm: named") is None
    assert parse_severity("fogicestorm: plain") is None
    assert parse_severity("misticestorm: shown") is None
    assert parse_severity("thundersnowstorm: named") is None
    assert parse_severity("stormsandstorm: 9") is None
    assert parse_severity("thunderblizzard: 9") is None
    assert parse_severity("thundersnowstorm: 9") is None
    assert parse_severity("stormtornado: high") == "high"
    assert parse_severity("thundersandstorm: high") == "high"


def test_severity_bare_stormsnowstorm_windsnowstorm_fogsnowstorm_mistsnowstorm_thunderrainstorm_stormrainstorm_windrainstorm_fograinstorm_mistrainstorm_thunderwindstorm_stormwindstorm_windwindstorm_fogwindstorm_mistwindstorm_thunderfirestorm_stormfirestorm_windfirestorm_fogfirestorm_mistfirestorm_thunderashstorm_labels():

    # Regression: bare stormsnowstorm/windsnowstorm/fogsnowstorm/mistsnowstorm/thunderrainstorm/stormrainstorm/windrainstorm/fograinstorm/mistrainstorm/thunderwindstorm/stormwindstorm/windwindstorm/fogwindstorm/mistwindstorm/thunderfirestorm/stormfirestorm/windfirestorm/fogfirestorm/mistfirestorm/thunderashstorm labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormsnowstorm: high") == "high"
    assert parse_severity("windsnowstorm: critical") == "critical"
    assert parse_severity("fogsnowstorm: severe") == "high"
    assert parse_severity("mistsnowstorm: medium") == "medium"
    assert parse_severity("thunderrainstorm: low") == "low"
    assert parse_severity("stormrainstorm: moderate") == "moderate"
    assert parse_severity("windrainstorm: high") == "high"
    assert parse_severity("fograinstorm: critical") == "critical"
    assert parse_severity("mistrainstorm: severe") == "high"
    assert parse_severity("thunderwindstorm: medium") == "medium"
    assert parse_severity("stormwindstorm: low") == "low"
    assert parse_severity("windwindstorm: moderate") == "moderate"
    assert parse_severity("fogwindstorm: high") == "high"
    assert parse_severity("mistwindstorm: critical") == "critical"
    assert parse_severity("thunderfirestorm: severe") == "high"
    assert parse_severity("stormfirestorm: medium") == "medium"
    assert parse_severity("windfirestorm: low") == "low"
    assert parse_severity("fogfirestorm: moderate") == "moderate"
    assert parse_severity("mistfirestorm: high") == "high"
    assert parse_severity("thunderashstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormsnowstorm: high") is None
    assert parse_severity("priority thunderrainstorm: high") is None
    assert parse_severity("urgency stormrainstorm: high") is None
    assert parse_severity("confidence thunderashstorm: high") is None
    assert parse_severity("likelihood mistrainstorm: high") is None
    assert parse_severity("sensitivity mistsnowstorm: high") is None
    assert parse_severity("stormsnowstorm: shown") is None
    assert parse_severity("windsnowstorm: named") is None
    assert parse_severity("fogsnowstorm: plain") is None
    assert parse_severity("mistsnowstorm: shown") is None
    assert parse_severity("thunderrainstorm: named") is None
    assert parse_severity("stormrainstorm: plain") is None
    assert parse_severity("windrainstorm: shown") is None
    assert parse_severity("fograinstorm: named") is None
    assert parse_severity("mistrainstorm: plain") is None
    assert parse_severity("thunderwindstorm: shown") is None
    assert parse_severity("stormwindstorm: named") is None
    assert parse_severity("windwindstorm: plain") is None
    assert parse_severity("fogwindstorm: shown") is None
    assert parse_severity("mistwindstorm: named") is None
    assert parse_severity("thunderfirestorm: plain") is None
    assert parse_severity("stormfirestorm: shown") is None
    assert parse_severity("windfirestorm: named") is None
    assert parse_severity("fogfirestorm: plain") is None
    assert parse_severity("mistfirestorm: shown") is None
    assert parse_severity("thunderashstorm: named") is None
    assert parse_severity("stormsnowstorm: 9") is None
    assert parse_severity("thunderrainstorm: 9") is None
    assert parse_severity("thunderashstorm: 9") is None
    assert parse_severity("stormsandstorm: high") == "high"
    assert parse_severity("thundersnowstorm: high") == "high"


def test_severity_bare_stormashstorm_windashstorm_fogashstorm_mistashstorm_thunderemberstorm_stormemberstorm_windemberstorm_fogemberstorm_mistemberstorm_thundersmokestorm_stormsmokestorm_windsmokestorm_fogsmokestorm_mistsmokestorm_thundercinderstorm_stormcinderstorm_windcinderstorm_fogcinderstorm_mistcinderstorm_thunderlavastorm_labels():

    # Regression: bare stormashstorm/windashstorm/fogashstorm/mistashstorm/thunderemberstorm/stormemberstorm/windemberstorm/fogemberstorm/mistemberstorm/thundersmokestorm/stormsmokestorm/windsmokestorm/fogsmokestorm/mistsmokestorm/thundercinderstorm/stormcinderstorm/windcinderstorm/fogcinderstorm/mistcinderstorm/thunderlavastorm labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormashstorm: high") == "high"
    assert parse_severity("windashstorm: critical") == "critical"
    assert parse_severity("fogashstorm: severe") == "high"
    assert parse_severity("mistashstorm: medium") == "medium"
    assert parse_severity("thunderemberstorm: low") == "low"
    assert parse_severity("stormemberstorm: moderate") == "moderate"
    assert parse_severity("windemberstorm: high") == "high"
    assert parse_severity("fogemberstorm: critical") == "critical"
    assert parse_severity("mistemberstorm: severe") == "high"
    assert parse_severity("thundersmokestorm: medium") == "medium"
    assert parse_severity("stormsmokestorm: low") == "low"
    assert parse_severity("windsmokestorm: moderate") == "moderate"
    assert parse_severity("fogsmokestorm: high") == "high"
    assert parse_severity("mistsmokestorm: critical") == "critical"
    assert parse_severity("thundercinderstorm: severe") == "high"
    assert parse_severity("stormcinderstorm: medium") == "medium"
    assert parse_severity("windcinderstorm: low") == "low"
    assert parse_severity("fogcinderstorm: moderate") == "moderate"
    assert parse_severity("mistcinderstorm: high") == "high"
    assert parse_severity("thunderlavastorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormashstorm: high") is None
    assert parse_severity("priority thunderemberstorm: high") is None
    assert parse_severity("urgency stormemberstorm: high") is None
    assert parse_severity("confidence thunderlavastorm: high") is None
    assert parse_severity("likelihood mistemberstorm: high") is None
    assert parse_severity("sensitivity mistashstorm: high") is None
    assert parse_severity("stormashstorm: shown") is None
    assert parse_severity("windashstorm: named") is None
    assert parse_severity("fogashstorm: plain") is None
    assert parse_severity("mistashstorm: shown") is None
    assert parse_severity("thunderemberstorm: named") is None
    assert parse_severity("stormemberstorm: plain") is None
    assert parse_severity("windemberstorm: shown") is None
    assert parse_severity("fogemberstorm: named") is None
    assert parse_severity("mistemberstorm: plain") is None
    assert parse_severity("thundersmokestorm: shown") is None
    assert parse_severity("stormsmokestorm: named") is None
    assert parse_severity("windsmokestorm: plain") is None
    assert parse_severity("fogsmokestorm: shown") is None
    assert parse_severity("mistsmokestorm: named") is None
    assert parse_severity("thundercinderstorm: plain") is None
    assert parse_severity("stormcinderstorm: shown") is None
    assert parse_severity("windcinderstorm: named") is None
    assert parse_severity("fogcinderstorm: plain") is None
    assert parse_severity("mistcinderstorm: shown") is None
    assert parse_severity("thunderlavastorm: named") is None
    assert parse_severity("stormashstorm: 9") is None
    assert parse_severity("thunderemberstorm: 9") is None
    assert parse_severity("thunderlavastorm: 9") is None
    assert parse_severity("stormsnowstorm: high") == "high"
    assert parse_severity("thunderashstorm: high") == "high"


def test_severity_bare_stormlavastorm_windlavastorm_foglavastorm_mistlavastorm_thundermagmastorm_stormmagmastorm_windmagmastorm_fogmagmastorm_mistmagmastorm_thunderflamestorm_stormflamestorm_windflamestorm_fogflamestorm_mistflamestorm_thunderblazestorm_stormblazestorm_windblazestorm_fogblazestorm_mistblazestorm_thunderinfernostorm_labels():

    # Regression: bare stormlavastorm/windlavastorm/foglavastorm/mistlavastorm/thundermagmastorm/stormmagmastorm/windmagmastorm/fogmagmastorm/mistmagmastorm/thunderflamestorm/stormflamestorm/windflamestorm/fogflamestorm/mistflamestorm/thunderblazestorm/stormblazestorm/windblazestorm/fogblazestorm/mistblazestorm/thunderinfernostorm labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormlavastorm: high") == "high"
    assert parse_severity("windlavastorm: critical") == "critical"
    assert parse_severity("foglavastorm: severe") == "high"
    assert parse_severity("mistlavastorm: medium") == "medium"
    assert parse_severity("thundermagmastorm: low") == "low"
    assert parse_severity("stormmagmastorm: moderate") == "moderate"
    assert parse_severity("windmagmastorm: high") == "high"
    assert parse_severity("fogmagmastorm: critical") == "critical"
    assert parse_severity("mistmagmastorm: severe") == "high"
    assert parse_severity("thunderflamestorm: medium") == "medium"
    assert parse_severity("stormflamestorm: low") == "low"
    assert parse_severity("windflamestorm: moderate") == "moderate"
    assert parse_severity("fogflamestorm: high") == "high"
    assert parse_severity("mistflamestorm: critical") == "critical"
    assert parse_severity("thunderblazestorm: severe") == "high"
    assert parse_severity("stormblazestorm: medium") == "medium"
    assert parse_severity("windblazestorm: low") == "low"
    assert parse_severity("fogblazestorm: moderate") == "moderate"
    assert parse_severity("mistblazestorm: high") == "high"
    assert parse_severity("thunderinfernostorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormlavastorm: high") is None
    assert parse_severity("priority thundermagmastorm: high") is None
    assert parse_severity("urgency stormmagmastorm: high") is None
    assert parse_severity("confidence thunderinfernostorm: high") is None
    assert parse_severity("likelihood mistmagmastorm: high") is None
    assert parse_severity("sensitivity mistlavastorm: high") is None
    assert parse_severity("stormlavastorm: shown") is None
    assert parse_severity("windlavastorm: named") is None
    assert parse_severity("foglavastorm: plain") is None
    assert parse_severity("mistlavastorm: shown") is None
    assert parse_severity("thundermagmastorm: named") is None
    assert parse_severity("stormmagmastorm: plain") is None
    assert parse_severity("windmagmastorm: shown") is None
    assert parse_severity("fogmagmastorm: named") is None
    assert parse_severity("mistmagmastorm: plain") is None
    assert parse_severity("thunderflamestorm: shown") is None
    assert parse_severity("stormflamestorm: named") is None
    assert parse_severity("windflamestorm: plain") is None
    assert parse_severity("fogflamestorm: shown") is None
    assert parse_severity("mistflamestorm: named") is None
    assert parse_severity("thunderblazestorm: plain") is None
    assert parse_severity("stormblazestorm: shown") is None
    assert parse_severity("windblazestorm: named") is None
    assert parse_severity("fogblazestorm: plain") is None
    assert parse_severity("mistblazestorm: shown") is None
    assert parse_severity("thunderinfernostorm: named") is None
    assert parse_severity("stormlavastorm: 9") is None
    assert parse_severity("thundermagmastorm: 9") is None
    assert parse_severity("thunderinfernostorm: 9") is None
    assert parse_severity("stormashstorm: high") == "high"
    assert parse_severity("thunderlavastorm: high") == "high"


def test_severity_bare_storminfernostorm_windinfernostorm_foginfernostorm_mistinfernostorm_thunderscorchstorm_stormscorchstorm_windscorchstorm_fogscorchstorm_mistscorchstorm_thundersearstorm_stormsearstorm_windsearstorm_fogsearstorm_mistsearstorm_thunderburnstorm_stormburnstorm_windburnstorm_fogburnstorm_mistburnstorm_thunderheatstorm_labels():

    # Regression: bare storminfernostorm/windinfernostorm/foginfernostorm/mistinfernostorm/thunderscorchstorm/stormscorchstorm/windscorchstorm/fogscorchstorm/mistscorchstorm/thundersearstorm/stormsearstorm/windsearstorm/fogsearstorm/mistsearstorm/thunderburnstorm/stormburnstorm/windburnstorm/fogburnstorm/mistburnstorm/thunderheatstorm labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("storminfernostorm: high") == "high"
    assert parse_severity("windinfernostorm: critical") == "critical"
    assert parse_severity("foginfernostorm: severe") == "high"
    assert parse_severity("mistinfernostorm: medium") == "medium"
    assert parse_severity("thunderscorchstorm: low") == "low"
    assert parse_severity("stormscorchstorm: moderate") == "moderate"
    assert parse_severity("windscorchstorm: high") == "high"
    assert parse_severity("fogscorchstorm: critical") == "critical"
    assert parse_severity("mistscorchstorm: severe") == "high"
    assert parse_severity("thundersearstorm: medium") == "medium"
    assert parse_severity("stormsearstorm: low") == "low"
    assert parse_severity("windsearstorm: moderate") == "moderate"
    assert parse_severity("fogsearstorm: high") == "high"
    assert parse_severity("mistsearstorm: critical") == "critical"
    assert parse_severity("thunderburnstorm: severe") == "high"
    assert parse_severity("stormburnstorm: medium") == "medium"
    assert parse_severity("windburnstorm: low") == "low"
    assert parse_severity("fogburnstorm: moderate") == "moderate"
    assert parse_severity("mistburnstorm: high") == "high"
    assert parse_severity("thunderheatstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity storminfernostorm: high") is None
    assert parse_severity("priority thunderscorchstorm: high") is None
    assert parse_severity("urgency stormscorchstorm: high") is None
    assert parse_severity("confidence thunderheatstorm: high") is None
    assert parse_severity("likelihood mistscorchstorm: high") is None
    assert parse_severity("sensitivity mistinfernostorm: high") is None
    assert parse_severity("storminfernostorm: shown") is None
    assert parse_severity("windinfernostorm: named") is None
    assert parse_severity("foginfernostorm: plain") is None
    assert parse_severity("mistinfernostorm: shown") is None
    assert parse_severity("thunderscorchstorm: named") is None
    assert parse_severity("stormscorchstorm: plain") is None
    assert parse_severity("windscorchstorm: shown") is None
    assert parse_severity("fogscorchstorm: named") is None
    assert parse_severity("mistscorchstorm: plain") is None
    assert parse_severity("thundersearstorm: shown") is None
    assert parse_severity("stormsearstorm: named") is None
    assert parse_severity("windsearstorm: plain") is None
    assert parse_severity("fogsearstorm: shown") is None
    assert parse_severity("mistsearstorm: named") is None
    assert parse_severity("thunderburnstorm: plain") is None
    assert parse_severity("stormburnstorm: shown") is None
    assert parse_severity("windburnstorm: named") is None
    assert parse_severity("fogburnstorm: plain") is None
    assert parse_severity("mistburnstorm: shown") is None
    assert parse_severity("thunderheatstorm: named") is None
    assert parse_severity("storminfernostorm: 9") is None
    assert parse_severity("thunderscorchstorm: 9") is None
    assert parse_severity("thunderheatstorm: 9") is None
    assert parse_severity("stormlavastorm: high") == "high"
    assert parse_severity("thunderinfernostorm: high") == "high"


def test_severity_bare_stormheatstorm_windheatstorm_fogheatstorm_mistheatstorm_thunderwarmstorm_stormwarmstorm_windwarmstorm_fogwarmstorm_mistwarmstorm_thunderhotstorm_stormhotstorm_windhotstorm_foghotstorm_misthotstorm_thundercoolstorm_stormcoolstorm_windcoolstorm_fogcoolstorm_mistcoolstorm_thundercoldstorm_labels():
    # Regression: bare stormheatstorm/windheatstorm/fogheatstorm/mistheatstorm/thunderwarmstorm/stormwarmstorm/windwarmstorm/fogwarmstorm/mistwarmstorm/thunderhotstorm/stormhotstorm/windhotstorm/foghotstorm/misthotstorm/thundercoolstorm/stormcoolstorm/windcoolstorm/fogcoolstorm/mistcoolstorm/thundercoldstorm labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormheatstorm: high") == "high"
    assert parse_severity("windheatstorm: critical") == "critical"
    assert parse_severity("fogheatstorm: severe") == "high"
    assert parse_severity("mistheatstorm: medium") == "medium"
    assert parse_severity("thunderwarmstorm: low") == "low"
    assert parse_severity("stormwarmstorm: moderate") == "moderate"
    assert parse_severity("windwarmstorm: high") == "high"
    assert parse_severity("fogwarmstorm: critical") == "critical"
    assert parse_severity("mistwarmstorm: severe") == "high"
    assert parse_severity("thunderhotstorm: medium") == "medium"
    assert parse_severity("stormhotstorm: low") == "low"
    assert parse_severity("windhotstorm: moderate") == "moderate"
    assert parse_severity("foghotstorm: high") == "high"
    assert parse_severity("misthotstorm: critical") == "critical"
    assert parse_severity("thundercoolstorm: severe") == "high"
    assert parse_severity("stormcoolstorm: medium") == "medium"
    assert parse_severity("windcoolstorm: low") == "low"
    assert parse_severity("fogcoolstorm: moderate") == "moderate"
    assert parse_severity("mistcoolstorm: high") == "high"
    assert parse_severity("thundercoldstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormheatstorm: high") is None
    assert parse_severity("priority thunderwarmstorm: high") is None
    assert parse_severity("urgency stormwarmstorm: high") is None
    assert parse_severity("confidence thundercoldstorm: high") is None
    assert parse_severity("likelihood mistwarmstorm: high") is None
    assert parse_severity("sensitivity mistheatstorm: high") is None
    assert parse_severity("stormheatstorm: shown") is None
    assert parse_severity("windheatstorm: named") is None
    assert parse_severity("fogheatstorm: plain") is None
    assert parse_severity("mistheatstorm: shown") is None
    assert parse_severity("thunderwarmstorm: named") is None
    assert parse_severity("stormwarmstorm: plain") is None
    assert parse_severity("windwarmstorm: shown") is None
    assert parse_severity("fogwarmstorm: named") is None
    assert parse_severity("mistwarmstorm: plain") is None
    assert parse_severity("thunderhotstorm: shown") is None
    assert parse_severity("stormhotstorm: named") is None
    assert parse_severity("windhotstorm: plain") is None
    assert parse_severity("foghotstorm: shown") is None
    assert parse_severity("misthotstorm: named") is None
    assert parse_severity("thundercoolstorm: plain") is None
    assert parse_severity("stormcoolstorm: shown") is None
    assert parse_severity("windcoolstorm: named") is None
    assert parse_severity("fogcoolstorm: plain") is None
    assert parse_severity("mistcoolstorm: shown") is None
    assert parse_severity("thundercoldstorm: named") is None
    assert parse_severity("stormheatstorm: 9") is None
    assert parse_severity("thunderwarmstorm: 9") is None
    assert parse_severity("thundercoldstorm: 9") is None
    assert parse_severity("storminfernostorm: high") == "high"
    assert parse_severity("thunderheatstorm: high") == "high"


def test_severity_bare_stormcoldstorm_windcoldstorm_fogcoldstorm_mistcoldstorm_thunderfreezestorm_stormfreezestorm_windfreezestorm_fogfreezestorm_mistfreezestorm_thunderfroststorm_stormfroststorm_windfroststorm_fogfroststorm_mistfroststorm_thunderchillstorm_stormchillstorm_windchillstorm_fogchillstorm_mistchillstorm_thundericystorm_labels():
    # Regression: bare stormcoldstorm/windcoldstorm/fogcoldstorm/mistcoldstorm/thunderfreezestorm/stormfreezestorm/windfreezestorm/fogfreezestorm/mistfreezestorm/thunderfroststorm/stormfroststorm/windfroststorm/fogfroststorm/mistfroststorm/thunderchillstorm/stormchillstorm/windchillstorm/fogchillstorm/mistchillstorm/thundericystorm labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormcoldstorm: high") == "high"
    assert parse_severity("windcoldstorm: critical") == "critical"
    assert parse_severity("fogcoldstorm: severe") == "high"
    assert parse_severity("mistcoldstorm: medium") == "medium"
    assert parse_severity("thunderfreezestorm: low") == "low"
    assert parse_severity("stormfreezestorm: moderate") == "moderate"
    assert parse_severity("windfreezestorm: high") == "high"
    assert parse_severity("fogfreezestorm: critical") == "critical"
    assert parse_severity("mistfreezestorm: severe") == "high"
    assert parse_severity("thunderfroststorm: medium") == "medium"
    assert parse_severity("stormfroststorm: low") == "low"
    assert parse_severity("windfroststorm: moderate") == "moderate"
    assert parse_severity("fogfroststorm: high") == "high"
    assert parse_severity("mistfroststorm: critical") == "critical"
    assert parse_severity("thunderchillstorm: severe") == "high"
    assert parse_severity("stormchillstorm: medium") == "medium"
    assert parse_severity("windchillstorm: low") == "low"
    assert parse_severity("fogchillstorm: moderate") == "moderate"
    assert parse_severity("mistchillstorm: high") == "high"
    assert parse_severity("thundericystorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormcoldstorm: high") is None
    assert parse_severity("priority thunderfreezestorm: high") is None
    assert parse_severity("urgency stormfreezestorm: high") is None
    assert parse_severity("confidence thundericystorm: high") is None
    assert parse_severity("likelihood mistfreezestorm: high") is None
    assert parse_severity("sensitivity mistcoldstorm: high") is None
    assert parse_severity("stormcoldstorm: shown") is None
    assert parse_severity("windcoldstorm: named") is None
    assert parse_severity("fogcoldstorm: plain") is None
    assert parse_severity("mistcoldstorm: shown") is None
    assert parse_severity("thunderfreezestorm: named") is None
    assert parse_severity("stormfreezestorm: plain") is None
    assert parse_severity("windfreezestorm: shown") is None
    assert parse_severity("fogfreezestorm: named") is None
    assert parse_severity("mistfreezestorm: plain") is None
    assert parse_severity("thunderfroststorm: shown") is None
    assert parse_severity("stormfroststorm: named") is None
    assert parse_severity("windfroststorm: plain") is None
    assert parse_severity("fogfroststorm: shown") is None
    assert parse_severity("mistfroststorm: named") is None
    assert parse_severity("thunderchillstorm: plain") is None
    assert parse_severity("stormchillstorm: shown") is None
    assert parse_severity("windchillstorm: named") is None
    assert parse_severity("fogchillstorm: plain") is None
    assert parse_severity("mistchillstorm: shown") is None
    assert parse_severity("thundericystorm: named") is None
    assert parse_severity("stormcoldstorm: 9") is None
    assert parse_severity("thunderfreezestorm: 9") is None
    assert parse_severity("thundericystorm: 9") is None
    assert parse_severity("stormheatstorm: high") == "high"
    assert parse_severity("thundercoldstorm: high") == "high"


def test_severity_bare_stormicystorm_windicystorm_fogicystorm_misticystorm_thunderglacialstorm_stormglacialstorm_windglacialstorm_fogglacialstorm_mistglacialstorm_thunderarcticstorm_stormarcticstorm_windarcticstorm_fogarcticstorm_mistarcticstorm_thunderpolarstorm_stormpolarstorm_windpolarstorm_fogpolarstorm_mistpolarstorm_thunderfrigidstorm_labels():
    # Regression: bare stormicystorm/windicystorm/fogicystorm/misticystorm/thunderglacialstorm/stormglacialstorm/windglacialstorm/fogglacialstorm/mistglacialstorm/thunderarcticstorm/stormarcticstorm/windarcticstorm/fogarcticstorm/mistarcticstorm/thunderpolarstorm/stormpolarstorm/windpolarstorm/fogpolarstorm/mistpolarstorm/thunderfrigidstorm labels recorded no
    # severity; they name ice or frozen ground of the whole, the
    # extent of the property, as fragment already does.
    assert parse_severity("stormicystorm: high") == "high"
    assert parse_severity("windicystorm: critical") == "critical"
    assert parse_severity("fogicystorm: severe") == "high"
    assert parse_severity("misticystorm: medium") == "medium"
    assert parse_severity("thunderglacialstorm: low") == "low"
    assert parse_severity("stormglacialstorm: moderate") == "moderate"
    assert parse_severity("windglacialstorm: high") == "high"
    assert parse_severity("fogglacialstorm: critical") == "critical"
    assert parse_severity("mistglacialstorm: severe") == "high"
    assert parse_severity("thunderarcticstorm: medium") == "medium"
    assert parse_severity("stormarcticstorm: low") == "low"
    assert parse_severity("windarcticstorm: moderate") == "moderate"
    assert parse_severity("fogarcticstorm: high") == "high"
    assert parse_severity("mistarcticstorm: critical") == "critical"
    assert parse_severity("thunderpolarstorm: severe") == "high"
    assert parse_severity("stormpolarstorm: medium") == "medium"
    assert parse_severity("windpolarstorm: low") == "low"
    assert parse_severity("fogpolarstorm: moderate") == "moderate"
    assert parse_severity("mistpolarstorm: high") == "high"
    assert parse_severity("thunderfrigidstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormicystorm: high") is None
    assert parse_severity("priority thunderglacialstorm: high") is None
    assert parse_severity("urgency stormglacialstorm: high") is None
    assert parse_severity("confidence thunderfrigidstorm: high") is None
    assert parse_severity("likelihood mistglacialstorm: high") is None
    assert parse_severity("sensitivity misticystorm: high") is None
    assert parse_severity("stormicystorm: shown") is None
    assert parse_severity("windicystorm: named") is None
    assert parse_severity("fogicystorm: plain") is None
    assert parse_severity("misticystorm: shown") is None
    assert parse_severity("thunderglacialstorm: named") is None
    assert parse_severity("stormglacialstorm: plain") is None
    assert parse_severity("windglacialstorm: shown") is None
    assert parse_severity("fogglacialstorm: named") is None
    assert parse_severity("mistglacialstorm: plain") is None
    assert parse_severity("thunderarcticstorm: shown") is None
    assert parse_severity("stormarcticstorm: named") is None
    assert parse_severity("windarcticstorm: plain") is None
    assert parse_severity("fogarcticstorm: shown") is None
    assert parse_severity("mistarcticstorm: named") is None
    assert parse_severity("thunderpolarstorm: plain") is None
    assert parse_severity("stormpolarstorm: shown") is None
    assert parse_severity("windpolarstorm: named") is None
    assert parse_severity("fogpolarstorm: plain") is None
    assert parse_severity("mistpolarstorm: shown") is None
    assert parse_severity("thunderfrigidstorm: named") is None
    assert parse_severity("stormicystorm: 9") is None
    assert parse_severity("thunderglacialstorm: 9") is None
    assert parse_severity("thunderfrigidstorm: 9") is None
    assert parse_severity("thundericystorm: high") == "high"
    assert parse_severity("stormcoldstorm: high") == "high"


def test_severity_bare_stormfrigidstorm_windfrigidstorm_fogfrigidstorm_mistfrigidstorm_thunderwinterstorm_stormwinterstorm_windwinterstorm_fogwinterstorm_mistwinterstorm_thundersummerstorm_stormsummerstorm_windsummerstorm_fogsummerstorm_mistsummerstorm_thunderautumnstorm_stormautumnstorm_windautumnstorm_fogautumnstorm_mistautumnstorm_thunderspringstorm_labels():
    # Regression: bare stormfrigidstorm/windfrigidstorm/fogfrigidstorm/mistfrigidstorm/thunderwinterstorm/stormwinterstorm/windwinterstorm/fogwinterstorm/mistwinterstorm/thundersummerstorm/stormsummerstorm/windsummerstorm/fogsummerstorm/mistsummerstorm/thunderautumnstorm/stormautumnstorm/windautumnstorm/fogautumnstorm/mistautumnstorm/thunderspringstorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("stormfrigidstorm: high") == "high"
    assert parse_severity("windfrigidstorm: critical") == "critical"
    assert parse_severity("fogfrigidstorm: severe") == "high"
    assert parse_severity("mistfrigidstorm: medium") == "medium"
    assert parse_severity("thunderwinterstorm: low") == "low"
    assert parse_severity("stormwinterstorm: moderate") == "moderate"
    assert parse_severity("windwinterstorm: high") == "high"
    assert parse_severity("fogwinterstorm: critical") == "critical"
    assert parse_severity("mistwinterstorm: severe") == "high"
    assert parse_severity("thundersummerstorm: medium") == "medium"
    assert parse_severity("stormsummerstorm: low") == "low"
    assert parse_severity("windsummerstorm: moderate") == "moderate"
    assert parse_severity("fogsummerstorm: high") == "high"
    assert parse_severity("mistsummerstorm: critical") == "critical"
    assert parse_severity("thunderautumnstorm: severe") == "high"
    assert parse_severity("stormautumnstorm: medium") == "medium"
    assert parse_severity("windautumnstorm: low") == "low"
    assert parse_severity("fogautumnstorm: moderate") == "moderate"
    assert parse_severity("mistautumnstorm: high") == "high"
    assert parse_severity("thunderspringstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormfrigidstorm: high") is None
    assert parse_severity("priority thunderwinterstorm: high") is None
    assert parse_severity("urgency stormwinterstorm: high") is None
    assert parse_severity("confidence thunderspringstorm: high") is None
    assert parse_severity("likelihood stormsummerstorm: high") is None
    assert parse_severity("sensitivity mistfrigidstorm: high") is None
    assert parse_severity("stormfrigidstorm: shown") is None
    assert parse_severity("windfrigidstorm: named") is None
    assert parse_severity("fogfrigidstorm: plain") is None
    assert parse_severity("mistfrigidstorm: shown") is None
    assert parse_severity("thunderwinterstorm: named") is None
    assert parse_severity("stormwinterstorm: plain") is None
    assert parse_severity("windwinterstorm: shown") is None
    assert parse_severity("fogwinterstorm: named") is None
    assert parse_severity("mistwinterstorm: plain") is None
    assert parse_severity("thundersummerstorm: shown") is None
    assert parse_severity("stormsummerstorm: named") is None
    assert parse_severity("windsummerstorm: plain") is None
    assert parse_severity("fogsummerstorm: shown") is None
    assert parse_severity("mistsummerstorm: named") is None
    assert parse_severity("thunderautumnstorm: plain") is None
    assert parse_severity("stormautumnstorm: shown") is None
    assert parse_severity("windautumnstorm: named") is None
    assert parse_severity("fogautumnstorm: plain") is None
    assert parse_severity("mistautumnstorm: shown") is None
    assert parse_severity("thunderspringstorm: named") is None
    assert parse_severity("stormfrigidstorm: 9") is None
    assert parse_severity("thunderwinterstorm: 9") is None
    assert parse_severity("thunderspringstorm: 9") is None
    assert parse_severity("thunderfrigidstorm: high") == "high"
    assert parse_severity("stormicystorm: high") == "high"


def test_severity_bare_stormspringstorm_windspringstorm_fogspringstorm_mistspringstorm_thunderfallstorm_stormfallstorm_windfallstorm_fogfallstorm_mistfallstorm_thundermonsoonstorm_stormmonsoonstorm_windmonsoonstorm_fogmonsoonstorm_mistmonsoonstorm_thundercyclonestorm_stormcyclonestorm_windcyclonestorm_fogcyclonestorm_mistcyclonestorm_thundertyphoonstorm_labels():
    # Regression: bare stormspringstorm/windspringstorm/fogspringstorm/mistspringstorm/thunderfallstorm/stormfallstorm/windfallstorm/fogfallstorm/mistfallstorm/thundermonsoonstorm/stormmonsoonstorm/windmonsoonstorm/fogmonsoonstorm/mistmonsoonstorm/thundercyclonestorm/stormcyclonestorm/windcyclonestorm/fogcyclonestorm/mistcyclonestorm/thundertyphoonstorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("stormspringstorm: high") == "high"
    assert parse_severity("windspringstorm: critical") == "critical"
    assert parse_severity("fogspringstorm: severe") == "high"
    assert parse_severity("mistspringstorm: medium") == "medium"
    assert parse_severity("thunderfallstorm: low") == "low"
    assert parse_severity("stormfallstorm: moderate") == "moderate"
    assert parse_severity("windfallstorm: high") == "high"
    assert parse_severity("fogfallstorm: critical") == "critical"
    assert parse_severity("mistfallstorm: severe") == "high"
    assert parse_severity("thundermonsoonstorm: medium") == "medium"
    assert parse_severity("stormmonsoonstorm: low") == "low"
    assert parse_severity("windmonsoonstorm: moderate") == "moderate"
    assert parse_severity("fogmonsoonstorm: high") == "high"
    assert parse_severity("mistmonsoonstorm: critical") == "critical"
    assert parse_severity("thundercyclonestorm: severe") == "high"
    assert parse_severity("stormcyclonestorm: medium") == "medium"
    assert parse_severity("windcyclonestorm: low") == "low"
    assert parse_severity("fogcyclonestorm: moderate") == "moderate"
    assert parse_severity("mistcyclonestorm: high") == "high"
    assert parse_severity("thundertyphoonstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormspringstorm: high") is None
    assert parse_severity("priority thunderfallstorm: high") is None
    assert parse_severity("urgency stormfallstorm: high") is None
    assert parse_severity("confidence thundertyphoonstorm: high") is None
    assert parse_severity("likelihood stormmonsoonstorm: high") is None
    assert parse_severity("sensitivity mistspringstorm: high") is None
    assert parse_severity("stormspringstorm: shown") is None
    assert parse_severity("windspringstorm: named") is None
    assert parse_severity("fogspringstorm: plain") is None
    assert parse_severity("mistspringstorm: shown") is None
    assert parse_severity("thunderfallstorm: named") is None
    assert parse_severity("stormfallstorm: plain") is None
    assert parse_severity("windfallstorm: shown") is None
    assert parse_severity("fogfallstorm: named") is None
    assert parse_severity("mistfallstorm: plain") is None
    assert parse_severity("thundermonsoonstorm: shown") is None
    assert parse_severity("stormmonsoonstorm: named") is None
    assert parse_severity("windmonsoonstorm: plain") is None
    assert parse_severity("fogmonsoonstorm: shown") is None
    assert parse_severity("mistmonsoonstorm: named") is None
    assert parse_severity("thundercyclonestorm: plain") is None
    assert parse_severity("stormcyclonestorm: shown") is None
    assert parse_severity("windcyclonestorm: named") is None
    assert parse_severity("fogcyclonestorm: plain") is None
    assert parse_severity("mistcyclonestorm: shown") is None
    assert parse_severity("thundertyphoonstorm: named") is None
    assert parse_severity("stormspringstorm: 9") is None
    assert parse_severity("thunderfallstorm: 9") is None
    assert parse_severity("thundertyphoonstorm: 9") is None
    assert parse_severity("thunderfrigidstorm: high") == "high"
    assert parse_severity("stormicystorm: high") == "high"

def test_severity_bare_stormtyphoonstorm_windtyphoonstorm_fogtyphoonstorm_misttyphoonstorm_thunderhurricanestorm_stormhurricanestorm_windhurricanestorm_foghurricanestorm_misthurricanestorm_thundertornadostorm_stormtornadostorm_windtornadostorm_fogtornadostorm_misttornadostorm_thunderblizzardstorm_stormblizzardstorm_windblizzardstorm_fogblizzardstorm_mistblizzardstorm_thunderavalanchestorm_labels():
    # Regression: bare stormtyphoonstorm/windtyphoonstorm/fogtyphoonstorm/misttyphoonstorm/thunderhurricanestorm/stormhurricanestorm/windhurricanestorm/foghurricanestorm/misthurricanestorm/thundertornadostorm/stormtornadostorm/windtornadostorm/fogtornadostorm/misttornadostorm/thunderblizzardstorm/stormblizzardstorm/windblizzardstorm/fogblizzardstorm/mistblizzardstorm/thunderavalanchestorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("stormtyphoonstorm: high") == "high"
    assert parse_severity("windtyphoonstorm: critical") == "critical"
    assert parse_severity("fogtyphoonstorm: severe") == "high"
    assert parse_severity("misttyphoonstorm: medium") == "medium"
    assert parse_severity("thunderhurricanestorm: low") == "low"
    assert parse_severity("stormhurricanestorm: moderate") == "moderate"
    assert parse_severity("windhurricanestorm: high") == "high"
    assert parse_severity("foghurricanestorm: critical") == "critical"
    assert parse_severity("misthurricanestorm: severe") == "high"
    assert parse_severity("thundertornadostorm: medium") == "medium"
    assert parse_severity("stormtornadostorm: low") == "low"
    assert parse_severity("windtornadostorm: moderate") == "moderate"
    assert parse_severity("fogtornadostorm: high") == "high"
    assert parse_severity("misttornadostorm: critical") == "critical"
    assert parse_severity("thunderblizzardstorm: severe") == "high"
    assert parse_severity("stormblizzardstorm: medium") == "medium"
    assert parse_severity("windblizzardstorm: low") == "low"
    assert parse_severity("fogblizzardstorm: moderate") == "moderate"
    assert parse_severity("mistblizzardstorm: high") == "high"
    assert parse_severity("thunderavalanchestorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormtyphoonstorm: high") is None
    assert parse_severity("priority thunderhurricanestorm: high") is None
    assert parse_severity("urgency stormhurricanestorm: high") is None
    assert parse_severity("confidence thunderavalanchestorm: high") is None
    assert parse_severity("likelihood stormtornadostorm: high") is None
    assert parse_severity("sensitivity misttyphoonstorm: high") is None
    assert parse_severity("stormtyphoonstorm: shown") is None
    assert parse_severity("windtyphoonstorm: named") is None
    assert parse_severity("fogtyphoonstorm: plain") is None
    assert parse_severity("misttyphoonstorm: shown") is None
    assert parse_severity("thunderhurricanestorm: named") is None
    assert parse_severity("stormhurricanestorm: plain") is None
    assert parse_severity("windhurricanestorm: shown") is None
    assert parse_severity("foghurricanestorm: named") is None
    assert parse_severity("misthurricanestorm: plain") is None
    assert parse_severity("thundertornadostorm: shown") is None
    assert parse_severity("stormtornadostorm: named") is None
    assert parse_severity("windtornadostorm: plain") is None
    assert parse_severity("fogtornadostorm: shown") is None
    assert parse_severity("misttornadostorm: named") is None
    assert parse_severity("thunderblizzardstorm: plain") is None
    assert parse_severity("stormblizzardstorm: shown") is None
    assert parse_severity("windblizzardstorm: named") is None
    assert parse_severity("fogblizzardstorm: plain") is None
    assert parse_severity("mistblizzardstorm: shown") is None
    assert parse_severity("thunderavalanchestorm: named") is None
    assert parse_severity("stormtyphoonstorm: 9") is None
    assert parse_severity("thunderhurricanestorm: 9") is None
    assert parse_severity("thunderavalanchestorm: 9") is None
    assert parse_severity("thunderfrigidstorm: high") == "high"
    assert parse_severity("stormicystorm: high") == "high"

def test_severity_bare_stormavalanchestorm_windavalanchestorm_fogavalanchestorm_mistavalanchestorm_thunderlandslidestorm_stormlandslidestorm_windlandslidestorm_foglandslidestorm_mistlandslidestorm_thundermudslidestorm_stormmudslidestorm_windmudslidestorm_fogmudslidestorm_mistmudslidestorm_thunderrockslidestorm_stormrockslidestorm_windrockslidestorm_fogrockslidestorm_mistrockslidestorm_thundertsunamistorm_labels():
    # Regression: bare stormavalanchestorm/windavalanchestorm/fogavalanchestorm/mistavalanchestorm/thunderlandslidestorm/stormlandslidestorm/windlandslidestorm/foglandslidestorm/mistlandslidestorm/thundermudslidestorm/stormmudslidestorm/windmudslidestorm/fogmudslidestorm/mistmudslidestorm/thunderrockslidestorm/stormrockslidestorm/windrockslidestorm/fogrockslidestorm/mistrockslidestorm/thundertsunamistorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("stormavalanchestorm: high") == "high"
    assert parse_severity("windavalanchestorm: critical") == "critical"
    assert parse_severity("fogavalanchestorm: severe") == "high"
    assert parse_severity("mistavalanchestorm: medium") == "medium"
    assert parse_severity("thunderlandslidestorm: low") == "low"
    assert parse_severity("stormlandslidestorm: moderate") == "moderate"
    assert parse_severity("windlandslidestorm: high") == "high"
    assert parse_severity("foglandslidestorm: critical") == "critical"
    assert parse_severity("mistlandslidestorm: severe") == "high"
    assert parse_severity("thundermudslidestorm: medium") == "medium"
    assert parse_severity("stormmudslidestorm: low") == "low"
    assert parse_severity("windmudslidestorm: moderate") == "moderate"
    assert parse_severity("fogmudslidestorm: high") == "high"
    assert parse_severity("mistmudslidestorm: critical") == "critical"
    assert parse_severity("thunderrockslidestorm: severe") == "high"
    assert parse_severity("stormrockslidestorm: medium") == "medium"
    assert parse_severity("windrockslidestorm: low") == "low"
    assert parse_severity("fogrockslidestorm: moderate") == "moderate"
    assert parse_severity("mistrockslidestorm: high") == "high"
    assert parse_severity("thundertsunamistorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity stormavalanchestorm: high") is None
    assert parse_severity("priority thunderlandslidestorm: high") is None
    assert parse_severity("urgency stormlandslidestorm: high") is None
    assert parse_severity("confidence thundertsunamistorm: high") is None
    assert parse_severity("likelihood thundermudslidestorm: high") is None
    assert parse_severity("sensitivity mistavalanchestorm: high") is None
    assert parse_severity("stormavalanchestorm: shown") is None
    assert parse_severity("windavalanchestorm: named") is None
    assert parse_severity("fogavalanchestorm: plain") is None
    assert parse_severity("mistavalanchestorm: shown") is None
    assert parse_severity("thunderlandslidestorm: named") is None
    assert parse_severity("stormlandslidestorm: plain") is None
    assert parse_severity("windlandslidestorm: shown") is None
    assert parse_severity("foglandslidestorm: named") is None
    assert parse_severity("mistlandslidestorm: plain") is None
    assert parse_severity("thundermudslidestorm: shown") is None
    assert parse_severity("stormmudslidestorm: named") is None
    assert parse_severity("windmudslidestorm: plain") is None
    assert parse_severity("fogmudslidestorm: shown") is None
    assert parse_severity("mistmudslidestorm: named") is None
    assert parse_severity("thunderrockslidestorm: plain") is None
    assert parse_severity("stormrockslidestorm: shown") is None
    assert parse_severity("windrockslidestorm: named") is None
    assert parse_severity("fogrockslidestorm: plain") is None
    assert parse_severity("mistrockslidestorm: shown") is None
    assert parse_severity("thundertsunamistorm: named") is None
    assert parse_severity("stormavalanchestorm: 9") is None
    assert parse_severity("thunderlandslidestorm: 9") is None
    assert parse_severity("thundertsunamistorm: 9") is None
    assert parse_severity("thunderfrigidstorm: high") == "high"
    assert parse_severity("stormicystorm: high") == "high"


def test_severity_bare_windtsunamistorm_fogtsunamistorm_misttsunamistorm_thundervolcanostorm_stormvolcanostorm_windvolcanostorm_fogvolcanostorm_mistvolcanostorm_thunderearthquakestorm_stormearthquakestorm_windearthquakestorm_fogearthquakestorm_mistearthquakestorm_thunderwildfirestorm_stormwildfirestorm_windwildfirestorm_fogwildfirestorm_mistwildfirestorm_thunderheatwavestorm_stormheatwavestorm_labels():
    # Regression: bare windtsunamistorm/fogtsunamistorm/misttsunamistorm/thundervolcanostorm/stormvolcanostorm/windvolcanostorm/fogvolcanostorm/mistvolcanostorm/thunderearthquakestorm/stormearthquakestorm/windearthquakestorm/fogearthquakestorm/mistearthquakestorm/thunderwildfirestorm/stormwildfirestorm/windwildfirestorm/fogwildfirestorm/mistwildfirestorm/thunderheatwavestorm/stormheatwavestorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("windtsunamistorm: high") == "high"
    assert parse_severity("fogtsunamistorm: critical") == "critical"
    assert parse_severity("misttsunamistorm: severe") == "high"
    assert parse_severity("thundervolcanostorm: medium") == "medium"
    assert parse_severity("stormvolcanostorm: low") == "low"
    assert parse_severity("windvolcanostorm: moderate") == "moderate"
    assert parse_severity("fogvolcanostorm: high") == "high"
    assert parse_severity("mistvolcanostorm: critical") == "critical"
    assert parse_severity("thunderearthquakestorm: severe") == "high"
    assert parse_severity("stormearthquakestorm: medium") == "medium"
    assert parse_severity("windearthquakestorm: low") == "low"
    assert parse_severity("fogearthquakestorm: moderate") == "moderate"
    assert parse_severity("mistearthquakestorm: high") == "high"
    assert parse_severity("thunderwildfirestorm: critical") == "critical"
    assert parse_severity("stormwildfirestorm: severe") == "high"
    assert parse_severity("windwildfirestorm: medium") == "medium"
    assert parse_severity("fogwildfirestorm: low") == "low"
    assert parse_severity("mistwildfirestorm: moderate") == "moderate"
    assert parse_severity("thunderheatwavestorm: high") == "high"
    assert parse_severity("stormheatwavestorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity windtsunamistorm: high") is None
    assert parse_severity("priority thundervolcanostorm: high") is None
    assert parse_severity("urgency stormvolcanostorm: high") is None
    assert parse_severity("confidence stormheatwavestorm: high") is None
    assert parse_severity("likelihood thunderearthquakestorm: high") is None
    assert parse_severity("sensitivity misttsunamistorm: high") is None
    assert parse_severity("windtsunamistorm: shown") is None
    assert parse_severity("fogtsunamistorm: named") is None
    assert parse_severity("misttsunamistorm: plain") is None
    assert parse_severity("thundervolcanostorm: shown") is None
    assert parse_severity("stormvolcanostorm: named") is None
    assert parse_severity("windvolcanostorm: plain") is None
    assert parse_severity("fogvolcanostorm: shown") is None
    assert parse_severity("mistvolcanostorm: named") is None
    assert parse_severity("thunderearthquakestorm: plain") is None
    assert parse_severity("stormearthquakestorm: shown") is None
    assert parse_severity("windearthquakestorm: named") is None
    assert parse_severity("fogearthquakestorm: plain") is None
    assert parse_severity("mistearthquakestorm: shown") is None
    assert parse_severity("thunderwildfirestorm: named") is None
    assert parse_severity("stormwildfirestorm: plain") is None
    assert parse_severity("windwildfirestorm: shown") is None
    assert parse_severity("fogwildfirestorm: named") is None
    assert parse_severity("mistwildfirestorm: plain") is None
    assert parse_severity("thunderheatwavestorm: shown") is None
    assert parse_severity("stormheatwavestorm: named") is None
    assert parse_severity("windtsunamistorm: 9") is None
    assert parse_severity("thundervolcanostorm: 9") is None
    assert parse_severity("stormheatwavestorm: 9") is None
    assert parse_severity("thundertsunamistorm: high") == "high"
    assert parse_severity("stormavalanchestorm: high") == "high"


def test_severity_bare_fogheatwavestorm_mistheatwavestorm_thundercoldwavestorm_stormcoldwavestorm_windcoldwavestorm_fogcoldwavestorm_mistcoldwavestorm_thunderdroughtstorm_stormdroughtstorm_winddroughtstorm_fogdroughtstorm_mistdroughtstorm_thunderfloodstorm_stormfloodstorm_windfloodstorm_fogfloodstorm_mistfloodstorm_thunderlightningstorm_stormlightningstorm_windlightningstorm_labels():
    # Regression: bare fogheatwavestorm/mistheatwavestorm/thundercoldwavestorm/stormcoldwavestorm/windcoldwavestorm/fogcoldwavestorm/mistcoldwavestorm/thunderdroughtstorm/stormdroughtstorm/winddroughtstorm/fogdroughtstorm/mistdroughtstorm/thunderfloodstorm/stormfloodstorm/windfloodstorm/fogfloodstorm/mistfloodstorm/thunderlightningstorm/stormlightningstorm/windlightningstorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("fogheatwavestorm: high") == "high"
    assert parse_severity("mistheatwavestorm: critical") == "critical"
    assert parse_severity("thundercoldwavestorm: severe") == "high"
    assert parse_severity("stormcoldwavestorm: medium") == "medium"
    assert parse_severity("windcoldwavestorm: low") == "low"
    assert parse_severity("fogcoldwavestorm: moderate") == "moderate"
    assert parse_severity("mistcoldwavestorm: high") == "high"
    assert parse_severity("thunderdroughtstorm: critical") == "critical"
    assert parse_severity("stormdroughtstorm: severe") == "high"
    assert parse_severity("winddroughtstorm: medium") == "medium"
    assert parse_severity("fogdroughtstorm: low") == "low"
    assert parse_severity("mistdroughtstorm: moderate") == "moderate"
    assert parse_severity("thunderfloodstorm: high") == "high"
    assert parse_severity("stormfloodstorm: critical") == "critical"
    assert parse_severity("windfloodstorm: severe") == "high"
    assert parse_severity("fogfloodstorm: medium") == "medium"
    assert parse_severity("mistfloodstorm: low") == "low"
    assert parse_severity("thunderlightningstorm: moderate") == "moderate"
    assert parse_severity("stormlightningstorm: high") == "high"
    assert parse_severity("windlightningstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity fogheatwavestorm: high") is None
    assert parse_severity("priority stormcoldwavestorm: high") is None
    assert parse_severity("urgency windcoldwavestorm: high") is None
    assert parse_severity("confidence windlightningstorm: high") is None
    assert parse_severity("likelihood stormdroughtstorm: high") is None
    assert parse_severity("sensitivity thundercoldwavestorm: high") is None
    assert parse_severity("fogheatwavestorm: shown") is None
    assert parse_severity("mistheatwavestorm: named") is None
    assert parse_severity("thundercoldwavestorm: plain") is None
    assert parse_severity("stormcoldwavestorm: shown") is None
    assert parse_severity("windcoldwavestorm: named") is None
    assert parse_severity("fogcoldwavestorm: plain") is None
    assert parse_severity("mistcoldwavestorm: shown") is None
    assert parse_severity("thunderdroughtstorm: named") is None
    assert parse_severity("stormdroughtstorm: plain") is None
    assert parse_severity("winddroughtstorm: shown") is None
    assert parse_severity("fogdroughtstorm: named") is None
    assert parse_severity("mistdroughtstorm: plain") is None
    assert parse_severity("thunderfloodstorm: shown") is None
    assert parse_severity("stormfloodstorm: named") is None
    assert parse_severity("windfloodstorm: plain") is None
    assert parse_severity("fogfloodstorm: shown") is None
    assert parse_severity("mistfloodstorm: named") is None
    assert parse_severity("thunderlightningstorm: plain") is None
    assert parse_severity("stormlightningstorm: shown") is None
    assert parse_severity("windlightningstorm: named") is None
    assert parse_severity("fogheatwavestorm: 9") is None
    assert parse_severity("stormcoldwavestorm: 9") is None
    assert parse_severity("windlightningstorm: 9") is None
    assert parse_severity("thundertsunamistorm: high") == "high"
    assert parse_severity("stormavalanchestorm: high") == "high"
def test_shield_seed_covers_plugin_vuln_classes():
    # 14 Dec 2026 cyber sprint: the shield seed had zero
    # plugin/nonce/capability/webhook/price rows, so the six
    # CMS-plugin classes below matched no trained class.
    # Each class must keep detection and remediation shapes,
    # in generic pattern words only.
    import json

    seed = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "gravion_ai"
        / "data"
        / "gravion-shield-seed.jsonl"
    )
    rows = [json.loads(line) for line in seed.read_text().splitlines()]
    blob = " ".join(
        row["prompt"] + " " + row["completion"] for row in rows
    ).lower()
    for term in (
        "broken access control",
        "capability",
        "nonce",
        "unauthenticated option update",
        "stored cross-site scripting",
        "idor",
        "webhook replay",
        "idempotent",
        "price manipulation",
        "recalculating",
    ):
        assert term in blob, term
    prompts = [row["prompt"] for row in rows]
    assert len(prompts) == len(set(prompts))



def test_severity_bare_foglightningstorm_mistlightningstorm_thundersleetstorm_stormsleetstorm_windsleetstorm_fogsleetstorm_mistsleetstorm_thunderdrizzlestorm_stormdrizzlestorm_winddrizzlestorm_fogdrizzlestorm_mistdrizzlestorm_thunderdownpourstorm_stormdownpourstorm_winddownpourstorm_fogdownpourstorm_mistdownpourstorm_thunderdelugestorm_stormdelugestorm_winddelugestorm_labels():
    # Regression: bare foglightningstorm/mistlightningstorm/thundersleetstorm/stormsleetstorm/windsleetstorm/fogsleetstorm/mistsleetstorm/thunderdrizzlestorm/stormdrizzlestorm/winddrizzlestorm/fogdrizzlestorm/mistdrizzlestorm/thunderdownpourstorm/stormdownpourstorm/winddownpourstorm/fogdownpourstorm/mistdownpourstorm/thunderdelugestorm/stormdelugestorm/winddelugestorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("foglightningstorm: high") == "high"
    assert parse_severity("mistlightningstorm: critical") == "critical"
    assert parse_severity("thundersleetstorm: severe") == "high"
    assert parse_severity("stormsleetstorm: medium") == "medium"
    assert parse_severity("windsleetstorm: low") == "low"
    assert parse_severity("fogsleetstorm: moderate") == "moderate"
    assert parse_severity("mistsleetstorm: high") == "high"
    assert parse_severity("thunderdrizzlestorm: critical") == "critical"
    assert parse_severity("stormdrizzlestorm: severe") == "high"
    assert parse_severity("winddrizzlestorm: medium") == "medium"
    assert parse_severity("fogdrizzlestorm: low") == "low"
    assert parse_severity("mistdrizzlestorm: moderate") == "moderate"
    assert parse_severity("thunderdownpourstorm: high") == "high"
    assert parse_severity("stormdownpourstorm: critical") == "critical"
    assert parse_severity("winddownpourstorm: severe") == "high"
    assert parse_severity("fogdownpourstorm: medium") == "medium"
    assert parse_severity("mistdownpourstorm: low") == "low"
    assert parse_severity("thunderdelugestorm: moderate") == "moderate"
    assert parse_severity("stormdelugestorm: high") == "high"
    assert parse_severity("winddelugestorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity foglightningstorm: high") is None
    assert parse_severity("priority stormsleetstorm: high") is None
    assert parse_severity("urgency windsleetstorm: high") is None
    assert parse_severity("confidence winddelugestorm: high") is None
    assert parse_severity("likelihood stormdrizzlestorm: high") is None
    assert parse_severity("sensitivity thundersleetstorm: high") is None
    assert parse_severity("foglightningstorm: shown") is None
    assert parse_severity("mistlightningstorm: named") is None
    assert parse_severity("thundersleetstorm: plain") is None
    assert parse_severity("stormsleetstorm: shown") is None
    assert parse_severity("windsleetstorm: named") is None
    assert parse_severity("fogsleetstorm: plain") is None
    assert parse_severity("mistsleetstorm: shown") is None
    assert parse_severity("thunderdrizzlestorm: named") is None
    assert parse_severity("stormdrizzlestorm: plain") is None
    assert parse_severity("winddrizzlestorm: shown") is None
    assert parse_severity("fogdrizzlestorm: named") is None
    assert parse_severity("mistdrizzlestorm: plain") is None
    assert parse_severity("thunderdownpourstorm: shown") is None
    assert parse_severity("stormdownpourstorm: named") is None
    assert parse_severity("winddownpourstorm: plain") is None
    assert parse_severity("fogdownpourstorm: shown") is None
    assert parse_severity("mistdownpourstorm: named") is None
    assert parse_severity("thunderdelugestorm: plain") is None
    assert parse_severity("stormdelugestorm: shown") is None
    assert parse_severity("winddelugestorm: named") is None
    assert parse_severity("foglightningstorm: 9") is None
    assert parse_severity("stormsleetstorm: 9") is None
    assert parse_severity("winddelugestorm: 9") is None
    assert parse_severity("thundertsunamistorm: high") == "high"
    assert parse_severity("stormavalanchestorm: high") == "high"


def test_severity_bare_fogdelugestorm_mistdelugestorm_thundershowerstorm_stormshowerstorm_windshowerstorm_fogshowerstorm_mistshowerstorm_thunderguststorm_stormguststorm_windguststorm_fogguststorm_mistguststorm_thundergalestorm_stormgalestorm_windgalestorm_foggalestorm_mistgalestorm_thunderbreezestorm_stormbreezestorm_windbreezestorm_labels():
    # Regression: bare fogdelugestorm/mistdelugestorm/thundershowerstorm/stormshowerstorm/windshowerstorm/fogshowerstorm/mistshowerstorm/thunderguststorm/stormguststorm/windguststorm/fogguststorm/mistguststorm/thundergalestorm/stormgalestorm/windgalestorm/foggalestorm/mistgalestorm/thunderbreezestorm/stormbreezestorm/windbreezestorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("fogdelugestorm: high") == "high"
    assert parse_severity("mistdelugestorm: critical") == "critical"
    assert parse_severity("thundershowerstorm: severe") == "high"
    assert parse_severity("stormshowerstorm: medium") == "medium"
    assert parse_severity("windshowerstorm: low") == "low"
    assert parse_severity("fogshowerstorm: moderate") == "moderate"
    assert parse_severity("mistshowerstorm: high") == "high"
    assert parse_severity("thunderguststorm: critical") == "critical"
    assert parse_severity("stormguststorm: severe") == "high"
    assert parse_severity("windguststorm: medium") == "medium"
    assert parse_severity("fogguststorm: low") == "low"
    assert parse_severity("mistguststorm: moderate") == "moderate"
    assert parse_severity("thundergalestorm: high") == "high"
    assert parse_severity("stormgalestorm: critical") == "critical"
    assert parse_severity("windgalestorm: severe") == "high"
    assert parse_severity("foggalestorm: medium") == "medium"
    assert parse_severity("mistgalestorm: low") == "low"
    assert parse_severity("thunderbreezestorm: moderate") == "moderate"
    assert parse_severity("stormbreezestorm: high") == "high"
    assert parse_severity("windbreezestorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity fogdelugestorm: high") is None
    assert parse_severity("priority stormshowerstorm: high") is None
    assert parse_severity("urgency windshowerstorm: high") is None
    assert parse_severity("confidence windbreezestorm: high") is None
    assert parse_severity("likelihood stormguststorm: high") is None
    assert parse_severity("sensitivity thundershowerstorm: high") is None
    assert parse_severity("fogdelugestorm: shown") is None
    assert parse_severity("mistdelugestorm: named") is None
    assert parse_severity("thundershowerstorm: plain") is None
    assert parse_severity("stormshowerstorm: shown") is None
    assert parse_severity("windshowerstorm: named") is None
    assert parse_severity("fogshowerstorm: plain") is None
    assert parse_severity("mistshowerstorm: shown") is None
    assert parse_severity("thunderguststorm: named") is None
    assert parse_severity("stormguststorm: plain") is None
    assert parse_severity("windguststorm: shown") is None
    assert parse_severity("fogguststorm: named") is None
    assert parse_severity("mistguststorm: plain") is None
    assert parse_severity("thundergalestorm: shown") is None
    assert parse_severity("stormgalestorm: named") is None
    assert parse_severity("windgalestorm: plain") is None
    assert parse_severity("foggalestorm: shown") is None
    assert parse_severity("mistgalestorm: named") is None
    assert parse_severity("thunderbreezestorm: plain") is None
    assert parse_severity("stormbreezestorm: shown") is None
    assert parse_severity("windbreezestorm: named") is None
    assert parse_severity("fogdelugestorm: 9") is None
    assert parse_severity("stormshowerstorm: 9") is None
    assert parse_severity("windbreezestorm: 9") is None
    assert parse_severity("foglightningstorm: high") == "high"
    assert parse_severity("winddelugestorm: critical") == "critical"


def test_severity_bare_fogbreezestorm_mistbreezestorm_thundersquallstorm_stormsquallstorm_windsquallstorm_fogsquallstorm_mistsquallstorm_thundertempeststorm_stormtempeststorm_windtempeststorm_fogtempeststorm_misttempeststorm_thunderdewstorm_stormdewstorm_winddewstorm_fogdewstorm_mistdewstorm_thundercloudstorm_stormcloudstorm_windcloudstorm_labels():
    # Regression: bare fogbreezestorm/mistbreezestorm/thundersquallstorm/stormsquallstorm/windsquallstorm/fogsquallstorm/mistsquallstorm/thundertempeststorm/stormtempeststorm/windtempeststorm/fogtempeststorm/misttempeststorm/thunderdewstorm/stormdewstorm/winddewstorm/fogdewstorm/mistdewstorm/thundercloudstorm/stormcloudstorm/windcloudstorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("fogbreezestorm: high") == "high"
    assert parse_severity("mistbreezestorm: critical") == "critical"
    assert parse_severity("thundersquallstorm: severe") == "high"
    assert parse_severity("stormsquallstorm: medium") == "medium"
    assert parse_severity("windsquallstorm: low") == "low"
    assert parse_severity("fogsquallstorm: moderate") == "moderate"
    assert parse_severity("mistsquallstorm: high") == "high"
    assert parse_severity("thundertempeststorm: critical") == "critical"
    assert parse_severity("stormtempeststorm: severe") == "high"
    assert parse_severity("windtempeststorm: medium") == "medium"
    assert parse_severity("fogtempeststorm: low") == "low"
    assert parse_severity("misttempeststorm: moderate") == "moderate"
    assert parse_severity("thunderdewstorm: high") == "high"
    assert parse_severity("stormdewstorm: critical") == "critical"
    assert parse_severity("winddewstorm: severe") == "high"
    assert parse_severity("fogdewstorm: medium") == "medium"
    assert parse_severity("mistdewstorm: low") == "low"
    assert parse_severity("thundercloudstorm: moderate") == "moderate"
    assert parse_severity("stormcloudstorm: high") == "high"
    assert parse_severity("windcloudstorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity fogbreezestorm: high") is None
    assert parse_severity("priority stormsquallstorm: high") is None
    assert parse_severity("urgency windsquallstorm: high") is None
    assert parse_severity("confidence windcloudstorm: high") is None
    assert parse_severity("likelihood stormtempeststorm: high") is None
    assert parse_severity("sensitivity thundersquallstorm: high") is None
    assert parse_severity("fogbreezestorm: shown") is None
    assert parse_severity("mistbreezestorm: named") is None
    assert parse_severity("thundersquallstorm: plain") is None
    assert parse_severity("stormsquallstorm: shown") is None
    assert parse_severity("windsquallstorm: named") is None
    assert parse_severity("fogsquallstorm: plain") is None
    assert parse_severity("mistsquallstorm: shown") is None
    assert parse_severity("thundertempeststorm: named") is None
    assert parse_severity("stormtempeststorm: plain") is None
    assert parse_severity("windtempeststorm: shown") is None
    assert parse_severity("fogtempeststorm: named") is None
    assert parse_severity("misttempeststorm: plain") is None
    assert parse_severity("thunderdewstorm: shown") is None
    assert parse_severity("stormdewstorm: named") is None
    assert parse_severity("winddewstorm: plain") is None
    assert parse_severity("fogdewstorm: shown") is None
    assert parse_severity("mistdewstorm: named") is None
    assert parse_severity("thundercloudstorm: plain") is None
    assert parse_severity("stormcloudstorm: shown") is None
    assert parse_severity("windcloudstorm: named") is None
    assert parse_severity("fogbreezestorm: 9") is None
    assert parse_severity("stormsquallstorm: 9") is None
    assert parse_severity("windcloudstorm: 9") is None
    assert parse_severity("fogdelugestorm: high") == "high"
    assert parse_severity("windbreezestorm: critical") == "critical"


def test_severity_bare_mistcloudstorm_thunderhazestorm_stormhazestorm_windhazestorm_foghazestorm_misthazestorm_thunderspraystorm_stormspraystorm_windspraystorm_fogspraystorm_mistspraystorm_thundersurgestorm_stormsurgestorm_windsurgestorm_fogsurgestorm_mistsurgestorm_thunderwavestorm_stormwavestorm_windwavestorm_fogwavestorm_labels():
    # Regression: bare mistcloudstorm/thunderhazestorm/stormhazestorm/windhazestorm/foghazestorm/misthazestorm/thunderspraystorm/stormspraystorm/windspraystorm/fogspraystorm/mistspraystorm/thundersurgestorm/stormsurgestorm/windsurgestorm/fogsurgestorm/mistsurgestorm/thunderwavestorm/stormwavestorm/windwavestorm/fogwavestorm
    # labels recorded no severity; they name ice or frozen ground of
    # the whole, the extent of the property, as fragment already does.
    assert parse_severity("mistcloudstorm: high") == "high"
    assert parse_severity("thunderhazestorm: critical") == "critical"
    assert parse_severity("stormhazestorm: severe") == "high"
    assert parse_severity("windhazestorm: medium") == "medium"
    assert parse_severity("foghazestorm: low") == "low"
    assert parse_severity("misthazestorm: moderate") == "moderate"
    assert parse_severity("thunderspraystorm: high") == "high"
    assert parse_severity("stormspraystorm: critical") == "critical"
    assert parse_severity("windspraystorm: severe") == "high"
    assert parse_severity("fogspraystorm: medium") == "medium"
    assert parse_severity("mistspraystorm: low") == "low"
    assert parse_severity("thundersurgestorm: moderate") == "moderate"
    assert parse_severity("stormsurgestorm: high") == "high"
    assert parse_severity("windsurgestorm: critical") == "critical"
    assert parse_severity("fogsurgestorm: severe") == "high"
    assert parse_severity("mistsurgestorm: medium") == "medium"
    assert parse_severity("thunderwavestorm: low") == "low"
    assert parse_severity("stormwavestorm: moderate") == "moderate"
    assert parse_severity("windwavestorm: high") == "high"
    assert parse_severity("fogwavestorm: critical") == "critical"

    # Other axes and labels naming no level state none.
    assert parse_severity("sensitivity mistcloudstorm: high") is None
    assert parse_severity("priority windhazestorm: high") is None
    assert parse_severity("urgency thunderspraystorm: high") is None
    assert parse_severity("confidence fogwavestorm: high") is None
    assert parse_severity("likelihood fogspraystorm: high") is None
    assert parse_severity("sensitivity stormhazestorm: high") is None
    assert parse_severity("mistcloudstorm: shown") is None
    assert parse_severity("thunderhazestorm: named") is None
    assert parse_severity("stormhazestorm: plain") is None
    assert parse_severity("windhazestorm: shown") is None
    assert parse_severity("foghazestorm: named") is None
    assert parse_severity("misthazestorm: plain") is None
    assert parse_severity("thunderspraystorm: shown") is None
    assert parse_severity("stormspraystorm: named") is None
    assert parse_severity("windspraystorm: plain") is None
    assert parse_severity("fogspraystorm: shown") is None
    assert parse_severity("mistspraystorm: named") is None
    assert parse_severity("thundersurgestorm: plain") is None
    assert parse_severity("stormsurgestorm: shown") is None
    assert parse_severity("windsurgestorm: named") is None
    assert parse_severity("fogsurgestorm: plain") is None
    assert parse_severity("mistsurgestorm: shown") is None
    assert parse_severity("thunderwavestorm: named") is None
    assert parse_severity("stormwavestorm: plain") is None
    assert parse_severity("windwavestorm: shown") is None
    assert parse_severity("fogwavestorm: named") is None
    assert parse_severity("mistcloudstorm: 9") is None
    assert parse_severity("mistspraystorm: 9") is None
    assert parse_severity("fogwavestorm: 9") is None
    assert parse_severity("fogbreezestorm: high") == "high"
    assert parse_severity("windcloudstorm: critical") == "critical"

def test_severity_bare_mistwavestorm_thundercreststorm_stormcreststorm_windcreststorm_fogcreststorm_mistcreststorm_thundertidestorm_stormtidestorm_windtidestorm_fogtidestorm_misttidestorm_thunderswellstorm_stormswellstorm_windswellstorm_fogswellstorm_mistswellstorm_thunderbreakerstorm_stormbreakerstorm_windbreakerstorm_fogbreakerstorm_labels():
    assert parse_severity("mistwavestorm: high") == "high"
    assert parse_severity("thundercreststorm: critical") == "critical"
    assert parse_severity("stormcreststorm: severe") == "high"
    assert parse_severity("windcreststorm: medium") == "medium"
    assert parse_severity("fogcreststorm: low") == "low"
    assert parse_severity("mistcreststorm: moderate") == "moderate"
    assert parse_severity("thundertidestorm: high") == "high"
    assert parse_severity("stormtidestorm: critical") == "critical"
    assert parse_severity("windtidestorm: severe") == "high"
    assert parse_severity("fogtidestorm: medium") == "medium"
    assert parse_severity("misttidestorm: low") == "low"
    assert parse_severity("thunderswellstorm: moderate") == "moderate"
    assert parse_severity("stormswellstorm: high") == "high"
    assert parse_severity("windswellstorm: critical") == "critical"
    assert parse_severity("fogswellstorm: severe") == "high"
    assert parse_severity("mistswellstorm: medium") == "medium"
    assert parse_severity("thunderbreakerstorm: low") == "low"
    assert parse_severity("stormbreakerstorm: moderate") == "moderate"
    assert parse_severity("windbreakerstorm: high") == "high"
    assert parse_severity("fogbreakerstorm: critical") == "critical"
    assert parse_severity("sensitivity mistwavestorm: high") is None
    assert parse_severity("priority windcreststorm: high") is None
    assert parse_severity("urgency thundertidestorm: high") is None
    assert parse_severity("confidence fogbreakerstorm: high") is None
    assert parse_severity("likelihood windtidestorm: high") is None
    assert parse_severity("sensitivity stormcreststorm: high") is None
    assert parse_severity("mistwavestorm: shown") is None
    assert parse_severity("thundercreststorm: named") is None
    assert parse_severity("stormcreststorm: plain") is None
    assert parse_severity("windcreststorm: shown") is None
    assert parse_severity("fogcreststorm: named") is None
    assert parse_severity("mistcreststorm: plain") is None
    assert parse_severity("thundertidestorm: shown") is None
    assert parse_severity("stormtidestorm: named") is None
    assert parse_severity("windtidestorm: plain") is None
    assert parse_severity("fogtidestorm: shown") is None
    assert parse_severity("misttidestorm: named") is None
    assert parse_severity("thunderswellstorm: plain") is None
    assert parse_severity("stormswellstorm: shown") is None
    assert parse_severity("windswellstorm: named") is None
    assert parse_severity("fogswellstorm: plain") is None
    assert parse_severity("mistswellstorm: shown") is None
    assert parse_severity("thunderbreakerstorm: named") is None
    assert parse_severity("stormbreakerstorm: plain") is None
    assert parse_severity("windbreakerstorm: shown") is None
    assert parse_severity("fogbreakerstorm: named") is None
    assert parse_severity("mistwavestorm: 9") is None
    assert parse_severity("misttidestorm: 9") is None
    assert parse_severity("fogbreakerstorm: 9") is None
    assert parse_severity("fogwavestorm: high") == "high"
    assert parse_severity("mistcloudstorm: critical") == "critical"

def test_severity_bare_mistbreakerstorm_thunderfoamstorm_stormfoamstorm_windfoamstorm_fogfoamstorm_mistfoamstorm_thunderfrothstorm_stormfrothstorm_windfrothstorm_fogfrothstorm_mistfrothstorm_thundersurfstorm_stormsurfstorm_windsurfstorm_fogsurfstorm_mistsurfstorm_thunderwashstorm_stormwashstorm_windwashstorm_fogwashstorm_labels():
    assert parse_severity("mistbreakerstorm: high") == "high"
    assert parse_severity("thunderfoamstorm: critical") == "critical"
    assert parse_severity("stormfoamstorm: severe") == "high"
    assert parse_severity("windfoamstorm: medium") == "medium"
    assert parse_severity("fogfoamstorm: low") == "low"
    assert parse_severity("mistfoamstorm: moderate") == "moderate"
    assert parse_severity("thunderfrothstorm: high") == "high"
    assert parse_severity("stormfrothstorm: critical") == "critical"
    assert parse_severity("windfrothstorm: severe") == "high"
    assert parse_severity("fogfrothstorm: medium") == "medium"
    assert parse_severity("mistfrothstorm: low") == "low"
    assert parse_severity("thundersurfstorm: moderate") == "moderate"
    assert parse_severity("stormsurfstorm: high") == "high"
    assert parse_severity("windsurfstorm: critical") == "critical"
    assert parse_severity("fogsurfstorm: severe") == "high"
    assert parse_severity("mistsurfstorm: medium") == "medium"
    assert parse_severity("thunderwashstorm: low") == "low"
    assert parse_severity("stormwashstorm: moderate") == "moderate"
    assert parse_severity("windwashstorm: high") == "high"
    assert parse_severity("fogwashstorm: critical") == "critical"
    assert parse_severity("sensitivity mistbreakerstorm: high") is None
    assert parse_severity("priority fogfoamstorm: high") is None
    assert parse_severity("urgency thunderfrothstorm: high") is None
    assert parse_severity("confidence fogwashstorm: high") is None
    assert parse_severity("likelihood windfrothstorm: high") is None
    assert parse_severity("sensitivity stormfoamstorm: high") is None
    assert parse_severity("mistbreakerstorm: shown") is None
    assert parse_severity("thunderfoamstorm: named") is None
    assert parse_severity("stormfoamstorm: plain") is None
    assert parse_severity("windfoamstorm: shown") is None
    assert parse_severity("fogfoamstorm: named") is None
    assert parse_severity("mistfoamstorm: plain") is None
    assert parse_severity("thunderfrothstorm: shown") is None
    assert parse_severity("stormfrothstorm: named") is None
    assert parse_severity("windfrothstorm: plain") is None
    assert parse_severity("fogfrothstorm: shown") is None
    assert parse_severity("mistfrothstorm: named") is None
    assert parse_severity("thundersurfstorm: plain") is None
    assert parse_severity("stormsurfstorm: shown") is None
    assert parse_severity("windsurfstorm: named") is None
    assert parse_severity("fogsurfstorm: plain") is None
    assert parse_severity("mistsurfstorm: shown") is None
    assert parse_severity("thunderwashstorm: named") is None
    assert parse_severity("stormwashstorm: plain") is None
    assert parse_severity("windwashstorm: shown") is None
    assert parse_severity("fogwashstorm: named") is None
    assert parse_severity("mistbreakerstorm: 9") is None
    assert parse_severity("mistfrothstorm: 9") is None
    assert parse_severity("fogwashstorm: 9") is None
    assert parse_severity("mistwashstorm: high") == "high"
    assert parse_severity("mistwavestorm: high") == "high"
    assert parse_severity("fogbreakerstorm: critical") == "critical"

def test_severity_bare_mistwashstorm_thunderripplestorm_stormripplestorm_windripplestorm_fogripplestorm_mistripplestorm_thundereddystorm_stormeddystorm_windeddystorm_fogeddystorm_misteddystorm_thunderwhirlstorm_stormwhirlstorm_windwhirlstorm_fogwhirlstorm_mistwhirlstorm_thunderdriftstorm_stormdriftstorm_winddriftstorm_fogdriftstorm_labels():
    assert parse_severity("mistwashstorm: high") == "high"
    assert parse_severity("thunderripplestorm: critical") == "critical"
    assert parse_severity("stormripplestorm: severe") == "high"
    assert parse_severity("windripplestorm: medium") == "medium"
    assert parse_severity("fogripplestorm: low") == "low"
    assert parse_severity("mistripplestorm: moderate") == "moderate"
    assert parse_severity("thundereddystorm: high") == "high"
    assert parse_severity("stormeddystorm: critical") == "critical"
    assert parse_severity("windeddystorm: severe") == "high"
    assert parse_severity("fogeddystorm: medium") == "medium"
    assert parse_severity("misteddystorm: low") == "low"
    assert parse_severity("thunderwhirlstorm: moderate") == "moderate"
    assert parse_severity("stormwhirlstorm: high") == "high"
    assert parse_severity("windwhirlstorm: critical") == "critical"
    assert parse_severity("fogwhirlstorm: severe") == "high"
    assert parse_severity("mistwhirlstorm: medium") == "medium"
    assert parse_severity("thunderdriftstorm: low") == "low"
    assert parse_severity("stormdriftstorm: moderate") == "moderate"
    assert parse_severity("winddriftstorm: high") == "high"
    assert parse_severity("fogdriftstorm: critical") == "critical"
    assert parse_severity("sensitivity mistwashstorm: high") is None
    assert parse_severity("priority mistripplestorm: high") is None
    assert parse_severity("urgency misteddystorm: high") is None
    assert parse_severity("confidence fogdriftstorm: high") is None
    assert parse_severity("likelihood windripplestorm: high") is None
    assert parse_severity("sensitivity stormeddystorm: high") is None
    assert parse_severity("mistwashstorm: shown") is None
    assert parse_severity("thunderripplestorm: named") is None
    assert parse_severity("stormripplestorm: plain") is None
    assert parse_severity("windripplestorm: shown") is None
    assert parse_severity("fogripplestorm: named") is None
    assert parse_severity("mistripplestorm: plain") is None
    assert parse_severity("thundereddystorm: shown") is None
    assert parse_severity("stormeddystorm: named") is None
    assert parse_severity("windeddystorm: plain") is None
    assert parse_severity("fogeddystorm: shown") is None
    assert parse_severity("misteddystorm: named") is None
    assert parse_severity("thunderwhirlstorm: plain") is None
    assert parse_severity("stormwhirlstorm: shown") is None
    assert parse_severity("windwhirlstorm: named") is None
    assert parse_severity("fogwhirlstorm: plain") is None
    assert parse_severity("mistwhirlstorm: shown") is None
    assert parse_severity("thunderdriftstorm: named") is None
    assert parse_severity("stormdriftstorm: plain") is None
    assert parse_severity("winddriftstorm: shown") is None
    assert parse_severity("fogdriftstorm: named") is None
    assert parse_severity("mistwashstorm: 9") is None
    assert parse_severity("fogeddystorm: 9") is None
    assert parse_severity("fogdriftstorm: 9") is None
    assert parse_severity("mistdriftstorm: high") == "high"
    assert parse_severity("mistbreakerstorm: high") == "high"
    assert parse_severity("fogwashstorm: critical") == "critical"

def test_severity_bare_mistdriftstorm_thundersparkstorm_stormsparkstorm_windsparkstorm_fogsparkstorm_mistsparkstorm_thunderblaststorm_stormblaststorm_windblaststorm_fogblaststorm_mistblaststorm_thunderburststorm_stormburststorm_windburststorm_fogburststorm_mistburststorm_thunderflarestorm_stormflarestorm_windflarestorm_fogflarestorm_labels():
    assert parse_severity("mistdriftstorm: high") == "high"
    assert parse_severity("thundersparkstorm: critical") == "critical"
    assert parse_severity("stormsparkstorm: severe") == "high"
    assert parse_severity("windsparkstorm: medium") == "medium"
    assert parse_severity("fogsparkstorm: low") == "low"
    assert parse_severity("mistsparkstorm: moderate") == "moderate"
    assert parse_severity("thunderblaststorm: high") == "high"
    assert parse_severity("stormblaststorm: critical") == "critical"
    assert parse_severity("windblaststorm: severe") == "high"
    assert parse_severity("fogblaststorm: medium") == "medium"
    assert parse_severity("mistblaststorm: low") == "low"
    assert parse_severity("thunderburststorm: moderate") == "moderate"
    assert parse_severity("stormburststorm: high") == "high"
    assert parse_severity("windburststorm: critical") == "critical"
    assert parse_severity("fogburststorm: severe") == "high"
    assert parse_severity("mistburststorm: medium") == "medium"
    assert parse_severity("thunderflarestorm: low") == "low"
    assert parse_severity("stormflarestorm: moderate") == "moderate"
    assert parse_severity("windflarestorm: high") == "high"
    assert parse_severity("fogflarestorm: critical") == "critical"
    assert parse_severity("sensitivity mistdriftstorm: high") is None
    assert parse_severity("priority mistsparkstorm: high") is None
    assert parse_severity("urgency mistblaststorm: high") is None
    assert parse_severity("confidence fogflarestorm: high") is None
    assert parse_severity("likelihood windsparkstorm: high") is None
    assert parse_severity("sensitivity stormblaststorm: high") is None
    assert parse_severity("mistdriftstorm: shown") is None
    assert parse_severity("thundersparkstorm: named") is None
    assert parse_severity("stormsparkstorm: plain") is None
    assert parse_severity("windsparkstorm: shown") is None
    assert parse_severity("fogsparkstorm: named") is None
    assert parse_severity("mistsparkstorm: plain") is None
    assert parse_severity("thunderblaststorm: shown") is None
    assert parse_severity("stormblaststorm: named") is None
    assert parse_severity("windblaststorm: plain") is None
    assert parse_severity("fogblaststorm: shown") is None
    assert parse_severity("mistblaststorm: named") is None
    assert parse_severity("thunderburststorm: plain") is None
    assert parse_severity("stormburststorm: shown") is None
    assert parse_severity("windburststorm: named") is None
    assert parse_severity("fogburststorm: plain") is None
    assert parse_severity("mistburststorm: shown") is None
    assert parse_severity("thunderflarestorm: named") is None
    assert parse_severity("stormflarestorm: plain") is None
    assert parse_severity("windflarestorm: shown") is None
    assert parse_severity("fogflarestorm: named") is None
    assert parse_severity("mistdriftstorm: 9") is None
    assert parse_severity("mistblaststorm: 9") is None
    assert parse_severity("fogflarestorm: 9") is None
    assert parse_severity("mistflarestorm: high") == "high"
    assert parse_severity("mistwashstorm: high") == "high"
    assert parse_severity("fogdriftstorm: critical") == "critical"


def test_severity_bare_mistflarestorm_thunderglowstorm_stormglowstorm_windglowstorm_fogglowstorm_mistglowstorm_thundergleamstorm_stormgleamstorm_windgleamstorm_foggleamstorm_mistgleamstorm_thunderglintstorm_stormglintstorm_windglintstorm_fogglintstorm_mistglintstorm_thundershinestorm_stormshinestorm_windshinestorm_fogshinestorm_labels():
    assert parse_severity("mistflarestorm: high") == "high"
    assert parse_severity("thunderglowstorm: critical") == "critical"
    assert parse_severity("stormglowstorm: severe") == "high"
    assert parse_severity("windglowstorm: medium") == "medium"
    assert parse_severity("fogglowstorm: low") == "low"
    assert parse_severity("mistglowstorm: moderate") == "moderate"
    assert parse_severity("thundergleamstorm: high") == "high"
    assert parse_severity("stormgleamstorm: critical") == "critical"
    assert parse_severity("windgleamstorm: severe") == "high"
    assert parse_severity("foggleamstorm: medium") == "medium"
    assert parse_severity("mistgleamstorm: low") == "low"
    assert parse_severity("thunderglintstorm: moderate") == "moderate"
    assert parse_severity("stormglintstorm: high") == "high"
    assert parse_severity("windglintstorm: critical") == "critical"
    assert parse_severity("fogglintstorm: severe") == "high"
    assert parse_severity("mistglintstorm: medium") == "medium"
    assert parse_severity("thundershinestorm: low") == "low"
    assert parse_severity("stormshinestorm: moderate") == "moderate"
    assert parse_severity("windshinestorm: high") == "high"
    assert parse_severity("fogshinestorm: critical") == "critical"
    assert parse_severity("sensitivity mistflarestorm: high") is None
    assert parse_severity("priority mistglowstorm: high") is None
    assert parse_severity("urgency mistgleamstorm: high") is None
    assert parse_severity("confidence fogshinestorm: high") is None
    assert parse_severity("likelihood windglowstorm: high") is None
    assert parse_severity("sensitivity stormgleamstorm: high") is None
    assert parse_severity("mistflarestorm: shown") is None
    assert parse_severity("thunderglowstorm: named") is None
    assert parse_severity("stormglowstorm: plain") is None
    assert parse_severity("windglowstorm: shown") is None
    assert parse_severity("fogglowstorm: named") is None
    assert parse_severity("mistglowstorm: plain") is None
    assert parse_severity("thundergleamstorm: shown") is None
    assert parse_severity("stormgleamstorm: named") is None
    assert parse_severity("windgleamstorm: plain") is None
    assert parse_severity("foggleamstorm: shown") is None
    assert parse_severity("mistgleamstorm: named") is None
    assert parse_severity("thunderglintstorm: plain") is None
    assert parse_severity("stormglintstorm: shown") is None
    assert parse_severity("windglintstorm: named") is None
    assert parse_severity("fogglintstorm: plain") is None
    assert parse_severity("mistglintstorm: shown") is None
    assert parse_severity("thundershinestorm: named") is None
    assert parse_severity("stormshinestorm: plain") is None
    assert parse_severity("windshinestorm: shown") is None
    assert parse_severity("fogshinestorm: named") is None
    assert parse_severity("mistflarestorm: 9") is None
    assert parse_severity("mistgleamstorm: 9") is None
    assert parse_severity("fogshinestorm: 9") is None
    assert parse_severity("mistshinestorm: high") == "high"
    assert parse_severity("fogflarestorm: critical") == "critical"


def test_severity_bare_mistshinestorm_thundershimmerstorm_stormshimmerstorm_windshimmerstorm_fogshimmerstorm_mistshimmerstorm_thunderflickerstorm_stormflickerstorm_windflickerstorm_fogflickerstorm_mistflickerstorm_thunderflashstorm_stormflashstorm_windflashstorm_fogflashstorm_mistflashstorm_thunderbeamstorm_stormbeamstorm_windbeamstorm_fogbeamstorm_labels():
    assert parse_severity("mistshinestorm: high") == "high"
    assert parse_severity("thundershimmerstorm: critical") == "critical"
    assert parse_severity("stormshimmerstorm: severe") == "high"
    assert parse_severity("windshimmerstorm: medium") == "medium"
    assert parse_severity("fogshimmerstorm: low") == "low"
    assert parse_severity("mistshimmerstorm: moderate") == "moderate"
    assert parse_severity("thunderflickerstorm: high") == "high"
    assert parse_severity("stormflickerstorm: critical") == "critical"
    assert parse_severity("windflickerstorm: severe") == "high"
    assert parse_severity("fogflickerstorm: medium") == "medium"
    assert parse_severity("mistflickerstorm: low") == "low"
    assert parse_severity("thunderflashstorm: moderate") == "moderate"
    assert parse_severity("stormflashstorm: high") == "high"
    assert parse_severity("windflashstorm: critical") == "critical"
    assert parse_severity("fogflashstorm: severe") == "high"
    assert parse_severity("mistflashstorm: medium") == "medium"
    assert parse_severity("thunderbeamstorm: low") == "low"
    assert parse_severity("stormbeamstorm: moderate") == "moderate"
    assert parse_severity("windbeamstorm: high") == "high"
    assert parse_severity("fogbeamstorm: critical") == "critical"
    assert parse_severity("sensitivity mistshinestorm: high") is None
    assert parse_severity("priority mistshimmerstorm: high") is None
    assert parse_severity("urgency mistflickerstorm: high") is None
    assert parse_severity("confidence fogbeamstorm: high") is None
    assert parse_severity("likelihood windshimmerstorm: high") is None
    assert parse_severity("sensitivity stormflickerstorm: high") is None
    assert parse_severity("mistshinestorm: shown") is None
    assert parse_severity("thundershimmerstorm: named") is None
    assert parse_severity("stormshimmerstorm: plain") is None
    assert parse_severity("windshimmerstorm: shown") is None
    assert parse_severity("fogshimmerstorm: named") is None
    assert parse_severity("mistshimmerstorm: plain") is None
    assert parse_severity("thunderflickerstorm: shown") is None
    assert parse_severity("stormflickerstorm: named") is None
    assert parse_severity("windflickerstorm: plain") is None
    assert parse_severity("fogflickerstorm: shown") is None
    assert parse_severity("mistflickerstorm: named") is None
    assert parse_severity("thunderflashstorm: plain") is None
    assert parse_severity("stormflashstorm: shown") is None
    assert parse_severity("windflashstorm: named") is None
    assert parse_severity("fogflashstorm: plain") is None
    assert parse_severity("mistflashstorm: shown") is None
    assert parse_severity("thunderbeamstorm: named") is None
    assert parse_severity("stormbeamstorm: plain") is None
    assert parse_severity("windbeamstorm: shown") is None
    assert parse_severity("fogbeamstorm: named") is None
    assert parse_severity("mistshinestorm: 9") is None
    assert parse_severity("mistflickerstorm: 9") is None
    assert parse_severity("fogbeamstorm: 9") is None
    assert parse_severity("mistbeamstorm: high") == "high"
    assert parse_severity("fogshinestorm: critical") == "critical"


def test_severity_bare_mistbeamstorm_thunderraystorm_stormraystorm_windraystorm_fograystorm_mistraystorm_thundershaftstorm_stormshaftstorm_windshaftstorm_fogshaftstorm_mistshaftstorm_thunderstreakstorm_stormstreakstorm_windstreakstorm_fogstreakstorm_miststreakstorm_thunderboltstorm_stormboltstorm_windboltstorm_fogboltstorm_labels():
    # Regression: bare mistbeamstorm/thunderraystorm/stormraystorm/windraystorm/fograystorm/mistraystorm/thundershaftstorm/stormshaftstorm/windshaftstorm/fogshaftstorm/mistshaftstorm/thunderstreakstorm/stormstreakstorm/windstreakstorm/fogstreakstorm/miststreakstorm/thunderboltstorm/stormboltstorm/windboltstorm/fogboltstorm labels recorded no severity;
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistbeamstorm: high") == "high"
    assert parse_severity("thunderraystorm: critical") == "critical"
    assert parse_severity("stormraystorm: severe") == "high"
    assert parse_severity("windraystorm: medium") == "medium"
    assert parse_severity("fograystorm: low") == "low"
    assert parse_severity("mistraystorm: moderate") == "moderate"
    assert parse_severity("thundershaftstorm: high") == "high"
    assert parse_severity("stormshaftstorm: critical") == "critical"
    assert parse_severity("windshaftstorm: severe") == "high"
    assert parse_severity("fogshaftstorm: medium") == "medium"
    assert parse_severity("mistshaftstorm: low") == "low"
    assert parse_severity("thunderstreakstorm: moderate") == "moderate"
    assert parse_severity("stormstreakstorm: high") == "high"
    assert parse_severity("windstreakstorm: critical") == "critical"
    assert parse_severity("fogstreakstorm: severe") == "high"
    assert parse_severity("miststreakstorm: medium") == "medium"
    assert parse_severity("thunderboltstorm: low") == "low"
    assert parse_severity("stormboltstorm: moderate") == "moderate"
    assert parse_severity("windboltstorm: high") == "high"
    assert parse_severity("fogboltstorm: critical") == "critical"
    assert parse_severity("sensitivity mistbeamstorm: high") is None
    assert parse_severity("priority mistraystorm: high") is None
    assert parse_severity("urgency mistshaftstorm: high") is None
    assert parse_severity("confidence fogboltstorm: high") is None
    assert parse_severity("likelihood miststreakstorm: high") is None
    assert parse_severity("sensitivity stormraystorm: high") is None
    assert parse_severity("mistbeamstorm: shown") is None
    assert parse_severity("thunderraystorm: named") is None
    assert parse_severity("stormraystorm: plain") is None
    assert parse_severity("windraystorm: shown") is None
    assert parse_severity("fograystorm: named") is None
    assert parse_severity("mistraystorm: plain") is None
    assert parse_severity("thundershaftstorm: shown") is None
    assert parse_severity("stormshaftstorm: named") is None
    assert parse_severity("windshaftstorm: plain") is None
    assert parse_severity("fogshaftstorm: shown") is None
    assert parse_severity("mistshaftstorm: named") is None
    assert parse_severity("thunderstreakstorm: plain") is None
    assert parse_severity("stormstreakstorm: shown") is None
    assert parse_severity("windstreakstorm: named") is None
    assert parse_severity("fogstreakstorm: plain") is None
    assert parse_severity("miststreakstorm: shown") is None
    assert parse_severity("thunderboltstorm: named") is None
    assert parse_severity("stormboltstorm: plain") is None
    assert parse_severity("windboltstorm: shown") is None
    assert parse_severity("fogboltstorm: named") is None
    assert parse_severity("mistbeamstorm: 9") is None
    assert parse_severity("mistshaftstorm: 9") is None
    assert parse_severity("fogboltstorm: 9") is None
    assert parse_severity("mistboltstorm: high") == "high"
    assert parse_severity("fogbeamstorm: critical") == "critical"


def test_severity_bare_mistboltstorm_thunderarcstorm_stormarcstorm_windarcstorm_fogarcstorm_mistarcstorm_thunderhalostorm_stormhalostorm_windhalostorm_foghalostorm_misthalostorm_thunderprismstorm_stormprismstorm_windprismstorm_fogprismstorm_mistprismstorm_thunderaurorastorm_stormaurorastorm_windaurorastorm_fogaurorastorm_labels():
    # Regression: bare mistboltstorm/thunderarcstorm/stormarcstorm/windarcstorm/fogarcstorm/mistarcstorm/thunderhalostorm/stormhalostorm/windhalostorm/foghalostorm/misthalostorm/thunderprismstorm/stormprismstorm/windprismstorm/fogprismstorm/mistprismstorm/thunderaurorastorm/stormaurorastorm/windaurorastorm/fogaurorastorm labels recorded no severity;
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistboltstorm: high") == "high"
    assert parse_severity("thunderarcstorm: critical") == "critical"
    assert parse_severity("stormarcstorm: severe") == "high"
    assert parse_severity("windarcstorm: medium") == "medium"
    assert parse_severity("fogarcstorm: low") == "low"
    assert parse_severity("mistarcstorm: moderate") == "moderate"
    assert parse_severity("thunderhalostorm: high") == "high"
    assert parse_severity("stormhalostorm: critical") == "critical"
    assert parse_severity("windhalostorm: severe") == "high"
    assert parse_severity("foghalostorm: medium") == "medium"
    assert parse_severity("misthalostorm: low") == "low"
    assert parse_severity("thunderprismstorm: moderate") == "moderate"
    assert parse_severity("stormprismstorm: high") == "high"
    assert parse_severity("windprismstorm: critical") == "critical"
    assert parse_severity("fogprismstorm: severe") == "high"
    assert parse_severity("mistprismstorm: medium") == "medium"
    assert parse_severity("thunderaurorastorm: low") == "low"
    assert parse_severity("stormaurorastorm: moderate") == "moderate"
    assert parse_severity("windaurorastorm: high") == "high"
    assert parse_severity("fogaurorastorm: critical") == "critical"
    assert parse_severity("sensitivity mistboltstorm: high") is None
    assert parse_severity("priority mistarcstorm: high") is None
    assert parse_severity("urgency misthalostorm: high") is None
    assert parse_severity("confidence fogaurorastorm: high") is None
    assert parse_severity("likelihood fogprismstorm: high") is None
    assert parse_severity("sensitivity stormarcstorm: high") is None
    assert parse_severity("mistboltstorm: shown") is None
    assert parse_severity("thunderarcstorm: named") is None
    assert parse_severity("stormarcstorm: plain") is None
    assert parse_severity("windarcstorm: shown") is None
    assert parse_severity("fogarcstorm: named") is None
    assert parse_severity("mistarcstorm: plain") is None
    assert parse_severity("thunderhalostorm: shown") is None
    assert parse_severity("stormhalostorm: named") is None
    assert parse_severity("windhalostorm: plain") is None
    assert parse_severity("foghalostorm: shown") is None
    assert parse_severity("misthalostorm: named") is None
    assert parse_severity("thunderprismstorm: plain") is None
    assert parse_severity("stormprismstorm: shown") is None
    assert parse_severity("windprismstorm: named") is None
    assert parse_severity("fogprismstorm: plain") is None
    assert parse_severity("mistprismstorm: shown") is None
    assert parse_severity("thunderaurorastorm: named") is None
    assert parse_severity("stormaurorastorm: plain") is None
    assert parse_severity("windaurorastorm: shown") is None
    assert parse_severity("fogaurorastorm: named") is None
    assert parse_severity("mistboltstorm: 9") is None
    assert parse_severity("misthalostorm: 9") is None
    assert parse_severity("fogaurorastorm: 9") is None
    assert parse_severity("mistaurorastorm: high") == "high"
    assert parse_severity("fogboltstorm: critical") == "critical"


def test_severity_bare_mistaurorastorm_thundercoronastorm_stormcoronastorm_windcoronastorm_fogcoronastorm_mistcoronastorm_thundereclipsestorm_stormeclipsestorm_windeclipsestorm_fogeclipsestorm_misteclipsestorm_thundermeteorstorm_stormmeteorstorm_windmeteorstorm_fogmeteorstorm_mistmeteorstorm_thundercometstorm_stormcometstorm_windcometstorm_fogcometstorm_labels():
    # Regression: bare mistaurorastorm/thundercoronastorm/stormcoronastorm/windcoronastorm/fogcoronastorm/mistcoronastorm/thundereclipsestorm/stormeclipsestorm/windeclipsestorm/fogeclipsestorm/misteclipsestorm/thundermeteorstorm/stormmeteorstorm/windmeteorstorm/fogmeteorstorm/mistmeteorstorm/thundercometstorm/stormcometstorm/windcometstorm/fogcometstorm labels recorded no severity;
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistaurorastorm: high") == "high"
    assert parse_severity("thundercoronastorm: critical") == "critical"
    assert parse_severity("stormcoronastorm: severe") == "high"
    assert parse_severity("windcoronastorm: medium") == "medium"
    assert parse_severity("fogcoronastorm: low") == "low"
    assert parse_severity("mistcoronastorm: moderate") == "moderate"
    assert parse_severity("thundereclipsestorm: high") == "high"
    assert parse_severity("stormeclipsestorm: critical") == "critical"
    assert parse_severity("windeclipsestorm: severe") == "high"
    assert parse_severity("fogeclipsestorm: medium") == "medium"
    assert parse_severity("misteclipsestorm: low") == "low"
    assert parse_severity("thundermeteorstorm: moderate") == "moderate"
    assert parse_severity("stormmeteorstorm: high") == "high"
    assert parse_severity("windmeteorstorm: critical") == "critical"
    assert parse_severity("fogmeteorstorm: severe") == "high"
    assert parse_severity("mistmeteorstorm: medium") == "medium"
    assert parse_severity("thundercometstorm: low") == "low"
    assert parse_severity("stormcometstorm: moderate") == "moderate"
    assert parse_severity("windcometstorm: high") == "high"
    assert parse_severity("fogcometstorm: critical") == "critical"
    assert parse_severity("sensitivity mistaurorastorm: high") is None
    assert parse_severity("priority mistcoronastorm: high") is None
    assert parse_severity("urgency misteclipsestorm: high") is None
    assert parse_severity("confidence fogcometstorm: high") is None
    assert parse_severity("likelihood fogmeteorstorm: high") is None
    assert parse_severity("sensitivity stormcoronastorm: high") is None
    assert parse_severity("mistaurorastorm: shown") is None
    assert parse_severity("thundercoronastorm: named") is None
    assert parse_severity("stormcoronastorm: plain") is None
    assert parse_severity("windcoronastorm: shown") is None
    assert parse_severity("fogcoronastorm: named") is None
    assert parse_severity("mistcoronastorm: plain") is None
    assert parse_severity("thundereclipsestorm: shown") is None
    assert parse_severity("stormeclipsestorm: named") is None
    assert parse_severity("windeclipsestorm: plain") is None
    assert parse_severity("fogeclipsestorm: shown") is None
    assert parse_severity("misteclipsestorm: named") is None
    assert parse_severity("thundermeteorstorm: plain") is None
    assert parse_severity("stormmeteorstorm: shown") is None
    assert parse_severity("windmeteorstorm: named") is None
    assert parse_severity("fogmeteorstorm: plain") is None
    assert parse_severity("mistmeteorstorm: shown") is None
    assert parse_severity("thundercometstorm: named") is None
    assert parse_severity("stormcometstorm: plain") is None
    assert parse_severity("windcometstorm: shown") is None
    assert parse_severity("fogcometstorm: named") is None
    assert parse_severity("mistaurorastorm: 9") is None
    assert parse_severity("misteclipsestorm: 9") is None
    assert parse_severity("fogcometstorm: 9") is None
    assert parse_severity("mistcometstorm: high") == "high"
    assert parse_severity("fogaurorastorm: critical") == "critical"


def test_severity_bare_mistcometstorm_thundernebulastorm_stormnebulastorm_windnebulastorm_fognebulastorm_mistnebulastorm_thunderquasarstorm_stormquasarstorm_windquasarstorm_fogquasarstorm_mistquasarstorm_thunderpulsarstorm_stormpulsarstorm_windpulsarstorm_fogpulsarstorm_mistpulsarstorm_thundergalaxystorm_stormgalaxystorm_windgalaxystorm_foggalaxystorm_labels():
    # Regression: bare mistcometstorm/thundernebulastorm/stormnebulastorm/windnebulastorm/fognebulastorm/mistnebulastorm/thunderquasarstorm/stormquasarstorm/windquasarstorm/fogquasarstorm/mistquasarstorm/thunderpulsarstorm/stormpulsarstorm/windpulsarstorm/fogpulsarstorm/mistpulsarstorm/thundergalaxystorm/stormgalaxystorm/windgalaxystorm/foggalaxystorm labels recorded no severity;
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistcometstorm: high") == "high"
    assert parse_severity("thundernebulastorm: critical") == "critical"
    assert parse_severity("stormnebulastorm: severe") == "high"
    assert parse_severity("windnebulastorm: medium") == "medium"
    assert parse_severity("fognebulastorm: low") == "low"
    assert parse_severity("mistnebulastorm: moderate") == "moderate"
    assert parse_severity("thunderquasarstorm: high") == "high"
    assert parse_severity("stormquasarstorm: critical") == "critical"
    assert parse_severity("windquasarstorm: severe") == "high"
    assert parse_severity("fogquasarstorm: medium") == "medium"
    assert parse_severity("mistquasarstorm: low") == "low"
    assert parse_severity("thunderpulsarstorm: moderate") == "moderate"
    assert parse_severity("stormpulsarstorm: high") == "high"
    assert parse_severity("windpulsarstorm: critical") == "critical"
    assert parse_severity("fogpulsarstorm: severe") == "high"
    assert parse_severity("mistpulsarstorm: medium") == "medium"
    assert parse_severity("thundergalaxystorm: low") == "low"
    assert parse_severity("stormgalaxystorm: moderate") == "moderate"
    assert parse_severity("windgalaxystorm: high") == "high"
    assert parse_severity("foggalaxystorm: critical") == "critical"
    assert parse_severity("sensitivity mistcometstorm: high") is None
    assert parse_severity("priority mistnebulastorm: high") is None
    assert parse_severity("urgency mistquasarstorm: high") is None
    assert parse_severity("confidence foggalaxystorm: high") is None
    assert parse_severity("likelihood fogpulsarstorm: high") is None
    assert parse_severity("sensitivity stormnebulastorm: high") is None
    assert parse_severity("mistcometstorm: shown") is None
    assert parse_severity("thundernebulastorm: named") is None
    assert parse_severity("stormnebulastorm: plain") is None
    assert parse_severity("windnebulastorm: shown") is None
    assert parse_severity("fognebulastorm: named") is None
    assert parse_severity("mistnebulastorm: plain") is None
    assert parse_severity("thunderquasarstorm: shown") is None
    assert parse_severity("stormquasarstorm: named") is None
    assert parse_severity("windquasarstorm: plain") is None
    assert parse_severity("fogquasarstorm: shown") is None
    assert parse_severity("mistquasarstorm: named") is None
    assert parse_severity("thunderpulsarstorm: plain") is None
    assert parse_severity("stormpulsarstorm: shown") is None
    assert parse_severity("windpulsarstorm: named") is None
    assert parse_severity("fogpulsarstorm: plain") is None
    assert parse_severity("mistpulsarstorm: shown") is None
    assert parse_severity("thundergalaxystorm: named") is None
    assert parse_severity("stormgalaxystorm: plain") is None
    assert parse_severity("windgalaxystorm: shown") is None
    assert parse_severity("foggalaxystorm: named") is None
    assert parse_severity("mistcometstorm: 9") is None
    assert parse_severity("mistquasarstorm: 9") is None
    assert parse_severity("foggalaxystorm: 9") is None
    assert parse_severity("mistgalaxystorm: high") == "high"
    assert parse_severity("fogcometstorm: critical") == "critical"


def test_severity_bare_mistgalaxystorm_thunderasteroidstorm_stormasteroidstorm_windasteroidstorm_fogasteroidstorm_mistasteroidstorm_thunderplanetstorm_stormplanetstorm_windplanetstorm_fogplanetstorm_mistplanetstorm_thunderlunarstorm_stormlunarstorm_windlunarstorm_foglunarstorm_mistlunarstorm_thundersolarstorm_stormsolarstorm_windsolarstorm_fogsolarstorm_labels():
    # Regression: bare mistgalaxystorm/thunderasteroidstorm/stormasteroidstorm/windasteroidstorm/fogasteroidstorm/mistasteroidstorm/thunderplanetstorm/stormplanetstorm/windplanetstorm/fogplanetstorm/mistplanetstorm/thunderlunarstorm/stormlunarstorm/windlunarstorm/foglunarstorm/mistlunarstorm/thundersolarstorm/stormsolarstorm/windsolarstorm/fogsolarstorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistgalaxystorm: high") == "high"
    assert parse_severity("thunderasteroidstorm: critical") == "critical"
    assert parse_severity("stormasteroidstorm: severe") == "high"
    assert parse_severity("windasteroidstorm: medium") == "medium"
    assert parse_severity("fogasteroidstorm: low") == "low"
    assert parse_severity("mistasteroidstorm: moderate") == "moderate"
    assert parse_severity("thunderplanetstorm: high") == "high"
    assert parse_severity("stormplanetstorm: critical") == "critical"
    assert parse_severity("windplanetstorm: severe") == "high"
    assert parse_severity("fogplanetstorm: medium") == "medium"
    assert parse_severity("mistplanetstorm: low") == "low"
    assert parse_severity("thunderlunarstorm: moderate") == "moderate"
    assert parse_severity("stormlunarstorm: high") == "high"
    assert parse_severity("windlunarstorm: critical") == "critical"
    assert parse_severity("foglunarstorm: severe") == "high"
    assert parse_severity("mistlunarstorm: medium") == "medium"
    assert parse_severity("thundersolarstorm: low") == "low"
    assert parse_severity("stormsolarstorm: moderate") == "moderate"
    assert parse_severity("windsolarstorm: high") == "high"
    assert parse_severity("fogsolarstorm: critical") == "critical"
    assert parse_severity("sensitivity mistgalaxystorm: high") is None
    assert parse_severity("priority mistasteroidstorm: high") is None
    assert parse_severity("urgency mistplanetstorm: high") is None
    assert parse_severity("confidence fogsolarstorm: high") is None
    assert parse_severity("likelihood foglunarstorm: high") is None
    assert parse_severity("sensitivity stormasteroidstorm: high") is None
    assert parse_severity("mistgalaxystorm: shown") is None
    assert parse_severity("thunderasteroidstorm: named") is None
    assert parse_severity("stormasteroidstorm: plain") is None
    assert parse_severity("windasteroidstorm: shown") is None
    assert parse_severity("fogasteroidstorm: named") is None
    assert parse_severity("mistasteroidstorm: plain") is None
    assert parse_severity("thunderplanetstorm: shown") is None
    assert parse_severity("stormplanetstorm: named") is None
    assert parse_severity("windplanetstorm: plain") is None
    assert parse_severity("fogplanetstorm: shown") is None
    assert parse_severity("mistplanetstorm: named") is None
    assert parse_severity("thunderlunarstorm: plain") is None
    assert parse_severity("stormlunarstorm: shown") is None
    assert parse_severity("windlunarstorm: named") is None
    assert parse_severity("foglunarstorm: plain") is None
    assert parse_severity("mistlunarstorm: shown") is None
    assert parse_severity("thundersolarstorm: named") is None
    assert parse_severity("stormsolarstorm: plain") is None
    assert parse_severity("windsolarstorm: shown") is None
    assert parse_severity("fogsolarstorm: named") is None
    assert parse_severity("mistgalaxystorm: 9") is None
    assert parse_severity("mistplanetstorm: 9") is None
    assert parse_severity("fogsolarstorm: 9") is None
    assert parse_severity("mistsolarstorm: high") == "high"
    assert parse_severity("foggalaxystorm: critical") == "critical"


def test_severity_bare_mistsolarstorm_thunderstellarstorm_stormstellarstorm_windstellarstorm_fogstellarstorm_miststellarstorm_thundercosmicstorm_stormcosmicstorm_windcosmicstorm_fogcosmicstorm_mistcosmicstorm_thundervoidstorm_stormvoidstorm_windvoidstorm_fogvoidstorm_mistvoidstorm_thunderastralstorm_stormastralstorm_windastralstorm_fogastralstorm_labels():
    # Regression: bare mistsolarstorm/thunderstellarstorm/stormstellarstorm/windstellarstorm/fogstellarstorm/miststellarstorm/thundercosmicstorm/stormcosmicstorm/windcosmicstorm/fogcosmicstorm/mistcosmicstorm/thundervoidstorm/stormvoidstorm/windvoidstorm/fogvoidstorm/mistvoidstorm/thunderastralstorm/stormastralstorm/windastralstorm/fogastralstorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistsolarstorm: high") == "high"
    assert parse_severity("thunderstellarstorm: critical") == "critical"
    assert parse_severity("stormstellarstorm: severe") == "high"
    assert parse_severity("windstellarstorm: medium") == "medium"
    assert parse_severity("fogstellarstorm: low") == "low"
    assert parse_severity("miststellarstorm: moderate") == "moderate"
    assert parse_severity("thundercosmicstorm: high") == "high"
    assert parse_severity("stormcosmicstorm: critical") == "critical"
    assert parse_severity("windcosmicstorm: severe") == "high"
    assert parse_severity("fogcosmicstorm: medium") == "medium"
    assert parse_severity("mistcosmicstorm: low") == "low"
    assert parse_severity("thundervoidstorm: moderate") == "moderate"
    assert parse_severity("stormvoidstorm: high") == "high"
    assert parse_severity("windvoidstorm: critical") == "critical"
    assert parse_severity("fogvoidstorm: severe") == "high"
    assert parse_severity("mistvoidstorm: medium") == "medium"
    assert parse_severity("thunderastralstorm: low") == "low"
    assert parse_severity("stormastralstorm: moderate") == "moderate"
    assert parse_severity("windastralstorm: high") == "high"
    assert parse_severity("fogastralstorm: critical") == "critical"
    assert parse_severity("sensitivity mistsolarstorm: high") is None
    assert parse_severity("priority miststellarstorm: high") is None
    assert parse_severity("urgency mistcosmicstorm: high") is None
    assert parse_severity("confidence fogastralstorm: high") is None
    assert parse_severity("likelihood fogvoidstorm: high") is None
    assert parse_severity("sensitivity stormstellarstorm: high") is None
    assert parse_severity("mistsolarstorm: shown") is None
    assert parse_severity("thunderstellarstorm: named") is None
    assert parse_severity("stormstellarstorm: plain") is None
    assert parse_severity("windstellarstorm: shown") is None
    assert parse_severity("fogstellarstorm: named") is None
    assert parse_severity("miststellarstorm: plain") is None
    assert parse_severity("thundercosmicstorm: shown") is None
    assert parse_severity("stormcosmicstorm: named") is None
    assert parse_severity("windcosmicstorm: plain") is None
    assert parse_severity("fogcosmicstorm: shown") is None
    assert parse_severity("mistcosmicstorm: named") is None
    assert parse_severity("thundervoidstorm: plain") is None
    assert parse_severity("stormvoidstorm: shown") is None
    assert parse_severity("windvoidstorm: named") is None
    assert parse_severity("fogvoidstorm: plain") is None
    assert parse_severity("mistvoidstorm: shown") is None
    assert parse_severity("thunderastralstorm: named") is None
    assert parse_severity("stormastralstorm: plain") is None
    assert parse_severity("windastralstorm: shown") is None
    assert parse_severity("fogastralstorm: named") is None
    assert parse_severity("mistsolarstorm: 9") is None
    assert parse_severity("mistcosmicstorm: 9") is None
    assert parse_severity("fogastralstorm: 9") is None
    assert parse_severity("mistastralstorm: high") == "high"
    assert parse_severity("fogsolarstorm: critical") == "critical"


def test_severity_bare_mistastralstorm_thunderetherealstorm_stormetherealstorm_windetherealstorm_fogetherealstorm_mistetherealstorm_thundercelestialstorm_stormcelestialstorm_windcelestialstorm_fogcelestialstorm_mistcelestialstorm_thundersiderealstorm_stormsiderealstorm_windsiderealstorm_fogsiderealstorm_mistsiderealstorm_thunderempyreanstorm_stormempyreanstorm_windempyreanstorm_fogempyreanstorm_labels():
    # Regression: bare mistastralstorm/thunderetherealstorm/stormetherealstorm/windetherealstorm/fogetherealstorm/mistetherealstorm/thundercelestialstorm/stormcelestialstorm/windcelestialstorm/fogcelestialstorm/mistcelestialstorm/thundersiderealstorm/stormsiderealstorm/windsiderealstorm/fogsiderealstorm/mistsiderealstorm/thunderempyreanstorm/stormempyreanstorm/windempyreanstorm/fogempyreanstorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistastralstorm: high") == "high"
    assert parse_severity("thunderetherealstorm: critical") == "critical"
    assert parse_severity("stormetherealstorm: severe") == "high"
    assert parse_severity("windetherealstorm: medium") == "medium"
    assert parse_severity("fogetherealstorm: low") == "low"
    assert parse_severity("mistetherealstorm: moderate") == "moderate"
    assert parse_severity("thundercelestialstorm: high") == "high"
    assert parse_severity("stormcelestialstorm: critical") == "critical"
    assert parse_severity("windcelestialstorm: severe") == "high"
    assert parse_severity("fogcelestialstorm: medium") == "medium"
    assert parse_severity("mistcelestialstorm: low") == "low"
    assert parse_severity("thundersiderealstorm: moderate") == "moderate"
    assert parse_severity("stormsiderealstorm: high") == "high"
    assert parse_severity("windsiderealstorm: critical") == "critical"
    assert parse_severity("fogsiderealstorm: severe") == "high"
    assert parse_severity("mistsiderealstorm: medium") == "medium"
    assert parse_severity("thunderempyreanstorm: low") == "low"
    assert parse_severity("stormempyreanstorm: moderate") == "moderate"
    assert parse_severity("windempyreanstorm: high") == "high"
    assert parse_severity("fogempyreanstorm: critical") == "critical"
    assert parse_severity("sensitivity mistastralstorm: high") is None
    assert parse_severity("priority mistetherealstorm: high") is None
    assert parse_severity("urgency mistcelestialstorm: high") is None
    assert parse_severity("confidence fogempyreanstorm: high") is None
    assert parse_severity("likelihood windsiderealstorm: high") is None
    assert parse_severity("sensitivity stormetherealstorm: high") is None
    assert parse_severity("mistastralstorm: shown") is None
    assert parse_severity("thunderetherealstorm: named") is None
    assert parse_severity("stormetherealstorm: plain") is None
    assert parse_severity("windetherealstorm: shown") is None
    assert parse_severity("fogetherealstorm: named") is None
    assert parse_severity("mistetherealstorm: plain") is None
    assert parse_severity("thundercelestialstorm: shown") is None
    assert parse_severity("stormcelestialstorm: named") is None
    assert parse_severity("windcelestialstorm: plain") is None
    assert parse_severity("fogcelestialstorm: shown") is None
    assert parse_severity("mistcelestialstorm: named") is None
    assert parse_severity("thundersiderealstorm: plain") is None
    assert parse_severity("stormsiderealstorm: shown") is None
    assert parse_severity("windsiderealstorm: named") is None
    assert parse_severity("fogsiderealstorm: plain") is None
    assert parse_severity("mistsiderealstorm: shown") is None
    assert parse_severity("thunderempyreanstorm: named") is None
    assert parse_severity("stormempyreanstorm: plain") is None
    assert parse_severity("windempyreanstorm: shown") is None
    assert parse_severity("fogempyreanstorm: named") is None
    assert parse_severity("mistastralstorm: 9") is None
    assert parse_severity("mistcelestialstorm: 9") is None
    assert parse_severity("fogempyreanstorm: 9") is None
    assert parse_severity("mistempyreanstorm: high") == "high"
    assert parse_severity("fogastralstorm: critical") == "critical"


def test_severity_bare_mistempyreanstorm_thunderaethericstorm_stormaethericstorm_windaethericstorm_fogaethericstorm_mistaethericstorm_thundersupernalstorm_stormsupernalstorm_windsupernalstorm_fogsupernalstorm_mistsupernalstorm_thunderolympianstorm_stormolympianstorm_windolympianstorm_fogolympianstorm_mistolympianstorm_thunderzenithstorm_stormzenithstorm_windzenithstorm_fogzenithstorm_labels():
    # Regression: bare mistempyreanstorm/thunderaethericstorm/stormaethericstorm/windaethericstorm/fogaethericstorm/mistaethericstorm/thundersupernalstorm/stormsupernalstorm/windsupernalstorm/fogsupernalstorm/mistsupernalstorm/thunderolympianstorm/stormolympianstorm/windolympianstorm/fogolympianstorm/mistolympianstorm/thunderzenithstorm/stormzenithstorm/windzenithstorm/fogzenithstorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistempyreanstorm: high") == "high"
    assert parse_severity("thunderaethericstorm: critical") == "critical"
    assert parse_severity("stormaethericstorm: severe") == "high"
    assert parse_severity("windaethericstorm: medium") == "medium"
    assert parse_severity("fogaethericstorm: low") == "low"
    assert parse_severity("mistaethericstorm: moderate") == "moderate"
    assert parse_severity("thundersupernalstorm: high") == "high"
    assert parse_severity("stormsupernalstorm: critical") == "critical"
    assert parse_severity("windsupernalstorm: severe") == "high"
    assert parse_severity("fogsupernalstorm: medium") == "medium"
    assert parse_severity("mistsupernalstorm: low") == "low"
    assert parse_severity("thunderolympianstorm: moderate") == "moderate"
    assert parse_severity("stormolympianstorm: high") == "high"
    assert parse_severity("windolympianstorm: critical") == "critical"
    assert parse_severity("fogolympianstorm: severe") == "high"
    assert parse_severity("mistolympianstorm: medium") == "medium"
    assert parse_severity("thunderzenithstorm: low") == "low"
    assert parse_severity("stormzenithstorm: moderate") == "moderate"
    assert parse_severity("windzenithstorm: high") == "high"
    assert parse_severity("fogzenithstorm: critical") == "critical"
    assert parse_severity("sensitivity mistempyreanstorm: high") is None
    assert parse_severity("priority mistaethericstorm: high") is None
    assert parse_severity("urgency mistsupernalstorm: high") is None
    assert parse_severity("confidence fogzenithstorm: high") is None
    assert parse_severity("likelihood fogolympianstorm: high") is None
    assert parse_severity("sensitivity stormaethericstorm: high") is None
    assert parse_severity("mistempyreanstorm: shown") is None
    assert parse_severity("thunderaethericstorm: named") is None
    assert parse_severity("stormaethericstorm: plain") is None
    assert parse_severity("windaethericstorm: shown") is None
    assert parse_severity("fogaethericstorm: named") is None
    assert parse_severity("mistaethericstorm: plain") is None
    assert parse_severity("thundersupernalstorm: shown") is None
    assert parse_severity("stormsupernalstorm: named") is None
    assert parse_severity("windsupernalstorm: plain") is None
    assert parse_severity("fogsupernalstorm: shown") is None
    assert parse_severity("mistsupernalstorm: named") is None
    assert parse_severity("thunderolympianstorm: plain") is None
    assert parse_severity("stormolympianstorm: shown") is None
    assert parse_severity("windolympianstorm: named") is None
    assert parse_severity("fogolympianstorm: plain") is None
    assert parse_severity("mistolympianstorm: shown") is None
    assert parse_severity("thunderzenithstorm: named") is None
    assert parse_severity("stormzenithstorm: plain") is None
    assert parse_severity("windzenithstorm: shown") is None
    assert parse_severity("fogzenithstorm: named") is None
    assert parse_severity("mistempyreanstorm: 9") is None
    assert parse_severity("mistsupernalstorm: 9") is None
    assert parse_severity("fogzenithstorm: 9") is None
    assert parse_severity("mistzenithstorm: high") == "high"
    assert parse_severity("fogempyreanstorm: critical") == "critical"


def test_severity_bare_mistzenithstorm_thunderapexstorm_stormapexstorm_windapexstorm_fogapexstorm_mistapexstorm_thundersummitstorm_stormsummitstorm_windsummitstorm_fogsummitstorm_mistsummitstorm_thunderpinnaclestorm_stormpinnaclestorm_windpinnaclestorm_fogpinnaclestorm_mistpinnaclestorm_thunderpeakstorm_stormpeakstorm_windpeakstorm_fogpeakstorm_labels():
    # Regression: bare mistzenithstorm/thunderapexstorm/stormapexstorm/windapexstorm/fogapexstorm/mistapexstorm/thundersummitstorm/stormsummitstorm/windsummitstorm/fogsummitstorm/mistsummitstorm/thunderpinnaclestorm/stormpinnaclestorm/windpinnaclestorm/fogpinnaclestorm/mistpinnaclestorm/thunderpeakstorm/stormpeakstorm/windpeakstorm/fogpeakstorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistzenithstorm: high") == "high"
    assert parse_severity("thunderapexstorm: critical") == "critical"
    assert parse_severity("stormapexstorm: severe") == "high"
    assert parse_severity("windapexstorm: medium") == "medium"
    assert parse_severity("fogapexstorm: low") == "low"
    assert parse_severity("mistapexstorm: moderate") == "moderate"
    assert parse_severity("thundersummitstorm: high") == "high"
    assert parse_severity("stormsummitstorm: critical") == "critical"
    assert parse_severity("windsummitstorm: severe") == "high"
    assert parse_severity("fogsummitstorm: medium") == "medium"
    assert parse_severity("mistsummitstorm: low") == "low"
    assert parse_severity("thunderpinnaclestorm: moderate") == "moderate"
    assert parse_severity("stormpinnaclestorm: high") == "high"
    assert parse_severity("windpinnaclestorm: critical") == "critical"
    assert parse_severity("fogpinnaclestorm: severe") == "high"
    assert parse_severity("mistpinnaclestorm: medium") == "medium"
    assert parse_severity("thunderpeakstorm: low") == "low"
    assert parse_severity("stormpeakstorm: moderate") == "moderate"
    assert parse_severity("windpeakstorm: high") == "high"
    assert parse_severity("fogpeakstorm: critical") == "critical"
    assert parse_severity("sensitivity mistzenithstorm: high") is None
    assert parse_severity("priority mistapexstorm: high") is None
    assert parse_severity("urgency mistsummitstorm: high") is None
    assert parse_severity("confidence fogpeakstorm: high") is None
    assert parse_severity("likelihood mistpinnaclestorm: high") is None
    assert parse_severity("sensitivity stormapexstorm: high") is None
    assert parse_severity("mistzenithstorm: shown") is None
    assert parse_severity("thunderapexstorm: named") is None
    assert parse_severity("stormapexstorm: plain") is None
    assert parse_severity("windapexstorm: shown") is None
    assert parse_severity("fogapexstorm: named") is None
    assert parse_severity("mistapexstorm: plain") is None
    assert parse_severity("thundersummitstorm: shown") is None
    assert parse_severity("stormsummitstorm: named") is None
    assert parse_severity("windsummitstorm: plain") is None
    assert parse_severity("fogsummitstorm: shown") is None
    assert parse_severity("mistsummitstorm: named") is None
    assert parse_severity("thunderpinnaclestorm: plain") is None
    assert parse_severity("stormpinnaclestorm: shown") is None
    assert parse_severity("windpinnaclestorm: named") is None
    assert parse_severity("fogpinnaclestorm: plain") is None
    assert parse_severity("mistpinnaclestorm: shown") is None
    assert parse_severity("thunderpeakstorm: named") is None
    assert parse_severity("stormpeakstorm: plain") is None
    assert parse_severity("windpeakstorm: shown") is None
    assert parse_severity("fogpeakstorm: named") is None
    assert parse_severity("mistzenithstorm: 9") is None
    assert parse_severity("mistsummitstorm: 9") is None
    assert parse_severity("fogpeakstorm: 9") is None
    assert parse_severity("mistpeakstorm: high") == "high"
    assert parse_severity("fogzenithstorm: critical") == "critical"


def test_severity_bare_mistpeakstorm_thunderridgestorm_stormridgestorm_windridgestorm_fogridgestorm_mistridgestorm_thundercliffstorm_stormcliffstorm_windcliffstorm_fogcliffstorm_mistcliffstorm_thundercragstorm_stormcragstorm_windcragstorm_fogcragstorm_mistcragstorm_thunderbluffstorm_stormbluffstorm_windbluffstorm_fogbluffstorm_labels():
    # Regression: bare mistpeakstorm/thunderridgestorm/stormridgestorm/windridgestorm/fogridgestorm/mistridgestorm/thundercliffstorm/stormcliffstorm/windcliffstorm/fogcliffstorm/mistcliffstorm/thundercragstorm/stormcragstorm/windcragstorm/fogcragstorm/mistcragstorm/thunderbluffstorm/stormbluffstorm/windbluffstorm/fogbluffstorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistpeakstorm: high") == "high"
    assert parse_severity("thunderridgestorm: critical") == "critical"
    assert parse_severity("stormridgestorm: severe") == "high"
    assert parse_severity("windridgestorm: medium") == "medium"
    assert parse_severity("fogridgestorm: low") == "low"
    assert parse_severity("mistridgestorm: moderate") == "moderate"
    assert parse_severity("thundercliffstorm: high") == "high"
    assert parse_severity("stormcliffstorm: critical") == "critical"
    assert parse_severity("windcliffstorm: severe") == "high"
    assert parse_severity("fogcliffstorm: medium") == "medium"
    assert parse_severity("mistcliffstorm: low") == "low"
    assert parse_severity("thundercragstorm: moderate") == "moderate"
    assert parse_severity("stormcragstorm: high") == "high"
    assert parse_severity("windcragstorm: critical") == "critical"
    assert parse_severity("fogcragstorm: severe") == "high"
    assert parse_severity("mistcragstorm: medium") == "medium"
    assert parse_severity("thunderbluffstorm: low") == "low"
    assert parse_severity("stormbluffstorm: moderate") == "moderate"
    assert parse_severity("windbluffstorm: high") == "high"
    assert parse_severity("fogbluffstorm: critical") == "critical"
    assert parse_severity("sensitivity mistpeakstorm: high") is None
    assert parse_severity("priority mistridgestorm: high") is None
    assert parse_severity("urgency mistcliffstorm: high") is None
    assert parse_severity("confidence fogbluffstorm: high") is None
    assert parse_severity("likelihood mistcragstorm: high") is None
    assert parse_severity("sensitivity stormridgestorm: high") is None
    assert parse_severity("mistpeakstorm: shown") is None
    assert parse_severity("thunderridgestorm: named") is None
    assert parse_severity("stormridgestorm: plain") is None
    assert parse_severity("windridgestorm: shown") is None
    assert parse_severity("fogridgestorm: named") is None
    assert parse_severity("mistridgestorm: plain") is None
    assert parse_severity("thundercliffstorm: shown") is None
    assert parse_severity("stormcliffstorm: named") is None
    assert parse_severity("windcliffstorm: plain") is None
    assert parse_severity("fogcliffstorm: shown") is None
    assert parse_severity("mistcliffstorm: named") is None
    assert parse_severity("thundercragstorm: plain") is None
    assert parse_severity("stormcragstorm: shown") is None
    assert parse_severity("windcragstorm: named") is None
    assert parse_severity("fogcragstorm: plain") is None
    assert parse_severity("mistcragstorm: shown") is None
    assert parse_severity("thunderbluffstorm: named") is None
    assert parse_severity("stormbluffstorm: plain") is None
    assert parse_severity("windbluffstorm: shown") is None
    assert parse_severity("fogbluffstorm: named") is None
    assert parse_severity("mistpeakstorm: 9") is None
    assert parse_severity("mistcliffstorm: 9") is None
    assert parse_severity("fogbluffstorm: 9") is None
    assert parse_severity("mistbluffstorm: high") == "high"
    assert parse_severity("fogpeakstorm: critical") == "critical"


def test_severity_bare_mistbluffstorm_thunderscarpstorm_stormscarpstorm_windscarpstorm_fogscarpstorm_mistscarpstorm_thunderknollstorm_stormknollstorm_windknollstorm_fogknollstorm_mistknollstorm_thunderdunestorm_stormdunestorm_winddunestorm_fogdunestorm_mistdunestorm_thundermesastorm_stormmesastorm_windmesastorm_fogmesastorm_labels():
    # Regression: bare mistbluffstorm/thunderscarpstorm/stormscarpstorm/windscarpstorm/fogscarpstorm/mistscarpstorm/thunderknollstorm/stormknollstorm/windknollstorm/fogknollstorm/mistknollstorm/thunderdunestorm/stormdunestorm/winddunestorm/fogdunestorm/mistdunestorm/thundermesastorm/stormmesastorm/windmesastorm/fogmesastorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistbluffstorm: high") == "high"
    assert parse_severity("thunderscarpstorm: critical") == "critical"
    assert parse_severity("stormscarpstorm: severe") == "high"
    assert parse_severity("windscarpstorm: medium") == "medium"
    assert parse_severity("fogscarpstorm: low") == "low"
    assert parse_severity("mistscarpstorm: moderate") == "moderate"
    assert parse_severity("thunderknollstorm: high") == "high"
    assert parse_severity("stormknollstorm: critical") == "critical"
    assert parse_severity("windknollstorm: severe") == "high"
    assert parse_severity("fogknollstorm: medium") == "medium"
    assert parse_severity("mistknollstorm: low") == "low"
    assert parse_severity("thunderdunestorm: moderate") == "moderate"
    assert parse_severity("stormdunestorm: high") == "high"
    assert parse_severity("winddunestorm: critical") == "critical"
    assert parse_severity("fogdunestorm: severe") == "high"
    assert parse_severity("mistdunestorm: medium") == "medium"
    assert parse_severity("thundermesastorm: low") == "low"
    assert parse_severity("stormmesastorm: moderate") == "moderate"
    assert parse_severity("windmesastorm: high") == "high"
    assert parse_severity("fogmesastorm: critical") == "critical"
    assert parse_severity("sensitivity mistbluffstorm: high") is None
    assert parse_severity("priority mistscarpstorm: high") is None
    assert parse_severity("urgency mistknollstorm: high") is None
    assert parse_severity("confidence fogmesastorm: high") is None
    assert parse_severity("likelihood mistdunestorm: high") is None
    assert parse_severity("sensitivity stormscarpstorm: high") is None
    assert parse_severity("mistbluffstorm: shown") is None
    assert parse_severity("thunderscarpstorm: named") is None
    assert parse_severity("stormscarpstorm: plain") is None
    assert parse_severity("windscarpstorm: shown") is None
    assert parse_severity("fogscarpstorm: named") is None
    assert parse_severity("mistscarpstorm: plain") is None
    assert parse_severity("thunderknollstorm: shown") is None
    assert parse_severity("stormknollstorm: named") is None
    assert parse_severity("windknollstorm: plain") is None
    assert parse_severity("fogknollstorm: shown") is None
    assert parse_severity("mistknollstorm: named") is None
    assert parse_severity("thunderdunestorm: plain") is None
    assert parse_severity("stormdunestorm: shown") is None
    assert parse_severity("winddunestorm: named") is None
    assert parse_severity("fogdunestorm: plain") is None
    assert parse_severity("mistdunestorm: shown") is None
    assert parse_severity("thundermesastorm: named") is None
    assert parse_severity("stormmesastorm: plain") is None
    assert parse_severity("windmesastorm: shown") is None
    assert parse_severity("fogmesastorm: named") is None
    assert parse_severity("mistbluffstorm: 9") is None
    assert parse_severity("mistknollstorm: 9") is None
    assert parse_severity("fogmesastorm: 9") is None
    assert parse_severity("mistmesastorm: high") == "high"
    assert parse_severity("fogbluffstorm: critical") == "critical"


def test_severity_bare_mistmesastorm_thunderbuttestorm_stormbuttestorm_windbuttestorm_fogbuttestorm_mistbuttestorm_thunderplateaustorm_stormplateaustorm_windplateaustorm_fogplateaustorm_mistplateaustorm_thundercanyonstorm_stormcanyonstorm_windcanyonstorm_fogcanyonstorm_mistcanyonstorm_thundervalleystorm_stormvalleystorm_windvalleystorm_fogvalleystorm_labels():
    # Regression: bare mistmesastorm/thunderbuttestorm/stormbuttestorm/windbuttestorm/fogbuttestorm/mistbuttestorm/thunderplateaustorm/stormplateaustorm/windplateaustorm/fogplateaustorm/mistplateaustorm/thundercanyonstorm/stormcanyonstorm/windcanyonstorm/fogcanyonstorm/mistcanyonstorm/thundervalleystorm/stormvalleystorm/windvalleystorm/fogvalleystorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistmesastorm: high") == "high"
    assert parse_severity("thunderbuttestorm: critical") == "critical"
    assert parse_severity("stormbuttestorm: severe") == "high"
    assert parse_severity("windbuttestorm: medium") == "medium"
    assert parse_severity("fogbuttestorm: low") == "low"
    assert parse_severity("mistbuttestorm: moderate") == "moderate"
    assert parse_severity("thunderplateaustorm: high") == "high"
    assert parse_severity("stormplateaustorm: critical") == "critical"
    assert parse_severity("windplateaustorm: severe") == "high"
    assert parse_severity("fogplateaustorm: medium") == "medium"
    assert parse_severity("mistplateaustorm: low") == "low"
    assert parse_severity("thundercanyonstorm: moderate") == "moderate"
    assert parse_severity("stormcanyonstorm: high") == "high"
    assert parse_severity("windcanyonstorm: critical") == "critical"
    assert parse_severity("fogcanyonstorm: severe") == "high"
    assert parse_severity("mistcanyonstorm: medium") == "medium"
    assert parse_severity("thundervalleystorm: low") == "low"
    assert parse_severity("stormvalleystorm: moderate") == "moderate"
    assert parse_severity("windvalleystorm: high") == "high"
    assert parse_severity("fogvalleystorm: critical") == "critical"
    assert parse_severity("sensitivity mistmesastorm: high") is None
    assert parse_severity("priority mistbuttestorm: high") is None
    assert parse_severity("urgency mistplateaustorm: high") is None
    assert parse_severity("confidence fogvalleystorm: high") is None
    assert parse_severity("likelihood mistcanyonstorm: high") is None
    assert parse_severity("sensitivity stormbuttestorm: high") is None
    assert parse_severity("mistmesastorm: shown") is None
    assert parse_severity("thunderbuttestorm: named") is None
    assert parse_severity("stormbuttestorm: plain") is None
    assert parse_severity("windbuttestorm: shown") is None
    assert parse_severity("fogbuttestorm: named") is None
    assert parse_severity("mistbuttestorm: plain") is None
    assert parse_severity("thunderplateaustorm: shown") is None
    assert parse_severity("stormplateaustorm: named") is None
    assert parse_severity("windplateaustorm: plain") is None
    assert parse_severity("fogplateaustorm: shown") is None
    assert parse_severity("mistplateaustorm: named") is None
    assert parse_severity("thundercanyonstorm: plain") is None
    assert parse_severity("stormcanyonstorm: shown") is None
    assert parse_severity("windcanyonstorm: named") is None
    assert parse_severity("fogcanyonstorm: plain") is None
    assert parse_severity("mistcanyonstorm: shown") is None
    assert parse_severity("thundervalleystorm: named") is None
    assert parse_severity("stormvalleystorm: plain") is None
    assert parse_severity("windvalleystorm: shown") is None
    assert parse_severity("fogvalleystorm: named") is None
    assert parse_severity("mistmesastorm: 9") is None
    assert parse_severity("mistplateaustorm: 9") is None
    assert parse_severity("fogvalleystorm: 9") is None
    assert parse_severity("mistvalleystorm: high") == "high"
    assert parse_severity("fogmesastorm: critical") == "critical"

def test_severity_bare_mistvalleystorm_thundergorgestorm_stormgorgestorm_windgorgestorm_foggorgestorm_mistgorgestorm_thunderravinestorm_stormravinestorm_windravinestorm_fogravinestorm_mistravinestorm_thunderbasinstorm_stormbasinstorm_windbasinstorm_fogbasinstorm_mistbasinstorm_thundergulchstorm_stormgulchstorm_windgulchstorm_foggulchstorm_labels():
    # Regression: bare mistvalleystorm/thundergorgestorm/stormgorgestorm/windgorgestorm/foggorgestorm/mistgorgestorm/thunderravinestorm/stormravinestorm/windravinestorm/fogravinestorm/mistravinestorm/thunderbasinstorm/stormbasinstorm/windbasinstorm/fogbasinstorm/mistbasinstorm/thundergulchstorm/stormgulchstorm/windgulchstorm/foggulchstorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistvalleystorm: high") == "high"
    assert parse_severity("thundergorgestorm: critical") == "critical"
    assert parse_severity("stormgorgestorm: severe") == "high"
    assert parse_severity("windgorgestorm: medium") == "medium"
    assert parse_severity("foggorgestorm: low") == "low"
    assert parse_severity("mistgorgestorm: moderate") == "moderate"
    assert parse_severity("thunderravinestorm: high") == "high"
    assert parse_severity("stormravinestorm: critical") == "critical"
    assert parse_severity("windravinestorm: severe") == "high"
    assert parse_severity("fogravinestorm: medium") == "medium"
    assert parse_severity("mistravinestorm: low") == "low"
    assert parse_severity("thunderbasinstorm: moderate") == "moderate"
    assert parse_severity("stormbasinstorm: high") == "high"
    assert parse_severity("windbasinstorm: critical") == "critical"
    assert parse_severity("fogbasinstorm: severe") == "high"
    assert parse_severity("mistbasinstorm: medium") == "medium"
    assert parse_severity("thundergulchstorm: low") == "low"
    assert parse_severity("stormgulchstorm: moderate") == "moderate"
    assert parse_severity("windgulchstorm: high") == "high"
    assert parse_severity("foggulchstorm: critical") == "critical"
    assert parse_severity("sensitivity mistvalleystorm: high") is None
    assert parse_severity("priority mistgorgestorm: high") is None
    assert parse_severity("urgency mistravinestorm: high") is None
    assert parse_severity("confidence foggulchstorm: high") is None
    assert parse_severity("likelihood mistbasinstorm: high") is None
    assert parse_severity("sensitivity stormgorgestorm: high") is None
    assert parse_severity("mistvalleystorm: shown") is None
    assert parse_severity("thundergorgestorm: named") is None
    assert parse_severity("stormgorgestorm: plain") is None
    assert parse_severity("windgorgestorm: shown") is None
    assert parse_severity("foggorgestorm: named") is None
    assert parse_severity("mistgorgestorm: plain") is None
    assert parse_severity("thunderravinestorm: shown") is None
    assert parse_severity("stormravinestorm: named") is None
    assert parse_severity("windravinestorm: plain") is None
    assert parse_severity("fogravinestorm: shown") is None
    assert parse_severity("mistravinestorm: named") is None
    assert parse_severity("thunderbasinstorm: plain") is None
    assert parse_severity("stormbasinstorm: shown") is None
    assert parse_severity("windbasinstorm: named") is None
    assert parse_severity("fogbasinstorm: plain") is None
    assert parse_severity("mistbasinstorm: shown") is None
    assert parse_severity("thundergulchstorm: named") is None
    assert parse_severity("stormgulchstorm: plain") is None
    assert parse_severity("windgulchstorm: shown") is None
    assert parse_severity("foggulchstorm: named") is None
    assert parse_severity("mistvalleystorm: 9") is None
    assert parse_severity("mistravinestorm: 9") is None
    assert parse_severity("foggulchstorm: 9") is None
    assert parse_severity("mistgulchstorm: high") == "high"
    assert parse_severity("fogvalleystorm: critical") == "critical"

def test_severity_bare_mistgulchstorm_thunderarroyostorm_stormarroyostorm_windarroyostorm_fogarroyostorm_mistarroyostorm_thunderhollowstorm_stormhollowstorm_windhollowstorm_foghollowstorm_misthollowstorm_thunderdellstorm_stormdellstorm_winddellstorm_fogdellstorm_mistdellstorm_thunderglenstorm_stormglenstorm_windglenstorm_fogglenstorm_labels():
    # Regression: bare mistgulchstorm/thunderarroyostorm/stormarroyostorm/windarroyostorm/fogarroyostorm/mistarroyostorm/thunderhollowstorm/stormhollowstorm/windhollowstorm/foghollowstorm/misthollowstorm/thunderdellstorm/stormdellstorm/winddellstorm/fogdellstorm/mistdellstorm/thunderglenstorm/stormglenstorm/windglenstorm/fogglenstorm
    # they now state the level, while other axes / no-level labels state none.
    assert parse_severity("mistgulchstorm: high") == "high"
    assert parse_severity("thunderarroyostorm: critical") == "critical"
    assert parse_severity("stormarroyostorm: severe") == "high"
    assert parse_severity("windarroyostorm: medium") == "medium"
    assert parse_severity("fogarroyostorm: low") == "low"
    assert parse_severity("mistarroyostorm: moderate") == "moderate"
    assert parse_severity("thunderhollowstorm: high") == "high"
    assert parse_severity("stormhollowstorm: critical") == "critical"
    assert parse_severity("windhollowstorm: severe") == "high"
    assert parse_severity("foghollowstorm: medium") == "medium"
    assert parse_severity("misthollowstorm: low") == "low"
    assert parse_severity("thunderdellstorm: moderate") == "moderate"
    assert parse_severity("stormdellstorm: high") == "high"
    assert parse_severity("winddellstorm: critical") == "critical"
    assert parse_severity("fogdellstorm: severe") == "high"
    assert parse_severity("mistdellstorm: medium") == "medium"
    assert parse_severity("thunderglenstorm: low") == "low"
    assert parse_severity("stormglenstorm: moderate") == "moderate"
    assert parse_severity("windglenstorm: high") == "high"
    assert parse_severity("fogglenstorm: critical") == "critical"
    assert parse_severity("sensitivity mistgulchstorm: high") is None
    assert parse_severity("priority mistarroyostorm: high") is None
    assert parse_severity("urgency misthollowstorm: high") is None
    assert parse_severity("confidence fogglenstorm: high") is None
    assert parse_severity("likelihood mistdellstorm: high") is None
    assert parse_severity("sensitivity stormarroyostorm: high") is None
    assert parse_severity("mistgulchstorm: shown") is None
    assert parse_severity("thunderarroyostorm: named") is None
    assert parse_severity("stormarroyostorm: plain") is None
    assert parse_severity("windarroyostorm: shown") is None
    assert parse_severity("fogarroyostorm: named") is None
    assert parse_severity("mistarroyostorm: plain") is None
    assert parse_severity("thunderhollowstorm: shown") is None
    assert parse_severity("stormhollowstorm: named") is None
    assert parse_severity("windhollowstorm: plain") is None
    assert parse_severity("foghollowstorm: shown") is None
    assert parse_severity("misthollowstorm: named") is None
    assert parse_severity("thunderdellstorm: plain") is None
    assert parse_severity("stormdellstorm: shown") is None
    assert parse_severity("winddellstorm: named") is None
    assert parse_severity("fogdellstorm: plain") is None
    assert parse_severity("mistdellstorm: shown") is None
    assert parse_severity("thunderglenstorm: named") is None
    assert parse_severity("stormglenstorm: plain") is None
    assert parse_severity("windglenstorm: shown") is None
    assert parse_severity("fogglenstorm: named") is None
    assert parse_severity("mistgulchstorm: 9") is None
    assert parse_severity("misthollowstorm: 9") is None
    assert parse_severity("fogglenstorm: 9") is None
    assert parse_severity("mistglenstorm: high") is None
    assert parse_severity("fogglenstorm: critical") == "critical"


def test_severity_cvss_score_linking_and_version_forms():
    # Regression: the score spelled out with its linking
    # word ("cvss score of 7.5") recorded no severity, and
    # a version stated before the score word ("cvss 3.1
    # base score 7.5") recorded the version number's band
    # (low) instead of the stated score's (high).
    assert parse_severity("cvss score of 7.5") == "high"
    assert parse_severity("cvss score is 7.5") == "high"
    assert parse_severity("cvss rating of 9.1") == "critical"
    assert parse_severity("cvss base score of 7.5") == "high"
    assert parse_severity("cvss v3.1 score 7.5") == "high"
    assert parse_severity("cvss 3.1 base score 7.5") == "high"
    assert parse_severity("severity score of 7.5") == "high"
    # The bare and colon forms keep their reading, a lone
    # version states no score, and an out-of-range or
    # merely documented score stays unrecorded.
    assert parse_severity("cvss 9.8") == "critical"
    assert parse_severity("cvss: 7.5") == "high"
    assert parse_severity("cvss version 3.1") is None
    assert parse_severity("cvss score of 11") is None
    assert parse_severity("the cvss score is documented") is None
    assert parse_severity("p1 incident") is None


def test_severity_cvss_qualified_and_reversed_score_forms():
    # Regression: the qualified score forms ("cvss temporal
    # score 7.5") and the score stated before its scale
    # ("score of 7.5 on cvss") recorded no severity, and a
    # version stated before a qualified score recorded the
    # version number's band (low) instead of the score's.
    assert parse_severity("cvss temporal score 7.5") == "high"
    assert parse_severity("cvss environmental score 9.1") == "critical"
    assert parse_severity("cvss vector score 7.5") == "high"
    assert parse_severity("cvss temporal score of 7.5") == "high"
    assert parse_severity("cvss environmental score is 4.2") == "medium"
    assert parse_severity("cvss v3.1 temporal score 7.5") == "high"
    assert parse_severity("cvss 3.1 environmental score 9.0") == "critical"
    assert parse_severity("score of 7.5 on cvss") == "high"
    assert parse_severity("a score of 7.5 on the cvss scale") == "high"
    assert parse_severity("rating of 9.1 on cvss") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare temporal score with no scale named, and a lone
    # version stay unrecorded.
    assert parse_severity("cvss temporal score of 11") is None
    assert parse_severity("score of 11 on cvss") is None
    assert parse_severity("the cvss temporal score is documented") is None
    assert parse_severity("temporal score 7.5") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_modified_overall_final_and_severity_forms():
    # Regression: the modified/overall/final qualifiers, the
    # colon and severity spellings, and the qualified score
    # stated before its scale recorded no severity, and a
    # version stated before a qualified score recorded the
    # version number's band instead of the score's.
    assert parse_severity("cvss modified score 7.5") == "high"
    assert parse_severity("cvss overall score 7.5") == "high"
    assert parse_severity("cvss final score 7.5") == "high"
    assert parse_severity("cvss: score 7.5") == "high"
    assert parse_severity("cvss severity 7.5") == "high"
    assert parse_severity("cvss severity score 7.5") == "high"
    assert parse_severity("cvss severity is 7.5") == "high"
    assert parse_severity("base score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 modified score 7.5") == "high"
    assert parse_severity("cvss v3.1 overall score is 9.1") == "critical"
    assert parse_severity("cvss 4.0 final score: 5.0") == "medium"
    # An out-of-range or merely documented qualified score, a
    # bare modified/overall score with no scale named, and a
    # lone version stay unrecorded.
    assert parse_severity("cvss modified score of 11") is None
    assert parse_severity("the cvss final score is documented") is None
    assert parse_severity("modified score 7.5") is None
    assert parse_severity("overall score 7.5") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_adjusted_computed_threat_supplemental_and_bracketed_forms():
    # Regression: the adjusted/computed/threat/supplemental
    # qualifiers, the parenthesised score and the score
    # stated before its scale word recorded no severity, and
    # a version stated before a qualified score recorded the
    # version number's band instead of the score's.
    assert parse_severity("cvss adjusted score 7.5") == "high"
    assert parse_severity("cvss computed score 7.5") == "high"
    assert parse_severity("cvss threat score 7.5") == "high"
    assert parse_severity("cvss supplemental score 7.5") == "high"
    assert parse_severity("cvss score (7.5)") == "high"
    assert parse_severity("cvss score: (9.1)") == "critical"
    assert parse_severity("7.5 cvss score") == "high"
    assert parse_severity("(7.5) cvss score") == "high"
    assert parse_severity("9.1 cvss rating") == "critical"
    assert parse_severity("cvss adjusted severity 7.5") == "high"
    assert parse_severity("cvss 3.1 adjusted score 7.5") == "high"
    assert parse_severity("cvss v4.0 threat score: 9.1") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare adjusted score with no scale named, and a lone
    # version stay unrecorded.
    assert parse_severity("cvss adjusted score of 11") is None
    assert parse_severity("the cvss computed score is documented") is None
    assert parse_severity("adjusted score 7.5") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_normalized_weighted_aggregate_equivalent_and_punctuated_forms():
    # Regression: the normalized/weighted/aggregate/
    # equivalent qualifiers, the dash-separated and
    # bracketed scores, and the point/colon forms stated
    # before their scale recorded no severity, and a
    # version stated before a qualified score recorded the
    # version number's band instead of the score's.
    assert parse_severity("cvss normalized score 7.5") == "high"
    assert parse_severity("cvss weighted score 7.5") == "high"
    assert parse_severity("cvss aggregate score 7.5") == "high"
    assert parse_severity("cvss equivalent score 7.5") == "high"
    assert parse_severity("cvss score - 7.5") == "high"
    assert parse_severity("cvss (7.5)") == "high"
    assert parse_severity("cvss [9.1]") == "critical"
    assert parse_severity("7.5-point cvss score") == "high"
    assert parse_severity("score: 7.5 cvss") == "high"
    assert parse_severity("cvss normalized severity 7.5") == "high"
    assert parse_severity("cvss 3.1 normalized score 7.5") == "high"
    assert parse_severity("cvss v4.0 weighted score: 9.1") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare normalized score with no scale named, and a lone
    # version stay unrecorded.
    assert parse_severity("cvss normalized score of 11") is None
    assert parse_severity("the cvss weighted score is documented") is None
    assert parse_severity("normalized score 7.5") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_scaled_combined_cumulative_composite_and_point_forms():
    # Regression: the scaled/combined/cumulative/composite
    # qualifiers, the space-spelled point form and the
    # dash-separated rating stated before its scale
    # recorded no severity, and a version stated before a
    # qualified score recorded the version number's band
    # instead of the score's.
    assert parse_severity("cvss scaled score 7.5") == "high"
    assert parse_severity("cvss combined score 7.5") == "high"
    assert parse_severity("cvss cumulative score 7.5") == "high"
    assert parse_severity("cvss composite score 7.5") == "high"
    assert parse_severity("7.5 point cvss score") == "high"
    assert parse_severity("7.5 points cvss score") == "high"
    assert parse_severity("rating: 7.5 cvss") == "high"
    assert parse_severity("rating - 7.5 cvss") == "high"
    assert parse_severity("cvss scaled severity 7.5") == "high"
    assert parse_severity("7.5 cvss scaled score") == "high"
    assert parse_severity("cvss 3.1 scaled score 7.5") == "high"
    assert parse_severity("cvss v4.0 combined score: 9.1") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare scaled score with no scale named, a negative
    # rating and a lone version stay unrecorded.
    assert parse_severity("cvss scaled score of 11") is None
    assert parse_severity("the cvss combined score is documented") is None
    assert parse_severity("scaled score 7.5") is None
    assert parse_severity("rating: -7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_derived_residual_inherent_reported_and_fraction_forms():
    # Regression: the derived/residual/inherent/reported
    # qualifiers and the fraction-of-scale form stated
    # before its scale word recorded no severity (or, for
    # the fraction with its score word, the denominator's
    # band), and a version stated before a qualified score
    # recorded the version number's band instead.
    assert parse_severity("cvss derived score 7.5") == "high"
    assert parse_severity("cvss residual score 7.5") == "high"
    assert parse_severity("cvss inherent score 7.5") == "high"
    assert parse_severity("cvss reported score 7.5") == "high"
    assert parse_severity("7.5/10 cvss") == "high"
    assert parse_severity("7.5/10 cvss score") == "high"
    assert parse_severity("cvss derived severity 7.5") == "high"
    assert parse_severity("7.5 cvss derived score") == "high"
    assert parse_severity("derived score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 derived score 7.5") == "high"
    assert parse_severity("cvss v4.0 reported score: 9.1") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare derived score with no scale named, a negative
    # fraction and a lone version stay unrecorded.
    assert parse_severity("cvss derived score of 11") is None
    assert parse_severity("the cvss residual score is documented") is None
    assert parse_severity("derived score 7.5") is None
    assert parse_severity("-7.5/10 cvss") is None
    assert parse_severity("11/10 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_nominal_effective_assessed_observed_and_out_of_forms():
    # Regression: the nominal/effective/assessed/observed
    # qualifiers and the out-of-scale form stated before
    # its scale word recorded no severity (or, for the
    # out-of form with its score word, the denominator's
    # band), and a version stated before a qualified score
    # recorded the version number's band instead.
    assert parse_severity("cvss nominal score 7.5") == "high"
    assert parse_severity("cvss effective score 7.5") == "high"
    assert parse_severity("cvss assessed score 7.5") == "high"
    assert parse_severity("cvss observed score 7.5") == "high"
    assert parse_severity("7.5 out of 10 cvss") == "high"
    assert parse_severity("7.5 out of 10 cvss score") == "high"
    assert parse_severity("score 7.5 out of 10 cvss") == "high"
    assert parse_severity("cvss nominal severity 7.5") == "high"
    assert parse_severity("7.5 cvss nominal score") == "high"
    assert parse_severity("nominal score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 nominal score 7.5") == "high"
    assert parse_severity("cvss v4.0 observed score: 9.1") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare nominal score with no scale named, a negative or
    # out-of-scale out-of form and a lone version stay
    # unrecorded.
    assert parse_severity("cvss nominal score of 11") is None
    assert parse_severity("the cvss effective score is documented") is None
    assert parse_severity("nominal score 7.5") is None
    assert parse_severity("-7.5 out of 10 cvss") is None
    assert parse_severity("11 out of 10 cvss") is None
    assert parse_severity("7.5 out of 100 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_stated_recorded_estimated_projected_and_on_scale_forms():
    # Regression: the stated/recorded/estimated/projected
    # qualifiers, the fraction stated on its scale and the
    # points stated out of its scale recorded no severity
    # (or, for the points form with its score word, the
    # denominator's band), and a version stated before a
    # qualified score recorded the version number's band
    # instead.
    assert parse_severity("cvss stated score 7.5") == "high"
    assert parse_severity("cvss recorded score 7.5") == "high"
    assert parse_severity("cvss estimated score 7.5") == "high"
    assert parse_severity("cvss projected score 7.5") == "high"
    assert parse_severity("7.5/10 on cvss") == "high"
    assert parse_severity("7.5 points out of 10 cvss") == "high"
    assert parse_severity("7.5/10 on cvss score") == "high"
    assert parse_severity("7.5 points out of 10 cvss score") == "high"
    assert parse_severity("score 7.5/10 on cvss") == "high"
    assert parse_severity("cvss stated severity 7.5") == "high"
    assert parse_severity("7.5 cvss stated score") == "high"
    assert parse_severity("stated score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 stated score 7.5") == "high"
    assert parse_severity("cvss v4.0 projected score: 9.1") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare stated score with no scale named, a negative or
    # out-of-scale fraction or points form (even with its
    # score word) and a lone version stay unrecorded.
    assert parse_severity("cvss stated score of 11") is None
    assert parse_severity("the cvss recorded score is documented") is None
    assert parse_severity("stated score 7.5") is None
    assert parse_severity("-7.5/10 on cvss") is None
    assert parse_severity("-7.5/10 on cvss score") is None
    assert parse_severity("11/10 on cvss") is None
    assert parse_severity("7.5/100 on cvss") is None
    assert parse_severity("-7.5 points out of 10 cvss") is None
    assert parse_severity("-7.5 points out of 10 cvss score") is None
    assert parse_severity("11 points out of 10 cvss") is None
    assert parse_severity("7.5 points out of 100 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_declared_published_assigned_listed_and_on_scale_forms():
    # Regression: the declared/published/assigned/listed/
    # official/certified/validated/verified qualifiers, the
    # score stated out of its scale on the scale word, the
    # points stated on the scale word and the point score
    # stated on the scale word recorded no severity, and a
    # version stated before a qualified score recorded the
    # version number's band instead.
    assert parse_severity("cvss declared score 7.5") == "high"
    assert parse_severity("cvss published score 7.5") == "high"
    assert parse_severity("cvss assigned score 7.5") == "high"
    assert parse_severity("cvss listed score 7.5") == "high"
    assert parse_severity("cvss official score 7.5") == "high"
    assert parse_severity("cvss certified score 7.5") == "high"
    assert parse_severity("cvss validated score 7.5") == "high"
    assert parse_severity("cvss verified score 7.5") == "high"
    assert parse_severity("7.5 out of 10 on cvss") == "high"
    assert parse_severity("7.5 points on cvss") == "high"
    assert parse_severity("7.5-point score on cvss") == "high"
    assert parse_severity("7.5 out of 10 on cvss score") == "high"
    assert parse_severity("7.5 points on cvss score") == "high"
    assert parse_severity("7.5 point score on cvss") == "high"
    assert parse_severity("score 7.5 out of 10 on cvss") == "high"
    assert parse_severity("cvss declared severity 7.5") == "high"
    assert parse_severity("7.5 cvss declared score") == "high"
    assert parse_severity("declared score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 declared score 7.5") == "high"
    assert parse_severity("cvss v4.0 verified score: 9.1") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare declared score with no scale named, a negative or
    # out-of-scale out-of, points or point-score form (even
    # with its score word) and a lone version stay unrecorded.
    assert parse_severity("cvss declared score of 11") is None
    assert parse_severity("the cvss published score is documented") is None
    assert parse_severity("declared score 7.5") is None
    assert parse_severity("-7.5 out of 10 on cvss") is None
    assert parse_severity("-7.5 out of 10 on cvss score") is None
    assert parse_severity("11 out of 10 on cvss") is None
    assert parse_severity("7.5 out of 100 on cvss") is None
    assert parse_severity("-7.5 points on cvss") is None
    assert parse_severity("-7.5 points on cvss score") is None
    assert parse_severity("11 points on cvss") is None
    assert parse_severity("-7.5-point score on cvss") is None
    assert parse_severity("11-point score on cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_confirmed_approved_accepted_endorsed_and_in_scale_forms():
    # Regression: the confirmed/approved/accepted/endorsed/
    # attested/audited/reviewed/checked/registered/filed/
    # disclosed/announced qualifiers, the score stated out of
    # its scale in the scale word, the points stated in the
    # scale word, the score stated on the scale itself and
    # the points stated after the scale word recorded no
    # severity, and a version stated before a qualified score
    # recorded the version number's band instead.
    assert parse_severity("cvss confirmed score 7.5") == "high"
    assert parse_severity("cvss approved score 7.5") == "high"
    assert parse_severity("cvss accepted score 7.5") == "high"
    assert parse_severity("cvss endorsed score 7.5") == "high"
    assert parse_severity("cvss attested score 7.5") == "high"
    assert parse_severity("cvss audited score 7.5") == "high"
    assert parse_severity("cvss reviewed score 7.5") == "high"
    assert parse_severity("cvss checked score 7.5") == "high"
    assert parse_severity("cvss registered score 7.5") == "high"
    assert parse_severity("cvss filed score 7.5") == "high"
    assert parse_severity("cvss disclosed score 7.5") == "high"
    assert parse_severity("cvss announced score 7.5") == "high"
    assert parse_severity("7.5 out of 10 in cvss") == "high"
    assert parse_severity("7.5 points in cvss") == "high"
    assert parse_severity("7.5 on the cvss scale") == "high"
    assert parse_severity("7.5 cvss points") == "high"
    assert parse_severity("7.5 out of 10 in cvss score") == "high"
    assert parse_severity("7.5 points in cvss score") == "high"
    assert parse_severity("score 7.5 out of 10 in cvss") == "high"
    assert parse_severity("cvss confirmed severity 7.5") == "high"
    assert parse_severity("7.5 cvss confirmed score") == "high"
    assert parse_severity("confirmed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 confirmed score 7.5") == "high"
    assert parse_severity("cvss v4.0 announced score: 9.1") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare confirmed score with no scale named, a negative or
    # out-of-scale in, on-scale or points form (even with its
    # score word) and a lone version stay unrecorded.
    assert parse_severity("cvss confirmed score of 11") is None
    assert parse_severity("the cvss confirmed score is documented") is None
    assert parse_severity("confirmed score 7.5") is None
    assert parse_severity("-7.5 out of 10 in cvss") is None
    assert parse_severity("-7.5 out of 10 in cvss score") is None
    assert parse_severity("11 out of 10 in cvss") is None
    assert parse_severity("7.5 out of 100 in cvss") is None
    assert parse_severity("-7.5 points in cvss") is None
    assert parse_severity("-7.5 points in cvss score") is None
    assert parse_severity("11 points in cvss") is None
    assert parse_severity("-7.5 on the cvss scale") is None
    assert parse_severity("11 on the cvss scale") is None
    assert parse_severity("-7.5 cvss points") is None
    assert parse_severity("-7.5 cvss points score") is None
    assert parse_severity("11 cvss points") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_noted_marked_flagged_graded_and_in_scale_forms():
    # Regression: the noted/marked/flagged/graded/ranked/
    # rated/scored/measured/calculated/determined/
    # established/identified/specified/given/provided/shown/
    # indicated/submitted/entered/logged qualifiers, the
    # score stated in the scale word, the fraction stated in
    # the scale word, the score stated within, under, by,
    # per or via the scale word and the score stated
    # according to the scale word recorded no severity, and
    # a version stated before a qualified score recorded the
    # version number's band instead.
    assert parse_severity("cvss noted score 7.5") == "high"
    assert parse_severity("cvss marked score 7.5") == "high"
    assert parse_severity("cvss flagged score 7.5") == "high"
    assert parse_severity("cvss graded score 7.5") == "high"
    assert parse_severity("cvss ranked score 7.5") == "high"
    assert parse_severity("cvss rated score 7.5") == "high"
    assert parse_severity("cvss scored score 7.5") == "high"
    assert parse_severity("cvss measured score 7.5") == "high"
    assert parse_severity("cvss calculated score 7.5") == "high"
    assert parse_severity("cvss determined score 7.5") == "high"
    assert parse_severity("cvss established score 7.5") == "high"
    assert parse_severity("cvss identified score 7.5") == "high"
    assert parse_severity("cvss specified score 7.5") == "high"
    assert parse_severity("cvss given score 7.5") == "high"
    assert parse_severity("cvss provided score 7.5") == "high"
    assert parse_severity("cvss shown score 7.5") == "high"
    assert parse_severity("cvss indicated score 7.5") == "high"
    assert parse_severity("cvss submitted score 7.5") == "high"
    assert parse_severity("cvss entered score 7.5") == "high"
    assert parse_severity("cvss logged score 7.5") == "high"
    assert parse_severity("noted cvss score 7.5") == "high"
    assert parse_severity("7.5 in cvss") == "high"
    assert parse_severity("7.5/10 in cvss") == "high"
    assert parse_severity("7.5 within cvss") == "high"
    assert parse_severity("7.5 under cvss") == "high"
    assert parse_severity("7.5 by cvss") == "high"
    assert parse_severity("7.5 per cvss") == "high"
    assert parse_severity("7.5 via cvss") == "high"
    assert parse_severity("7.5 according to cvss") == "high"
    assert parse_severity("7.5 in cvss score") == "high"
    assert parse_severity("7.5/10 in cvss score") == "high"
    assert parse_severity("score 7.5 in cvss") == "high"
    assert parse_severity("cvss noted severity 7.5") == "high"
    assert parse_severity("7.5 cvss noted score") == "high"
    assert parse_severity("noted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 noted score 7.5") == "high"
    assert parse_severity("cvss v4.0 logged score: 9.1") == "critical"
    # An out-of-range or merely documented qualified score, a
    # bare noted score with no scale named, a negative or
    # out-of-scale in, within, under, by, per, via or
    # according-to form (even with its score word, and the
    # fraction denominator is not itself the score) and a
    # lone version stay unrecorded.
    assert parse_severity("cvss noted score of 11") is None
    assert parse_severity("the cvss noted score is documented") is None
    assert parse_severity("noted score 7.5") is None
    assert parse_severity("-7.5 in cvss") is None
    assert parse_severity("-7.5 in cvss score") is None
    assert parse_severity("11 in cvss") is None
    assert parse_severity("-7.5/10 in cvss") is None
    assert parse_severity("-7.5 out of 10 in cvss") is None
    assert parse_severity("-7.5 out of 10 within cvss") is None
    assert parse_severity("-7.5 out of 10 according to cvss") is None
    assert parse_severity("11/10 in cvss") is None
    assert parse_severity("7.5/100 in cvss") is None
    assert parse_severity("-7.5 within cvss") is None
    assert parse_severity("11 within cvss") is None
    assert parse_severity("-7.5 under cvss") is None
    assert parse_severity("11 under cvss") is None
    assert parse_severity("-7.5 by cvss") is None
    assert parse_severity("11 by cvss") is None
    assert parse_severity("-7.5 per cvss") is None
    assert parse_severity("11 per cvss") is None
    assert parse_severity("-7.5 via cvss") is None
    assert parse_severity("11 via cvss") is None
    assert parse_severity("-7.5 according to cvss") is None
    assert parse_severity("11 according to cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_taken_held_kept_seen_and_through_scale_forms():
    # Regression: the taken/held/kept/seen/found/deemed/
    # considered/regarded/viewed/treated/described/
    # characterized/classified/categorized/grouped/placed/
    # put/set/fixed/decided/resolved/concluded/inferred/
    # deduced qualifiers, the score stated through, from,
    # with, as, for, against or using the scale word, the
    # score stated based on or in terms of the scale word
    # and the score stated out of the scale word itself
    # recorded no severity, and a version stated before a
    # qualified score recorded the version number's band
    # instead.
    assert parse_severity("cvss taken score 7.5") == "high"
    assert parse_severity("cvss held score 7.5") == "high"
    assert parse_severity("cvss kept score 7.5") == "high"
    assert parse_severity("cvss seen score 7.5") == "high"
    assert parse_severity("cvss found score 7.5") == "high"
    assert parse_severity("cvss deemed score 7.5") == "high"
    assert parse_severity("cvss considered score 7.5") == "high"
    assert parse_severity("cvss regarded score 7.5") == "high"
    assert parse_severity("cvss viewed score 7.5") == "high"
    assert parse_severity("cvss treated score 7.5") == "high"
    assert parse_severity("cvss described score 7.5") == "high"
    assert parse_severity("cvss characterized score 7.5") == "high"
    assert parse_severity("cvss classified score 7.5") == "high"
    assert parse_severity("cvss categorized score 7.5") == "high"
    assert parse_severity("cvss grouped score 7.5") == "high"
    assert parse_severity("cvss placed score 7.5") == "high"
    assert parse_severity("cvss put score 7.5") == "high"
    assert parse_severity("cvss set score 7.5") == "high"
    assert parse_severity("cvss fixed score 7.5") == "high"
    assert parse_severity("cvss decided score 7.5") == "high"
    assert parse_severity("cvss resolved score 7.5") == "high"
    assert parse_severity("cvss concluded score 7.5") == "high"
    assert parse_severity("cvss inferred score 7.5") == "high"
    assert parse_severity("cvss deduced score 7.5") == "high"
    assert parse_severity("7.5 through cvss") == "high"
    assert parse_severity("7.5 from cvss") == "high"
    assert parse_severity("7.5 with cvss") == "high"
    assert parse_severity("7.5 as cvss") == "high"
    assert parse_severity("7.5 for cvss") == "high"
    assert parse_severity("7.5 against cvss") == "high"
    assert parse_severity("7.5 using cvss") == "high"
    assert parse_severity("7.5 based on cvss") == "high"
    assert parse_severity("7.5 in terms of cvss") == "high"
    assert parse_severity("7.5 out of cvss") == "high"
    assert parse_severity("7.5 through cvss score") == "high"
    assert parse_severity("score 7.5 through cvss") == "high"
    assert parse_severity("cvss taken severity 7.5") == "high"
    assert parse_severity("7.5 cvss taken score") == "high"
    assert parse_severity("taken score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 taken score 7.5") == "high"
    assert parse_severity("cvss v4.0 deduced score: 9.1") == "critical"
    # The fraction and out-of-ten forms stated through or
    # based on the scale word state the numerator's band:
    # the denominator after "/" or "of" is not itself the
    # score.
    assert parse_severity("7.5/10 through cvss") == "high"
    assert parse_severity("7.5 out of 10 through cvss") == "high"
    assert parse_severity("7.5/10 based on cvss") == "high"
    assert parse_severity("7.5 out of 10 based on cvss") == "high"
    assert parse_severity("7.5 out of 10 cvss") == "high"
    # An out-of-range or merely documented qualified score,
    # a bare taken score with no scale named, a negative
    # or out-of-scale through, from, with, as, for,
    # against, using, based-on, in-terms-of or out-of form
    # (even with its score word, and the fraction
    # denominator is not itself the score) and a lone
    # version stay unrecorded.
    assert parse_severity("cvss taken score of 11") is None
    assert parse_severity("the cvss taken score is documented") is None
    assert parse_severity("taken score 7.5") is None
    assert parse_severity("-7.5 through cvss") is None
    assert parse_severity("-7.5 through cvss score") is None
    assert parse_severity("11 through cvss") is None
    assert parse_severity("-7.5 from cvss") is None
    assert parse_severity("11 from cvss") is None
    assert parse_severity("-7.5 with cvss") is None
    assert parse_severity("11 with cvss") is None
    assert parse_severity("-7.5 as cvss") is None
    assert parse_severity("11 as cvss") is None
    assert parse_severity("-7.5 for cvss") is None
    assert parse_severity("11 for cvss") is None
    assert parse_severity("-7.5 against cvss") is None
    assert parse_severity("11 against cvss") is None
    assert parse_severity("-7.5 using cvss") is None
    assert parse_severity("11 using cvss") is None
    assert parse_severity("-7.5 based on cvss") is None
    assert parse_severity("11 based on cvss") is None
    assert parse_severity("-7.5 in terms of cvss") is None
    assert parse_severity("11 in terms of cvss") is None
    assert parse_severity("-7.5 out of cvss") is None
    assert parse_severity("-7.5 out of cvss score") is None
    assert parse_severity("11 out of cvss") is None
    assert parse_severity("-7.5/10 through cvss") is None
    assert parse_severity("-7.5 out of 10 through cvss") is None
    assert parse_severity("7.5/100 through cvss") is None
    assert parse_severity("7.5 out of 100 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_severity_cvss_called_named_termed_dubbed_and_along_scale_forms():
    # Regression: the called/named/termed/dubbed/labelled/
    # labeled/styled/titled/headed/captioned/worded/phrased/
    # framed/cast/rendered/made/turned/become/gotten/borne/
    # carried/worn qualifiers, the score stated along,
    # alongside, beside, near, around, about, over, above,
    # below, beneath, behind, beyond, relative to, compared
    # to, versus, vs, unto, upon, onto, toward, towards,
    # among, amongst, amid, throughout, across, past, before
    # or after the scale word, the score stated on a scale
    # of the scale word and the score stated out of a
    # possible scale word recorded no severity, and a
    # version stated before a qualified score recorded the
    # version number's band instead.
    assert parse_severity("cvss called score 7.5") == "high"
    assert parse_severity("cvss named score 7.5") == "high"
    assert parse_severity("cvss termed score 7.5") == "high"
    assert parse_severity("cvss dubbed score 7.5") == "high"
    assert parse_severity("cvss labelled score 7.5") == "high"
    assert parse_severity("cvss labeled score 7.5") == "high"
    assert parse_severity("cvss styled score 7.5") == "high"
    assert parse_severity("cvss titled score 7.5") == "high"
    assert parse_severity("cvss headed score 7.5") == "high"
    assert parse_severity("cvss captioned score 7.5") == "high"
    assert parse_severity("cvss worded score 7.5") == "high"
    assert parse_severity("cvss phrased score 7.5") == "high"
    assert parse_severity("cvss framed score 7.5") == "high"
    assert parse_severity("cvss cast score 7.5") == "high"
    assert parse_severity("cvss rendered score 7.5") == "high"
    assert parse_severity("cvss made score 7.5") == "high"
    assert parse_severity("cvss turned score 7.5") == "high"
    assert parse_severity("cvss become score 7.5") == "high"
    assert parse_severity("cvss gotten score 7.5") == "high"
    assert parse_severity("cvss borne score 7.5") == "high"
    assert parse_severity("cvss carried score 7.5") == "high"
    assert parse_severity("cvss worn score 7.5") == "high"
    assert parse_severity("7.5 along cvss") == "high"
    assert parse_severity("7.5 alongside cvss") == "high"
    assert parse_severity("7.5 beside cvss") == "high"
    assert parse_severity("7.5 near cvss") == "high"
    assert parse_severity("7.5 around cvss") == "high"
    assert parse_severity("7.5 about cvss") == "high"
    assert parse_severity("7.5 over cvss") == "high"
    assert parse_severity("7.5 above cvss") == "high"
    assert parse_severity("7.5 below cvss") == "high"
    assert parse_severity("7.5 beneath cvss") == "high"
    assert parse_severity("7.5 behind cvss") == "high"
    assert parse_severity("7.5 beyond cvss") == "high"
    assert parse_severity("7.5 relative to cvss") == "high"
    assert parse_severity("7.5 compared to cvss") == "high"
    assert parse_severity("7.5 versus cvss") == "high"
    assert parse_severity("7.5 vs cvss") == "high"
    assert parse_severity("7.5 unto cvss") == "high"
    assert parse_severity("7.5 upon cvss") == "high"
    assert parse_severity("7.5 onto cvss") == "high"
    assert parse_severity("7.5 toward cvss") == "high"
    assert parse_severity("7.5 towards cvss") == "high"
    assert parse_severity("7.5 among cvss") == "high"
    assert parse_severity("7.5 amongst cvss") == "high"
    assert parse_severity("7.5 amid cvss") == "high"
    assert parse_severity("7.5 throughout cvss") == "high"
    assert parse_severity("7.5 across cvss") == "high"
    assert parse_severity("7.5 past cvss") == "high"
    assert parse_severity("7.5 before cvss") == "high"
    assert parse_severity("7.5 after cvss") == "high"
    assert parse_severity("7.5 on a scale of cvss") == "high"
    assert parse_severity("7.5 on the scale of cvss") == "high"
    assert parse_severity("7.5 out of a possible cvss") == "high"
    assert parse_severity("7.5 out of a possible 10 cvss") == "high"
    assert parse_severity("7.5 along cvss score") == "high"
    assert parse_severity("score 7.5 along cvss") == "high"
    assert parse_severity("cvss called severity 7.5") == "high"
    assert parse_severity("7.5 cvss called score") == "high"
    assert parse_severity("called score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 called score 7.5") == "high"
    assert parse_severity("cvss v4.0 worn score: 9.1") == "critical"
    # The fraction and out-of-ten forms stated along or on
    # a scale of the scale word state the numerator's band:
    # the denominator after "/" or "of" is not itself the
    # score.
    assert parse_severity("7.5/10 along cvss") == "high"
    assert parse_severity("7.5 out of 10 along cvss") == "high"
    assert parse_severity("7.5/10 on a scale of cvss") == "high"
    # An out-of-range or merely documented qualified score,
    # a bare called score with no scale named, a negative
    # or out-of-scale along-scale, on-a-scale-of or
    # out-of-a-possible form (even with its score word, and
    # the fraction denominator is not itself the score) and
    # a lone version stay unrecorded.
    assert parse_severity("cvss called score of 11") is None
    assert parse_severity("the cvss called score is documented") is None
    assert parse_severity("called score 7.5") is None
    assert parse_severity("-7.5 along cvss") is None
    assert parse_severity("11 along cvss") is None
    assert parse_severity("-7.5 alongside cvss") is None
    assert parse_severity("11 alongside cvss") is None
    assert parse_severity("-7.5 beside cvss") is None
    assert parse_severity("11 beside cvss") is None
    assert parse_severity("-7.5 near cvss") is None
    assert parse_severity("11 near cvss") is None
    assert parse_severity("-7.5 around cvss") is None
    assert parse_severity("11 around cvss") is None
    assert parse_severity("-7.5 about cvss") is None
    assert parse_severity("11 about cvss") is None
    assert parse_severity("-7.5 over cvss") is None
    assert parse_severity("11 over cvss") is None
    assert parse_severity("-7.5 above cvss") is None
    assert parse_severity("11 above cvss") is None
    assert parse_severity("-7.5 below cvss") is None
    assert parse_severity("11 below cvss") is None
    assert parse_severity("-7.5 beneath cvss") is None
    assert parse_severity("11 beneath cvss") is None
    assert parse_severity("-7.5 behind cvss") is None
    assert parse_severity("11 behind cvss") is None
    assert parse_severity("-7.5 beyond cvss") is None
    assert parse_severity("11 beyond cvss") is None
    assert parse_severity("-7.5 relative to cvss") is None
    assert parse_severity("11 relative to cvss") is None
    assert parse_severity("-7.5 compared to cvss") is None
    assert parse_severity("11 compared to cvss") is None
    assert parse_severity("-7.5 versus cvss") is None
    assert parse_severity("11 versus cvss") is None
    assert parse_severity("-7.5 vs cvss") is None
    assert parse_severity("11 vs cvss") is None
    assert parse_severity("-7.5 unto cvss") is None
    assert parse_severity("11 unto cvss") is None
    assert parse_severity("-7.5 upon cvss") is None
    assert parse_severity("11 upon cvss") is None
    assert parse_severity("-7.5 onto cvss") is None
    assert parse_severity("11 onto cvss") is None
    assert parse_severity("-7.5 toward cvss") is None
    assert parse_severity("11 toward cvss") is None
    assert parse_severity("-7.5 towards cvss") is None
    assert parse_severity("11 towards cvss") is None
    assert parse_severity("-7.5 among cvss") is None
    assert parse_severity("11 among cvss") is None
    assert parse_severity("-7.5 amongst cvss") is None
    assert parse_severity("11 amongst cvss") is None
    assert parse_severity("-7.5 amid cvss") is None
    assert parse_severity("11 amid cvss") is None
    assert parse_severity("-7.5 throughout cvss") is None
    assert parse_severity("11 throughout cvss") is None
    assert parse_severity("-7.5 across cvss") is None
    assert parse_severity("11 across cvss") is None
    assert parse_severity("-7.5 past cvss") is None
    assert parse_severity("11 past cvss") is None
    assert parse_severity("-7.5 before cvss") is None
    assert parse_severity("11 before cvss") is None
    assert parse_severity("-7.5 after cvss") is None
    assert parse_severity("11 after cvss") is None
    assert parse_severity("-7.5 on a scale of cvss") is None
    assert parse_severity("11 on a scale of cvss") is None
    assert parse_severity("-7.5 out of a possible cvss") is None
    assert parse_severity("11 out of a possible cvss") is None
    assert parse_severity("-7.5/10 along cvss") is None
    assert parse_severity("-7.5 out of 10 along cvss") is None
    assert parse_severity("7.5/100 along cvss") is None
    assert parse_severity("7.5 out of 100 along cvss") is None
    assert parse_severity("7.5 out of a possible 100 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_uttered_spoken_voiced_expressed_score_forms():
    # Regression: the uttered, spoken, voiced, expressed,
    # articulated, enunciated, pronounced, whispered,
    # shouted, murmured, recited, narrated, relayed,
    # conveyed, communicated, transmitted, broadcast,
    # aired, posted, shared, distributed, circulated,
    # issued, released, launched, unveiled, revealed,
    # exposed, uncovered, unearthed, discovered, detected,
    # spotted, noticed, witnessed, perceived, sensed, felt,
    # heard and listened qualifiers, the score stated
    # underneath, atop, astride, barring, besides, between,
    # concerning, considering, despite, during, except,
    # excluding, following, inside, into, like, minus,
    # opposite, outside, pending, plus, regarding,
    # respecting, round, since, till, until, unlike or
    # without the scale word, the score on a scale named by
    # the scale word and the score out of ten before the
    # scale word recorded no severity, and a version stated
    # first recorded the version number's band instead.
    assert parse_severity("cvss uttered score 7.5") == "high"
    assert parse_severity("cvss spoken score 7.5") == "high"
    assert parse_severity("cvss voiced score 7.5") == "high"
    assert parse_severity("cvss expressed score 7.5") == "high"
    assert parse_severity("cvss articulated score 7.5") == "high"
    assert parse_severity("cvss enunciated score 7.5") == "high"
    assert parse_severity("cvss pronounced score 7.5") == "high"
    assert parse_severity("cvss whispered score 7.5") == "high"
    assert parse_severity("cvss shouted score 7.5") == "high"
    assert parse_severity("cvss murmured score 7.5") == "high"
    assert parse_severity("cvss recited score 7.5") == "high"
    assert parse_severity("cvss narrated score 7.5") == "high"
    assert parse_severity("cvss relayed score 7.5") == "high"
    assert parse_severity("cvss conveyed score 7.5") == "high"
    assert parse_severity("cvss communicated score 7.5") == "high"
    assert parse_severity("cvss transmitted score 7.5") == "high"
    assert parse_severity("cvss broadcast score 7.5") == "high"
    assert parse_severity("cvss aired score 7.5") == "high"
    assert parse_severity("cvss posted score 7.5") == "high"
    assert parse_severity("cvss shared score 7.5") == "high"
    assert parse_severity("cvss distributed score 7.5") == "high"
    assert parse_severity("cvss circulated score 7.5") == "high"
    assert parse_severity("cvss issued score 7.5") == "high"
    assert parse_severity("cvss released score 7.5") == "high"
    assert parse_severity("cvss launched score 7.5") == "high"
    assert parse_severity("cvss unveiled score 7.5") == "high"
    assert parse_severity("cvss revealed score 7.5") == "high"
    assert parse_severity("cvss exposed score 7.5") == "high"
    assert parse_severity("cvss uncovered score 7.5") == "high"
    assert parse_severity("cvss unearthed score 7.5") == "high"
    assert parse_severity("cvss discovered score 7.5") == "high"
    assert parse_severity("cvss detected score 7.5") == "high"
    assert parse_severity("cvss spotted score 7.5") == "high"
    assert parse_severity("cvss noticed score 7.5") == "high"
    assert parse_severity("cvss witnessed score 7.5") == "high"
    assert parse_severity("cvss perceived score 7.5") == "high"
    assert parse_severity("cvss sensed score 7.5") == "high"
    assert parse_severity("cvss felt score 7.5") == "high"
    assert parse_severity("cvss heard score 7.5") == "high"
    assert parse_severity("cvss listened score 7.5") == "high"
    assert parse_severity("cvss listened score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 uttered score 7.5") == "high"
    assert parse_severity("7.5 cvss uttered score") == "high"
    assert parse_severity("uttered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 spoken score 7.5") == "high"
    assert parse_severity("7.5 cvss spoken score") == "high"
    assert parse_severity("spoken score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 voiced score 7.5") == "high"
    assert parse_severity("7.5 cvss voiced score") == "high"
    assert parse_severity("voiced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 expressed score 7.5") == "high"
    assert parse_severity("7.5 cvss expressed score") == "high"
    assert parse_severity("expressed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 articulated score 7.5") == "high"
    assert parse_severity("7.5 cvss articulated score") == "high"
    assert parse_severity("articulated score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 enunciated score 7.5") == "high"
    assert parse_severity("7.5 cvss enunciated score") == "high"
    assert parse_severity("enunciated score 7.5 cvss") == "high"
    assert parse_severity("7.5 underneath cvss") == "high"
    assert parse_severity("7.5 atop cvss") == "high"
    assert parse_severity("7.5 astride cvss") == "high"
    assert parse_severity("7.5 barring cvss") == "high"
    assert parse_severity("7.5 besides cvss") == "high"
    assert parse_severity("7.5 between cvss") == "high"
    assert parse_severity("7.5 concerning cvss") == "high"
    assert parse_severity("7.5 considering cvss") == "high"
    assert parse_severity("7.5 despite cvss") == "high"
    assert parse_severity("7.5 during cvss") == "high"
    assert parse_severity("7.5 except cvss") == "high"
    assert parse_severity("7.5 excluding cvss") == "high"
    assert parse_severity("7.5 following cvss") == "high"
    assert parse_severity("7.5 inside cvss") == "high"
    assert parse_severity("7.5 into cvss") == "high"
    assert parse_severity("7.5 like cvss") == "high"
    assert parse_severity("7.5 minus cvss") == "high"
    assert parse_severity("7.5 opposite cvss") == "high"
    assert parse_severity("7.5 outside cvss") == "high"
    assert parse_severity("7.5 pending cvss") == "high"
    assert parse_severity("7.5 plus cvss") == "high"
    assert parse_severity("7.5 regarding cvss") == "high"
    assert parse_severity("7.5 respecting cvss") == "high"
    assert parse_severity("7.5 round cvss") == "high"
    assert parse_severity("7.5 since cvss") == "high"
    assert parse_severity("7.5 till cvss") == "high"
    assert parse_severity("7.5 until cvss") == "high"
    assert parse_severity("7.5 unlike cvss") == "high"
    assert parse_severity("7.5 without cvss") == "high"
    assert parse_severity("7.5 on a cvss scale") == "high"
    assert parse_severity("7.5 out of ten cvss") == "high"
    assert parse_severity("7.5 out of ten in cvss") == "high"
    assert parse_severity("7.5/10 underneath cvss") == "high"
    assert parse_severity("7.5 out of 10 underneath cvss") == "high"
    assert parse_severity("7.5 out of ten underneath cvss") == "high"
    assert parse_severity("7.5/10 on a cvss scale") == "high"
    assert parse_severity("7.5 out of ten on a cvss scale") == "high"
    # An out-of-range or merely documented qualified score,
    # a bare uttered score with no scale named, a negative
    # or out-of-scale underneath-scale, on-a-scale or
    # out-of-ten form (even with its score word, and the
    # fraction denominator is not itself the score) and a
    # lone version stay unrecorded.
    assert parse_severity("cvss uttered score of 11") is None
    assert parse_severity("the cvss uttered score is documented") is None
    assert parse_severity("uttered score 7.5") is None
    assert parse_severity("-7.5 underneath cvss") is None
    assert parse_severity("11 underneath cvss") is None
    assert parse_severity("-7.5 atop cvss") is None
    assert parse_severity("11 atop cvss") is None
    assert parse_severity("-7.5 astride cvss") is None
    assert parse_severity("11 astride cvss") is None
    assert parse_severity("-7.5 barring cvss") is None
    assert parse_severity("11 barring cvss") is None
    assert parse_severity("-7.5 besides cvss") is None
    assert parse_severity("11 besides cvss") is None
    assert parse_severity("-7.5 between cvss") is None
    assert parse_severity("11 between cvss") is None
    assert parse_severity("-7.5 concerning cvss") is None
    assert parse_severity("11 concerning cvss") is None
    assert parse_severity("-7.5 considering cvss") is None
    assert parse_severity("11 considering cvss") is None
    assert parse_severity("-7.5 despite cvss") is None
    assert parse_severity("11 despite cvss") is None
    assert parse_severity("-7.5 during cvss") is None
    assert parse_severity("11 during cvss") is None
    assert parse_severity("-7.5 except cvss") is None
    assert parse_severity("11 except cvss") is None
    assert parse_severity("-7.5 excluding cvss") is None
    assert parse_severity("11 excluding cvss") is None
    assert parse_severity("-7.5 following cvss") is None
    assert parse_severity("11 following cvss") is None
    assert parse_severity("-7.5 inside cvss") is None
    assert parse_severity("11 inside cvss") is None
    assert parse_severity("-7.5 into cvss") is None
    assert parse_severity("11 into cvss") is None
    assert parse_severity("-7.5 like cvss") is None
    assert parse_severity("11 like cvss") is None
    assert parse_severity("-7.5 minus cvss") is None
    assert parse_severity("11 minus cvss") is None
    assert parse_severity("-7.5 opposite cvss") is None
    assert parse_severity("11 opposite cvss") is None
    assert parse_severity("-7.5 outside cvss") is None
    assert parse_severity("11 outside cvss") is None
    assert parse_severity("-7.5 pending cvss") is None
    assert parse_severity("11 pending cvss") is None
    assert parse_severity("-7.5 plus cvss") is None
    assert parse_severity("11 plus cvss") is None
    assert parse_severity("-7.5 regarding cvss") is None
    assert parse_severity("11 regarding cvss") is None
    assert parse_severity("-7.5 respecting cvss") is None
    assert parse_severity("11 respecting cvss") is None
    assert parse_severity("-7.5 round cvss") is None
    assert parse_severity("11 round cvss") is None
    assert parse_severity("-7.5 since cvss") is None
    assert parse_severity("11 since cvss") is None
    assert parse_severity("-7.5 till cvss") is None
    assert parse_severity("11 till cvss") is None
    assert parse_severity("-7.5 until cvss") is None
    assert parse_severity("11 until cvss") is None
    assert parse_severity("-7.5 unlike cvss") is None
    assert parse_severity("11 unlike cvss") is None
    assert parse_severity("-7.5 without cvss") is None
    assert parse_severity("11 without cvss") is None
    assert parse_severity("-7.5 on a cvss scale") is None
    assert parse_severity("11 on a cvss scale") is None
    assert parse_severity("-7.5 out of ten cvss") is None
    assert parse_severity("11 out of ten cvss") is None
    assert parse_severity("-7.5/10 underneath cvss") is None
    assert parse_severity("-7.5 out of 10 underneath cvss") is None
    assert parse_severity("7.5/100 underneath cvss") is None
    assert parse_severity("7.5 out of 100 underneath cvss") is None
    assert parse_severity("7.5/100 on a cvss scale") is None
    assert parse_severity("7.5 out of 100 on a cvss scale") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_signed_sealed_stamped_initialled_score_forms():
    # Regression: the signed, sealed, stamped, initialled, initialed, countersigned,
    # notarised, notarized, sworn, testified, proclaimed,
    # decreed, ordained, enacted, legislated, mandated,
    # prescribed, directed, instructed, ordered, commanded,
    # demanded, requested, asked, urged, advised, recommended,
    # suggested, proposed, offered, presented, introduced,
    # tendered, delivered, handed, passed, forwarded, sent,
    # mailed, emailed, texted, messaged, pinged, notified,
    # alerted, warned, cautioned, reminded, prompted,
    # encouraged, invited, welcomed, greeted, thanked, praised
    # and congratulated qualifiers, the score stated aboard,
    # absent, anti, circa, cum, down, given, gone, next,
    # notwithstanding, off, pace, pro, qua, re, sans, save,
    # thru, to, up or worth the scale word, the score on an
    # scale named by the scale word and the score out of a ten
    # before the scale word recorded no severity, and a version
    # stated first recorded the version number's band instead.
    assert parse_severity("cvss signed score 7.5") == "high"
    assert parse_severity("cvss sealed score 7.5") == "high"
    assert parse_severity("cvss stamped score 7.5") == "high"
    assert parse_severity("cvss initialled score 7.5") == "high"
    assert parse_severity("cvss initialed score 7.5") == "high"
    assert parse_severity("cvss countersigned score 7.5") == "high"
    assert parse_severity("cvss notarised score 7.5") == "high"
    assert parse_severity("cvss notarized score 7.5") == "high"
    assert parse_severity("cvss sworn score 7.5") == "high"
    assert parse_severity("cvss testified score 7.5") == "high"
    assert parse_severity("cvss proclaimed score 7.5") == "high"
    assert parse_severity("cvss decreed score 7.5") == "high"
    assert parse_severity("cvss ordained score 7.5") == "high"
    assert parse_severity("cvss enacted score 7.5") == "high"
    assert parse_severity("cvss legislated score 7.5") == "high"
    assert parse_severity("cvss mandated score 7.5") == "high"
    assert parse_severity("cvss prescribed score 7.5") == "high"
    assert parse_severity("cvss directed score 7.5") == "high"
    assert parse_severity("cvss instructed score 7.5") == "high"
    assert parse_severity("cvss ordered score 7.5") == "high"
    assert parse_severity("cvss commanded score 7.5") == "high"
    assert parse_severity("cvss demanded score 7.5") == "high"
    assert parse_severity("cvss requested score 7.5") == "high"
    assert parse_severity("cvss asked score 7.5") == "high"
    assert parse_severity("cvss urged score 7.5") == "high"
    assert parse_severity("cvss advised score 7.5") == "high"
    assert parse_severity("cvss recommended score 7.5") == "high"
    assert parse_severity("cvss suggested score 7.5") == "high"
    assert parse_severity("cvss proposed score 7.5") == "high"
    assert parse_severity("cvss offered score 7.5") == "high"
    assert parse_severity("cvss presented score 7.5") == "high"
    assert parse_severity("cvss introduced score 7.5") == "high"
    assert parse_severity("cvss tendered score 7.5") == "high"
    assert parse_severity("cvss delivered score 7.5") == "high"
    assert parse_severity("cvss handed score 7.5") == "high"
    assert parse_severity("cvss passed score 7.5") == "high"
    assert parse_severity("cvss forwarded score 7.5") == "high"
    assert parse_severity("cvss sent score 7.5") == "high"
    assert parse_severity("cvss mailed score 7.5") == "high"
    assert parse_severity("cvss emailed score 7.5") == "high"
    assert parse_severity("cvss texted score 7.5") == "high"
    assert parse_severity("cvss messaged score 7.5") == "high"
    assert parse_severity("cvss pinged score 7.5") == "high"
    assert parse_severity("cvss notified score 7.5") == "high"
    assert parse_severity("cvss alerted score 7.5") == "high"
    assert parse_severity("cvss warned score 7.5") == "high"
    assert parse_severity("cvss cautioned score 7.5") == "high"
    assert parse_severity("cvss reminded score 7.5") == "high"
    assert parse_severity("cvss prompted score 7.5") == "high"
    assert parse_severity("cvss encouraged score 7.5") == "high"
    assert parse_severity("cvss invited score 7.5") == "high"
    assert parse_severity("cvss welcomed score 7.5") == "high"
    assert parse_severity("cvss greeted score 7.5") == "high"
    assert parse_severity("cvss thanked score 7.5") == "high"
    assert parse_severity("cvss praised score 7.5") == "high"
    assert parse_severity("cvss congratulated score 7.5") == "high"
    assert parse_severity("cvss congratulated score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 signed score 7.5") == "high"
    assert parse_severity("7.5 cvss signed score") == "high"
    assert parse_severity("signed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 sealed score 7.5") == "high"
    assert parse_severity("7.5 cvss sealed score") == "high"
    assert parse_severity("sealed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 stamped score 7.5") == "high"
    assert parse_severity("7.5 cvss stamped score") == "high"
    assert parse_severity("stamped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 initialled score 7.5") == "high"
    assert parse_severity("7.5 cvss initialled score") == "high"
    assert parse_severity("initialled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 initialed score 7.5") == "high"
    assert parse_severity("7.5 cvss initialed score") == "high"
    assert parse_severity("initialed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 countersigned score 7.5") == "high"
    assert parse_severity("7.5 cvss countersigned score") == "high"
    assert parse_severity("countersigned score 7.5 cvss") == "high"
    assert parse_severity("7.5 aboard cvss") == "high"
    assert parse_severity("7.5 absent cvss") == "high"
    assert parse_severity("7.5 anti cvss") == "high"
    assert parse_severity("7.5 circa cvss") == "high"
    assert parse_severity("7.5 cum cvss") == "high"
    assert parse_severity("7.5 down cvss") == "high"
    assert parse_severity("7.5 given cvss") == "high"
    assert parse_severity("7.5 gone cvss") == "high"
    assert parse_severity("7.5 next cvss") == "high"
    assert parse_severity("7.5 notwithstanding cvss") == "high"
    assert parse_severity("7.5 off cvss") == "high"
    assert parse_severity("7.5 pace cvss") == "high"
    assert parse_severity("7.5 pro cvss") == "high"
    assert parse_severity("7.5 qua cvss") == "high"
    assert parse_severity("7.5 re cvss") == "high"
    assert parse_severity("7.5 sans cvss") == "high"
    assert parse_severity("7.5 save cvss") == "high"
    assert parse_severity("7.5 thru cvss") == "high"
    assert parse_severity("7.5 to cvss") == "high"
    assert parse_severity("7.5 up cvss") == "high"
    assert parse_severity("7.5 worth cvss") == "high"
    assert parse_severity("7.5 on an cvss scale") == "high"
    assert parse_severity("7.5 out of a ten cvss") == "high"
    assert parse_severity("7.5 out of a ten in cvss") == "high"
    assert parse_severity("7.5/10 aboard cvss") == "high"
    assert parse_severity("7.5 out of 10 aboard cvss") == "high"
    assert parse_severity("7.5 out of ten aboard cvss") == "high"
    assert parse_severity("7.5/10 on an cvss scale") == "high"
    assert parse_severity("7.5 out of ten on an cvss scale") == "high"
    # An out-of-range or merely documented qualified score,
    # a bare signed score with no scale named, a negative
    # or out-of-scale aboard-scale, on-an-scale or
    # out-of-a-ten form (even with its score word, and the
    # fraction denominator is not itself the score) and a
    # lone version stay unrecorded.
    assert parse_severity("cvss signed score of 11") is None
    assert parse_severity("the cvss signed score is documented") is None
    assert parse_severity("signed score 7.5") is None
    assert parse_severity("-7.5 aboard cvss") is None
    assert parse_severity("11 aboard cvss") is None
    assert parse_severity("-7.5 absent cvss") is None
    assert parse_severity("11 absent cvss") is None
    assert parse_severity("-7.5 anti cvss") is None
    assert parse_severity("11 anti cvss") is None
    assert parse_severity("-7.5 circa cvss") is None
    assert parse_severity("11 circa cvss") is None
    assert parse_severity("-7.5 cum cvss") is None
    assert parse_severity("11 cum cvss") is None
    assert parse_severity("-7.5 down cvss") is None
    assert parse_severity("11 down cvss") is None
    assert parse_severity("-7.5 given cvss") is None
    assert parse_severity("11 given cvss") is None
    assert parse_severity("-7.5 gone cvss") is None
    assert parse_severity("11 gone cvss") is None
    assert parse_severity("-7.5 next cvss") is None
    assert parse_severity("11 next cvss") is None
    assert parse_severity("-7.5 notwithstanding cvss") is None
    assert parse_severity("11 notwithstanding cvss") is None
    assert parse_severity("-7.5 off cvss") is None
    assert parse_severity("11 off cvss") is None
    assert parse_severity("-7.5 pace cvss") is None
    assert parse_severity("11 pace cvss") is None
    assert parse_severity("-7.5 pro cvss") is None
    assert parse_severity("11 pro cvss") is None
    assert parse_severity("-7.5 qua cvss") is None
    assert parse_severity("11 qua cvss") is None
    assert parse_severity("-7.5 re cvss") is None
    assert parse_severity("11 re cvss") is None
    assert parse_severity("-7.5 sans cvss") is None
    assert parse_severity("11 sans cvss") is None
    assert parse_severity("-7.5 save cvss") is None
    assert parse_severity("11 save cvss") is None
    assert parse_severity("-7.5 thru cvss") is None
    assert parse_severity("11 thru cvss") is None
    assert parse_severity("-7.5 to cvss") is None
    assert parse_severity("11 to cvss") is None
    assert parse_severity("-7.5 up cvss") is None
    assert parse_severity("11 up cvss") is None
    assert parse_severity("-7.5 worth cvss") is None
    assert parse_severity("11 worth cvss") is None
    assert parse_severity("-7.5 on an cvss scale") is None
    assert parse_severity("11 on an cvss scale") is None
    assert parse_severity("-7.5 out of a ten cvss") is None
    assert parse_severity("11 out of a ten cvss") is None
    assert parse_severity("-7.5/10 aboard cvss") is None
    assert parse_severity("-7.5 out of 10 aboard cvss") is None
    assert parse_severity("7.5/100 aboard cvss") is None
    assert parse_severity("7.5 out of 100 aboard cvss") is None
    assert parse_severity("7.5/100 on an cvss scale") is None
    assert parse_severity("7.5 out of 100 on an cvss scale") is None
    assert parse_severity("7.5 out of a 100 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_quoted_cited_referenced_mentioned_score_forms():
    # Regression: the quoted, cited, referenced, mentioned, highlighted, emphasized, emphasised, stressed, underlined, underscored, pinpointed, catalogued, cataloged, indexed, archived, stored, saved, retained, preserved, captured, transcribed, copied, duplicated, reproduced and printed
    # qualifiers, the score stated anent/apropos/aside/bar/betwixt/failing/including/owing/touching/wanting the scale
    # word and the score out of the ten, out of a 10 or out of
    # the 10 before the scale word recorded no severity, and a
    # version stated first recorded the version number's band
    # instead of the stated score's.
    assert parse_severity("cvss quoted score 7.5") == "high"
    assert parse_severity("cvss cited score 7.5") == "high"
    assert parse_severity("cvss referenced score 7.5") == "high"
    assert parse_severity("cvss mentioned score 7.5") == "high"
    assert parse_severity("cvss highlighted score 7.5") == "high"
    assert parse_severity("cvss emphasized score 7.5") == "high"
    assert parse_severity("cvss emphasised score 7.5") == "high"
    assert parse_severity("cvss stressed score 7.5") == "high"
    assert parse_severity("cvss underlined score 7.5") == "high"
    assert parse_severity("cvss underscored score 7.5") == "high"
    assert parse_severity("cvss pinpointed score 7.5") == "high"
    assert parse_severity("cvss catalogued score 7.5") == "high"
    assert parse_severity("cvss cataloged score 7.5") == "high"
    assert parse_severity("cvss indexed score 7.5") == "high"
    assert parse_severity("cvss archived score 7.5") == "high"
    assert parse_severity("cvss stored score 7.5") == "high"
    assert parse_severity("cvss saved score 7.5") == "high"
    assert parse_severity("cvss retained score 7.5") == "high"
    assert parse_severity("cvss preserved score 7.5") == "high"
    assert parse_severity("cvss captured score 7.5") == "high"
    assert parse_severity("cvss transcribed score 7.5") == "high"
    assert parse_severity("cvss copied score 7.5") == "high"
    assert parse_severity("cvss duplicated score 7.5") == "high"
    assert parse_severity("cvss reproduced score 7.5") == "high"
    assert parse_severity("cvss printed score 7.5") == "high"
    assert parse_severity("cvss printed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 quoted score 7.5") == "high"
    assert parse_severity("7.5 cvss quoted score") == "high"
    assert parse_severity("quoted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 cited score 7.5") == "high"
    assert parse_severity("7.5 cvss cited score") == "high"
    assert parse_severity("cited score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 referenced score 7.5") == "high"
    assert parse_severity("7.5 cvss referenced score") == "high"
    assert parse_severity("referenced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 mentioned score 7.5") == "high"
    assert parse_severity("7.5 cvss mentioned score") == "high"
    assert parse_severity("mentioned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 highlighted score 7.5") == "high"
    assert parse_severity("7.5 cvss highlighted score") == "high"
    assert parse_severity("highlighted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 emphasized score 7.5") == "high"
    assert parse_severity("7.5 cvss emphasized score") == "high"
    assert parse_severity("emphasized score 7.5 cvss") == "high"
    assert parse_severity("7.5 anent cvss") == "high"
    assert parse_severity("7.5 apropos cvss") == "high"
    assert parse_severity("7.5 aside cvss") == "high"
    assert parse_severity("7.5 bar cvss") == "high"
    assert parse_severity("7.5 betwixt cvss") == "high"
    assert parse_severity("7.5 failing cvss") == "high"
    assert parse_severity("7.5 including cvss") == "high"
    assert parse_severity("7.5 owing cvss") == "high"
    assert parse_severity("7.5 touching cvss") == "high"
    assert parse_severity("7.5 wanting cvss") == "high"
    assert parse_severity("7.5 out of the ten cvss") == "high"
    assert parse_severity("7.5 out of a 10 cvss") == "high"
    assert parse_severity("7.5 out of the 10 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare quoted score, a negative or
    # out-of-scale anent-scale or out-of-the-ten form (the
    # fraction denominator is not itself the score) and a lone
    # version.
    assert parse_severity("cvss quoted score of 11") is None
    assert parse_severity("the cvss quoted score is documented") is None
    assert parse_severity("quoted score 7.5") is None
    assert parse_severity("-7.5 anent cvss") is None
    assert parse_severity("11 anent cvss") is None
    assert parse_severity("-7.5 apropos cvss") is None
    assert parse_severity("11 apropos cvss") is None
    assert parse_severity("-7.5 aside cvss") is None
    assert parse_severity("11 aside cvss") is None
    assert parse_severity("-7.5 bar cvss") is None
    assert parse_severity("11 bar cvss") is None
    assert parse_severity("-7.5 betwixt cvss") is None
    assert parse_severity("11 betwixt cvss") is None
    assert parse_severity("-7.5 failing cvss") is None
    assert parse_severity("11 failing cvss") is None
    assert parse_severity("-7.5 including cvss") is None
    assert parse_severity("11 including cvss") is None
    assert parse_severity("-7.5 owing cvss") is None
    assert parse_severity("11 owing cvss") is None
    assert parse_severity("-7.5 touching cvss") is None
    assert parse_severity("11 touching cvss") is None
    assert parse_severity("-7.5 wanting cvss") is None
    assert parse_severity("11 wanting cvss") is None
    assert parse_severity("-7.5 out of the ten cvss") is None
    assert parse_severity("11 out of the ten cvss") is None
    assert parse_severity("-7.5 out of a 10 cvss") is None
    assert parse_severity("11 out of a 10 cvss") is None
    assert parse_severity("-7.5/10 anent cvss") is None
    assert parse_severity("-7.5 out of 10 anent cvss") is None
    assert parse_severity("7.5/100 anent cvss") is None
    assert parse_severity("7.5 out of 100 anent cvss") is None
    assert parse_severity("7.5 out of a 100 cvss") is None
    assert parse_severity("7.5 out of the 100 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_edited_revised_updated_amended_score_forms():
    # Regression: the edited, revised, updated, amended, corrected, annotated, footnoted, appended, attached, enclosed, summarized, summarised, paraphrased, translated, interpreted, explained, clarified, elaborated, condensed, outlined, drafted, authored, written, compiled, prepared and produced
    # qualifiers, the score stated outwith/athwart/ere/forbye/intil/thro the scale
    # word and the score out of the possible 10, out of a
    # possible ten or out of the possible ten before the scale
    # word recorded no severity, and a version stated first
    # recorded the version number's band instead of the stated
    # score's.
    assert parse_severity("cvss edited score 7.5") == "high"
    assert parse_severity("cvss revised score 7.5") == "high"
    assert parse_severity("cvss updated score 7.5") == "high"
    assert parse_severity("cvss amended score 7.5") == "high"
    assert parse_severity("cvss corrected score 7.5") == "high"
    assert parse_severity("cvss annotated score 7.5") == "high"
    assert parse_severity("cvss footnoted score 7.5") == "high"
    assert parse_severity("cvss appended score 7.5") == "high"
    assert parse_severity("cvss attached score 7.5") == "high"
    assert parse_severity("cvss enclosed score 7.5") == "high"
    assert parse_severity("cvss summarized score 7.5") == "high"
    assert parse_severity("cvss summarised score 7.5") == "high"
    assert parse_severity("cvss paraphrased score 7.5") == "high"
    assert parse_severity("cvss translated score 7.5") == "high"
    assert parse_severity("cvss interpreted score 7.5") == "high"
    assert parse_severity("cvss explained score 7.5") == "high"
    assert parse_severity("cvss clarified score 7.5") == "high"
    assert parse_severity("cvss elaborated score 7.5") == "high"
    assert parse_severity("cvss condensed score 7.5") == "high"
    assert parse_severity("cvss outlined score 7.5") == "high"
    assert parse_severity("cvss drafted score 7.5") == "high"
    assert parse_severity("cvss authored score 7.5") == "high"
    assert parse_severity("cvss written score 7.5") == "high"
    assert parse_severity("cvss compiled score 7.5") == "high"
    assert parse_severity("cvss prepared score 7.5") == "high"
    assert parse_severity("cvss produced score 7.5") == "high"
    assert parse_severity("cvss produced score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 edited score 7.5") == "high"
    assert parse_severity("7.5 cvss edited score") == "high"
    assert parse_severity("edited score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 revised score 7.5") == "high"
    assert parse_severity("7.5 cvss revised score") == "high"
    assert parse_severity("revised score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 updated score 7.5") == "high"
    assert parse_severity("7.5 cvss updated score") == "high"
    assert parse_severity("updated score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 amended score 7.5") == "high"
    assert parse_severity("7.5 cvss amended score") == "high"
    assert parse_severity("amended score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 corrected score 7.5") == "high"
    assert parse_severity("7.5 cvss corrected score") == "high"
    assert parse_severity("corrected score 7.5 cvss") == "high"
    assert parse_severity("7.5 outwith cvss") == "high"
    assert parse_severity("7.5 athwart cvss") == "high"
    assert parse_severity("7.5 ere cvss") == "high"
    assert parse_severity("7.5 forbye cvss") == "high"
    assert parse_severity("7.5 intil cvss") == "high"
    assert parse_severity("7.5 thro cvss") == "high"
    assert parse_severity("7.5 out of the possible 10 cvss") == "high"
    assert parse_severity("7.5 out of a possible ten cvss") == "high"
    assert parse_severity("7.5 out of the possible ten cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare edited score, a negative or
    # out-of-scale outwith-scale or out-of-the-possible-ten
    # form (the fraction denominator is not itself the score)
    # and a lone version.
    assert parse_severity("cvss edited score of 11") is None
    assert parse_severity("the cvss edited score is documented") is None
    assert parse_severity("edited score 7.5") is None
    assert parse_severity("-7.5 outwith cvss") is None
    assert parse_severity("11 outwith cvss") is None
    assert parse_severity("-7.5 athwart cvss") is None
    assert parse_severity("11 athwart cvss") is None
    assert parse_severity("-7.5 ere cvss") is None
    assert parse_severity("11 ere cvss") is None
    assert parse_severity("-7.5 forbye cvss") is None
    assert parse_severity("11 forbye cvss") is None
    assert parse_severity("-7.5 intil cvss") is None
    assert parse_severity("11 intil cvss") is None
    assert parse_severity("-7.5 thro cvss") is None
    assert parse_severity("11 thro cvss") is None
    assert parse_severity("-7.5 out of the possible 10 cvss") is None
    assert parse_severity("11 out of the possible 10 cvss") is None
    assert parse_severity("-7.5 out of a possible ten cvss") is None
    assert parse_severity("11 out of a possible ten cvss") is None
    assert parse_severity("-7.5/10 outwith cvss") is None
    assert parse_severity("-7.5 out of 10 outwith cvss") is None
    assert parse_severity("7.5/100 outwith cvss") is None
    assert parse_severity("7.5 out of 100 outwith cvss") is None
    assert parse_severity("7.5 out of the possible 100 cvss") is None
    assert parse_severity("7.5 out of a possible hundred cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_assembled_generated_created_formulated_score_forms():
    # Regression: the assembled, generated, created, formulated, devised, designed, expanded, shortened, lengthened, reworded, rephrased, restated, rewritten, redrawn, reworked, revamped, overhauled, restructured, reorganised, reorganized, reformatted, republished, reissued, redistributed and recirculated
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss assembled score 7.5") == "high"
    assert parse_severity("cvss generated score 7.5") == "high"
    assert parse_severity("cvss created score 7.5") == "high"
    assert parse_severity("cvss formulated score 7.5") == "high"
    assert parse_severity("cvss devised score 7.5") == "high"
    assert parse_severity("cvss designed score 7.5") == "high"
    assert parse_severity("cvss expanded score 7.5") == "high"
    assert parse_severity("cvss shortened score 7.5") == "high"
    assert parse_severity("cvss lengthened score 7.5") == "high"
    assert parse_severity("cvss reworded score 7.5") == "high"
    assert parse_severity("cvss rephrased score 7.5") == "high"
    assert parse_severity("cvss restated score 7.5") == "high"
    assert parse_severity("cvss rewritten score 7.5") == "high"
    assert parse_severity("cvss redrawn score 7.5") == "high"
    assert parse_severity("cvss reworked score 7.5") == "high"
    assert parse_severity("cvss revamped score 7.5") == "high"
    assert parse_severity("cvss overhauled score 7.5") == "high"
    assert parse_severity("cvss restructured score 7.5") == "high"
    assert parse_severity("cvss reorganised score 7.5") == "high"
    assert parse_severity("cvss reorganized score 7.5") == "high"
    assert parse_severity("cvss reformatted score 7.5") == "high"
    assert parse_severity("cvss republished score 7.5") == "high"
    assert parse_severity("cvss reissued score 7.5") == "high"
    assert parse_severity("cvss redistributed score 7.5") == "high"
    assert parse_severity("cvss recirculated score 7.5") == "high"
    assert parse_severity("cvss recirculated score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 assembled score 7.5") == "high"
    assert parse_severity("7.5 cvss assembled score") == "high"
    assert parse_severity("assembled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 generated score 7.5") == "high"
    assert parse_severity("7.5 cvss generated score") == "high"
    assert parse_severity("generated score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 created score 7.5") == "high"
    assert parse_severity("7.5 cvss created score") == "high"
    assert parse_severity("created score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 formulated score 7.5") == "high"
    assert parse_severity("7.5 cvss formulated score") == "high"
    assert parse_severity("formulated score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 devised score 7.5") == "high"
    assert parse_severity("7.5 cvss devised score") == "high"
    assert parse_severity("devised score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare assembled score and a lone
    # version.
    assert parse_severity("cvss assembled score of 11") is None
    assert parse_severity("the cvss assembled score is documented") is None
    assert parse_severity("assembled score 7.5") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_composed_constructed_fashioned_crafted_score_forms():
    # Regression: the composed, constructed, fashioned, crafted, shaped, formed, built, developed, engineered, prototyped, modelled, modeled, simulated, drawn, sketched, painted, sculpted, carved, moulded, molded, forged, welded, soldered, riveted, bolted, screwed, nailed, glued, taped, stapled, pinned, clipped, hooked and latched
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss composed score 7.5") == "high"
    assert parse_severity("cvss constructed score 7.5") == "high"
    assert parse_severity("cvss fashioned score 7.5") == "high"
    assert parse_severity("cvss crafted score 7.5") == "high"
    assert parse_severity("cvss shaped score 7.5") == "high"
    assert parse_severity("cvss formed score 7.5") == "high"
    assert parse_severity("cvss built score 7.5") == "high"
    assert parse_severity("cvss developed score 7.5") == "high"
    assert parse_severity("cvss engineered score 7.5") == "high"
    assert parse_severity("cvss prototyped score 7.5") == "high"
    assert parse_severity("cvss modelled score 7.5") == "high"
    assert parse_severity("cvss modeled score 7.5") == "high"
    assert parse_severity("cvss simulated score 7.5") == "high"
    assert parse_severity("cvss drawn score 7.5") == "high"
    assert parse_severity("cvss sketched score 7.5") == "high"
    assert parse_severity("cvss painted score 7.5") == "high"
    assert parse_severity("cvss sculpted score 7.5") == "high"
    assert parse_severity("cvss carved score 7.5") == "high"
    assert parse_severity("cvss moulded score 7.5") == "high"
    assert parse_severity("cvss molded score 7.5") == "high"
    assert parse_severity("cvss forged score 7.5") == "high"
    assert parse_severity("cvss welded score 7.5") == "high"
    assert parse_severity("cvss soldered score 7.5") == "high"
    assert parse_severity("cvss riveted score 7.5") == "high"
    assert parse_severity("cvss bolted score 7.5") == "high"
    assert parse_severity("cvss screwed score 7.5") == "high"
    assert parse_severity("cvss nailed score 7.5") == "high"
    assert parse_severity("cvss glued score 7.5") == "high"
    assert parse_severity("cvss taped score 7.5") == "high"
    assert parse_severity("cvss stapled score 7.5") == "high"
    assert parse_severity("cvss pinned score 7.5") == "high"
    assert parse_severity("cvss clipped score 7.5") == "high"
    assert parse_severity("cvss hooked score 7.5") == "high"
    assert parse_severity("cvss latched score 7.5") == "high"
    assert parse_severity("cvss latched score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 composed score 7.5") == "high"
    assert parse_severity("7.5 cvss composed score") == "high"
    assert parse_severity("composed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 constructed score 7.5") == "high"
    assert parse_severity("7.5 cvss constructed score") == "high"
    assert parse_severity("constructed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 fashioned score 7.5") == "high"
    assert parse_severity("7.5 cvss fashioned score") == "high"
    assert parse_severity("fashioned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 crafted score 7.5") == "high"
    assert parse_severity("7.5 cvss crafted score") == "high"
    assert parse_severity("crafted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shaped score 7.5") == "high"
    assert parse_severity("7.5 cvss shaped score") == "high"
    assert parse_severity("shaped score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare composed score, a negative score
    # and a lone version.
    assert parse_severity("cvss composed score of 11") is None
    assert parse_severity("the cvss composed score is documented") is None
    assert parse_severity("composed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_stitched_sewn_knitted_woven_score_forms():
    # Regression: the stitched, sewn, knitted, woven, braided, plaited, knotted, tied, bound, wrapped, packed, boxed, crated, bagged, bottled, canned, jarred, tagged, branded, etched, engraved, embossed, imprinted and inscribed
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss stitched score 7.5") == "high"
    assert parse_severity("cvss sewn score 7.5") == "high"
    assert parse_severity("cvss knitted score 7.5") == "high"
    assert parse_severity("cvss woven score 7.5") == "high"
    assert parse_severity("cvss braided score 7.5") == "high"
    assert parse_severity("cvss plaited score 7.5") == "high"
    assert parse_severity("cvss knotted score 7.5") == "high"
    assert parse_severity("cvss tied score 7.5") == "high"
    assert parse_severity("cvss bound score 7.5") == "high"
    assert parse_severity("cvss wrapped score 7.5") == "high"
    assert parse_severity("cvss packed score 7.5") == "high"
    assert parse_severity("cvss boxed score 7.5") == "high"
    assert parse_severity("cvss crated score 7.5") == "high"
    assert parse_severity("cvss bagged score 7.5") == "high"
    assert parse_severity("cvss bottled score 7.5") == "high"
    assert parse_severity("cvss canned score 7.5") == "high"
    assert parse_severity("cvss jarred score 7.5") == "high"
    assert parse_severity("cvss tagged score 7.5") == "high"
    assert parse_severity("cvss branded score 7.5") == "high"
    assert parse_severity("cvss etched score 7.5") == "high"
    assert parse_severity("cvss engraved score 7.5") == "high"
    assert parse_severity("cvss embossed score 7.5") == "high"
    assert parse_severity("cvss imprinted score 7.5") == "high"
    assert parse_severity("cvss inscribed score 7.5") == "high"
    assert parse_severity("cvss inscribed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 stitched score 7.5") == "high"
    assert parse_severity("7.5 cvss stitched score") == "high"
    assert parse_severity("stitched score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 sewn score 7.5") == "high"
    assert parse_severity("7.5 cvss sewn score") == "high"
    assert parse_severity("sewn score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 knitted score 7.5") == "high"
    assert parse_severity("7.5 cvss knitted score") == "high"
    assert parse_severity("knitted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 woven score 7.5") == "high"
    assert parse_severity("7.5 cvss woven score") == "high"
    assert parse_severity("woven score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 braided score 7.5") == "high"
    assert parse_severity("7.5 cvss braided score") == "high"
    assert parse_severity("braided score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare stitched score, a negative score
    # and a lone version.
    assert parse_severity("cvss stitched score of 11") is None
    assert parse_severity("the cvss stitched score is documented") is None
    assert parse_severity("stitched score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_shipped_transported_moved_shelved_score_forms():
    # Regression: the shipped, transported, moved, shelved, hauled, carted, freighted, dispatched, transferred, relocated, shifted, lifted, raised, lowered, dropped, positioned, situated, located, installed, mounted, fitted, detached, removed and replaced
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss shipped score 7.5") == "high"
    assert parse_severity("cvss transported score 7.5") == "high"
    assert parse_severity("cvss moved score 7.5") == "high"
    assert parse_severity("cvss shelved score 7.5") == "high"
    assert parse_severity("cvss hauled score 7.5") == "high"
    assert parse_severity("cvss carted score 7.5") == "high"
    assert parse_severity("cvss freighted score 7.5") == "high"
    assert parse_severity("cvss dispatched score 7.5") == "high"
    assert parse_severity("cvss transferred score 7.5") == "high"
    assert parse_severity("cvss relocated score 7.5") == "high"
    assert parse_severity("cvss shifted score 7.5") == "high"
    assert parse_severity("cvss lifted score 7.5") == "high"
    assert parse_severity("cvss raised score 7.5") == "high"
    assert parse_severity("cvss lowered score 7.5") == "high"
    assert parse_severity("cvss dropped score 7.5") == "high"
    assert parse_severity("cvss positioned score 7.5") == "high"
    assert parse_severity("cvss situated score 7.5") == "high"
    assert parse_severity("cvss located score 7.5") == "high"
    assert parse_severity("cvss installed score 7.5") == "high"
    assert parse_severity("cvss mounted score 7.5") == "high"
    assert parse_severity("cvss fitted score 7.5") == "high"
    assert parse_severity("cvss detached score 7.5") == "high"
    assert parse_severity("cvss removed score 7.5") == "high"
    assert parse_severity("cvss replaced score 7.5") == "high"
    assert parse_severity("cvss replaced score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 shipped score 7.5") == "high"
    assert parse_severity("7.5 cvss shipped score") == "high"
    assert parse_severity("shipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 transported score 7.5") == "high"
    assert parse_severity("7.5 cvss transported score") == "high"
    assert parse_severity("transported score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 moved score 7.5") == "high"
    assert parse_severity("7.5 cvss moved score") == "high"
    assert parse_severity("moved score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shelved score 7.5") == "high"
    assert parse_severity("7.5 cvss shelved score") == "high"
    assert parse_severity("shelved score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 hauled score 7.5") == "high"
    assert parse_severity("7.5 cvss hauled score") == "high"
    assert parse_severity("hauled score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare shipped score, a negative score
    # and a lone version.
    assert parse_severity("cvss shipped score of 11") is None
    assert parse_severity("the cvss shipped score is documented") is None
    assert parse_severity("shipped score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_received_returned_exchanged_swapped_score_forms():
    # Regression: the received, returned, exchanged, swapped, traded, sold, bought, purchased, leased, rented, hired, borrowed, lent, loaned, stocked, owned, possessed, claimed, seized, grabbed, fetched, brought, couriered and wheeled
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss received score 7.5") == "high"
    assert parse_severity("cvss returned score 7.5") == "high"
    assert parse_severity("cvss exchanged score 7.5") == "high"
    assert parse_severity("cvss swapped score 7.5") == "high"
    assert parse_severity("cvss traded score 7.5") == "high"
    assert parse_severity("cvss sold score 7.5") == "high"
    assert parse_severity("cvss bought score 7.5") == "high"
    assert parse_severity("cvss purchased score 7.5") == "high"
    assert parse_severity("cvss leased score 7.5") == "high"
    assert parse_severity("cvss rented score 7.5") == "high"
    assert parse_severity("cvss hired score 7.5") == "high"
    assert parse_severity("cvss borrowed score 7.5") == "high"
    assert parse_severity("cvss lent score 7.5") == "high"
    assert parse_severity("cvss loaned score 7.5") == "high"
    assert parse_severity("cvss stocked score 7.5") == "high"
    assert parse_severity("cvss owned score 7.5") == "high"
    assert parse_severity("cvss possessed score 7.5") == "high"
    assert parse_severity("cvss claimed score 7.5") == "high"
    assert parse_severity("cvss seized score 7.5") == "high"
    assert parse_severity("cvss grabbed score 7.5") == "high"
    assert parse_severity("cvss fetched score 7.5") == "high"
    assert parse_severity("cvss brought score 7.5") == "high"
    assert parse_severity("cvss couriered score 7.5") == "high"
    assert parse_severity("cvss wheeled score 7.5") == "high"
    assert parse_severity("cvss wheeled score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 received score 7.5") == "high"
    assert parse_severity("7.5 cvss received score") == "high"
    assert parse_severity("received score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 returned score 7.5") == "high"
    assert parse_severity("7.5 cvss returned score") == "high"
    assert parse_severity("returned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 exchanged score 7.5") == "high"
    assert parse_severity("7.5 cvss exchanged score") == "high"
    assert parse_severity("exchanged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 swapped score 7.5") == "high"
    assert parse_severity("7.5 cvss swapped score") == "high"
    assert parse_severity("swapped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 traded score 7.5") == "high"
    assert parse_severity("7.5 cvss traded score") == "high"
    assert parse_severity("traded score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare received score, a negative score
    # and a lone version.
    assert parse_severity("cvss received score of 11") is None
    assert parse_severity("the cvss received score is documented") is None
    assert parse_severity("received score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_warehoused_inventoried_counted_inspected_score_forms():
    # Regression: the warehoused, inventoried, counted, inspected, examined, tested, licensed, permitted, authorized, sanctioned, ratified, accredited, commissioned, appointed, nominated, elected, designated, allocated, allotted, granted, awarded, bestowed, conferred and donated
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss warehoused score 7.5") == "high"
    assert parse_severity("cvss inventoried score 7.5") == "high"
    assert parse_severity("cvss counted score 7.5") == "high"
    assert parse_severity("cvss inspected score 7.5") == "high"
    assert parse_severity("cvss examined score 7.5") == "high"
    assert parse_severity("cvss tested score 7.5") == "high"
    assert parse_severity("cvss licensed score 7.5") == "high"
    assert parse_severity("cvss permitted score 7.5") == "high"
    assert parse_severity("cvss authorized score 7.5") == "high"
    assert parse_severity("cvss sanctioned score 7.5") == "high"
    assert parse_severity("cvss ratified score 7.5") == "high"
    assert parse_severity("cvss accredited score 7.5") == "high"
    assert parse_severity("cvss commissioned score 7.5") == "high"
    assert parse_severity("cvss appointed score 7.5") == "high"
    assert parse_severity("cvss nominated score 7.5") == "high"
    assert parse_severity("cvss elected score 7.5") == "high"
    assert parse_severity("cvss designated score 7.5") == "high"
    assert parse_severity("cvss allocated score 7.5") == "high"
    assert parse_severity("cvss allotted score 7.5") == "high"
    assert parse_severity("cvss granted score 7.5") == "high"
    assert parse_severity("cvss awarded score 7.5") == "high"
    assert parse_severity("cvss bestowed score 7.5") == "high"
    assert parse_severity("cvss conferred score 7.5") == "high"
    assert parse_severity("cvss donated score 7.5") == "high"
    assert parse_severity("cvss donated score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 warehoused score 7.5") == "high"
    assert parse_severity("7.5 cvss warehoused score") == "high"
    assert parse_severity("warehoused score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 inventoried score 7.5") == "high"
    assert parse_severity("7.5 cvss inventoried score") == "high"
    assert parse_severity("inventoried score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 counted score 7.5") == "high"
    assert parse_severity("7.5 cvss counted score") == "high"
    assert parse_severity("counted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 inspected score 7.5") == "high"
    assert parse_severity("7.5 cvss inspected score") == "high"
    assert parse_severity("inspected score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 examined score 7.5") == "high"
    assert parse_severity("7.5 cvss examined score") == "high"
    assert parse_severity("examined score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare warehoused score, a negative score
    # and a lone version.
    assert parse_severity("cvss warehoused score of 11") is None
    assert parse_severity("the cvss warehoused score is documented") is None
    assert parse_severity("warehoused score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_evaluated_appraised_judged_weighed_score_forms():
    # Regression: the evaluated, appraised, judged, weighed, gauged, surveyed, monitored, tracked, shortlisted, vetted, screened, cleared, failed, rejected, declined, denied, refused, blocked, barred, banned, suspended, revoked, withdrawn and cancelled
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss evaluated score 7.5") == "high"
    assert parse_severity("cvss appraised score 7.5") == "high"
    assert parse_severity("cvss judged score 7.5") == "high"
    assert parse_severity("cvss weighed score 7.5") == "high"
    assert parse_severity("cvss gauged score 7.5") == "high"
    assert parse_severity("cvss surveyed score 7.5") == "high"
    assert parse_severity("cvss monitored score 7.5") == "high"
    assert parse_severity("cvss tracked score 7.5") == "high"
    assert parse_severity("cvss shortlisted score 7.5") == "high"
    assert parse_severity("cvss vetted score 7.5") == "high"
    assert parse_severity("cvss screened score 7.5") == "high"
    assert parse_severity("cvss cleared score 7.5") == "high"
    assert parse_severity("cvss failed score 7.5") == "high"
    assert parse_severity("cvss rejected score 7.5") == "high"
    assert parse_severity("cvss declined score 7.5") == "high"
    assert parse_severity("cvss denied score 7.5") == "high"
    assert parse_severity("cvss refused score 7.5") == "high"
    assert parse_severity("cvss blocked score 7.5") == "high"
    assert parse_severity("cvss barred score 7.5") == "high"
    assert parse_severity("cvss banned score 7.5") == "high"
    assert parse_severity("cvss suspended score 7.5") == "high"
    assert parse_severity("cvss revoked score 7.5") == "high"
    assert parse_severity("cvss withdrawn score 7.5") == "high"
    assert parse_severity("cvss cancelled score 7.5") == "high"
    assert parse_severity("cvss cancelled score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 evaluated score 7.5") == "high"
    assert parse_severity("7.5 cvss evaluated score") == "high"
    assert parse_severity("evaluated score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 appraised score 7.5") == "high"
    assert parse_severity("7.5 cvss appraised score") == "high"
    assert parse_severity("appraised score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 judged score 7.5") == "high"
    assert parse_severity("7.5 cvss judged score") == "high"
    assert parse_severity("judged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 weighed score 7.5") == "high"
    assert parse_severity("7.5 cvss weighed score") == "high"
    assert parse_severity("weighed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 gauged score 7.5") == "high"
    assert parse_severity("7.5 cvss gauged score") == "high"
    assert parse_severity("gauged score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare evaluated score, a negative score
    # and a lone version.
    assert parse_severity("cvss evaluated score of 11") is None
    assert parse_severity("the cvss evaluated score is documented") is None
    assert parse_severity("evaluated score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_opposed_supported_challenged_disputed_score_forms():
    # Regression: the opposed, supported, challenged, disputed, questioned, doubted, trusted, distrusted, believed, suspected, assumed, presumed, supposed, expected, anticipated, predicted, forecast, quantified and categorised
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss opposed score 7.5") == "high"
    assert parse_severity("cvss supported score 7.5") == "high"
    assert parse_severity("cvss challenged score 7.5") == "high"
    assert parse_severity("cvss disputed score 7.5") == "high"
    assert parse_severity("cvss questioned score 7.5") == "high"
    assert parse_severity("cvss doubted score 7.5") == "high"
    assert parse_severity("cvss trusted score 7.5") == "high"
    assert parse_severity("cvss distrusted score 7.5") == "high"
    assert parse_severity("cvss believed score 7.5") == "high"
    assert parse_severity("cvss suspected score 7.5") == "high"
    assert parse_severity("cvss assumed score 7.5") == "high"
    assert parse_severity("cvss presumed score 7.5") == "high"
    assert parse_severity("cvss supposed score 7.5") == "high"
    assert parse_severity("cvss expected score 7.5") == "high"
    assert parse_severity("cvss anticipated score 7.5") == "high"
    assert parse_severity("cvss predicted score 7.5") == "high"
    assert parse_severity("cvss forecast score 7.5") == "high"
    assert parse_severity("cvss quantified score 7.5") == "high"
    assert parse_severity("cvss categorised score 7.5") == "high"
    assert parse_severity("cvss categorised score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 opposed score 7.5") == "high"
    assert parse_severity("7.5 cvss opposed score") == "high"
    assert parse_severity("opposed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 supported score 7.5") == "high"
    assert parse_severity("7.5 cvss supported score") == "high"
    assert parse_severity("supported score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 challenged score 7.5") == "high"
    assert parse_severity("7.5 cvss challenged score") == "high"
    assert parse_severity("challenged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 disputed score 7.5") == "high"
    assert parse_severity("7.5 cvss disputed score") == "high"
    assert parse_severity("disputed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 questioned score 7.5") == "high"
    assert parse_severity("7.5 cvss questioned score") == "high"
    assert parse_severity("questioned score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare opposed score, a negative score
    # and a lone version.
    assert parse_severity("cvss opposed score of 11") is None
    assert parse_severity("the cvss opposed score is documented") is None
    assert parse_severity("opposed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_backed_contested_affirmed_asserted_score_forms():
    # Regression: the backed, contested, affirmed, asserted, defended, advocated, promoted, championed, protested, objected, resisted, disapproved, criticised, criticized, condemned, denounced, applauded, commended and blamed
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss backed score 7.5") == "high"
    assert parse_severity("cvss contested score 7.5") == "high"
    assert parse_severity("cvss affirmed score 7.5") == "high"
    assert parse_severity("cvss asserted score 7.5") == "high"
    assert parse_severity("cvss defended score 7.5") == "high"
    assert parse_severity("cvss advocated score 7.5") == "high"
    assert parse_severity("cvss promoted score 7.5") == "high"
    assert parse_severity("cvss championed score 7.5") == "high"
    assert parse_severity("cvss protested score 7.5") == "high"
    assert parse_severity("cvss objected score 7.5") == "high"
    assert parse_severity("cvss resisted score 7.5") == "high"
    assert parse_severity("cvss disapproved score 7.5") == "high"
    assert parse_severity("cvss criticised score 7.5") == "high"
    assert parse_severity("cvss criticized score 7.5") == "high"
    assert parse_severity("cvss condemned score 7.5") == "high"
    assert parse_severity("cvss denounced score 7.5") == "high"
    assert parse_severity("cvss applauded score 7.5") == "high"
    assert parse_severity("cvss commended score 7.5") == "high"
    assert parse_severity("cvss blamed score 7.5") == "high"
    assert parse_severity("cvss blamed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 backed score 7.5") == "high"
    assert parse_severity("7.5 cvss backed score") == "high"
    assert parse_severity("backed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 contested score 7.5") == "high"
    assert parse_severity("7.5 cvss contested score") == "high"
    assert parse_severity("contested score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 affirmed score 7.5") == "high"
    assert parse_severity("7.5 cvss affirmed score") == "high"
    assert parse_severity("affirmed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 asserted score 7.5") == "high"
    assert parse_severity("7.5 cvss asserted score") == "high"
    assert parse_severity("asserted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 defended score 7.5") == "high"
    assert parse_severity("7.5 cvss defended score") == "high"
    assert parse_severity("defended score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare backed score, a negative score
    # and a lone version.
    assert parse_severity("cvss backed score of 11") is None
    assert parse_severity("the cvss backed score is documented") is None
    assert parse_severity("backed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_honoured_honored_celebrated_saluted_score_forms():
    # Regression: the honoured, honored, celebrated, saluted, adopted, favoured, favored, preferred, inspired, motivated, persuaded, convinced, assured, reassured, comforted and consoled
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss honoured score 7.5") == "high"
    assert parse_severity("cvss honored score 7.5") == "high"
    assert parse_severity("cvss celebrated score 7.5") == "high"
    assert parse_severity("cvss saluted score 7.5") == "high"
    assert parse_severity("cvss adopted score 7.5") == "high"
    assert parse_severity("cvss favoured score 7.5") == "high"
    assert parse_severity("cvss favored score 7.5") == "high"
    assert parse_severity("cvss preferred score 7.5") == "high"
    assert parse_severity("cvss inspired score 7.5") == "high"
    assert parse_severity("cvss motivated score 7.5") == "high"
    assert parse_severity("cvss persuaded score 7.5") == "high"
    assert parse_severity("cvss convinced score 7.5") == "high"
    assert parse_severity("cvss assured score 7.5") == "high"
    assert parse_severity("cvss reassured score 7.5") == "high"
    assert parse_severity("cvss comforted score 7.5") == "high"
    assert parse_severity("cvss consoled score 7.5") == "high"
    assert parse_severity("cvss consoled score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 honoured score 7.5") == "high"
    assert parse_severity("7.5 cvss honoured score") == "high"
    assert parse_severity("honoured score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 honored score 7.5") == "high"
    assert parse_severity("7.5 cvss honored score") == "high"
    assert parse_severity("honored score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 celebrated score 7.5") == "high"
    assert parse_severity("7.5 cvss celebrated score") == "high"
    assert parse_severity("celebrated score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 saluted score 7.5") == "high"
    assert parse_severity("7.5 cvss saluted score") == "high"
    assert parse_severity("saluted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 adopted score 7.5") == "high"
    assert parse_severity("7.5 cvss adopted score") == "high"
    assert parse_severity("adopted score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare honoured score, a negative score
    # and a lone version.
    assert parse_severity("cvss honoured score of 11") is None
    assert parse_severity("the cvss honoured score is documented") is None
    assert parse_severity("honoured score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_rewarded_embraced_authorised_allowed_score_forms():
    # Regression: the rewarded, embraced, authorised, allowed, recognised, recognized, acknowledged, appreciated, valued, cherished, admired, respected, revered, idolised and idolized
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss rewarded score 7.5") == "high"
    assert parse_severity("cvss embraced score 7.5") == "high"
    assert parse_severity("cvss authorised score 7.5") == "high"
    assert parse_severity("cvss allowed score 7.5") == "high"
    assert parse_severity("cvss recognised score 7.5") == "high"
    assert parse_severity("cvss recognized score 7.5") == "high"
    assert parse_severity("cvss acknowledged score 7.5") == "high"
    assert parse_severity("cvss appreciated score 7.5") == "high"
    assert parse_severity("cvss valued score 7.5") == "high"
    assert parse_severity("cvss cherished score 7.5") == "high"
    assert parse_severity("cvss admired score 7.5") == "high"
    assert parse_severity("cvss respected score 7.5") == "high"
    assert parse_severity("cvss revered score 7.5") == "high"
    assert parse_severity("cvss idolised score 7.5") == "high"
    assert parse_severity("cvss idolized score 7.5") == "high"
    assert parse_severity("cvss idolized score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 rewarded score 7.5") == "high"
    assert parse_severity("7.5 cvss rewarded score") == "high"
    assert parse_severity("rewarded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 embraced score 7.5") == "high"
    assert parse_severity("7.5 cvss embraced score") == "high"
    assert parse_severity("embraced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 authorised score 7.5") == "high"
    assert parse_severity("7.5 cvss authorised score") == "high"
    assert parse_severity("authorised score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 allowed score 7.5") == "high"
    assert parse_severity("7.5 cvss allowed score") == "high"
    assert parse_severity("allowed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 recognised score 7.5") == "high"
    assert parse_severity("7.5 cvss recognised score") == "high"
    assert parse_severity("recognised score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare rewarded score, a negative score
    # and a lone version.
    assert parse_severity("cvss rewarded score of 11") is None
    assert parse_severity("the cvss rewarded score is documented") is None
    assert parse_severity("rewarded score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_esteemed_glorified_exalted_venerated_score_forms():
    # Regression: the esteemed, glorified, exalted, venerated, worshipped, worshiped, treasured, prized, adored, lauded, acclaimed, extolled and hailed
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss esteemed score 7.5") == "high"
    assert parse_severity("cvss glorified score 7.5") == "high"
    assert parse_severity("cvss exalted score 7.5") == "high"
    assert parse_severity("cvss venerated score 7.5") == "high"
    assert parse_severity("cvss worshipped score 7.5") == "high"
    assert parse_severity("cvss worshiped score 7.5") == "high"
    assert parse_severity("cvss treasured score 7.5") == "high"
    assert parse_severity("cvss prized score 7.5") == "high"
    assert parse_severity("cvss adored score 7.5") == "high"
    assert parse_severity("cvss lauded score 7.5") == "high"
    assert parse_severity("cvss acclaimed score 7.5") == "high"
    assert parse_severity("cvss extolled score 7.5") == "high"
    assert parse_severity("cvss hailed score 7.5") == "high"
    assert parse_severity("cvss hailed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 esteemed score 7.5") == "high"
    assert parse_severity("7.5 cvss esteemed score") == "high"
    assert parse_severity("esteemed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 glorified score 7.5") == "high"
    assert parse_severity("7.5 cvss glorified score") == "high"
    assert parse_severity("glorified score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 exalted score 7.5") == "high"
    assert parse_severity("7.5 cvss exalted score") == "high"
    assert parse_severity("exalted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 venerated score 7.5") == "high"
    assert parse_severity("7.5 cvss venerated score") == "high"
    assert parse_severity("venerated score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 worshipped score 7.5") == "high"
    assert parse_severity("7.5 cvss worshipped score") == "high"
    assert parse_severity("worshipped score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare esteemed score, a negative score
    # and a lone version.
    assert parse_severity("cvss esteemed score of 11") is None
    assert parse_severity("the cvss esteemed score is documented") is None
    assert parse_severity("esteemed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_sanctified_deified_lionized_lionised_score_forms():
    # Regression: the sanctified, deified, lionized, lionised, beatified, canonized, canonised, immortalized, immortalised, enshrined, apotheosized, apotheosised, blessed, hallowed and consecrated
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss sanctified score 7.5") == "high"
    assert parse_severity("cvss deified score 7.5") == "high"
    assert parse_severity("cvss lionized score 7.5") == "high"
    assert parse_severity("cvss lionised score 7.5") == "high"
    assert parse_severity("cvss beatified score 7.5") == "high"
    assert parse_severity("cvss canonized score 7.5") == "high"
    assert parse_severity("cvss canonised score 7.5") == "high"
    assert parse_severity("cvss immortalized score 7.5") == "high"
    assert parse_severity("cvss immortalised score 7.5") == "high"
    assert parse_severity("cvss enshrined score 7.5") == "high"
    assert parse_severity("cvss apotheosized score 7.5") == "high"
    assert parse_severity("cvss apotheosised score 7.5") == "high"
    assert parse_severity("cvss blessed score 7.5") == "high"
    assert parse_severity("cvss hallowed score 7.5") == "high"
    assert parse_severity("cvss consecrated score 7.5") == "high"
    assert parse_severity("cvss consecrated score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 sanctified score 7.5") == "high"
    assert parse_severity("7.5 cvss sanctified score") == "high"
    assert parse_severity("sanctified score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 deified score 7.5") == "high"
    assert parse_severity("7.5 cvss deified score") == "high"
    assert parse_severity("deified score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 lionized score 7.5") == "high"
    assert parse_severity("7.5 cvss lionized score") == "high"
    assert parse_severity("lionized score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 lionised score 7.5") == "high"
    assert parse_severity("7.5 cvss lionised score") == "high"
    assert parse_severity("lionised score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 beatified score 7.5") == "high"
    assert parse_severity("7.5 cvss beatified score") == "high"
    assert parse_severity("beatified score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare sanctified score, a negative score
    # and a lone version.
    assert parse_severity("cvss sanctified score of 11") is None
    assert parse_severity("the cvss sanctified score is documented") is None
    assert parse_severity("sanctified score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_anointed_enthroned_crowned_knighted_score_forms():
    # Regression: the anointed, enthroned, crowned, knighted, ennobled, elevated, uplifted, magnified, laurelled, laureled, garlanded, feted, toasted, cheered, sainted and martyred
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss anointed score 7.5") == "high"
    assert parse_severity("cvss enthroned score 7.5") == "high"
    assert parse_severity("cvss crowned score 7.5") == "high"
    assert parse_severity("cvss knighted score 7.5") == "high"
    assert parse_severity("cvss ennobled score 7.5") == "high"
    assert parse_severity("cvss elevated score 7.5") == "high"
    assert parse_severity("cvss uplifted score 7.5") == "high"
    assert parse_severity("cvss magnified score 7.5") == "high"
    assert parse_severity("cvss laurelled score 7.5") == "high"
    assert parse_severity("cvss laureled score 7.5") == "high"
    assert parse_severity("cvss garlanded score 7.5") == "high"
    assert parse_severity("cvss feted score 7.5") == "high"
    assert parse_severity("cvss toasted score 7.5") == "high"
    assert parse_severity("cvss cheered score 7.5") == "high"
    assert parse_severity("cvss sainted score 7.5") == "high"
    assert parse_severity("cvss martyred score 7.5") == "high"
    assert parse_severity("cvss martyred score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 anointed score 7.5") == "high"
    assert parse_severity("7.5 cvss anointed score") == "high"
    assert parse_severity("anointed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 enthroned score 7.5") == "high"
    assert parse_severity("7.5 cvss enthroned score") == "high"
    assert parse_severity("enthroned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 crowned score 7.5") == "high"
    assert parse_severity("7.5 cvss crowned score") == "high"
    assert parse_severity("crowned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 knighted score 7.5") == "high"
    assert parse_severity("7.5 cvss knighted score") == "high"
    assert parse_severity("knighted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 ennobled score 7.5") == "high"
    assert parse_severity("7.5 cvss ennobled score") == "high"
    assert parse_severity("ennobled score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare anointed score, a negative score
    # and a lone version.
    assert parse_severity("cvss anointed score of 11") is None
    assert parse_severity("the cvss anointed score is documented") is None
    assert parse_severity("anointed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_inducted_initiated_deputized_deputised_score_forms():
    # Regression: the inducted, initiated, deputized, deputised, empowered, entrusted, complimented, flattered, bedecked, adorned, decorated, ornamented, festooned, wreathed, robed, vested, seated and throned
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss inducted score 7.5") == "high"
    assert parse_severity("cvss initiated score 7.5") == "high"
    assert parse_severity("cvss deputized score 7.5") == "high"
    assert parse_severity("cvss deputised score 7.5") == "high"
    assert parse_severity("cvss empowered score 7.5") == "high"
    assert parse_severity("cvss entrusted score 7.5") == "high"
    assert parse_severity("cvss complimented score 7.5") == "high"
    assert parse_severity("cvss flattered score 7.5") == "high"
    assert parse_severity("cvss bedecked score 7.5") == "high"
    assert parse_severity("cvss adorned score 7.5") == "high"
    assert parse_severity("cvss decorated score 7.5") == "high"
    assert parse_severity("cvss ornamented score 7.5") == "high"
    assert parse_severity("cvss festooned score 7.5") == "high"
    assert parse_severity("cvss wreathed score 7.5") == "high"
    assert parse_severity("cvss robed score 7.5") == "high"
    assert parse_severity("cvss vested score 7.5") == "high"
    assert parse_severity("cvss seated score 7.5") == "high"
    assert parse_severity("cvss throned score 7.5") == "high"
    assert parse_severity("cvss throned score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 inducted score 7.5") == "high"
    assert parse_severity("7.5 cvss inducted score") == "high"
    assert parse_severity("inducted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 initiated score 7.5") == "high"
    assert parse_severity("7.5 cvss initiated score") == "high"
    assert parse_severity("initiated score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 deputized score 7.5") == "high"
    assert parse_severity("7.5 cvss deputized score") == "high"
    assert parse_severity("deputized score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 deputised score 7.5") == "high"
    assert parse_severity("7.5 cvss deputised score") == "high"
    assert parse_severity("deputised score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 empowered score 7.5") == "high"
    assert parse_severity("7.5 cvss empowered score") == "high"
    assert parse_severity("empowered score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare inducted score, a negative score
    # and a lone version.
    assert parse_severity("cvss inducted score of 11") is None
    assert parse_severity("the cvss inducted score is documented") is None
    assert parse_severity("inducted score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_garbed_draped_cloaked_mantled_score_forms():
    # Regression: the garbed, draped, cloaked, mantled, capped, hooded, mitred, mitered, sceptred, sceptered, credited, invested, enrobed, gowned, suited, booted, gloved, masked, veiled, shrouded, bejewelled, bejeweled, gemmed and pearled
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss garbed score 7.5") == "high"
    assert parse_severity("cvss draped score 7.5") == "high"
    assert parse_severity("cvss cloaked score 7.5") == "high"
    assert parse_severity("cvss mantled score 7.5") == "high"
    assert parse_severity("cvss capped score 7.5") == "high"
    assert parse_severity("cvss hooded score 7.5") == "high"
    assert parse_severity("cvss mitred score 7.5") == "high"
    assert parse_severity("cvss mitered score 7.5") == "high"
    assert parse_severity("cvss sceptred score 7.5") == "high"
    assert parse_severity("cvss sceptered score 7.5") == "high"
    assert parse_severity("cvss credited score 7.5") == "high"
    assert parse_severity("cvss invested score 7.5") == "high"
    assert parse_severity("cvss enrobed score 7.5") == "high"
    assert parse_severity("cvss gowned score 7.5") == "high"
    assert parse_severity("cvss suited score 7.5") == "high"
    assert parse_severity("cvss booted score 7.5") == "high"
    assert parse_severity("cvss gloved score 7.5") == "high"
    assert parse_severity("cvss masked score 7.5") == "high"
    assert parse_severity("cvss veiled score 7.5") == "high"
    assert parse_severity("cvss shrouded score 7.5") == "high"
    assert parse_severity("cvss bejewelled score 7.5") == "high"
    assert parse_severity("cvss bejeweled score 7.5") == "high"
    assert parse_severity("cvss gemmed score 7.5") == "high"
    assert parse_severity("cvss pearled score 7.5") == "high"
    assert parse_severity("cvss pearled score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 garbed score 7.5") == "high"
    assert parse_severity("7.5 cvss garbed score") == "high"
    assert parse_severity("garbed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 draped score 7.5") == "high"
    assert parse_severity("7.5 cvss draped score") == "high"
    assert parse_severity("draped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 cloaked score 7.5") == "high"
    assert parse_severity("7.5 cvss cloaked score") == "high"
    assert parse_severity("cloaked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 mantled score 7.5") == "high"
    assert parse_severity("7.5 cvss mantled score") == "high"
    assert parse_severity("mantled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 capped score 7.5") == "high"
    assert parse_severity("7.5 cvss capped score") == "high"
    assert parse_severity("capped score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare garbed score, a negative score
    # and a lone version.
    assert parse_severity("cvss garbed score of 11") is None
    assert parse_severity("the cvss garbed score is documented") is None
    assert parse_severity("garbed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_spangled_sequined_tasselled_tasseled_score_forms():
    # Regression: the spangled, sequined, tasselled, tasseled, fringed, laced, ribboned, bowed, buttoned, zippered, buckled, belted, strapped, collared, cuffed, sleeved, skirted, trousered, uniformed, costumed, dressed, attired, outfitted and clad
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss spangled score 7.5") == "high"
    assert parse_severity("cvss sequined score 7.5") == "high"
    assert parse_severity("cvss tasselled score 7.5") == "high"
    assert parse_severity("cvss tasseled score 7.5") == "high"
    assert parse_severity("cvss fringed score 7.5") == "high"
    assert parse_severity("cvss laced score 7.5") == "high"
    assert parse_severity("cvss ribboned score 7.5") == "high"
    assert parse_severity("cvss bowed score 7.5") == "high"
    assert parse_severity("cvss buttoned score 7.5") == "high"
    assert parse_severity("cvss zippered score 7.5") == "high"
    assert parse_severity("cvss buckled score 7.5") == "high"
    assert parse_severity("cvss belted score 7.5") == "high"
    assert parse_severity("cvss strapped score 7.5") == "high"
    assert parse_severity("cvss collared score 7.5") == "high"
    assert parse_severity("cvss cuffed score 7.5") == "high"
    assert parse_severity("cvss sleeved score 7.5") == "high"
    assert parse_severity("cvss skirted score 7.5") == "high"
    assert parse_severity("cvss trousered score 7.5") == "high"
    assert parse_severity("cvss uniformed score 7.5") == "high"
    assert parse_severity("cvss costumed score 7.5") == "high"
    assert parse_severity("cvss dressed score 7.5") == "high"
    assert parse_severity("cvss attired score 7.5") == "high"
    assert parse_severity("cvss outfitted score 7.5") == "high"
    assert parse_severity("cvss clad score 7.5") == "high"
    assert parse_severity("cvss clad score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 spangled score 7.5") == "high"
    assert parse_severity("7.5 cvss spangled score") == "high"
    assert parse_severity("spangled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 sequined score 7.5") == "high"
    assert parse_severity("7.5 cvss sequined score") == "high"
    assert parse_severity("sequined score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 tasselled score 7.5") == "high"
    assert parse_severity("7.5 cvss tasselled score") == "high"
    assert parse_severity("tasselled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 tasseled score 7.5") == "high"
    assert parse_severity("7.5 cvss tasseled score") == "high"
    assert parse_severity("tasseled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 fringed score 7.5") == "high"
    assert parse_severity("7.5 cvss fringed score") == "high"
    assert parse_severity("fringed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare spangled score, a negative score
    # and a lone version.
    assert parse_severity("cvss spangled score of 11") is None
    assert parse_severity("the cvss spangled score is documented") is None
    assert parse_severity("spangled score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_hatted_scarfed_mittened_socked_score_forms():
    # Regression: the hatted, scarfed, mittened, socked, shoed, sandaled, slippered, jacketed, coated, sweatered, shirted, bloused, frocked, aproned, tuxedoed, blazered, cardiganed, helmeted, armored, armoured, shielded, sworded and speared
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss hatted score 7.5") == "high"
    assert parse_severity("cvss scarfed score 7.5") == "high"
    assert parse_severity("cvss mittened score 7.5") == "high"
    assert parse_severity("cvss socked score 7.5") == "high"
    assert parse_severity("cvss shoed score 7.5") == "high"
    assert parse_severity("cvss sandaled score 7.5") == "high"
    assert parse_severity("cvss slippered score 7.5") == "high"
    assert parse_severity("cvss jacketed score 7.5") == "high"
    assert parse_severity("cvss coated score 7.5") == "high"
    assert parse_severity("cvss sweatered score 7.5") == "high"
    assert parse_severity("cvss shirted score 7.5") == "high"
    assert parse_severity("cvss bloused score 7.5") == "high"
    assert parse_severity("cvss frocked score 7.5") == "high"
    assert parse_severity("cvss aproned score 7.5") == "high"
    assert parse_severity("cvss tuxedoed score 7.5") == "high"
    assert parse_severity("cvss blazered score 7.5") == "high"
    assert parse_severity("cvss cardiganed score 7.5") == "high"
    assert parse_severity("cvss helmeted score 7.5") == "high"
    assert parse_severity("cvss armored score 7.5") == "high"
    assert parse_severity("cvss armoured score 7.5") == "high"
    assert parse_severity("cvss shielded score 7.5") == "high"
    assert parse_severity("cvss sworded score 7.5") == "high"
    assert parse_severity("cvss speared score 7.5") == "high"
    assert parse_severity("cvss speared score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 hatted score 7.5") == "high"
    assert parse_severity("7.5 cvss hatted score") == "high"
    assert parse_severity("hatted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 scarfed score 7.5") == "high"
    assert parse_severity("7.5 cvss scarfed score") == "high"
    assert parse_severity("scarfed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 mittened score 7.5") == "high"
    assert parse_severity("7.5 cvss mittened score") == "high"
    assert parse_severity("mittened score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 socked score 7.5") == "high"
    assert parse_severity("7.5 cvss socked score") == "high"
    assert parse_severity("socked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shoed score 7.5") == "high"
    assert parse_severity("7.5 cvss shoed score") == "high"
    assert parse_severity("shoed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare hatted score, a negative score
    # and a lone version.
    assert parse_severity("cvss hatted score of 11") is None
    assert parse_severity("the cvss hatted score is documented") is None
    assert parse_severity("hatted score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_goggled_monocled_spectacled_wigged_score_forms():
    # Regression: the goggled, monocled, spectacled, wigged, turbaned, bonneted, bereted, visored, plumed, feathered, furred, leathered, silked, velveted, satined, caped, shawled, ponchoed, kilted, saried, kimonoed, togaed, habited and cowled
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss goggled score 7.5") == "high"
    assert parse_severity("cvss monocled score 7.5") == "high"
    assert parse_severity("cvss spectacled score 7.5") == "high"
    assert parse_severity("cvss wigged score 7.5") == "high"
    assert parse_severity("cvss turbaned score 7.5") == "high"
    assert parse_severity("cvss bonneted score 7.5") == "high"
    assert parse_severity("cvss bereted score 7.5") == "high"
    assert parse_severity("cvss visored score 7.5") == "high"
    assert parse_severity("cvss plumed score 7.5") == "high"
    assert parse_severity("cvss feathered score 7.5") == "high"
    assert parse_severity("cvss furred score 7.5") == "high"
    assert parse_severity("cvss leathered score 7.5") == "high"
    assert parse_severity("cvss silked score 7.5") == "high"
    assert parse_severity("cvss velveted score 7.5") == "high"
    assert parse_severity("cvss satined score 7.5") == "high"
    assert parse_severity("cvss caped score 7.5") == "high"
    assert parse_severity("cvss shawled score 7.5") == "high"
    assert parse_severity("cvss ponchoed score 7.5") == "high"
    assert parse_severity("cvss kilted score 7.5") == "high"
    assert parse_severity("cvss saried score 7.5") == "high"
    assert parse_severity("cvss kimonoed score 7.5") == "high"
    assert parse_severity("cvss togaed score 7.5") == "high"
    assert parse_severity("cvss habited score 7.5") == "high"
    assert parse_severity("cvss cowled score 7.5") == "high"
    assert parse_severity("cvss cowled score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 goggled score 7.5") == "high"
    assert parse_severity("7.5 cvss goggled score") == "high"
    assert parse_severity("goggled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 monocled score 7.5") == "high"
    assert parse_severity("7.5 cvss monocled score") == "high"
    assert parse_severity("monocled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 spectacled score 7.5") == "high"
    assert parse_severity("7.5 cvss spectacled score") == "high"
    assert parse_severity("spectacled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 wigged score 7.5") == "high"
    assert parse_severity("7.5 cvss wigged score") == "high"
    assert parse_severity("wigged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 turbaned score 7.5") == "high"
    assert parse_severity("7.5 cvss turbaned score") == "high"
    assert parse_severity("turbaned score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare goggled score, a negative score
    # and a lone version.
    assert parse_severity("cvss goggled score of 11") is None
    assert parse_severity("the cvss goggled score is documented") is None
    assert parse_severity("goggled score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_earringed_necklaced_braceleted_ankleted_score_forms():
    # Regression: the earringed, necklaced, braceleted, ankleted, brooched, badged, medalled, sashed, girdled, corseted, petticoated, bloomered, knickered, stockinged, tighted, legginged, jeaned and shorted
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss earringed score 7.5") == "high"
    assert parse_severity("cvss necklaced score 7.5") == "high"
    assert parse_severity("cvss braceleted score 7.5") == "high"
    assert parse_severity("cvss ankleted score 7.5") == "high"
    assert parse_severity("cvss brooched score 7.5") == "high"
    assert parse_severity("cvss badged score 7.5") == "high"
    assert parse_severity("cvss medalled score 7.5") == "high"
    assert parse_severity("cvss sashed score 7.5") == "high"
    assert parse_severity("cvss girdled score 7.5") == "high"
    assert parse_severity("cvss corseted score 7.5") == "high"
    assert parse_severity("cvss petticoated score 7.5") == "high"
    assert parse_severity("cvss bloomered score 7.5") == "high"
    assert parse_severity("cvss knickered score 7.5") == "high"
    assert parse_severity("cvss stockinged score 7.5") == "high"
    assert parse_severity("cvss tighted score 7.5") == "high"
    assert parse_severity("cvss legginged score 7.5") == "high"
    assert parse_severity("cvss jeaned score 7.5") == "high"
    assert parse_severity("cvss shorted score 7.5") == "high"
    assert parse_severity("cvss shorted score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 earringed score 7.5") == "high"
    assert parse_severity("7.5 cvss earringed score") == "high"
    assert parse_severity("earringed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 necklaced score 7.5") == "high"
    assert parse_severity("7.5 cvss necklaced score") == "high"
    assert parse_severity("necklaced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 braceleted score 7.5") == "high"
    assert parse_severity("7.5 cvss braceleted score") == "high"
    assert parse_severity("braceleted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 ankleted score 7.5") == "high"
    assert parse_severity("7.5 cvss ankleted score") == "high"
    assert parse_severity("ankleted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 brooched score 7.5") == "high"
    assert parse_severity("7.5 cvss brooched score") == "high"
    assert parse_severity("brooched score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare earringed score, a negative score
    # and a lone version.
    assert parse_severity("cvss earringed score of 11") is None
    assert parse_severity("the cvss earringed score is documented") is None
    assert parse_severity("earringed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_ringed_chained_beaded_jeweled_score_forms():
    # Regression: the ringed, chained, beaded, jeweled, jewelled, tiaraed, diademed, coroneted, orbbed, tattooed, pierced, dyed, bleached, curled, dreadlocked, ponytailed, bearded, mustached, moustached, whiskered, sideburned, balded, freckled and dimpled
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss ringed score 7.5") == "high"
    assert parse_severity("cvss chained score 7.5") == "high"
    assert parse_severity("cvss beaded score 7.5") == "high"
    assert parse_severity("cvss jeweled score 7.5") == "high"
    assert parse_severity("cvss jewelled score 7.5") == "high"
    assert parse_severity("cvss tiaraed score 7.5") == "high"
    assert parse_severity("cvss diademed score 7.5") == "high"
    assert parse_severity("cvss coroneted score 7.5") == "high"
    assert parse_severity("cvss orbbed score 7.5") == "high"
    assert parse_severity("cvss tattooed score 7.5") == "high"
    assert parse_severity("cvss pierced score 7.5") == "high"
    assert parse_severity("cvss dyed score 7.5") == "high"
    assert parse_severity("cvss bleached score 7.5") == "high"
    assert parse_severity("cvss curled score 7.5") == "high"
    assert parse_severity("cvss dreadlocked score 7.5") == "high"
    assert parse_severity("cvss ponytailed score 7.5") == "high"
    assert parse_severity("cvss bearded score 7.5") == "high"
    assert parse_severity("cvss mustached score 7.5") == "high"
    assert parse_severity("cvss moustached score 7.5") == "high"
    assert parse_severity("cvss whiskered score 7.5") == "high"
    assert parse_severity("cvss sideburned score 7.5") == "high"
    assert parse_severity("cvss balded score 7.5") == "high"
    assert parse_severity("cvss freckled score 7.5") == "high"
    assert parse_severity("cvss dimpled score 7.5") == "high"
    assert parse_severity("cvss dimpled score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 ringed score 7.5") == "high"
    assert parse_severity("7.5 cvss ringed score") == "high"
    assert parse_severity("ringed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 chained score 7.5") == "high"
    assert parse_severity("7.5 cvss chained score") == "high"
    assert parse_severity("chained score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 beaded score 7.5") == "high"
    assert parse_severity("7.5 cvss beaded score") == "high"
    assert parse_severity("beaded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 jeweled score 7.5") == "high"
    assert parse_severity("7.5 cvss jeweled score") == "high"
    assert parse_severity("jeweled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 jewelled score 7.5") == "high"
    assert parse_severity("7.5 cvss jewelled score") == "high"
    assert parse_severity("jewelled score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare ringed score, a negative score
    # and a lone version.
    assert parse_severity("cvss ringed score of 11") is None
    assert parse_severity("the cvss ringed score is documented") is None
    assert parse_severity("ringed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_scarred_wrinkled_tanned_sunburned_score_forms():
    # Regression: the scarred, wrinkled, tanned, sunburned, frecklefaced, pockmarked, birthmarked, molefaced, warty, spotty, blotchy, flushed, palefaced, redcheeked, rosycheeked, applecheeked, hollowcheeked, sunkeneyed, baggyeyed, blearyeyed, redeyed, squintyed, crosseyed and walleyed
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss scarred score 7.5") == "high"
    assert parse_severity("cvss wrinkled score 7.5") == "high"
    assert parse_severity("cvss tanned score 7.5") == "high"
    assert parse_severity("cvss sunburned score 7.5") == "high"
    assert parse_severity("cvss frecklefaced score 7.5") == "high"
    assert parse_severity("cvss pockmarked score 7.5") == "high"
    assert parse_severity("cvss birthmarked score 7.5") == "high"
    assert parse_severity("cvss molefaced score 7.5") == "high"
    assert parse_severity("cvss warty score 7.5") == "high"
    assert parse_severity("cvss spotty score 7.5") == "high"
    assert parse_severity("cvss blotchy score 7.5") == "high"
    assert parse_severity("cvss flushed score 7.5") == "high"
    assert parse_severity("cvss palefaced score 7.5") == "high"
    assert parse_severity("cvss redcheeked score 7.5") == "high"
    assert parse_severity("cvss rosycheeked score 7.5") == "high"
    assert parse_severity("cvss applecheeked score 7.5") == "high"
    assert parse_severity("cvss hollowcheeked score 7.5") == "high"
    assert parse_severity("cvss sunkeneyed score 7.5") == "high"
    assert parse_severity("cvss baggyeyed score 7.5") == "high"
    assert parse_severity("cvss blearyeyed score 7.5") == "high"
    assert parse_severity("cvss redeyed score 7.5") == "high"
    assert parse_severity("cvss squintyed score 7.5") == "high"
    assert parse_severity("cvss crosseyed score 7.5") == "high"
    assert parse_severity("cvss walleyed score 7.5") == "high"
    assert parse_severity("cvss walleyed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 scarred score 7.5") == "high"
    assert parse_severity("7.5 cvss scarred score") == "high"
    assert parse_severity("scarred score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 wrinkled score 7.5") == "high"
    assert parse_severity("7.5 cvss wrinkled score") == "high"
    assert parse_severity("wrinkled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 tanned score 7.5") == "high"
    assert parse_severity("7.5 cvss tanned score") == "high"
    assert parse_severity("tanned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 sunburned score 7.5") == "high"
    assert parse_severity("7.5 cvss sunburned score") == "high"
    assert parse_severity("sunburned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 frecklefaced score 7.5") == "high"
    assert parse_severity("7.5 cvss frecklefaced score") == "high"
    assert parse_severity("frecklefaced score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare scarred score, a negative score
    # and a lone version.
    assert parse_severity("cvss scarred score of 11") is None
    assert parse_severity("the cvss scarred score is documented") is None
    assert parse_severity("scarred score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_goateed_stubblefaced_cleanfaced_smoothfaced_score_forms():
    # Regression: the goateed, stubblefaced, cleanfaced, smoothfaced, roughfaced, coarsefaced, finefaced, broadfaced, narrowfaced, longfaced, roundfaced, squarefaced, ovalfaced, heartfaced, diamondfaced, oblongfaced, trianglefaced, pearfaced, eggfaced, moonfaced, horsefaced, monkeyfaced, catfaced and dogfaced
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss goateed score 7.5") == "high"
    assert parse_severity("cvss stubblefaced score 7.5") == "high"
    assert parse_severity("cvss cleanfaced score 7.5") == "high"
    assert parse_severity("cvss smoothfaced score 7.5") == "high"
    assert parse_severity("cvss roughfaced score 7.5") == "high"
    assert parse_severity("cvss coarsefaced score 7.5") == "high"
    assert parse_severity("cvss finefaced score 7.5") == "high"
    assert parse_severity("cvss broadfaced score 7.5") == "high"
    assert parse_severity("cvss narrowfaced score 7.5") == "high"
    assert parse_severity("cvss longfaced score 7.5") == "high"
    assert parse_severity("cvss roundfaced score 7.5") == "high"
    assert parse_severity("cvss squarefaced score 7.5") == "high"
    assert parse_severity("cvss ovalfaced score 7.5") == "high"
    assert parse_severity("cvss heartfaced score 7.5") == "high"
    assert parse_severity("cvss diamondfaced score 7.5") == "high"
    assert parse_severity("cvss oblongfaced score 7.5") == "high"
    assert parse_severity("cvss trianglefaced score 7.5") == "high"
    assert parse_severity("cvss pearfaced score 7.5") == "high"
    assert parse_severity("cvss eggfaced score 7.5") == "high"
    assert parse_severity("cvss moonfaced score 7.5") == "high"
    assert parse_severity("cvss horsefaced score 7.5") == "high"
    assert parse_severity("cvss monkeyfaced score 7.5") == "high"
    assert parse_severity("cvss catfaced score 7.5") == "high"
    assert parse_severity("cvss dogfaced score 7.5") == "high"
    assert parse_severity("cvss dogfaced score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 goateed score 7.5") == "high"
    assert parse_severity("7.5 cvss goateed score") == "high"
    assert parse_severity("goateed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 stubblefaced score 7.5") == "high"
    assert parse_severity("7.5 cvss stubblefaced score") == "high"
    assert parse_severity("stubblefaced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 cleanfaced score 7.5") == "high"
    assert parse_severity("7.5 cvss cleanfaced score") == "high"
    assert parse_severity("cleanfaced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smoothfaced score 7.5") == "high"
    assert parse_severity("7.5 cvss smoothfaced score") == "high"
    assert parse_severity("smoothfaced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 roughfaced score 7.5") == "high"
    assert parse_severity("7.5 cvss roughfaced score") == "high"
    assert parse_severity("roughfaced score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare goateed score, a negative score
    # and a lone version.
    assert parse_severity("cvss goateed score of 11") is None
    assert parse_severity("the cvss goateed score is documented") is None
    assert parse_severity("goateed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bignosed_smallnosed_longnosed_shortnosed_score_forms():
    # Regression: the bignosed, smallnosed, longnosed, shortnosed, flatnosed, broadnosed, narrownosed, sharpnosed, hookednosed, snubnosed, pointynosed, buttonnosed, bulbousnosed, crookednosed, straightnosed, upturnednosed, downturnednosed, romannosed, greeknosed, pugnosed, saddlenosed, beaknosed, hawknosed and skijumpnosed
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss bignosed score 7.5") == "high"
    assert parse_severity("cvss smallnosed score 7.5") == "high"
    assert parse_severity("cvss longnosed score 7.5") == "high"
    assert parse_severity("cvss shortnosed score 7.5") == "high"
    assert parse_severity("cvss flatnosed score 7.5") == "high"
    assert parse_severity("cvss broadnosed score 7.5") == "high"
    assert parse_severity("cvss narrownosed score 7.5") == "high"
    assert parse_severity("cvss sharpnosed score 7.5") == "high"
    assert parse_severity("cvss hookednosed score 7.5") == "high"
    assert parse_severity("cvss snubnosed score 7.5") == "high"
    assert parse_severity("cvss pointynosed score 7.5") == "high"
    assert parse_severity("cvss buttonnosed score 7.5") == "high"
    assert parse_severity("cvss bulbousnosed score 7.5") == "high"
    assert parse_severity("cvss crookednosed score 7.5") == "high"
    assert parse_severity("cvss straightnosed score 7.5") == "high"
    assert parse_severity("cvss upturnednosed score 7.5") == "high"
    assert parse_severity("cvss downturnednosed score 7.5") == "high"
    assert parse_severity("cvss romannosed score 7.5") == "high"
    assert parse_severity("cvss greeknosed score 7.5") == "high"
    assert parse_severity("cvss pugnosed score 7.5") == "high"
    assert parse_severity("cvss saddlenosed score 7.5") == "high"
    assert parse_severity("cvss beaknosed score 7.5") == "high"
    assert parse_severity("cvss hawknosed score 7.5") == "high"
    assert parse_severity("cvss skijumpnosed score 7.5") == "high"
    assert parse_severity("cvss skijumpnosed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bignosed score 7.5") == "high"
    assert parse_severity("7.5 cvss bignosed score") == "high"
    assert parse_severity("bignosed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallnosed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallnosed score") == "high"
    assert parse_severity("smallnosed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longnosed score 7.5") == "high"
    assert parse_severity("7.5 cvss longnosed score") == "high"
    assert parse_severity("longnosed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortnosed score 7.5") == "high"
    assert parse_severity("7.5 cvss shortnosed score") == "high"
    assert parse_severity("shortnosed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 flatnosed score 7.5") == "high"
    assert parse_severity("7.5 cvss flatnosed score") == "high"
    assert parse_severity("flatnosed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bignosed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bignosed score of 11") is None
    assert parse_severity("the cvss bignosed score is documented") is None
    assert parse_severity("bignosed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigeared_smalleared_longeared_shorteared_score_forms():
    # Regression: the bigeared, smalleared, longeared, shorteared, flateared, roundeared, pointedeared, droopyeared, floppyeared, stickouteared, cauliflowereared, batteared, mouseeared, donkeyeared, rabbiteared, dogeared, cateared, pigeared, coweared, horseeared, monkeyeared, elfeared, pixieeared and goblineared
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss bigeared score 7.5") == "high"
    assert parse_severity("cvss smalleared score 7.5") == "high"
    assert parse_severity("cvss longeared score 7.5") == "high"
    assert parse_severity("cvss shorteared score 7.5") == "high"
    assert parse_severity("cvss flateared score 7.5") == "high"
    assert parse_severity("cvss roundeared score 7.5") == "high"
    assert parse_severity("cvss pointedeared score 7.5") == "high"
    assert parse_severity("cvss droopyeared score 7.5") == "high"
    assert parse_severity("cvss floppyeared score 7.5") == "high"
    assert parse_severity("cvss stickouteared score 7.5") == "high"
    assert parse_severity("cvss cauliflowereared score 7.5") == "high"
    assert parse_severity("cvss batteared score 7.5") == "high"
    assert parse_severity("cvss mouseeared score 7.5") == "high"
    assert parse_severity("cvss donkeyeared score 7.5") == "high"
    assert parse_severity("cvss rabbiteared score 7.5") == "high"
    assert parse_severity("cvss dogeared score 7.5") == "high"
    assert parse_severity("cvss cateared score 7.5") == "high"
    assert parse_severity("cvss pigeared score 7.5") == "high"
    assert parse_severity("cvss coweared score 7.5") == "high"
    assert parse_severity("cvss horseeared score 7.5") == "high"
    assert parse_severity("cvss monkeyeared score 7.5") == "high"
    assert parse_severity("cvss elfeared score 7.5") == "high"
    assert parse_severity("cvss pixieeared score 7.5") == "high"
    assert parse_severity("cvss goblineared score 7.5") == "high"
    assert parse_severity("cvss goblineared score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigeared score 7.5") == "high"
    assert parse_severity("7.5 cvss bigeared score") == "high"
    assert parse_severity("bigeared score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalleared score 7.5") == "high"
    assert parse_severity("7.5 cvss smalleared score") == "high"
    assert parse_severity("smalleared score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longeared score 7.5") == "high"
    assert parse_severity("7.5 cvss longeared score") == "high"
    assert parse_severity("longeared score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shorteared score 7.5") == "high"
    assert parse_severity("7.5 cvss shorteared score") == "high"
    assert parse_severity("shorteared score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 flateared score 7.5") == "high"
    assert parse_severity("7.5 cvss flateared score") == "high"
    assert parse_severity("flateared score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigeared score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigeared score of 11") is None
    assert parse_severity("the cvss bigeared score is documented") is None
    assert parse_severity("bigeared score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigmouthed_smallmouthed_widemouthed_narrowmouthed_score_forms():
    # Regression: the bigmouthed, smallmouthed, widemouthed, narrowmouthed, fullmouthed, thinmouthed, broadmouthed, largemouthed, loudmouthed, foulmouthed, pottymouthed, mealymouthed, tightmouthed, openmouthed, closemouthed, drymouthed, cottonmouthed, frothmouthed, foammouthed, honeymouthed, sweetmouthed, bittermouthed, fishmouthed and frogmouthed
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss bigmouthed score 7.5") == "high"
    assert parse_severity("cvss smallmouthed score 7.5") == "high"
    assert parse_severity("cvss widemouthed score 7.5") == "high"
    assert parse_severity("cvss narrowmouthed score 7.5") == "high"
    assert parse_severity("cvss fullmouthed score 7.5") == "high"
    assert parse_severity("cvss thinmouthed score 7.5") == "high"
    assert parse_severity("cvss broadmouthed score 7.5") == "high"
    assert parse_severity("cvss largemouthed score 7.5") == "high"
    assert parse_severity("cvss loudmouthed score 7.5") == "high"
    assert parse_severity("cvss foulmouthed score 7.5") == "high"
    assert parse_severity("cvss pottymouthed score 7.5") == "high"
    assert parse_severity("cvss mealymouthed score 7.5") == "high"
    assert parse_severity("cvss tightmouthed score 7.5") == "high"
    assert parse_severity("cvss openmouthed score 7.5") == "high"
    assert parse_severity("cvss closemouthed score 7.5") == "high"
    assert parse_severity("cvss drymouthed score 7.5") == "high"
    assert parse_severity("cvss cottonmouthed score 7.5") == "high"
    assert parse_severity("cvss frothmouthed score 7.5") == "high"
    assert parse_severity("cvss foammouthed score 7.5") == "high"
    assert parse_severity("cvss honeymouthed score 7.5") == "high"
    assert parse_severity("cvss sweetmouthed score 7.5") == "high"
    assert parse_severity("cvss bittermouthed score 7.5") == "high"
    assert parse_severity("cvss fishmouthed score 7.5") == "high"
    assert parse_severity("cvss frogmouthed score 7.5") == "high"
    assert parse_severity("cvss frogmouthed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigmouthed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigmouthed score") == "high"
    assert parse_severity("bigmouthed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallmouthed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallmouthed score") == "high"
    assert parse_severity("smallmouthed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 widemouthed score 7.5") == "high"
    assert parse_severity("7.5 cvss widemouthed score") == "high"
    assert parse_severity("widemouthed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 narrowmouthed score 7.5") == "high"
    assert parse_severity("7.5 cvss narrowmouthed score") == "high"
    assert parse_severity("narrowmouthed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 fullmouthed score 7.5") == "high"
    assert parse_severity("7.5 cvss fullmouthed score") == "high"
    assert parse_severity("fullmouthed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigmouthed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigmouthed score of 11") is None
    assert parse_severity("the cvss bigmouthed score is documented") is None
    assert parse_severity("bigmouthed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_biglipped_smalllipped_fulllipped_thinlipped_score_forms():
    # Regression: the biglipped, smalllipped, fulllipped, thinlipped, thicklipped, widelipped,
    # narrowlipped, broadlipped, longlipped, shortlipped, redlipped, pinklipped, palelipped,
    # darklipped, drylipped, wetlipped, softlipped, hardlipped, looselipped, tightlipped,
    # openlipped, closedlipped, bluelipped and whitelipped
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss biglipped score 7.5") == "high"
    assert parse_severity("cvss smalllipped score 7.5") == "high"
    assert parse_severity("cvss fulllipped score 7.5") == "high"
    assert parse_severity("cvss thinlipped score 7.5") == "high"
    assert parse_severity("cvss thicklipped score 7.5") == "high"
    assert parse_severity("cvss widelipped score 7.5") == "high"
    assert parse_severity("cvss narrowlipped score 7.5") == "high"
    assert parse_severity("cvss broadlipped score 7.5") == "high"
    assert parse_severity("cvss longlipped score 7.5") == "high"
    assert parse_severity("cvss shortlipped score 7.5") == "high"
    assert parse_severity("cvss redlipped score 7.5") == "high"
    assert parse_severity("cvss pinklipped score 7.5") == "high"
    assert parse_severity("cvss palelipped score 7.5") == "high"
    assert parse_severity("cvss darklipped score 7.5") == "high"
    assert parse_severity("cvss drylipped score 7.5") == "high"
    assert parse_severity("cvss wetlipped score 7.5") == "high"
    assert parse_severity("cvss softlipped score 7.5") == "high"
    assert parse_severity("cvss hardlipped score 7.5") == "high"
    assert parse_severity("cvss looselipped score 7.5") == "high"
    assert parse_severity("cvss tightlipped score 7.5") == "high"
    assert parse_severity("cvss openlipped score 7.5") == "high"
    assert parse_severity("cvss closedlipped score 7.5") == "high"
    assert parse_severity("cvss bluelipped score 7.5") == "high"
    assert parse_severity("cvss whitelipped score 7.5") == "high"
    assert parse_severity("cvss whitelipped score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 biglipped score 7.5") == "high"
    assert parse_severity("7.5 cvss biglipped score") == "high"
    assert parse_severity("biglipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalllipped score 7.5") == "high"
    assert parse_severity("7.5 cvss smalllipped score") == "high"
    assert parse_severity("smalllipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 fulllipped score 7.5") == "high"
    assert parse_severity("7.5 cvss fulllipped score") == "high"
    assert parse_severity("fulllipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 thinlipped score 7.5") == "high"
    assert parse_severity("7.5 cvss thinlipped score") == "high"
    assert parse_severity("thinlipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 thicklipped score 7.5") == "high"
    assert parse_severity("7.5 cvss thicklipped score") == "high"
    assert parse_severity("thicklipped score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare biglipped score, a negative score
    # and a lone version.
    assert parse_severity("cvss biglipped score of 11") is None
    assert parse_severity("the cvss biglipped score is documented") is None
    assert parse_severity("biglipped score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigtoothed_smalltoothed_longtoothed_shorttoothed_score_forms():
    # Regression: the bigtoothed, smalltoothed, longtoothed, shorttoothed, sharptoothed, blunttoothed,
    # crookedtoothed, straighttoothed, gappedtoothed, bucktoothed, snaggletoothed, goldtoothed, silvertoothed,
    # irontoothed, steeltoothed, woodentoothed, whitetoothed, yellowtoothed, blacktoothed, rottentoothed,
    # missingtoothed, crowdedtoothed, spacedtoothed and eventoothed
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss bigtoothed score 7.5") == "high"
    assert parse_severity("cvss smalltoothed score 7.5") == "high"
    assert parse_severity("cvss longtoothed score 7.5") == "high"
    assert parse_severity("cvss shorttoothed score 7.5") == "high"
    assert parse_severity("cvss sharptoothed score 7.5") == "high"
    assert parse_severity("cvss blunttoothed score 7.5") == "high"
    assert parse_severity("cvss crookedtoothed score 7.5") == "high"
    assert parse_severity("cvss straighttoothed score 7.5") == "high"
    assert parse_severity("cvss gappedtoothed score 7.5") == "high"
    assert parse_severity("cvss bucktoothed score 7.5") == "high"
    assert parse_severity("cvss snaggletoothed score 7.5") == "high"
    assert parse_severity("cvss goldtoothed score 7.5") == "high"
    assert parse_severity("cvss silvertoothed score 7.5") == "high"
    assert parse_severity("cvss irontoothed score 7.5") == "high"
    assert parse_severity("cvss steeltoothed score 7.5") == "high"
    assert parse_severity("cvss woodentoothed score 7.5") == "high"
    assert parse_severity("cvss whitetoothed score 7.5") == "high"
    assert parse_severity("cvss yellowtoothed score 7.5") == "high"
    assert parse_severity("cvss blacktoothed score 7.5") == "high"
    assert parse_severity("cvss rottentoothed score 7.5") == "high"
    assert parse_severity("cvss missingtoothed score 7.5") == "high"
    assert parse_severity("cvss crowdedtoothed score 7.5") == "high"
    assert parse_severity("cvss spacedtoothed score 7.5") == "high"
    assert parse_severity("cvss eventoothed score 7.5") == "high"
    assert parse_severity("cvss eventoothed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigtoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigtoothed score") == "high"
    assert parse_severity("bigtoothed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalltoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss smalltoothed score") == "high"
    assert parse_severity("smalltoothed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longtoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss longtoothed score") == "high"
    assert parse_severity("longtoothed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shorttoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss shorttoothed score") == "high"
    assert parse_severity("shorttoothed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 sharptoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss sharptoothed score") == "high"
    assert parse_severity("sharptoothed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigtoothed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigtoothed score of 11") is None
    assert parse_severity("the cvss bigtoothed score is documented") is None
    assert parse_severity("bigtoothed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigchinned_smallchinned_longchinned_shortchinned_score_forms():
    # Regression: the bigchinned, smallchinned, longchinned, shortchinned, squarechinned, roundchinned,
    # pointedchinned, doublechinned, cleftchinned, dimpledchinned, firmchinned, weakchinned, strongchinned,
    # broadchinned, narrowchinned, smoothchinned, roughchinned, hairychinned, beardedchinned, cleancutchinned,
    # juttingchinned, recedingchinned, prominentchinned and stubblychinned
    # qualifiers recorded no severity, and a version stated
    # first recorded the version number's band instead of the
    # stated score's.
    assert parse_severity("cvss bigchinned score 7.5") == "high"
    assert parse_severity("cvss smallchinned score 7.5") == "high"
    assert parse_severity("cvss longchinned score 7.5") == "high"
    assert parse_severity("cvss shortchinned score 7.5") == "high"
    assert parse_severity("cvss squarechinned score 7.5") == "high"
    assert parse_severity("cvss roundchinned score 7.5") == "high"
    assert parse_severity("cvss pointedchinned score 7.5") == "high"
    assert parse_severity("cvss doublechinned score 7.5") == "high"
    assert parse_severity("cvss cleftchinned score 7.5") == "high"
    assert parse_severity("cvss dimpledchinned score 7.5") == "high"
    assert parse_severity("cvss firmchinned score 7.5") == "high"
    assert parse_severity("cvss weakchinned score 7.5") == "high"
    assert parse_severity("cvss strongchinned score 7.5") == "high"
    assert parse_severity("cvss broadchinned score 7.5") == "high"
    assert parse_severity("cvss narrowchinned score 7.5") == "high"
    assert parse_severity("cvss smoothchinned score 7.5") == "high"
    assert parse_severity("cvss roughchinned score 7.5") == "high"
    assert parse_severity("cvss hairychinned score 7.5") == "high"
    assert parse_severity("cvss beardedchinned score 7.5") == "high"
    assert parse_severity("cvss cleancutchinned score 7.5") == "high"
    assert parse_severity("cvss juttingchinned score 7.5") == "high"
    assert parse_severity("cvss recedingchinned score 7.5") == "high"
    assert parse_severity("cvss prominentchinned score 7.5") == "high"
    assert parse_severity("cvss stubblychinned score 7.5") == "high"
    assert parse_severity("cvss stubblychinned score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigchinned score 7.5") == "high"
    assert parse_severity("7.5 cvss bigchinned score") == "high"
    assert parse_severity("bigchinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallchinned score 7.5") == "high"
    assert parse_severity("7.5 cvss smallchinned score") == "high"
    assert parse_severity("smallchinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longchinned score 7.5") == "high"
    assert parse_severity("7.5 cvss longchinned score") == "high"
    assert parse_severity("longchinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortchinned score 7.5") == "high"
    assert parse_severity("7.5 cvss shortchinned score") == "high"
    assert parse_severity("shortchinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarechinned score 7.5") == "high"
    assert parse_severity("7.5 cvss squarechinned score") == "high"
    assert parse_severity("squarechinned score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigchinned score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigchinned score of 11") is None
    assert parse_severity("the cvss bigchinned score is documented") is None
    assert parse_severity("bigchinned score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigjawed_smalljawed_longjawed_shortjawed_score_forms():
    # Regression: The bigjawed, smalljawed, longjawed, shortjawed, squarejawed, roundjawed,
    # pointedjawed, strongjawed, weakjawed, firmjawed, broadjawed, narrowjawed, heavyjawed,
    # lightjawed, thickjawed, thinjawed, widejawed, juttingjawed, recedingjawed,
    # prominentjawed, lanternjawed, ironjawed, steeljawed and slackjawed qualifiers recorded
    # no severity, and a version stated first recorded the version number's band instead of
    # the stated score's.
    assert parse_severity("cvss bigjawed score 7.5") == "high"
    assert parse_severity("cvss smalljawed score 7.5") == "high"
    assert parse_severity("cvss longjawed score 7.5") == "high"
    assert parse_severity("cvss shortjawed score 7.5") == "high"
    assert parse_severity("cvss squarejawed score 7.5") == "high"
    assert parse_severity("cvss roundjawed score 7.5") == "high"
    assert parse_severity("cvss pointedjawed score 7.5") == "high"
    assert parse_severity("cvss strongjawed score 7.5") == "high"
    assert parse_severity("cvss weakjawed score 7.5") == "high"
    assert parse_severity("cvss firmjawed score 7.5") == "high"
    assert parse_severity("cvss broadjawed score 7.5") == "high"
    assert parse_severity("cvss narrowjawed score 7.5") == "high"
    assert parse_severity("cvss heavyjawed score 7.5") == "high"
    assert parse_severity("cvss lightjawed score 7.5") == "high"
    assert parse_severity("cvss thickjawed score 7.5") == "high"
    assert parse_severity("cvss thinjawed score 7.5") == "high"
    assert parse_severity("cvss widejawed score 7.5") == "high"
    assert parse_severity("cvss juttingjawed score 7.5") == "high"
    assert parse_severity("cvss recedingjawed score 7.5") == "high"
    assert parse_severity("cvss prominentjawed score 7.5") == "high"
    assert parse_severity("cvss lanternjawed score 7.5") == "high"
    assert parse_severity("cvss ironjawed score 7.5") == "high"
    assert parse_severity("cvss steeljawed score 7.5") == "high"
    assert parse_severity("cvss slackjawed score 7.5") == "high"
    assert parse_severity("cvss slackjawed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigjawed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigjawed score") == "high"
    assert parse_severity("bigjawed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalljawed score 7.5") == "high"
    assert parse_severity("7.5 cvss smalljawed score") == "high"
    assert parse_severity("smalljawed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longjawed score 7.5") == "high"
    assert parse_severity("7.5 cvss longjawed score") == "high"
    assert parse_severity("longjawed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortjawed score 7.5") == "high"
    assert parse_severity("7.5 cvss shortjawed score") == "high"
    assert parse_severity("shortjawed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarejawed score 7.5") == "high"
    assert parse_severity("7.5 cvss squarejawed score") == "high"
    assert parse_severity("squarejawed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigjawed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigjawed score of 11") is None
    assert parse_severity("the cvss bigjawed score is documented") is None
    assert parse_severity("bigjawed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bignecked_smallnecked_longnecked_shortnecked_score_forms():
    # Regression: The bignecked, smallnecked, longnecked, shortnecked, squarenecked,
    # roundnecked, pointednecked, strongnecked, weaknecked, firmnecked, broadnecked,
    # narrownecked, heavynecked, lightnecked, thicknecked, thinnecked, widenecked,
    # juttingnecked, recedingnecked, prominentnecked, lanternnecked, ironnecked, steelnecked
    # and slacknecked qualifiers recorded no severity, and a version stated first recorded the
    # version number's band instead of the stated score's.
    assert parse_severity("cvss bignecked score 7.5") == "high"
    assert parse_severity("cvss smallnecked score 7.5") == "high"
    assert parse_severity("cvss longnecked score 7.5") == "high"
    assert parse_severity("cvss shortnecked score 7.5") == "high"
    assert parse_severity("cvss squarenecked score 7.5") == "high"
    assert parse_severity("cvss roundnecked score 7.5") == "high"
    assert parse_severity("cvss pointednecked score 7.5") == "high"
    assert parse_severity("cvss strongnecked score 7.5") == "high"
    assert parse_severity("cvss weaknecked score 7.5") == "high"
    assert parse_severity("cvss firmnecked score 7.5") == "high"
    assert parse_severity("cvss broadnecked score 7.5") == "high"
    assert parse_severity("cvss narrownecked score 7.5") == "high"
    assert parse_severity("cvss heavynecked score 7.5") == "high"
    assert parse_severity("cvss lightnecked score 7.5") == "high"
    assert parse_severity("cvss thicknecked score 7.5") == "high"
    assert parse_severity("cvss thinnecked score 7.5") == "high"
    assert parse_severity("cvss widenecked score 7.5") == "high"
    assert parse_severity("cvss juttingnecked score 7.5") == "high"
    assert parse_severity("cvss recedingnecked score 7.5") == "high"
    assert parse_severity("cvss prominentnecked score 7.5") == "high"
    assert parse_severity("cvss lanternnecked score 7.5") == "high"
    assert parse_severity("cvss ironnecked score 7.5") == "high"
    assert parse_severity("cvss steelnecked score 7.5") == "high"
    assert parse_severity("cvss slacknecked score 7.5") == "high"
    assert parse_severity("cvss slacknecked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bignecked score 7.5") == "high"
    assert parse_severity("7.5 cvss bignecked score") == "high"
    assert parse_severity("bignecked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallnecked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallnecked score") == "high"
    assert parse_severity("smallnecked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longnecked score 7.5") == "high"
    assert parse_severity("7.5 cvss longnecked score") == "high"
    assert parse_severity("longnecked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortnecked score 7.5") == "high"
    assert parse_severity("7.5 cvss shortnecked score") == "high"
    assert parse_severity("shortnecked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarenecked score 7.5") == "high"
    assert parse_severity("7.5 cvss squarenecked score") == "high"
    assert parse_severity("squarenecked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bignecked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bignecked score of 11") is None
    assert parse_severity("the cvss bignecked score is documented") is None
    assert parse_severity("bignecked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigbrowed_smallbrowed_longbrowed_shortbrowed_score_forms():
    # Regression: The bigbrowed, smallbrowed, longbrowed, shortbrowed, squarebrowed,
    # roundbrowed, pointedbrowed, strongbrowed, weakbrowed, firmbrowed, broadbrowed,
    # narrowbrowed, heavybrowed, lightbrowed, thickbrowed, thinbrowed, widebrowed,
    # juttingbrowed, recedingbrowed, prominentbrowed, lanternbrowed, ironbrowed, steelbrowed
    # and slackbrowed qualifiers recorded no severity, and a version stated first recorded the
    # version number's band instead of the stated score's.
    assert parse_severity("cvss bigbrowed score 7.5") == "high"
    assert parse_severity("cvss smallbrowed score 7.5") == "high"
    assert parse_severity("cvss longbrowed score 7.5") == "high"
    assert parse_severity("cvss shortbrowed score 7.5") == "high"
    assert parse_severity("cvss squarebrowed score 7.5") == "high"
    assert parse_severity("cvss roundbrowed score 7.5") == "high"
    assert parse_severity("cvss pointedbrowed score 7.5") == "high"
    assert parse_severity("cvss strongbrowed score 7.5") == "high"
    assert parse_severity("cvss weakbrowed score 7.5") == "high"
    assert parse_severity("cvss firmbrowed score 7.5") == "high"
    assert parse_severity("cvss broadbrowed score 7.5") == "high"
    assert parse_severity("cvss narrowbrowed score 7.5") == "high"
    assert parse_severity("cvss heavybrowed score 7.5") == "high"
    assert parse_severity("cvss lightbrowed score 7.5") == "high"
    assert parse_severity("cvss thickbrowed score 7.5") == "high"
    assert parse_severity("cvss thinbrowed score 7.5") == "high"
    assert parse_severity("cvss widebrowed score 7.5") == "high"
    assert parse_severity("cvss juttingbrowed score 7.5") == "high"
    assert parse_severity("cvss recedingbrowed score 7.5") == "high"
    assert parse_severity("cvss prominentbrowed score 7.5") == "high"
    assert parse_severity("cvss lanternbrowed score 7.5") == "high"
    assert parse_severity("cvss ironbrowed score 7.5") == "high"
    assert parse_severity("cvss steelbrowed score 7.5") == "high"
    assert parse_severity("cvss slackbrowed score 7.5") == "high"
    assert parse_severity("cvss slackbrowed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigbrowed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbrowed score") == "high"
    assert parse_severity("bigbrowed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbrowed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbrowed score") == "high"
    assert parse_severity("smallbrowed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbrowed score 7.5") == "high"
    assert parse_severity("7.5 cvss longbrowed score") == "high"
    assert parse_severity("longbrowed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortbrowed score 7.5") == "high"
    assert parse_severity("7.5 cvss shortbrowed score") == "high"
    assert parse_severity("shortbrowed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarebrowed score 7.5") == "high"
    assert parse_severity("7.5 cvss squarebrowed score") == "high"
    assert parse_severity("squarebrowed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigbrowed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigbrowed score of 11") is None
    assert parse_severity("the cvss bigbrowed score is documented") is None
    assert parse_severity("bigbrowed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigcheeked_smallcheeked_longcheeked_shortcheeked_score_forms():
    # Regression: The bigcheeked, smallcheeked, longcheeked, shortcheeked, squarecheeked,
    # roundcheeked, pointedcheeked, strongcheeked, weakcheeked, firmcheeked, broadcheeked,
    # narrowcheeked, heavycheeked, lightcheeked, thickcheeked, thincheeked, widecheeked,
    # juttingcheeked, recedingcheeked, prominentcheeked, lanterncheeked, ironcheeked, steelcheeked
    # and slackcheeked qualifiers recorded no severity, and a version stated first recorded the
    # version number's band instead of the stated score's.
    assert parse_severity("cvss bigcheeked score 7.5") == "high"
    assert parse_severity("cvss smallcheeked score 7.5") == "high"
    assert parse_severity("cvss longcheeked score 7.5") == "high"
    assert parse_severity("cvss shortcheeked score 7.5") == "high"
    assert parse_severity("cvss squarecheeked score 7.5") == "high"
    assert parse_severity("cvss roundcheeked score 7.5") == "high"
    assert parse_severity("cvss pointedcheeked score 7.5") == "high"
    assert parse_severity("cvss strongcheeked score 7.5") == "high"
    assert parse_severity("cvss weakcheeked score 7.5") == "high"
    assert parse_severity("cvss firmcheeked score 7.5") == "high"
    assert parse_severity("cvss broadcheeked score 7.5") == "high"
    assert parse_severity("cvss narrowcheeked score 7.5") == "high"
    assert parse_severity("cvss heavycheeked score 7.5") == "high"
    assert parse_severity("cvss lightcheeked score 7.5") == "high"
    assert parse_severity("cvss thickcheeked score 7.5") == "high"
    assert parse_severity("cvss thincheeked score 7.5") == "high"
    assert parse_severity("cvss widecheeked score 7.5") == "high"
    assert parse_severity("cvss juttingcheeked score 7.5") == "high"
    assert parse_severity("cvss recedingcheeked score 7.5") == "high"
    assert parse_severity("cvss prominentcheeked score 7.5") == "high"
    assert parse_severity("cvss lanterncheeked score 7.5") == "high"
    assert parse_severity("cvss ironcheeked score 7.5") == "high"
    assert parse_severity("cvss steelcheeked score 7.5") == "high"
    assert parse_severity("cvss slackcheeked score 7.5") == "high"
    assert parse_severity("cvss slackcheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigcheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigcheeked score") == "high"
    assert parse_severity("bigcheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallcheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallcheeked score") == "high"
    assert parse_severity("smallcheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longcheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longcheeked score") == "high"
    assert parse_severity("longcheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortcheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss shortcheeked score") == "high"
    assert parse_severity("shortcheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarecheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss squarecheeked score") == "high"
    assert parse_severity("squarecheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigcheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigcheeked score of 11") is None
    assert parse_severity("the cvss bigcheeked score is documented") is None
    assert parse_severity("bigcheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigforeheaded_smallforeheaded_longforeheaded_shortforeheaded_score_forms():
    # Regression: The bigforeheaded, smallforeheaded, longforeheaded, shortforeheaded,
    # squareforeheaded, roundforeheaded, pointedforeheaded, strongforeheaded,
    # weakforeheaded, firmforeheaded, broadforeheaded, narrowforeheaded, heavyforeheaded,
    # lightforeheaded, thickforeheaded, thinforeheaded, wideforeheaded, juttingforeheaded,
    # recedingforeheaded, prominentforeheaded, lanternforeheaded, ironforeheaded,
    # steelforeheaded and slackforeheaded qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigforeheaded score 7.5") == "high"
    assert parse_severity("cvss smallforeheaded score 7.5") == "high"
    assert parse_severity("cvss longforeheaded score 7.5") == "high"
    assert parse_severity("cvss shortforeheaded score 7.5") == "high"
    assert parse_severity("cvss squareforeheaded score 7.5") == "high"
    assert parse_severity("cvss roundforeheaded score 7.5") == "high"
    assert parse_severity("cvss pointedforeheaded score 7.5") == "high"
    assert parse_severity("cvss strongforeheaded score 7.5") == "high"
    assert parse_severity("cvss weakforeheaded score 7.5") == "high"
    assert parse_severity("cvss firmforeheaded score 7.5") == "high"
    assert parse_severity("cvss broadforeheaded score 7.5") == "high"
    assert parse_severity("cvss narrowforeheaded score 7.5") == "high"
    assert parse_severity("cvss heavyforeheaded score 7.5") == "high"
    assert parse_severity("cvss lightforeheaded score 7.5") == "high"
    assert parse_severity("cvss thickforeheaded score 7.5") == "high"
    assert parse_severity("cvss thinforeheaded score 7.5") == "high"
    assert parse_severity("cvss wideforeheaded score 7.5") == "high"
    assert parse_severity("cvss juttingforeheaded score 7.5") == "high"
    assert parse_severity("cvss recedingforeheaded score 7.5") == "high"
    assert parse_severity("cvss prominentforeheaded score 7.5") == "high"
    assert parse_severity("cvss lanternforeheaded score 7.5") == "high"
    assert parse_severity("cvss ironforeheaded score 7.5") == "high"
    assert parse_severity("cvss steelforeheaded score 7.5") == "high"
    assert parse_severity("cvss slackforeheaded score 7.5") == "high"
    assert parse_severity("cvss slackforeheaded score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigforeheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss bigforeheaded score") == "high"
    assert parse_severity("bigforeheaded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallforeheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss smallforeheaded score") == "high"
    assert parse_severity("smallforeheaded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longforeheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss longforeheaded score") == "high"
    assert parse_severity("longforeheaded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortforeheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss shortforeheaded score") == "high"
    assert parse_severity("shortforeheaded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squareforeheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss squareforeheaded score") == "high"
    assert parse_severity("squareforeheaded score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigforeheaded score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigforeheaded score of 11") is None
    assert parse_severity("the cvss bigforeheaded score is documented") is None
    assert parse_severity("bigforeheaded score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigeyed_smalleyed_longeyed_shorteyed_score_forms():
    # Regression: The bigeyed, smalleyed, longeyed, shorteyed,
    # squareeyed, roundeyed, pointedeyed, strongeyed,
    # weakeyed, firmeyed, broadeyed, narroweyed, heavyeyed,
    # lighteyed, thickeyed, thineyed, wideeyed, juttingeyed,
    # recedingeyed, prominenteyed, lanterneyed, ironeyed,
    # steeleyed and slackeyed qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigeyed score 7.5") == "high"
    assert parse_severity("cvss smalleyed score 7.5") == "high"
    assert parse_severity("cvss longeyed score 7.5") == "high"
    assert parse_severity("cvss shorteyed score 7.5") == "high"
    assert parse_severity("cvss squareeyed score 7.5") == "high"
    assert parse_severity("cvss roundeyed score 7.5") == "high"
    assert parse_severity("cvss pointedeyed score 7.5") == "high"
    assert parse_severity("cvss strongeyed score 7.5") == "high"
    assert parse_severity("cvss weakeyed score 7.5") == "high"
    assert parse_severity("cvss firmeyed score 7.5") == "high"
    assert parse_severity("cvss broadeyed score 7.5") == "high"
    assert parse_severity("cvss narroweyed score 7.5") == "high"
    assert parse_severity("cvss heavyeyed score 7.5") == "high"
    assert parse_severity("cvss lighteyed score 7.5") == "high"
    assert parse_severity("cvss thickeyed score 7.5") == "high"
    assert parse_severity("cvss thineyed score 7.5") == "high"
    assert parse_severity("cvss wideeyed score 7.5") == "high"
    assert parse_severity("cvss juttingeyed score 7.5") == "high"
    assert parse_severity("cvss recedingeyed score 7.5") == "high"
    assert parse_severity("cvss prominenteyed score 7.5") == "high"
    assert parse_severity("cvss lanterneyed score 7.5") == "high"
    assert parse_severity("cvss ironeyed score 7.5") == "high"
    assert parse_severity("cvss steeleyed score 7.5") == "high"
    assert parse_severity("cvss slackeyed score 7.5") == "high"
    assert parse_severity("cvss slackeyed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigeyed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigeyed score") == "high"
    assert parse_severity("bigeyed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalleyed score 7.5") == "high"
    assert parse_severity("7.5 cvss smalleyed score") == "high"
    assert parse_severity("smalleyed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longeyed score 7.5") == "high"
    assert parse_severity("7.5 cvss longeyed score") == "high"
    assert parse_severity("longeyed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shorteyed score 7.5") == "high"
    assert parse_severity("7.5 cvss shorteyed score") == "high"
    assert parse_severity("shorteyed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squareeyed score 7.5") == "high"
    assert parse_severity("7.5 cvss squareeyed score") == "high"
    assert parse_severity("squareeyed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigeyed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigeyed score of 11") is None
    assert parse_severity("the cvss bigeyed score is documented") is None
    assert parse_severity("bigeyed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigheaded_smallheaded_longheaded_shortheaded_score_forms():
    # Regression: The bigheaded, smallheaded, longheaded, shortheaded,
    # squareheaded, roundheaded, pointedheaded, strongheaded,
    # weakheaded, firmheaded, broadheaded, narrowheaded, heavyheaded,
    # lightheaded, thickheaded, thinheaded, wideheaded, juttingheaded,
    # recedingheaded, prominentheaded, lanternheaded, ironheaded,
    # steelheaded and slackheaded qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigheaded score 7.5") == "high"
    assert parse_severity("cvss smallheaded score 7.5") == "high"
    assert parse_severity("cvss longheaded score 7.5") == "high"
    assert parse_severity("cvss shortheaded score 7.5") == "high"
    assert parse_severity("cvss squareheaded score 7.5") == "high"
    assert parse_severity("cvss roundheaded score 7.5") == "high"
    assert parse_severity("cvss pointedheaded score 7.5") == "high"
    assert parse_severity("cvss strongheaded score 7.5") == "high"
    assert parse_severity("cvss weakheaded score 7.5") == "high"
    assert parse_severity("cvss firmheaded score 7.5") == "high"
    assert parse_severity("cvss broadheaded score 7.5") == "high"
    assert parse_severity("cvss narrowheaded score 7.5") == "high"
    assert parse_severity("cvss heavyheaded score 7.5") == "high"
    assert parse_severity("cvss lightheaded score 7.5") == "high"
    assert parse_severity("cvss thickheaded score 7.5") == "high"
    assert parse_severity("cvss thinheaded score 7.5") == "high"
    assert parse_severity("cvss wideheaded score 7.5") == "high"
    assert parse_severity("cvss juttingheaded score 7.5") == "high"
    assert parse_severity("cvss recedingheaded score 7.5") == "high"
    assert parse_severity("cvss prominentheaded score 7.5") == "high"
    assert parse_severity("cvss lanternheaded score 7.5") == "high"
    assert parse_severity("cvss ironheaded score 7.5") == "high"
    assert parse_severity("cvss steelheaded score 7.5") == "high"
    assert parse_severity("cvss slackheaded score 7.5") == "high"
    assert parse_severity("cvss slackheaded score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss bigheaded score") == "high"
    assert parse_severity("bigheaded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss smallheaded score") == "high"
    assert parse_severity("smallheaded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss longheaded score") == "high"
    assert parse_severity("longheaded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss shortheaded score") == "high"
    assert parse_severity("shortheaded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squareheaded score 7.5") == "high"
    assert parse_severity("7.5 cvss squareheaded score") == "high"
    assert parse_severity("squareheaded score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigheaded score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigheaded score of 11") is None
    assert parse_severity("the cvss bigheaded score is documented") is None
    assert parse_severity("bigheaded score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bighaired_smallhaired_longhaired_shorthaired_score_forms():
    # Regression: The bighaired, smallhaired, longhaired, shorthaired,
    # squarehaired, roundhaired, pointedhaired, stronghaired,
    # weakhaired, firmhaired, broadhaired, narrowhaired,
    # heavyhaired, lighthaired, thickhaired, thinhaired,
    # widehaired, juttinghaired, recedinghaired,
    # prominenthaired, lanternhaired, ironhaired, steelhaired,
    # slackhaired qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bighaired score 7.5") == "high"
    assert parse_severity("cvss smallhaired score 7.5") == "high"
    assert parse_severity("cvss longhaired score 7.5") == "high"
    assert parse_severity("cvss shorthaired score 7.5") == "high"
    assert parse_severity("cvss squarehaired score 7.5") == "high"
    assert parse_severity("cvss roundhaired score 7.5") == "high"
    assert parse_severity("cvss pointedhaired score 7.5") == "high"
    assert parse_severity("cvss stronghaired score 7.5") == "high"
    assert parse_severity("cvss weakhaired score 7.5") == "high"
    assert parse_severity("cvss firmhaired score 7.5") == "high"
    assert parse_severity("cvss broadhaired score 7.5") == "high"
    assert parse_severity("cvss narrowhaired score 7.5") == "high"
    assert parse_severity("cvss heavyhaired score 7.5") == "high"
    assert parse_severity("cvss lighthaired score 7.5") == "high"
    assert parse_severity("cvss thickhaired score 7.5") == "high"
    assert parse_severity("cvss thinhaired score 7.5") == "high"
    assert parse_severity("cvss widehaired score 7.5") == "high"
    assert parse_severity("cvss juttinghaired score 7.5") == "high"
    assert parse_severity("cvss recedinghaired score 7.5") == "high"
    assert parse_severity("cvss prominenthaired score 7.5") == "high"
    assert parse_severity("cvss lanternhaired score 7.5") == "high"
    assert parse_severity("cvss ironhaired score 7.5") == "high"
    assert parse_severity("cvss steelhaired score 7.5") == "high"
    assert parse_severity("cvss slackhaired score 7.5") == "high"
    assert parse_severity("cvss slackhaired score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bighaired score 7.5") == "high"
    assert parse_severity("7.5 cvss bighaired score") == "high"
    assert parse_severity("bighaired score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallhaired score 7.5") == "high"
    assert parse_severity("7.5 cvss smallhaired score") == "high"
    assert parse_severity("smallhaired score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longhaired score 7.5") == "high"
    assert parse_severity("7.5 cvss longhaired score") == "high"
    assert parse_severity("longhaired score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shorthaired score 7.5") == "high"
    assert parse_severity("7.5 cvss shorthaired score") == "high"
    assert parse_severity("shorthaired score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarehaired score 7.5") == "high"
    assert parse_severity("7.5 cvss squarehaired score") == "high"
    assert parse_severity("squarehaired score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bighaired score, a negative score
    # and a lone version.
    assert parse_severity("cvss bighaired score of 11") is None
    assert parse_severity("the cvss bighaired score is documented") is None
    assert parse_severity("bighaired score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigtongued_smalltongued_longtongued_shorttongued_score_forms():
    # Regression: The bigtongued, smalltongued, longtongued, shorttongued,
    # squaretongued, roundtongued, pointedtongued, strongtongued,
    # weaktongued, firmtongued, broadtongued, narrowtongued,
    # heavytongued, lighttongued, thicktongued, thintongued,
    # widetongued, juttingtongued, recedingtongued,
    # prominenttongued, lanterntongued, irontongued, steeltongued,
    # slacktongued qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigtongued score 7.5") == "high"
    assert parse_severity("cvss smalltongued score 7.5") == "high"
    assert parse_severity("cvss longtongued score 7.5") == "high"
    assert parse_severity("cvss shorttongued score 7.5") == "high"
    assert parse_severity("cvss squaretongued score 7.5") == "high"
    assert parse_severity("cvss roundtongued score 7.5") == "high"
    assert parse_severity("cvss pointedtongued score 7.5") == "high"
    assert parse_severity("cvss strongtongued score 7.5") == "high"
    assert parse_severity("cvss weaktongued score 7.5") == "high"
    assert parse_severity("cvss firmtongued score 7.5") == "high"
    assert parse_severity("cvss broadtongued score 7.5") == "high"
    assert parse_severity("cvss narrowtongued score 7.5") == "high"
    assert parse_severity("cvss heavytongued score 7.5") == "high"
    assert parse_severity("cvss lighttongued score 7.5") == "high"
    assert parse_severity("cvss thicktongued score 7.5") == "high"
    assert parse_severity("cvss thintongued score 7.5") == "high"
    assert parse_severity("cvss widetongued score 7.5") == "high"
    assert parse_severity("cvss juttingtongued score 7.5") == "high"
    assert parse_severity("cvss recedingtongued score 7.5") == "high"
    assert parse_severity("cvss prominenttongued score 7.5") == "high"
    assert parse_severity("cvss lanterntongued score 7.5") == "high"
    assert parse_severity("cvss irontongued score 7.5") == "high"
    assert parse_severity("cvss steeltongued score 7.5") == "high"
    assert parse_severity("cvss slacktongued score 7.5") == "high"
    assert parse_severity("cvss slacktongued score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigtongued score 7.5") == "high"
    assert parse_severity("7.5 cvss bigtongued score") == "high"
    assert parse_severity("bigtongued score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalltongued score 7.5") == "high"
    assert parse_severity("7.5 cvss smalltongued score") == "high"
    assert parse_severity("smalltongued score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longtongued score 7.5") == "high"
    assert parse_severity("7.5 cvss longtongued score") == "high"
    assert parse_severity("longtongued score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shorttongued score 7.5") == "high"
    assert parse_severity("7.5 cvss shorttongued score") == "high"
    assert parse_severity("shorttongued score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squaretongued score 7.5") == "high"
    assert parse_severity("7.5 cvss squaretongued score") == "high"
    assert parse_severity("squaretongued score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigtongued score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigtongued score of 11") is None
    assert parse_severity("the cvss bigtongued score is documented") is None
    assert parse_severity("bigtongued score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigskinned_smallskinned_longskinned_shortskinned_score_forms():
    # Regression: The bigskinned, smallskinned, longskinned, shortskinned,
    # squareskinned, roundskinned, pointedskinned, strongskinned,
    # weakskinned, firmskinned, broadskinned, narrowskinned,
    # heavyskinned, lightskinned, thickskinned, thinskinned,
    # wideskinned, juttingskinned, recedingskinned, prominentskinned,
    # prominentskinned, lanternskinned, ironskinned, steelskinned,
    # slackskinned qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigskinned score 7.5") == "high"
    assert parse_severity("cvss smallskinned score 7.5") == "high"
    assert parse_severity("cvss longskinned score 7.5") == "high"
    assert parse_severity("cvss shortskinned score 7.5") == "high"
    assert parse_severity("cvss squareskinned score 7.5") == "high"
    assert parse_severity("cvss roundskinned score 7.5") == "high"
    assert parse_severity("cvss pointedskinned score 7.5") == "high"
    assert parse_severity("cvss strongskinned score 7.5") == "high"
    assert parse_severity("cvss weakskinned score 7.5") == "high"
    assert parse_severity("cvss firmskinned score 7.5") == "high"
    assert parse_severity("cvss broadskinned score 7.5") == "high"
    assert parse_severity("cvss narrowskinned score 7.5") == "high"
    assert parse_severity("cvss heavyskinned score 7.5") == "high"
    assert parse_severity("cvss lightskinned score 7.5") == "high"
    assert parse_severity("cvss thickskinned score 7.5") == "high"
    assert parse_severity("cvss thinskinned score 7.5") == "high"
    assert parse_severity("cvss wideskinned score 7.5") == "high"
    assert parse_severity("cvss juttingskinned score 7.5") == "high"
    assert parse_severity("cvss recedingskinned score 7.5") == "high"
    assert parse_severity("cvss prominentskinned score 7.5") == "high"
    assert parse_severity("cvss lanternskinned score 7.5") == "high"
    assert parse_severity("cvss ironskinned score 7.5") == "high"
    assert parse_severity("cvss steelskinned score 7.5") == "high"
    assert parse_severity("cvss slackskinned score 7.5") == "high"
    assert parse_severity("cvss slackskinned score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigskinned score 7.5") == "high"
    assert parse_severity("7.5 cvss bigskinned score") == "high"
    assert parse_severity("bigskinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallskinned score 7.5") == "high"
    assert parse_severity("7.5 cvss smallskinned score") == "high"
    assert parse_severity("smallskinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longskinned score 7.5") == "high"
    assert parse_severity("7.5 cvss longskinned score") == "high"
    assert parse_severity("longskinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortskinned score 7.5") == "high"
    assert parse_severity("7.5 cvss shortskinned score") == "high"
    assert parse_severity("shortskinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squareskinned score 7.5") == "high"
    assert parse_severity("7.5 cvss squareskinned score") == "high"
    assert parse_severity("squareskinned score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigskinned score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigskinned score of 11") is None
    assert parse_severity("the cvss bigskinned score is documented") is None
    assert parse_severity("bigskinned score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigbodied_smallbodied_longbodied_shortbodied_score_forms():
    # Regression: The bigbodied, smallbodied, longbodied, shortbodied, squarebodied, roundbodied, pointedbodied, strongbodied, weakbodied, firmbodied, broadbodied, narrowbodied, heavybodied, lightbodied, thickbodied, thinbodied, widebodied, juttingbodied, recedingbodied, prominentbodied, lanternbodied, ironbodied, steelbodied,
    # slackbodied qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigbodied score 7.5") == "high"
    assert parse_severity("cvss smallbodied score 7.5") == "high"
    assert parse_severity("cvss longbodied score 7.5") == "high"
    assert parse_severity("cvss shortbodied score 7.5") == "high"
    assert parse_severity("cvss squarebodied score 7.5") == "high"
    assert parse_severity("cvss roundbodied score 7.5") == "high"
    assert parse_severity("cvss pointedbodied score 7.5") == "high"
    assert parse_severity("cvss strongbodied score 7.5") == "high"
    assert parse_severity("cvss weakbodied score 7.5") == "high"
    assert parse_severity("cvss firmbodied score 7.5") == "high"
    assert parse_severity("cvss broadbodied score 7.5") == "high"
    assert parse_severity("cvss narrowbodied score 7.5") == "high"
    assert parse_severity("cvss heavybodied score 7.5") == "high"
    assert parse_severity("cvss lightbodied score 7.5") == "high"
    assert parse_severity("cvss thickbodied score 7.5") == "high"
    assert parse_severity("cvss thinbodied score 7.5") == "high"
    assert parse_severity("cvss widebodied score 7.5") == "high"
    assert parse_severity("cvss juttingbodied score 7.5") == "high"
    assert parse_severity("cvss recedingbodied score 7.5") == "high"
    assert parse_severity("cvss prominentbodied score 7.5") == "high"
    assert parse_severity("cvss lanternbodied score 7.5") == "high"
    assert parse_severity("cvss ironbodied score 7.5") == "high"
    assert parse_severity("cvss steelbodied score 7.5") == "high"
    assert parse_severity("cvss slackbodied score 7.5") == "high"
    assert parse_severity("cvss slackbodied score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigbodied score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbodied score") == "high"
    assert parse_severity("bigbodied score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbodied score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbodied score") == "high"
    assert parse_severity("smallbodied score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbodied score 7.5") == "high"
    assert parse_severity("7.5 cvss longbodied score") == "high"
    assert parse_severity("longbodied score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortbodied score 7.5") == "high"
    assert parse_severity("7.5 cvss shortbodied score") == "high"
    assert parse_severity("shortbodied score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarebodied score 7.5") == "high"
    assert parse_severity("7.5 cvss squarebodied score") == "high"
    assert parse_severity("squarebodied score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigbodied score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigbodied score of 11") is None
    assert parse_severity("the cvss bigbodied score is documented") is None
    assert parse_severity("bigbodied score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigchested_smallchested_longchested_shortchested_score_forms():
    # Regression: The bigchested, smallchested, longchested, shortchested, squarechested, roundchested, pointedchested, strongchested, weakchested, firmchested, broadchested, narrowchested, heavychested, lightchested, thickchested, thinchested, widechested, juttingchested, recedingchested, prominentchested, lanternchested, ironchested, steelchested,
    # slackchested qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigchested score 7.5") == "high"
    assert parse_severity("cvss smallchested score 7.5") == "high"
    assert parse_severity("cvss longchested score 7.5") == "high"
    assert parse_severity("cvss shortchested score 7.5") == "high"
    assert parse_severity("cvss squarechested score 7.5") == "high"
    assert parse_severity("cvss roundchested score 7.5") == "high"
    assert parse_severity("cvss pointedchested score 7.5") == "high"
    assert parse_severity("cvss strongchested score 7.5") == "high"
    assert parse_severity("cvss weakchested score 7.5") == "high"
    assert parse_severity("cvss firmchested score 7.5") == "high"
    assert parse_severity("cvss broadchested score 7.5") == "high"
    assert parse_severity("cvss narrowchested score 7.5") == "high"
    assert parse_severity("cvss heavychested score 7.5") == "high"
    assert parse_severity("cvss lightchested score 7.5") == "high"
    assert parse_severity("cvss thickchested score 7.5") == "high"
    assert parse_severity("cvss thinchested score 7.5") == "high"
    assert parse_severity("cvss widechested score 7.5") == "high"
    assert parse_severity("cvss juttingchested score 7.5") == "high"
    assert parse_severity("cvss recedingchested score 7.5") == "high"
    assert parse_severity("cvss prominentchested score 7.5") == "high"
    assert parse_severity("cvss lanternchested score 7.5") == "high"
    assert parse_severity("cvss ironchested score 7.5") == "high"
    assert parse_severity("cvss steelchested score 7.5") == "high"
    assert parse_severity("cvss slackchested score 7.5") == "high"
    assert parse_severity("cvss slackchested score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigchested score 7.5") == "high"
    assert parse_severity("7.5 cvss bigchested score") == "high"
    assert parse_severity("bigchested score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallchested score 7.5") == "high"
    assert parse_severity("7.5 cvss smallchested score") == "high"
    assert parse_severity("smallchested score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longchested score 7.5") == "high"
    assert parse_severity("7.5 cvss longchested score") == "high"
    assert parse_severity("longchested score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortchested score 7.5") == "high"
    assert parse_severity("7.5 cvss shortchested score") == "high"
    assert parse_severity("shortchested score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarechested score 7.5") == "high"
    assert parse_severity("7.5 cvss squarechested score") == "high"
    assert parse_severity("squarechested score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigchested score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigchested score of 11") is None
    assert parse_severity("the cvss bigchested score is documented") is None
    assert parse_severity("bigchested score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigshouldered_smallshouldered_longshouldered_shortshouldered_score_forms():
    # Regression: The bigshouldered, smallshouldered, longshouldered, shortshouldered, squareshouldered, roundshouldered, pointedshouldered, strongshouldered, weakshouldered, firmshouldered, broadshouldered, narrowshouldered, heavyshouldered, lightshouldered, thickshouldered, thinshouldered, wideshouldered, juttingshouldered, recedingshouldered, prominentshouldered, lanternshouldered, ironshouldered, steelshouldered,
    # slackshouldered qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigshouldered score 7.5") == "high"
    assert parse_severity("cvss smallshouldered score 7.5") == "high"
    assert parse_severity("cvss longshouldered score 7.5") == "high"
    assert parse_severity("cvss shortshouldered score 7.5") == "high"
    assert parse_severity("cvss squareshouldered score 7.5") == "high"
    assert parse_severity("cvss roundshouldered score 7.5") == "high"
    assert parse_severity("cvss pointedshouldered score 7.5") == "high"
    assert parse_severity("cvss strongshouldered score 7.5") == "high"
    assert parse_severity("cvss weakshouldered score 7.5") == "high"
    assert parse_severity("cvss firmshouldered score 7.5") == "high"
    assert parse_severity("cvss broadshouldered score 7.5") == "high"
    assert parse_severity("cvss narrowshouldered score 7.5") == "high"
    assert parse_severity("cvss heavyshouldered score 7.5") == "high"
    assert parse_severity("cvss lightshouldered score 7.5") == "high"
    assert parse_severity("cvss thickshouldered score 7.5") == "high"
    assert parse_severity("cvss thinshouldered score 7.5") == "high"
    assert parse_severity("cvss wideshouldered score 7.5") == "high"
    assert parse_severity("cvss juttingshouldered score 7.5") == "high"
    assert parse_severity("cvss recedingshouldered score 7.5") == "high"
    assert parse_severity("cvss prominentshouldered score 7.5") == "high"
    assert parse_severity("cvss lanternshouldered score 7.5") == "high"
    assert parse_severity("cvss ironshouldered score 7.5") == "high"
    assert parse_severity("cvss steelshouldered score 7.5") == "high"
    assert parse_severity("cvss slackshouldered score 7.5") == "high"
    assert parse_severity("cvss slackshouldered score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigshouldered score 7.5") == "high"
    assert parse_severity("7.5 cvss bigshouldered score") == "high"
    assert parse_severity("bigshouldered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallshouldered score 7.5") == "high"
    assert parse_severity("7.5 cvss smallshouldered score") == "high"
    assert parse_severity("smallshouldered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longshouldered score 7.5") == "high"
    assert parse_severity("7.5 cvss longshouldered score") == "high"
    assert parse_severity("longshouldered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortshouldered score 7.5") == "high"
    assert parse_severity("7.5 cvss shortshouldered score") == "high"
    assert parse_severity("shortshouldered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squareshouldered score 7.5") == "high"
    assert parse_severity("7.5 cvss squareshouldered score") == "high"
    assert parse_severity("squareshouldered score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigshouldered score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigshouldered score of 11") is None
    assert parse_severity("the cvss bigshouldered score is documented") is None
    assert parse_severity("bigshouldered score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigarmed_smallarmed_longarmed_shortarmed_score_forms():
    # Regression: The bigarmed, smallarmed, longarmed, shortarmed, squarearmed, roundarmed, pointedarmed, strongarmed, weakarmed, firmarmed, broadarmed, narrowarmed, heavyarmed, lightarmed, thickarmed, thinarmed, widearmed, juttingarmed, recedingarmed, prominentarmed, lanternarmed, ironarmed, steelarmed,
    # slackarmed qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigarmed score 7.5") == "high"
    assert parse_severity("cvss smallarmed score 7.5") == "high"
    assert parse_severity("cvss longarmed score 7.5") == "high"
    assert parse_severity("cvss shortarmed score 7.5") == "high"
    assert parse_severity("cvss squarearmed score 7.5") == "high"
    assert parse_severity("cvss roundarmed score 7.5") == "high"
    assert parse_severity("cvss pointedarmed score 7.5") == "high"
    assert parse_severity("cvss strongarmed score 7.5") == "high"
    assert parse_severity("cvss weakarmed score 7.5") == "high"
    assert parse_severity("cvss firmarmed score 7.5") == "high"
    assert parse_severity("cvss broadarmed score 7.5") == "high"
    assert parse_severity("cvss narrowarmed score 7.5") == "high"
    assert parse_severity("cvss heavyarmed score 7.5") == "high"
    assert parse_severity("cvss lightarmed score 7.5") == "high"
    assert parse_severity("cvss thickarmed score 7.5") == "high"
    assert parse_severity("cvss thinarmed score 7.5") == "high"
    assert parse_severity("cvss widearmed score 7.5") == "high"
    assert parse_severity("cvss juttingarmed score 7.5") == "high"
    assert parse_severity("cvss recedingarmed score 7.5") == "high"
    assert parse_severity("cvss prominentarmed score 7.5") == "high"
    assert parse_severity("cvss lanternarmed score 7.5") == "high"
    assert parse_severity("cvss ironarmed score 7.5") == "high"
    assert parse_severity("cvss steelarmed score 7.5") == "high"
    assert parse_severity("cvss slackarmed score 7.5") == "high"
    assert parse_severity("cvss slackarmed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigarmed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigarmed score") == "high"
    assert parse_severity("bigarmed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallarmed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallarmed score") == "high"
    assert parse_severity("smallarmed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longarmed score 7.5") == "high"
    assert parse_severity("7.5 cvss longarmed score") == "high"
    assert parse_severity("longarmed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortarmed score 7.5") == "high"
    assert parse_severity("7.5 cvss shortarmed score") == "high"
    assert parse_severity("shortarmed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarearmed score 7.5") == "high"
    assert parse_severity("7.5 cvss squarearmed score") == "high"
    assert parse_severity("squarearmed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigarmed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigarmed score of 11") is None
    assert parse_severity("the cvss bigarmed score is documented") is None
    assert parse_severity("bigarmed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_biglegged_smalllegged_longlegged_shortlegged_score_forms():
    # Regression: The biglegged, smalllegged, longlegged, shortlegged, squarelegged, roundlegged, pointedlegged, stronglegged, weaklegged, firmlegged, broadlegged, narrowlegged, heavylegged, lightlegged, thicklegged, thinlegged, widelegged, juttinglegged, recedinglegged, prominentlegged, lanternlegged, ironlegged, steellegged,
    # slacklegged qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss biglegged score 7.5") == "high"
    assert parse_severity("cvss smalllegged score 7.5") == "high"
    assert parse_severity("cvss longlegged score 7.5") == "high"
    assert parse_severity("cvss shortlegged score 7.5") == "high"
    assert parse_severity("cvss squarelegged score 7.5") == "high"
    assert parse_severity("cvss roundlegged score 7.5") == "high"
    assert parse_severity("cvss pointedlegged score 7.5") == "high"
    assert parse_severity("cvss stronglegged score 7.5") == "high"
    assert parse_severity("cvss weaklegged score 7.5") == "high"
    assert parse_severity("cvss firmlegged score 7.5") == "high"
    assert parse_severity("cvss broadlegged score 7.5") == "high"
    assert parse_severity("cvss narrowlegged score 7.5") == "high"
    assert parse_severity("cvss heavylegged score 7.5") == "high"
    assert parse_severity("cvss lightlegged score 7.5") == "high"
    assert parse_severity("cvss thicklegged score 7.5") == "high"
    assert parse_severity("cvss thinlegged score 7.5") == "high"
    assert parse_severity("cvss widelegged score 7.5") == "high"
    assert parse_severity("cvss juttinglegged score 7.5") == "high"
    assert parse_severity("cvss recedinglegged score 7.5") == "high"
    assert parse_severity("cvss prominentlegged score 7.5") == "high"
    assert parse_severity("cvss lanternlegged score 7.5") == "high"
    assert parse_severity("cvss ironlegged score 7.5") == "high"
    assert parse_severity("cvss steellegged score 7.5") == "high"
    assert parse_severity("cvss slacklegged score 7.5") == "high"
    assert parse_severity("cvss slacklegged score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 biglegged score 7.5") == "high"
    assert parse_severity("7.5 cvss biglegged score") == "high"
    assert parse_severity("biglegged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalllegged score 7.5") == "high"
    assert parse_severity("7.5 cvss smalllegged score") == "high"
    assert parse_severity("smalllegged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longlegged score 7.5") == "high"
    assert parse_severity("7.5 cvss longlegged score") == "high"
    assert parse_severity("longlegged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortlegged score 7.5") == "high"
    assert parse_severity("7.5 cvss shortlegged score") == "high"
    assert parse_severity("shortlegged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarelegged score 7.5") == "high"
    assert parse_severity("7.5 cvss squarelegged score") == "high"
    assert parse_severity("squarelegged score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare biglegged score, a negative score
    # and a lone version.
    assert parse_severity("cvss biglegged score of 11") is None
    assert parse_severity("the cvss biglegged score is documented") is None
    assert parse_severity("biglegged score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bighearted_smallhearted_longhearted_shorthearted_score_forms():
    # Regression: The bighearted, smallhearted, longhearted, shorthearted, squarehearted, roundhearted, pointedhearted, stronghearted, weakhearted, firmhearted, broadhearted, narrowhearted, heavyhearted, lighthearted, thickhearted, thinhearted, widehearted, juttinghearted, recedinghearted, prominenthearted, lanternhearted, ironhearted, steelhearted,
    # slackhearted qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bighearted score 7.5") == "high"
    assert parse_severity("cvss smallhearted score 7.5") == "high"
    assert parse_severity("cvss longhearted score 7.5") == "high"
    assert parse_severity("cvss shorthearted score 7.5") == "high"
    assert parse_severity("cvss squarehearted score 7.5") == "high"
    assert parse_severity("cvss roundhearted score 7.5") == "high"
    assert parse_severity("cvss pointedhearted score 7.5") == "high"
    assert parse_severity("cvss stronghearted score 7.5") == "high"
    assert parse_severity("cvss weakhearted score 7.5") == "high"
    assert parse_severity("cvss firmhearted score 7.5") == "high"
    assert parse_severity("cvss broadhearted score 7.5") == "high"
    assert parse_severity("cvss narrowhearted score 7.5") == "high"
    assert parse_severity("cvss heavyhearted score 7.5") == "high"
    assert parse_severity("cvss lighthearted score 7.5") == "high"
    assert parse_severity("cvss thickhearted score 7.5") == "high"
    assert parse_severity("cvss thinhearted score 7.5") == "high"
    assert parse_severity("cvss widehearted score 7.5") == "high"
    assert parse_severity("cvss juttinghearted score 7.5") == "high"
    assert parse_severity("cvss recedinghearted score 7.5") == "high"
    assert parse_severity("cvss prominenthearted score 7.5") == "high"
    assert parse_severity("cvss lanternhearted score 7.5") == "high"
    assert parse_severity("cvss ironhearted score 7.5") == "high"
    assert parse_severity("cvss steelhearted score 7.5") == "high"
    assert parse_severity("cvss slackhearted score 7.5") == "high"
    assert parse_severity("cvss slackhearted score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bighearted score 7.5") == "high"
    assert parse_severity("7.5 cvss bighearted score") == "high"
    assert parse_severity("bighearted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallhearted score 7.5") == "high"
    assert parse_severity("7.5 cvss smallhearted score") == "high"
    assert parse_severity("smallhearted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longhearted score 7.5") == "high"
    assert parse_severity("7.5 cvss longhearted score") == "high"
    assert parse_severity("longhearted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shorthearted score 7.5") == "high"
    assert parse_severity("7.5 cvss shorthearted score") == "high"
    assert parse_severity("shorthearted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarehearted score 7.5") == "high"
    assert parse_severity("7.5 cvss squarehearted score") == "high"
    assert parse_severity("squarehearted score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bighearted score, a negative score
    # and a lone version.
    assert parse_severity("cvss bighearted score of 11") is None
    assert parse_severity("the cvss bighearted score is documented") is None
    assert parse_severity("bighearted score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bighanded_smallhanded_longhanded_shorthanded_score_forms():
    # Regression: The bighanded, smallhanded, longhanded, shorthanded, squarehanded, roundhanded, pointedhanded, stronghanded, weakhanded, firmhanded, broadhanded, narrowhanded, heavyhanded, lighthanded, thickhanded, thinhanded, widehanded, juttinghanded, recedinghanded, prominenthanded, lanternhanded, ironhanded, steelhanded, slackhanded,
    # qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bighanded score 7.5") == "high"
    assert parse_severity("cvss smallhanded score 7.5") == "high"
    assert parse_severity("cvss longhanded score 7.5") == "high"
    assert parse_severity("cvss shorthanded score 7.5") == "high"
    assert parse_severity("cvss squarehanded score 7.5") == "high"
    assert parse_severity("cvss roundhanded score 7.5") == "high"
    assert parse_severity("cvss pointedhanded score 7.5") == "high"
    assert parse_severity("cvss stronghanded score 7.5") == "high"
    assert parse_severity("cvss weakhanded score 7.5") == "high"
    assert parse_severity("cvss firmhanded score 7.5") == "high"
    assert parse_severity("cvss broadhanded score 7.5") == "high"
    assert parse_severity("cvss narrowhanded score 7.5") == "high"
    assert parse_severity("cvss heavyhanded score 7.5") == "high"
    assert parse_severity("cvss lighthanded score 7.5") == "high"
    assert parse_severity("cvss thickhanded score 7.5") == "high"
    assert parse_severity("cvss thinhanded score 7.5") == "high"
    assert parse_severity("cvss widehanded score 7.5") == "high"
    assert parse_severity("cvss juttinghanded score 7.5") == "high"
    assert parse_severity("cvss recedinghanded score 7.5") == "high"
    assert parse_severity("cvss prominenthanded score 7.5") == "high"
    assert parse_severity("cvss lanternhanded score 7.5") == "high"
    assert parse_severity("cvss ironhanded score 7.5") == "high"
    assert parse_severity("cvss steelhanded score 7.5") == "high"
    assert parse_severity("cvss slackhanded score 7.5") == "high"
    assert parse_severity("cvss slackhanded score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bighanded score 7.5") == "high"
    assert parse_severity("7.5 cvss bighanded score") == "high"
    assert parse_severity("bighanded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallhanded score 7.5") == "high"
    assert parse_severity("7.5 cvss smallhanded score") == "high"
    assert parse_severity("smallhanded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longhanded score 7.5") == "high"
    assert parse_severity("7.5 cvss longhanded score") == "high"
    assert parse_severity("longhanded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shorthanded score 7.5") == "high"
    assert parse_severity("7.5 cvss shorthanded score") == "high"
    assert parse_severity("shorthanded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarehanded score 7.5") == "high"
    assert parse_severity("7.5 cvss squarehanded score") == "high"
    assert parse_severity("squarehanded score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bighanded score, a negative score
    # and a lone version.
    assert parse_severity("cvss bighanded score of 11") is None
    assert parse_severity("the cvss bighanded score is documented") is None
    assert parse_severity("bighanded score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigbacked_smallbacked_longbacked_shortbacked_score_forms():
    # Regression: The bigbacked, smallbacked, longbacked, shortbacked, squarebacked, roundbacked, pointedbacked, strongbacked, weakbacked, firmbacked, broadbacked, narrowbacked, heavybacked, lightbacked, thickbacked, thinbacked, widebacked, juttingbacked, recedingbacked, prominentbacked, lanternbacked, ironbacked, steelbacked, slackbacked,
    # qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigbacked score 7.5") == "high"
    assert parse_severity("cvss smallbacked score 7.5") == "high"
    assert parse_severity("cvss longbacked score 7.5") == "high"
    assert parse_severity("cvss shortbacked score 7.5") == "high"
    assert parse_severity("cvss squarebacked score 7.5") == "high"
    assert parse_severity("cvss roundbacked score 7.5") == "high"
    assert parse_severity("cvss pointedbacked score 7.5") == "high"
    assert parse_severity("cvss strongbacked score 7.5") == "high"
    assert parse_severity("cvss weakbacked score 7.5") == "high"
    assert parse_severity("cvss firmbacked score 7.5") == "high"
    assert parse_severity("cvss broadbacked score 7.5") == "high"
    assert parse_severity("cvss narrowbacked score 7.5") == "high"
    assert parse_severity("cvss heavybacked score 7.5") == "high"
    assert parse_severity("cvss lightbacked score 7.5") == "high"
    assert parse_severity("cvss thickbacked score 7.5") == "high"
    assert parse_severity("cvss thinbacked score 7.5") == "high"
    assert parse_severity("cvss widebacked score 7.5") == "high"
    assert parse_severity("cvss juttingbacked score 7.5") == "high"
    assert parse_severity("cvss recedingbacked score 7.5") == "high"
    assert parse_severity("cvss prominentbacked score 7.5") == "high"
    assert parse_severity("cvss lanternbacked score 7.5") == "high"
    assert parse_severity("cvss ironbacked score 7.5") == "high"
    assert parse_severity("cvss steelbacked score 7.5") == "high"
    assert parse_severity("cvss slackbacked score 7.5") == "high"
    assert parse_severity("cvss slackbacked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigbacked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbacked score") == "high"
    assert parse_severity("bigbacked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbacked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbacked score") == "high"
    assert parse_severity("smallbacked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbacked score 7.5") == "high"
    assert parse_severity("7.5 cvss longbacked score") == "high"
    assert parse_severity("longbacked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortbacked score 7.5") == "high"
    assert parse_severity("7.5 cvss shortbacked score") == "high"
    assert parse_severity("shortbacked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarebacked score 7.5") == "high"
    assert parse_severity("7.5 cvss squarebacked score") == "high"
    assert parse_severity("squarebacked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigbacked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigbacked score of 11") is None
    assert parse_severity("the cvss bigbacked score is documented") is None
    assert parse_severity("bigbacked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigfooted_smallfooted_longfooted_shortfooted_score_forms():
    # Regression: The bigfooted, smallfooted, longfooted, shortfooted, squarefooted, roundfooted, pointedfooted, strongfooted, weakfooted, firmfooted, broadfooted, narrowfooted, heavyfooted, lightfooted, thickfooted, thinfooted, widefooted, juttingfooted, recedingfooted, prominentfooted, lanternfooted, ironfooted, steelfooted, slackfooted,
    # qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigfooted score 7.5") == "high"
    assert parse_severity("cvss smallfooted score 7.5") == "high"
    assert parse_severity("cvss longfooted score 7.5") == "high"
    assert parse_severity("cvss shortfooted score 7.5") == "high"
    assert parse_severity("cvss squarefooted score 7.5") == "high"
    assert parse_severity("cvss roundfooted score 7.5") == "high"
    assert parse_severity("cvss pointedfooted score 7.5") == "high"
    assert parse_severity("cvss strongfooted score 7.5") == "high"
    assert parse_severity("cvss weakfooted score 7.5") == "high"
    assert parse_severity("cvss firmfooted score 7.5") == "high"
    assert parse_severity("cvss broadfooted score 7.5") == "high"
    assert parse_severity("cvss narrowfooted score 7.5") == "high"
    assert parse_severity("cvss heavyfooted score 7.5") == "high"
    assert parse_severity("cvss lightfooted score 7.5") == "high"
    assert parse_severity("cvss thickfooted score 7.5") == "high"
    assert parse_severity("cvss thinfooted score 7.5") == "high"
    assert parse_severity("cvss widefooted score 7.5") == "high"
    assert parse_severity("cvss juttingfooted score 7.5") == "high"
    assert parse_severity("cvss recedingfooted score 7.5") == "high"
    assert parse_severity("cvss prominentfooted score 7.5") == "high"
    assert parse_severity("cvss lanternfooted score 7.5") == "high"
    assert parse_severity("cvss ironfooted score 7.5") == "high"
    assert parse_severity("cvss steelfooted score 7.5") == "high"
    assert parse_severity("cvss slackfooted score 7.5") == "high"
    assert parse_severity("cvss slackfooted score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigfooted score 7.5") == "high"
    assert parse_severity("7.5 cvss bigfooted score") == "high"
    assert parse_severity("bigfooted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallfooted score 7.5") == "high"
    assert parse_severity("7.5 cvss smallfooted score") == "high"
    assert parse_severity("smallfooted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longfooted score 7.5") == "high"
    assert parse_severity("7.5 cvss longfooted score") == "high"
    assert parse_severity("longfooted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortfooted score 7.5") == "high"
    assert parse_severity("7.5 cvss shortfooted score") == "high"
    assert parse_severity("shortfooted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarefooted score 7.5") == "high"
    assert parse_severity("7.5 cvss squarefooted score") == "high"
    assert parse_severity("squarefooted score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigfooted score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigfooted score of 11") is None
    assert parse_severity("the cvss bigfooted score is documented") is None
    assert parse_severity("bigfooted score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigbellied_smallbellied_longbellied_shortbellied_score_forms():
    # Regression: The bigbellied, smallbellied, longbellied, shortbellied, squarebellied, roundbellied, pointedbellied, strongbellied, weakbellied, firmbellied, broadbellied, narrowbellied, heavybellied, lightbellied, thickbellied, thinbellied, widebellied, juttingbellied, recedingbellied, prominentbellied, lanternbellied, ironbellied, steelbellied, slackbellied,
    # qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigbellied score 7.5") == "high"
    assert parse_severity("cvss smallbellied score 7.5") == "high"
    assert parse_severity("cvss longbellied score 7.5") == "high"
    assert parse_severity("cvss shortbellied score 7.5") == "high"
    assert parse_severity("cvss squarebellied score 7.5") == "high"
    assert parse_severity("cvss roundbellied score 7.5") == "high"
    assert parse_severity("cvss pointedbellied score 7.5") == "high"
    assert parse_severity("cvss strongbellied score 7.5") == "high"
    assert parse_severity("cvss weakbellied score 7.5") == "high"
    assert parse_severity("cvss firmbellied score 7.5") == "high"
    assert parse_severity("cvss broadbellied score 7.5") == "high"
    assert parse_severity("cvss narrowbellied score 7.5") == "high"
    assert parse_severity("cvss heavybellied score 7.5") == "high"
    assert parse_severity("cvss lightbellied score 7.5") == "high"
    assert parse_severity("cvss thickbellied score 7.5") == "high"
    assert parse_severity("cvss thinbellied score 7.5") == "high"
    assert parse_severity("cvss widebellied score 7.5") == "high"
    assert parse_severity("cvss juttingbellied score 7.5") == "high"
    assert parse_severity("cvss recedingbellied score 7.5") == "high"
    assert parse_severity("cvss prominentbellied score 7.5") == "high"
    assert parse_severity("cvss lanternbellied score 7.5") == "high"
    assert parse_severity("cvss ironbellied score 7.5") == "high"
    assert parse_severity("cvss steelbellied score 7.5") == "high"
    assert parse_severity("cvss slackbellied score 7.5") == "high"
    assert parse_severity("cvss slackbellied score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigbellied score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbellied score") == "high"
    assert parse_severity("bigbellied score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbellied score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbellied score") == "high"
    assert parse_severity("smallbellied score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbellied score 7.5") == "high"
    assert parse_severity("7.5 cvss longbellied score") == "high"
    assert parse_severity("longbellied score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortbellied score 7.5") == "high"
    assert parse_severity("7.5 cvss shortbellied score") == "high"
    assert parse_severity("shortbellied score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarebellied score 7.5") == "high"
    assert parse_severity("7.5 cvss squarebellied score") == "high"
    assert parse_severity("squarebellied score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigbellied score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigbellied score of 11") is None
    assert parse_severity("the cvss bigbellied score is documented") is None
    assert parse_severity("bigbellied score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigboned_smallboned_longboned_shortboned_score_forms():
    # Regression: The bigboned, smallboned, longboned, shortboned, squareboned, roundboned, pointedboned, strongboned, weakboned, firmboned, broadboned, narrowboned, heavyboned, lightboned, thickboned, thinboned, wideboned, juttingboned, recedingboned, prominentboned, lanternboned, ironboned, steelboned, slackboned,
    # qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigboned score 7.5") == "high"
    assert parse_severity("cvss smallboned score 7.5") == "high"
    assert parse_severity("cvss longboned score 7.5") == "high"
    assert parse_severity("cvss shortboned score 7.5") == "high"
    assert parse_severity("cvss squareboned score 7.5") == "high"
    assert parse_severity("cvss roundboned score 7.5") == "high"
    assert parse_severity("cvss pointedboned score 7.5") == "high"
    assert parse_severity("cvss strongboned score 7.5") == "high"
    assert parse_severity("cvss weakboned score 7.5") == "high"
    assert parse_severity("cvss firmboned score 7.5") == "high"
    assert parse_severity("cvss broadboned score 7.5") == "high"
    assert parse_severity("cvss narrowboned score 7.5") == "high"
    assert parse_severity("cvss heavyboned score 7.5") == "high"
    assert parse_severity("cvss lightboned score 7.5") == "high"
    assert parse_severity("cvss thickboned score 7.5") == "high"
    assert parse_severity("cvss thinboned score 7.5") == "high"
    assert parse_severity("cvss wideboned score 7.5") == "high"
    assert parse_severity("cvss juttingboned score 7.5") == "high"
    assert parse_severity("cvss recedingboned score 7.5") == "high"
    assert parse_severity("cvss prominentboned score 7.5") == "high"
    assert parse_severity("cvss lanternboned score 7.5") == "high"
    assert parse_severity("cvss ironboned score 7.5") == "high"
    assert parse_severity("cvss steelboned score 7.5") == "high"
    assert parse_severity("cvss slackboned score 7.5") == "high"
    assert parse_severity("cvss slackboned score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigboned score 7.5") == "high"
    assert parse_severity("7.5 cvss bigboned score") == "high"
    assert parse_severity("bigboned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallboned score 7.5") == "high"
    assert parse_severity("7.5 cvss smallboned score") == "high"
    assert parse_severity("smallboned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longboned score 7.5") == "high"
    assert parse_severity("7.5 cvss longboned score") == "high"
    assert parse_severity("longboned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortboned score 7.5") == "high"
    assert parse_severity("7.5 cvss shortboned score") == "high"
    assert parse_severity("shortboned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squareboned score 7.5") == "high"
    assert parse_severity("7.5 cvss squareboned score") == "high"
    assert parse_severity("squareboned score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigboned score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigboned score of 11") is None
    assert parse_severity("the cvss bigboned score is documented") is None
    assert parse_severity("bigboned score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigblooded_smallblooded_longblooded_shortblooded_score_forms():
    # Regression: The bigblooded, smallblooded, longblooded, shortblooded, squareblooded, roundblooded, pointedblooded, strongblooded, weakblooded, firmblooded, broadblooded, narrowblooded, heavyblooded, lightblooded, thickblooded, thinblooded, wideblooded, juttingblooded, recedingblooded, prominentblooded, lanternblooded, ironblooded, steelblooded, slackblooded,
    # qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigblooded score 7.5") == "high"
    assert parse_severity("cvss smallblooded score 7.5") == "high"
    assert parse_severity("cvss longblooded score 7.5") == "high"
    assert parse_severity("cvss shortblooded score 7.5") == "high"
    assert parse_severity("cvss squareblooded score 7.5") == "high"
    assert parse_severity("cvss roundblooded score 7.5") == "high"
    assert parse_severity("cvss pointedblooded score 7.5") == "high"
    assert parse_severity("cvss strongblooded score 7.5") == "high"
    assert parse_severity("cvss weakblooded score 7.5") == "high"
    assert parse_severity("cvss firmblooded score 7.5") == "high"
    assert parse_severity("cvss broadblooded score 7.5") == "high"
    assert parse_severity("cvss narrowblooded score 7.5") == "high"
    assert parse_severity("cvss heavyblooded score 7.5") == "high"
    assert parse_severity("cvss lightblooded score 7.5") == "high"
    assert parse_severity("cvss thickblooded score 7.5") == "high"
    assert parse_severity("cvss thinblooded score 7.5") == "high"
    assert parse_severity("cvss wideblooded score 7.5") == "high"
    assert parse_severity("cvss juttingblooded score 7.5") == "high"
    assert parse_severity("cvss recedingblooded score 7.5") == "high"
    assert parse_severity("cvss prominentblooded score 7.5") == "high"
    assert parse_severity("cvss lanternblooded score 7.5") == "high"
    assert parse_severity("cvss ironblooded score 7.5") == "high"
    assert parse_severity("cvss steelblooded score 7.5") == "high"
    assert parse_severity("cvss slackblooded score 7.5") == "high"
    assert parse_severity("cvss slackblooded score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigblooded score 7.5") == "high"
    assert parse_severity("7.5 cvss bigblooded score") == "high"
    assert parse_severity("bigblooded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallblooded score 7.5") == "high"
    assert parse_severity("7.5 cvss smallblooded score") == "high"
    assert parse_severity("smallblooded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longblooded score 7.5") == "high"
    assert parse_severity("7.5 cvss longblooded score") == "high"
    assert parse_severity("longblooded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortblooded score 7.5") == "high"
    assert parse_severity("7.5 cvss shortblooded score") == "high"
    assert parse_severity("shortblooded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squareblooded score 7.5") == "high"
    assert parse_severity("7.5 cvss squareblooded score") == "high"
    assert parse_severity("squareblooded score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigblooded score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigblooded score of 11") is None
    assert parse_severity("the cvss bigblooded score is documented") is None
    assert parse_severity("bigblooded score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigfaced_smallfaced_longfaced_shortfaced_score_forms():
    # Regression: The bigfaced, smallfaced, longfaced, shortfaced, squarefaced, roundfaced, pointedfaced, strongfaced, weakfaced, firmfaced, broadfaced, narrowfaced, heavyfaced, lightfaced, thickfaced, thinfaced, widefaced, juttingfaced, recedingfaced, prominentfaced, lanternfaced, ironfaced, steelfaced, slackfaced,
    # qualifiers recorded no severity, and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigfaced score 7.5") == "high"
    assert parse_severity("cvss smallfaced score 7.5") == "high"
    assert parse_severity("cvss longfaced score 7.5") == "high"
    assert parse_severity("cvss shortfaced score 7.5") == "high"
    assert parse_severity("cvss squarefaced score 7.5") == "high"
    assert parse_severity("cvss roundfaced score 7.5") == "high"
    assert parse_severity("cvss pointedfaced score 7.5") == "high"
    assert parse_severity("cvss strongfaced score 7.5") == "high"
    assert parse_severity("cvss weakfaced score 7.5") == "high"
    assert parse_severity("cvss firmfaced score 7.5") == "high"
    assert parse_severity("cvss broadfaced score 7.5") == "high"
    assert parse_severity("cvss narrowfaced score 7.5") == "high"
    assert parse_severity("cvss heavyfaced score 7.5") == "high"
    assert parse_severity("cvss lightfaced score 7.5") == "high"
    assert parse_severity("cvss thickfaced score 7.5") == "high"
    assert parse_severity("cvss thinfaced score 7.5") == "high"
    assert parse_severity("cvss widefaced score 7.5") == "high"
    assert parse_severity("cvss juttingfaced score 7.5") == "high"
    assert parse_severity("cvss recedingfaced score 7.5") == "high"
    assert parse_severity("cvss prominentfaced score 7.5") == "high"
    assert parse_severity("cvss lanternfaced score 7.5") == "high"
    assert parse_severity("cvss ironfaced score 7.5") == "high"
    assert parse_severity("cvss steelfaced score 7.5") == "high"
    assert parse_severity("cvss slackfaced score 7.5") == "high"
    assert parse_severity("cvss slackfaced score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigfaced score 7.5") == "high"
    assert parse_severity("7.5 cvss bigfaced score") == "high"
    assert parse_severity("bigfaced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallfaced score 7.5") == "high"
    assert parse_severity("7.5 cvss smallfaced score") == "high"
    assert parse_severity("smallfaced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longfaced score 7.5") == "high"
    assert parse_severity("7.5 cvss longfaced score") == "high"
    assert parse_severity("longfaced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortfaced score 7.5") == "high"
    assert parse_severity("7.5 cvss shortfaced score") == "high"
    assert parse_severity("shortfaced score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 squarefaced score 7.5") == "high"
    assert parse_severity("7.5 cvss squarefaced score") == "high"
    assert parse_severity("squarefaced score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigfaced score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigfaced score of 11") is None
    assert parse_severity("the cvss bigfaced score is documented") is None
    assert parse_severity("bigfaced score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_heavychinned_lightchinned_thickchinned_thinchinned_score_forms():
    # Regression: The heavychinned, lightchinned, thickchinned, thinchinned, widechinned, lanternchinned, ironchinned, steelchinned, slackchinned
    # qualifiers recorded no severity (the other 15 chinned forms already
    # stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigchinned score 7.5") == "high"
    assert parse_severity("cvss smallchinned score 7.5") == "high"
    assert parse_severity("cvss longchinned score 7.5") == "high"
    assert parse_severity("cvss shortchinned score 7.5") == "high"
    assert parse_severity("cvss squarechinned score 7.5") == "high"
    assert parse_severity("cvss roundchinned score 7.5") == "high"
    assert parse_severity("cvss pointedchinned score 7.5") == "high"
    assert parse_severity("cvss strongchinned score 7.5") == "high"
    assert parse_severity("cvss weakchinned score 7.5") == "high"
    assert parse_severity("cvss firmchinned score 7.5") == "high"
    assert parse_severity("cvss broadchinned score 7.5") == "high"
    assert parse_severity("cvss narrowchinned score 7.5") == "high"
    assert parse_severity("cvss heavychinned score 7.5") == "high"
    assert parse_severity("cvss lightchinned score 7.5") == "high"
    assert parse_severity("cvss thickchinned score 7.5") == "high"
    assert parse_severity("cvss thinchinned score 7.5") == "high"
    assert parse_severity("cvss widechinned score 7.5") == "high"
    assert parse_severity("cvss juttingchinned score 7.5") == "high"
    assert parse_severity("cvss recedingchinned score 7.5") == "high"
    assert parse_severity("cvss prominentchinned score 7.5") == "high"
    assert parse_severity("cvss lanternchinned score 7.5") == "high"
    assert parse_severity("cvss ironchinned score 7.5") == "high"
    assert parse_severity("cvss steelchinned score 7.5") == "high"
    assert parse_severity("cvss slackchinned score 7.5") == "high"
    assert parse_severity("cvss slackchinned score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 heavychinned score 7.5") == "high"
    assert parse_severity("7.5 cvss heavychinned score") == "high"
    assert parse_severity("heavychinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 lightchinned score 7.5") == "high"
    assert parse_severity("7.5 cvss lightchinned score") == "high"
    assert parse_severity("lightchinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 thickchinned score 7.5") == "high"
    assert parse_severity("7.5 cvss thickchinned score") == "high"
    assert parse_severity("thickchinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 thinchinned score 7.5") == "high"
    assert parse_severity("7.5 cvss thinchinned score") == "high"
    assert parse_severity("thinchinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 widechinned score 7.5") == "high"
    assert parse_severity("7.5 cvss widechinned score") == "high"
    assert parse_severity("widechinned score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare heavychinned score, a negative score
    # and a lone version.
    assert parse_severity("cvss heavychinned score of 11") is None
    assert parse_severity("the cvss heavychinned score is documented") is None
    assert parse_severity("heavychinned score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_squarenosed_roundnosed_pointednosed_strongnosed_score_forms():
    # Regression: The squarenosed, roundnosed, pointednosed, strongnosed, weaknosed, firmnosed, heavynosed, lightnosed, thicknosed, thinnosed, widenosed, juttingnosed, recedingnosed, prominentnosed, lanternnosed, ironnosed, steelnosed, slacknosed
    # qualifiers recorded no severity (the other 6 nosed forms already
    # stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bignosed score 7.5") == "high"
    assert parse_severity("cvss smallnosed score 7.5") == "high"
    assert parse_severity("cvss longnosed score 7.5") == "high"
    assert parse_severity("cvss shortnosed score 7.5") == "high"
    assert parse_severity("cvss squarenosed score 7.5") == "high"
    assert parse_severity("cvss roundnosed score 7.5") == "high"
    assert parse_severity("cvss pointednosed score 7.5") == "high"
    assert parse_severity("cvss strongnosed score 7.5") == "high"
    assert parse_severity("cvss weaknosed score 7.5") == "high"
    assert parse_severity("cvss firmnosed score 7.5") == "high"
    assert parse_severity("cvss broadnosed score 7.5") == "high"
    assert parse_severity("cvss narrownosed score 7.5") == "high"
    assert parse_severity("cvss heavynosed score 7.5") == "high"
    assert parse_severity("cvss lightnosed score 7.5") == "high"
    assert parse_severity("cvss thicknosed score 7.5") == "high"
    assert parse_severity("cvss thinnosed score 7.5") == "high"
    assert parse_severity("cvss widenosed score 7.5") == "high"
    assert parse_severity("cvss juttingnosed score 7.5") == "high"
    assert parse_severity("cvss recedingnosed score 7.5") == "high"
    assert parse_severity("cvss prominentnosed score 7.5") == "high"
    assert parse_severity("cvss lanternnosed score 7.5") == "high"
    assert parse_severity("cvss ironnosed score 7.5") == "high"
    assert parse_severity("cvss steelnosed score 7.5") == "high"
    assert parse_severity("cvss slacknosed score 7.5") == "high"
    assert parse_severity("cvss slacknosed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 squarenosed score 7.5") == "high"
    assert parse_severity("7.5 cvss squarenosed score") == "high"
    assert parse_severity("squarenosed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 roundnosed score 7.5") == "high"
    assert parse_severity("7.5 cvss roundnosed score") == "high"
    assert parse_severity("roundnosed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 pointednosed score 7.5") == "high"
    assert parse_severity("7.5 cvss pointednosed score") == "high"
    assert parse_severity("pointednosed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 strongnosed score 7.5") == "high"
    assert parse_severity("7.5 cvss strongnosed score") == "high"
    assert parse_severity("strongnosed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 weaknosed score 7.5") == "high"
    assert parse_severity("7.5 cvss weaknosed score") == "high"
    assert parse_severity("weaknosed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare squarenosed score, a negative score
    # and a lone version.
    assert parse_severity("cvss squarenosed score of 11") is None
    assert parse_severity("the cvss squarenosed score is documented") is None
    assert parse_severity("squarenosed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_squarelipped_roundlipped_pointedlipped_stronglipped_score_forms():
    # Regression: The squarelipped, roundlipped, pointedlipped, stronglipped, weaklipped, firmlipped, heavylipped, lightlipped, juttinglipped, recedinglipped, prominentlipped, lanternlipped, ironlipped, steellipped, slacklipped
    # qualifiers recorded no severity (the other 9 lipped forms already
    # stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss biglipped score 7.5") == "high"
    assert parse_severity("cvss smalllipped score 7.5") == "high"
    assert parse_severity("cvss longlipped score 7.5") == "high"
    assert parse_severity("cvss shortlipped score 7.5") == "high"
    assert parse_severity("cvss squarelipped score 7.5") == "high"
    assert parse_severity("cvss roundlipped score 7.5") == "high"
    assert parse_severity("cvss pointedlipped score 7.5") == "high"
    assert parse_severity("cvss stronglipped score 7.5") == "high"
    assert parse_severity("cvss weaklipped score 7.5") == "high"
    assert parse_severity("cvss firmlipped score 7.5") == "high"
    assert parse_severity("cvss broadlipped score 7.5") == "high"
    assert parse_severity("cvss narrowlipped score 7.5") == "high"
    assert parse_severity("cvss heavylipped score 7.5") == "high"
    assert parse_severity("cvss lightlipped score 7.5") == "high"
    assert parse_severity("cvss thicklipped score 7.5") == "high"
    assert parse_severity("cvss thinlipped score 7.5") == "high"
    assert parse_severity("cvss widelipped score 7.5") == "high"
    assert parse_severity("cvss juttinglipped score 7.5") == "high"
    assert parse_severity("cvss recedinglipped score 7.5") == "high"
    assert parse_severity("cvss prominentlipped score 7.5") == "high"
    assert parse_severity("cvss lanternlipped score 7.5") == "high"
    assert parse_severity("cvss ironlipped score 7.5") == "high"
    assert parse_severity("cvss steellipped score 7.5") == "high"
    assert parse_severity("cvss slacklipped score 7.5") == "high"
    assert parse_severity("cvss slacklipped score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 squarelipped score 7.5") == "high"
    assert parse_severity("7.5 cvss squarelipped score") == "high"
    assert parse_severity("squarelipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 roundlipped score 7.5") == "high"
    assert parse_severity("7.5 cvss roundlipped score") == "high"
    assert parse_severity("roundlipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 pointedlipped score 7.5") == "high"
    assert parse_severity("7.5 cvss pointedlipped score") == "high"
    assert parse_severity("pointedlipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 stronglipped score 7.5") == "high"
    assert parse_severity("7.5 cvss stronglipped score") == "high"
    assert parse_severity("stronglipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 weaklipped score 7.5") == "high"
    assert parse_severity("7.5 cvss weaklipped score") == "high"
    assert parse_severity("weaklipped score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare squarelipped score, a negative score
    # and a lone version.
    assert parse_severity("cvss squarelipped score of 11") is None
    assert parse_severity("the cvss squarelipped score is documented") is None
    assert parse_severity("squarelipped score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_squaretoothed_roundtoothed_pointedtoothed_strongtoothed_score_forms():
    # Regression: The squaretoothed, roundtoothed, pointedtoothed, strongtoothed, weaktoothed, firmtoothed, broadtoothed, narrowtoothed, heavytoothed, lighttoothed, thicktoothed, thintoothed, widetoothed, juttingtoothed, recedingtoothed, prominenttoothed, lanterntoothed,
    # slacktoothed qualifiers recorded no severity (the other 6 toothed forms already
    # stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigtoothed score 7.5") == "high"
    assert parse_severity("cvss smalltoothed score 7.5") == "high"
    assert parse_severity("cvss longtoothed score 7.5") == "high"
    assert parse_severity("cvss shorttoothed score 7.5") == "high"
    assert parse_severity("cvss squaretoothed score 7.5") == "high"
    assert parse_severity("cvss roundtoothed score 7.5") == "high"
    assert parse_severity("cvss pointedtoothed score 7.5") == "high"
    assert parse_severity("cvss strongtoothed score 7.5") == "high"
    assert parse_severity("cvss weaktoothed score 7.5") == "high"
    assert parse_severity("cvss firmtoothed score 7.5") == "high"
    assert parse_severity("cvss broadtoothed score 7.5") == "high"
    assert parse_severity("cvss narrowtoothed score 7.5") == "high"
    assert parse_severity("cvss heavytoothed score 7.5") == "high"
    assert parse_severity("cvss lighttoothed score 7.5") == "high"
    assert parse_severity("cvss thicktoothed score 7.5") == "high"
    assert parse_severity("cvss thintoothed score 7.5") == "high"
    assert parse_severity("cvss widetoothed score 7.5") == "high"
    assert parse_severity("cvss juttingtoothed score 7.5") == "high"
    assert parse_severity("cvss recedingtoothed score 7.5") == "high"
    assert parse_severity("cvss prominenttoothed score 7.5") == "high"
    assert parse_severity("cvss lanterntoothed score 7.5") == "high"
    assert parse_severity("cvss irontoothed score 7.5") == "high"
    assert parse_severity("cvss steeltoothed score 7.5") == "high"
    assert parse_severity("cvss slacktoothed score 7.5") == "high"
    assert parse_severity("cvss slacktoothed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 squaretoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss squaretoothed score") == "high"
    assert parse_severity("squaretoothed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 roundtoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss roundtoothed score") == "high"
    assert parse_severity("roundtoothed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 pointedtoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss pointedtoothed score") == "high"
    assert parse_severity("pointedtoothed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 strongtoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss strongtoothed score") == "high"
    assert parse_severity("strongtoothed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 weaktoothed score 7.5") == "high"
    assert parse_severity("7.5 cvss weaktoothed score") == "high"
    assert parse_severity("weaktoothed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare squaretoothed score, a negative score
    # and a lone version.
    assert parse_severity("cvss squaretoothed score of 11") is None
    assert parse_severity("the cvss squaretoothed score is documented") is None
    assert parse_severity("squaretoothed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_squareeared_strongeared_weakeared_firmeared_score_forms():
    # Regression: The squareeared, strongeared, weakeared, firmeared, broadeared, narroweared, heavyeared, lighteared, thickeared, thineared, wideeared, juttingeared, recedingeared, prominenteared, lanterneared, ironeared, steeleared, slackeared, longmouthed, shortmouthed, squaremouthed, roundmouthed, pointedmouthed, strongmouthed, weakmouthed, firmmouthed, heavymouthed, lightmouthed, thickmouthed, juttingmouthed, recedingmouthed, prominentmouthed, lanternmouthed, ironmouthed, steelmouthed,
    # slackmouthed qualifiers recorded no severity (6 of the 24 eared forms and
    # 6 of the 24 mouthed forms already stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigeared score 7.5") == "high"
    assert parse_severity("cvss smalleared score 7.5") == "high"
    assert parse_severity("cvss longeared score 7.5") == "high"
    assert parse_severity("cvss shorteared score 7.5") == "high"
    assert parse_severity("cvss squareeared score 7.5") == "high"
    assert parse_severity("cvss roundeared score 7.5") == "high"
    assert parse_severity("cvss pointedeared score 7.5") == "high"
    assert parse_severity("cvss strongeared score 7.5") == "high"
    assert parse_severity("cvss weakeared score 7.5") == "high"
    assert parse_severity("cvss firmeared score 7.5") == "high"
    assert parse_severity("cvss broadeared score 7.5") == "high"
    assert parse_severity("cvss narroweared score 7.5") == "high"
    assert parse_severity("cvss heavyeared score 7.5") == "high"
    assert parse_severity("cvss lighteared score 7.5") == "high"
    assert parse_severity("cvss thickeared score 7.5") == "high"
    assert parse_severity("cvss thineared score 7.5") == "high"
    assert parse_severity("cvss wideeared score 7.5") == "high"
    assert parse_severity("cvss juttingeared score 7.5") == "high"
    assert parse_severity("cvss recedingeared score 7.5") == "high"
    assert parse_severity("cvss prominenteared score 7.5") == "high"
    assert parse_severity("cvss lanterneared score 7.5") == "high"
    assert parse_severity("cvss ironeared score 7.5") == "high"
    assert parse_severity("cvss steeleared score 7.5") == "high"
    assert parse_severity("cvss slackeared score 7.5") == "high"
    assert parse_severity("cvss bigmouthed score 7.5") == "high"
    assert parse_severity("cvss smallmouthed score 7.5") == "high"
    assert parse_severity("cvss longmouthed score 7.5") == "high"
    assert parse_severity("cvss shortmouthed score 7.5") == "high"
    assert parse_severity("cvss squaremouthed score 7.5") == "high"
    assert parse_severity("cvss roundmouthed score 7.5") == "high"
    assert parse_severity("cvss pointedmouthed score 7.5") == "high"
    assert parse_severity("cvss strongmouthed score 7.5") == "high"
    assert parse_severity("cvss weakmouthed score 7.5") == "high"
    assert parse_severity("cvss firmmouthed score 7.5") == "high"
    assert parse_severity("cvss broadmouthed score 7.5") == "high"
    assert parse_severity("cvss narrowmouthed score 7.5") == "high"
    assert parse_severity("cvss heavymouthed score 7.5") == "high"
    assert parse_severity("cvss lightmouthed score 7.5") == "high"
    assert parse_severity("cvss thickmouthed score 7.5") == "high"
    assert parse_severity("cvss thinmouthed score 7.5") == "high"
    assert parse_severity("cvss widemouthed score 7.5") == "high"
    assert parse_severity("cvss juttingmouthed score 7.5") == "high"
    assert parse_severity("cvss recedingmouthed score 7.5") == "high"
    assert parse_severity("cvss prominentmouthed score 7.5") == "high"
    assert parse_severity("cvss lanternmouthed score 7.5") == "high"
    assert parse_severity("cvss ironmouthed score 7.5") == "high"
    assert parse_severity("cvss steelmouthed score 7.5") == "high"
    assert parse_severity("cvss slackmouthed score 7.5") == "high"
    assert parse_severity("cvss slackmouthed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 squareeared score 7.5") == "high"
    assert parse_severity("7.5 cvss squareeared score") == "high"
    assert parse_severity("squareeared score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 strongeared score 7.5") == "high"
    assert parse_severity("7.5 cvss strongeared score") == "high"
    assert parse_severity("strongeared score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 weakeared score 7.5") == "high"
    assert parse_severity("7.5 cvss weakeared score") == "high"
    assert parse_severity("weakeared score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longmouthed score 7.5") == "high"
    assert parse_severity("7.5 cvss longmouthed score") == "high"
    assert parse_severity("longmouthed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 shortmouthed score 7.5") == "high"
    assert parse_severity("7.5 cvss shortmouthed score") == "high"
    assert parse_severity("shortmouthed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare squareeared score, a negative score
    # and a lone version.
    assert parse_severity("cvss squareeared score of 11") is None
    assert parse_severity("the cvss squareeared score is documented") is None
    assert parse_severity("cvss longmouthed score of 11") is None
    assert parse_severity("squareeared score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigwristed_smallwristed_longwristed_shortwristed_score_forms():
    # Regression: The bigwristed, smallwristed, longwristed, shortwristed, squarewristed, roundwristed, pointedwristed, strongwristed, weakwristed, firmwristed, broadwristed, narrowwristed, heavywristed, lightwristed, thickwristed, thinwristed, widewristed, juttingwristed, recedingwristed, prominentwristed, lanternwristed, ironwristed, steelwristed, slackwristed, bigankled, smallankled, longankled, shortankled, squareankled, roundankled, pointedankled, strongankled, weakankled, firmankled, broadankled, narrowankled, heavyankled, lightankled, thickankled, thinankled, wideankled, juttingankled, recedingankled, prominentankled, lanternankled, ironankled, steelankled,
    # slackankled qualifiers recorded no severity (0 of the 24 wristed forms and
    # 0 of the 24 ankled forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigwristed score 7.5") == "high"
    assert parse_severity("cvss smallwristed score 7.5") == "high"
    assert parse_severity("cvss longwristed score 7.5") == "high"
    assert parse_severity("cvss shortwristed score 7.5") == "high"
    assert parse_severity("cvss squarewristed score 7.5") == "high"
    assert parse_severity("cvss roundwristed score 7.5") == "high"
    assert parse_severity("cvss pointedwristed score 7.5") == "high"
    assert parse_severity("cvss strongwristed score 7.5") == "high"
    assert parse_severity("cvss weakwristed score 7.5") == "high"
    assert parse_severity("cvss firmwristed score 7.5") == "high"
    assert parse_severity("cvss broadwristed score 7.5") == "high"
    assert parse_severity("cvss narrowwristed score 7.5") == "high"
    assert parse_severity("cvss heavywristed score 7.5") == "high"
    assert parse_severity("cvss lightwristed score 7.5") == "high"
    assert parse_severity("cvss thickwristed score 7.5") == "high"
    assert parse_severity("cvss thinwristed score 7.5") == "high"
    assert parse_severity("cvss widewristed score 7.5") == "high"
    assert parse_severity("cvss juttingwristed score 7.5") == "high"
    assert parse_severity("cvss recedingwristed score 7.5") == "high"
    assert parse_severity("cvss prominentwristed score 7.5") == "high"
    assert parse_severity("cvss lanternwristed score 7.5") == "high"
    assert parse_severity("cvss ironwristed score 7.5") == "high"
    assert parse_severity("cvss steelwristed score 7.5") == "high"
    assert parse_severity("cvss slackwristed score 7.5") == "high"
    assert parse_severity("cvss bigankled score 7.5") == "high"
    assert parse_severity("cvss smallankled score 7.5") == "high"
    assert parse_severity("cvss longankled score 7.5") == "high"
    assert parse_severity("cvss shortankled score 7.5") == "high"
    assert parse_severity("cvss squareankled score 7.5") == "high"
    assert parse_severity("cvss roundankled score 7.5") == "high"
    assert parse_severity("cvss pointedankled score 7.5") == "high"
    assert parse_severity("cvss strongankled score 7.5") == "high"
    assert parse_severity("cvss weakankled score 7.5") == "high"
    assert parse_severity("cvss firmankled score 7.5") == "high"
    assert parse_severity("cvss broadankled score 7.5") == "high"
    assert parse_severity("cvss narrowankled score 7.5") == "high"
    assert parse_severity("cvss heavyankled score 7.5") == "high"
    assert parse_severity("cvss lightankled score 7.5") == "high"
    assert parse_severity("cvss thickankled score 7.5") == "high"
    assert parse_severity("cvss thinankled score 7.5") == "high"
    assert parse_severity("cvss wideankled score 7.5") == "high"
    assert parse_severity("cvss juttingankled score 7.5") == "high"
    assert parse_severity("cvss recedingankled score 7.5") == "high"
    assert parse_severity("cvss prominentankled score 7.5") == "high"
    assert parse_severity("cvss lanternankled score 7.5") == "high"
    assert parse_severity("cvss ironankled score 7.5") == "high"
    assert parse_severity("cvss steelankled score 7.5") == "high"
    assert parse_severity("cvss slackankled score 7.5") == "high"
    assert parse_severity("cvss slackankled score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigwristed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigwristed score") == "high"
    assert parse_severity("bigwristed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallwristed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallwristed score") == "high"
    assert parse_severity("smallwristed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longwristed score 7.5") == "high"
    assert parse_severity("7.5 cvss longwristed score") == "high"
    assert parse_severity("longwristed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigankled score 7.5") == "high"
    assert parse_severity("7.5 cvss bigankled score") == "high"
    assert parse_severity("bigankled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallankled score 7.5") == "high"
    assert parse_severity("7.5 cvss smallankled score") == "high"
    assert parse_severity("smallankled score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigwristed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigwristed score of 11") is None
    assert parse_severity("the cvss bigwristed score is documented") is None
    assert parse_severity("cvss bigankled score of 11") is None
    assert parse_severity("bigwristed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigelbowed_smallelbowed_longelbowed_shortelbowed_score_forms():
    # Regression: The bigelbowed, smallelbowed, longelbowed, shortelbowed, squareelbowed, roundelbowed, pointedelbowed, strongelbowed, weakelbowed, firmelbowed, broadelbowed, narrowelbowed, heavyelbowed, lightelbowed, thickelbowed, thinelbowed, wideelbowed, juttingelbowed, recedingelbowed, prominentelbowed, lanternelbowed, ironelbowed, steelelbowed, slackelbowed, bigkneed, smallkneed, longkneed, shortkneed, squarekneed, roundkneed, pointedkneed, strongkneed, weakkneed, firmkneed, broadkneed, narrowkneed, heavykneed, lightkneed, thickkneed, thinkneed, widekneed, juttingkneed, recedingkneed, prominentkneed, lanternkneed, ironkneed, steelkneed,
    # slackkneed qualifiers recorded no severity (0 of the 24 elbowed forms and
    # 0 of the 24 kneed forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigelbowed score 7.5") == "high"
    assert parse_severity("cvss smallelbowed score 7.5") == "high"
    assert parse_severity("cvss longelbowed score 7.5") == "high"
    assert parse_severity("cvss shortelbowed score 7.5") == "high"
    assert parse_severity("cvss squareelbowed score 7.5") == "high"
    assert parse_severity("cvss roundelbowed score 7.5") == "high"
    assert parse_severity("cvss pointedelbowed score 7.5") == "high"
    assert parse_severity("cvss strongelbowed score 7.5") == "high"
    assert parse_severity("cvss weakelbowed score 7.5") == "high"
    assert parse_severity("cvss firmelbowed score 7.5") == "high"
    assert parse_severity("cvss broadelbowed score 7.5") == "high"
    assert parse_severity("cvss narrowelbowed score 7.5") == "high"
    assert parse_severity("cvss heavyelbowed score 7.5") == "high"
    assert parse_severity("cvss lightelbowed score 7.5") == "high"
    assert parse_severity("cvss thickelbowed score 7.5") == "high"
    assert parse_severity("cvss thinelbowed score 7.5") == "high"
    assert parse_severity("cvss wideelbowed score 7.5") == "high"
    assert parse_severity("cvss juttingelbowed score 7.5") == "high"
    assert parse_severity("cvss recedingelbowed score 7.5") == "high"
    assert parse_severity("cvss prominentelbowed score 7.5") == "high"
    assert parse_severity("cvss lanternelbowed score 7.5") == "high"
    assert parse_severity("cvss ironelbowed score 7.5") == "high"
    assert parse_severity("cvss steelelbowed score 7.5") == "high"
    assert parse_severity("cvss slackelbowed score 7.5") == "high"
    assert parse_severity("cvss bigkneed score 7.5") == "high"
    assert parse_severity("cvss smallkneed score 7.5") == "high"
    assert parse_severity("cvss longkneed score 7.5") == "high"
    assert parse_severity("cvss shortkneed score 7.5") == "high"
    assert parse_severity("cvss squarekneed score 7.5") == "high"
    assert parse_severity("cvss roundkneed score 7.5") == "high"
    assert parse_severity("cvss pointedkneed score 7.5") == "high"
    assert parse_severity("cvss strongkneed score 7.5") == "high"
    assert parse_severity("cvss weakkneed score 7.5") == "high"
    assert parse_severity("cvss firmkneed score 7.5") == "high"
    assert parse_severity("cvss broadkneed score 7.5") == "high"
    assert parse_severity("cvss narrowkneed score 7.5") == "high"
    assert parse_severity("cvss heavykneed score 7.5") == "high"
    assert parse_severity("cvss lightkneed score 7.5") == "high"
    assert parse_severity("cvss thickkneed score 7.5") == "high"
    assert parse_severity("cvss thinkneed score 7.5") == "high"
    assert parse_severity("cvss widekneed score 7.5") == "high"
    assert parse_severity("cvss juttingkneed score 7.5") == "high"
    assert parse_severity("cvss recedingkneed score 7.5") == "high"
    assert parse_severity("cvss prominentkneed score 7.5") == "high"
    assert parse_severity("cvss lanternkneed score 7.5") == "high"
    assert parse_severity("cvss ironkneed score 7.5") == "high"
    assert parse_severity("cvss steelkneed score 7.5") == "high"
    assert parse_severity("cvss slackkneed score 7.5") == "high"
    assert parse_severity("cvss slackkneed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigelbowed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigelbowed score") == "high"
    assert parse_severity("bigelbowed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallelbowed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallelbowed score") == "high"
    assert parse_severity("smallelbowed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longelbowed score 7.5") == "high"
    assert parse_severity("7.5 cvss longelbowed score") == "high"
    assert parse_severity("longelbowed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigkneed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigkneed score") == "high"
    assert parse_severity("bigkneed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallkneed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallkneed score") == "high"
    assert parse_severity("smallkneed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigelbowed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigelbowed score of 11") is None
    assert parse_severity("the cvss bigelbowed score is documented") is None
    assert parse_severity("cvss bigkneed score of 11") is None
    assert parse_severity("bigelbowed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bighipped_smallhipped_longhipped_shorthipped_score_forms():
    # Regression: The bighipped, smallhipped, longhipped, shorthipped, squarehipped, roundhipped, pointedhipped, stronghipped, weakhipped, firmhipped, broadhipped, narrowhipped, heavyhipped, lighthipped, thickhipped, thinhipped, widehipped, juttinghipped, recedinghipped, prominenthipped, lanternhipped, ironhipped, steelhipped, slackhipped, bigwaisted, smallwaisted, longwaisted, shortwaisted, squarewaisted, roundwaisted, pointedwaisted, strongwaisted, weakwaisted, firmwaisted, broadwaisted, narrowwaisted, heavywaisted, lightwaisted, thickwaisted, thinwaisted, widewaisted, juttingwaisted, recedingwaisted, prominentwaisted, lanternwaisted, ironwaisted, steelwaisted,
    # slackwaisted qualifiers recorded no severity (0 of the 24 hipped forms and
    # 0 of the 24 waisted forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bighipped score 7.5") == "high"
    assert parse_severity("cvss smallhipped score 7.5") == "high"
    assert parse_severity("cvss longhipped score 7.5") == "high"
    assert parse_severity("cvss shorthipped score 7.5") == "high"
    assert parse_severity("cvss squarehipped score 7.5") == "high"
    assert parse_severity("cvss roundhipped score 7.5") == "high"
    assert parse_severity("cvss pointedhipped score 7.5") == "high"
    assert parse_severity("cvss stronghipped score 7.5") == "high"
    assert parse_severity("cvss weakhipped score 7.5") == "high"
    assert parse_severity("cvss firmhipped score 7.5") == "high"
    assert parse_severity("cvss broadhipped score 7.5") == "high"
    assert parse_severity("cvss narrowhipped score 7.5") == "high"
    assert parse_severity("cvss heavyhipped score 7.5") == "high"
    assert parse_severity("cvss lighthipped score 7.5") == "high"
    assert parse_severity("cvss thickhipped score 7.5") == "high"
    assert parse_severity("cvss thinhipped score 7.5") == "high"
    assert parse_severity("cvss widehipped score 7.5") == "high"
    assert parse_severity("cvss juttinghipped score 7.5") == "high"
    assert parse_severity("cvss recedinghipped score 7.5") == "high"
    assert parse_severity("cvss prominenthipped score 7.5") == "high"
    assert parse_severity("cvss lanternhipped score 7.5") == "high"
    assert parse_severity("cvss ironhipped score 7.5") == "high"
    assert parse_severity("cvss steelhipped score 7.5") == "high"
    assert parse_severity("cvss slackhipped score 7.5") == "high"
    assert parse_severity("cvss bigwaisted score 7.5") == "high"
    assert parse_severity("cvss smallwaisted score 7.5") == "high"
    assert parse_severity("cvss longwaisted score 7.5") == "high"
    assert parse_severity("cvss shortwaisted score 7.5") == "high"
    assert parse_severity("cvss squarewaisted score 7.5") == "high"
    assert parse_severity("cvss roundwaisted score 7.5") == "high"
    assert parse_severity("cvss pointedwaisted score 7.5") == "high"
    assert parse_severity("cvss strongwaisted score 7.5") == "high"
    assert parse_severity("cvss weakwaisted score 7.5") == "high"
    assert parse_severity("cvss firmwaisted score 7.5") == "high"
    assert parse_severity("cvss broadwaisted score 7.5") == "high"
    assert parse_severity("cvss narrowwaisted score 7.5") == "high"
    assert parse_severity("cvss heavywaisted score 7.5") == "high"
    assert parse_severity("cvss lightwaisted score 7.5") == "high"
    assert parse_severity("cvss thickwaisted score 7.5") == "high"
    assert parse_severity("cvss thinwaisted score 7.5") == "high"
    assert parse_severity("cvss widewaisted score 7.5") == "high"
    assert parse_severity("cvss juttingwaisted score 7.5") == "high"
    assert parse_severity("cvss recedingwaisted score 7.5") == "high"
    assert parse_severity("cvss prominentwaisted score 7.5") == "high"
    assert parse_severity("cvss lanternwaisted score 7.5") == "high"
    assert parse_severity("cvss ironwaisted score 7.5") == "high"
    assert parse_severity("cvss steelwaisted score 7.5") == "high"
    assert parse_severity("cvss slackwaisted score 7.5") == "high"
    assert parse_severity("cvss slackwaisted score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bighipped score 7.5") == "high"
    assert parse_severity("7.5 cvss bighipped score") == "high"
    assert parse_severity("bighipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallhipped score 7.5") == "high"
    assert parse_severity("7.5 cvss smallhipped score") == "high"
    assert parse_severity("smallhipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longhipped score 7.5") == "high"
    assert parse_severity("7.5 cvss longhipped score") == "high"
    assert parse_severity("longhipped score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigwaisted score 7.5") == "high"
    assert parse_severity("7.5 cvss bigwaisted score") == "high"
    assert parse_severity("bigwaisted score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallwaisted score 7.5") == "high"
    assert parse_severity("7.5 cvss smallwaisted score") == "high"
    assert parse_severity("smallwaisted score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bighipped score, a negative score
    # and a lone version.
    assert parse_severity("cvss bighipped score of 11") is None
    assert parse_severity("the cvss bighipped score is documented") is None
    assert parse_severity("cvss bigwaisted score of 11") is None
    assert parse_severity("bighipped score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigfingered_smallfingered_longfingered_shortfingered_score_forms():
    # Regression: The bigfingered, smallfingered, longfingered, shortfingered, squarefingered, roundfingered, pointedfingered, strongfingered, weakfingered, firmfingered, broadfingered, narrowfingered, heavyfingered, lightfingered, thickfingered, thinfingered, widefingered, juttingfingered, recedingfingered, prominentfingered, lanternfingered, ironfingered, steelfingered, slackfingered, bigtoed, smalltoed, longtoed, shorttoed, squaretoed, roundtoed, pointedtoed, strongtoed, weaktoed, firmtoed, broadtoed, narrowtoed, heavytoed, lighttoed, thicktoed, thintoed, widetoed, juttingtoed, recedingtoed, prominenttoed, lanterntoed, irontoed, steeltoed,
    # slacktoed qualifiers recorded no severity (0 of the 24 fingered forms and
    # 0 of the 24 toed forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigfingered score 7.5") == "high"
    assert parse_severity("cvss smallfingered score 7.5") == "high"
    assert parse_severity("cvss longfingered score 7.5") == "high"
    assert parse_severity("cvss shortfingered score 7.5") == "high"
    assert parse_severity("cvss squarefingered score 7.5") == "high"
    assert parse_severity("cvss roundfingered score 7.5") == "high"
    assert parse_severity("cvss pointedfingered score 7.5") == "high"
    assert parse_severity("cvss strongfingered score 7.5") == "high"
    assert parse_severity("cvss weakfingered score 7.5") == "high"
    assert parse_severity("cvss firmfingered score 7.5") == "high"
    assert parse_severity("cvss broadfingered score 7.5") == "high"
    assert parse_severity("cvss narrowfingered score 7.5") == "high"
    assert parse_severity("cvss heavyfingered score 7.5") == "high"
    assert parse_severity("cvss lightfingered score 7.5") == "high"
    assert parse_severity("cvss thickfingered score 7.5") == "high"
    assert parse_severity("cvss thinfingered score 7.5") == "high"
    assert parse_severity("cvss widefingered score 7.5") == "high"
    assert parse_severity("cvss juttingfingered score 7.5") == "high"
    assert parse_severity("cvss recedingfingered score 7.5") == "high"
    assert parse_severity("cvss prominentfingered score 7.5") == "high"
    assert parse_severity("cvss lanternfingered score 7.5") == "high"
    assert parse_severity("cvss ironfingered score 7.5") == "high"
    assert parse_severity("cvss steelfingered score 7.5") == "high"
    assert parse_severity("cvss slackfingered score 7.5") == "high"
    assert parse_severity("cvss bigtoed score 7.5") == "high"
    assert parse_severity("cvss smalltoed score 7.5") == "high"
    assert parse_severity("cvss longtoed score 7.5") == "high"
    assert parse_severity("cvss shorttoed score 7.5") == "high"
    assert parse_severity("cvss squaretoed score 7.5") == "high"
    assert parse_severity("cvss roundtoed score 7.5") == "high"
    assert parse_severity("cvss pointedtoed score 7.5") == "high"
    assert parse_severity("cvss strongtoed score 7.5") == "high"
    assert parse_severity("cvss weaktoed score 7.5") == "high"
    assert parse_severity("cvss firmtoed score 7.5") == "high"
    assert parse_severity("cvss broadtoed score 7.5") == "high"
    assert parse_severity("cvss narrowtoed score 7.5") == "high"
    assert parse_severity("cvss heavytoed score 7.5") == "high"
    assert parse_severity("cvss lighttoed score 7.5") == "high"
    assert parse_severity("cvss thicktoed score 7.5") == "high"
    assert parse_severity("cvss thintoed score 7.5") == "high"
    assert parse_severity("cvss widetoed score 7.5") == "high"
    assert parse_severity("cvss juttingtoed score 7.5") == "high"
    assert parse_severity("cvss recedingtoed score 7.5") == "high"
    assert parse_severity("cvss prominenttoed score 7.5") == "high"
    assert parse_severity("cvss lanterntoed score 7.5") == "high"
    assert parse_severity("cvss irontoed score 7.5") == "high"
    assert parse_severity("cvss steeltoed score 7.5") == "high"
    assert parse_severity("cvss slacktoed score 7.5") == "high"
    assert parse_severity("cvss slacktoed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigfingered score 7.5") == "high"
    assert parse_severity("7.5 cvss bigfingered score") == "high"
    assert parse_severity("bigfingered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallfingered score 7.5") == "high"
    assert parse_severity("7.5 cvss smallfingered score") == "high"
    assert parse_severity("smallfingered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longfingered score 7.5") == "high"
    assert parse_severity("7.5 cvss longfingered score") == "high"
    assert parse_severity("longfingered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigtoed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigtoed score") == "high"
    assert parse_severity("bigtoed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalltoed score 7.5") == "high"
    assert parse_severity("7.5 cvss smalltoed score") == "high"
    assert parse_severity("smalltoed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longtoed score 7.5") == "high"
    assert parse_severity("7.5 cvss longtoed score") == "high"
    assert parse_severity("longtoed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigfingered score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigfingered score of 11") is None
    assert parse_severity("the cvss bigfingered score is documented") is None
    assert parse_severity("cvss bigtoed score of 11") is None
    assert parse_severity("bigfingered score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigthighed_smallthighed_longthighed_shortthighed_score_forms():
    # Regression: The bigthighed, smallthighed, longthighed, shortthighed, squarethighed, roundthighed, pointedthighed, strongthighed, weakthighed, firmthighed, broadthighed, narrowthighed, heavythighed, lightthighed, thickthighed, thinthighed, widethighed, juttingthighed, recedingthighed, prominentthighed, lanternthighed, ironthighed, steelthighed, slackthighed, bigcalved, smallcalved, longcalved, shortcalved, squarecalved, roundcalved, pointedcalved, strongcalved, weakcalved, firmcalved, broadcalved, narrowcalved, heavycalved, lightcalved, thickcalved, thincalved, widecalved, juttingcalved, recedingcalved, prominentcalved, lanterncalved, ironcalved, steelcalved, 
    # slackcalved qualifiers recorded no severity (0 of the 24 thighed forms and
    # 0 of the 24 calved forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigthighed score 7.5") == "high"
    assert parse_severity("cvss smallthighed score 7.5") == "high"
    assert parse_severity("cvss longthighed score 7.5") == "high"
    assert parse_severity("cvss shortthighed score 7.5") == "high"
    assert parse_severity("cvss squarethighed score 7.5") == "high"
    assert parse_severity("cvss roundthighed score 7.5") == "high"
    assert parse_severity("cvss pointedthighed score 7.5") == "high"
    assert parse_severity("cvss strongthighed score 7.5") == "high"
    assert parse_severity("cvss weakthighed score 7.5") == "high"
    assert parse_severity("cvss firmthighed score 7.5") == "high"
    assert parse_severity("cvss broadthighed score 7.5") == "high"
    assert parse_severity("cvss narrowthighed score 7.5") == "high"
    assert parse_severity("cvss heavythighed score 7.5") == "high"
    assert parse_severity("cvss lightthighed score 7.5") == "high"
    assert parse_severity("cvss thickthighed score 7.5") == "high"
    assert parse_severity("cvss thinthighed score 7.5") == "high"
    assert parse_severity("cvss widethighed score 7.5") == "high"
    assert parse_severity("cvss juttingthighed score 7.5") == "high"
    assert parse_severity("cvss recedingthighed score 7.5") == "high"
    assert parse_severity("cvss prominentthighed score 7.5") == "high"
    assert parse_severity("cvss lanternthighed score 7.5") == "high"
    assert parse_severity("cvss ironthighed score 7.5") == "high"
    assert parse_severity("cvss steelthighed score 7.5") == "high"
    assert parse_severity("cvss slackthighed score 7.5") == "high"
    assert parse_severity("cvss bigcalved score 7.5") == "high"
    assert parse_severity("cvss smallcalved score 7.5") == "high"
    assert parse_severity("cvss longcalved score 7.5") == "high"
    assert parse_severity("cvss shortcalved score 7.5") == "high"
    assert parse_severity("cvss squarecalved score 7.5") == "high"
    assert parse_severity("cvss roundcalved score 7.5") == "high"
    assert parse_severity("cvss pointedcalved score 7.5") == "high"
    assert parse_severity("cvss strongcalved score 7.5") == "high"
    assert parse_severity("cvss weakcalved score 7.5") == "high"
    assert parse_severity("cvss firmcalved score 7.5") == "high"
    assert parse_severity("cvss broadcalved score 7.5") == "high"
    assert parse_severity("cvss narrowcalved score 7.5") == "high"
    assert parse_severity("cvss heavycalved score 7.5") == "high"
    assert parse_severity("cvss lightcalved score 7.5") == "high"
    assert parse_severity("cvss thickcalved score 7.5") == "high"
    assert parse_severity("cvss thincalved score 7.5") == "high"
    assert parse_severity("cvss widecalved score 7.5") == "high"
    assert parse_severity("cvss juttingcalved score 7.5") == "high"
    assert parse_severity("cvss recedingcalved score 7.5") == "high"
    assert parse_severity("cvss prominentcalved score 7.5") == "high"
    assert parse_severity("cvss lanterncalved score 7.5") == "high"
    assert parse_severity("cvss ironcalved score 7.5") == "high"
    assert parse_severity("cvss steelcalved score 7.5") == "high"
    assert parse_severity("cvss slackcalved score 7.5") == "high"
    assert parse_severity("cvss slackcalved score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigthighed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigthighed score") == "high"
    assert parse_severity("bigthighed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallthighed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallthighed score") == "high"
    assert parse_severity("smallthighed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longthighed score 7.5") == "high"
    assert parse_severity("7.5 cvss longthighed score") == "high"
    assert parse_severity("longthighed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigcalved score 7.5") == "high"
    assert parse_severity("7.5 cvss bigcalved score") == "high"
    assert parse_severity("bigcalved score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallcalved score 7.5") == "high"
    assert parse_severity("7.5 cvss smallcalved score") == "high"
    assert parse_severity("smallcalved score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longcalved score 7.5") == "high"
    assert parse_severity("7.5 cvss longcalved score") == "high"
    assert parse_severity("longcalved score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigthighed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigthighed score of 11") is None
    assert parse_severity("the cvss bigthighed score is documented") is None
    assert parse_severity("cvss bigcalved score of 11") is None
    assert parse_severity("bigthighed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigshinned_smallshinned_longshinned_shortshinned_score_forms():
    # Regression: The bigshinned, smallshinned, longshinned, shortshinned, squareshinned, roundshinned, pointedshinned, strongshinned, weakshinned, firmshinned, broadshinned, narrowshinned, heavyshinned, lightshinned, thickshinned, thinshinned, wideshinned, juttingshinned, recedingshinned, prominentshinned, prominen
    # slackheeled qualifiers recorded no severity (0 of the 24 shinned forms and
    # 0 of the 24 heeled forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigshinned score 7.5") == "high"
    assert parse_severity("cvss smallshinned score 7.5") == "high"
    assert parse_severity("cvss longshinned score 7.5") == "high"
    assert parse_severity("cvss shortshinned score 7.5") == "high"
    assert parse_severity("cvss squareshinned score 7.5") == "high"
    assert parse_severity("cvss roundshinned score 7.5") == "high"
    assert parse_severity("cvss pointedshinned score 7.5") == "high"
    assert parse_severity("cvss strongshinned score 7.5") == "high"
    assert parse_severity("cvss weakshinned score 7.5") == "high"
    assert parse_severity("cvss firmshinned score 7.5") == "high"
    assert parse_severity("cvss broadshinned score 7.5") == "high"
    assert parse_severity("cvss narrowshinned score 7.5") == "high"
    assert parse_severity("cvss heavyshinned score 7.5") == "high"
    assert parse_severity("cvss lightshinned score 7.5") == "high"
    assert parse_severity("cvss thickshinned score 7.5") == "high"
    assert parse_severity("cvss thinshinned score 7.5") == "high"
    assert parse_severity("cvss wideshinned score 7.5") == "high"
    assert parse_severity("cvss juttingshinned score 7.5") == "high"
    assert parse_severity("cvss recedingshinned score 7.5") == "high"
    assert parse_severity("cvss prominentshinned score 7.5") == "high"
    assert parse_severity("cvss lanternshinned score 7.5") == "high"
    assert parse_severity("cvss ironshinned score 7.5") == "high"
    assert parse_severity("cvss steelshinned score 7.5") == "high"
    assert parse_severity("cvss slackshinned score 7.5") == "high"
    assert parse_severity("cvss bigheeled score 7.5") == "high"
    assert parse_severity("cvss smallheeled score 7.5") == "high"
    assert parse_severity("cvss longheeled score 7.5") == "high"
    assert parse_severity("cvss shortheeled score 7.5") == "high"
    assert parse_severity("cvss squareheeled score 7.5") == "high"
    assert parse_severity("cvss roundheeled score 7.5") == "high"
    assert parse_severity("cvss pointedheeled score 7.5") == "high"
    assert parse_severity("cvss strongheeled score 7.5") == "high"
    assert parse_severity("cvss weakheeled score 7.5") == "high"
    assert parse_severity("cvss firmheeled score 7.5") == "high"
    assert parse_severity("cvss broadheeled score 7.5") == "high"
    assert parse_severity("cvss narrowheeled score 7.5") == "high"
    assert parse_severity("cvss heavyheeled score 7.5") == "high"
    assert parse_severity("cvss lightheeled score 7.5") == "high"
    assert parse_severity("cvss thickheeled score 7.5") == "high"
    assert parse_severity("cvss thinheeled score 7.5") == "high"
    assert parse_severity("cvss wideheeled score 7.5") == "high"
    assert parse_severity("cvss juttingheeled score 7.5") == "high"
    assert parse_severity("cvss recedingheeled score 7.5") == "high"
    assert parse_severity("cvss prominentheeled score 7.5") == "high"
    assert parse_severity("cvss lanternheeled score 7.5") == "high"
    assert parse_severity("cvss ironheeled score 7.5") == "high"
    assert parse_severity("cvss steelheeled score 7.5") == "high"
    assert parse_severity("cvss slackheeled score 7.5") == "high"
    assert parse_severity("cvss slackheeled score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigshinned score 7.5") == "high"
    assert parse_severity("7.5 cvss bigshinned score") == "high"
    assert parse_severity("bigshinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallshinned score 7.5") == "high"
    assert parse_severity("7.5 cvss smallshinned score") == "high"
    assert parse_severity("smallshinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longshinned score 7.5") == "high"
    assert parse_severity("7.5 cvss longshinned score") == "high"
    assert parse_severity("longshinned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigheeled score 7.5") == "high"
    assert parse_severity("7.5 cvss bigheeled score") == "high"
    assert parse_severity("bigheeled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallheeled score 7.5") == "high"
    assert parse_severity("7.5 cvss smallheeled score") == "high"
    assert parse_severity("smallheeled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longheeled score 7.5") == "high"
    assert parse_severity("7.5 cvss longheeled score") == "high"
    assert parse_severity("longheeled score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigshinned score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigshinned score of 11") is None
    assert parse_severity("the cvss bigshinned score is documented") is None
    assert parse_severity("cvss bigheeled score of 11") is None
    assert parse_severity("bigshinned score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigsoled_smallsoled_longsoled_shortsoled_score_forms():
    # Regression: The bigsoled, smallsoled, longsoled, shortsoled, squaresoled, roundsoled, pointedsoled, strongsoled, weaksoled, firmsoled, broadsoled, narrowsoled, heavysoled, lightsoled, thicksoled, thinsoled, widesoled, juttingsoled, recedingsoled, prominentsoled, lanternsoled, ironsoled, steelsoled, slacksoled, bigpalmed, smallpalmed, longpalmed, shortpalmed, squarepalmed, roundpalmed, pointedpalmed, strongpalmed, weakpalmed, firmpalmed, broadpalmed, narrowpalmed, heavypalmed, lightpalmed, thickpalmed, thinpalmed, widepalmed, juttingpalmed, recedingpalmed, prominentpalmed, lanternpalmed, ironpalmed, steelpalmed,
    # slackpalmed qualifiers recorded no severity (0 of the 24 soled forms and
    # 0 of the 24 palmed forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigsoled score 7.5") == "high"
    assert parse_severity("cvss smallsoled score 7.5") == "high"
    assert parse_severity("cvss longsoled score 7.5") == "high"
    assert parse_severity("cvss shortsoled score 7.5") == "high"
    assert parse_severity("cvss squaresoled score 7.5") == "high"
    assert parse_severity("cvss roundsoled score 7.5") == "high"
    assert parse_severity("cvss pointedsoled score 7.5") == "high"
    assert parse_severity("cvss strongsoled score 7.5") == "high"
    assert parse_severity("cvss weaksoled score 7.5") == "high"
    assert parse_severity("cvss firmsoled score 7.5") == "high"
    assert parse_severity("cvss broadsoled score 7.5") == "high"
    assert parse_severity("cvss narrowsoled score 7.5") == "high"
    assert parse_severity("cvss heavysoled score 7.5") == "high"
    assert parse_severity("cvss lightsoled score 7.5") == "high"
    assert parse_severity("cvss thicksoled score 7.5") == "high"
    assert parse_severity("cvss thinsoled score 7.5") == "high"
    assert parse_severity("cvss widesoled score 7.5") == "high"
    assert parse_severity("cvss juttingsoled score 7.5") == "high"
    assert parse_severity("cvss recedingsoled score 7.5") == "high"
    assert parse_severity("cvss prominentsoled score 7.5") == "high"
    assert parse_severity("cvss lanternsoled score 7.5") == "high"
    assert parse_severity("cvss ironsoled score 7.5") == "high"
    assert parse_severity("cvss steelsoled score 7.5") == "high"
    assert parse_severity("cvss slacksoled score 7.5") == "high"
    assert parse_severity("cvss bigpalmed score 7.5") == "high"
    assert parse_severity("cvss smallpalmed score 7.5") == "high"
    assert parse_severity("cvss longpalmed score 7.5") == "high"
    assert parse_severity("cvss shortpalmed score 7.5") == "high"
    assert parse_severity("cvss squarepalmed score 7.5") == "high"
    assert parse_severity("cvss roundpalmed score 7.5") == "high"
    assert parse_severity("cvss pointedpalmed score 7.5") == "high"
    assert parse_severity("cvss strongpalmed score 7.5") == "high"
    assert parse_severity("cvss weakpalmed score 7.5") == "high"
    assert parse_severity("cvss firmpalmed score 7.5") == "high"
    assert parse_severity("cvss broadpalmed score 7.5") == "high"
    assert parse_severity("cvss narrowpalmed score 7.5") == "high"
    assert parse_severity("cvss heavypalmed score 7.5") == "high"
    assert parse_severity("cvss lightpalmed score 7.5") == "high"
    assert parse_severity("cvss thickpalmed score 7.5") == "high"
    assert parse_severity("cvss thinpalmed score 7.5") == "high"
    assert parse_severity("cvss widepalmed score 7.5") == "high"
    assert parse_severity("cvss juttingpalmed score 7.5") == "high"
    assert parse_severity("cvss recedingpalmed score 7.5") == "high"
    assert parse_severity("cvss prominentpalmed score 7.5") == "high"
    assert parse_severity("cvss lanternpalmed score 7.5") == "high"
    assert parse_severity("cvss ironpalmed score 7.5") == "high"
    assert parse_severity("cvss steelpalmed score 7.5") == "high"
    assert parse_severity("cvss slackpalmed score 7.5") == "high"
    assert parse_severity("cvss slackpalmed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigsoled score 7.5") == "high"
    assert parse_severity("7.5 cvss bigsoled score") == "high"
    assert parse_severity("bigsoled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallsoled score 7.5") == "high"
    assert parse_severity("7.5 cvss smallsoled score") == "high"
    assert parse_severity("smallsoled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longsoled score 7.5") == "high"
    assert parse_severity("7.5 cvss longsoled score") == "high"
    assert parse_severity("longsoled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigpalmed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigpalmed score") == "high"
    assert parse_severity("bigpalmed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallpalmed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallpalmed score") == "high"
    assert parse_severity("smallpalmed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longpalmed score 7.5") == "high"
    assert parse_severity("7.5 cvss longpalmed score") == "high"
    assert parse_severity("longpalmed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigsoled score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigsoled score of 11") is None
    assert parse_severity("the cvss bigsoled score is documented") is None
    assert parse_severity("cvss bigpalmed score of 11") is None
    assert parse_severity("bigsoled score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigknuckled_smallknuckled_longknuckled_shortknuckled_score_forms():
    # Regression: The bigknuckled, smallknuckled, longknuckled, shortknuckled, squareknuckled, roundknuckled, pointedknuckled, strongknuckled, weakknuckled, firmknuckled, broadknuckled, narrowknuckled, heavyknuckled, lightknuckled, thickknuckled, thinknuckled, wideknuckled, juttingknuckled, recedingknuckled, prominentknuckled, lanternknuckled, ironknuckled, steelknuckled, slackknuckled, bigjointed, smalljointed, longjointed, shortjointed, squarejointed, roundjointed, pointedjointed, strongjointed, weakjointed, firmjointed, broadjointed, narrowjointed, heavyjointed, lightjointed, thickjointed, thinjointed, widejointed, juttingjointed, recedingjointed, prominentjointed, lanternjointed, ironjointed, steeljointed, slackjointed qualifiers recorded no severity (0 of the 24 knuckled forms and
    # 0 of the 24 jointed forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigknuckled score 7.5") == "high"
    assert parse_severity("cvss smallknuckled score 7.5") == "high"
    assert parse_severity("cvss longknuckled score 7.5") == "high"
    assert parse_severity("cvss shortknuckled score 7.5") == "high"
    assert parse_severity("cvss squareknuckled score 7.5") == "high"
    assert parse_severity("cvss roundknuckled score 7.5") == "high"
    assert parse_severity("cvss pointedknuckled score 7.5") == "high"
    assert parse_severity("cvss strongknuckled score 7.5") == "high"
    assert parse_severity("cvss weakknuckled score 7.5") == "high"
    assert parse_severity("cvss firmknuckled score 7.5") == "high"
    assert parse_severity("cvss broadknuckled score 7.5") == "high"
    assert parse_severity("cvss narrowknuckled score 7.5") == "high"
    assert parse_severity("cvss heavyknuckled score 7.5") == "high"
    assert parse_severity("cvss lightknuckled score 7.5") == "high"
    assert parse_severity("cvss thickknuckled score 7.5") == "high"
    assert parse_severity("cvss thinknuckled score 7.5") == "high"
    assert parse_severity("cvss wideknuckled score 7.5") == "high"
    assert parse_severity("cvss juttingknuckled score 7.5") == "high"
    assert parse_severity("cvss recedingknuckled score 7.5") == "high"
    assert parse_severity("cvss prominentknuckled score 7.5") == "high"
    assert parse_severity("cvss lanternknuckled score 7.5") == "high"
    assert parse_severity("cvss ironknuckled score 7.5") == "high"
    assert parse_severity("cvss steelknuckled score 7.5") == "high"
    assert parse_severity("cvss slackknuckled score 7.5") == "high"
    assert parse_severity("cvss bigjointed score 7.5") == "high"
    assert parse_severity("cvss smalljointed score 7.5") == "high"
    assert parse_severity("cvss longjointed score 7.5") == "high"
    assert parse_severity("cvss shortjointed score 7.5") == "high"
    assert parse_severity("cvss squarejointed score 7.5") == "high"
    assert parse_severity("cvss roundjointed score 7.5") == "high"
    assert parse_severity("cvss pointedjointed score 7.5") == "high"
    assert parse_severity("cvss strongjointed score 7.5") == "high"
    assert parse_severity("cvss weakjointed score 7.5") == "high"
    assert parse_severity("cvss firmjointed score 7.5") == "high"
    assert parse_severity("cvss broadjointed score 7.5") == "high"
    assert parse_severity("cvss narrowjointed score 7.5") == "high"
    assert parse_severity("cvss heavyjointed score 7.5") == "high"
    assert parse_severity("cvss lightjointed score 7.5") == "high"
    assert parse_severity("cvss thickjointed score 7.5") == "high"
    assert parse_severity("cvss thinjointed score 7.5") == "high"
    assert parse_severity("cvss widejointed score 7.5") == "high"
    assert parse_severity("cvss juttingjointed score 7.5") == "high"
    assert parse_severity("cvss recedingjointed score 7.5") == "high"
    assert parse_severity("cvss prominentjointed score 7.5") == "high"
    assert parse_severity("cvss lanternjointed score 7.5") == "high"
    assert parse_severity("cvss ironjointed score 7.5") == "high"
    assert parse_severity("cvss steeljointed score 7.5") == "high"
    assert parse_severity("cvss slackjointed score 7.5") == "high"
    assert parse_severity("cvss slackjointed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigknuckled score 7.5") == "high"
    assert parse_severity("7.5 cvss bigknuckled score") == "high"
    assert parse_severity("bigknuckled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallknuckled score 7.5") == "high"
    assert parse_severity("7.5 cvss smallknuckled score") == "high"
    assert parse_severity("smallknuckled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longknuckled score 7.5") == "high"
    assert parse_severity("7.5 cvss longknuckled score") == "high"
    assert parse_severity("longknuckled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigjointed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigjointed score") == "high"
    assert parse_severity("bigjointed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalljointed score 7.5") == "high"
    assert parse_severity("7.5 cvss smalljointed score") == "high"
    assert parse_severity("smalljointed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longjointed score 7.5") == "high"
    assert parse_severity("7.5 cvss longjointed score") == "high"
    assert parse_severity("longjointed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigknuckled score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigknuckled score of 11") is None
    assert parse_severity("the cvss bigknuckled score is documented") is None
    assert parse_severity("cvss bigjointed score of 11") is None
    assert parse_severity("bigknuckled score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigmuscled_smallmuscled_longmuscled_shortmuscled_score_forms():
    # Regression: The bigmuscled, smallmuscled, longmuscled, shortmuscled, squaremuscled, roundmuscled, pointedmuscled, strongmuscled, weakmuscled, firmmuscled, broadmuscled, narrowmuscled, heavymuscled, lightmuscled, thickmuscled, thinmuscled, widemuscled, juttingmuscled, recedingmuscled, prominentmuscled, lanternmuscled, ironmuscled, steelmuscled, slackmuscled, bigsinewed, smallsinewed, longsinewed, shortsinewed, squaresinewed, roundsinewed, pointedsinewed, strongsinewed, weaksinewed, firmsinewed, broadsinewed, narrowsinewed, heavysinewed, lightsinewed, thicksinewed, thinsinewed, widesinewed, juttingsinewed, recedingsinewed, prominentsinewed, lanternsinewed, ironsinewed, steelsinewed, slacksinewed qualifiers recorded no severity (0 of the 24 muscled forms and
    # 0 of the 24 sinewed forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigmuscled score 7.5") == "high"
    assert parse_severity("cvss smallmuscled score 7.5") == "high"
    assert parse_severity("cvss longmuscled score 7.5") == "high"
    assert parse_severity("cvss shortmuscled score 7.5") == "high"
    assert parse_severity("cvss squaremuscled score 7.5") == "high"
    assert parse_severity("cvss roundmuscled score 7.5") == "high"
    assert parse_severity("cvss pointedmuscled score 7.5") == "high"
    assert parse_severity("cvss strongmuscled score 7.5") == "high"
    assert parse_severity("cvss weakmuscled score 7.5") == "high"
    assert parse_severity("cvss firmmuscled score 7.5") == "high"
    assert parse_severity("cvss broadmuscled score 7.5") == "high"
    assert parse_severity("cvss narrowmuscled score 7.5") == "high"
    assert parse_severity("cvss heavymuscled score 7.5") == "high"
    assert parse_severity("cvss lightmuscled score 7.5") == "high"
    assert parse_severity("cvss thickmuscled score 7.5") == "high"
    assert parse_severity("cvss thinmuscled score 7.5") == "high"
    assert parse_severity("cvss widemuscled score 7.5") == "high"
    assert parse_severity("cvss juttingmuscled score 7.5") == "high"
    assert parse_severity("cvss recedingmuscled score 7.5") == "high"
    assert parse_severity("cvss prominentmuscled score 7.5") == "high"
    assert parse_severity("cvss lanternmuscled score 7.5") == "high"
    assert parse_severity("cvss ironmuscled score 7.5") == "high"
    assert parse_severity("cvss steelmuscled score 7.5") == "high"
    assert parse_severity("cvss slackmuscled score 7.5") == "high"
    assert parse_severity("cvss bigsinewed score 7.5") == "high"
    assert parse_severity("cvss smallsinewed score 7.5") == "high"
    assert parse_severity("cvss longsinewed score 7.5") == "high"
    assert parse_severity("cvss shortsinewed score 7.5") == "high"
    assert parse_severity("cvss squaresinewed score 7.5") == "high"
    assert parse_severity("cvss roundsinewed score 7.5") == "high"
    assert parse_severity("cvss pointedsinewed score 7.5") == "high"
    assert parse_severity("cvss strongsinewed score 7.5") == "high"
    assert parse_severity("cvss weaksinewed score 7.5") == "high"
    assert parse_severity("cvss firmsinewed score 7.5") == "high"
    assert parse_severity("cvss broadsinewed score 7.5") == "high"
    assert parse_severity("cvss narrowsinewed score 7.5") == "high"
    assert parse_severity("cvss heavysinewed score 7.5") == "high"
    assert parse_severity("cvss lightsinewed score 7.5") == "high"
    assert parse_severity("cvss thicksinewed score 7.5") == "high"
    assert parse_severity("cvss thinsinewed score 7.5") == "high"
    assert parse_severity("cvss widesinewed score 7.5") == "high"
    assert parse_severity("cvss juttingsinewed score 7.5") == "high"
    assert parse_severity("cvss recedingsinewed score 7.5") == "high"
    assert parse_severity("cvss prominentsinewed score 7.5") == "high"
    assert parse_severity("cvss lanternsinewed score 7.5") == "high"
    assert parse_severity("cvss ironsinewed score 7.5") == "high"
    assert parse_severity("cvss steelsinewed score 7.5") == "high"
    assert parse_severity("cvss slacksinewed score 7.5") == "high"
    assert parse_severity("cvss slacksinewed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigmuscled score 7.5") == "high"
    assert parse_severity("7.5 cvss bigmuscled score") == "high"
    assert parse_severity("bigmuscled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallmuscled score 7.5") == "high"
    assert parse_severity("7.5 cvss smallmuscled score") == "high"
    assert parse_severity("smallmuscled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longmuscled score 7.5") == "high"
    assert parse_severity("7.5 cvss longmuscled score") == "high"
    assert parse_severity("longmuscled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigsinewed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigsinewed score") == "high"
    assert parse_severity("bigsinewed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallsinewed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallsinewed score") == "high"
    assert parse_severity("smallsinewed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longsinewed score 7.5") == "high"
    assert parse_severity("7.5 cvss longsinewed score") == "high"
    assert parse_severity("longsinewed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigmuscled score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigmuscled score of 11") is None
    assert parse_severity("the cvss bigmuscled score is documented") is None
    assert parse_severity("cvss bigsinewed score of 11") is None
    assert parse_severity("bigmuscled score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigveined_smallveined_longveined_shortveined_score_forms():
    # Regression: The bigveined, smallveined, longveined, shortveined, squareveined, roundveined, pointedveined, strongveined, weakveined, firmveined, broadveined, narrowveined, heavyveined, lightveined, thickveined, thinveined, wideveined, juttingveined, recedingveined, prominentveined, lanternveined, ironveined, steelveined, slackveined qualifiers recorded no severity (0 of the 24 veined forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigveined score 7.5") == "high"
    assert parse_severity("cvss smallveined score 7.5") == "high"
    assert parse_severity("cvss longveined score 7.5") == "high"
    assert parse_severity("cvss shortveined score 7.5") == "high"
    assert parse_severity("cvss squareveined score 7.5") == "high"
    assert parse_severity("cvss roundveined score 7.5") == "high"
    assert parse_severity("cvss pointedveined score 7.5") == "high"
    assert parse_severity("cvss strongveined score 7.5") == "high"
    assert parse_severity("cvss weakveined score 7.5") == "high"
    assert parse_severity("cvss firmveined score 7.5") == "high"
    assert parse_severity("cvss broadveined score 7.5") == "high"
    assert parse_severity("cvss narrowveined score 7.5") == "high"
    assert parse_severity("cvss heavyveined score 7.5") == "high"
    assert parse_severity("cvss lightveined score 7.5") == "high"
    assert parse_severity("cvss thickveined score 7.5") == "high"
    assert parse_severity("cvss thinveined score 7.5") == "high"
    assert parse_severity("cvss wideveined score 7.5") == "high"
    assert parse_severity("cvss juttingveined score 7.5") == "high"
    assert parse_severity("cvss recedingveined score 7.5") == "high"
    assert parse_severity("cvss prominentveined score 7.5") == "high"
    assert parse_severity("cvss lanternveined score 7.5") == "high"
    assert parse_severity("cvss ironveined score 7.5") == "high"
    assert parse_severity("cvss steelveined score 7.5") == "high"
    assert parse_severity("cvss slackveined score 7.5") == "high"
    assert parse_severity("cvss slackveined score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigveined score 7.5") == "high"
    assert parse_severity("7.5 cvss bigveined score") == "high"
    assert parse_severity("bigveined score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallveined score 7.5") == "high"
    assert parse_severity("7.5 cvss smallveined score") == "high"
    assert parse_severity("smallveined score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longveined score 7.5") == "high"
    assert parse_severity("7.5 cvss longveined score") == "high"
    assert parse_severity("longveined score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigveined score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigveined score of 11") is None
    assert parse_severity("the cvss bigveined score is documented") is None
    assert parse_severity("bigveined score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigtendoned_smalltendoned_longtendoned_shorttendoned_score_forms():
    # Regression: The bigtendoned, smalltendoned, longtendoned, shorttendoned, squaretendoned, roundtendoned, pointedtendoned, strongtendoned, weaktendoned, firmtendoned, broadtendoned, narrowtendoned, heavytendoned, lighttendoned, thicktendoned, thintendoned, widetendoned, juttingtendoned, recedingtendoned, prominenttendoned, lanterntendoned, irontendoned, steeltendoned, slacktendoned, bignerved, smallnerved, longnerved, shortnerved, squarenerved, roundnerved, pointednerved, strongnerved, weaknerved, firmnerved, broadnerved, narrownerved, heavynerved, lightnerved, thicknerved, thinnerved, widenerved, juttingnerved, recedingnerved, prominentnerved, lanternnerved, ironnerved, steelnerved, slacknerved qualifiers recorded no severity (0 of the 24 tendoned forms and
    # 0 of the 24 nerved forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigtendoned score 7.5") == "high"
    assert parse_severity("cvss smalltendoned score 7.5") == "high"
    assert parse_severity("cvss longtendoned score 7.5") == "high"
    assert parse_severity("cvss shorttendoned score 7.5") == "high"
    assert parse_severity("cvss squaretendoned score 7.5") == "high"
    assert parse_severity("cvss roundtendoned score 7.5") == "high"
    assert parse_severity("cvss pointedtendoned score 7.5") == "high"
    assert parse_severity("cvss strongtendoned score 7.5") == "high"
    assert parse_severity("cvss weaktendoned score 7.5") == "high"
    assert parse_severity("cvss firmtendoned score 7.5") == "high"
    assert parse_severity("cvss broadtendoned score 7.5") == "high"
    assert parse_severity("cvss narrowtendoned score 7.5") == "high"
    assert parse_severity("cvss heavytendoned score 7.5") == "high"
    assert parse_severity("cvss lighttendoned score 7.5") == "high"
    assert parse_severity("cvss thicktendoned score 7.5") == "high"
    assert parse_severity("cvss thintendoned score 7.5") == "high"
    assert parse_severity("cvss widetendoned score 7.5") == "high"
    assert parse_severity("cvss juttingtendoned score 7.5") == "high"
    assert parse_severity("cvss recedingtendoned score 7.5") == "high"
    assert parse_severity("cvss prominenttendoned score 7.5") == "high"
    assert parse_severity("cvss lanterntendoned score 7.5") == "high"
    assert parse_severity("cvss irontendoned score 7.5") == "high"
    assert parse_severity("cvss steeltendoned score 7.5") == "high"
    assert parse_severity("cvss slacktendoned score 7.5") == "high"
    assert parse_severity("cvss bignerved score 7.5") == "high"
    assert parse_severity("cvss smallnerved score 7.5") == "high"
    assert parse_severity("cvss longnerved score 7.5") == "high"
    assert parse_severity("cvss shortnerved score 7.5") == "high"
    assert parse_severity("cvss squarenerved score 7.5") == "high"
    assert parse_severity("cvss roundnerved score 7.5") == "high"
    assert parse_severity("cvss pointednerved score 7.5") == "high"
    assert parse_severity("cvss strongnerved score 7.5") == "high"
    assert parse_severity("cvss weaknerved score 7.5") == "high"
    assert parse_severity("cvss firmnerved score 7.5") == "high"
    assert parse_severity("cvss broadnerved score 7.5") == "high"
    assert parse_severity("cvss narrownerved score 7.5") == "high"
    assert parse_severity("cvss heavynerved score 7.5") == "high"
    assert parse_severity("cvss lightnerved score 7.5") == "high"
    assert parse_severity("cvss thicknerved score 7.5") == "high"
    assert parse_severity("cvss thinnerved score 7.5") == "high"
    assert parse_severity("cvss widenerved score 7.5") == "high"
    assert parse_severity("cvss juttingnerved score 7.5") == "high"
    assert parse_severity("cvss recedingnerved score 7.5") == "high"
    assert parse_severity("cvss prominentnerved score 7.5") == "high"
    assert parse_severity("cvss lanternnerved score 7.5") == "high"
    assert parse_severity("cvss ironnerved score 7.5") == "high"
    assert parse_severity("cvss steelnerved score 7.5") == "high"
    assert parse_severity("cvss slacknerved score 7.5") == "high"
    assert parse_severity("cvss slacknerved score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigtendoned score 7.5") == "high"
    assert parse_severity("7.5 cvss bigtendoned score") == "high"
    assert parse_severity("bigtendoned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalltendoned score 7.5") == "high"
    assert parse_severity("7.5 cvss smalltendoned score") == "high"
    assert parse_severity("smalltendoned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longtendoned score 7.5") == "high"
    assert parse_severity("7.5 cvss longtendoned score") == "high"
    assert parse_severity("longtendoned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bignerved score 7.5") == "high"
    assert parse_severity("7.5 cvss bignerved score") == "high"
    assert parse_severity("bignerved score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallnerved score 7.5") == "high"
    assert parse_severity("7.5 cvss smallnerved score") == "high"
    assert parse_severity("smallnerved score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longnerved score 7.5") == "high"
    assert parse_severity("7.5 cvss longnerved score") == "high"
    assert parse_severity("longnerved score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigtendoned score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigtendoned score of 11") is None
    assert parse_severity("the cvss bigtendoned score is documented") is None
    assert parse_severity("cvss bignerved score of 11") is None
    assert parse_severity("bigtendoned score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigarteried_smallarteried_longarteried_shortarteried_score_forms():
    # Regression: The bigarteried, smallarteried, longarteried, shortarteried, squarearteried, roundarteried, pointedarteried, strongarteried, weakarteried, firmarteried, broadarteried, narrowarteried, heavyarteried, lightarteried, thickarteried, thinarteried, widearteried, juttingarteried, recedingarteried, prominentarteried, lanternarteried, ironarteried, steelarteried, slackarteried, bigligamented, smallligamented, longligamented, shortligamented, squareligamented, roundligamented, pointedligamented, strongligamented, weakligamented, firmligamented, broadligamented, narrowligamented, heavyligamented, lightligamented, thickligamented, thinligamented, wideligamented, juttingligamented, recedingligamented, prominentligamented, lanternligamented, ironligamented, steelligamented, slackligamented qualifiers recorded no severity (0 of the 24 arteried forms and
    # 0 of the 24 ligamented forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigarteried score 7.5") == "high"
    assert parse_severity("cvss smallarteried score 7.5") == "high"
    assert parse_severity("cvss longarteried score 7.5") == "high"
    assert parse_severity("cvss shortarteried score 7.5") == "high"
    assert parse_severity("cvss squarearteried score 7.5") == "high"
    assert parse_severity("cvss roundarteried score 7.5") == "high"
    assert parse_severity("cvss pointedarteried score 7.5") == "high"
    assert parse_severity("cvss strongarteried score 7.5") == "high"
    assert parse_severity("cvss weakarteried score 7.5") == "high"
    assert parse_severity("cvss firmarteried score 7.5") == "high"
    assert parse_severity("cvss broadarteried score 7.5") == "high"
    assert parse_severity("cvss narrowarteried score 7.5") == "high"
    assert parse_severity("cvss heavyarteried score 7.5") == "high"
    assert parse_severity("cvss lightarteried score 7.5") == "high"
    assert parse_severity("cvss thickarteried score 7.5") == "high"
    assert parse_severity("cvss thinarteried score 7.5") == "high"
    assert parse_severity("cvss widearteried score 7.5") == "high"
    assert parse_severity("cvss juttingarteried score 7.5") == "high"
    assert parse_severity("cvss recedingarteried score 7.5") == "high"
    assert parse_severity("cvss prominentarteried score 7.5") == "high"
    assert parse_severity("cvss lanternarteried score 7.5") == "high"
    assert parse_severity("cvss ironarteried score 7.5") == "high"
    assert parse_severity("cvss steelarteried score 7.5") == "high"
    assert parse_severity("cvss slackarteried score 7.5") == "high"
    assert parse_severity("cvss bigligamented score 7.5") == "high"
    assert parse_severity("cvss smallligamented score 7.5") == "high"
    assert parse_severity("cvss longligamented score 7.5") == "high"
    assert parse_severity("cvss shortligamented score 7.5") == "high"
    assert parse_severity("cvss squareligamented score 7.5") == "high"
    assert parse_severity("cvss roundligamented score 7.5") == "high"
    assert parse_severity("cvss pointedligamented score 7.5") == "high"
    assert parse_severity("cvss strongligamented score 7.5") == "high"
    assert parse_severity("cvss weakligamented score 7.5") == "high"
    assert parse_severity("cvss firmligamented score 7.5") == "high"
    assert parse_severity("cvss broadligamented score 7.5") == "high"
    assert parse_severity("cvss narrowligamented score 7.5") == "high"
    assert parse_severity("cvss heavyligamented score 7.5") == "high"
    assert parse_severity("cvss lightligamented score 7.5") == "high"
    assert parse_severity("cvss thickligamented score 7.5") == "high"
    assert parse_severity("cvss thinligamented score 7.5") == "high"
    assert parse_severity("cvss wideligamented score 7.5") == "high"
    assert parse_severity("cvss juttingligamented score 7.5") == "high"
    assert parse_severity("cvss recedingligamented score 7.5") == "high"
    assert parse_severity("cvss prominentligamented score 7.5") == "high"
    assert parse_severity("cvss lanternligamented score 7.5") == "high"
    assert parse_severity("cvss ironligamented score 7.5") == "high"
    assert parse_severity("cvss steelligamented score 7.5") == "high"
    assert parse_severity("cvss slackligamented score 7.5") == "high"
    assert parse_severity("cvss slackligamented score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigarteried score 7.5") == "high"
    assert parse_severity("7.5 cvss bigarteried score") == "high"
    assert parse_severity("bigarteried score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallarteried score 7.5") == "high"
    assert parse_severity("7.5 cvss smallarteried score") == "high"
    assert parse_severity("smallarteried score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longarteried score 7.5") == "high"
    assert parse_severity("7.5 cvss longarteried score") == "high"
    assert parse_severity("longarteried score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigligamented score 7.5") == "high"
    assert parse_severity("7.5 cvss bigligamented score") == "high"
    assert parse_severity("bigligamented score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallligamented score 7.5") == "high"
    assert parse_severity("7.5 cvss smallligamented score") == "high"
    assert parse_severity("smallligamented score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longligamented score 7.5") == "high"
    assert parse_severity("7.5 cvss longligamented score") == "high"
    assert parse_severity("longligamented score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigarteried score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigarteried score of 11") is None
    assert parse_severity("the cvss bigarteried score is documented") is None
    assert parse_severity("cvss bigligamented score of 11") is None
    assert parse_severity("bigarteried score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigcartilaged_smallcartilaged_longcartilaged_shortcartilaged_score_forms():
    # Regression: The bigcartilaged, smallcartilaged, longcartilaged, shortcartilaged, squarecartilaged, roundcartilaged, pointedcartilaged, strongcartilaged, weakcartilaged, firmcartilaged, broadcartilaged, narrowcartilaged, heavycartilaged, lightcartilaged, thickcartilaged, thincartilaged, widecartilaged, juttingcartilaged, recedingcartilaged, prominentcartilaged, lanterncartilaged, ironcartilaged, steelcartilaged, slackcartilaged, bigfleshed, smallfleshed, longfleshed, shortfleshed, squarefleshed, roundfleshed, pointedfleshed, strongfleshed, weakfleshed, firmfleshed, broadfleshed, narrowfleshed, heavyfleshed, lightfleshed, thickfleshed, thinfleshed, widefleshed, juttingfleshed, recedingfleshed, prominentfleshed, lanternfleshed, ironfleshed, steelfleshed, slackfleshed qualifiers recorded no severity (0 of the 24 cartilaged forms and
    # 0 of the 24 fleshed forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigcartilaged score 7.5") == "high"
    assert parse_severity("cvss smallcartilaged score 7.5") == "high"
    assert parse_severity("cvss longcartilaged score 7.5") == "high"
    assert parse_severity("cvss shortcartilaged score 7.5") == "high"
    assert parse_severity("cvss squarecartilaged score 7.5") == "high"
    assert parse_severity("cvss roundcartilaged score 7.5") == "high"
    assert parse_severity("cvss pointedcartilaged score 7.5") == "high"
    assert parse_severity("cvss strongcartilaged score 7.5") == "high"
    assert parse_severity("cvss weakcartilaged score 7.5") == "high"
    assert parse_severity("cvss firmcartilaged score 7.5") == "high"
    assert parse_severity("cvss broadcartilaged score 7.5") == "high"
    assert parse_severity("cvss narrowcartilaged score 7.5") == "high"
    assert parse_severity("cvss heavycartilaged score 7.5") == "high"
    assert parse_severity("cvss lightcartilaged score 7.5") == "high"
    assert parse_severity("cvss thickcartilaged score 7.5") == "high"
    assert parse_severity("cvss thincartilaged score 7.5") == "high"
    assert parse_severity("cvss widecartilaged score 7.5") == "high"
    assert parse_severity("cvss juttingcartilaged score 7.5") == "high"
    assert parse_severity("cvss recedingcartilaged score 7.5") == "high"
    assert parse_severity("cvss prominentcartilaged score 7.5") == "high"
    assert parse_severity("cvss lanterncartilaged score 7.5") == "high"
    assert parse_severity("cvss ironcartilaged score 7.5") == "high"
    assert parse_severity("cvss steelcartilaged score 7.5") == "high"
    assert parse_severity("cvss slackcartilaged score 7.5") == "high"
    assert parse_severity("cvss bigfleshed score 7.5") == "high"
    assert parse_severity("cvss smallfleshed score 7.5") == "high"
    assert parse_severity("cvss longfleshed score 7.5") == "high"
    assert parse_severity("cvss shortfleshed score 7.5") == "high"
    assert parse_severity("cvss squarefleshed score 7.5") == "high"
    assert parse_severity("cvss roundfleshed score 7.5") == "high"
    assert parse_severity("cvss pointedfleshed score 7.5") == "high"
    assert parse_severity("cvss strongfleshed score 7.5") == "high"
    assert parse_severity("cvss weakfleshed score 7.5") == "high"
    assert parse_severity("cvss firmfleshed score 7.5") == "high"
    assert parse_severity("cvss broadfleshed score 7.5") == "high"
    assert parse_severity("cvss narrowfleshed score 7.5") == "high"
    assert parse_severity("cvss heavyfleshed score 7.5") == "high"
    assert parse_severity("cvss lightfleshed score 7.5") == "high"
    assert parse_severity("cvss thickfleshed score 7.5") == "high"
    assert parse_severity("cvss thinfleshed score 7.5") == "high"
    assert parse_severity("cvss widefleshed score 7.5") == "high"
    assert parse_severity("cvss juttingfleshed score 7.5") == "high"
    assert parse_severity("cvss recedingfleshed score 7.5") == "high"
    assert parse_severity("cvss prominentfleshed score 7.5") == "high"
    assert parse_severity("cvss lanternfleshed score 7.5") == "high"
    assert parse_severity("cvss ironfleshed score 7.5") == "high"
    assert parse_severity("cvss steelfleshed score 7.5") == "high"
    assert parse_severity("cvss slackfleshed score 7.5") == "high"
    assert parse_severity("cvss slackfleshed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigcartilaged score 7.5") == "high"
    assert parse_severity("7.5 cvss bigcartilaged score") == "high"
    assert parse_severity("bigcartilaged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallcartilaged score 7.5") == "high"
    assert parse_severity("7.5 cvss smallcartilaged score") == "high"
    assert parse_severity("smallcartilaged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longcartilaged score 7.5") == "high"
    assert parse_severity("7.5 cvss longcartilaged score") == "high"
    assert parse_severity("longcartilaged score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigfleshed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigfleshed score") == "high"
    assert parse_severity("bigfleshed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallfleshed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallfleshed score") == "high"
    assert parse_severity("smallfleshed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longfleshed score 7.5") == "high"
    assert parse_severity("7.5 cvss longfleshed score") == "high"
    assert parse_severity("longfleshed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigcartilaged score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigcartilaged score of 11") is None
    assert parse_severity("the cvss bigcartilaged score is documented") is None
    assert parse_severity("cvss bigfleshed score of 11") is None
    assert parse_severity("bigcartilaged score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigribbed_smallribbed_longribbed_shortribbed_score_forms():
    # Regression: The bigribbed, smallribbed, longribbed, shortribbed, squareribbed, roundribbed, pointedribbed, strongribbed, weakribbed, firmribbed, broadribbed, narrowribbed, heavyribbed, lightribbed, thickribbed, thinribbed, wideribbed, juttingribbed, recedingribbed, prominentribbed, lanternribbed, ironribbed, steelribbed, slackribbed, bigspined, smallspined, longspined, shortspined, squarespined, roundspined, pointedspined, strongspined, weakspined, firmspined, broadspined, narrowspined, heavyspined, lightspined, thickspined, thinspined, widespined, juttingspined, recedingspined, prominentspined, lanternspined, ironspined, steelspined, slackspined qualifiers recorded no severity (0 of the 24 ribbed forms and
    # 0 of the 24 spined forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigribbed score 7.5") == "high"
    assert parse_severity("cvss smallribbed score 7.5") == "high"
    assert parse_severity("cvss longribbed score 7.5") == "high"
    assert parse_severity("cvss shortribbed score 7.5") == "high"
    assert parse_severity("cvss squareribbed score 7.5") == "high"
    assert parse_severity("cvss roundribbed score 7.5") == "high"
    assert parse_severity("cvss pointedribbed score 7.5") == "high"
    assert parse_severity("cvss strongribbed score 7.5") == "high"
    assert parse_severity("cvss weakribbed score 7.5") == "high"
    assert parse_severity("cvss firmribbed score 7.5") == "high"
    assert parse_severity("cvss broadribbed score 7.5") == "high"
    assert parse_severity("cvss narrowribbed score 7.5") == "high"
    assert parse_severity("cvss heavyribbed score 7.5") == "high"
    assert parse_severity("cvss lightribbed score 7.5") == "high"
    assert parse_severity("cvss thickribbed score 7.5") == "high"
    assert parse_severity("cvss thinribbed score 7.5") == "high"
    assert parse_severity("cvss wideribbed score 7.5") == "high"
    assert parse_severity("cvss juttingribbed score 7.5") == "high"
    assert parse_severity("cvss recedingribbed score 7.5") == "high"
    assert parse_severity("cvss prominentribbed score 7.5") == "high"
    assert parse_severity("cvss lanternribbed score 7.5") == "high"
    assert parse_severity("cvss ironribbed score 7.5") == "high"
    assert parse_severity("cvss steelribbed score 7.5") == "high"
    assert parse_severity("cvss slackribbed score 7.5") == "high"
    assert parse_severity("cvss bigspined score 7.5") == "high"
    assert parse_severity("cvss smallspined score 7.5") == "high"
    assert parse_severity("cvss longspined score 7.5") == "high"
    assert parse_severity("cvss shortspined score 7.5") == "high"
    assert parse_severity("cvss squarespined score 7.5") == "high"
    assert parse_severity("cvss roundspined score 7.5") == "high"
    assert parse_severity("cvss pointedspined score 7.5") == "high"
    assert parse_severity("cvss strongspined score 7.5") == "high"
    assert parse_severity("cvss weakspined score 7.5") == "high"
    assert parse_severity("cvss firmspined score 7.5") == "high"
    assert parse_severity("cvss broadspined score 7.5") == "high"
    assert parse_severity("cvss narrowspined score 7.5") == "high"
    assert parse_severity("cvss heavyspined score 7.5") == "high"
    assert parse_severity("cvss lightspined score 7.5") == "high"
    assert parse_severity("cvss thickspined score 7.5") == "high"
    assert parse_severity("cvss thinspined score 7.5") == "high"
    assert parse_severity("cvss widespined score 7.5") == "high"
    assert parse_severity("cvss juttingspined score 7.5") == "high"
    assert parse_severity("cvss recedingspined score 7.5") == "high"
    assert parse_severity("cvss prominentspined score 7.5") == "high"
    assert parse_severity("cvss lanternspined score 7.5") == "high"
    assert parse_severity("cvss ironspined score 7.5") == "high"
    assert parse_severity("cvss steelspined score 7.5") == "high"
    assert parse_severity("cvss slackspined score 7.5") == "high"
    assert parse_severity("cvss slackspined score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigribbed score 7.5") == "high"
    assert parse_severity("7.5 cvss bigribbed score") == "high"
    assert parse_severity("bigribbed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallribbed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallribbed score") == "high"
    assert parse_severity("smallribbed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longribbed score 7.5") == "high"
    assert parse_severity("7.5 cvss longribbed score") == "high"
    assert parse_severity("longribbed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigspined score 7.5") == "high"
    assert parse_severity("7.5 cvss bigspined score") == "high"
    assert parse_severity("bigspined score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallspined score 7.5") == "high"
    assert parse_severity("7.5 cvss smallspined score") == "high"
    assert parse_severity("smallspined score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longspined score 7.5") == "high"
    assert parse_severity("7.5 cvss longspined score") == "high"
    assert parse_severity("longspined score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigribbed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigribbed score of 11") is None
    assert parse_severity("the cvss bigribbed score is documented") is None
    assert parse_severity("cvss bigspined score of 11") is None
    assert parse_severity("bigribbed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bignailed_smallnailed_longnailed_shortnailed_score_forms():
    # Regression: The bignailed, smallnailed, longnailed, shortnailed, squarenailed, roundnailed, pointednailed, strongnailed, weaknailed, firmnailed, broadnailed, narrownailed, heavynailed, lightnailed, thicknailed, thinnailed, widenailed, juttingnailed, recedingnailed, prominentnailed, lanternnailed, ironnailed, steelnailed, slacknailed, bigbearded, smallbearded, longbearded, shortbearded, squarebearded, roundbearded, pointedbearded, strongbearded, weakbearded, firmbearded, broadbearded, narrowbearded, heavybearded, lightbearded, thickbearded, thinbearded, widebearded, juttingbearded, recedingbearded, prominentbearded, lanternbearded, ironbearded, steelbearded, slackbearded qualifiers recorded no severity (0 of the 24 nailed forms and
    # 0 of the 24 bearded forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bignailed score 7.5") == "high"
    assert parse_severity("cvss smallnailed score 7.5") == "high"
    assert parse_severity("cvss longnailed score 7.5") == "high"
    assert parse_severity("cvss shortnailed score 7.5") == "high"
    assert parse_severity("cvss squarenailed score 7.5") == "high"
    assert parse_severity("cvss roundnailed score 7.5") == "high"
    assert parse_severity("cvss pointednailed score 7.5") == "high"
    assert parse_severity("cvss strongnailed score 7.5") == "high"
    assert parse_severity("cvss weaknailed score 7.5") == "high"
    assert parse_severity("cvss firmnailed score 7.5") == "high"
    assert parse_severity("cvss broadnailed score 7.5") == "high"
    assert parse_severity("cvss narrownailed score 7.5") == "high"
    assert parse_severity("cvss heavynailed score 7.5") == "high"
    assert parse_severity("cvss lightnailed score 7.5") == "high"
    assert parse_severity("cvss thicknailed score 7.5") == "high"
    assert parse_severity("cvss thinnailed score 7.5") == "high"
    assert parse_severity("cvss widenailed score 7.5") == "high"
    assert parse_severity("cvss juttingnailed score 7.5") == "high"
    assert parse_severity("cvss recedingnailed score 7.5") == "high"
    assert parse_severity("cvss prominentnailed score 7.5") == "high"
    assert parse_severity("cvss lanternnailed score 7.5") == "high"
    assert parse_severity("cvss ironnailed score 7.5") == "high"
    assert parse_severity("cvss steelnailed score 7.5") == "high"
    assert parse_severity("cvss slacknailed score 7.5") == "high"
    assert parse_severity("cvss bigbearded score 7.5") == "high"
    assert parse_severity("cvss smallbearded score 7.5") == "high"
    assert parse_severity("cvss longbearded score 7.5") == "high"
    assert parse_severity("cvss shortbearded score 7.5") == "high"
    assert parse_severity("cvss squarebearded score 7.5") == "high"
    assert parse_severity("cvss roundbearded score 7.5") == "high"
    assert parse_severity("cvss pointedbearded score 7.5") == "high"
    assert parse_severity("cvss strongbearded score 7.5") == "high"
    assert parse_severity("cvss weakbearded score 7.5") == "high"
    assert parse_severity("cvss firmbearded score 7.5") == "high"
    assert parse_severity("cvss broadbearded score 7.5") == "high"
    assert parse_severity("cvss narrowbearded score 7.5") == "high"
    assert parse_severity("cvss heavybearded score 7.5") == "high"
    assert parse_severity("cvss lightbearded score 7.5") == "high"
    assert parse_severity("cvss thickbearded score 7.5") == "high"
    assert parse_severity("cvss thinbearded score 7.5") == "high"
    assert parse_severity("cvss widebearded score 7.5") == "high"
    assert parse_severity("cvss juttingbearded score 7.5") == "high"
    assert parse_severity("cvss recedingbearded score 7.5") == "high"
    assert parse_severity("cvss prominentbearded score 7.5") == "high"
    assert parse_severity("cvss lanternbearded score 7.5") == "high"
    assert parse_severity("cvss ironbearded score 7.5") == "high"
    assert parse_severity("cvss steelbearded score 7.5") == "high"
    assert parse_severity("cvss slackbearded score 7.5") == "high"
    assert parse_severity("cvss slackbearded score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bignailed score 7.5") == "high"
    assert parse_severity("7.5 cvss bignailed score") == "high"
    assert parse_severity("bignailed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallnailed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallnailed score") == "high"
    assert parse_severity("smallnailed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longnailed score 7.5") == "high"
    assert parse_severity("7.5 cvss longnailed score") == "high"
    assert parse_severity("longnailed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigbearded score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbearded score") == "high"
    assert parse_severity("bigbearded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbearded score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbearded score") == "high"
    assert parse_severity("smallbearded score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbearded score 7.5") == "high"
    assert parse_severity("7.5 cvss longbearded score") == "high"
    assert parse_severity("longbearded score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bignailed score, a negative score
    # and a lone version.
    assert parse_severity("cvss bignailed score of 11") is None
    assert parse_severity("the cvss bignailed score is documented") is None
    assert parse_severity("cvss bigbearded score of 11") is None
    assert parse_severity("bignailed score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigmoustached_smallmoustached_longmoustached_shortmoustached_score_forms():
    # Regression: The bigmoustached, smallmoustached, longmoustached, shortmoustached, squaremoustached, roundmoustached, pointedmoustached, strongmoustached, weakmoustached, firmmoustached, broadmoustached, narrowmoustached, heavymoustached, lightmoustached, thickmoustached, thinmoustached, widemoustached, juttingmoustached, recedingmoustached, prominentmoustached, lanternmoustached, ironmoustached, steelmoustached, slackmoustached, bigwhiskered, smallwhiskered, longwhiskered, shortwhiskered, squarewhiskered, roundwhiskered, pointedwhiskered, strongwhiskered, weakwhiskered, firmwhiskered, broadwhiskered, narrowwhiskered, heavywhiskered, lightwhiskered, thickwhiskered, thinwhiskered, widewhiskered, juttingwhiskered, recedingwhiskered, prominentwhiskered, lanternwhiskered, ironwhiskered, steelwhiskered, slackwhiskered qualifiers recorded no severity (0 of the 24 moustached forms and
    # 0 of the 24 whiskered forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigmoustached score 7.5") == "high"
    assert parse_severity("cvss smallmoustached score 7.5") == "high"
    assert parse_severity("cvss longmoustached score 7.5") == "high"
    assert parse_severity("cvss shortmoustached score 7.5") == "high"
    assert parse_severity("cvss squaremoustached score 7.5") == "high"
    assert parse_severity("cvss roundmoustached score 7.5") == "high"
    assert parse_severity("cvss pointedmoustached score 7.5") == "high"
    assert parse_severity("cvss strongmoustached score 7.5") == "high"
    assert parse_severity("cvss weakmoustached score 7.5") == "high"
    assert parse_severity("cvss firmmoustached score 7.5") == "high"
    assert parse_severity("cvss broadmoustached score 7.5") == "high"
    assert parse_severity("cvss narrowmoustached score 7.5") == "high"
    assert parse_severity("cvss heavymoustached score 7.5") == "high"
    assert parse_severity("cvss lightmoustached score 7.5") == "high"
    assert parse_severity("cvss thickmoustached score 7.5") == "high"
    assert parse_severity("cvss thinmoustached score 7.5") == "high"
    assert parse_severity("cvss widemoustached score 7.5") == "high"
    assert parse_severity("cvss juttingmoustached score 7.5") == "high"
    assert parse_severity("cvss recedingmoustached score 7.5") == "high"
    assert parse_severity("cvss prominentmoustached score 7.5") == "high"
    assert parse_severity("cvss lanternmoustached score 7.5") == "high"
    assert parse_severity("cvss ironmoustached score 7.5") == "high"
    assert parse_severity("cvss steelmoustached score 7.5") == "high"
    assert parse_severity("cvss slackmoustached score 7.5") == "high"
    assert parse_severity("cvss bigwhiskered score 7.5") == "high"
    assert parse_severity("cvss smallwhiskered score 7.5") == "high"
    assert parse_severity("cvss longwhiskered score 7.5") == "high"
    assert parse_severity("cvss shortwhiskered score 7.5") == "high"
    assert parse_severity("cvss squarewhiskered score 7.5") == "high"
    assert parse_severity("cvss roundwhiskered score 7.5") == "high"
    assert parse_severity("cvss pointedwhiskered score 7.5") == "high"
    assert parse_severity("cvss strongwhiskered score 7.5") == "high"
    assert parse_severity("cvss weakwhiskered score 7.5") == "high"
    assert parse_severity("cvss firmwhiskered score 7.5") == "high"
    assert parse_severity("cvss broadwhiskered score 7.5") == "high"
    assert parse_severity("cvss narrowwhiskered score 7.5") == "high"
    assert parse_severity("cvss heavywhiskered score 7.5") == "high"
    assert parse_severity("cvss lightwhiskered score 7.5") == "high"
    assert parse_severity("cvss thickwhiskered score 7.5") == "high"
    assert parse_severity("cvss thinwhiskered score 7.5") == "high"
    assert parse_severity("cvss widewhiskered score 7.5") == "high"
    assert parse_severity("cvss juttingwhiskered score 7.5") == "high"
    assert parse_severity("cvss recedingwhiskered score 7.5") == "high"
    assert parse_severity("cvss prominentwhiskered score 7.5") == "high"
    assert parse_severity("cvss lanternwhiskered score 7.5") == "high"
    assert parse_severity("cvss ironwhiskered score 7.5") == "high"
    assert parse_severity("cvss steelwhiskered score 7.5") == "high"
    assert parse_severity("cvss slackwhiskered score 7.5") == "high"
    assert parse_severity("cvss slackwhiskered score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigmoustached score 7.5") == "high"
    assert parse_severity("7.5 cvss bigmoustached score") == "high"
    assert parse_severity("bigmoustached score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallmoustached score 7.5") == "high"
    assert parse_severity("7.5 cvss smallmoustached score") == "high"
    assert parse_severity("smallmoustached score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longmoustached score 7.5") == "high"
    assert parse_severity("7.5 cvss longmoustached score") == "high"
    assert parse_severity("longmoustached score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigwhiskered score 7.5") == "high"
    assert parse_severity("7.5 cvss bigwhiskered score") == "high"
    assert parse_severity("bigwhiskered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallwhiskered score 7.5") == "high"
    assert parse_severity("7.5 cvss smallwhiskered score") == "high"
    assert parse_severity("smallwhiskered score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longwhiskered score 7.5") == "high"
    assert parse_severity("7.5 cvss longwhiskered score") == "high"
    assert parse_severity("longwhiskered score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigmoustached score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigmoustached score of 11") is None
    assert parse_severity("the cvss bigmoustached score is documented") is None
    assert parse_severity("cvss bigwhiskered score of 11") is None
    assert parse_severity("bigmoustached score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigsideburned_smallsideburned_longsideburned_shortsideburned_score_forms():
    # Regression: The bigsideburned, smallsideburned, longsideburned, shortsideburned, squaresideburned, roundsideburned, pointedsideburned, strongsideburned, weaksideburned, firmsideburned, broadsideburned, narrowsideburned, heavysideburned, lightsideburned, thicksideburned, thinsideburned, widesideburned, juttingsideburned, recedingsideburned, prominentsideburned, lanternsideburned, ironsideburned, steelsideburned, slacksideburned, biggoateed, smallgoateed, longgoateed, shortgoateed, squaregoateed, roundgoateed, pointedgoateed, stronggoateed, weakgoateed, firmgoateed, broadgoateed, narrowgoateed, heavygoateed, lightgoateed, thickgoateed, thingoateed, widegoateed, juttinggoateed, recedinggoateed, prominentgoateed, lanterngoateed, irongoateed, steelgoateed, slackgoateed qualifiers recorded no severity (0 of the 24 sideburned forms and
    # 0 of the 24 goateed forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigsideburned score 7.5") == "high"
    assert parse_severity("cvss smallsideburned score 7.5") == "high"
    assert parse_severity("cvss longsideburned score 7.5") == "high"
    assert parse_severity("cvss shortsideburned score 7.5") == "high"
    assert parse_severity("cvss squaresideburned score 7.5") == "high"
    assert parse_severity("cvss roundsideburned score 7.5") == "high"
    assert parse_severity("cvss pointedsideburned score 7.5") == "high"
    assert parse_severity("cvss strongsideburned score 7.5") == "high"
    assert parse_severity("cvss weaksideburned score 7.5") == "high"
    assert parse_severity("cvss firmsideburned score 7.5") == "high"
    assert parse_severity("cvss broadsideburned score 7.5") == "high"
    assert parse_severity("cvss narrowsideburned score 7.5") == "high"
    assert parse_severity("cvss heavysideburned score 7.5") == "high"
    assert parse_severity("cvss lightsideburned score 7.5") == "high"
    assert parse_severity("cvss thicksideburned score 7.5") == "high"
    assert parse_severity("cvss thinsideburned score 7.5") == "high"
    assert parse_severity("cvss widesideburned score 7.5") == "high"
    assert parse_severity("cvss juttingsideburned score 7.5") == "high"
    assert parse_severity("cvss recedingsideburned score 7.5") == "high"
    assert parse_severity("cvss prominentsideburned score 7.5") == "high"
    assert parse_severity("cvss lanternsideburned score 7.5") == "high"
    assert parse_severity("cvss ironsideburned score 7.5") == "high"
    assert parse_severity("cvss steelsideburned score 7.5") == "high"
    assert parse_severity("cvss slacksideburned score 7.5") == "high"
    assert parse_severity("cvss biggoateed score 7.5") == "high"
    assert parse_severity("cvss smallgoateed score 7.5") == "high"
    assert parse_severity("cvss longgoateed score 7.5") == "high"
    assert parse_severity("cvss shortgoateed score 7.5") == "high"
    assert parse_severity("cvss squaregoateed score 7.5") == "high"
    assert parse_severity("cvss roundgoateed score 7.5") == "high"
    assert parse_severity("cvss pointedgoateed score 7.5") == "high"
    assert parse_severity("cvss stronggoateed score 7.5") == "high"
    assert parse_severity("cvss weakgoateed score 7.5") == "high"
    assert parse_severity("cvss firmgoateed score 7.5") == "high"
    assert parse_severity("cvss broadgoateed score 7.5") == "high"
    assert parse_severity("cvss narrowgoateed score 7.5") == "high"
    assert parse_severity("cvss heavygoateed score 7.5") == "high"
    assert parse_severity("cvss lightgoateed score 7.5") == "high"
    assert parse_severity("cvss thickgoateed score 7.5") == "high"
    assert parse_severity("cvss thingoateed score 7.5") == "high"
    assert parse_severity("cvss widegoateed score 7.5") == "high"
    assert parse_severity("cvss juttinggoateed score 7.5") == "high"
    assert parse_severity("cvss recedinggoateed score 7.5") == "high"
    assert parse_severity("cvss prominentgoateed score 7.5") == "high"
    assert parse_severity("cvss lanterngoateed score 7.5") == "high"
    assert parse_severity("cvss irongoateed score 7.5") == "high"
    assert parse_severity("cvss steelgoateed score 7.5") == "high"
    assert parse_severity("cvss slackgoateed score 7.5") == "high"
    assert parse_severity("cvss slackgoateed score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigsideburned score 7.5") == "high"
    assert parse_severity("7.5 cvss bigsideburned score") == "high"
    assert parse_severity("bigsideburned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallsideburned score 7.5") == "high"
    assert parse_severity("7.5 cvss smallsideburned score") == "high"
    assert parse_severity("smallsideburned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longsideburned score 7.5") == "high"
    assert parse_severity("7.5 cvss longsideburned score") == "high"
    assert parse_severity("longsideburned score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 biggoateed score 7.5") == "high"
    assert parse_severity("7.5 cvss biggoateed score") == "high"
    assert parse_severity("biggoateed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallgoateed score 7.5") == "high"
    assert parse_severity("7.5 cvss smallgoateed score") == "high"
    assert parse_severity("smallgoateed score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longgoateed score 7.5") == "high"
    assert parse_severity("7.5 cvss longgoateed score") == "high"
    assert parse_severity("longgoateed score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigsideburned score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigsideburned score of 11") is None
    assert parse_severity("the cvss bigsideburned score is documented") is None
    assert parse_severity("cvss biggoateed score of 11") is None
    assert parse_severity("bigsideburned score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigstubbled_smallstubbled_longstubbled_shortstubbled_score_forms():
    # Regression: The bigstubbled, smallstubbled, longstubbled, shortstubbled, squarestubbled, roundstubbled, pointedstubbled, strongstubbled, weakstubbled, firmstubbled, broadstubbled, narrowstubbled, heavystubbled, lightstubbled, thickstubbled, thinstubbled, widestubbled, juttingstubbled, recedingstubbled, prominentstubbled, lanternstubbled, ironstubbled, steelstubbled, slackstubbled, bigmustached, smallmustached, longmustached, shortmustached, squaremustached, roundmustached, pointedmustached, strongmustached, weakmustached, firmmustached, broadmustached, narrowmustached, heavymustached, lightmustached, thickmustached, thinmustached, widemustached, juttingmustached, recedingmustached, prominentmustached, lanternmustached, ironmustached, steelmustached, slackmustached qualifiers recorded no severity (0 of the 24 stubbled forms and
    # 0 of the 24 mustached forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigstubbled score 7.5") == "high"
    assert parse_severity("cvss smallstubbled score 7.5") == "high"
    assert parse_severity("cvss longstubbled score 7.5") == "high"
    assert parse_severity("cvss shortstubbled score 7.5") == "high"
    assert parse_severity("cvss squarestubbled score 7.5") == "high"
    assert parse_severity("cvss roundstubbled score 7.5") == "high"
    assert parse_severity("cvss pointedstubbled score 7.5") == "high"
    assert parse_severity("cvss strongstubbled score 7.5") == "high"
    assert parse_severity("cvss weakstubbled score 7.5") == "high"
    assert parse_severity("cvss firmstubbled score 7.5") == "high"
    assert parse_severity("cvss broadstubbled score 7.5") == "high"
    assert parse_severity("cvss narrowstubbled score 7.5") == "high"
    assert parse_severity("cvss heavystubbled score 7.5") == "high"
    assert parse_severity("cvss lightstubbled score 7.5") == "high"
    assert parse_severity("cvss thickstubbled score 7.5") == "high"
    assert parse_severity("cvss thinstubbled score 7.5") == "high"
    assert parse_severity("cvss widestubbled score 7.5") == "high"
    assert parse_severity("cvss juttingstubbled score 7.5") == "high"
    assert parse_severity("cvss recedingstubbled score 7.5") == "high"
    assert parse_severity("cvss prominentstubbled score 7.5") == "high"
    assert parse_severity("cvss lanternstubbled score 7.5") == "high"
    assert parse_severity("cvss ironstubbled score 7.5") == "high"
    assert parse_severity("cvss steelstubbled score 7.5") == "high"
    assert parse_severity("cvss slackstubbled score 7.5") == "high"
    assert parse_severity("cvss bigmustached score 7.5") == "high"
    assert parse_severity("cvss smallmustached score 7.5") == "high"
    assert parse_severity("cvss longmustached score 7.5") == "high"
    assert parse_severity("cvss shortmustached score 7.5") == "high"
    assert parse_severity("cvss squaremustached score 7.5") == "high"
    assert parse_severity("cvss roundmustached score 7.5") == "high"
    assert parse_severity("cvss pointedmustached score 7.5") == "high"
    assert parse_severity("cvss strongmustached score 7.5") == "high"
    assert parse_severity("cvss weakmustached score 7.5") == "high"
    assert parse_severity("cvss firmmustached score 7.5") == "high"
    assert parse_severity("cvss broadmustached score 7.5") == "high"
    assert parse_severity("cvss narrowmustached score 7.5") == "high"
    assert parse_severity("cvss heavymustached score 7.5") == "high"
    assert parse_severity("cvss lightmustached score 7.5") == "high"
    assert parse_severity("cvss thickmustached score 7.5") == "high"
    assert parse_severity("cvss thinmustached score 7.5") == "high"
    assert parse_severity("cvss widemustached score 7.5") == "high"
    assert parse_severity("cvss juttingmustached score 7.5") == "high"
    assert parse_severity("cvss recedingmustached score 7.5") == "high"
    assert parse_severity("cvss prominentmustached score 7.5") == "high"
    assert parse_severity("cvss lanternmustached score 7.5") == "high"
    assert parse_severity("cvss ironmustached score 7.5") == "high"
    assert parse_severity("cvss steelmustached score 7.5") == "high"
    assert parse_severity("cvss slackmustached score 7.5") == "high"
    assert parse_severity("cvss slackmustached score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigstubbled score 7.5") == "high"
    assert parse_severity("7.5 cvss bigstubbled score") == "high"
    assert parse_severity("bigstubbled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallstubbled score 7.5") == "high"
    assert parse_severity("7.5 cvss smallstubbled score") == "high"
    assert parse_severity("smallstubbled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longstubbled score 7.5") == "high"
    assert parse_severity("7.5 cvss longstubbled score") == "high"
    assert parse_severity("longstubbled score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigmustached score 7.5") == "high"
    assert parse_severity("7.5 cvss bigmustached score") == "high"
    assert parse_severity("bigmustached score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallmustached score 7.5") == "high"
    assert parse_severity("7.5 cvss smallmustached score") == "high"
    assert parse_severity("smallmustached score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longmustached score 7.5") == "high"
    assert parse_severity("7.5 cvss longmustached score") == "high"
    assert parse_severity("longmustached score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigstubbled score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigstubbled score of 11") is None
    assert parse_severity("the cvss bigstubbled score is documented") is None
    assert parse_severity("cvss bigmustached score of 11") is None
    assert parse_severity("bigstubbled score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigshaven_smallshaven_longshaven_shortshaven_score_forms():
    # Regression: The bigshaven, smallshaven, longshaven, shortshaven, squareshaven, roundshaven, pointedshaven, strongshaven, weakshaven, firmshaven, broadshaven, narrowshaven, heavyshaven, lightshaven, thickshaven, thinshaven, wideshaven, juttingshaven, recedingshaven, prominentshaven, lanternshaven, ironshaven, steelshaven, slackshaven, bigbeardless, smallbeardless, longbeardless, shortbeardless, squarebeardless, roundbeardless, pointedbeardless, strongbeardless, weakbeardless, firmbeardless, broadbeardless, narrowbeardless, heavybeardless, lightbeardless, thickbeardless, thinbeardless, widebeardless, juttingbeardless, recedingbeardless, prominentbeardless, lanternbeardless, ironbeardless, steelbeardless, slackbeardless qualifiers recorded no severity (0 of the 24 shaven forms and
    # 0 of the 24 beardless forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigshaven score 7.5") == "high"
    assert parse_severity("cvss smallshaven score 7.5") == "high"
    assert parse_severity("cvss longshaven score 7.5") == "high"
    assert parse_severity("cvss shortshaven score 7.5") == "high"
    assert parse_severity("cvss squareshaven score 7.5") == "high"
    assert parse_severity("cvss roundshaven score 7.5") == "high"
    assert parse_severity("cvss pointedshaven score 7.5") == "high"
    assert parse_severity("cvss strongshaven score 7.5") == "high"
    assert parse_severity("cvss weakshaven score 7.5") == "high"
    assert parse_severity("cvss firmshaven score 7.5") == "high"
    assert parse_severity("cvss broadshaven score 7.5") == "high"
    assert parse_severity("cvss narrowshaven score 7.5") == "high"
    assert parse_severity("cvss heavyshaven score 7.5") == "high"
    assert parse_severity("cvss lightshaven score 7.5") == "high"
    assert parse_severity("cvss thickshaven score 7.5") == "high"
    assert parse_severity("cvss thinshaven score 7.5") == "high"
    assert parse_severity("cvss wideshaven score 7.5") == "high"
    assert parse_severity("cvss juttingshaven score 7.5") == "high"
    assert parse_severity("cvss recedingshaven score 7.5") == "high"
    assert parse_severity("cvss prominentshaven score 7.5") == "high"
    assert parse_severity("cvss lanternshaven score 7.5") == "high"
    assert parse_severity("cvss ironshaven score 7.5") == "high"
    assert parse_severity("cvss steelshaven score 7.5") == "high"
    assert parse_severity("cvss slackshaven score 7.5") == "high"
    assert parse_severity("cvss bigbeardless score 7.5") == "high"
    assert parse_severity("cvss smallbeardless score 7.5") == "high"
    assert parse_severity("cvss longbeardless score 7.5") == "high"
    assert parse_severity("cvss shortbeardless score 7.5") == "high"
    assert parse_severity("cvss squarebeardless score 7.5") == "high"
    assert parse_severity("cvss roundbeardless score 7.5") == "high"
    assert parse_severity("cvss pointedbeardless score 7.5") == "high"
    assert parse_severity("cvss strongbeardless score 7.5") == "high"
    assert parse_severity("cvss weakbeardless score 7.5") == "high"
    assert parse_severity("cvss firmbeardless score 7.5") == "high"
    assert parse_severity("cvss broadbeardless score 7.5") == "high"
    assert parse_severity("cvss narrowbeardless score 7.5") == "high"
    assert parse_severity("cvss heavybeardless score 7.5") == "high"
    assert parse_severity("cvss lightbeardless score 7.5") == "high"
    assert parse_severity("cvss thickbeardless score 7.5") == "high"
    assert parse_severity("cvss thinbeardless score 7.5") == "high"
    assert parse_severity("cvss widebeardless score 7.5") == "high"
    assert parse_severity("cvss juttingbeardless score 7.5") == "high"
    assert parse_severity("cvss recedingbeardless score 7.5") == "high"
    assert parse_severity("cvss prominentbeardless score 7.5") == "high"
    assert parse_severity("cvss lanternbeardless score 7.5") == "high"
    assert parse_severity("cvss ironbeardless score 7.5") == "high"
    assert parse_severity("cvss steelbeardless score 7.5") == "high"
    assert parse_severity("cvss slackbeardless score 7.5") == "high"
    assert parse_severity("cvss slackbeardless score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigshaven score 7.5") == "high"
    assert parse_severity("7.5 cvss bigshaven score") == "high"
    assert parse_severity("bigshaven score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallshaven score 7.5") == "high"
    assert parse_severity("7.5 cvss smallshaven score") == "high"
    assert parse_severity("smallshaven score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longshaven score 7.5") == "high"
    assert parse_severity("7.5 cvss longshaven score") == "high"
    assert parse_severity("longshaven score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigbeardless score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbeardless score") == "high"
    assert parse_severity("bigbeardless score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbeardless score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbeardless score") == "high"
    assert parse_severity("smallbeardless score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbeardless score 7.5") == "high"
    assert parse_severity("7.5 cvss longbeardless score") == "high"
    assert parse_severity("longbeardless score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigshaven score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigshaven score of 11") is None
    assert parse_severity("the cvss bigshaven score is documented") is None
    assert parse_severity("cvss bigbeardless score of 11") is None
    assert parse_severity("bigshaven score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigclean_shaven_smallclean_shaven_longclean_shaven_shortclean_shaven_score_forms():
    # Regression: The bigclean-shaven, smallclean-shaven, longclean-shaven, shortclean-shaven, squareclean-shaven, roundclean-shaven, pointedclean-shaven, strongclean-shaven, weakclean-shaven, firmclean-shaven, broadclean-shaven, narrowclean-shaven, heavyclean-shaven, lightclean-shaven, thickclean-shaven, thinclean-shaven, wideclean-shaven, juttingclean-shaven, recedingclean-shaven, prominentclean-shaven, lanternclean-shaven, ironclean-shaven, steelclean-shaven, slackclean-shaven, bigstacheless, smallstacheless, longstacheless, shortstacheless, squarestacheless, roundstacheless, pointedstacheless, strongstacheless, weakstacheless, firmstacheless, broadstacheless, narrowstacheless, heavystacheless, lightstacheless, thickstacheless, thinstacheless, widestacheless, juttingstacheless, recedingstacheless, prominentstacheless, lanternstacheless, ironstacheless, steelstacheless, slackstacheless qualifiers recorded no severity (0 of the 24 clean-shaven forms and
    # 0 of the 24 stacheless forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigclean-shaven score 7.5") == "high"
    assert parse_severity("cvss smallclean-shaven score 7.5") == "high"
    assert parse_severity("cvss longclean-shaven score 7.5") == "high"
    assert parse_severity("cvss shortclean-shaven score 7.5") == "high"
    assert parse_severity("cvss squareclean-shaven score 7.5") == "high"
    assert parse_severity("cvss roundclean-shaven score 7.5") == "high"
    assert parse_severity("cvss pointedclean-shaven score 7.5") == "high"
    assert parse_severity("cvss strongclean-shaven score 7.5") == "high"
    assert parse_severity("cvss weakclean-shaven score 7.5") == "high"
    assert parse_severity("cvss firmclean-shaven score 7.5") == "high"
    assert parse_severity("cvss broadclean-shaven score 7.5") == "high"
    assert parse_severity("cvss narrowclean-shaven score 7.5") == "high"
    assert parse_severity("cvss heavyclean-shaven score 7.5") == "high"
    assert parse_severity("cvss lightclean-shaven score 7.5") == "high"
    assert parse_severity("cvss thickclean-shaven score 7.5") == "high"
    assert parse_severity("cvss thinclean-shaven score 7.5") == "high"
    assert parse_severity("cvss wideclean-shaven score 7.5") == "high"
    assert parse_severity("cvss juttingclean-shaven score 7.5") == "high"
    assert parse_severity("cvss recedingclean-shaven score 7.5") == "high"
    assert parse_severity("cvss prominentclean-shaven score 7.5") == "high"
    assert parse_severity("cvss lanternclean-shaven score 7.5") == "high"
    assert parse_severity("cvss ironclean-shaven score 7.5") == "high"
    assert parse_severity("cvss steelclean-shaven score 7.5") == "high"
    assert parse_severity("cvss slackclean-shaven score 7.5") == "high"
    assert parse_severity("cvss bigstacheless score 7.5") == "high"
    assert parse_severity("cvss smallstacheless score 7.5") == "high"
    assert parse_severity("cvss longstacheless score 7.5") == "high"
    assert parse_severity("cvss shortstacheless score 7.5") == "high"
    assert parse_severity("cvss squarestacheless score 7.5") == "high"
    assert parse_severity("cvss roundstacheless score 7.5") == "high"
    assert parse_severity("cvss pointedstacheless score 7.5") == "high"
    assert parse_severity("cvss strongstacheless score 7.5") == "high"
    assert parse_severity("cvss weakstacheless score 7.5") == "high"
    assert parse_severity("cvss firmstacheless score 7.5") == "high"
    assert parse_severity("cvss broadstacheless score 7.5") == "high"
    assert parse_severity("cvss narrowstacheless score 7.5") == "high"
    assert parse_severity("cvss heavystacheless score 7.5") == "high"
    assert parse_severity("cvss lightstacheless score 7.5") == "high"
    assert parse_severity("cvss thickstacheless score 7.5") == "high"
    assert parse_severity("cvss thinstacheless score 7.5") == "high"
    assert parse_severity("cvss widestacheless score 7.5") == "high"
    assert parse_severity("cvss juttingstacheless score 7.5") == "high"
    assert parse_severity("cvss recedingstacheless score 7.5") == "high"
    assert parse_severity("cvss prominentstacheless score 7.5") == "high"
    assert parse_severity("cvss lanternstacheless score 7.5") == "high"
    assert parse_severity("cvss ironstacheless score 7.5") == "high"
    assert parse_severity("cvss steelstacheless score 7.5") == "high"
    assert parse_severity("cvss slackstacheless score 7.5") == "high"
    assert parse_severity("cvss slackstacheless score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigclean-shaven score 7.5") == "high"
    assert parse_severity("7.5 cvss bigclean-shaven score") == "high"
    assert parse_severity("bigclean-shaven score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallclean-shaven score 7.5") == "high"
    assert parse_severity("7.5 cvss smallclean-shaven score") == "high"
    assert parse_severity("smallclean-shaven score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longclean-shaven score 7.5") == "high"
    assert parse_severity("7.5 cvss longclean-shaven score") == "high"
    assert parse_severity("longclean-shaven score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigstacheless score 7.5") == "high"
    assert parse_severity("7.5 cvss bigstacheless score") == "high"
    assert parse_severity("bigstacheless score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallstacheless score 7.5") == "high"
    assert parse_severity("7.5 cvss smallstacheless score") == "high"
    assert parse_severity("smallstacheless score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longstacheless score 7.5") == "high"
    assert parse_severity("7.5 cvss longstacheless score") == "high"
    assert parse_severity("longstacheless score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigclean-shaven score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigclean-shaven score of 11") is None
    assert parse_severity("the cvss bigclean-shaven score is documented") is None
    assert parse_severity("cvss bigstacheless score of 11") is None
    assert parse_severity("bigclean-shaven score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigwhiskerless_smallwhiskerless_longwhiskerless_shortwhiskerless_score_forms():
    # Regression: The bigwhiskerless, smallwhiskerless, longwhiskerless, shortwhiskerless, squarewhiskerless, roundwhiskerless, pointedwhiskerless, strongwhiskerless, weakwhiskerless, firmwhiskerless, broadwhiskerless, narrowwhiskerless, heavywhiskerless, lightwhiskerless, thickwhiskerless, thinwhiskerless, widewhiskerless, juttingwhiskerless, recedingwhiskerless, prominentwhiskerless, lanternwhiskerless, ironwhiskerless, steelwhiskerless, slackwhiskerless, bigmustacheless, smallmustacheless, longmustacheless, shortmustacheless, squaremustacheless, roundmustacheless, pointedmustacheless, strongmustacheless, weakmustacheless, firmmustacheless, broadmustacheless, narrowmustacheless, heavymustacheless, lightmustacheless, thickmustacheless, thinmustacheless, widemustacheless, juttingmustacheless, recedingmustacheless, prominentmustacheless, lanternmustacheless, ironmustacheless, steelmustacheless, slackmustacheless qualifiers recorded no severity (0 of the 24 whiskerless forms and
    # 0 of the 24 mustacheless forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigwhiskerless score 7.5") == "high"
    assert parse_severity("cvss smallwhiskerless score 7.5") == "high"
    assert parse_severity("cvss longwhiskerless score 7.5") == "high"
    assert parse_severity("cvss shortwhiskerless score 7.5") == "high"
    assert parse_severity("cvss squarewhiskerless score 7.5") == "high"
    assert parse_severity("cvss roundwhiskerless score 7.5") == "high"
    assert parse_severity("cvss pointedwhiskerless score 7.5") == "high"
    assert parse_severity("cvss strongwhiskerless score 7.5") == "high"
    assert parse_severity("cvss weakwhiskerless score 7.5") == "high"
    assert parse_severity("cvss firmwhiskerless score 7.5") == "high"
    assert parse_severity("cvss broadwhiskerless score 7.5") == "high"
    assert parse_severity("cvss narrowwhiskerless score 7.5") == "high"
    assert parse_severity("cvss heavywhiskerless score 7.5") == "high"
    assert parse_severity("cvss lightwhiskerless score 7.5") == "high"
    assert parse_severity("cvss thickwhiskerless score 7.5") == "high"
    assert parse_severity("cvss thinwhiskerless score 7.5") == "high"
    assert parse_severity("cvss widewhiskerless score 7.5") == "high"
    assert parse_severity("cvss juttingwhiskerless score 7.5") == "high"
    assert parse_severity("cvss recedingwhiskerless score 7.5") == "high"
    assert parse_severity("cvss prominentwhiskerless score 7.5") == "high"
    assert parse_severity("cvss lanternwhiskerless score 7.5") == "high"
    assert parse_severity("cvss ironwhiskerless score 7.5") == "high"
    assert parse_severity("cvss steelwhiskerless score 7.5") == "high"
    assert parse_severity("cvss slackwhiskerless score 7.5") == "high"
    assert parse_severity("cvss bigmustacheless score 7.5") == "high"
    assert parse_severity("cvss smallmustacheless score 7.5") == "high"
    assert parse_severity("cvss longmustacheless score 7.5") == "high"
    assert parse_severity("cvss shortmustacheless score 7.5") == "high"
    assert parse_severity("cvss squaremustacheless score 7.5") == "high"
    assert parse_severity("cvss roundmustacheless score 7.5") == "high"
    assert parse_severity("cvss pointedmustacheless score 7.5") == "high"
    assert parse_severity("cvss strongmustacheless score 7.5") == "high"
    assert parse_severity("cvss weakmustacheless score 7.5") == "high"
    assert parse_severity("cvss firmmustacheless score 7.5") == "high"
    assert parse_severity("cvss broadmustacheless score 7.5") == "high"
    assert parse_severity("cvss narrowmustacheless score 7.5") == "high"
    assert parse_severity("cvss heavymustacheless score 7.5") == "high"
    assert parse_severity("cvss lightmustacheless score 7.5") == "high"
    assert parse_severity("cvss thickmustacheless score 7.5") == "high"
    assert parse_severity("cvss thinmustacheless score 7.5") == "high"
    assert parse_severity("cvss widemustacheless score 7.5") == "high"
    assert parse_severity("cvss juttingmustacheless score 7.5") == "high"
    assert parse_severity("cvss recedingmustacheless score 7.5") == "high"
    assert parse_severity("cvss prominentmustacheless score 7.5") == "high"
    assert parse_severity("cvss lanternmustacheless score 7.5") == "high"
    assert parse_severity("cvss ironmustacheless score 7.5") == "high"
    assert parse_severity("cvss steelmustacheless score 7.5") == "high"
    assert parse_severity("cvss slackmustacheless score 7.5") == "high"
    assert parse_severity("cvss slackmustacheless score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigwhiskerless score 7.5") == "high"
    assert parse_severity("7.5 cvss bigwhiskerless score") == "high"
    assert parse_severity("bigwhiskerless score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallwhiskerless score 7.5") == "high"
    assert parse_severity("7.5 cvss smallwhiskerless score") == "high"
    assert parse_severity("smallwhiskerless score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longwhiskerless score 7.5") == "high"
    assert parse_severity("7.5 cvss longwhiskerless score") == "high"
    assert parse_severity("longwhiskerless score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigmustacheless score 7.5") == "high"
    assert parse_severity("7.5 cvss bigmustacheless score") == "high"
    assert parse_severity("bigmustacheless score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallmustacheless score 7.5") == "high"
    assert parse_severity("7.5 cvss smallmustacheless score") == "high"
    assert parse_severity("smallmustacheless score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longmustacheless score 7.5") == "high"
    assert parse_severity("7.5 cvss longmustacheless score") == "high"
    assert parse_severity("longmustacheless score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigwhiskerless score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigwhiskerless score of 11") is None
    assert parse_severity("the cvss bigwhiskerless score is documented") is None
    assert parse_severity("cvss bigmustacheless score of 11") is None
    assert parse_severity("bigwhiskerless score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigsmooth_cheeked_smallsmooth_cheeked_longsmooth_cheeked_shortsmooth_cheeked_score_forms():
    # Regression: The bigsmooth-cheeked, smallsmooth-cheeked, longsmooth-cheeked, shortsmooth-cheeked, squaresmooth-cheeked, roundsmooth-cheeked, pointedsmooth-cheeked, strongsmooth-cheeked, weaksmooth-cheeked, firmsmooth-cheeked, broadsmooth-cheeked, narrowsmooth-cheeked, heavysmooth-cheeked, lightsmooth-cheeked, thicksmooth-cheeked, thinsmooth-cheeked, widesmooth-cheeked, juttingsmooth-cheeked, recedingsmooth-cheeked, prominentsmooth-cheeked, lanternsmooth-cheeked, ironsmooth-cheeked, steelsmooth-cheeked, slacksmooth-cheeked, bigbare-cheeked, smallbare-cheeked, longbare-cheeked, shortbare-cheeked, squarebare-cheeked, roundbare-cheeked, pointedbare-cheeked, strongbare-cheeked, weakbare-cheeked, firmbare-cheeked, broadbare-cheeked, narrowbare-cheeked, heavybare-cheeked, lightbare-cheeked, thickbare-cheeked, thinbare-cheeked, widebare-cheeked, juttingbare-cheeked, recedingbare-cheeked, prominentbare-cheeked, lanternbare-cheeked, ironbare-cheeked, steelbare-cheeked, slackbare-cheeked qualifiers recorded no severity (0 of the 24 smooth-cheeked forms and
    # 0 of the 24 bare-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss longsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss squaresmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss weaksmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavysmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss thicksmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss widesmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelsmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacksmooth-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss longbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarebare-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavybare-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss widebare-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackbare-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackbare-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigsmooth-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigsmooth-cheeked score") == "high"
    assert parse_severity("bigsmooth-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallsmooth-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallsmooth-cheeked score") == "high"
    assert parse_severity("smallsmooth-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longsmooth-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longsmooth-cheeked score") == "high"
    assert parse_severity("longsmooth-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigbare-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbare-cheeked score") == "high"
    assert parse_severity("bigbare-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbare-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbare-cheeked score") == "high"
    assert parse_severity("smallbare-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbare-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longbare-cheeked score") == "high"
    assert parse_severity("longbare-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigsmooth-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigsmooth-cheeked score of 11") is None
    assert parse_severity("the cvss bigsmooth-cheeked score is documented") is None
    assert parse_severity("cvss bigbare-cheeked score of 11") is None
    assert parse_severity("bigsmooth-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigrosy_cheeked_smallrosy_cheeked_longrosy_cheeked_shortrosy_cheeked_score_forms():
    # Regression: The bigrosy-cheeked, smallrosy-cheeked, longrosy-cheeked, shortrosy-cheeked, squarerosy-cheeked, roundrosy-cheeked, pointedrosy-cheeked, strongrosy-cheeked, weakrosy-cheeked, firmrosy-cheeked, broadrosy-cheeked, narrowrosy-cheeked, heavyrosy-cheeked, lightrosy-cheeked, thickrosy-cheeked, thinrosy-cheeked, widerosy-cheeked, juttingrosy-cheeked, recedingrosy-cheeked, prominentrosy-cheeked, lanternrosy-cheeked, ironrosy-cheeked, steelrosy-cheeked, slackrosy-cheeked, bigpale-cheeked, smallpale-cheeked, longpale-cheeked, shortpale-cheeked, squarepale-cheeked, roundpale-cheeked, pointedpale-cheeked, strongpale-cheeked, weakpale-cheeked, firmpale-cheeked, broadpale-cheeked, narrowpale-cheeked, heavypale-cheeked, lightpale-cheeked, thickpale-cheeked, thinpale-cheeked, widepale-cheeked, juttingpale-cheeked, recedingpale-cheeked, prominentpale-cheeked, lanternpale-cheeked, ironpale-cheeked, steelpale-cheeked, slackpale-cheeked qualifiers recorded no severity (0 of the 24 rosy-cheeked forms and
    # 0 of the 24 pale-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss longrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarerosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss widerosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackrosy-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss longpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarepale-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavypale-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss widepale-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackpale-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackpale-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigrosy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigrosy-cheeked score") == "high"
    assert parse_severity("bigrosy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallrosy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallrosy-cheeked score") == "high"
    assert parse_severity("smallrosy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longrosy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longrosy-cheeked score") == "high"
    assert parse_severity("longrosy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigpale-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigpale-cheeked score") == "high"
    assert parse_severity("bigpale-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallpale-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallpale-cheeked score") == "high"
    assert parse_severity("smallpale-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longpale-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longpale-cheeked score") == "high"
    assert parse_severity("longpale-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigrosy-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigrosy-cheeked score of 11") is None
    assert parse_severity("the cvss bigrosy-cheeked score is documented") is None
    assert parse_severity("cvss bigpale-cheeked score of 11") is None
    assert parse_severity("bigrosy-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigflushed_cheeked_smallflushed_cheeked_longflushed_cheeked_shortflushed_cheeked_score_forms():
    # Regression: The bigflushed-cheeked, smallflushed-cheeked, longflushed-cheeked, shortflushed-cheeked, squareflushed-cheeked, roundflushed-cheeked, pointedflushed-cheeked, strongflushed-cheeked, weakflushed-cheeked, firmflushed-cheeked, broadflushed-cheeked, narrowflushed-cheeked, heavyflushed-cheeked, lightflushed-cheeked, thickflushed-cheeked, thinflushed-cheeked, wideflushed-cheeked, juttingflushed-cheeked, recedingflushed-cheeked, prominentflushed-cheeked, lanternflushed-cheeked, ironflushed-cheeked, steelflushed-cheeked, slackflushed-cheeked, bigsallow-cheeked, smallsallow-cheeked, longsallow-cheeked, shortsallow-cheeked, squaresallow-cheeked, roundsallow-cheeked, pointedsallow-cheeked, strongsallow-cheeked, weaksallow-cheeked, firmsallow-cheeked, broadsallow-cheeked, narrowsallow-cheeked, heavysallow-cheeked, lightsallow-cheeked, thicksallow-cheeked, thinsallow-cheeked, widesallow-cheeked, juttingsallow-cheeked, recedingsallow-cheeked, prominentsallow-cheeked, lanternsallow-cheeked, ironsallow-cheeked, steelsallow-cheeked, slacksallow-cheeked qualifiers recorded no severity (0 of the 24 flushed-cheeked forms and
    # 0 of the 24 sallow-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss longflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss squareflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss wideflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackflushed-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss longsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss squaresallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss weaksallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavysallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss thicksallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss widesallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelsallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacksallow-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacksallow-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigflushed-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigflushed-cheeked score") == "high"
    assert parse_severity("bigflushed-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallflushed-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallflushed-cheeked score") == "high"
    assert parse_severity("smallflushed-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longflushed-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longflushed-cheeked score") == "high"
    assert parse_severity("longflushed-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigsallow-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigsallow-cheeked score") == "high"
    assert parse_severity("bigsallow-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallsallow-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallsallow-cheeked score") == "high"
    assert parse_severity("smallsallow-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longsallow-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longsallow-cheeked score") == "high"
    assert parse_severity("longsallow-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigflushed-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigflushed-cheeked score of 11") is None
    assert parse_severity("the cvss bigflushed-cheeked score is documented") is None
    assert parse_severity("cvss bigsallow-cheeked score of 11") is None
    assert parse_severity("bigflushed-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigsunken_cheeked_smallsunken_cheeked_longsunken_cheeked_shortsunken_cheeked_score_forms():
    # Regression: The bigsunken-cheeked, smallsunken-cheeked, longsunken-cheeked, shortsunken-cheeked, squaresunken-cheeked, roundsunken-cheeked, pointedsunken-cheeked, strongsunken-cheeked, weaksunken-cheeked, firmsunken-cheeked, broadsunken-cheeked, narrowsunken-cheeked, heavysunken-cheeked, lightsunken-cheeked, thicksunken-cheeked, thinsunken-cheeked, widesunken-cheeked, juttingsunken-cheeked, recedingsunken-cheeked, prominentsunken-cheeked, lanternsunken-cheeked, ironsunken-cheeked, steelsunken-cheeked, slacksunken-cheeked, bighollow-cheeked, smallhollow-cheeked, longhollow-cheeked, shorthollow-cheeked, squarehollow-cheeked, roundhollow-cheeked, pointedhollow-cheeked, stronghollow-cheeked, weakhollow-cheeked, firmhollow-cheeked, broadhollow-cheeked, narrowhollow-cheeked, heavyhollow-cheeked, lighthollow-cheeked, thickhollow-cheeked, thinhollow-cheeked, widehollow-cheeked, juttinghollow-cheeked, recedinghollow-cheeked, prominenthollow-cheeked, lanternhollow-cheeked, ironhollow-cheeked, steelhollow-cheeked, slackhollow-cheeked qualifiers recorded no severity (0 of the 24 sunken-cheeked forms and
    # 0 of the 24 hollow-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss longsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss squaresunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss weaksunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavysunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss thicksunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss widesunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelsunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacksunken-cheeked score 7.5") == "high"
    assert parse_severity("cvss bighollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss longhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss shorthollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarehollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss stronghollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss lighthollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss widehollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttinghollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedinghollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominenthollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackhollow-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackhollow-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigsunken-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigsunken-cheeked score") == "high"
    assert parse_severity("bigsunken-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallsunken-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallsunken-cheeked score") == "high"
    assert parse_severity("smallsunken-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longsunken-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longsunken-cheeked score") == "high"
    assert parse_severity("longsunken-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bighollow-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bighollow-cheeked score") == "high"
    assert parse_severity("bighollow-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallhollow-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallhollow-cheeked score") == "high"
    assert parse_severity("smallhollow-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longhollow-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longhollow-cheeked score") == "high"
    assert parse_severity("longhollow-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigsunken-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigsunken-cheeked score of 11") is None
    assert parse_severity("the cvss bigsunken-cheeked score is documented") is None
    assert parse_severity("cvss bighollow-cheeked score of 11") is None
    assert parse_severity("bigsunken-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigfull_cheeked_smallfull_cheeked_longfull_cheeked_shortfull_cheeked_score_forms():
    # Regression: The bigfull-cheeked, smallfull-cheeked, longfull-cheeked, shortfull-cheeked, squarefull-cheeked, roundfull-cheeked, pointedfull-cheeked, strongfull-cheeked, weakfull-cheeked, firmfull-cheeked, broadfull-cheeked, narrowfull-cheeked, heavyfull-cheeked, lightfull-cheeked, thickfull-cheeked, thinfull-cheeked, widefull-cheeked, juttingfull-cheeked, recedingfull-cheeked, prominentfull-cheeked, lanternfull-cheeked, ironfull-cheeked, steelfull-cheeked, slackfull-cheeked, bigthin-cheeked, smallthin-cheeked, longthin-cheeked, shortthin-cheeked, squarethin-cheeked, roundthin-cheeked, pointedthin-cheeked, strongthin-cheeked, weakthin-cheeked, firmthin-cheeked, broadthin-cheeked, narrowthin-cheeked, heavythin-cheeked, lightthin-cheeked, thickthin-cheeked, thinthin-cheeked, widethin-cheeked, juttingthin-cheeked, recedingthin-cheeked, prominentthin-cheeked, lanternthin-cheeked, ironthin-cheeked, steelthin-cheeked, slackthin-cheeked qualifiers recorded no severity (0 of the 24 full-cheeked forms and
    # 0 of the 24 thin-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss longfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarefull-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss widefull-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackfull-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss longthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarethin-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavythin-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss widethin-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackthin-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackthin-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigfull-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigfull-cheeked score") == "high"
    assert parse_severity("bigfull-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallfull-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallfull-cheeked score") == "high"
    assert parse_severity("smallfull-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longfull-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longfull-cheeked score") == "high"
    assert parse_severity("longfull-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigthin-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigthin-cheeked score") == "high"
    assert parse_severity("bigthin-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallthin-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallthin-cheeked score") == "high"
    assert parse_severity("smallthin-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longthin-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longthin-cheeked score") == "high"
    assert parse_severity("longthin-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigfull-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigfull-cheeked score of 11") is None
    assert parse_severity("the cvss bigfull-cheeked score is documented") is None
    assert parse_severity("cvss bigthin-cheeked score of 11") is None
    assert parse_severity("bigfull-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigchubby_cheeked_smallchubby_cheeked_longchubby_cheeked_shortchubby_cheeked_score_forms():
    # Regression: The bigchubby-cheeked, smallchubby-cheeked, longchubby-cheeked, shortchubby-cheeked, squarechubby-cheeked, roundchubby-cheeked, pointedchubby-cheeked, strongchubby-cheeked, weakchubby-cheeked, firmchubby-cheeked, broadchubby-cheeked, narrowchubby-cheeked, heavychubby-cheeked, lightchubby-cheeked, thickchubby-cheeked, thinchubby-cheeked, widechubby-cheeked, juttingchubby-cheeked, recedingchubby-cheeked, prominentchubby-cheeked, lanternchubby-cheeked, ironchubby-cheeked, steelchubby-cheeked, slackchubby-cheeked, biggaunt-cheeked, smallgaunt-cheeked, longgaunt-cheeked, shortgaunt-cheeked, squaregaunt-cheeked, roundgaunt-cheeked, pointedgaunt-cheeked, stronggaunt-cheeked, weakgaunt-cheeked, firmgaunt-cheeked, broadgaunt-cheeked, narrowgaunt-cheeked, heavygaunt-cheeked, lightgaunt-cheeked, thickgaunt-cheeked, thingaunt-cheeked, widegaunt-cheeked, juttinggaunt-cheeked, recedinggaunt-cheeked, prominentgaunt-cheeked, lanterngaunt-cheeked, irongaunt-cheeked, steelgaunt-cheeked, slackgaunt-cheeked qualifiers recorded no severity (0 of the 24 chubby-cheeked forms and
    # 0 of the 24 gaunt-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss longchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarechubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavychubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss widechubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackchubby-cheeked score 7.5") == "high"
    assert parse_severity("cvss biggaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss longgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss squaregaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss stronggaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavygaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss thingaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss widegaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttinggaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedinggaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanterngaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss irongaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackgaunt-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackgaunt-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigchubby-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigchubby-cheeked score") == "high"
    assert parse_severity("bigchubby-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallchubby-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallchubby-cheeked score") == "high"
    assert parse_severity("smallchubby-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longchubby-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longchubby-cheeked score") == "high"
    assert parse_severity("longchubby-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 biggaunt-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss biggaunt-cheeked score") == "high"
    assert parse_severity("biggaunt-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallgaunt-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallgaunt-cheeked score") == "high"
    assert parse_severity("smallgaunt-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longgaunt-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longgaunt-cheeked score") == "high"
    assert parse_severity("longgaunt-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigchubby-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigchubby-cheeked score of 11") is None
    assert parse_severity("the cvss bigchubby-cheeked score is documented") is None
    assert parse_severity("cvss biggaunt-cheeked score of 11") is None
    assert parse_severity("bigchubby-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigplump_cheeked_smallplump_cheeked_longplump_cheeked_shortplump_cheeked_score_forms():
    # Regression: The bigplump-cheeked, smallplump-cheeked, longplump-cheeked, shortplump-cheeked, squareplump-cheeked, roundplump-cheeked, pointedplump-cheeked, strongplump-cheeked, weakplump-cheeked, firmplump-cheeked, broadplump-cheeked, narrowplump-cheeked, heavyplump-cheeked, lightplump-cheeked, thickplump-cheeked, thinplump-cheeked, wideplump-cheeked, juttingplump-cheeked, recedingplump-cheeked, prominentplump-cheeked, lanternplump-cheeked, ironplump-cheeked, steelplump-cheeked, slackplump-cheeked, biglean-cheeked, smalllean-cheeked, longlean-cheeked, shortlean-cheeked, squarelean-cheeked, roundlean-cheeked, pointedlean-cheeked, stronglean-cheeked, weaklean-cheeked, firmlean-cheeked, broadlean-cheeked, narrowlean-cheeked, heavylean-cheeked, lightlean-cheeked, thicklean-cheeked, thinlean-cheeked, widelean-cheeked, juttinglean-cheeked, recedinglean-cheeked, prominentlean-cheeked, lanternlean-cheeked, ironlean-cheeked, steellean-cheeked, slacklean-cheeked qualifiers recorded no severity (0 of the 24 plump-cheeked forms and
    # 0 of the 24 lean-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss longplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss squareplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss wideplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackplump-cheeked score 7.5") == "high"
    assert parse_severity("cvss biglean-cheeked score 7.5") == "high"
    assert parse_severity("cvss smalllean-cheeked score 7.5") == "high"
    assert parse_severity("cvss longlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarelean-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss stronglean-cheeked score 7.5") == "high"
    assert parse_severity("cvss weaklean-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavylean-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss thicklean-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss widelean-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttinglean-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedinglean-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironlean-cheeked score 7.5") == "high"
    assert parse_severity("cvss steellean-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacklean-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacklean-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigplump-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigplump-cheeked score") == "high"
    assert parse_severity("bigplump-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallplump-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallplump-cheeked score") == "high"
    assert parse_severity("smallplump-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longplump-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longplump-cheeked score") == "high"
    assert parse_severity("longplump-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 biglean-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss biglean-cheeked score") == "high"
    assert parse_severity("biglean-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalllean-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smalllean-cheeked score") == "high"
    assert parse_severity("smalllean-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longlean-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longlean-cheeked score") == "high"
    assert parse_severity("longlean-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigplump-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigplump-cheeked score of 11") is None
    assert parse_severity("the cvss bigplump-cheeked score is documented") is None
    assert parse_severity("cvss biglean-cheeked score of 11") is None
    assert parse_severity("bigplump-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigfat_cheeked_smallfat_cheeked_longfat_cheeked_shortfat_cheeked_score_forms():
    # Regression: The bigfat-cheeked, smallfat-cheeked, longfat-cheeked, shortfat-cheeked, squarefat-cheeked, roundfat-cheeked, pointedfat-cheeked, strongfat-cheeked, weakfat-cheeked, firmfat-cheeked, broadfat-cheeked, narrowfat-cheeked, heavyfat-cheeked, lightfat-cheeked, thickfat-cheeked, thinfat-cheeked, widefat-cheeked, juttingfat-cheeked, recedingfat-cheeked, prominentfat-cheeked, lanternfat-cheeked, ironfat-cheeked, steelfat-cheeked, slackfat-cheeked, bigskinny-cheeked, smallskinny-cheeked, longskinny-cheeked, shortskinny-cheeked, squareskinny-cheeked, roundskinny-cheeked, pointedskinny-cheeked, strongskinny-cheeked, weakskinny-cheeked, firmskinny-cheeked, broadskinny-cheeked, narrowskinny-cheeked, heavyskinny-cheeked, lightskinny-cheeked, thickskinny-cheeked, thinskinny-cheeked, wideskinny-cheeked, juttingskinny-cheeked, recedingskinny-cheeked, prominentskinny-cheeked, lanternskinny-cheeked, ironskinny-cheeked, steelskinny-cheeked, slackskinny-cheeked qualifiers recorded no severity (0 of the 24 fat-cheeked forms and
    # 0 of the 24 skinny-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss longfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarefat-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss widefat-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackfat-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss longskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss squareskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss wideskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackskinny-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackskinny-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigfat-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigfat-cheeked score") == "high"
    assert parse_severity("bigfat-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallfat-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallfat-cheeked score") == "high"
    assert parse_severity("smallfat-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longfat-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longfat-cheeked score") == "high"
    assert parse_severity("longfat-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigskinny-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigskinny-cheeked score") == "high"
    assert parse_severity("bigskinny-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallskinny-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallskinny-cheeked score") == "high"
    assert parse_severity("smallskinny-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longskinny-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longskinny-cheeked score") == "high"
    assert parse_severity("longskinny-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigfat-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigfat-cheeked score of 11") is None
    assert parse_severity("the cvss bigfat-cheeked score is documented") is None
    assert parse_severity("cvss bigskinny-cheeked score of 11") is None
    assert parse_severity("bigfat-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigbony_cheeked_smallbony_cheeked_longbony_cheeked_shortbony_cheeked_score_forms():
    # Regression: The bigbony-cheeked, smallbony-cheeked, longbony-cheeked, shortbony-cheeked, squarebony-cheeked, roundbony-cheeked, pointedbony-cheeked, strongbony-cheeked, weakbony-cheeked, firmbony-cheeked, broadbony-cheeked, narrowbony-cheeked, heavybony-cheeked, lightbony-cheeked, thickbony-cheeked, thinbony-cheeked, widebony-cheeked, juttingbony-cheeked, recedingbony-cheeked, prominentbony-cheeked, lanternbony-cheeked, ironbony-cheeked, steelbony-cheeked, slackbony-cheeked, bigfleshy-cheeked, smallfleshy-cheeked, longfleshy-cheeked, shortfleshy-cheeked, squarefleshy-cheeked, roundfleshy-cheeked, pointedfleshy-cheeked, strongfleshy-cheeked, weakfleshy-cheeked, firmfleshy-cheeked, broadfleshy-cheeked, narrowfleshy-cheeked, heavyfleshy-cheeked, lightfleshy-cheeked, thickfleshy-cheeked, thinfleshy-cheeked, widefleshy-cheeked, juttingfleshy-cheeked, recedingfleshy-cheeked, prominentfleshy-cheeked, lanternfleshy-cheeked, ironfleshy-cheeked, steelfleshy-cheeked, slackfleshy-cheeked qualifiers recorded no severity (0 of the 24 bony-cheeked forms and
    # 0 of the 24 fleshy-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss longbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarebony-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavybony-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss widebony-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackbony-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss longfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarefleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss widefleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackfleshy-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackfleshy-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigbony-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbony-cheeked score") == "high"
    assert parse_severity("bigbony-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbony-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbony-cheeked score") == "high"
    assert parse_severity("smallbony-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbony-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longbony-cheeked score") == "high"
    assert parse_severity("longbony-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigfleshy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigfleshy-cheeked score") == "high"
    assert parse_severity("bigfleshy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallfleshy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallfleshy-cheeked score") == "high"
    assert parse_severity("smallfleshy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longfleshy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longfleshy-cheeked score") == "high"
    assert parse_severity("longfleshy-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigbony-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigbony-cheeked score of 11") is None
    assert parse_severity("the cvss bigbony-cheeked score is documented") is None
    assert parse_severity("cvss bigfleshy-cheeked score of 11") is None
    assert parse_severity("bigbony-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigpudgy_cheeked_smallpudgy_cheeked_longpudgy_cheeked_shortpudgy_cheeked_score_forms():
    # Regression: The bigpudgy-cheeked, smallpudgy-cheeked, longpudgy-cheeked, shortpudgy-cheeked, squarepudgy-cheeked, roundpudgy-cheeked, pointedpudgy-cheeked, strongpudgy-cheeked, weakpudgy-cheeked, firmpudgy-cheeked, broadpudgy-cheeked, narrowpudgy-cheeked, heavypudgy-cheeked, lightpudgy-cheeked, thickpudgy-cheeked, thinpudgy-cheeked, widepudgy-cheeked, juttingpudgy-cheeked, recedingpudgy-cheeked, prominentpudgy-cheeked, lanternpudgy-cheeked, ironpudgy-cheeked, steelpudgy-cheeked, slackpudgy-cheeked, bigskeletal-cheeked, smallskeletal-cheeked, longskeletal-cheeked, shortskeletal-cheeked, squareskeletal-cheeked, roundskeletal-cheeked, pointedskeletal-cheeked, strongskeletal-cheeked, weakskeletal-cheeked, firmskeletal-cheeked, broadskeletal-cheeked, narrowskeletal-cheeked, heavyskeletal-cheeked, lightskeletal-cheeked, thickskeletal-cheeked, thinskeletal-cheeked, wideskeletal-cheeked, juttingskeletal-cheeked, recedingskeletal-cheeked, prominentskeletal-cheeked, lanternskeletal-cheeked, ironskeletal-cheeked, steelskeletal-cheeked, slackskeletal-cheeked qualifiers recorded no severity (0 of the 24 pudgy-cheeked forms and
    # 0 of the 24 skeletal-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss longpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarepudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavypudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss widepudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackpudgy-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss longskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss squareskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss wideskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackskeletal-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackskeletal-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigpudgy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigpudgy-cheeked score") == "high"
    assert parse_severity("bigpudgy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallpudgy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallpudgy-cheeked score") == "high"
    assert parse_severity("smallpudgy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longpudgy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longpudgy-cheeked score") == "high"
    assert parse_severity("longpudgy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigskeletal-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigskeletal-cheeked score") == "high"
    assert parse_severity("bigskeletal-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallskeletal-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallskeletal-cheeked score") == "high"
    assert parse_severity("smallskeletal-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longskeletal-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longskeletal-cheeked score") == "high"
    assert parse_severity("longskeletal-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigpudgy-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigpudgy-cheeked score of 11") is None
    assert parse_severity("the cvss bigpudgy-cheeked score is documented") is None
    assert parse_severity("cvss bigskeletal-cheeked score of 11") is None
    assert parse_severity("bigpudgy-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigdimpled_cheeked_smalldimpled_cheeked_longdimpled_cheeked_shortdimpled_cheeked_score_forms():
    # Regression: The bigdimpled-cheeked, smalldimpled-cheeked, longdimpled-cheeked, shortdimpled-cheeked, squaredimpled-cheeked, rounddimpled-cheeked, pointeddimpled-cheeked, strongdimpled-cheeked, weakdimpled-cheeked, firmdimpled-cheeked, broaddimpled-cheeked, narrowdimpled-cheeked, heavydimpled-cheeked, lightdimpled-cheeked, thickdimpled-cheeked, thindimpled-cheeked, widedimpled-cheeked, juttingdimpled-cheeked, recedingdimpled-cheeked, prominentdimpled-cheeked, lanterndimpled-cheeked, irondimpled-cheeked, steeldimpled-cheeked, slackdimpled-cheeked, bigfreckled-cheeked, smallfreckled-cheeked, longfreckled-cheeked, shortfreckled-cheeked, squarefreckled-cheeked, roundfreckled-cheeked, pointedfreckled-cheeked, strongfreckled-cheeked, weakfreckled-cheeked, firmfreckled-cheeked, broadfreckled-cheeked, narrowfreckled-cheeked, heavyfreckled-cheeked, lightfreckled-cheeked, thickfreckled-cheeked, thinfreckled-cheeked, widefreckled-cheeked, juttingfreckled-cheeked, recedingfreckled-cheeked, prominentfreckled-cheeked, lanternfreckled-cheeked, ironfreckled-cheeked, steelfreckled-cheeked, slackfreckled-cheeked qualifiers recorded no severity (0 of the 24 dimpled-cheeked forms and
    # 0 of the 24 freckled-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss smalldimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss longdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss squaredimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss rounddimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointeddimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss broaddimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavydimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thindimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss widedimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanterndimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss irondimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss steeldimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackdimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss longfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarefreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss widefreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackfreckled-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackfreckled-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigdimpled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigdimpled-cheeked score") == "high"
    assert parse_severity("bigdimpled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalldimpled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smalldimpled-cheeked score") == "high"
    assert parse_severity("smalldimpled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longdimpled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longdimpled-cheeked score") == "high"
    assert parse_severity("longdimpled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigfreckled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigfreckled-cheeked score") == "high"
    assert parse_severity("bigfreckled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallfreckled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallfreckled-cheeked score") == "high"
    assert parse_severity("smallfreckled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longfreckled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longfreckled-cheeked score") == "high"
    assert parse_severity("longfreckled-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigdimpled-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigdimpled-cheeked score of 11") is None
    assert parse_severity("the cvss bigdimpled-cheeked score is documented") is None
    assert parse_severity("cvss bigfreckled-cheeked score of 11") is None
    assert parse_severity("bigdimpled-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigwrinkled_cheeked_smallwrinkled_cheeked_longwrinkled_cheeked_shortwrinkled_cheeked_score_forms():
    # Regression: The bigwrinkled-cheeked, smallwrinkled-cheeked, longwrinkled-cheeked, shortwrinkled-cheeked, squarewrinkled-cheeked, roundwrinkled-cheeked, pointedwrinkled-cheeked, strongwrinkled-cheeked, weakwrinkled-cheeked, firmwrinkled-cheeked, broadwrinkled-cheeked, narrowwrinkled-cheeked, heavywrinkled-cheeked, lightwrinkled-cheeked, thickwrinkled-cheeked, thinwrinkled-cheeked, widewrinkled-cheeked, juttingwrinkled-cheeked, recedingwrinkled-cheeked, prominentwrinkled-cheeked, lanternwrinkled-cheeked, ironwrinkled-cheeked, steelwrinkled-cheeked, slackwrinkled-cheeked, bigscarred-cheeked, smallscarred-cheeked, longscarred-cheeked, shortscarred-cheeked, squarescarred-cheeked, roundscarred-cheeked, pointedscarred-cheeked, strongscarred-cheeked, weakscarred-cheeked, firmscarred-cheeked, broadscarred-cheeked, narrowscarred-cheeked, heavyscarred-cheeked, lightscarred-cheeked, thickscarred-cheeked, thinscarred-cheeked, widescarred-cheeked, juttingscarred-cheeked, recedingscarred-cheeked, prominentscarred-cheeked, lanternscarred-cheeked, ironscarred-cheeked, steelscarred-cheeked, slackscarred-cheeked qualifiers recorded no severity (0 of the 24 wrinkled-cheeked forms and
    # 0 of the 24 scarred-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss longwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarewrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavywrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss widewrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss longscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarescarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss widescarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackscarred-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackscarred-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigwrinkled-cheeked score") == "high"
    assert parse_severity("bigwrinkled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallwrinkled-cheeked score") == "high"
    assert parse_severity("smallwrinkled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longwrinkled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longwrinkled-cheeked score") == "high"
    assert parse_severity("longwrinkled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigscarred-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigscarred-cheeked score") == "high"
    assert parse_severity("bigscarred-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallscarred-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallscarred-cheeked score") == "high"
    assert parse_severity("smallscarred-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longscarred-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longscarred-cheeked score") == "high"
    assert parse_severity("longscarred-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigwrinkled-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigwrinkled-cheeked score of 11") is None
    assert parse_severity("the cvss bigwrinkled-cheeked score is documented") is None
    assert parse_severity("cvss bigscarred-cheeked score of 11") is None
    assert parse_severity("bigwrinkled-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigpimpled_cheeked_smallpimpled_cheeked_longpimpled_cheeked_shortpimpled_cheeked_score_forms():
    # Regression: The bigpimpled-cheeked, smallpimpled-cheeked, longpimpled-cheeked, shortpimpled-cheeked, squarepimpled-cheeked, roundpimpled-cheeked, pointedpimpled-cheeked, strongpimpled-cheeked, weakpimpled-cheeked, firmpimpled-cheeked, broadpimpled-cheeked, narrowpimpled-cheeked, heavypimpled-cheeked, lightpimpled-cheeked, thickpimpled-cheeked, thinpimpled-cheeked, widepimpled-cheeked, juttingpimpled-cheeked, recedingpimpled-cheeked, prominentpimpled-cheeked, lanternpimpled-cheeked, ironpimpled-cheeked, steelpimpled-cheeked, slackpimpled-cheeked, bigspotted-cheeked, smallspotted-cheeked, longspotted-cheeked, shortspotted-cheeked, squarespotted-cheeked, roundspotted-cheeked, pointedspotted-cheeked, strongspotted-cheeked, weakspotted-cheeked, firmspotted-cheeked, broadspotted-cheeked, narrowspotted-cheeked, heavyspotted-cheeked, lightspotted-cheeked, thickspotted-cheeked, thinspotted-cheeked, widespotted-cheeked, juttingspotted-cheeked, recedingspotted-cheeked, prominentspotted-cheeked, lanternspotted-cheeked, ironspotted-cheeked, steelspotted-cheeked, slackspotted-cheeked qualifiers recorded no severity (0 of the 24 pimpled-cheeked forms and
    # 0 of the 24 spotted-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss longpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarepimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavypimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss widepimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackpimpled-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss longspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarespotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss widespotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackspotted-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackspotted-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigpimpled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigpimpled-cheeked score") == "high"
    assert parse_severity("bigpimpled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallpimpled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallpimpled-cheeked score") == "high"
    assert parse_severity("smallpimpled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longpimpled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longpimpled-cheeked score") == "high"
    assert parse_severity("longpimpled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigspotted-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigspotted-cheeked score") == "high"
    assert parse_severity("bigspotted-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallspotted-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallspotted-cheeked score") == "high"
    assert parse_severity("smallspotted-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longspotted-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longspotted-cheeked score") == "high"
    assert parse_severity("longspotted-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigpimpled-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigpimpled-cheeked score of 11") is None
    assert parse_severity("the cvss bigpimpled-cheeked score is documented") is None
    assert parse_severity("cvss bigspotted-cheeked score of 11") is None
    assert parse_severity("bigpimpled-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigblotched_cheeked_smallblotched_cheeked_longblotched_cheeked_shortblotched_cheeked_score_forms():
    # Regression: The bigblotched-cheeked, smallblotched-cheeked, longblotched-cheeked, shortblotched-cheeked, squareblotched-cheeked, roundblotched-cheeked, pointedblotched-cheeked, strongblotched-cheeked, weakblotched-cheeked, firmblotched-cheeked, broadblotched-cheeked, narrowblotched-cheeked, heavyblotched-cheeked, lightblotched-cheeked, thickblotched-cheeked, thinblotched-cheeked, wideblotched-cheeked, juttingblotched-cheeked, recedingblotched-cheeked, prominentblotched-cheeked, lanternblotched-cheeked, ironblotched-cheeked, steelblotched-cheeked, slackblotched-cheeked, bigsunburnt-cheeked, smallsunburnt-cheeked, longsunburnt-cheeked, shortsunburnt-cheeked, squaresunburnt-cheeked, roundsunburnt-cheeked, pointedsunburnt-cheeked, strongsunburnt-cheeked, weaksunburnt-cheeked, firmsunburnt-cheeked, broadsunburnt-cheeked, narrowsunburnt-cheeked, heavysunburnt-cheeked, lightsunburnt-cheeked, thicksunburnt-cheeked, thinsunburnt-cheeked, widesunburnt-cheeked, juttingsunburnt-cheeked, recedingsunburnt-cheeked, prominentsunburnt-cheeked, lanternsunburnt-cheeked, ironsunburnt-cheeked, steelsunburnt-cheeked, slacksunburnt-cheeked qualifiers recorded no severity (0 of the 24 blotched-cheeked forms and
    # 0 of the 24 sunburnt-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss longblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss squareblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss wideblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackblotched-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss longsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss squaresunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss weaksunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavysunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss thicksunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss widesunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacksunburnt-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacksunburnt-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigblotched-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigblotched-cheeked score") == "high"
    assert parse_severity("bigblotched-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallblotched-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallblotched-cheeked score") == "high"
    assert parse_severity("smallblotched-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longblotched-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longblotched-cheeked score") == "high"
    assert parse_severity("longblotched-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigsunburnt-cheeked score") == "high"
    assert parse_severity("bigsunburnt-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallsunburnt-cheeked score") == "high"
    assert parse_severity("smallsunburnt-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longsunburnt-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longsunburnt-cheeked score") == "high"
    assert parse_severity("longsunburnt-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigblotched-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigblotched-cheeked score of 11") is None
    assert parse_severity("the cvss bigblotched-cheeked score is documented") is None
    assert parse_severity("cvss bigsunburnt-cheeked score of 11") is None
    assert parse_severity("bigblotched-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigweathered_cheeked_smallweathered_cheeked_longweathered_cheeked_shortweathered_cheeked_score_forms():
    # Regression: The bigweathered-cheeked, smallweathered-cheeked, longweathered-cheeked, shortweathered-cheeked, squareweathered-cheeked, roundweathered-cheeked, pointedweathered-cheeked, strongweathered-cheeked, weakweathered-cheeked, firmweathered-cheeked, broadweathered-cheeked, narrowweathered-cheeked, heavyweathered-cheeked, lightweathered-cheeked, thickweathered-cheeked, thinweathered-cheeked, wideweathered-cheeked, juttingweathered-cheeked, recedingweathered-cheeked, prominentweathered-cheeked, lanternweathered-cheeked, ironweathered-cheeked, steelweathered-cheeked, slackweathered-cheeked, bigtanned-cheeked, smalltanned-cheeked, longtanned-cheeked, shorttanned-cheeked, squaretanned-cheeked, roundtanned-cheeked, pointedtanned-cheeked, strongtanned-cheeked, weaktanned-cheeked, firmtanned-cheeked, broadtanned-cheeked, narrowtanned-cheeked, heavytanned-cheeked, lighttanned-cheeked, thicktanned-cheeked, thintanned-cheeked, widetanned-cheeked, juttingtanned-cheeked, recedingtanned-cheeked, prominenttanned-cheeked, lanterntanned-cheeked, irontanned-cheeked, steeltanned-cheeked, slacktanned-cheeked qualifiers recorded no severity (0 of the 24 weathered-cheeked forms and
    # 0 of the 24 tanned-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss longweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss squareweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss wideweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackweathered-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss smalltanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss longtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss shorttanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss squaretanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss weaktanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavytanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss lighttanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss thicktanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss thintanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss widetanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingtanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominenttanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanterntanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss irontanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss steeltanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacktanned-cheeked score 7.5") == "high"
    assert parse_severity("cvss slacktanned-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigweathered-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigweathered-cheeked score") == "high"
    assert parse_severity("bigweathered-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallweathered-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallweathered-cheeked score") == "high"
    assert parse_severity("smallweathered-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longweathered-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longweathered-cheeked score") == "high"
    assert parse_severity("longweathered-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigtanned-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigtanned-cheeked score") == "high"
    assert parse_severity("bigtanned-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smalltanned-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smalltanned-cheeked score") == "high"
    assert parse_severity("smalltanned-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longtanned-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longtanned-cheeked score") == "high"
    assert parse_severity("longtanned-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigweathered-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigweathered-cheeked score of 11") is None
    assert parse_severity("the cvss bigweathered-cheeked score is documented") is None
    assert parse_severity("cvss bigtanned-cheeked score of 11") is None
    assert parse_severity("bigweathered-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigchapped_cheeked_smallchapped_cheeked_longchapped_cheeked_shortchapped_cheeked_score_forms():
    # Regression: The bigchapped-cheeked, smallchapped-cheeked, longchapped-cheeked, shortchapped-cheeked, squarechapped-cheeked, roundchapped-cheeked, pointedchapped-cheeked, strongchapped-cheeked, weakchapped-cheeked, firmchapped-cheeked, broadchapped-cheeked, narrowchapped-cheeked, heavychapped-cheeked, lightchapped-cheeked, thickchapped-cheeked, thinchapped-cheeked, widechapped-cheeked, juttingchapped-cheeked, recedingchapped-cheeked, prominentchapped-cheeked, lanternchapped-cheeked, ironchapped-cheeked, steelchapped-cheeked, slackchapped-cheeked, bigstubbled-cheeked, smallstubbled-cheeked, longstubbled-cheeked, shortstubbled-cheeked, squarestubbled-cheeked, roundstubbled-cheeked, pointedstubbled-cheeked, strongstubbled-cheeked, weakstubbled-cheeked, firmstubbled-cheeked, broadstubbled-cheeked, narrowstubbled-cheeked, heavystubbled-cheeked, lightstubbled-cheeked, thickstubbled-cheeked, thinstubbled-cheeked, widestubbled-cheeked, juttingstubbled-cheeked, recedingstubbled-cheeked, prominentstubbled-cheeked, lanternstubbled-cheeked, ironstubbled-cheeked, steelstubbled-cheeked, slackstubbled-cheeked qualifiers recorded no severity (0 of the 24 chapped-cheeked forms and
    # 0 of the 24 stubbled-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss longchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarechapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavychapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss widechapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackchapped-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss longstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarestubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavystubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss widestubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackstubbled-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackstubbled-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigchapped-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigchapped-cheeked score") == "high"
    assert parse_severity("bigchapped-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallchapped-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallchapped-cheeked score") == "high"
    assert parse_severity("smallchapped-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longchapped-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longchapped-cheeked score") == "high"
    assert parse_severity("longchapped-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigstubbled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigstubbled-cheeked score") == "high"
    assert parse_severity("bigstubbled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallstubbled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallstubbled-cheeked score") == "high"
    assert parse_severity("smallstubbled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longstubbled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longstubbled-cheeked score") == "high"
    assert parse_severity("longstubbled-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigchapped-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigchapped-cheeked score of 11") is None
    assert parse_severity("the cvss bigchapped-cheeked score is documented") is None
    assert parse_severity("cvss bigstubbled-cheeked score of 11") is None
    assert parse_severity("bigchapped-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigbearded_cheeked_smallbearded_cheeked_longbearded_cheeked_shortbearded_cheeked_score_forms():
    # Regression: The bigbearded-cheeked, smallbearded-cheeked, longbearded-cheeked, shortbearded-cheeked, squarebearded-cheeked, roundbearded-cheeked, pointedbearded-cheeked, strongbearded-cheeked, weakbearded-cheeked, firmbearded-cheeked, broadbearded-cheeked, narrowbearded-cheeked, heavybearded-cheeked, lightbearded-cheeked, thickbearded-cheeked, thinbearded-cheeked, widebearded-cheeked, juttingbearded-cheeked, recedingbearded-cheeked, prominentbearded-cheeked, lanternbearded-cheeked, ironbearded-cheeked, steelbearded-cheeked, slackbearded-cheeked, bigmustached-cheeked, smallmustached-cheeked, longmustached-cheeked, shortmustached-cheeked, squaremustached-cheeked, roundmustached-cheeked, pointedmustached-cheeked, strongmustached-cheeked, weakmustached-cheeked, firmmustached-cheeked, broadmustached-cheeked, narrowmustached-cheeked, heavymustached-cheeked, lightmustached-cheeked, thickmustached-cheeked, thinmustached-cheeked, widemustached-cheeked, juttingmustached-cheeked, recedingmustached-cheeked, prominentmustached-cheeked, lanternmustached-cheeked, ironmustached-cheeked, steelmustached-cheeked, slackmustached-cheeked qualifiers recorded no severity (0 of the 24 bearded-cheeked forms and
    # 0 of the 24 mustached-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss longbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarebearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavybearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss widebearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackbearded-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss longmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss squaremustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavymustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss widemustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackmustached-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackmustached-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigbearded-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbearded-cheeked score") == "high"
    assert parse_severity("bigbearded-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbearded-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbearded-cheeked score") == "high"
    assert parse_severity("smallbearded-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbearded-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longbearded-cheeked score") == "high"
    assert parse_severity("longbearded-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigmustached-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigmustached-cheeked score") == "high"
    assert parse_severity("bigmustached-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallmustached-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallmustached-cheeked score") == "high"
    assert parse_severity("smallmustached-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longmustached-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longmustached-cheeked score") == "high"
    assert parse_severity("longmustached-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigbearded-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigbearded-cheeked score of 11") is None
    assert parse_severity("the cvss bigbearded-cheeked score is documented") is None
    assert parse_severity("cvss bigmustached-cheeked score of 11") is None
    assert parse_severity("bigbearded-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigwhiskered_cheeked_smallwhiskered_cheeked_longwhiskered_cheeked_shortwhiskered_cheeked_score_forms():
    # Regression: The bigwhiskered-cheeked, smallwhiskered-cheeked, longwhiskered-cheeked, shortwhiskered-cheeked, squarewhiskered-cheeked, roundwhiskered-cheeked, pointedwhiskered-cheeked, strongwhiskered-cheeked, weakwhiskered-cheeked, firmwhiskered-cheeked, broadwhiskered-cheeked, narrowwhiskered-cheeked, heavywhiskered-cheeked, lightwhiskered-cheeked, thickwhiskered-cheeked, thinwhiskered-cheeked, widewhiskered-cheeked, juttingwhiskered-cheeked, recedingwhiskered-cheeked, prominentwhiskered-cheeked, lanternwhiskered-cheeked, ironwhiskered-cheeked, steelwhiskered-cheeked, slackwhiskered-cheeked, bigunshaven-cheeked, smallunshaven-cheeked, longunshaven-cheeked, shortunshaven-cheeked, squareunshaven-cheeked, roundunshaven-cheeked, pointedunshaven-cheeked, strongunshaven-cheeked, weakunshaven-cheeked, firmunshaven-cheeked, broadunshaven-cheeked, narrowunshaven-cheeked, heavyunshaven-cheeked, lightunshaven-cheeked, thickunshaven-cheeked, thinunshaven-cheeked, wideunshaven-cheeked, juttingunshaven-cheeked, recedingunshaven-cheeked, prominentunshaven-cheeked, lanternunshaven-cheeked, ironunshaven-cheeked, steelunshaven-cheeked, slackunshaven-cheeked qualifiers recorded no severity (0 of the 24 whiskered-cheeked forms and
    # 0 of the 24 unshaven-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss longwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarewhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavywhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss widewhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss longunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss squareunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss wideunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackunshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackunshaven-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigwhiskered-cheeked score") == "high"
    assert parse_severity("bigwhiskered-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallwhiskered-cheeked score") == "high"
    assert parse_severity("smallwhiskered-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longwhiskered-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longwhiskered-cheeked score") == "high"
    assert parse_severity("longwhiskered-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigunshaven-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigunshaven-cheeked score") == "high"
    assert parse_severity("bigunshaven-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallunshaven-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallunshaven-cheeked score") == "high"
    assert parse_severity("smallunshaven-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longunshaven-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longunshaven-cheeked score") == "high"
    assert parse_severity("longunshaven-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigwhiskered-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigwhiskered-cheeked score of 11") is None
    assert parse_severity("the cvss bigwhiskered-cheeked score is documented") is None
    assert parse_severity("cvss bigunshaven-cheeked score of 11") is None
    assert parse_severity("bigwhiskered-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigshaven_cheeked_smallshaven_cheeked_longshaven_cheeked_shortshaven_cheeked_score_forms():
    # Regression: The bigshaven-cheeked, smallshaven-cheeked, longshaven-cheeked, shortshaven-cheeked, squareshaven-cheeked, roundshaven-cheeked, pointedshaven-cheeked, strongshaven-cheeked, weakshaven-cheeked, firmshaven-cheeked, broadshaven-cheeked, narrowshaven-cheeked, heavyshaven-cheeked, lightshaven-cheeked, thickshaven-cheeked, thinshaven-cheeked, wideshaven-cheeked, juttingshaven-cheeked, recedingshaven-cheeked, prominentshaven-cheeked, lanternshaven-cheeked, ironshaven-cheeked, steelshaven-cheeked, slackshaven-cheeked, bighairy-cheeked, smallhairy-cheeked, longhairy-cheeked, shorthairy-cheeked, squarehairy-cheeked, roundhairy-cheeked, pointedhairy-cheeked, stronghairy-cheeked, weakhairy-cheeked, firmhairy-cheeked, broadhairy-cheeked, narrowhairy-cheeked, heavyhairy-cheeked, lighthairy-cheeked, thickhairy-cheeked, thinhairy-cheeked, widehairy-cheeked, juttinghairy-cheeked, recedinghairy-cheeked, prominenthairy-cheeked, lanternhairy-cheeked, ironhairy-cheeked, steelhairy-cheeked, slackhairy-cheeked qualifiers recorded no severity (0 of the 24 shaven-cheeked forms and
    # 0 of the 24 hairy-cheeked forms stated high), and a version
    # stated first recorded the version number's band instead of the stated score's.
    assert parse_severity("cvss bigshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss longshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss squareshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss wideshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackshaven-cheeked score 7.5") == "high"
    assert parse_severity("cvss bighairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss longhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss shorthairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarehairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss stronghairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavyhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss lighthairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss widehairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttinghairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedinghairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominenthairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackhairy-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackhairy-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigshaven-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigshaven-cheeked score") == "high"
    assert parse_severity("bigshaven-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallshaven-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallshaven-cheeked score") == "high"
    assert parse_severity("smallshaven-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longshaven-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longshaven-cheeked score") == "high"
    assert parse_severity("longshaven-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bighairy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bighairy-cheeked score") == "high"
    assert parse_severity("bighairy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallhairy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallhairy-cheeked score") == "high"
    assert parse_severity("smallhairy-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longhairy-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longhairy-cheeked score") == "high"
    assert parse_severity("longhairy-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigshaven-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigshaven-cheeked score of 11") is None
    assert parse_severity("the cvss bigshaven-cheeked score is documented") is None
    assert parse_severity("cvss bighairy-cheeked score of 11") is None
    assert parse_severity("bigshaven-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None


def test_cvss_bigbristled_cheeked_smallbristled_cheeked_longbristled_cheeked_shortbristled_cheeked_score_forms():
    # Regression: The bigbristled-cheeked, smallbristled-cheeked, longbristled-cheeked, shortbristled-cheeked, squarebristled-cheeked, roundbristled-cheeked, pointedbristled-cheeked, strongbristled-cheeked, weakbristled-cheeked, firmbristled-cheeked, broadbristled-cheeked, narrowbristled-cheeked, heavybristled-cheeked, lightbristled-cheeked, thickbristled-cheeked, thinbristled-cheeked, widebristled-cheeked, juttingbristled-cheeked, recedingbristled-cheeked, prominentbristled-cheeked, lanternbristled-cheeked, ironbristled-cheeked, steelbristled-cheeked, slackbristled-cheeked, bigbristly-cheeked, smallbristly-cheeked, longbristly-cheeked, shortbristly-cheeked, squarebristly-cheeked, roundbristly-cheeked, pointedbristly-cheeked, strongbristly-cheeked, weakbristly-cheeked, firmbristly-cheeked, broadbristly-cheeked, narrowbristly-cheeked, heavybristly-cheeked, lightbristly-cheeked, thickbristly-cheeked, thinbristly-cheeked, widebristly-cheeked, juttingbristly-cheeked, recedingbristly-cheeked, prominentbristly-cheeked, lanternbristly-cheeked, ironbristly-cheeked, steelbristly-cheeked, slackbristly-cheeked score
    # forms stated a score the parser did not record (0 of the 24
    # bristled-cheeked forms and 0 of the 24 bristly-cheeked forms
    # stated high), and a version stated first recorded the version
    # number's band instead of the stated score's.
    assert parse_severity("cvss bigbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss longbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarebristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavybristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss widebristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackbristled-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss longbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarebristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavybristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss widebristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackbristly-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackbristly-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigbristled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbristled-cheeked score") == "high"
    assert parse_severity("bigbristled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbristled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbristled-cheeked score") == "high"
    assert parse_severity("smallbristled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbristled-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longbristled-cheeked score") == "high"
    assert parse_severity("longbristled-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigbristly-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbristly-cheeked score") == "high"
    assert parse_severity("bigbristly-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbristly-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbristly-cheeked score") == "high"
    assert parse_severity("smallbristly-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbristly-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longbristly-cheeked score") == "high"
    assert parse_severity("longbristly-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigbristled-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigbristled-cheeked score of 11") is None
    assert parse_severity("the cvss bigbristled-cheeked score is documented") is None
    assert parse_severity("cvss bigbristly-cheeked score of 11") is None
    assert parse_severity("bigbristled-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None

def test_cvss_bigwhiskery_cheeked_smallwhiskery_cheeked_longwhiskery_cheeked_shortwhiskery_cheeked_score_forms():
    # Regression: The bigwhiskery-cheeked, smallwhiskery-cheeked, longwhiskery-cheeked, shortwhiskery-cheeked, squarewhiskery-cheeked, roundwhiskery-cheeked, pointedwhiskery-cheeked, strongwhiskery-cheeked, weakwhiskery-cheeked, firmwhiskery-cheeked, broadwhiskery-cheeked, narrowwhiskery-cheeked, heavywhiskery-cheeked, lightwhiskery-cheeked, thickwhiskery-cheeked, thinwhiskery-cheeked, widewhiskery-cheeked, juttingwhiskery-cheeked, recedingwhiskery-cheeked, prominentwhiskery-cheeked, lanternwhiskery-cheeked, ironwhiskery-cheeked, steelwhiskery-cheeked, slackwhiskery-cheeked, bigbeardless-cheeked, smallbeardless-cheeked, longbeardless-cheeked, shortbeardless-cheeked, squarebeardless-cheeked, roundbeardless-cheeked, pointedbeardless-cheeked, strongbeardless-cheeked, weakbeardless-cheeked, firmbeardless-cheeked, broadbeardless-cheeked, narrowbeardless-cheeked, heavybeardless-cheeked, lightbeardless-cheeked, thickbeardless-cheeked, thinbeardless-cheeked, widebeardless-cheeked, juttingbeardless-cheeked, recedingbeardless-cheeked, prominentbeardless-cheeked, lanternbeardless-cheeked, ironbeardless-cheeked, steelbeardless-cheeked, slackbeardless-cheeked score
    # forms stated a score the parser did not record (0 of the 24
    # whiskery-cheeked forms and 0 of the 24 beardless-cheeked forms
    # stated high), and a version stated first recorded the version
    # number's band instead of the stated score's.
    assert parse_severity("cvss bigwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss longwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarewhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavywhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss widewhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("cvss bigbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss smallbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss longbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss shortbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss squarebeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss roundbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss pointedbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss strongbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss weakbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss firmbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss broadbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss narrowbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss heavybeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss lightbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss thickbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss thinbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss widebeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss juttingbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss recedingbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss prominentbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss lanternbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss ironbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss steelbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackbeardless-cheeked score 7.5") == "high"
    assert parse_severity("cvss slackbeardless-cheeked score: 9.1") == "critical"
    assert parse_severity("cvss 3.1 bigwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigwhiskery-cheeked score") == "high"
    assert parse_severity("bigwhiskery-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallwhiskery-cheeked score") == "high"
    assert parse_severity("smallwhiskery-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longwhiskery-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longwhiskery-cheeked score") == "high"
    assert parse_severity("longwhiskery-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 bigbeardless-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss bigbeardless-cheeked score") == "high"
    assert parse_severity("bigbeardless-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 smallbeardless-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss smallbeardless-cheeked score") == "high"
    assert parse_severity("smallbeardless-cheeked score 7.5 cvss") == "high"
    assert parse_severity("cvss 3.1 longbeardless-cheeked score 7.5") == "high"
    assert parse_severity("7.5 cvss longbeardless-cheeked score") == "high"
    assert parse_severity("longbeardless-cheeked score 7.5 cvss") == "high"
    # Adjacent forms stay unrecorded: an out-of-range or merely
    # documented score, a bare bigwhiskery-cheeked score, a negative score
    # and a lone version.
    assert parse_severity("cvss bigwhiskery-cheeked score of 11") is None
    assert parse_severity("the cvss bigwhiskery-cheeked score is documented") is None
    assert parse_severity("cvss bigbeardless-cheeked score of 11") is None
    assert parse_severity("bigwhiskery-cheeked score 7.5") is None
    assert parse_severity("-7.5 cvss") is None
    assert parse_severity("cvss version 3.1") is None
