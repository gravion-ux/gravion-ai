from pathlib import Path

import pytest

from gravion_ai.errors import ModuleError, ModuleTamperError
from gravion_ai.licensing.modules_sig import (
    build_manifest,
    sign_manifest,
    verify_module,
    write_signed_manifest,
)
from gravion_ai.modules.all_in_one.module import infer_route, parse_route
from gravion_ai.providers import GravionCoreProvider
from gravion_ai.registry import ModuleContext, default_registry
from gravion_ai.runtime import GravionRuntime


class RecordingProvider:
    name = "recording"

    def __init__(self):
        self.calls = []

    def complete(self, messages, model=None):
        self.calls.append((list(messages), model))
        return "recorded reply"


def _ctx(provider, model="gravion-omni"):
    return ModuleContext("You are Gravion, an AI assistant for Acme.", provider, model=model)


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("coder: fix this function", ("coder", "fix this function")),
        ("image: a logo for the bakery", ("image", "a logo for the bakery")),
        ("cyber: triage: alert from 10.0.0.8",
         ("cyber", "triage: alert from 10.0.0.8")),
        ("website-builder: a site for our cafe",
         ("website-builder", "a site for our cafe")),
        ("just a question about pricing",
         ("chat", "just a question about pricing")),
        ("note: remember the milk", ("chat", "note: remember the milk")),
        ("http: not a directive", ("chat", "http: not a directive")),
    ],
)
def test_parse_route(prompt, expected):
    assert parse_route(prompt) == expected


def test_parse_route_refuses_self_routing():
    with pytest.raises(ModuleError, match="cannot route to itself"):
        parse_route("all-in-one: coder: fix this")


@pytest.mark.parametrize(
    "prompt,expected",
    [
        # Regression: a directive with no space after the colon, or
        # with capitalised name, used to fall through to chat.
        ("coder:fix this function", ("coder", "fix this function")),
        ("Coder: fix this function", ("coder", "fix this function")),
        ("IMAGE:a logo for the bakery", ("image", "a logo for the bakery")),
    ],
)
def test_parse_route_directive_spelling_variants(prompt, expected):
    assert parse_route(prompt) == expected


def test_parse_route_refuses_capitalised_self_routing():
    with pytest.raises(ModuleError, match="cannot route to itself"):
        parse_route("All-In-One: coder: fix this")


@pytest.mark.parametrize(
    "prompt,expected",
    [
        # Regression: the underscore spelling the module
        # packages use was not a directive, so the directive
        # text stayed inside the routed prompt.
        ("website_builder: a site for our cafe",
         ("website-builder", "a site for our cafe")),
        ("data_analysis: mean of 2 4 6", ("data-analysis", "mean of 2 4 6")),
        ("document_qa: document: x question: y",
         ("document-qa", "document: x question: y")),
    ],
)
def test_parse_route_underscore_directives(prompt, expected):
    assert parse_route(prompt) == expected


def test_parse_route_refuses_underscore_self_routing():
    with pytest.raises(ModuleError, match="cannot route to itself"):
        parse_route("all_in_one: coder: fix this")


@pytest.mark.parametrize(
    "prompt,expected_module",
    [
        ("write a python function to sort a list", "coder"),
        ("draw a logo for the bakery", "image"),
        ("compose a song about the rain", "music"),
        ("make a short video clip of the sea", "video"),
        ("build a website for our cafe", "website-builder"),
        ("triage this alert about CVE-2024-12345", "cyber"),
        ("i need a refund for my invoice", "support"),
        ("plan steps for an agent workflow", "agentic"),
        ("what is a function in mathematics", "chat"),
        ("make something nice for me", "chat"),
        # The five text modules used to be directive-only: plain
        # requests for them fell through to chat.
        ("translate thank you into hindi", "translation"),
        ("summarize this article about monsoon rains", "summarization"),
        ("rank these passages for my query", "retrieval"),
        ("analyze these numbers and compute the mean", "data-analysis"),
        ("answer this question from the document", "document-qa"),
        # A lone text-module verb is not enough on its own.
        ("translate this for me", "chat"),
        ("summarize it please", "chat"),
        # Regression: a negated verb still routed on its
        # verb+noun signal, so "do not draw a logo" produced
        # an image instead of the explanation asked for.
        ("do not draw a logo, just explain what a logo is", "chat"),
        ("don't write a python function, explain functions", "chat"),
        ("never make a video, tell me about videos", "chat"),
        # A negation aimed at one module does not cancel a
        # clear signal for another.
        ("do not draw anything, write a python function", "coder"),
        # Regression: "optimise this algorithm" scored the
        # coder noun alone and fell through to chat, and
        # "search for cats in this document" scored the
        # retrieval verb alone because only the plural
        # "documents" was listed as its noun.
        ("optimise this algorithm", "coder"),
        ("optimize this python function", "coder"),
        ("search for cats in this document", "retrieval"),
        ("tldr this passage about cats", "summarization"),
        # Regression: edit verbs on an image or video, the
        # cyber response verbs and artefact nouns, the
        # translated text itself, searched files and a
        # spreadsheet each scored one point and fell
        # through to chat.
        ("edit this photo", "image"),
        ("upscale this image", "image"),
        ("remove background from this image", "image"),
        ("trim this video", "video"),
        ("subtitle this video", "video"),
        ("dub this clip", "video"),
        ("scan this server", "cyber"),
        ("block this ip address", "cyber"),
        ("is this ip malicious?", "cyber"),
        ("translate this document", "translation"),
        # Regression: a target language outside Hindi/English
        # scored the translate verb alone and fell through to
        # chat, where the serving model answered a translation
        # request with an unrelated morning-routine plan; code
        # translated to a programming language stays coder.
        ("translate 'good morning' to spanish", "translation"),
        ("how do you say thank you in spanish", "translation"),
        ("what is hello in spanish", "translation"),
        ("translate hello to german", "translation"),
        ("translate this python code to java", "coder"),
        ("search my files for budget", "retrieval"),
        ("analyze this spreadsheet", "data-analysis"),
        # Regression: listing both singular and plural
        # retrieval nouns counted one plural word twice
        # (raw token plus its stem), so "write a shell
        # script to backup files" tied coder 2-2 and fell
        # through to chat; the stems alone now carry the
        # plurals, and a plural search still routes.
        # SQL and shell requests named no listed language,
        # and agentic requests built on create, schedule
        # or set up scored the noun alone ("schedule an
        # agent" even reached the human-handoff check and
        # routed to support). The new verbs alone still
        # cannot hijack another module's request.
        ("write a shell script to backup files", "coder"),
        ("write a sql query to find users", "coder"),
        ("write a bash script to rename files", "coder"),
        ("search these documents for cats", "retrieval"),
        ("schedule an agent to send emails daily", "agentic"),
        ("create an automation for backups", "agentic"),
        ("set up a workflow for approvals", "agentic"),
        ("create a logo for the bakery", "image"),
        ("schedule a meeting with the team", "chat"),
        ("set the table for dinner", "chat"),
        # Regression: a class refactor, defensive idor and
        # security-header questions, a password-reset ask
        # and a csv analysis each scored one point at most
        # and fell through to chat.
        ("refactor this class to use dataclasses", "coder"),
        ("explain how idor happens and how to prevent it", "cyber"),
        ("what security headers should my site send", "cyber"),
        ("my password reset link expired, how do i get a new one", "support"),
        ("analyse this sales csv and find the top product", "data-analysis"),
        ("what is a class in school", "chat"),
        # Regression: home-network and threat
        # explanations, a concept explanation and
        # trip tasks each scored one point at most
        # and fell through to chat.
        ("how do i secure my home wifi router", "cyber"),
        ("explain what a firewall does", "cyber"),
        ("what is phishing and how to avoid it", "cyber"),
        ("book a cab to the airport tomorrow", "agentic"),
        ("remind me to call mom every sunday", "agentic"),
        ("track flight prices to dubai for me", "agentic"),
        ("write a loop to print numbers", "coder"),
        ("refactor this method", "coder"),
        ("how do i change my email address", "support"),
        # Regression: named malware and guard concepts
        # scored the explain verb alone, and after-sale
        # states (failed payment, delivered order,
        # renewed subscription, broken item) scored one
        # support noun, so both fell through to chat
        # and lost their modules' own answers. A lone
        # noun still cannot hijack a general question,
        # and a code object still outscores the broken
        # signal.
        ("explain what a keylogger is", "cyber"),
        ("explain what a rootkit is", "cyber"),
        ("explain what a vpn does", "cyber"),
        ("explain encryption and how it works", "cyber"),
        ("explain what a brute force attack is", "cyber"),
        ("how do i spot a fake website", "cyber"),
        ("what is two factor authentication", "cyber"),
        ("what is 2fa", "cyber"),
        ("my payment failed but money was deducted", "support"),
        ("my order shows delivered but i did not receive it", "support"),
        ("my subscription renewed automatically", "support"),
        ("the item i received is broken", "support"),
        ("fix this broken function", "coder"),
        ("what is a factor in mathematics", "chat"),
        # Regression: bare threat and guard concepts
        # scored the noun alone, everyday coder,
        # support and agentic asks scored one point,
        # and the wifi-router password reset tied
        # support with cyber, so all fell through to
        # chat and lost their modules' own answers.
        # Lone nouns and shared verbs still cannot
        # hijack a general question.
        ("what is a firewall", "cyber"),
        ("what is phishing", "cyber"),
        ("what is encryption", "cyber"),
        ("explain what spyware is", "cyber"),
        ("explain what a trojan is", "cyber"),
        ("what is a virus", "chat"),
        ("how do i sort a list in python", "coder"),
        ("explain what a variable is", "coder"),
        ("explain what a dictionary is", "coder"),
        ("what is a variable", "chat"),
        ("sort my photos", "chat"),
        ("my parcel is missing", "support"),
        ("how do i reset my wifi router password", "support"),
        ("secure my home wifi router", "cyber"),
        ("schedule a meeting for tomorrow", "agentic"),
        ("monitor my website uptime", "agentic"),
        ("set a reminder for 5 pm", "agentic"),
        ("what time is the meeting", "chat"),
        ("how does a fridge keep food cold", "chat"),
        ("the fridge is not cooling properly", "support"),
        ("my bluetooth speaker keeps disconnecting", "support"),
        ("how to protect my phone from theft", "cyber"),
        ("plan a small vegetable garden", "agentic"),
    ],
)
def test_parse_route_infers_clear_intent(prompt, expected_module):
    name, routed = parse_route(prompt)
    assert name == expected_module
    assert routed == prompt


@pytest.mark.parametrize(
    "prompt,expected_module",
    [
        (
            "document: The library opens at nine.\nquestion: when does it open",
            "document-qa",
        ),
        (
            "query: how do cats groom\npassage: Cats groom with their tongues.",
            "retrieval",
        ),
        ("summarize: Cats sleep for long hours each day.", "summarization"),
        ("summarise: Cats sleep for long hours each day.", "summarization"),
        # Regression: the "summarize this:" form scored one
        # intent point and fell through to chat, so the
        # module's own input form could never reach it.
        ("summarize this: Cats sleep for long hours each day.", "summarization"),
        ("summarize the following: Cats sleep for long hours each day.", "summarization"),
        # Regression: the noun forms ("summarize the following
        # text:") scored one intent point ("text" is not an
        # intent noun) and fell through to chat.
        ("summarize the following text: Cats sleep for long hours each day.", "summarization"),
        ("summarize this passage: Cats sleep for long hours each day.", "summarization"),
        # Regression: the "tldr:" prefix asks for the same
        # summary in shorthand but scored no intent point.
        ("tldr: Cats sleep for long hours each day.", "summarization"),
        ("tl;dr: Cats sleep for long hours each day.", "summarization"),
        # Regression: CVE sequence numbers have no seven-digit
        # cap in the cyber module, but the router's capped
        # pattern sent an eight-digit id to chat instead.
        ("CVE-2026-12345678 details", "cyber"),
        # Regression: the translation module's own leading
        # forms scored one intent point and fell through to
        # chat, so its documented input format could never
        # reach it through the all-in-one package.
        ("translate: hello", "translation"),
        ("translate to hindi: hello", "translation"),
        ("translate into english: namaste", "translation"),
        # The say-in-language shape carries no translate verb,
        # so it scored one intent point and fell through to
        # chat; the translation module coverage-gates its text.
        ("how do you say thank you in hindi", "translation"),
        ("how do you say shukriya in english", "translation"),
        # Regression: a statistic named with its numbers scored
        # one intent point and fell through to chat, so the
        # data-analysis module's local computation never ran.
        ("what is the mean of 2, 4, 6?", "data-analysis"),
        ("find the median of 3 1 2", "data-analysis"),
        ("average of 10 20 30", "data-analysis"),
        # Guards: a statistic without supplied numbers stays a
        # general question, a coding request keeps its coder
        # signal, and a negated statistic is not computed.
        ("explain what median means", "chat"),
        ("write code to compute the mean of 2 4 6", "coder"),
        ("do not compute the mean of 2 4 6, just explain averages", "chat"),
    ],
)
def test_parse_route_structural_markers_are_decisive(prompt, expected_module):
    name, routed = parse_route(prompt)
    assert name == expected_module
    assert routed == prompt


def test_all_in_one_defaults_to_chat():
    module = default_registry().instantiate("all-in-one")
    out = module.run(_ctx(GravionCoreProvider()), "what can you do?")
    # Routed to chat, whose deterministic capabilities answer
    # replaces the old echo fallback (28 Nov 2026 cycle).
    assert "write and review code" in out
    assert "You said" not in out


def test_all_in_one_routes_with_the_target_modules_own_brief():
    """Routing is delegation, not reimplementation: a coder
    directive reaches the provider with the coder module's own
    task guidance and brief applied."""
    provider = RecordingProvider()
    module = default_registry().instantiate("all-in-one")
    out = module.run(_ctx(provider), "coder: explain: what a decorator is")
    assert out == "recorded reply"
    (messages, model), = provider.calls
    assert model == "gravion-omni"
    assert "Coder mode: explain" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "explain: what a decorator is"}


def test_all_in_one_runtime_dev_end_to_end_with_gravion_omni(make_config):
    runtime = GravionRuntime(make_config(mode="development", model="gravion-omni"))
    assert runtime.resolve_model("all-in-one") == "gravion-omni"
    out = runtime.all_in_one("coder: write a haiku function")
    assert "haiku" in out.lower()
    assert "function" in out.lower()


def test_all_in_one_rejects_a_specialist_model(make_config):
    """A specialist behind the all-in-one package would silently
    downgrade most modules — refused, with the gaps named."""
    runtime = GravionRuntime(make_config(mode="development", model="gravion-chat"))
    with pytest.raises(ModuleError, match="cannot serve the all-in-one"):
        runtime.all_in_one("hello")


def test_all_in_one_accepts_a_custom_endpoint_model(make_config):
    """A custom model id (the deployment's own endpoint) passes
    through, as with every other capability."""
    runtime = GravionRuntime(make_config(mode="development", model="acme-llm-9000"))
    assert runtime.resolve_model("all-in-one") == "acme-llm-9000"


def test_all_in_one_manifest_signs_and_verifies(issuer, all_in_one_module_copy):
    payload = build_manifest(
        all_in_one_module_copy,
        name="all-in-one",
        module_type="all-in-one",
        version="0.1.0",
        entrypoint="gravion_ai.modules.all_in_one.module:AllInOneModule",
    )
    write_signed_manifest(all_in_one_module_copy, sign_manifest(payload, issuer))
    verified = verify_module(all_in_one_module_copy, issuer)
    assert verified["name"] == "all-in-one"
    assert verified["type"] == "all-in-one"
    assert "module.py" in verified["files"]


def test_bundled_all_in_one_manifest_is_unsigned(issuer):
    import gravion_ai.modules.all_in_one as all_in_one_pkg

    with pytest.raises(ModuleTamperError):
        verify_module(Path(all_in_one_pkg.__file__).parent, issuer)


def test_plural_and_security_intent_routes():
    # Regression: intent words matched raw, so plural requests
    # ("draw logos", "triage alerts") scored one point and fell
    # through to chat, and a plain security ask ("secure my
    # website against XSS") carried no cyber signal at all.
    assert infer_route("draw logos for my shop") == "image"
    assert infer_route("make songs about rain") == "music"
    assert infer_route("edit videos of my trip") == "video"
    assert infer_route("build websites for bakeries") == "website-builder"
    assert infer_route("triage alerts from the server") == "cyber"
    # Regression: a verb-plus-object intent beats a
    # noun-only tie ("triage a failed-login alert"
    # scored cyber 2 and support 2 and fell through
    # to chat, losing the cyber triage answer).
    assert infer_route("triage a failed-login alert") == "cyber"
    assert infer_route("triage this alert: failed logins, severity high") == "cyber"
    assert infer_route("triage: alert from 10.0.0.8 severity high, failed logins x50") == "cyber"
    assert infer_route("summarize articles about cats") == "summarization"
    assert infer_route("calculate averages of datasets") == "data-analysis"
    assert infer_route("how do I secure my website against XSS?") == "cyber"
    assert infer_route("protect my app from SQL injection") == "cyber"
    assert infer_route("scan my server for vulnerabilities") == "cyber"
    # Regression: a draining battery and blank
    # printer pages fell through to chat.
    assert infer_route("my laptop battery drains fast") == "support"
    assert infer_route("my printer prints blank pages") == "support"
    assert infer_route("tell me about batteries") == "chat"
    assert infer_route("tell me about printers") == "chat"
    # Negated and tied requests keep their existing handling.
    assert infer_route("do not draw logos") == "chat"
    assert infer_route("do not compute the averages of 2 4 6") == "chat"
    assert infer_route("build a secure website for a bakery") == "website-builder"
    assert infer_route("make videos and songs") == "chat"
    # The verb "means" is not the statistic "mean".
    assert infer_route("explain what median means") == "chat"


def test_review_and_explain_code_requests_route_to_coder():
    # Regression: review/explain/check verbs were not coder
    # intent signals, so "review this function" scored the
    # noun alone and fell through to chat, losing the coder
    # module's review/explain guidance.
    assert infer_route("review this function please") == "coder"
    assert infer_route("explain this function") == "coder"
    assert infer_route("describe this algorithm") == "coder"
    assert infer_route("check this function for errors") == "coder"
    assert infer_route("find the bug in this function") == "coder"
    # A lone verb or noun still cannot hijack a general
    # question, and a negated review verb routes nowhere.
    assert infer_route("review the report") == "chat"
    assert infer_route("explain recursion") == "chat"
    assert infer_route("do not review this code") == "chat"


def test_summary_text_and_media_signals_route():
    # Regression: "give me a summary of this text" scored
    # one summarization point, the translation module's
    # what-is/say shapes scored one translation point, and
    # sketch/animate/sing/site/sum requests each missed a
    # verb or noun, so all fell through to chat.
    assert infer_route("give me a summary of this text") == "summarization"
    assert infer_route("summarize this text") == "summarization"
    assert infer_route("what is hello in hindi?") == "translation"
    assert infer_route("say hello in hindi") == "translation"
    assert infer_route("sketch a portrait") == "image"
    assert infer_route("illustrate a story") == "image"
    assert infer_route("make a gif of a cat") == "video"
    assert infer_route("sing a song about rain") == "music"
    assert infer_route("build a site for a cafe") == "website-builder"
    assert infer_route("calculate the sum of 2, 4, 6") == "data-analysis"
    assert infer_route("what is the sum of 2, 4, 6?") == "data-analysis"
    assert infer_route("calculate the total of 2, 4") == "data-analysis"
    # "Sum up" asks for a summary, not a total, and a lone
    # verb still cannot hijack a general request.
    assert infer_route("sum up the meeting notes") == "chat"
    assert infer_route("draw a cat") == "chat"
    assert infer_route("animate a bouncing ball") == "chat"


def test_human_requests_and_order_status_route_to_support():
    # Regression: an explicit request for a human scored
    # no intent point and fell through to chat, losing the
    # support module's deterministic handoff.
    assert infer_route("i need a human agent") == "support"
    assert infer_route("get me your manager") == "support"
    assert infer_route("bot nahi chahiye") == "support"
    # An order-status question names no support verb.
    assert infer_route("where is my order") == "support"
    assert infer_route("mera order kahan hai") == "support"
    assert infer_route("order status please") == "support"
    # Topic questions and general requests stay with chat.
    assert infer_route("what are your customer service hours?") == "chat"
    assert infer_route("where is the capital of france?") == "chat"


def test_coder_creation_requests_route_to_coder():
    # Regression: creation verbs were not coder intent
    # signals, so "create a python api endpoint" scored
    # the noun alone and fell through to chat, losing the
    # coder module's own guidance.
    assert infer_route("create a python api endpoint") == "coder"
    assert infer_route("build a rest api in python") == "coder"
    assert infer_route("generate a regex to validate emails") == "coder"
    assert infer_route("add input validation to this function") == "coder"
    assert infer_route("create tests for this class") == "coder"
    # The shared creation verbs still cannot hijack the
    # media and website modules' own requests, and a
    # negated creation verb routes nowhere.
    assert infer_route("create a logo for the bakery") == "image"
    assert infer_route("build a website for our cafe") == "website-builder"
    assert infer_route("make something nice for me") == "chat"
    assert infer_route("do not create a python function") == "chat"


def test_cyber_incident_requests_route_to_cyber():
    # Regression: incident-check and account-compromise
    # requests scored one cyber point at most and fell
    # through to chat, losing the cyber module's own
    # phishing, clicked-link and two-factor answers.
    assert infer_route("check if this email is phishing") == "cyber"
    assert infer_route("detect malware on this laptop") == "cyber"
    assert infer_route("respond to this incident") == "cyber"
    assert infer_route("is this link suspicious") == "cyber"
    assert infer_route("my account was hacked") == "cyber"
    assert infer_route("how do i enable two factor authentication") == "cyber"
    assert infer_route("what should i do after clicking a suspicious link") == "cyber"
    assert infer_route("report this scam") == "cyber"
    assert infer_route("remove malware from my laptop") == "cyber"
    # A scam named with its message is the phishing
    # check, and fixing the home wifi is defensive
    # work; the bare concepts and wifi code stay
    # with chat and coder.
    assert infer_route("is this email a scam") == "cyber"
    assert infer_route("fix my wifi") == "cyber"
    assert infer_route("what is wifi") == "chat"
    assert infer_route("fix wifi code") == "coder"
    # A code object still outscores the shared check verb,
    # and a lone check or link stays a general question.
    assert infer_route("check this function for errors") == "coder"
    assert infer_route("check the weather") == "chat"
    assert infer_route("what is a link in a chain") == "chat"


def test_support_billing_and_delivery_requests_route_to_support():
    # Regression: billing and delivery problems scored
    # the order noun alone or nothing and fell through
    # to chat, losing the support module's own
    # duplicate-charge and delivery answers.
    assert infer_route("i was charged twice for my order") == "support"
    assert infer_route("my order is late") == "support"
    assert infer_route("my package arrived damaged") == "support"
    assert infer_route("return this item") == "support"
    assert infer_route("change my delivery address") == "support"
    assert infer_route("where is my package") == "support"
    # A lone return, address or item still cannot hijack
    # a general request.
    assert infer_route("return a value from this function") == "chat"
    assert infer_route("what is the address of the museum") == "chat"


def test_agentic_creation_requests_route_to_agentic():
    # Regression: build/make/generate/design were not
    # agentic intent signals, so "build an agent" scored
    # the noun alone, fell to the human-handoff check
    # and routed to support, and "make an automation"
    # fell through to chat, losing the agentic module's
    # own build detection.
    assert infer_route("build an agent that sorts my inbox") == "agentic"
    assert infer_route("make an automation that backs up files nightly") == "agentic"
    assert infer_route("generate a workflow for approvals") == "agentic"
    assert infer_route("design an agent workflow") == "agentic"
    assert infer_route("create a bot that posts daily") == "agentic"
    assert infer_route("build a chatbot for reminders") == "agentic"
    assert infer_route("automate backups") == "agentic"
    assert infer_route("schedule backups daily") == "agentic"
    # The shared creation verbs still cannot hijack the
    # other modules' own requests, and a lone bot or
    # backup stays a general request.
    assert infer_route("build a website for our cafe") == "website-builder"
    assert infer_route("make a song about rain") == "music"
    assert infer_route("write a shell script to backup files") == "coder"
    assert infer_route("what is a bot") == "chat"
    assert infer_route("bot nahi chahiye") == "support"


def test_website_builder_page_and_store_requests_route_to_website_builder():
    # Regression: generate/develop/set were not
    # website-builder intent signals and page/store
    # were not its nouns, so "generate a website" tied
    # with the shared generation verbs and "make a
    # page" scored the verb alone; both fell through
    # to chat, losing the website-builder module's own
    # brief parsing.
    assert infer_route("generate a website for a clinic") == "website-builder"
    assert infer_route("develop a website for a clinic") == "website-builder"
    assert infer_route("set up a website for my business") == "website-builder"
    assert infer_route("make a page for my shop") == "website-builder"
    assert infer_route("create an online store") == "website-builder"
    assert infer_route("design a portfolio page") == "website-builder"
    assert infer_route("build a checkout page") == "website-builder"
    # A lone page or store still cannot hijack a
    # general request, and the shared verbs keep
    # their own modules.
    assert infer_route("write a page about history") == "chat"
    assert infer_route("what is a website") == "chat"
    assert infer_route("generate a logo for the bakery") == "image"
    assert infer_route("set up a workflow for approvals") == "agentic"


def test_demo_probe_requests_route_to_their_modules():
    # Regression (4 Dec 2026 cycle, 13:16 run): a demo
    # probe found these everyday requests falling
    # through to chat — a bare CVE mention scored the
    # noun alone, reviewing a firewall rule tied with
    # coder's review verb, a stack trace named no code
    # object, a shipment named no support noun, an
    # automated report named no agentic object, and a
    # blog named no website-builder object.
    assert infer_route("what does this cve mean for us") == "cyber"
    assert infer_route("review this firewall rule") == "cyber"
    assert infer_route("audit this server config") == "cyber"
    assert infer_route("explain this stack trace") == "coder"
    assert infer_route("track my shipment") == "support"
    assert infer_route("trace my package") == "support"
    assert infer_route("automate my weekly report") == "agentic"
    assert infer_route("build a blog for my recipes") == "website-builder"
    assert infer_route("make a portfolio") == "website-builder"
    # The shared verbs and lone nouns still cannot
    # hijack general requests, and coder work around
    # CVEs stays coder.
    assert infer_route("review this function") == "coder"
    assert infer_route("write a python function that parses cve ids") == "coder"
    assert infer_route("write a report about history") == "chat"
    assert infer_route("what is a blog") == "chat"
    assert infer_route("explain photosynthesis") == "chat"


def test_probe_exception_delivery_crash_and_recurring_task_route():
    # Regression (4 Dec 2026 cycle, 23:01 run): a
    # demo probe found these everyday requests
    # falling through to chat — a named exception
    # was no code object, the order that never
    # arrived and the crashing app named no support
    # state, and a recurring task named no agentic
    # object or recurrence.
    assert infer_route("fix this null pointer exception") == "coder"
    assert infer_route("my order never arrived") == "support"
    assert infer_route("the app keeps crashing on login") == "support"
    assert infer_route("run this task every morning") == "agentic"
    # The lone nouns and the shared verbs still
    # cannot hijack general requests, and a code
    # object still outscores the crash state.
    assert infer_route("fix this crash in my code") == "coder"
    assert infer_route("what is an exception") == "chat"
    assert infer_route("what is a task") == "chat"


def test_probe_error_botnet_and_support_states_route():
    # Regression (5 Dec 2026 cycle, 00:01 run): a
    # demo probe found these everyday requests
    # falling through to chat — a plain error was
    # no code object, a botnet and a worm named
    # no cyber object, and a declined payment, a
    # forgotten password and a failing coupon
    # named no support signal. The same probe
    # found a word listed as both verb and noun
    # scoring two points alone, so the single
    # word "code" hijacked the coupon request
    # to coder.
    assert infer_route("debug this error") == "coder"
    assert infer_route("fix this error") == "coder"
    assert infer_route("what is a botnet") == "cyber"
    assert infer_route("explain what a worm is") == "cyber"
    assert infer_route("my payment was declined") == "support"
    assert infer_route("i forgot my password") == "support"
    assert infer_route("my coupon code is not working") == "support"
    # A lone overlapping word still scores one
    # point, and the lone nouns and shared verbs
    # still cannot hijack general requests.
    assert infer_route("code") == "chat"
    assert infer_route("sketch") == "chat"
    assert infer_route("what is an error") == "chat"
    assert infer_route("what is a worm") == "chat"
    assert infer_route("what is a coupon") == "chat"
    assert infer_route("i forgot my keys") == "chat"
    assert infer_route("write code to sort a list") == "coder"
    assert infer_route("sketch a portrait") == "image"


def test_probe_concurrency_spam_and_support_states_route():
    # Regression (5 Dec 2026 cycle, 01:01 run): a
    # demo probe found these everyday requests
    # falling through to chat — deadlock and
    # thread named no code object, spam calls,
    # credential stuffing and a honeypot named no
    # cyber object, and a locked account, a
    # duplicate charge and a parcel stuck in
    # transit named no support signal.
    assert infer_route("explain what a deadlock is") == "coder"
    assert infer_route("explain what a thread is") == "coder"
    assert infer_route("how do i stop spam calls") == "cyber"
    assert infer_route("what is credential stuffing") == "cyber"
    assert infer_route("what is a honeypot") == "cyber"
    assert infer_route("my account is locked") == "support"
    assert infer_route("i was charged twice") == "support"
    assert infer_route("my parcel is stuck in transit") == "support"
    # The lone nouns still cannot hijack general
    # requests, and the neighbouring cyber
    # account requests keep their cyber lead.
    assert infer_route("what is a thread") == "chat"
    assert infer_route("what is spam") == "chat"
    assert infer_route("what is a parcel") == "chat"
    assert infer_route("my account was hacked") == "cyber"
    assert infer_route("secure my email account") == "cyber"


def test_probe_cancelled_subscription_and_reminder_route():
    # Regression (5 Dec 2026 cycle, 02:01 run): a
    # demo probe found a cancelled subscription
    # scoring the subscription noun alone (the
    # cancelled spelling stems away from the
    # cancel verb) and a timed reminder scoring
    # the remind verb alone, both falling
    # through to chat.
    assert infer_route("my subscription was cancelled by mistake") == "support"
    assert infer_route("my subscription was canceled") == "support"
    assert infer_route("remind me every morning to exercise") == "agentic"
    assert infer_route("remind me tomorrow to call") == "agentic"
    # The lone state and verb still cannot hijack
    # general requests.
    assert infer_route("what does cancelled mean") == "chat"
    assert infer_route("remind me what a firewall is") == "cyber"


def test_probe_device_trouble_and_plain_plans_route():
    # Regression (5 Dec 2026 cycle, 03:46 run): a
    # demo probe found device trouble scoring no
    # support point, disconnecting wifi scoring
    # the cyber noun alone, and a plain birthday
    # party scoring the plan verb alone, all
    # falling through to chat; drafting an email
    # to a manager escalated on the bare word
    # "manager".
    assert infer_route("my laptop screen is flickering") == "support"
    assert infer_route("my printer is not printing") == "support"
    assert infer_route("my wifi keeps disconnecting") == "support"
    assert infer_route("plan a birthday party for my daughter") == "agentic"
    assert infer_route("make a workout plan for me") == "agentic"
    assert infer_route("draft an email to my manager") == "chat"
    # The lone nouns still cannot hijack general
    # requests, and securing the wifi keeps its
    # cyber lead.
    assert infer_route("what is a printer") == "chat"
    assert infer_route("write a birthday wish for my friend") == "chat"
    assert infer_route("secure my wifi") == "cyber"
    assert infer_route("i need to talk to a manager") == "support"


def test_probe_home_trouble_and_plain_travel_plans_route():
    # Regression (5 Dec 2026 cycle, 04:46 run): a
    # demo probe found a leaking washing machine
    # and a slow internet connection scoring no
    # support point, and plain trip and wedding
    # plans scoring the plan verb alone, all
    # falling through to chat.
    assert infer_route("my washing machine is leaking") == "support"
    assert infer_route("my internet is very slow") == "support"
    assert infer_route("plan a trip to the mountains") == "agentic"
    assert infer_route("plan a wedding for my sister") == "agentic"
    # The lone nouns still cannot hijack general
    # requests.
    assert infer_route("what is a washing machine") == "chat"
    assert infer_route("what is the internet") == "chat"
    assert infer_route("write a wedding wish for my friend") == "chat"


def test_probe_jamming_app_and_gathering_plans_route():
    # Regression (5 Dec 2026 cycle, 05:46 run): a
    # demo probe found a jamming printer scoring
    # the printer alone, a crashing app scoring
    # the crash alone, and plain fundraiser and
    # reunion asks scoring no agentic point, all
    # falling through to chat.
    assert infer_route("my printer keeps jamming") == "support"
    assert infer_route("the app crashes when i open it") == "support"
    assert infer_route("organise a charity fundraiser dinner") == "agentic"
    assert infer_route("arrange a school reunion") == "agentic"
    # The lone nouns still cannot hijack general
    # requests.
    assert infer_route("what is a fundraiser") == "chat"
    assert infer_route("what is a reunion") == "chat"
    assert infer_route("what is an app") == "chat"


def test_probe_password_strength_and_invoice_copy_route():
    # Regression (5 Dec 2026 cycle, 07:31 run): a
    # demo probe found a stronger-password ask
    # scoring the support password noun alone and
    # an invoice-copy ask scoring the invoice noun
    # alone, both falling through to chat.
    assert infer_route("how can i make my password stronger") == "cyber"
    assert infer_route("how do i make a strong password") == "cyber"
    assert infer_route("i need a copy of my invoice") == "support"
    assert infer_route("send me the invoice") == "support"
    # The lone nouns still cannot hijack general
    # requests, account recovery stays support, and
    # a clear coder lead still wins.
    assert infer_route("what is a password") == "chat"
    assert infer_route("what is an invoice") == "chat"
    assert infer_route("how do i reset my password") == "support"
    assert infer_route("write code to generate an invoice") == "coder"
    # Regression (7 Dec 2026 cycle, 10:07 run): a
    # demo probe found "what is a strong password in
    # simple words" falling through to chat and being
    # answered as a VPN explainer, so the strong-plus-
    # password concept routes cyber decisively, while
    # a reset to a strong password stays support.
    assert infer_route("what is a strong password in simple words") == "cyber"
    assert infer_route("strong password in simple words") == "cyber"
    assert infer_route("explain a strong password in simple words") == "cyber"
    assert infer_route("how do i reset my password to a strong one") == "support"


def test_probe_grocery_plan_and_internet_dropping_route():
    # Regression (5 Dec 2026 cycle, 09:31 run): a
    # demo probe found a weekly grocery plan
    # scoring no agentic point and a dropping
    # internet connection scoring no support
    # point, both falling through to chat.
    assert infer_route("plan my weekly grocery shopping") == "agentic"
    assert infer_route("make a grocery list for the week") == "agentic"
    assert infer_route("my internet connection keeps dropping") == "support"
    assert infer_route("the internet keeps disconnecting") == "support"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is grocery shopping") == "chat"
    assert infer_route("what is the internet") == "chat"
    assert infer_route("write code for a grocery list app") == "coder"


def test_probe_battery_drain_and_study_timetable_route():
    # Regression (5 Dec 2026 cycle, 10:16 run): a
    # demo probe found a fast-draining battery
    # scoring no support point and a study
    # timetable scoring no agentic point, both
    # falling through to chat.
    assert infer_route("my laptop battery drains very fast") == "support"
    assert infer_route("my phone battery drains quickly") == "support"
    assert infer_route("plan a study timetable for my exams") == "agentic"
    assert infer_route("make a study timetable") == "agentic"
    # The lone nouns still cannot hijack general
    # requests, a battery named with malware
    # stays cyber work, and a clear coder lead
    # still wins.
    assert infer_route("what is a battery") == "chat"
    assert infer_route("what is a timetable") == "chat"
    assert infer_route("how to detect malware on my phone") == "cyber"
    assert infer_route("write code to monitor battery drain") == "coder"
    assert infer_route("write code for a study timetable app") == "coder"


def test_probe_oven_battery_drop_and_reading_habit_route():
    # Regression (5 Dec 2026 cycle, 19:16 run): a
    # demo probe found an oven door fault and a
    # sudden battery drop scoring no support
    # point, and a daily reading habit scoring
    # no agentic point, all falling through to
    # chat.
    assert infer_route("my oven door will not close properly") == "support"
    assert infer_route("my oven door does not close") == "support"
    assert infer_route("my phone battery percentage drops suddenly") == "support"
    assert infer_route("plan a daily reading habit") == "agentic"
    assert infer_route("plan my daily reading habit") == "agentic"
    assert infer_route("plan a daily reading routine") == "agentic"
    assert infer_route("plan my daily reading routine") == "agentic"
    # The lone nouns still cannot hijack general
    # requests, a battery named with malware
    # stays cyber work, and a clear coder lead
    # still wins.
    assert infer_route("what is an oven") == "chat"
    assert infer_route("what is reading") == "chat"
    assert infer_route("how to detect malware on my phone") == "cyber"
    assert infer_route("write code to monitor battery drops") == "coder"
    assert infer_route("write code for a reading habit app") == "coder"


def test_probe_headphones_budget_and_wedding_website_route():
    # Regression (5 Dec 2026 cycle, 12:16 run): a
    # demo probe found stopped headphones scoring
    # no support point, a monthly budget scoring
    # the plan verb alone, and a wedding planner
    # website brief routed to the agent on the
    # planner stem.
    assert infer_route("my headphones stopped working") == "support"
    assert infer_route("my headphones are not working") == "support"
    assert infer_route("the screen of my phone is cracked") == "support"
    assert infer_route("plan a monthly budget for my family") == "agentic"
    assert infer_route("build a website for a wedding planner") == "website-builder"
    # The lone nouns still cannot hijack general
    # requests, planning the wedding itself stays
    # agentic, and a clear coder lead still wins.
    assert infer_route("what are headphones") == "chat"
    assert infer_route("what is a monthly budget") == "chat"
    assert infer_route("what is a wedding planner") == "chat"
    assert infer_route("plan a wedding for my sister") == "agentic"
    assert infer_route("write code for a wedding planner app") == "coder"
    assert infer_route("write code to test headphones") == "coder"

def test_probe_appliance_and_device_faults_route():
    # Regression (5 Dec 2026 cycle, 13:16 run): a
    # demo probe found appliance cooling and
    # noise faults plus remote, battery and fan
    # faults scoring no support pair and falling
    # through to chat.
    assert infer_route("the fridge is not cooling properly") == "support"
    assert infer_route("the ac is blowing warm air") == "support"
    assert infer_route("my washing machine makes a loud noise") == "support"
    assert infer_route("the tv remote stopped working") == "support"
    assert infer_route("my phone battery swells when charging") == "support"
    assert infer_route("my laptop fan is very loud") == "support"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is a fridge") == "chat"
    assert infer_route("what is a remote") == "chat"
    assert infer_route("what is a fan") == "chat"
    assert infer_route("write code to monitor fridge temperature") == "coder"
    assert infer_route("write code to control a tv remote") == "coder"


def test_probe_screen_flicker_and_washing_door_route():
    # Regression (5 Dec 2026 cycle, 14:16 run): a
    # demo probe found a phone screen flickering
    # in the camera and a washing machine door
    # that will not unlock scoring no support
    # pair and falling through to chat.
    assert infer_route("my phone screen flickers when i open the camera") == "support"
    assert infer_route("the washing machine door will not unlock after the cycle") == "support"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is a phone screen") == "chat"
    assert infer_route("what is a washing machine") == "chat"
    assert infer_route("write code to detect screen flicker") == "coder"
    assert infer_route("write code for a washing machine timer") == "coder"


def test_probe_dishwasher_microwave_tap_and_savings_route():
    # Regression (5 Dec 2026 cycle, 15:16 run): a
    # demo probe found a leaking dishwasher, a
    # sparking microwave and a dripping tap
    # scoring no support pair, and a monthly
    # savings plan scoring no agentic pair, all
    # falling through to chat.
    assert infer_route("the dishwasher is leaking water") == "support"
    assert infer_route("my microwave sparks when it runs") == "support"
    assert infer_route("the tap in my kitchen keeps dripping") == "support"
    assert infer_route("plan a monthly savings plan") == "agentic"
    assert infer_route("make a monthly savings plan") == "agentic"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is a dishwasher") == "chat"
    assert infer_route("what is a microwave") == "chat"
    assert infer_route("what is a tap") == "chat"
    assert infer_route("what are savings") == "chat"
    assert infer_route("write code to detect a leaking dishwasher") == "coder"
    assert infer_route("write code for a savings plan app") == "coder"


def test_probe_printer_oven_camera_heater_and_brute_force_route():
    # Regression (5 Dec 2026 cycle, 16:16 run): a
    # demo probe found an offline printer, an
    # oven that is not heating, a laptop camera
    # that is not working and a leaking water
    # heater scoring no support pair, and a
    # brute force attack scoring no cyber pair,
    # all falling through to chat.
    assert infer_route("my printer is offline") == "support"
    # Regression (6 Dec 2026 cycle, 08:16 run): a
    # printer printing blank pages scored no
    # support pair and fell through to chat.
    assert infer_route("my printer prints blank pages") == "support"
    assert infer_route("the oven is not heating") == "support"
    assert infer_route("my laptop camera is not working") == "support"
    assert infer_route("the water heater is leaking") == "support"
    assert infer_route("what is a brute force attack") == "cyber"
    assert infer_route("how to prevent brute force attacks") == "cyber"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is a printer") == "chat"
    assert infer_route("what is an oven") == "chat"
    assert infer_route("what is a camera") == "chat"
    assert infer_route("what is a water heater") == "chat"
    assert infer_route("what is force") == "chat"
    assert infer_route("write code for a printer app") == "coder"
    assert infer_route("write a python function for brute force search") == "coder"


def test_probe_router_keyboard_and_speaker_route():
    # Regression (5 Dec 2026 cycle, 18:16 run): a
    # demo probe found a router that keeps
    # restarting routing to cyber on the wifi and
    # router nouns, and keyboard keys and a phone
    # speaker that are not working scoring no
    # support pair and falling through to chat.
    assert infer_route("my wifi router keeps restarting") == "support"
    assert infer_route("the keyboard keys are not working") == "support"
    assert infer_route("my phone speaker is not working") == "support"
    # Securing the router still stays cyber, and
    # the lone nouns still cannot hijack general
    # requests or a clear coder lead.
    assert infer_route("secure my wifi router") == "cyber"
    assert infer_route("what is a router") == "chat"
    assert infer_route("what is a keyboard") == "chat"
    assert infer_route("what is a speaker") == "chat"
    assert infer_route("write code to restart a router") == "coder"
    assert infer_route("write code for a keyboard app") == "coder"


def test_probe_charger_and_exercise_routine_route():
    # Regression (5 Dec 2026 cycle, 20:16 run): a
    # demo probe found a charger that is not
    # charging scoring no support pair and a
    # daily exercise routine scoring no agentic
    # pair, both falling through to chat.
    assert infer_route("my phone charger is not charging") == "support"
    assert infer_route("plan a daily exercise routine") == "agentic"
    # The lone nouns still cannot hijack general
    # requests or a clear coder lead.
    assert infer_route("what is a charger") == "chat"
    assert infer_route("what is exercise") == "chat"
    assert infer_route("write code for a charger app") == "coder"


def test_probe_device_faults_and_routines_route():
    # Regression (5 Dec 2026 cycle, 22:16 run): a
    # demo probe found mouse, monitor, touchpad,
    # washing-spin, fridge-seal, ceiling-fan,
    # microphone and tv picture faults scoring no
    # support pair, and meal prep, water drinking,
    # stretching, language practice, cleaning, bill
    # payment and home maintenance plans scoring no
    # agentic pair, all falling through to chat.
    assert infer_route("my computer mouse is not working") == "support"
    assert infer_route("the monitor shows no signal") == "support"
    assert infer_route("my laptop touchpad stopped working") == "support"
    assert infer_route("the washing machine is not spinning") == "support"
    assert infer_route("my fridge door is not sealing properly") == "support"
    assert infer_route("the ceiling fan wobbles when it runs") == "support"
    assert infer_route("my phone microphone is not working") == "support"
    assert infer_route("the tv has sound but no picture") == "support"
    assert infer_route("plan a weekly meal prep routine") == "agentic"
    assert infer_route("plan a daily water drinking habit") == "agentic"
    assert infer_route("make a daily stretching routine") == "agentic"
    assert infer_route("plan a weekly language practice routine") == "agentic"
    assert infer_route("create a weekly cleaning schedule for my home") == "agentic"
    assert infer_route("make a monthly bill payment schedule") == "agentic"
    assert infer_route("plan a monthly grocery budget") == "agentic"
    assert infer_route("schedule a monthly home maintenance checklist") == "agentic"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is a mouse") == "chat"
    assert infer_route("what is a monitor") == "chat"
    assert infer_route("what is a touchpad") == "chat"
    assert infer_route("what is a microphone") == "chat"
    assert infer_route("what is a routine") == "chat"
    assert infer_route("what is a bill") == "chat"
    assert infer_route("write code for a mouse app") == "coder"
    assert infer_route("write code for a cleaning schedule app") == "coder"


def test_probe_attack_concepts_route():
    # Regression (5 Dec 2026 cycle, 22:16 run): a
    # demo probe found denial-of-service, session
    # hijacking, cross-site scripting,
    # man-in-the-middle and sql injection asks
    # scoring no cyber pair and falling through to
    # chat.
    assert infer_route("what is a denial of service attack") == "cyber"
    assert infer_route("how to prevent session hijacking") == "cyber"
    assert infer_route("what is cross site scripting") == "cyber"
    assert infer_route("what is a man in the middle attack") == "cyber"
    assert infer_route("what is sql injection") == "cyber"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is a service") == "chat"
    assert infer_route("what is a session") == "chat"
    assert infer_route("write code to prevent sql injection") == "coder"


def test_probe_identity_theft_and_debit_card_route():
    # Regression (6 Dec 2026 cycle, 02:06 run): a
    # demo probe found identity-theft protection
    # scoring the protect verb alone and a declined
    # debit card scoring the declined state alone,
    # both falling through to chat.
    assert infer_route("how to protect against identity theft") == "cyber"
    assert infer_route("my debit card was declined") == "support"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is identity") == "chat"
    assert infer_route("what is theft") == "chat"
    assert infer_route("what is a card") == "chat"
    assert infer_route("write code to protect against identity theft") == "coder"
    assert infer_route("write code for a debit card app") == "coder"


def test_probe_hacked_email_robocalls_duplicates_and_trial_route():
    # Regression (6 Dec 2026 cycle, 05:01 run): a
    # demo probe found a hacked email tying cyber
    # with support, robocalls scoring no cyber
    # point, list duplicates scoring no coder pair
    # and a free-trial charge scoring the charged
    # state alone, all falling through to chat.
    assert infer_route("what should i do if my email was hacked") == "cyber"
    assert infer_route("how to stop robocalls") == "cyber"
    assert infer_route("how to remove duplicates from a list") == "coder"
    assert infer_route("i was charged for a free trial") == "support"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is email") == "chat"
    assert infer_route("what is a trial") == "chat"
    assert infer_route("what is a list") == "chat"
    assert infer_route("write code to secure a hacked email") == "coder"
    assert infer_route("write code for a free trial page") == "coder"


def test_probe_read_file_in_python_routes_to_coder():
    # Regression (6 Dec 2026 cycle, 06:16 run): a
    # demo probe found reading a file in python
    # scoring no coder pair and falling through
    # to chat; the python-and-file pair names
    # the code operation itself.
    assert infer_route("how to read a file in python") == "coder"
    # A lone file noun still cannot hijack a
    # general request.
    assert infer_route("what is a file") == "chat"


def test_probe_headphones_charging_and_phone_lost_route():
    # Regression (6 Dec 2026 cycle, 07:16 run): a
    # demo probe found headphones that will not
    # charge scoring the charging state alone
    # and a lost phone scoring the phone noun
    # alone, both falling through to chat.
    assert infer_route("my headphones are not charging") == "support"
    assert infer_route("what should i do if my phone is lost") == "cyber"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what are headphones") == "chat"
    assert infer_route("what is a phone") == "chat"
    assert infer_route("write code for a phone app") == "coder"


def test_probe_app_logout_and_weekly_chores_route():
    # Regression (6 Dec 2026 cycle, 10:16 run): a
    # demo probe found an app that keeps logging
    # the user out scoring the app noun alone and
    # weekly chores scoring no agentic pair, both
    # falling through to chat.
    assert infer_route("the app keeps logging me out") == "support"
    assert infer_route("organize my weekly chores") == "agentic"
    # The lone nouns still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is an app") == "chat"
    assert infer_route("what are chores") == "chat"
    assert infer_route("write code for a chores app") == "coder"


def test_probe_leaked_password_word_count_and_login_route():
    # Regression (6 Dec 2026 cycle, 12:16 run): a
    # demo probe found a leaked password, a Python
    # word-count ask and a cannot-login account ask
    # falling through to chat although their
    # specialist classes already answered them.
    assert infer_route("my password was leaked") == "cyber"
    assert infer_route("how to count words in a sentence in python") == "coder"
    assert infer_route("i cannot login to my account") == "support"
    # The lone nouns still cannot hijack general
    # requests, and clear coder leads still win.
    assert infer_route("what is a password") == "chat"
    assert infer_route("what is a sentence") == "chat"
    assert infer_route("what is an account") == "chat"
    assert infer_route("write code to check a leaked password") == "coder"
    assert infer_route("write code for a login page") == "coder"


def test_probe_earbuds_smartwatch_qr_and_home_camera_route():
    # Regression (6 Dec 2026 cycle, 22:16 run): a
    # demo probe found one-ear earbuds, a dying
    # smartwatch battery, a QR-code safety ask
    # and a home-camera protection ask falling
    # through to chat.
    assert infer_route("my earbuds only play sound in one ear") == "support"
    assert infer_route("my smartwatch battery dies in a few hours") == "support"
    assert infer_route("how can i tell if a qr code is safe") == "cyber"
    assert infer_route("how to protect my home camera from hackers") == "cyber"
    # The lone nouns still cannot hijack general
    # requests, a camera fault stays support
    # work, and clear coder leads still win.
    assert infer_route("what are earbuds") == "chat"
    assert infer_route("what is a smartwatch") == "chat"
    assert infer_route("what is a code") == "chat"
    assert infer_route("what is a camera") == "chat"
    assert infer_route("my home camera is not working") == "support"
    assert infer_route("write code for an earbuds app") == "coder"
    assert infer_route("write code to scan a qr code") == "coder"
    assert infer_route("write code for a home camera app") == "coder"


def test_device_fault_pairs_route_to_support():
    # Regression (6 Dec 2026 cycle, 23:16 run): a
    # heating phone in Roman Hindi, an AC leaking
    # water, and a TV with no sound scored no
    # support point and fell through to chat.
    assert infer_route("mera phone garam ho raha hai") == "support"
    assert infer_route("my ac is leaking water") == "support"
    assert infer_route("my tv has no sound") == "support"
    # Regression (7 Dec 2026 cycle, 05:16 run): an
    # overheating laptop scored the laptop alone
    # and fell through to chat.
    assert infer_route("my laptop is overheating") == "support"
    assert infer_route("my laptop gets very hot") == "support"


def test_probe_social_engineering_routes_to_cyber():
    # Regression (7 Dec 2026 cycle, 00:14 run): a
    # demo probe found the social engineering ask
    # scoring no cyber pair and falling through
    # to chat although the shield class already
    # answered it.
    assert infer_route("what is social engineering") == "cyber"
    # The lone words still cannot hijack general
    # requests, and a clear coder lead still wins.
    assert infer_route("what is social media") == "chat"
    assert infer_route("what is engineering") == "chat"
    assert infer_route("write code to detect social engineering") == "coder"


def test_probe_drawing_learning_plan_routes_to_agentic():
    # Regression (7 Dec 2026 cycle, 03:16 run): a
    # demo probe found a plan to learn drawing
    # scoring the image make and drawing pair
    # and routing to image although the agent
    # class already answered it.
    assert infer_route("make a plan to learn drawing") == "agentic"
    # Making a drawing still stays image work,
    # and a clear coder lead still wins.
    assert infer_route("make a drawing of a cat") == "image"
    assert infer_route("write code for a drawing plan app") == "coder"


class EchoForOmniProvider:
    """Echoes for Gravion Omni, answers for any specialist: pins the
    all-in-one fallback without depending on trained weights."""

    name = "echo-for-omni"

    def __init__(self):
        self.calls = []

    def complete(self, messages, model=None):
        self.calls.append((list(messages), model))
        if model == "gravion-omni":
            return f"[gravion-core] You said: {messages[-1]['content']}"
        return "specialist reply"


def test_all_in_one_retries_routed_echo_with_the_specialist():
    """Specialist fallback (8 Dec 2026 cycle, 04:46 run): when the
    serving model echoes a routed request, the all-in-one module
    retries it with the specialist serving that module, instead of
    surfacing the echo."""
    provider = EchoForOmniProvider()
    module = default_registry().instantiate("all-in-one")
    out = module.run(_ctx(provider), "coder: explain: what a decorator is")
    assert out == "specialist reply"
    assert provider.calls[0][1] == "gravion-omni"
    assert provider.calls[1][1] == "gravion-code"


def test_all_in_one_falls_back_to_specialist_when_omni_echoes():
    """End to end for the tight-budget probe miss: the saving ask
    echoed through Omni while the chat specialist answered it, so
    the all-in-one path now answers it instead of echoing."""
    module = default_registry().instantiate("all-in-one")
    out = module.run(
        _ctx(GravionCoreProvider()), "how do i save money on a tight budget"
    )
    assert "Track every expense" in out
    assert "You said" not in out


def test_all_in_one_keeps_echo_when_specialist_echoes_too():
    """When the specialist echoes as well, the original echo is
    returned unchanged: out-of-scope asks keep their old behaviour."""
    module = default_registry().instantiate("all-in-one")
    out = module.run(_ctx(GravionCoreProvider()), "zxqv blorp fnord")
    assert out == "[gravion-core] You said: zxqv blorp fnord"


class EchoForOmniAndCoreProvider:
    """Echoes for Gravion Omni and Gravion Core, answers for any
    later specialist: pins that the all-in-one retry tries every
    serving model in turn instead of stopping at the first echo."""

    name = "echo-for-omni-and-core"

    def __init__(self):
        self.calls = []

    def complete(self, messages, model=None):
        self.calls.append((list(messages), model))
        if model in {"gravion-omni", "gravion-core"}:
            return f"[gravion-core] You said: {messages[-1]['content']}"
        return "specialist reply"


def test_all_in_one_retries_past_an_echoing_serving_model():
    """Regression (8 Dec 2026 cycle, 06:31 run): the tight-budget
    ask echoed through Omni, the retry tried Gravion Core first
    (registry order for chat) and stopped there, so the chat
    specialist that held the answer was never tried. The retry
    now walks every serving model until one answers."""
    provider = EchoForOmniAndCoreProvider()
    module = default_registry().instantiate("all-in-one")
    out = module.run(_ctx(provider), "how do i save money on a tight budget")
    assert out == "specialist reply"
    assert [model for _, model in provider.calls] == [
        "gravion-omni",
        "gravion-core",
        "gravion-chat",
    ]


def test_music_generate_track_and_ringtone_routing():
    # Regression: generating a song scored the noun alone,
    # and a track or ringtone named no music object, so
    # each request fell through to chat.
    assert infer_route("generate a song about summer") == "music"
    assert infer_route("compose a calm piano track") == "music"
    assert infer_route("produce a lofi track") == "music"
    assert infer_route("create a ringtone") == "music"
    assert infer_route("make a track list for the album") == "music"
    # The shared generate verb still loses to the media
    # and coder nouns, order tracking stays support, and
    # a negated music verb stays chat.
    assert infer_route("generate a video of a sunrise") == "video"
    assert infer_route("generate an image of a cat") == "image"
    assert infer_route("generate code for a login form") == "coder"
    assert infer_route("track my order") == "support"
    assert infer_route("do not generate a song") == "chat"
    assert infer_route("never compose a track") == "chat"


def test_music_play_podcast_intro_drum_loop_and_score_routing():
    # Regression: playing named no music verb ("play some
    # jazz music" fell through to chat), a podcast intro
    # scored the verb alone, a drum loop tied the coder
    # loop noun, and a background score for a film lost
    # to the video film noun.
    assert infer_route("play some jazz music") == "music"
    assert infer_route("play a song") == "music"
    assert infer_route("create a podcast intro") == "music"
    assert infer_route("make a drum loop") == "music"
    assert infer_route("generate background score for a film") == "music"
    assert infer_route("compose a film score") == "music"
    # Adjacent routing is preserved: media and coder
    # objects keep their lead, order tracking stays
    # support, and negated music verbs stay chat.
    assert infer_route("create a podcast intro image") == "image"
    assert infer_route("generate background image for a film") == "video"
    assert infer_route("write code to play music") == "coder"
    assert infer_route("write a loop to print numbers") == "coder"
    assert infer_route("track my order") == "support"
    assert infer_route("do not play jazz music") == "chat"
    assert infer_route("never create a podcast intro") == "chat"
    assert infer_route("do not make a drum loop") == "chat"


def test_music_riff_lullaby_wedding_march_and_rap_routing():
    # Regression: a riff, a lullaby and a rap named no music
    # object ("make a guitar riff", "generate a lullaby",
    # "write a rap verse" scored the verb alone) and a
    # wedding march tied the agentic wedding noun, so each
    # fell through to chat.
    assert infer_route("make a guitar riff") == "music"
    assert infer_route("generate a lullaby") == "music"
    assert infer_route("compose a wedding march") == "music"
    assert infer_route("write a rap verse") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("make a guitar image") == "image"
    assert infer_route("generate a lullaby video") == "video"
    assert infer_route("create a poster for a rap verse") == "image"
    assert infer_route("make an image of a wedding march") == "image"
    assert infer_route("make a wedding march video") == "video"
    assert infer_route("write code for a rap verse generator") == "coder"
    assert infer_route("write code to generate a lullaby") == "coder"
    assert infer_route("help, my lullaby app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not make a guitar riff") == "chat"
    assert infer_route("never compose a wedding march") == "chat"
    assert infer_route("write a verse of poetry") == "chat"


def test_music_symphony_ballad_chorus_and_hymn_routing():
    # Regression: a symphony, a ballad, a chorus and a hymn
    # named no music object ("compose a symphony", "write a
    # ballad", "generate a chorus", "make a hymn" scored the
    # verb alone), so each fell through to chat.
    assert infer_route("compose a symphony") == "music"
    assert infer_route("write a ballad") == "music"
    assert infer_route("generate a chorus") == "music"
    assert infer_route("make a hymn") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate a symphony video") == "video"
    assert infer_route("create a ballad image") == "image"
    assert infer_route("generate a chorus poster") == "image"
    assert infer_route("make a hymn video") == "video"
    assert infer_route("write code for a symphony generator") == "coder"
    assert infer_route("write code to generate a hymn") == "coder"
    assert infer_route("help, my hymn app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a symphony") == "chat"
    assert infer_route("never write a ballad") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_anthem_sonata_concerto_and_nocturne_routing():
    # Regression: an anthem, a sonata, a concerto and a
    # nocturne named no music object ("compose an anthem",
    # "write a sonata", "generate a concerto", "make a
    # nocturne" scored the verb alone), so each fell
    # through to chat.
    assert infer_route("compose an anthem") == "music"
    assert infer_route("write a sonata") == "music"
    assert infer_route("generate a concerto") == "music"
    assert infer_route("make a nocturne") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate an anthem video") == "video"
    assert infer_route("create a sonata image") == "image"
    assert infer_route("generate a concerto poster") == "image"
    assert infer_route("make a nocturne video") == "video"
    assert infer_route("write code for an anthem generator") == "coder"
    assert infer_route("write code to generate a nocturne") == "coder"
    assert infer_route("help, my anthem app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose an anthem") == "chat"
    assert infer_route("never write a sonata") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_opera_fugue_prelude_and_etude_routing():
    # Regression: an opera, a fugue, a prelude and an etude
    # named no music object ("compose an opera", "write a
    # fugue", "generate a prelude", "make an etude" scored
    # the verb alone), so each fell through to chat.
    assert infer_route("compose an opera") == "music"
    assert infer_route("write a fugue") == "music"
    assert infer_route("generate a prelude") == "music"
    assert infer_route("make an etude") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate an opera video") == "video"
    assert infer_route("create a fugue image") == "image"
    assert infer_route("generate a prelude poster") == "image"
    assert infer_route("make an etude video") == "video"
    assert infer_route("write code for an opera generator") == "coder"
    assert infer_route("write code to generate a prelude") == "coder"
    assert infer_route("help, my opera app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose an opera") == "chat"
    assert infer_route("never write a fugue") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_waltz_requiem_serenade_madrigal_cantata_and_accented_etude_routing():
    # Regression: a waltz, a requiem, a serenade, a madrigal
    # and a cantata named no music object ("compose a
    # waltz", "write a requiem", "generate a serenade",
    # "make a madrigal", "compose a cantata" scored the
    # verb alone), and the accented "make an étude"
    # tokenised as "tude", so each fell through to chat.
    assert infer_route("compose a waltz") == "music"
    assert infer_route("write a requiem") == "music"
    assert infer_route("generate a serenade") == "music"
    assert infer_route("make a madrigal") == "music"
    assert infer_route("compose a cantata") == "music"
    assert infer_route("make an étude") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate a waltz video") == "video"
    assert infer_route("create a requiem image") == "image"
    assert infer_route("generate a serenade poster") == "image"
    assert infer_route("make a madrigal video") == "video"
    assert infer_route("create a cantata image") == "image"
    assert infer_route("make an étude video") == "video"
    assert infer_route("write code for a waltz generator") == "coder"
    assert infer_route("write code to generate a cantata") == "coder"
    assert infer_route("help, my waltz app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a waltz") == "chat"
    assert infer_route("never write a requiem") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_mazurka_polonaise_barcarolle_tarantella_pavane_gavotte_routing():
    # Regression: a mazurka, a polonaise, a barcarolle, a
    # tarantella, a pavane and a gavotte named no music
    # object ("compose a mazurka", "write a polonaise",
    # "generate a barcarolle", "make a tarantella",
    # "compose a pavane", "write a gavotte" scored the
    # verb alone), so each fell through to chat.
    assert infer_route("compose a mazurka") == "music"
    assert infer_route("write a polonaise") == "music"
    assert infer_route("generate a barcarolle") == "music"
    assert infer_route("make a tarantella") == "music"
    assert infer_route("compose a pavane") == "music"
    assert infer_route("write a gavotte") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate a mazurka video") == "video"
    assert infer_route("create a polonaise image") == "image"
    assert infer_route("generate a barcarolle poster") == "image"
    assert infer_route("make a tarantella video") == "video"
    assert infer_route("create a pavane image") == "image"
    assert infer_route("make a gavotte video") == "video"
    assert infer_route("write code for a mazurka generator") == "coder"
    assert infer_route("write code to generate a gavotte") == "coder"
    assert infer_route("help, my mazurka app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a mazurka") == "chat"
    assert infer_route("never write a polonaise") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_bolero_sarabande_minuet_gigue_allemande_courante_routing():
    # Regression: a bolero, a sarabande, a minuet, a gigue,
    # an allemande and a courante named no music object
    # ("compose a bolero", "write a sarabande", "generate a
    # minuet", "make a gigue", "compose an allemande",
    # "write a courante" scored the verb alone), so each
    # fell through to chat.
    assert infer_route("compose a bolero") == "music"
    assert infer_route("write a sarabande") == "music"
    assert infer_route("generate a minuet") == "music"
    assert infer_route("make a gigue") == "music"
    assert infer_route("compose an allemande") == "music"
    assert infer_route("write a courante") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate a bolero video") == "video"
    assert infer_route("create a sarabande image") == "image"
    assert infer_route("generate a minuet poster") == "image"
    assert infer_route("make a gigue video") == "video"
    assert infer_route("create an allemande image") == "image"
    assert infer_route("make a courante video") == "video"
    assert infer_route("write code for a bolero generator") == "coder"
    assert infer_route("write code to generate a courante") == "coder"
    assert infer_route("help, my bolero app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a bolero") == "chat"
    assert infer_route("never write a sarabande") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_bourree_chaconne_passacaglia_rondo_scherzo_routing():
    # Regression: a bourree, a chaconne, a passacaglia, a
    # rondo, a scherzo, a toccata, a fantasia, a capriccio,
    # an impromptu, a ballade and a berceuse named no music
    # object ("compose a bourree", "write a chaconne",
    # "generate a passacaglia", "make a rondo", "compose a
    # scherzo", "write a toccata", "generate a fantasia",
    # "make a capriccio", "compose an impromptu", "write a
    # ballade", "generate a berceuse" scored the verb
    # alone), so each fell through to chat.
    assert infer_route("compose a bourree") == "music"
    assert infer_route("write a chaconne") == "music"
    assert infer_route("generate a passacaglia") == "music"
    assert infer_route("make a rondo") == "music"
    assert infer_route("compose a scherzo") == "music"
    assert infer_route("write a toccata") == "music"
    assert infer_route("generate a fantasia") == "music"
    assert infer_route("make a capriccio") == "music"
    assert infer_route("compose an impromptu") == "music"
    assert infer_route("write a ballade") == "music"
    assert infer_route("generate a berceuse") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate a bourree video") == "video"
    assert infer_route("create a chaconne image") == "image"
    assert infer_route("generate a passacaglia poster") == "image"
    assert infer_route("make a rondo video") == "video"
    assert infer_route("create a scherzo image") == "image"
    assert infer_route("make a toccata video") == "video"
    assert infer_route("create a fantasia image") == "image"
    assert infer_route("make a capriccio video") == "video"
    assert infer_route("create an impromptu image") == "image"
    assert infer_route("make a ballade video") == "video"
    assert infer_route("create a berceuse image") == "image"
    assert infer_route("write code for a bourree generator") == "coder"
    assert infer_route("write code to generate a berceuse") == "coder"
    assert infer_route("help, my ballade app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a bourree") == "chat"
    assert infer_route("never write a rondo") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_divertimento_notturno_romance_elegy_pastorale_routing():
    # Regression: a divertimento, a notturno, a romance, an
    # elegy, a pastorale, a sicilienne, a saltarello, a
    # fandango, a habanera and a czardas named no music object
    # ("compose a divertimento", "write a notturno",
    # "generate a romance", "make an elegy", "compose a
    # pastorale", "write a sicilienne", "generate a
    # saltarello", "make a fandango", "compose a habanera",
    # "write a czardas" scored the verb alone), so each fell
    # through to chat.
    assert infer_route("compose a divertimento") == "music"
    assert infer_route("write a notturno") == "music"
    assert infer_route("generate a romance") == "music"
    assert infer_route("make an elegy") == "music"
    assert infer_route("compose a pastorale") == "music"
    assert infer_route("write a sicilienne") == "music"
    assert infer_route("generate a saltarello") == "music"
    assert infer_route("make a fandango") == "music"
    assert infer_route("compose a habanera") == "music"
    assert infer_route("write a czardas") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate a divertimento video") == "video"
    assert infer_route("create a notturno image") == "image"
    assert infer_route("generate a romance poster") == "image"
    assert infer_route("make an elegy video") == "video"
    assert infer_route("create a pastorale image") == "image"
    assert infer_route("make a sicilienne video") == "video"
    assert infer_route("create a saltarello image") == "image"
    assert infer_route("make a fandango video") == "video"
    assert infer_route("create a habanera image") == "image"
    assert infer_route("make a czardas video") == "video"
    assert infer_route("write code for a divertimento generator") == "coder"
    assert infer_route("write code to generate a czardas") == "coder"
    assert infer_route("help, my romance app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a divertimento") == "chat"
    assert infer_route("never write a czardas") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_overture_suite_variation_polka_tango_routing():
    # Regression: an overture, a suite, a variation, a
    # polka, a tango, a foxtrot, a rumba, a samba and a
    # flamenco named no music object ("compose an
    # overture", "write a suite", "generate a variation",
    # "make a polka", "compose a tango", "write a foxtrot",
    # "generate a rumba", "make a samba", "compose a
    # flamenco" scored the verb alone), so each fell through
    # to chat.
    assert infer_route("compose an overture") == "music"
    assert infer_route("write a suite") == "music"
    assert infer_route("generate a variation") == "music"
    assert infer_route("make a polka") == "music"
    assert infer_route("compose a tango") == "music"
    assert infer_route("write a foxtrot") == "music"
    assert infer_route("generate a rumba") == "music"
    assert infer_route("make a samba") == "music"
    assert infer_route("compose a flamenco") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, a test or software suite
    # and a variation in code stay coder, support faults
    # stay support, and negated music verbs stay chat.
    assert infer_route("generate an overture video") == "video"
    assert infer_route("create a suite image") == "image"
    assert infer_route("create a variation image") == "image"
    assert infer_route("make a polka video") == "video"
    assert infer_route("create a tango image") == "image"
    assert infer_route("make a foxtrot video") == "video"
    assert infer_route("create a rumba image") == "image"
    assert infer_route("make a samba video") == "video"
    assert infer_route("create a flamenco image") == "image"
    assert infer_route("write code for an overture generator") == "coder"
    assert infer_route("write code to generate a tango") == "coder"
    assert infer_route("write a test suite") == "coder"
    assert infer_route("create a test suite") == "coder"
    assert infer_route("generate a suite of tests") == "coder"
    assert infer_route("fix the variation in my code") == "coder"
    assert infer_route("help, my suite app crashes") == "support"
    assert infer_route("help, my variation app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose an overture") == "chat"
    assert infer_route("never write a flamenco") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_quartet_quintet_trio_duo_solo_aria_routing():
    # Regression: a quartet, a quintet, a trio, a duo, a
    # solo, an aria, a psalm, a chant, a drone, a march, a
    # gallop, a quadrille, the lancers, a reel, a jig, a
    # hornpipe, a clog and a morris named no music object
    # ("compose a quartet", "write a quintet", "generate a
    # trio", "make a duo", "compose a solo", "write an
    # aria", "generate a psalm", "make a chant", "compose
    # a drone", "write a march", "generate a gallop",
    # "make a quadrille", "compose the lancers", "compose
    # a reel", "write a jig", "generate a hornpipe", "make
    # a clog", "compose a morris" scored the verb alone),
    # so each fell through to chat.
    assert infer_route("compose a quartet") == "music"
    assert infer_route("write a quintet") == "music"
    assert infer_route("generate a trio") == "music"
    assert infer_route("make a duo") == "music"
    assert infer_route("compose a solo") == "music"
    assert infer_route("write an aria") == "music"
    assert infer_route("generate a psalm") == "music"
    assert infer_route("make a chant") == "music"
    assert infer_route("compose a drone") == "music"
    assert infer_route("write a march") == "music"
    assert infer_route("generate a gallop") == "music"
    assert infer_route("make a quadrille") == "music"
    assert infer_route("compose the lancers") == "music"
    assert infer_route("compose a reel") == "music"
    assert infer_route("write a reel") == "music"
    assert infer_route("write a jig") == "music"
    assert infer_route("generate a hornpipe") == "music"
    assert infer_route("make a clog") == "music"
    assert infer_route("compose a morris") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, the shared generation
    # verbs keep the reel's video reading, support faults
    # stay support, and negated music verbs stay chat.
    assert infer_route("generate a quartet video") == "video"
    assert infer_route("create a psalm image") == "image"
    assert infer_route("compose a reel video") == "video"
    assert infer_route("generate a drone video") == "video"
    assert infer_route("create a drone image") == "image"
    assert infer_route("generate a reel") == "video"
    assert infer_route("make a reel") == "video"
    assert infer_route("create a reel") == "video"
    assert infer_route("write code to generate a jig") == "coder"
    assert infer_route("write code for a drone") == "coder"
    assert infer_route("write code for a reel") == "coder"
    assert infer_route("write a test suite") == "coder"
    assert infer_route("help, my quartet app crashes") == "support"
    assert infer_route("help, my drone app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a quartet") == "chat"
    assert infer_route("never write an aria") == "chat"
    assert infer_route("do not compose a reel") == "chat"
    # The ambiguous everyday readings stay unrouted: solo
    # travel, a fishing reel, a protest march, a drone
    # being built, a clogged drain and a morris written to
    # name no piece.
    assert infer_route("plan a solo trip") == "agentic"
    assert infer_route("solo travel tips") == "chat"
    assert infer_route("my fishing reel is broken") == "chat"
    assert infer_route("fix my fishing reel") == "chat"
    assert infer_route("join the protest march") == "chat"
    assert infer_route("make a protest march") == "chat"
    assert infer_route("march against corruption") == "chat"
    assert infer_route("build a drone") == "chat"
    assert infer_route("chant with me") == "chat"
    assert infer_route("fix my clogged drain") == "chat"
    assert infer_route("write a letter to morris") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_septet_octet_nonet_decet_duet_routing():
    # Regression: a septet, an octet, a nonet, a decet, a
    # duet, a triplet, a quadruplet, a quintuplet, a
    # sextet, a recitative, a cavatina, a cabaletta, a
    # stretto, a coda, a cadenza, a ritornello, an episode,
    # an exposition, a development and a recapitulation
    # named no music object ("compose a septet", "write an
    # octet", "generate a duet", "make a cadenza", "compose
    # an episode", "write a coda" scored the verb alone), so
    # each fell through to chat.
    assert infer_route("compose a septet") == "music"
    assert infer_route("write an octet") == "music"
    assert infer_route("generate a nonet") == "music"
    assert infer_route("make a decet") == "music"
    assert infer_route("compose a duet") == "music"
    assert infer_route("write a quadruplet") == "music"
    assert infer_route("generate a quintuplet") == "music"
    assert infer_route("make a sextet") == "music"
    assert infer_route("compose a recitative") == "music"
    assert infer_route("write a cavatina") == "music"
    assert infer_route("generate a cabaletta") == "music"
    assert infer_route("make a stretto") == "music"
    assert infer_route("compose a cadenza") == "music"
    assert infer_route("write a ritornello") == "music"
    assert infer_route("generate a recapitulation") == "music"
    # The ambiguous forms count beside a music-only verb:
    # the shared generation verbs keep their everyday
    # reading for them, as with a reel.
    assert infer_route("compose a triplet") == "music"
    assert infer_route("write a coda") == "music"
    assert infer_route("compose an episode") == "music"
    assert infer_route("write an exposition") == "music"
    assert infer_route("compose a development") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate a septet video") == "video"
    assert infer_route("create a cadenza image") == "image"
    assert infer_route("generate an episode video") == "video"
    assert infer_route("create a coda image") == "image"
    assert infer_route("compose an episode video") == "video"
    assert infer_route("compose a coda image") == "image"
    assert infer_route("write code to generate a duet") == "coder"
    assert infer_route("write code for a triplet") == "coder"
    assert infer_route("write a test suite") == "coder"
    assert infer_route("help, my septet app crashes") == "support"
    assert infer_route("help, my episode app crashes") == "support"
    assert infer_route("help, my coda app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a septet") == "chat"
    assert infer_route("do not compose an episode") == "chat"
    assert infer_route("never write a coda") == "chat"
    # The ambiguous everyday readings stay unrouted: an
    # episode watched or scripted, a development plan, an
    # exposition essay, triplet babies and the shared
    # generation verbs name no piece.
    assert infer_route("watch the next episode") == "chat"
    assert infer_route("generate an episode") == "chat"
    assert infer_route("write a development plan") == "chat"
    assert infer_route("software development plan") == "chat"
    assert infer_route("write an exposition essay") == "chat"
    assert infer_route("photo exposition") == "chat"
    assert infer_route("triplet babies") == "chat"
    assert infer_route("make a triplet of images") == "image"
    assert infer_route("generate a development video") == "video"
    assert infer_route("create an episode image") == "image"
    assert infer_route("write a poem") == "chat"


def test_music_motet_oratorio_chorale_invention_routing():
    # Regression: a motet, an oratorio, a chorale, an
    # invention, a passepied, a rigaudon, a musette, a
    # loure, a forlane, a galliard and a branle named no
    # music object ("compose a motet", "write an oratorio",
    # "generate a chorale", "make a branle", "compose an
    # invention" scored the verb alone), so each fell
    # through to chat.
    assert infer_route("compose a motet") == "music"
    assert infer_route("write an oratorio") == "music"
    assert infer_route("generate a chorale") == "music"
    assert infer_route("make a passepied") == "music"
    assert infer_route("compose a rigaudon") == "music"
    assert infer_route("write a musette") == "music"
    assert infer_route("generate a loure") == "music"
    assert infer_route("make a forlane") == "music"
    assert infer_route("compose a galliard") == "music"
    assert infer_route("write a branle") == "music"
    # The invention counts beside a music-only verb: the
    # shared generation verbs keep the gadget reading, as
    # with an episode.
    assert infer_route("compose an invention") == "music"
    assert infer_route("write an invention") == "music"
    assert infer_route("compose an invention for piano") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate a motet video") == "video"
    assert infer_route("create a branle image") == "image"
    assert infer_route("compose an invention video") == "video"
    assert infer_route("compose an invention image") == "image"
    assert infer_route("write code to generate a motet") == "coder"
    assert infer_route("write code for an invention") == "coder"
    assert infer_route("write a test suite") == "coder"
    assert infer_route("help, my motet app crashes") == "support"
    assert infer_route("help, my invention app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a motet") == "chat"
    assert infer_route("do not compose an invention") == "chat"
    assert infer_route("never write an invention") == "chat"
    # The gadget reading stays unrouted: a patented or
    # written-about invention and the shared generation
    # verbs name no piece.
    assert infer_route("generate an invention") == "chat"
    assert infer_route("make an invention") == "chat"
    assert infer_route("create an invention") == "chat"
    assert infer_route("patent my invention") == "chat"
    assert infer_route("write about my invention") == "chat"
    assert infer_route("write an invention essay") == "chat"
    assert infer_route("compose a patented invention") == "chat"
    assert infer_route("invention ideas") == "chat"
    assert infer_route("my invention") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_sinfonia_partita_divertissement_serenata_routing():
    # Regression: a sinfonia, a partita, a divertissement, a
    # serenata, a aubade, a barcarole, a gondoliera, a
    # siciliana, a tarantelle, a saltarelle, a seguidilla, a
    # jota, a malaguena, a zapateado, a guajira, a criolla, a
    # danzon, a mambo, a conga, a beguine, a calypso, a reverie
    # and a cassation named no music object ("compose a
    # sinfonia", "write a partita", "generate a calypso", "make
    # a mambo", "compose a reverie", "write a cassation" scored
    # the verb alone), so each fell through to chat.
    assert infer_route("compose a sinfonia") == "music"
    assert infer_route("write a partita") == "music"
    assert infer_route("generate a divertissement") == "music"
    assert infer_route("make a serenata") == "music"
    assert infer_route("compose an aubade") == "music"
    assert infer_route("write a barcarole") == "music"
    assert infer_route("generate a gondoliera") == "music"
    assert infer_route("make a siciliana") == "music"
    assert infer_route("compose a tarantelle") == "music"
    assert infer_route("write a saltarelle") == "music"
    assert infer_route("generate a seguidilla") == "music"
    assert infer_route("make a jota") == "music"
    assert infer_route("compose a malaguena") == "music"
    assert infer_route("write a zapateado") == "music"
    assert infer_route("generate a guajira") == "music"
    assert infer_route("make a criolla") == "music"
    assert infer_route("compose a danzon") == "music"
    assert infer_route("write a mambo") == "music"
    assert infer_route("generate a conga") == "music"
    assert infer_route("make a beguine") == "music"
    assert infer_route("compose a calypso") == "music"
    # The reverie and the cassation count beside a
    # music-only verb: the shared generation verbs keep
    # the daydream and legal readings, as with an
    # invention.
    assert infer_route("compose a reverie") == "music"
    assert infer_route("write a reverie") == "music"
    assert infer_route("compose a reverie for piano") == "music"
    assert infer_route("compose a cassation") == "music"
    assert infer_route("write a cassation") == "music"
    # Adjacent routing is preserved: an explicit media or
    # code object keeps its lead, support faults stay
    # support, and negated music verbs stay chat.
    assert infer_route("generate a sinfonia video") == "video"
    assert infer_route("create a calypso image") == "image"
    assert infer_route("compose a reverie video") == "video"
    assert infer_route("compose a cassation image") == "image"
    assert infer_route("write code to generate a sinfonia") == "coder"
    assert infer_route("write code for a reverie") == "coder"
    assert infer_route("write a test suite") == "coder"
    assert infer_route("help, my sinfonia app crashes") == "support"
    assert infer_route("help, my reverie app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a sinfonia") == "chat"
    assert infer_route("do not compose a reverie") == "chat"
    assert infer_route("never write a cassation") == "chat"
    # The daydream and legal readings stay unrouted: a
    # reverie poem, a cassation appeal and the shared
    # generation verbs name no piece.
    assert infer_route("generate a reverie") == "chat"
    assert infer_route("make a reverie") == "chat"
    assert infer_route("create a cassation") == "chat"
    assert infer_route("generate a cassation") == "chat"
    assert infer_route("write a reverie poem") == "chat"
    assert infer_route("write about my reverie") == "chat"
    assert infer_route("compose a cassation appeal") == "chat"
    assert infer_route("write a cassation court judgment") == "chat"
    assert infer_route("my reverie") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_milonga_pasodoble_sardana_zortziko_routing():
    # Regression: a milonga, a pasodoble, a sardana, a zortziko, a muineira, a cueca, a marinera, a festejo, a lando, a cumbia, a vallenato, a bambuco, a pasillo, a joropo, a galeron, a merengue, a bachata, a reggaeton, a dembow, a soca, a zouk, a kompa, a bagatelle, a caprice, a rhapsody
    # named no music object, so each fell through to chat.
    assert infer_route("compose a milonga") == "music"
    assert infer_route("write a pasodoble") == "music"
    assert infer_route("generate a sardana") == "music"
    assert infer_route("make a zortziko") == "music"
    assert infer_route("compose a muineira") == "music"
    assert infer_route("write a cueca") == "music"
    assert infer_route("generate a marinera") == "music"
    assert infer_route("make a festejo") == "music"
    assert infer_route("compose a lando") == "music"
    assert infer_route("write a cumbia") == "music"
    assert infer_route("generate a vallenato") == "music"
    assert infer_route("make a bambuco") == "music"
    assert infer_route("compose a pasillo") == "music"
    assert infer_route("write a joropo") == "music"
    assert infer_route("generate a galeron") == "music"
    assert infer_route("make a merengue") == "music"
    assert infer_route("compose a bachata") == "music"
    assert infer_route("write a reggaeton") == "music"
    assert infer_route("generate a dembow") == "music"
    assert infer_route("make a soca") == "music"
    assert infer_route("compose a zouk") == "music"
    assert infer_route("write a kompa") == "music"
    assert infer_route("generate a bagatelle") == "music"
    assert infer_route("make a caprice") == "music"
    assert infer_route("compose a rhapsody") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat.
    assert infer_route("generate a milonga video") == "video"
    assert infer_route("create a cumbia image") == "image"
    assert infer_route("write code to generate a rhapsody") == "coder"
    assert infer_route("help, my milonga app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a milonga") == "chat"
    assert infer_route("never write a rhapsody") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_choro_frevo_forro_lambada_routing():
    # Regression: a choro, a frevo, a forro, a lambada, a bossa, a pagode, a maracatu, a baiao, a xote, a maxixe, a guarania, a chamame, a chacarera, a zamba, a huayno, a tinku, a diablada, a morenada, a highlife, an afrobeat, a soukous, a makossa, a mbalax, an amapiano, a kizomba, a morna, a dancehall, a ska, a rocksteady, a mento
    # named no music object, so each fell through to chat.
    assert infer_route("compose a choro") == "music"
    assert infer_route("write a frevo") == "music"
    assert infer_route("generate a forro") == "music"
    assert infer_route("make a lambada") == "music"
    assert infer_route("compose a bossa") == "music"
    assert infer_route("write a pagode") == "music"
    assert infer_route("generate a maracatu") == "music"
    assert infer_route("make a baiao") == "music"
    assert infer_route("compose a xote") == "music"
    assert infer_route("write a maxixe") == "music"
    assert infer_route("generate a guarania") == "music"
    assert infer_route("make a chamame") == "music"
    assert infer_route("compose a chacarera") == "music"
    assert infer_route("write a zamba") == "music"
    assert infer_route("generate a huayno") == "music"
    assert infer_route("make a tinku") == "music"
    assert infer_route("compose a diablada") == "music"
    assert infer_route("write a morenada") == "music"
    assert infer_route("generate a highlife") == "music"
    assert infer_route("make an afrobeat") == "music"
    assert infer_route("compose a soukous") == "music"
    assert infer_route("write a makossa") == "music"
    assert infer_route("generate a mbalax") == "music"
    assert infer_route("make an amapiano") == "music"
    assert infer_route("compose a kizomba") == "music"
    assert infer_route("write a morna") == "music"
    assert infer_route("generate a dancehall") == "music"
    assert infer_route("make a ska") == "music"
    assert infer_route("compose a rocksteady") == "music"
    assert infer_route("write a mento") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat.
    assert infer_route("generate a choro video") == "video"
    assert infer_route("create a lambada image") == "image"
    assert infer_route("write code to generate an amapiano") == "coder"
    assert infer_route("help, my choro app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a choro") == "chat"
    assert infer_route("never write a mento") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_kolo_horo_syrtos_zeibekiko_routing():
    # Regression: a kolo, a horo, a syrtos, a zeibekiko, a hasapiko, a tsamiko, a pentozali, a sousta, a verbunkos, a csardas
    # named no music object, so each fell through to chat.
    assert infer_route("compose a kolo") == "music"
    assert infer_route("write a horo") == "music"
    assert infer_route("generate a syrtos") == "music"
    assert infer_route("make a zeibekiko") == "music"
    assert infer_route("compose a hasapiko") == "music"
    assert infer_route("write a tsamiko") == "music"
    assert infer_route("generate a pentozali") == "music"
    assert infer_route("make a sousta") == "music"
    assert infer_route("compose a verbunkos") == "music"
    assert infer_route("write a csardas") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat.
    assert infer_route("generate a kolo video") == "video"
    assert infer_route("create a csardas image") == "image"
    assert infer_route("write code to generate a kolo") == "coder"
    assert infer_route("help, my kolo app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a kolo") == "chat"
    assert infer_route("never write a csardas") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_sevdalinka_starogradska_kafanska_chalga_routing():
    # Regression: a sevdalinka, a starogradska, a kafanska, a chalga, a manele, a tallava, a turbofolk, a shanson
    # named no music object, so each fell through to chat.
    assert infer_route("compose a sevdalinka") == "music"
    assert infer_route("write a starogradska") == "music"
    assert infer_route("generate a kafanska") == "music"
    assert infer_route("make a chalga") == "music"
    assert infer_route("compose a manele") == "music"
    assert infer_route("write a tallava") == "music"
    assert infer_route("generate a turbofolk") == "music"
    assert infer_route("make a shanson") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a sevdalinka video") == "video"
    assert infer_route("create a shanson image") == "image"
    assert infer_route("write code to generate a sevdalinka") == "coder"
    assert infer_route("help, my sevdalinka app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a sevdalinka") == "chat"
    assert infer_route("never write a shanson") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_rebetiko_laiko_skyladiko_dimotika_routing():
    # Regression: a rebetiko, a laiko, a skyladiko, a dimotika, a nisiotika, a pontiaka, an epeirotika, a thrakiotika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a rebetiko") == "music"
    assert infer_route("write a laiko") == "music"
    assert infer_route("generate a skyladiko") == "music"
    assert infer_route("make a dimotika") == "music"
    assert infer_route("compose a nisiotika") == "music"
    assert infer_route("write a pontiaka") == "music"
    assert infer_route("generate a epeirotika") == "music"
    assert infer_route("make a thrakiotika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a rebetiko video") == "video"
    assert infer_route("create a thrakiotika image") == "image"
    assert infer_route("write code to generate a rebetiko") == "coder"
    assert infer_route("help, my rebetiko app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a rebetiko") == "chat"
    assert infer_route("never write a thrakiotika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_entechno_artistiko_neokyma_paradosiako_routing():
    # Regression: an entechno, an artistiko, a neokyma, a paradosiako, a nisiotiko, a pontiako, a dimotiko, a laiki, a rembetiko
    # named no music object, so each fell through to chat.
    assert infer_route("compose a entechno") == "music"
    assert infer_route("write a artistiko") == "music"
    assert infer_route("generate a neokyma") == "music"
    assert infer_route("make a paradosiako") == "music"
    assert infer_route("compose a nisiotiko") == "music"
    assert infer_route("write a pontiako") == "music"
    assert infer_route("generate a dimotiko") == "music"
    assert infer_route("make a laiki") == "music"
    assert infer_route("compose a rembetiko") == "music"
    # The hyphenated spelling tokenises as neo + kyma.
    assert infer_route("compose a neo-kyma") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a entechno video") == "video"
    assert infer_route("create a rembetiko image") == "image"
    assert infer_route("write code to generate a entechno") == "coder"
    assert infer_route("help, my entechno app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a entechno") == "chat"
    assert infer_route("never write a rembetiko") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_syrtaki_sirtaki_kalamatianos_tsifteteli_routing():
    # Regression: a syrtaki, a sirtaki, a kalamatianos, a tsifteteli, a balos, a pidikhtos, a antikristos, a karsilamas
    # named no music object, so each fell through to chat.
    assert infer_route("compose a syrtaki") == "music"
    assert infer_route("write a sirtaki") == "music"
    assert infer_route("generate a kalamatianos") == "music"
    assert infer_route("make a tsifteteli") == "music"
    assert infer_route("compose a balos") == "music"
    assert infer_route("write a pidikhtos") == "music"
    assert infer_route("generate a antikristos") == "music"
    assert infer_route("make a karsilamas") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a syrtaki video") == "video"
    assert infer_route("create a karsilamas image") == "image"
    assert infer_route("write code to generate a syrtaki") == "coder"
    assert infer_route("help, my syrtaki app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a syrtaki") == "chat"
    assert infer_route("never write a karsilamas") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_serviko_sirto_ikariotiko_kalamatiano_routing():
    # Regression: a serviko, a sirto, a ikariotiko, a kalamatiano, a klephtiko, a arvanitiko, a vlachiko, a makedoniko, a thrakiotiko, a epeirotiko
    # named no music object, so each fell through to chat.
    assert infer_route("compose a serviko") == "music"
    assert infer_route("write a sirto") == "music"
    assert infer_route("generate a ikariotiko") == "music"
    assert infer_route("make a kalamatiano") == "music"
    assert infer_route("compose a klephtiko") == "music"
    assert infer_route("write a arvanitiko") == "music"
    assert infer_route("generate a vlachiko") == "music"
    assert infer_route("make a makedoniko") == "music"
    assert infer_route("compose a thrakiotiko") == "music"
    assert infer_route("write a epeirotiko") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a serviko video") == "video"
    assert infer_route("create a epeirotiko image") == "image"
    assert infer_route("write code to generate a sirto") == "coder"
    assert infer_route("help, my sirto app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a serviko") == "chat"
    assert infer_route("never write a epeirotiko") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_kalamatiana_klephtika_arvanitika_vlachika_routing():
    # Regression: a kalamatiana, a klephtika, a arvanitika, a vlachika, a makedonika, a servika, a ikariotika, a sirta, a hasapika, a zeibekika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a kalamatiana") == "music"
    assert infer_route("write a klephtika") == "music"
    assert infer_route("generate a arvanitika") == "music"
    assert infer_route("make a vlachika") == "music"
    assert infer_route("compose a makedonika") == "music"
    assert infer_route("write a servika") == "music"
    assert infer_route("generate a ikariotika") == "music"
    assert infer_route("make a sirta") == "music"
    assert infer_route("compose a hasapika") == "music"
    assert infer_route("write a zeibekika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a kalamatiana video") == "video"
    assert infer_route("create a zeibekika image") == "image"
    assert infer_route("write code to generate a sirta") == "coder"
    assert infer_route("help, my sirta app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a kalamatiana") == "chat"
    assert infer_route("never write a zeibekika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_rembetika_laikiotika_entechna_paradosiaka_routing():
    # Regression: a rembetika, a laikiotika, an entechna, a paradosiaka, an artistika, a syrtaka, a hasaposervika, a karsilamades, a tsiftetelia, a baloi, a pidikhtoi, an antikristoi
    # named no music object, so each fell through to chat.
    assert infer_route("compose a rembetika") == "music"
    assert infer_route("write a laikiotika") == "music"
    assert infer_route("generate a entechna") == "music"
    assert infer_route("make a paradosiaka") == "music"
    assert infer_route("compose a artistika") == "music"
    assert infer_route("write a syrtaka") == "music"
    assert infer_route("generate a hasaposervika") == "music"
    assert infer_route("make a karsilamades") == "music"
    assert infer_route("compose a tsiftetelia") == "music"
    assert infer_route("write a baloi") == "music"
    assert infer_route("generate a pidikhtoi") == "music"
    assert infer_route("make a antikristoi") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a rembetika video") == "video"
    assert infer_route("create a antikristoi image") == "image"
    assert infer_route("write code to generate a baloi") == "coder"
    assert infer_route("help, my baloi app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a rembetika") == "chat"
    assert infer_route("never write a antikristoi") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_kritika_dodekanisiaka_kykladiotika_eptanisiaka_routing():
    # Regression: a kritika, a dodekanisiaka, a kykladiotika, an eptanisiaka, a peloponnisiaka, a thessalika, an ipeirotika, a stereolladitika, a tsamika, a rebetika, a laika, a syrtako
    # named no music object, so each fell through to chat.
    assert infer_route("compose a kritika") == "music"
    assert infer_route("write a dodekanisiaka") == "music"
    assert infer_route("generate a kykladiotika") == "music"
    assert infer_route("make an eptanisiaka") == "music"
    assert infer_route("compose a peloponnisiaka") == "music"
    assert infer_route("write a thessalika") == "music"
    assert infer_route("generate an ipeirotika") == "music"
    assert infer_route("make a stereolladitika") == "music"
    assert infer_route("compose a tsamika") == "music"
    assert infer_route("write a rebetika") == "music"
    assert infer_route("generate a laika") == "music"
    assert infer_route("make a syrtako") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a kritika video") == "video"
    assert infer_route("create a syrtako image") == "image"
    assert infer_route("write code to generate a laika") == "coder"
    assert infer_route("help, my laika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a kritika") == "chat"
    assert infer_route("never write a syrtako") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_kritiko_dodekanisiako_kykladiotiko_eptanisiako_routing():
    # Regression: a kritiko, a dodekanisiako, a kykladiotiko, an eptanisiako, a peloponnisiako, a thessaliko, an ipeirotiko, a stereolladitiko, a kritiki, a dodekanisiaki, a kykladiotiki, an eptanisiaki, a peloponnisiaki, a thessaliki, an ipeirotiki, a stereolladitiki, a tsamiki
    # named no music object, so each fell through to chat.
    assert infer_route("compose a kritiko") == "music"
    assert infer_route("write a dodekanisiako") == "music"
    assert infer_route("generate a kykladiotiko") == "music"
    assert infer_route("make an eptanisiako") == "music"
    assert infer_route("compose a peloponnisiako") == "music"
    assert infer_route("write a thessaliko") == "music"
    assert infer_route("generate an ipeirotiko") == "music"
    assert infer_route("make a stereolladitiko") == "music"
    assert infer_route("compose a kritiki") == "music"
    assert infer_route("write a dodekanisiaki") == "music"
    assert infer_route("generate a kykladiotiki") == "music"
    assert infer_route("make an eptanisiaki") == "music"
    assert infer_route("compose a peloponnisiaki") == "music"
    assert infer_route("write a thessaliki") == "music"
    assert infer_route("generate an ipeirotiki") == "music"
    assert infer_route("make a stereolladitiki") == "music"
    assert infer_route("compose a tsamiki") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a kritiko video") == "video"
    assert infer_route("create a tsamiki image") == "image"
    assert infer_route("write code to generate a kritiki") == "coder"
    assert infer_route("help, my kritiki app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a kritiko") == "chat"
    assert infer_route("never write a tsamiki") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_kritikoi_dodekanisiakoi_kykladiotikoi_eptanisiakoi_routing():
    # Regression: a kritikoi, a dodekanisiakoi, a kykladiotikoi, an eptanisiakoi, a peloponnisiakoi, a thessalikoi, an ipeirotikoi, a stereolladitikoi, a tsamikoi, a rebetikoi, a laikoi, a syrtakoi
    # named no music object, so each fell through to chat.
    assert infer_route("compose a kritikoi") == "music"
    assert infer_route("write a dodekanisiakoi") == "music"
    assert infer_route("generate a kykladiotikoi") == "music"
    assert infer_route("make an eptanisiakoi") == "music"
    assert infer_route("compose a peloponnisiakoi") == "music"
    assert infer_route("write a thessalikoi") == "music"
    assert infer_route("generate an ipeirotikoi") == "music"
    assert infer_route("make a stereolladitikoi") == "music"
    assert infer_route("compose a tsamikoi") == "music"
    assert infer_route("write a rebetikoi") == "music"
    assert infer_route("generate a laikoi") == "music"
    assert infer_route("make a syrtakoi") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a kritikoi video") == "video"
    assert infer_route("create a syrtakoi image") == "image"
    assert infer_route("write code to generate a kritikoi") == "coder"
    assert infer_route("help, my kritikoi app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a kritikoi") == "chat"
    assert infer_route("never write a syrtakoi") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_nisiotikoi_pontiakoi_dimotikoi_entechnoi_routing():
    # Regression: a nisiotikoi, a pontiakoi, a dimotikoi, an entechnoi, a paradosiakoi, an artistikoi, a hasaposervikoi, a zeibekikoi, a kalamatianoi, a klephtikoi, an arvanitikoi, a vlachikoi, a makedonikoi, a servikoi, an ikariotikoi
    # named no music object, so each fell through to chat.
    assert infer_route("compose a nisiotikoi") == "music"
    assert infer_route("write a pontiakoi") == "music"
    assert infer_route("generate a dimotikoi") == "music"
    assert infer_route("make an entechnoi") == "music"
    assert infer_route("compose a paradosiakoi") == "music"
    assert infer_route("write an artistikoi") == "music"
    assert infer_route("generate a hasaposervikoi") == "music"
    assert infer_route("make a zeibekikoi") == "music"
    assert infer_route("compose a kalamatianoi") == "music"
    assert infer_route("write a klephtikoi") == "music"
    assert infer_route("generate an arvanitikoi") == "music"
    assert infer_route("make a vlachikoi") == "music"
    assert infer_route("compose a makedonikoi") == "music"
    assert infer_route("write a servikoi") == "music"
    assert infer_route("generate an ikariotikoi") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a nisiotikoi video") == "video"
    assert infer_route("create a ikariotikoi image") == "image"
    assert infer_route("write code to generate a nisiotikoi") == "coder"
    assert infer_route("help, my nisiotikoi app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a nisiotikoi") == "chat"
    assert infer_route("never write a ikariotikoi") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_hasapikoi_sirtikoi_pidikhtikoi_antikristikoi_routing():
    # Regression: a hasapikoi, a sirtikoi, a pidikhtikoi, an antikristikoi, a syrtakia, a hasapakia, a sirtakia, a pidikhtakia, an antikristakia, a karsilamadia, a tsiftetelikoi, a baloikoi, a rembetikoi, a laikiotikoi
    # named no music object, so each fell through to chat.
    assert infer_route("compose a hasapikoi") == "music"
    assert infer_route("write a sirtikoi") == "music"
    assert infer_route("generate a pidikhtikoi") == "music"
    assert infer_route("make an antikristikoi") == "music"
    assert infer_route("compose a syrtakia") == "music"
    assert infer_route("write a hasapakia") == "music"
    assert infer_route("generate a sirtakia") == "music"
    assert infer_route("make a pidikhtakia") == "music"
    assert infer_route("compose an antikristakia") == "music"
    assert infer_route("write a karsilamadia") == "music"
    assert infer_route("generate a tsiftetelikoi") == "music"
    assert infer_route("make a baloikoi") == "music"
    assert infer_route("compose a rembetikoi") == "music"
    assert infer_route("write a laikiotikoi") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a hasapikoi video") == "video"
    assert infer_route("create a laikiotikoi image") == "image"
    assert infer_route("write code to generate a hasapikoi") == "coder"
    assert infer_route("help, my hasapikoi app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a hasapikoi") == "chat"
    assert infer_route("never write a laikiotikoi") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_hasapikio_sirtikio_pidikhtikio_antikristikio_routing():
    # Regression: a hasapikio, a sirtikio, a pidikhtikio, an antikristikio, a syrtakio, a karsilamadio, a tsiftetelikio, a rembetikio, a laikiotikio, a baloikio, a nisiotikia, a pontiakia, a dimotikio, a paradosiakio, an artistikio
    # named no music object, so each fell through to chat.
    assert infer_route("compose a hasapikio") == "music"
    assert infer_route("write a sirtikio") == "music"
    assert infer_route("generate a pidikhtikio") == "music"
    assert infer_route("make an antikristikio") == "music"
    assert infer_route("compose a syrtakio") == "music"
    assert infer_route("write a karsilamadio") == "music"
    assert infer_route("generate a tsiftetelikio") == "music"
    assert infer_route("make a rembetikio") == "music"
    assert infer_route("compose a laikiotikio") == "music"
    assert infer_route("write a baloikio") == "music"
    assert infer_route("generate a nisiotikia") == "music"
    assert infer_route("make a pontiakia") == "music"
    assert infer_route("compose a dimotikio") == "music"
    assert infer_route("write a paradosiakio") == "music"
    assert infer_route("generate an artistikio") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a hasapikio video") == "video"
    assert infer_route("create a artistikio image") == "image"
    assert infer_route("write code to generate a hasapikio") == "coder"
    assert infer_route("help, my hasapikio app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a hasapikio") == "chat"
    assert infer_route("never write a artistikio") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_zeibekikio_kalamatianio_klephtikio_arvanitikio_routing():
    # Regression: a zeibekikio, a kalamatianio, a klephtikio, an arvanitikio, a vlachikio, a makedonikio, a servikio, an ikariotikio, a hasaposervikio, a kritikio, a dodekanisiakio, a kykladiotikio, an eptanisiakio, a peloponnisiakio, a thessalikio
    # named no music object, so each fell through to chat.
    assert infer_route("compose a zeibekikio") == "music"
    assert infer_route("write a kalamatianio") == "music"
    assert infer_route("generate a klephtikio") == "music"
    assert infer_route("make a arvanitikio") == "music"
    assert infer_route("compose a vlachikio") == "music"
    assert infer_route("write a makedonikio") == "music"
    assert infer_route("generate a servikio") == "music"
    assert infer_route("make a ikariotikio") == "music"
    assert infer_route("compose a hasaposervikio") == "music"
    assert infer_route("write a kritikio") == "music"
    assert infer_route("generate a dodekanisiakio") == "music"
    assert infer_route("make a kykladiotikio") == "music"
    assert infer_route("compose a eptanisiakio") == "music"
    assert infer_route("write a peloponnisiakio") == "music"
    assert infer_route("generate a thessalikio") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a zeibekikio video") == "video"
    assert infer_route("create a thessalikio image") == "image"
    assert infer_route("write code to generate a zeibekikio") == "coder"
    assert infer_route("help, my zeibekikio app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a zeibekikio") == "chat"
    assert infer_route("never write a thessalikio") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_entechikio_hasaposervikia_zeibekikia_kalamatiania_routing():
    # Regression: a entechikio, a hasaposervikia, a zeibekikia, a kalamatiania, a klephtikia, a arvanitikia, a vlachikia, a makedonikia, a servikia, a ikariotikia, a kritikia, a dodekanisiakia, a kykladiotikia, a eptanisiakia, a peloponnisiakia, a thessalikia
    # named no music object, so each fell through to chat.
    assert infer_route("compose a entechikio") == "music"
    assert infer_route("write a hasaposervikia") == "music"
    assert infer_route("generate a zeibekikia") == "music"
    assert infer_route("make a kalamatiania") == "music"
    assert infer_route("compose a klephtikia") == "music"
    assert infer_route("write a arvanitikia") == "music"
    assert infer_route("generate a vlachikia") == "music"
    assert infer_route("make a makedonikia") == "music"
    assert infer_route("compose a servikia") == "music"
    assert infer_route("write a ikariotikia") == "music"
    assert infer_route("generate a kritikia") == "music"
    assert infer_route("make a dodekanisiakia") == "music"
    assert infer_route("compose a kykladiotikia") == "music"
    assert infer_route("write a eptanisiakia") == "music"
    assert infer_route("generate a peloponnisiakia") == "music"
    assert infer_route("make a thessalikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a entechikio video") == "video"
    assert infer_route("create a thessalikia image") == "image"
    assert infer_route("write code to generate a entechikio") == "coder"
    assert infer_route("help, my entechikio app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a entechikio") == "chat"
    assert infer_route("never write a thessalikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_entechikia_pontikio_pontikia_dimotikia_routing():
    # Regression: an entechikia, a pontikio, a pontikia, a dimotikia, a paradosiakia, an artistikia, a laikiotikia, a rembetikia, a hasapikia, a sirtikia, a pidikhtikia, an antikristikia, a tsiftetelikia, a baloikia, an entechika, a pontika
    # named no music object, so each fell through to chat.
    assert infer_route("compose an entechikia") == "music"
    assert infer_route("write a pontikio") == "music"
    assert infer_route("generate a pontikia") == "music"
    assert infer_route("make a dimotikia") == "music"
    assert infer_route("compose a paradosiakia") == "music"
    assert infer_route("write an artistikia") == "music"
    assert infer_route("generate a laikiotikia") == "music"
    assert infer_route("make a rembetikia") == "music"
    assert infer_route("compose a hasapikia") == "music"
    assert infer_route("write a sirtikia") == "music"
    assert infer_route("generate a pidikhtikia") == "music"
    assert infer_route("make an antikristikia") == "music"
    assert infer_route("compose a tsiftetelikia") == "music"
    assert infer_route("write a baloikia") == "music"
    assert infer_route("generate an entechika") == "music"
    assert infer_route("make a pontika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a entechikia video") == "video"
    assert infer_route("create a pontika image") == "image"
    assert infer_route("write code to generate a entechikia") == "coder"
    assert infer_route("help, my entechikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a entechikia") == "chat"
    assert infer_route("never write a pontika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_kalamatianika_sirtika_pidikhtika_antikristika_routing():
    # Regression: a kalamatianika, a sirtika, a pidikhtika, an antikristika, a tsiftetelika, a baloika, a dimotikika, a paradosiakika, an artistikika, a laikiotikika, a rembetikika, a hasapikika, a sirtikika, a pidikhtikika, an antikristikika, a tsiftetelikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a kalamatianika") == "music"
    assert infer_route("write a sirtika") == "music"
    assert infer_route("generate a pidikhtika") == "music"
    assert infer_route("make an antikristika") == "music"
    assert infer_route("compose a tsiftetelika") == "music"
    assert infer_route("write a baloika") == "music"
    assert infer_route("generate a dimotikika") == "music"
    assert infer_route("make a paradosiakika") == "music"
    assert infer_route("compose an artistikika") == "music"
    assert infer_route("write a laikiotikika") == "music"
    assert infer_route("generate a rembetikika") == "music"
    assert infer_route("make a hasapikika") == "music"
    assert infer_route("compose a sirtikika") == "music"
    assert infer_route("write a pidikhtikika") == "music"
    assert infer_route("generate an antikristikika") == "music"
    assert infer_route("make a tsiftetelikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a kalamatianika video") == "video"
    assert infer_route("create a tsiftetelikika image") == "image"
    assert infer_route("write code to generate a kalamatianika") == "coder"
    assert infer_route("help, my kalamatianika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a kalamatianika") == "chat"
    assert infer_route("never write a tsiftetelikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_entechikika_pontikika_baloikika_zeibekikika_routing():
    # Regression: an entechikika, a pontikika, a baloikika, a zeibekikika, a klephtikika, an arvanitikika, a vlachikika, a makedonikika, a servikika, an ikariotikika, a kritikika, a dodekanisiakika, a kykladiotikika, an eptanisiakika, a peloponnisiakika, a thessalikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose an entechikika") == "music"
    assert infer_route("write a pontikika") == "music"
    assert infer_route("generate a baloikika") == "music"
    assert infer_route("make a zeibekikika") == "music"
    assert infer_route("compose a klephtikika") == "music"
    assert infer_route("write an arvanitikika") == "music"
    assert infer_route("generate a vlachikika") == "music"
    assert infer_route("make a makedonikika") == "music"
    assert infer_route("compose a servikika") == "music"
    assert infer_route("write an ikariotikika") == "music"
    assert infer_route("generate a kritikika") == "music"
    assert infer_route("make a dodekanisiakika") == "music"
    assert infer_route("compose a kykladiotikika") == "music"
    assert infer_route("write an eptanisiakika") == "music"
    assert infer_route("generate a peloponnisiakika") == "music"
    assert infer_route("make a thessalikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate an entechikika video") == "video"
    assert infer_route("create a thessalikika image") == "image"
    assert infer_route("write code to generate an entechikika") == "coder"
    assert infer_route("help, my entechikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose an entechikika") == "chat"
    assert infer_route("never write a thessalikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_hasaposervikika_kalamatianikika_sirtikikika_tsiftetelikikika_routing():
    # Regression: a hasaposervikika, a kalamatianikika, a sirtikikika, a tsiftetelikikika, a rembetikikika, a dimotikikika, a paradosiakikika, an artistikikika, a laikiotikikika, a baloikikika, an entechikikika, a pontikikika, a zeibekikikika, a klephtikikika, an arvanitikikika, a vlachikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a hasaposervikika") == "music"
    assert infer_route("write a kalamatianikika") == "music"
    assert infer_route("generate a sirtikikika") == "music"
    assert infer_route("make a tsiftetelikikika") == "music"
    assert infer_route("compose a rembetikikika") == "music"
    assert infer_route("write a dimotikikika") == "music"
    assert infer_route("generate a paradosiakikika") == "music"
    assert infer_route("make an artistikikika") == "music"
    assert infer_route("compose a laikiotikikika") == "music"
    assert infer_route("write a baloikikika") == "music"
    assert infer_route("generate an entechikikika") == "music"
    assert infer_route("make a pontikikika") == "music"
    assert infer_route("compose a zeibekikikika") == "music"
    assert infer_route("write a klephtikikika") == "music"
    assert infer_route("generate an arvanitikikika") == "music"
    assert infer_route("make a vlachikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a hasaposervikika video") == "video"
    assert infer_route("create a vlachikikika image") == "image"
    assert infer_route("write code to generate a hasaposervikika") == "coder"
    assert infer_route("help, my hasaposervikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a hasaposervikika") == "chat"
    assert infer_route("never write a vlachikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikika_servikikika_ikariotikikika_kritikikika_routing():
    # Regression: a makedonikikika, a servikikika, an ikariotikikika, a kritikikika, a dodekanisiakikika, a kykladiotikikika, an eptanisiakikika, a peloponnisiakikika, a thessalikikika, a pidikhtikikika, an antikristikikika, a syrtakikika, a karsilamadikika, a nisiotikikika, a hasapikikika, a hasaposervikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikika") == "music"
    assert infer_route("write a servikikika") == "music"
    assert infer_route("generate an ikariotikikika") == "music"
    assert infer_route("make a kritikikika") == "music"
    assert infer_route("compose a dodekanisiakikika") == "music"
    assert infer_route("write a kykladiotikikika") == "music"
    assert infer_route("generate an eptanisiakikika") == "music"
    assert infer_route("make a peloponnisiakikika") == "music"
    assert infer_route("compose a thessalikikika") == "music"
    assert infer_route("write a pidikhtikikika") == "music"
    assert infer_route("generate an antikristikikika") == "music"
    assert infer_route("make a syrtakikika") == "music"
    assert infer_route("compose a karsilamadikika") == "music"
    assert infer_route("write a nisiotikikika") == "music"
    assert infer_route("generate a hasapikikika") == "music"
    assert infer_route("make a hasaposervikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikika video") == "video"
    assert infer_route("create a hasaposervikikika image") == "image"
    assert infer_route("write code to generate a makedonikikika") == "coder"
    assert infer_route("help, my makedonikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikika") == "chat"
    assert infer_route("never write a hasaposervikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikika_servikikikikika_ikariotikikikika_kritikikikikika_routing():
    # Regression: a makedonikikikika, a servikikikikika, an ikariotikikikika, a kritikikikikika, a dodekanisiakikikika, a kykladiotikikikika, an eptanisiakikikika, a peloponnisiakikikika, a thessalikikikikika, a pidikhtikikikika, an antikristikikikika, a syrtakikikikika, a karsilamadikikikika, a nisiotikikikikika, an hasapikikikika, a hasaposervikikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikika") == "music"
    assert infer_route("write a servikikikikika") == "music"
    assert infer_route("generate an ikariotikikikika") == "music"
    assert infer_route("make a kritikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikika") == "music"
    assert infer_route("write a kykladiotikikikika") == "music"
    assert infer_route("generate an eptanisiakikikika") == "music"
    assert infer_route("make a peloponnisiakikikika") == "music"
    assert infer_route("compose a thessalikikikikika") == "music"
    assert infer_route("write a pidikhtikikikika") == "music"
    assert infer_route("generate an antikristikikikika") == "music"
    assert infer_route("make a syrtakikikikika") == "music"
    assert infer_route("compose a karsilamadikikikika") == "music"
    assert infer_route("write a nisiotikikikikika") == "music"
    assert infer_route("generate an hasapikikikika") == "music"
    assert infer_route("make a hasaposervikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikika video") == "video"
    assert infer_route("create a hasaposervikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikika") == "coder"
    assert infer_route("help, my makedonikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikika_servikikikikikika_ikariotikikikikika_kritikikikikikika_routing():
    # Regression: a makedonikikikikika, a servikikikikikika, an ikariotikikikikika, a kritikikikikikika, a dodekanisiakikikikika, a kykladiotikikikikika, an eptanisiakikikikika, a peloponnisiakikikikika, a thessalikikikikikika, a pidikhtikikikikika, an antikristikikikikika, a syrtakikikikikika, a karsilamadikikikikika, a nisiotikikikikikika, an hasapikikikikika, a hasaposervikikikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikika") == "music"
    assert infer_route("write a servikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikika") == "music"
    assert infer_route("make a kritikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikika") == "music"
    assert infer_route("write a kykladiotikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikika") == "music"
    assert infer_route("compose a thessalikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikika") == "music"
    assert infer_route("generate an antikristikikikikika") == "music"
    assert infer_route("make a syrtakikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikika_servikikikikikikika_ikariotikikikikikika_kritikikikikikikika_routing():
    # Regression: a makedonikikikikikika, a servikikikikikikika, an ikariotikikikikikika, a kritikikikikikikika, a dodekanisiakikikikikika, a kykladiotikikikikikika, an eptanisiakikikikikika, a peloponnisiakikikikikika, a thessalikikikikikikika, a pidikhtikikikikikika, an antikristikikikikikika, a syrtakikikikikikika, a karsilamadikikikikikika, a nisiotikikikikikikika, an hasapikikikikikikika, a hasaposervikikikikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikikika") == "music"
    assert infer_route("write a servikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikika_servikikikikikikikika_ikariotikikikikikikika_kritikikikikikikikika_routing():
    # Regression: a makedonikikikikikikika, a servikikikikikikikika, an ikariotikikikikikikika, a kritikikikikikikikika, a dodekanisiakikikikikikika, a kykladiotikikikikikikika, an eptanisiakikikikikikika, a peloponnisiakikikikikikika, a thessalikikikikikikika, a pidikhtikikikikikikika, an antikristikikikikikikika, a syrtakikikikikikikika, a karsilamadikikikikikikika, a nisiotikikikikikikikika, an hasapikikikikikikikika, a hasaposervikikikikikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikika_servikikikikikikikikika_ikariotikikikikikikikika_kritikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikika, a servikikikikikikikikika, an ikariotikikikikikikikika, a kritikikikikikikikikika, a dodekanisiakikikikikikikika, a kykladiotikikikikikikikika, an eptanisiakikikikikikikika, a peloponnisiakikikikikikikika, a thessalikikikikikikikika, a pidikhtikikikikikikikika, an antikristikikikikikikikika, a syrtakikikikikikikikika, a karsilamadikikikikikikikika, a nisiotikikikikikikikikika, an hasapikikikikikikikikika, a hasaposervikikikikikikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikika_servikikikikikikikikikika_ikariotikikikikikikikikika_kritikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikika, a servikikikikikikikikikika, an ikariotikikikikikikikikika, a kritikikikikikikikikikika, a dodekanisiakikikikikikikikika, a
    # kykladiotikikikikikikikikika, an eptanisiakikikikikikikikika, a peloponnisiakikikikikikikikika, a thessalikikikikikikikikika, a pidikhtikikikikikikikikika, an antikristikikikikikikikikika, a
    # syrtakikikikikikikikikika, a karsilamadikikikikikikikikika, a nisiotikikikikikikikikikika, an hasapikikikikikikikikikika, a hasaposervikikikikikikikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikika_servikikikikikikikikikikika_ikariotikikikikikikikikikika_kritikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikika, a servikikikikikikikikikikika, an ikariotikikikikikikikikikika, a kritikikikikikikikikikikika, a dodekanisiakikikikikikikikikika, a
    # kykladiotikikikikikikikikikika, an eptanisiakikikikikikikikikika, a peloponnisiakikikikikikikikikika, a thessalikikikikikikikikikika, a pidikhtikikikikikikikikikika, an antikristikikikikikikikikikika, a
    # syrtakikikikikikikikikikika, a karsilamadikikikikikikikikikika, a nisiotikikikikikikikikikikika, an hasapikikikikikikikikikikika, a hasaposervikikikikikikikikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikika_servikikikikikikikikikikikika_ikariotikikikikikikikikikikika_kritikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikika, a servikikikikikikikikikikikika, an ikariotikikikikikikikikikikika, a kritikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikika, a kykladiotikikikikikikikikikikika, an eptanisiakikikikikikikikikikika, a peloponnisiakikikikikikikikikikika,
    # a thessalikikikikikikikikikikika, a pidikhtikikikikikikikikikikika, an antikristikikikikikikikikikikika, a syrtakikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikika, a nisiotikikikikikikikikikikikika, an hasapikikikikikikikikikikikika, a hasaposervikikikikikikikikikikika
    # named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikika_servikikikikikikikikikikikikika_ikariotikikikikikikikikikikikika_kritikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikika, a servikikikikikikikikikikikikika, an
    # ikariotikikikikikikikikikikikika, a kritikikikikikikikikikikikikika, a dodekanisiakikikikikikikikikikikika, a
    # kykladiotikikikikikikikikikikikika, an eptanisiakikikikikikikikikikikika, a
    # peloponnisiakikikikikikikikikikikika, a thessalikikikikikikikikikikikika, a pidikhtikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikika, a syrtakikikikikikikikikikikikika, a
    # karsilamadikikikikikikikikikikikika, a nisiotikikikikikikikikikikikikika, an hasapikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikika named no music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikika_servikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikika_kritikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikika, a servikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikika, a kritikikikikikikikikikikikikikika, a
    # dodekanisiakikikikikikikikikikikikika, a kykladiotikikikikikikikikikikikikika, an
    # eptanisiakikikikikikikikikikikikika, a peloponnisiakikikikikikikikikikikikika, a
    # thessalikikikikikikikikikikikikika, a pidikhtikikikikikikikikikikikikika, an
    # antikristikikikikikikikikikikikikika, a syrtakikikikikikikikikikikikikika, a
    # karsilamadikikikikikikikikikikikikika, a nisiotikikikikikikikikikikikikikika, an
    # hasapikikikikikikikikikikikikikika, a hasaposervikikikikikikikikikikikikika named no
    # music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikika, a servikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikika, a kritikikikikikikikikikikikikikikika, a
    # dodekanisiakikikikikikikikikikikikikika, a kykladiotikikikikikikikikikikikikikika, an
    # eptanisiakikikikikikikikikikikikikika, a peloponnisiakikikikikikikikikikikikikika, a
    # thessalikikikikikikikikikikikikikika, a pidikhtikikikikikikikikikikikikikika, an
    # antikristikikikikikikikikikikikikikika, a syrtakikikikikikikikikikikikikikika, a
    # karsilamadikikikikikikikikikikikikikika, a nisiotikikikikikikikikikikikikikikika, an
    # hasapikikikikikikikikikikikikikikika, a hasaposervikikikikikikikikikikikikikika named no
    # music object, so each fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikika, a
    # servikikikikikikikikikikikikikikikika, an
    # ikariotikikikikikikikikikikikikikikika, a
    # kritikikikikikikikikikikikikikikikika, a
    # dodekanisiakikikikikikikikikikikikikikika, a
    # kykladiotikikikikikikikikikikikikikikika, an
    # eptanisiakikikikikikikikikikikikikikika, a
    # peloponnisiakikikikikikikikikikikikikikika, a
    # thessalikikikikikikikikikikikikikikika, a
    # pidikhtikikikikikikikikikikikikikikika, an
    # antikristikikikikikikikikikikikikikikika, a
    # syrtakikikikikikikikikikikikikikikika, a
    # karsilamadikikikikikikikikikikikikikikika, a
    # nisiotikikikikikikikikikikikikikikikika, an
    # hasapikikikikikikikikikikikikikikikika, a
    # hasaposervikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikika, a
    # servikikikikikikikikikikikikikikikikika, an
    # ikariotikikikikikikikikikikikikikikikika, a
    # kritikikikikikikikikikikikikikikikikika, a
    # dodekanisiakikikikikikikikikikikikikikikika, a
    # kykladiotikikikikikikikikikikikikikikikika, an
    # eptanisiakikikikikikikikikikikikikikikika, a
    # peloponnisiakikikikikikikikikikikikikikikika, a
    # thessalikikikikikikikikikikikikikikikika, a
    # pidikhtikikikikikikikikikikikikikikikika, an
    # antikristikikikikikikikikikikikikikikikika, a
    # syrtakikikikikikikikikikikikikikikikika, a
    # karsilamadikikikikikikikikikikikikikikikika, a
    # nisiotikikikikikikikikikikikikikikikikika, an
    # hasapikikikikikikikikikikikikikikikikika, a
    # hasaposervikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikika, a
    # servikikikikikikikikikikikikikikikikikika, an
    # ikariotikikikikikikikikikikikikikikikikika, a
    # kritikikikikikikikikikikikikikikikikikika, a
    # dodekanisiakikikikikikikikikikikikikikikikika, a
    # kykladiotikikikikikikikikikikikikikikikikika, an
    # eptanisiakikikikikikikikikikikikikikikikika, a
    # peloponnisiakikikikikikikikikikikikikikikikika, a
    # thessalikikikikikikikikikikikikikikikikika, a
    # pidikhtikikikikikikikikikikikikikikikikika, an
    # antikristikikikikikikikikikikikikikikikikika, a
    # syrtakikikikikikikikikikikikikikikikikika, a
    # karsilamadikikikikikikikikikikikikikikikikika, a
    # nisiotikikikikikikikikikikikikikikikikikika, an
    # hasapikikikikikikikikikikikikikikikikikika, a
    # hasaposervikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikika,
    # an hasapikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikika,
    # an hasapikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikika,
    # an hasapikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"



def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_routing():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika():
    # Regression: a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # named no music object, so each
    # fell through to chat.
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    # Adjacent routing is preserved: an explicit media or code
    # object keeps its lead, support faults stay support, and
    # negated music verbs stay chat. Estrada stays out: it also
    # names a road or a venue.
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_next_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_following_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_subsequent_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_succeeding_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_ensuing_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_later_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_thereafter_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_subsequently_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_afterward_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_afterwards_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_then_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_thereupon_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_forthwith_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_straightaway_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_instantly_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_immediately_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_promptly_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_directly_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_swiftly_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_quickly_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_rapidly_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_speedily_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_hastily_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_briskly_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_fleetly_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_apace_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_posthaste_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_headlong_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_hurriedly_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

def test_music_precipitously_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_expeditiously_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_alacritously_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_instantaneously_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"


def test_music_snappily_ki_dance_forms_route_to_music():
    # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia,
    assert infer_route("compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("write a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("generate an ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("make a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("compose a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("write a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("generate an eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("make a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("compose a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("write a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("generate an antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("make a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("compose a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("write a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("generate an hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("make a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "music"
    assert infer_route("generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia video") == "video"
    assert infer_route("create a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia image") == "image"
    assert infer_route("write code to generate a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "coder"
    assert infer_route("help, my makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia app crashes") == "support"
    assert infer_route("track my order") == "support"
    assert infer_route("do not compose a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "chat"
    assert infer_route("never write a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia") == "chat"
    assert infer_route("compose a estrada") == "chat"
    assert infer_route("write a poem") == "chat"

