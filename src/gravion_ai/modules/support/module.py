"""SupportModule — the customer support bot (Piece 2).

The support module answers customer questions from the deployment's
own material: the company policy and facts that travel in the system
context (name + policy, built by config.system_context). It adds two
things of its own on top of the shared module path:

1. **Grounding rules.** A support addendum is appended to the system
   context: answer only from the material in context, never invent
   prices, timelines or policies, and say plainly when the answer is
   not in the material.

2. **Human escalation.** Some messages should never be answered by a
   bot. When the customer explicitly asks for a human (or a manager /
   supervisor / agent), the module does not call the model at all —
   it returns the escalation response immediately, so the handoff is
   deterministic and cannot be talked out of by the model.

Everything else follows the reference module's shape: manifest in,
`run(ctx, prompt)` out, model resolved by the Gravion registry
(Gravion Core serves support out of the box; Gravion Support is the
trained support specialist, and Gravion Omni serves support as part
of its full capability set).
"""

from __future__ import annotations

import re

from ...registry import ModuleContext, ModuleManifest

SUPPORT_ADDENDUM = """

# Support mode
You are handling customer support. Answer using only the company
policy and material in the context above. If the answer is not in
that material, say so plainly and offer to escalate to a human —
never invent prices, timelines, guarantees or policies. Be brief,
concrete and kind."""

# Phrases that mean "get me a person". Matched case-insensitively on
# word boundaries, so a phrase embedded in a longer word ("reagent",
# "managerial", "humane") never escalates a customer who never asked
# for a person. The list is deliberately narrow — it catches explicit
# requests for a human, not merely unhappy customers (the model, under
# the grounding rules, offers escalation for those).
ESCALATION_PHRASES = (
    "human",
    "real person",
    "actual person",
    "live person",
    "a person",
    "agent",
    "manager",
    "supervisor",
    "representative",
    "escalate",
    "escalation",
    "someone real",
    "talk to someone",
    "speak to someone",
    # "Speak with someone" asks for a person just as plainly
    # as "speak to someone"; with only the "to" forms listed,
    # the "with" request was answered by the bot instead of
    # handed over.
    "talk with someone",
    "speak with someone",
    "call me",
    # A callback asked for by its other verbs ("phone me
    # please", "ring me back") requests the same phone call
    # as "call me"; with only "call me" listed, those
    # customers were answered by the bot instead.
    "phone me",
    "ring me",
    # The callback asked for without the pronoun ("please
    # call back", "request a callback") and the handoff
    # asked for by its transfer verbs ("transfer me to
    # billing", "put me through") request the same person:
    # none of the phrases above matched, so the bot answered
    # customers who had asked for the team. The callback
    # number itself is a topic phrase below, not a request.
    "call back",
    "ring back",
    "a callback",
    "transfer me",
    "put me through",
    # The same request in Roman Hindi ("mujhe insaan se
    # baat karni hai" — I want to talk to a human): the
    # translation module covers Hinglish, so a Hinglish
    # customer asking for a person was answered by the bot
    # instead of handed over. A Hindi negator right after
    # the phrase ("insaan se baat nahi karni") cancels it
    # in _POSTPOSED_NEGATION_RE below.
    "insaan se baat",
    "aadmi se baat",
    # The same request without the talk verb ("insaan
    # chahiye" — I need a human; "kisi insaan ko bulao" —
    # call a human): with only the "se baat" forms listed,
    # those customers were answered by the bot instead.
    # The declined forms state no match ("insaan nahi
    # chahiye" breaks the phrase, and a trailing "nahi"
    # cancels it below).
    "insaan chahiye",
    "aadmi chahiye",
    "insaan ko bulao",
    "aadmi ko bulao",
    # The formal word for a person asks the same way
    # ("manushya chahiye"): with only insaan/aadmi listed,
    # that customer was answered by the bot instead.
    "manushya se baat",
    "manushya chahiye",
    # The callback asked for by its bare noun with a request
    # word ("callback please", "callback chahiye") and the
    # call asked for in Roman Hindi ("mujhe call karo",
    # "call kar do") request the same phone call as
    # "request a callback": only the "a callback" form
    # matched, so those customers were answered by the bot
    # instead of handed over. The callback number itself
    # stays a topic phrase above, and a Hindi negator after
    # the phrase ("callback nahi chahiye" breaks the phrase,
    # "call mat karo" never contains it) still declines.
    "callback please",
    "callback chahiye",
    "phone call please",
    "call karo",
    "call kar do",
    # The person asked for by the send verb ("insaan ko bhej
    # do" — send a human) and the formal word with the call
    # verb ("manushya ko bulao") request the same handoff as
    # the "ko bulao" forms above; with only those listed,
    # those customers were answered by the bot instead. A
    # following "nahi"/"mat" still cancels them below.
    "insaan ko bhej do",
    "aadmi ko bhej do",
    "manushya ko bulao",
    "manushya ko bhej do",
    # Talking to someone named only as "kisi" ("kisi se baat
    # karni hai" — I want to talk to someone) is the Hindi
    # form of "talk to someone" above, and a phone
    # conversation asked for directly ("phone par baat karni
    # hai") requests the same call as "call me": neither
    # matched, so the bot answered instead of handing over.
    # The declined forms ("kisi se baat nahi karni", "phone
    # par baat nahi karni") are cancelled by the postposed
    # Hindi negator below.
    "kisi se baat",
    "phone par baat",
    "call par baat",
)

ESCALATION_RESPONSE = (
    "Of course — I'm handing this over to a human on our support "
    "team. Your message has been passed on with its full context, so "
    "you won't need to explain it again. A person will follow up "
    "from here."
)

# When the model has no confident answer grounded in the company
# material, the provider falls back to echoing the customer
# ("[gravion-core] You said: ..."). A support bot must never send
# that echo: the grounding rules say to state plainly that the
# answer is not in the material and offer a human instead.
UNKNOWN_RESPONSE = (
    "I don't have that information in the material I can answer "
    "from, so I won't guess. I can hand this over to a human on "
    "our support team if you'd like."
)

_ECHO_FALLBACK_RE = re.compile(r"^\[[^\]]+\] You said: ", re.IGNORECASE)


_ESCALATION_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(phrase) for phrase in ESCALATION_PHRASES) + r")\b"
)

# "Human resources" is a support topic, not a request for a person:
# the phrase is removed before matching so an HR-policy question is
# answered from the grounding material instead of escalated. The
# same holds for compound phrases where an escalation word is part
# of a product or topic name ("password manager", "user agent",
# "human readable") rather than a request for a person.
_TOPIC_PHRASES_RE = re.compile(
    # The singular "human resource" names the same topic
    # ("human resource policy kya hai" escalated on the bare
    # word "human" while the plural stayed with the bot).
    r"\b(?:human resources|human resource|human readable|human error|human-like|"
    # "Human rights" and an "agent fee" name topics, not a
    # request for a person: both escalated a policy/price
    # question that the grounding material should answer. The
    # same holds for "human anatomy" and "human body"
    # questions, which escalated on the bare word "human".
    r"human rights|human anatomy|human body|"
    r"password manager|task manager|file manager|download manager|"
    r"user agent|ai agent|agent fee|agent fees|agent orange|"
    r"product manager|project manager|"
    r"account manager|travel agent|insurance agent|estate agent|"
    # An identity question ("are you human?", "am i talking
    # to a human?") asks what the bot is, not for a person:
    # it escalated on the bare word "human" while "are you a
    # robot?" stayed with the bot. A real request after it
    # ("are you human? get me a human") still escalates on
    # its own phrase.
    r"are you a human|are you human|is this a human|"
    r"am i talking to a human|"
    # A callback number is account data the grounding
    # material holds ("change my callback number"), not a
    # request for the call itself.
    r"sales representative|call ?back number|"
    # Drafting or sending an email to a manager names
    # the recipient of a writing task, not a request
    # for a person ("draft an email to my manager"
    # escalated on the bare word "manager" and lost
    # the writing help): the mail phrase is removed
    # before matching, while asking to talk to a
    # manager still escalates on its own phrase.
    r"(?:draft|write|compose|send) (?:an? )?(?:email|mail|message) to (?:my |the )?manager|"
    r"email (?:my |the )?manager|"
    # Asking for a manager's/supervisor's name or contact
    # detail names a topic the grounding material may hold
    # ("what is the manager's name", "manager ka number
    # kya hai" escalated on the bare role word), while
    # asking to talk to that person still escalates.
    r"(?:manager|supervisor|representative)(?:'s)? "
    r"(?:name|number|email|extension)|"
    r"(?:manager|supervisor) ka (?:naam|number|email))\b"
)

# "Call me <Name>" introduces the customer; it is not a request for
# a phone call. Matched on the original casing, before lowering.
# A lowercase name introduces the customer just the same ("call me
# priyanshu"), so the lowercase form is stripped too — unless the
# word after "call me" is a phone-request word ("call me about
# this", "call me tomorrow"), which keeps the escalation.
_CALL_ME_NAME_RE = re.compile(r"(?i:\bcall me) [A-Z][a-z]+\b")
_CALL_ME_LOWER_NAME_RE = re.compile(r"(?i:\bcall me) ([a-z]+)\b")
_CALL_ME_NON_NAMES = frozenset(
    {
        "about",
        "after",
        "again",
        "anytime",
        "asap",
        "at",
        "back",
        "before",
        "directly",
        "first",
        "if",
        "in",
        "later",
        "maybe",
        "next",
        "now",
        "on",
        "please",
        "sometime",
        "soon",
        "today",
        "tomorrow",
        "when",
    }
)


def _strip_call_me_name(prompt: str) -> str:
    text = _CALL_ME_NAME_RE.sub(" ", prompt)

    def _lower_repl(match: re.Match[str]) -> str:
        return " " if match.group(1) not in _CALL_ME_NON_NAMES else match.group(0)

    return _CALL_ME_LOWER_NAME_RE.sub(_lower_repl, text)

# A negated request ("do not escalate", "no human needed") asks for
# the opposite of escalation. A negator only cancels a match when it
# governs that match: it must sit in the same clause (commas break
# clauses too, so "I am not happy, get me a human" still escalates)
# and within the few words immediately before the escalation phrase
# ("please do not get me a human"). A distant negator earlier in the
# sentence ("I said no yesterday, please get a human") negates
# something else and must not suppress a real request.
# The Hindi negators govern the same way before the phrase
# ("nahi chahiye human", "mat karo escalate"): with only the
# English negators listed, a Hinglish customer declining a
# human in that order was handed over anyway. A comma still
# breaks the clause, so "nahi, human chahiye" escalates.
_NEGATOR_RE = re.compile(
    r"(?:\bno\b|\bnot\b|\bnever\b|\bwithout\b|\bnahi\b|\bnhi\b"
    r"|\bnahin\b|\bmat\b|n't\b)"
)
_CLAUSE_BREAKS = ".!?;,"
_NEGATION_WINDOW_WORDS = 4
# A negator can also follow the phrase it cancels ("a human is not
# needed", "human not needed"). It only cancels when it sits in
# the same clause right after the match and governs a
# needed/required word, so "I want a human, not a bot" and "a
# human not a bot" still escalate.
_POSTPOSED_NEGATION_RE = re.compile(
    r"\s*(?:(?:is|are|was|were)\s+)?(?:not|never)\s+"
    r"(?:needed|required|necessary|wanted)\b"
    r"|\s*(?:isn't|aren't|wasn't|weren't)\s+"
    r"(?:needed|required|necessary|wanted)\b"
    # Hindi negation follows the phrase it cancels
    # ("insaan se baat nahi karni", "human nahi chahiye",
    # "escalate mat karo"): without it a Hinglish customer
    # declining a human was handed over anyway. The negator
    # can sit one verb later ("call back karna mat" — do not
    # call back), so the "karna" form still cancels, while
    # "call back karna hai" states the request and escalates.
    r"|\s+(?:karna\s+)?(?:nahi|nhi|nahin|mat)\b"
    # The bare role word can carry the declined talk/call
    # frame after it ("manager se baat nahi karni",
    # "human se baat nahi karni", "manager ko mat bulao"):
    # the negator sits past "se baat"/"ko", so the forms
    # above never cancelled it and the customer was handed
    # over after declining. The affirmative frames state
    # no negator and still escalate.
    r"|\s+(?:se|par) baat (?:nahi|nhi|nahin|mat)\b"
    r"|\s+ko (?:mat|nahi|nhi|nahin)\b"
)


# A negator can govern the match through a transfer phrase
# ("do not connect me to a human", "don't put me through to
# an agent"): the negator sits five or more words before the
# person word, past the window above, yet it plainly cancels
# the request — those customers were handed over anyway. It
# only governs through the bridge when every word between
# the negator and the match is part of the transfer phrase
# itself, so "I do not know why but get me a human" (the
# negator governs "know") still escalates.
_TRANSFER_BRIDGE_WORDS = frozenset(
    {
        "a",
        "an",
        "connect",
        "directly",
        "ever",
        "get",
        "hand",
        "just",
        "me",
        "move",
        "need",
        "over",
        "pass",
        "please",
        "put",
        "really",
        "route",
        "send",
        "switch",
        "the",
        "through",
        "to",
        "transfer",
        "us",
        "with",
    }
)


def _is_negated(text: str, match_start: int, match_end: int) -> bool:
    clause_start = (
        max(text.rfind(break_char, 0, match_start) for break_char in _CLAUSE_BREAKS) + 1
    )
    words = text[clause_start:match_start].split()
    tail = " ".join(words[-_NEGATION_WINDOW_WORDS:])
    if bool(tail) and _NEGATOR_RE.search(tail) is not None:
        return True
    cleaned = [word.strip(".,!?;:\"'()") for word in words]
    for index in range(len(cleaned) - 1, -1, -1):
        word = cleaned[index]
        if word in (
            "no",
            "not",
            "never",
            "without",
            "nahi",
            "nhi",
            "nahin",
            "mat",
        ) or word.endswith("n't"):
            bridge = cleaned[index + 1 :]
            if bridge and all(part in _TRANSFER_BRIDGE_WORDS for part in bridge):
                return True
            break
    return _POSTPOSED_NEGATION_RE.match(text, match_end) is not None


# Asking to be put through to the team by its service name
# ("connect me with customer care", "talk to customer
# service", "get me an operator") requests a person just as
# plainly as "get me a human", yet none of the phrases above
# matched, so the bot answered a customer who had asked for
# the team. The transfer verb is required: a topic question
# naming the service ("what are your customer service
# hours?") states no request and stays with the bot.
# "Customer support" is the same service name ("talk to
# customer support"): with only care/service/team listed,
# that request was answered by the bot instead of handed
# over, while a topic question about it still states no
# request and stays with the bot.
_TEAM_REQUEST_RE = re.compile(
    r"\b(?:talk|speak|connect|transfer|chat|put me through)\b"
    r"[^.?!]*\b(?:customer care|customer service|customer support|support team"
    r"|technical support|tech support|sales team|billing team)\b"
    # A named department is the same human team ("talk to
    # sales", "connect me to billing"): with only the
    # support names listed, those customers were answered
    # by the bot instead of handed over. The transfer
    # preposition keeps a topic naming ("what does the
    # sales team do?") with the bot.
    r"|\b(?:talk|speak|connect|transfer|chat)\b"
    r"[^.?!]*\b(?:to|with) (?:sales|billing)\b"
    r"|\bget me an? operator\b"
    # The operator asked for without the "get me" frame
    # ("operator please", "i need an operator") requests
    # the same person.
    r"|\boperator please\b"
    r"|\b(?:need|want) an? operator\b"
    # The team named by its bare service word with a
    # transfer preposition ("connect me to support", "talk
    # to support") asks for the same handoff; the
    # preposition keeps the "chat support" topic phrase,
    # which states no request, with the bot.
    r"|\b(?:talk|speak|connect|transfer|chat)\b"
    r"[^.?!]*\b(?:to|with) support\b"
    # The same team request in Roman Hindi ("customer care se
    # baat karni hai", "support se baat karao") asks for the
    # team just as plainly; the "se baat" phrasing is the
    # request, so a topic naming of the service stays with
    # the bot, and a following "nahi" cancels it above.
    r"|\b(?:customer care|customer service|support team|support"
    r"|sales team|billing team|sales|billing|call centre"
    r"|call center|senior|executive|upar wale|help desk"
    # The team lead and the officer are the same human by
    # role ("team lead se baat karni hai", "officer se baat
    # karni hai" were answered by the bot); the "se baat"
    # phrasing is still the request, so naming either role
    # as a topic stays with the bot.
    r"|team lead|officer"
    # The officer named in Roman Hindi (adhikari) and the
    # operator asked for the same way ("kisi adhikari se
    # baat karao", "operator se baat karao") request the
    # same human; with only the English role names listed,
    # those customers were answered by the bot. Naming
    # either as a topic ("adhikari ka number kya hai",
    # "operator manual kahan hai") states no request.
    r"|adhikari|operator"
    r"|complaint department|complaints department) se baat\b"
    # The senior asked for by the call/send verbs ("senior ko
    # bulao", "senior ko bhej do") and the team named as its
    # person with a request word ("customer care wala
    # chahiye", "support wala chahiye") request the same
    # handoff as the "se baat" forms above; the request word
    # is required, so a topic naming ("customer care wala
    # number kya hai") stays with the bot. The executive is
    # the same person by role ("executive se connect karo",
    # "executive ko bulao" were answered by the bot), while
    # an "executive summary" topic states no request.
    r"|\b(?:senior|executive) ko (?:bulao|bhej do)\b"
    r"|\bexecutive se connect\b"
    # The team lead and officer asked for by the same verbs
    # ("team lead se connect karo", "officer ko bulao")
    # request the same handoff.
    r"|\b(?:team lead|officer) ko (?:bulao|bhej do)\b"
    r"|\b(?:team lead|officer) se connect\b"
    r"|\b(?:adhikari|operator) ko (?:bulao|bhej do)\b"
    r"|\b(?:adhikari|operator) se connect\b"
    # The team itself asked for with the same connect verb
    # ("mujhe support team se connect karo", "customer care
    # se connect karo", "help desk se connect karo") requests
    # the same handoff as the role forms above; with only
    # "se baat" and the named roles listed, those customers
    # were answered by the bot (echoed) instead of handed
    # over. The request verb is required, so a how-to topic
    # ("support se connect kaise hota hai") and the declined
    # form ("support se connect nahi karna") stay with the bot.
    r"|\b(?:customer care|customer service|customer support"
    r"|support team|technical support|tech support|sales team"
    r"|billing team|help desk|call centre|call center|support"
    r"|senior) se connect (?:karo|karao|kar do|karwao)\b"
    r"|\b(?:customer care|customer service|customer support"
    r"|support|help desk) wala chahiye\b"
    # The handoff asked for by its Roman Hindi transfer and
    # phone verbs ("call transfer karo", "support team ko
    # phone karo") and the person named by the everyday word
    # banda ("kisi bande se baat karao") request the same
    # human; none of the phrases above matched, so the bot
    # answered instead. The request verb is required, so a
    # how-to topic ("call transfer kaise hota hai"), a phone
    # number ask and a declined form stay with the bot.
    r"|\bcall transfer (?:karo|karao|kar do|karwao)\b"
    r"|\b(?:customer care|customer service|customer support"
    r"|support team|technical support|tech support|sales team"
    r"|billing team|help desk|support|senior) ko phone"
    r" (?:karo|karao|kar do|karwao)\b"
    # The same phone request with the lagao verb and the
    # officer named by role ("senior officer ko phone
    # lagao", "adhikari ko phone lagao") requests the same
    # human; with only the karo verbs and team names
    # listed, those customers were answered by the bot.
    r"|\b(?:customer care|customer service|customer support"
    r"|support team|technical support|tech support|sales team"
    r"|billing team|help desk|support|senior|officer|adhikari"
    r"|operator|team lead|executive) ko phone"
    r" (?:lagao|lagwao|laga do)\b"
    r"|\b(?:officer|adhikari|operator|team lead|executive) ko phone"
    r" (?:karo|karao|kar do|karwao)\b"
    r"|\b(?:kisi )?(?:bande|banda) se baat\b"
    # The call centre named in English with its transfer verb
    # ("talk to the call centre") is the same human team.
    r"|\b(?:talk|speak|connect|transfer|chat)\b"
    r"[^.?!]*\bcall (?:centre|center)\b"
    # A live-chat request with its transfer verb ("connect to
    # live chat", "start live chat") asks for the human chat
    # channel; the verb is required, so "how does live chat
    # work?" stays with the bot.
    r"|\b(?:connect|start|open|begin|switch|transfer)\b[^.?!]*\blive chat\b"
    r"|\blive chat please\b"
    # The helpline is the same human team by its phone name
    # ("talk to the helpline", "helpline par baat karao",
    # "helpline se connect karo"): with only the service and
    # role names above listed, those customers were answered
    # by the bot instead of handed over. The request verb is
    # required, so naming it as a topic ("helpline number
    # kya hai", "what are the helpline hours") states no
    # request and stays with the bot, and a following "nahi"
    # cancels the Roman Hindi forms above.
    r"|\b(?:talk|speak|connect|transfer|chat)\b"
    r"[^.?!]*\bhelpline\b"
    r"|\bhelpline (?:par|se) baat\b"
    r"|\bhelpline se connect (?:karo|karao|kar do|karwao)\b"
)


# Rejecting the bot asks for a person by elimination ("i
# don't want a bot", "no bots please", "bot nahi chahiye",
# "bot se baat nahi karni"): none of the phrases above
# matched, so the bot kept answering a customer who had
# refused it. The identity question ("are you a bot?") and
# the bot-accepting form ("bot se hi baat karni hai") state
# no rejection and stay with the bot.
_BOT_REJECTION_RE = re.compile(
    r"\b(?:do not|don't|dont) want (?:a |the |any )?bots?\b"
    r"|\bno bots?\b"
    r"|\bbot nahi chahiye\b"
    r"|\bbot se baat nahi\b"
)


def needs_human(prompt: str) -> bool:
    """True when the customer explicitly asks for a human."""
    text = _strip_call_me_name(prompt)
    text = _TOPIC_PHRASES_RE.sub(" ", text.lower())
    for match in _ESCALATION_RE.finditer(text):
        if _is_negated(text, match.start(), match.end()):
            continue
        return True
    for match in _TEAM_REQUEST_RE.finditer(text):
        if _is_negated(text, match.start(), match.end()):
            continue
        return True
    if _BOT_REJECTION_RE.search(text):
        return True
    return False


class SupportModule:
    def __init__(self, manifest: ModuleManifest):
        self.manifest = manifest

    def run(self, ctx: ModuleContext, prompt: str) -> str:
        if needs_human(prompt):
            return ESCALATION_RESPONSE
        messages = [
            {"role": "system", "content": ctx.system_context + SUPPORT_ADDENDUM},
            {"role": "user", "content": prompt},
        ]
        out = ctx.provider.complete(messages, model=ctx.model)
        if _ECHO_FALLBACK_RE.match(out.strip()):
            return UNKNOWN_RESPONSE
        return out
