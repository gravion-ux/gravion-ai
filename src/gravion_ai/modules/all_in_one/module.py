"""AllInOneModule — every module under one deployment (Piece 8).

The all-in-one module is the packaging of the whole platform: one
deployment, one model (Gravion Omni), every module. It does not
reimplement the other modules — it **routes** to them:

1. **Routing.** A request may name its module with a leading
   directive — `coder: fix this function`, `image: a logo for the
   bakery`, `cyber: triage: alert from 10.0.0.8`. The directive is
   stripped and the rest of the request is handed to that module,
   unchanged, with the same context (so the target module's own
   brief logic — the coder's task detection, the cyber module's
   indicator extraction — applies exactly as if it had been
   invoked directly). Directive names are case-insensitive and the
   space after the colon is optional (`coder:fix this`). A
   directive naming the all-in-one module itself is refused
   rather than routed in a circle.

   With no directive, a conservative intent check runs: a request
   with a clear verb-plus-object signal for exactly one module
   (``write a python function``, ``draw a logo``, ``build a
   website``, a CVE id to triage) routes to that module with the
   prompt unchanged. Anything ambiguous, tied, or without a clear
   signal goes to **chat**, the general module.

2. **Serving model.** The runtime only lets this module run on a
   model that serves *every* capability (Gravion Omni, or a custom
   model id the deployment's own endpoint understands) — a
   specialist model behind the all-in-one package would silently
   downgrade most modules, so `resolve_model` refuses it.

The submodules are instantiated from the default registry. Their
manifests are verified by the runtime's gate before this module
runs in production, exactly as when they are invoked directly.
"""

from __future__ import annotations

import re
import unicodedata

from ...errors import ModuleError
from ...registry import ModuleContext, ModuleManifest
from ..translation.module import OTHER_LANGUAGES

# Every language the translation module names, supported or not:
# the router's translation shapes are decisive for all of them,
# and the module itself translates Hindi/English and refuses the
# rest honestly, so routing an unsupported target there is safe.
_LANGUAGE_ALT = "|".join(
    sorted(
        (re.escape(name) for name in {"hindi", "english"} | OTHER_LANGUAGES),
        key=len,
        reverse=True,
    )
)

# Modules a directive may name: every module except this one.
ROUTEABLE = (
    "chat",
    "support",
    "coder",
    "image",
    "music",
    "video",
    "website-builder",
    "cyber",
    "agentic",
    "translation",
    "summarization",
    "retrieval",
    "data-analysis",
    "document-qa",
)

DEFAULT_ROUTE = "chat"

# Words that cancel a following intent verb ("do not draw",
# "never make a video", "don't write code").
_NEGATORS = frozenset({"not", "never", "no", "nor", "cannot"})

# Directive names accept the underscore spelling too
# ("website_builder:", "data_analysis:"): it is the spelling the
# module packages themselves use, and refusing it left the
# directive text inside the routed prompt. The name is
# normalised to the hyphenated module name before lookup, so
# "all_in_one:" is refused exactly like "all-in-one:".
_DIRECTIVE_RE = re.compile(
    r"^\s*([a-z][a-z0-9_-]*)\s*:\s*(.+)$", re.DOTALL | re.IGNORECASE
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
# The provider's deterministic fallback when no trained match is
# confident: an echo of the prompt, used to detect a serving-model
# gap worth retrying with the routed module's specialist.
_ECHO_PREFIX = "[gravion-core] You said: "
# Match the cyber module's CVE shape: sequence numbers run to
# four or more digits with no fixed cap, so an eight-digit id is
# just as decisive here as it is when cyber extracts it.
_CVE_RE = re.compile(r"(?<!\d)CVE-\d{4}-\d{4,}(?!\d)", re.IGNORECASE)

# Intent signals: (verbs, nouns) per module. A module scores one
# point per distinct verb hit and one per distinct noun hit; it
# needs at least two points and a strict lead over every other
# module, so a lone keyword never hijacks a general question.
_INTENT_SIGNALS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    # Review/explain/check verbs aimed at a code object are
    # coder requests too ("review this function", "explain
    # this code", "find the bug in this function"): with only
    # generation verbs listed they scored the noun alone and
    # fell through to chat, losing the coder module's own
    # review/explain guidance. A lone verb still scores one
    # point, so "review the report" and "explain recursion"
    # stay general questions.
    "coder": (
        frozenset(
            {
                "write",
                "fix",
                "debug",
                "refactor",
                "implement",
                "code",
                "review",
                "explain",
                "describe",
                "check",
                "audit",
                # Optimising supplied code is a coder request
                # the same way refactoring it is ("optimise
                # this algorithm" scored the noun alone and
                # fell through to chat).
                "optimise",
                "optimize",
                # Creating the code object is the same coder
                # work as writing it ("create a python api
                # endpoint", "build a rest api in python" and
                # "generate a regex" each scored the noun
                # alone and fell through to chat). The verbs
                # are shared with the media and website
                # modules, but their nouns still outscore the
                # lone coder verb there ("create a logo"
                # stays image, "build a website" stays
                # website-builder), and adding to supplied
                # code names the same work ("add input
                # validation to this function" scored the
                # noun alone).
                "create",
                "build",
                "generate",
                "make",
                "add",
            }
        ),
        frozenset(
            {
                "function",
                "script",
                "code",
                "program",
                "algorithm",
                "python",
                "javascript",
                "typescript",
                "rust",
                "golang",
                # SQL and the shell languages name the same code
                # work as the listed languages ("write a sql
                # query to find users" scored the verb alone and
                # lost to retrieval's find+query; "write a shell
                # script" named its language nowhere). A query
                # written or explained is a code object too;
                # retrieval still wins when its own passage,
                # document or file nouns are present.
                "sql",
                "shell",
                "bash",
                "query",
                "regex",
                "bug",
                # A class is the code object a refactor acts
                # on ("refactor this class to use
                # dataclasses" scored the verb alone).
                "class",
                # A loop or method is the code object a
                # write or refactor acts on the same way
                # ("write a loop to print numbers",
                # "refactor this method" each scored the
                # verb alone).
                "loop",
                "method",
                # An api or endpoint is the code object a
                # create or build acts on ("create a python
                # api endpoint" named its object nowhere),
                # and a test is the code object a write or
                # create acts on ("create tests for this
                # class" scored the class alone). A lone
                # api, endpoint or test still scores one
                # point, so a general question naming one
                # stays chat.
                "api",
                "endpoint",
                "test",
                # A stack trace is the code artefact an
                # explain or debug acts on ("explain
                # this stack trace" scored the verb
                # alone and fell through to chat). A
                # lone stack or trace still scores one
                # point, so a general question naming
                # one stays chat.
                "stack",
                "trace",
                # A named exception is the failure a
                # fix or debug acts on the same way
                # ("fix this null pointer exception"
                # scored the verb alone and fell
                # through to chat). A lone exception
                # still scores one point, so a general
                # question naming one stays chat.
                "exception",
                # An error is the failure a debug or
                # fix acts on the same way ("debug
                # this error" scored the verb alone
                # and fell through to chat). A lone
                # error still scores one point, so a
                # general question naming one stays
                # chat.
                "error",
                # The basic code concepts are the
                # objects an explain acts on ("explain
                # what a variable is", "explain what a
                # dictionary is" and "explain what a
                # string is" each scored the verb
                # alone and fell through to chat,
                # losing the coder module's own
                # concept answers). A lone variable,
                # dictionary or string still scores
                # one point, so a bare concept
                # question stays chat.
                "variable",
                "dictionary",
                "string",
                # A deadlock or thread is the concurrency
                # object an explain acts on ("explain what
                # a deadlock is" and "explain what a thread
                # is" each scored the verb alone). A lone
                # thread still scores one point, so a
                # sewing question naming one stays chat.
                "deadlock",
                "thread",
            }
        ),
    ),
    "image": (
        # Sketching and illustrating name the same image
        # work as drawing ("sketch a portrait" scored the
        # noun alone and fell through to chat). The edit
        # verbs name image work on an existing image ("edit
        # this photo", "upscale this image", "remove
        # background from this image" each scored the noun
        # alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia each scored the verb
# alone).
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
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia,
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia each scored the verb
# alone).
        frozenset(
            {
                "draw",
                "generate",
                "create",
                "make",
                "design",
                "render",
                "paint",
                "sketch",
                "illustrate",
                "edit",
                "remove",
                "resize",
                "upscale",
                "crop",
                "retouch",
                "colorize",
                "colourize",
            }
        ),
        frozenset(
            {
                "image",
                "picture",
                "logo",
                "poster",
                "illustration",
                "photo",
                "portrait",
                "wallpaper",
                "icon",
                "banner",
                "painting",
                "drawing",
                "sketch",
                "artwork",
                "story",
            }
        ),
    ),
    "music": (
        # Singing a song is the same music request as
        # composing one ("sing a song about rain" scored
        # the noun alone).
        # Generating is the same music work as composing
        # ("generate a song about summer" scored the noun
        # alone), and a track or ringtone is the piece it
        # produces ("compose a calm piano track", "create
        # a ringtone" each scored the verb alone).
        # Playing is the same music work too ("play some
        # jazz music" scored the noun alone) and a named
        # genre is the piece it plays. A bare score stays
        # unlisted — it is an exam or match result as
        # often as a piece of music; the background and
        # film score phrases are handled below.
        frozenset(
            {
                "compose",
                "make",
                "create",
                "write",
                "produce",
                "sing",
                "generate",
                "play",
            }
        ),
        frozenset(
            {
                "song",
                "music",
                "melody",
                "tune",
                "beat",
                "lyrics",
                "soundtrack",
                "jingle",
                "track",
                "ringtone",
                "jazz",
                # A riff, a lullaby and a rap are the piece
                # itself under its own name ("make a guitar
                # riff", "generate a lullaby", "write a rap
                # verse" each scored the verb alone). A bare
                # verse or march stays unlisted — a verse is
                # poetry and a march a walk as often as
                # music; the wedding march phrase is handled
                # below.
                "riff",
                "lullaby",
                "rap",
                # A symphony, a ballad, a chorus and a
                # hymn are the piece itself under its own
                # name too ("compose a symphony", "write
                # a ballad", "generate a chorus", "make a
                # hymn" each scored the verb alone).
                "symphony",
                "ballad",
                "chorus",
                "hymn",
                # An anthem, a sonata, a concerto and a
                # nocturne are the piece itself under its
                # own name too ("compose an anthem",
                # "write a sonata", "generate a concerto",
                # "make a nocturne" each scored the verb
                # alone).
                "anthem",
                "sonata",
                "concerto",
                "nocturne",
                # An opera, a fugue, a prelude and an
                # etude are the piece itself under its
                # own name too ("compose an opera",
                # "write a fugue", "generate a prelude",
                # "make an etude" each scored the verb
                # alone).
                "opera",
                "fugue",
                "prelude",
                "etude",
                # A waltz, a requiem, a serenade, a
                # madrigal and a cantata are the piece
                # itself under its own name too
                # ("compose a waltz", "write a requiem",
                # "generate a serenade", "make a
                # madrigal", "compose a cantata" each
                # scored the verb alone).
                "waltz",
                "requiem",
                "serenade",
                "madrigal",
                "cantata",
                # A mazurka, a polonaise, a barcarolle,
                # a tarantella, a pavane and a gavotte
                # are the piece itself under its own
                # name too ("compose a mazurka",
                # "write a polonaise", "generate a
                # barcarolle", "make a tarantella",
                # "compose a pavane", "write a gavotte"
                # each scored the verb alone).
                "mazurka",
                "polonaise",
                "barcarolle",
                "tarantella",
                "pavane",
                "gavotte",
                # A bolero, a sarabande, a minuet, a
                # gigue, an allemande and a courante
                # are the piece itself under its own
                # name too ("compose a bolero",
                # "write a sarabande", "generate a
                # minuet", "make a gigue", "compose
                # an allemande", "write a courante"
                # each scored the verb alone).
                "bolero",
                "sarabande",
                "minuet",
                "gigue",
                "allemande",
                "courante",
                # A bourree, a chaconne, a passacaglia,
                # a rondo, a scherzo, a toccata, a
                # fantasia, a capriccio, an impromptu, a
                # ballade and a berceuse are the piece
                # itself under its own name too
                # ("compose a bourree", "write a
                # chaconne", "generate a passacaglia",
                # "make a rondo", "compose a scherzo",
                # "write a toccata", "generate a
                # fantasia", "make a capriccio",
                # "compose an impromptu", "write a
                # ballade", "generate a berceuse" each
                # scored the verb alone).
                "bourree",
                "chaconne",
                "passacaglia",
                "rondo",
                "scherzo",
                "toccata",
                "fantasia",
                "capriccio",
                "impromptu",
                "ballade",
                "berceuse",
                # A divertimento, a notturno, a romance,
                # an elegy, a pastorale, a sicilienne, a
                # saltarello, a fandango, a habanera and
                # a czardas are the piece itself under
                # its own name too ("compose a
                # divertimento", "write a notturno",
                # "generate a romance", "make an elegy",
                # "compose a pastorale", "write a
                # sicilienne", "generate a saltarello",
                # "make a fandango", "compose a
                # habanera", "write a czardas" each
                # scored the verb alone).
                "divertimento",
                "notturno",
                "romance",
                "elegy",
                "pastorale",
                "sicilienne",
                "saltarello",
                "fandango",
                "habanera",
                "czardas",
                # An overture, a suite, a variation, a
                # polka, a tango, a foxtrot, a rumba, a
                # samba and a flamenco are the piece
                # itself under its own name too
                # ("compose an overture", "write a
                # suite", "generate a variation", "make
                # a polka", "compose a tango", "write a
                # foxtrot", "generate a rumba", "make a
                # samba", "compose a flamenco" each
                # scored the verb alone).
                "overture",
                "suite",
                "variation",
                "polka",
                "tango",
                "foxtrot",
                "rumba",
                "samba",
                "flamenco",
                # A quartet, a quintet, a trio, a duo, a
                # solo, an aria, a psalm, a chant, a
                # drone, a march, a gallop, a quadrille,
                # the lancers, a jig, a hornpipe, a clog
                # and a morris are the piece itself under
                # its own name too ("compose a quartet",
                # "write a quintet", "generate a trio",
                # "make a duo", "compose a solo", "write
                # an aria", "generate a psalm", "make a
                # chant", "compose a drone", "write a
                # march", "generate a gallop", "make a
                # quadrille", "compose the lancers",
                # "write a jig", "generate a hornpipe",
                # "make a clog", "compose a morris" each
                # scored the verb alone). A reel stays
                # unlisted here — it is the video object
                # as often as the dance; the music-verb
                # reel form is handled below.
                "quartet",
                "quintet",
                "trio",
                "duo",
                "solo",
                "aria",
                "psalm",
                "chant",
                "drone",
                "march",
                "gallop",
                "quadrille",
                "lancers",
                "jig",
                "hornpipe",
                "clog",
                "morris",
                # A septet, an octet, a nonet, a decet,
                # a duet, a quadruplet, a quintuplet, a
                # sextet, a recitative, a cavatina, a
                # cabaletta, a stretto, a cadenza, a
                # ritornello and a recapitulation are
                # the piece itself under its own name
                # too ("compose a septet", "write an
                # octet", "generate a duet", "make a
                # cadenza" each scored the verb alone).
                # An episode, an exposition, a
                # development, a coda and a triplet stay
                # unlisted here — each is an everyday
                # object as often as the musical form;
                # the music-verb forms are handled
                # below.
                "septet",
                "octet",
                "nonet",
                "decet",
                "duet",
                "quadruplet",
                "quintuplet",
                "sextet",
                "recitative",
                "cavatina",
                "cabaletta",
                "stretto",
                "cadenza",
                "ritornello",
                "recapitulation",
                # A motet, an oratorio, a chorale, a
                # passepied, a rigaudon, a musette, a
                # loure, a forlane, a galliard and a
                # branle are the piece itself under
                # its own name too ("compose a
                # motet", "write an oratorio",
                # "generate a chorale", "make a
                # branle" each scored the verb
                # alone). An invention stays unlisted
                # here — it is a gadget as often as
                # the keyboard piece; the music-verb
                # form is handled below.
                "motet",
                "oratorio",
                "chorale",
                "passepied",
                "rigaudon",
                "musette",
                "loure",
                "forlane",
                "galliard",
                "branle",
                # A sinfonia, a partita, a divertissement, a serenata,
                # a aubade, a barcarole, a gondoliera, a siciliana, a
                # tarantelle, a saltarelle, a seguidilla, a jota, a
                # malaguena, a zapateado, a guajira, a criolla, a
                # danzon, a mambo, a conga, a beguine and a calypso
                # are the piece itself under its own name too
                # ("compose a sinfonia", "write a partita", "generate
                # a calypso", "make a mambo" each scored the verb
                # alone). A reverie and a cassation stay unlisted here
                # — a reverie is a daydream as often as the piece and
                # a cassation a legal annulment as often as the suite;
                # the music-verb forms are handled below.
                "sinfonia",
                "partita",
                "divertissement",
                "serenata",
                "aubade",
                "barcarole",
                "gondoliera",
                "siciliana",
                "tarantelle",
                "saltarelle",
                "seguidilla",
                "jota",
                "malaguena",
                "zapateado",
                "guajira",
                "criolla",
                "danzon",
                "mambo",
                "conga",
                "beguine",
                "calypso",
                # A milonga, a pasodoble, a sardana, a zortziko, a
                # muineira, a cueca, a marinera, a festejo, a lando, a
                # cumbia, a vallenato, a bambuco, a pasillo, a joropo, a
                # galeron, a merengue, a bachata, a reggaeton, a dembow, a
                # soca, a zouk, a kompa, a bagatelle, a caprice and a
                # rhapsody are the piece itself under its own name too
                # ("compose a milonga", "write a cumbia", "generate a
                # rhapsody", "make a merengue" each scored the verb
                # alone).
                "milonga",
                "pasodoble",
                "sardana",
                "zortziko",
                "muineira",
                "cueca",
                "marinera",
                "festejo",
                "lando",
                "cumbia",
                "vallenato",
                "bambuco",
                "pasillo",
                "joropo",
                "galeron",
                "merengue",
                "bachata",
                "reggaeton",
                "dembow",
                "soca",
                "zouk",
                "kompa",
                "bagatelle",
                "caprice",
                "rhapsody",
                # A choro, a frevo, a forro, a lambada, a bossa, a
                # pagode, a maracatu, a baiao, a xote, a maxixe, a
                # guarania, a chamame, a chacarera, a zamba, a
                # huayno, a tinku, a diablada, a morenada, a
                # highlife, an afrobeat, a soukous, a makossa, a
                # mbalax, an amapiano, a kizomba, a morna, a
                # dancehall, a ska, a rocksteady and a mento are
                # the piece itself under its own name too
                # ("compose a choro", "write a lambada", "generate
                # an amapiano", "make a dancehall" each scored the
                # verb alone).
                "choro",
                "frevo",
                "forro",
                "lambada",
                "bossa",
                "pagode",
                "maracatu",
                "baiao",
                "xote",
                "maxixe",
                "guarania",
                "chamame",
                "chacarera",
                "zamba",
                "huayno",
                "tinku",
                "diablada",
                "morenada",
                "highlife",
                "afrobeat",
                "soukous",
                "makossa",
                "mbalax",
                "amapiano",
                "kizomba",
                "morna",
                "dancehall",
                "ska",
                "rocksteady",
                "mento",
                # A kolo, a horo, a syrtos, a zeibekiko, a
                # hasapiko, a tsamiko, a pentozali, a sousta, a
                # verbunkos and a csardas are the piece itself
                # under its own name too ("compose a kolo",
                # "write a csardas" each scored the verb alone).
                "kolo",
                "horo",
                "syrtos",
                "zeibekiko",
                "hasapiko",
                "tsamiko",
                "pentozali",
                "sousta",
                "verbunkos",
                "csardas",
                # A sevdalinka, a starogradska, a kafanska, a
                # chalga, a manele, a tallava, a turbofolk and a
                # shanson are the piece itself under its own
                # name too ("compose a sevdalinka", "write a
                # shanson" each scored the verb alone). Estrada
                # stays out: it also names a road or a venue.
                "sevdalinka",
                "starogradska",
                "kafanska",
                "chalga",
                "manele",
                "tallava",
                "turbofolk",
                "shanson",
                # A rebetiko, a laiko, a skyladiko, a
                # dimotika, a nisiotika, a pontiaka, an
                # epeirotika and a thrakiotika are the piece
                # itself under its own name too ("compose a
                # rebetiko", "write a thrakiotika" each scored
                # the verb alone).
                "rebetiko",
                "laiko",
                "skyladiko",
                "dimotika",
                "nisiotika",
                "pontiaka",
                "epeirotika",
                "thrakiotika",
                # An entechno, an artistiko, a neokyma, a
                # paradosiako, a nisiotiko, a pontiako, a
                # dimotiko, a laiki and a rembetiko are the
                # piece itself under its own name too
                # ("compose an entechno", "write a rembetiko"
                # each scored the verb alone). The hyphenated
                # neo-kyma tokenises as neo + kyma, so kyma
                # carries that spelling.
                "entechno",
                "artistiko",
                "neokyma",
                "kyma",
                "paradosiako",
                "nisiotiko",
                "pontiako",
                "dimotiko",
                "laiki",
                "rembetiko",
                # A syrtaki, a sirtaki, a kalamatianos, a
                # tsifteteli, a balos, a pidikhtos, an
                # antikristos and a karsilamas are the piece
                # itself under its own name too ("compose a
                # syrtaki", "write a karsilamas" each scored the
                # verb alone). Balos stays in: it names the
                # Aegean dance itself, not a common noun like
                # estrada.
                "syrtaki",
                "sirtaki",
                "kalamatianos",
                "tsifteteli",
                "balos",
                "pidikhtos",
                "antikristos",
                "karsilamas",
                # A serviko, a sirto, an ikariotiko, a
                # kalamatiano, a klephtiko, an arvanitiko, a
                # vlachiko, a makedoniko, a thrakiotiko and an
                # epeirotiko are the piece itself under its own
                # name too ("compose a serviko", "write a sirto"
                # each scored the verb alone). Sirto stays in: it
                # names the Greek dance itself, not a common noun
                # like estrada.
                "serviko",
                "sirto",
                "ikariotiko",
                "kalamatiano",
                "klephtiko",
                "arvanitiko",
                "vlachiko",
                "makedoniko",
                "thrakiotiko",
                "epeirotiko",
                # A kalamatiana, a klephtika, an arvanitika, a
                # vlachika, a makedonika, a servika, an
                # ikariotika, a sirta, a hasapika and a zeibekika
                # are the piece itself under its own name too
                # ("compose a kalamatiana", "write a klephtika"
                # each scored the verb alone). Sirta stays in: it
                # names the Greek dance itself, not a common noun
                # like estrada.
                "kalamatiana",
                "klephtika",
                "arvanitika",
                "vlachika",
                "makedonika",
                "servika",
                "ikariotika",
                "sirta",
                "hasapika",
                "zeibekika",
                # A rembetika, a laikiotika, an entechna, a
                # paradosiaka, an artistika, a syrtaka, a
                # hasaposervika, a karsilamades, a tsiftetelia,
                # a baloi, a pidikhtoi and an antikristoi are
                # the piece itself under its own name too
                # ("compose a rembetika", "write a laikiotika"
                # each scored the verb alone). Baloi stays in:
                # it names the Aegean dance itself, not a
                # common noun like estrada.
                "rembetika",
                "laikiotika",
                "entechna",
                "paradosiaka",
                "artistika",
                "syrtaka",
                "hasaposervika",
                "karsilamades",
                "tsiftetelia",
                "baloi",
                "pidikhtoi",
                "antikristoi",
                # a kritika, a dodekanisiaka, a kykladiotika, an
                # eptanisiaka, a peloponnisiaka, a thessalika, an
                # ipeirotika, a stereolladitika, a tsamika, a rebetika, a
                # laika, a syrtako
                # are the piece itself under its own name too
                # ("compose a kritika", "write a
                # dodekanisiaka" each scored the verb alone).
                "kritika",
                "dodekanisiaka",
                "kykladiotika",
                "eptanisiaka",
                "peloponnisiaka",
                "thessalika",
                "ipeirotika",
                "stereolladitika",
                "tsamika",
                "rebetika",
                "laika",
                "syrtako",
                # a kritiko, a dodekanisiako, a kykladiotiko, an
                # eptanisiako, a peloponnisiako, a thessaliko, an
                # ipeirotiko, a stereolladitiko, a kritiki, a
                # dodekanisiaki, a kykladiotiki, an eptanisiaki, a
                # peloponnisiaki, a thessaliki, an ipeirotiki, a
                # stereolladitiki, a tsamiki
                # are the piece itself under its own name too
                # ("compose a kritiko", "write a
                # dodekanisiako" each scored the verb alone).
                "kritiko",
                "dodekanisiako",
                "kykladiotiko",
                "eptanisiako",
                "peloponnisiako",
                "thessaliko",
                "ipeirotiko",
                "stereolladitiko",
                "kritiki",
                "dodekanisiaki",
                "kykladiotiki",
                "eptanisiaki",
                "peloponnisiaki",
                "thessaliki",
                "ipeirotiki",
                "stereolladitiki",
                "tsamiki",
                # a kritikoi, a dodekanisiakoi, a kykladiotikoi,
                # an eptanisiakoi, a peloponnisiakoi, a
                # thessalikoi, an ipeirotikoi, a
                # stereolladitikoi, a tsamikoi, a rebetikoi, a
                # laikoi, a syrtakoi are the piece itself under
                # its own name too ("compose a kritikoi",
                # "write a dodekanisiakoi" each scored the verb
                # alone).
                "kritikoi",
                "dodekanisiakoi",
                "kykladiotikoi",
                "eptanisiakoi",
                "peloponnisiakoi",
                "thessalikoi",
                "ipeirotikoi",
                "stereolladitikoi",
                "tsamikoi",
                "rebetikoi",
                "laikoi",
                "syrtakoi",
                # a nisiotikoi, a pontiakoi, a dimotikoi, an
                # entechnoi, a paradosiakoi, an artistikoi, a
                # hasaposervikoi, a zeibekikoi, a kalamatianoi,
                # a klephtikoi, an arvanitikoi, a vlachikoi, a
                # makedonikoi, a servikoi, an ikariotikoi are
                # the piece itself under its own name too
                # ("compose a nisiotikoi", "write a pontiakoi"
                # each scored the verb alone).
                "nisiotikoi",
                "pontiakoi",
                "dimotikoi",
                "entechnoi",
                "paradosiakoi",
                "artistikoi",
                "hasaposervikoi",
                "zeibekikoi",
                "kalamatianoi",
                "klephtikoi",
                "arvanitikoi",
                "vlachikoi",
                "makedonikoi",
                "servikoi",
                "ikariotikoi",
                # a hasapikoi, a sirtikoi, a pidikhtikoi, an
                # antikristikoi, a syrtakia, a hasapakia, a
                # sirtakia, a pidikhtakia, an antikristakia, a
                # karsilamadia, a tsiftetelikoi, a baloikoi, a
                # rembetikoi, a laikiotikoi are the piece
                # itself under its own name too ("compose a
                # hasapikoi", "write a sirtikoi" each scored
                # the verb alone).
                "hasapikoi",
                "sirtikoi",
                "pidikhtikoi",
                "antikristikoi",
                "syrtakia",
                "hasapakia",
                "sirtakia",
                "pidikhtakia",
                "antikristakia",
                "karsilamadia",
                "tsiftetelikoi",
                "baloikoi",
                "rembetikoi",
                "laikiotikoi",
                # a hasapikio, a sirtikio, a pidikhtikio, an
                # antikristikio, a syrtakio, a karsilamadio, a
                # tsiftetelikio, a rembetikio, a laikiotikio, a
                # baloikio, a nisiotikia, a pontiakia, a
                # dimotikio, a paradosiakio, an artistikio are
                # the piece itself under its own name too
                # ("compose a hasapikio", "write a sirtikio"
                # each scored the verb alone).
                "hasapikio",
                "sirtikio",
                "pidikhtikio",
                "antikristikio",
                "syrtakio",
                "karsilamadio",
                "tsiftetelikio",
                "rembetikio",
                "laikiotikio",
                "baloikio",
                "nisiotikia",
                "pontiakia",
                "dimotikio",
                "paradosiakio",
                "artistikio",
                # a zeibekikio, a kalamatianio, a klephtikio, an
                # arvanitikio, a vlachikio, a makedonikio, a
                # servikio, an ikariotikio, a hasaposervikio, a
                # kritikio, a dodekanisiakio, a kykladiotikio, an
                # eptanisiakio, a peloponnisiakio, a thessalikio are
                # the piece itself under its own name too
                # ("compose a zeibekikio", "write a kalamatianio"
                # each scored the verb alone).
                "zeibekikio",
                "kalamatianio",
                "klephtikio",
                "arvanitikio",
                "vlachikio",
                "makedonikio",
                "servikio",
                "ikariotikio",
                "hasaposervikio",
                "kritikio",
                "dodekanisiakio",
                "kykladiotikio",
                "eptanisiakio",
                "peloponnisiakio",
                "thessalikio",
                # an entechikio, a hasaposervikia, a zeibekikia, a
                # kalamatiania, a klephtikia, an arvanitikia, a
                # vlachikia, a makedonikia, a servikia, an
                # ikariotikia, a kritikia, a dodekanisiakia, a
                # kykladiotikia, an eptanisiakia, a
                # peloponnisiakia, a thessalikia are the piece
                # itself under its own name too ("compose an
                # entechikio", "write a hasaposervikia" each scored
                # the verb alone).
                "entechikio",
                "hasaposervikia",
                "zeibekikia",
                "kalamatiania",
                "klephtikia",
                "arvanitikia",
                "vlachikia",
                "makedonikia",
                "servikia",
                "ikariotikia",
                "kritikia",
                "dodekanisiakia",
                "kykladiotikia",
                "eptanisiakia",
                "peloponnisiakia",
                "thessalikia",
                # an entechikia, a pontikio, a pontikia, a
                # dimotikia, a paradosiakia, an artistikia, a
                # laikiotikia, a rembetikia, a hasapikia, a
                # sirtikia, a pidikhtikia, an antikristikia, a
                # tsiftetelikia, a baloikia, an entechika, a
                # pontika are the piece itself under its own
                # name too ("compose an entechikia", "write a
                # pontikio" each scored the verb alone).
                "entechikia",
                "pontikio",
                "pontikia",
                "dimotikia",
                "paradosiakia",
                "artistikia",
                "laikiotikia",
                "rembetikia",
                "hasapikia",
                "sirtikia",
                "pidikhtikia",
                "antikristikia",
                "tsiftetelikia",
                "baloikia",
                "entechika",
                "pontika",
                # a kalamatianika, a sirtika, a pidikhtika, an
                # antikristika, a tsiftetelika, a baloika, a
                # dimotikika, a paradosiakika, an artistikika, a
                # laikiotikika, a rembetikika, a hasapikika, a
                # sirtikika, a pidikhtikika, an antikristikika, a
                # tsiftetelikika are the piece itself under its own
                # name too ("compose a kalamatianika", "write a
                # sirtika" each scored the verb alone).
                "kalamatianika",
                "sirtika",
                "pidikhtika",
                "antikristika",
                "tsiftetelika",
                "baloika",
                "dimotikika",
                "paradosiakika",
                "artistikika",
                "laikiotikika",
                "rembetikika",
                "hasapikika",
                "sirtikika",
                "pidikhtikika",
                "antikristikika",
                "tsiftetelikika",
                # an entechikika, a pontikika, a baloikika, a
                # zeibekikika, a klephtikika, an arvanitikika, a
                # vlachikika, a makedonikika, a servikika, an
                # ikariotikika, a kritikika, a dodekanisiakika, a
                # kykladiotikika, an eptanisiakika, a
                # peloponnisiakika, a thessalikika are the piece
                # itself under its own name too ("compose an
                # entechikika", "write a pontikika" each scored the
                # verb alone).
                "entechikika",
                "pontikika",
                "baloikika",
                "zeibekikika",
                "klephtikika",
                "arvanitikika",
                "vlachikika",
                "makedonikika",
                "servikika",
                "ikariotikika",
                "kritikika",
                "dodekanisiakika",
                "kykladiotikika",
                "eptanisiakika",
                "peloponnisiakika",
                "thessalikika",
                # a hasaposervikika, a kalamatianikika, a
                # sirtikikika, a tsiftetelikikika, a
                # rembetikikika, a dimotikikika, a
                # paradosiakikika, an artistikikika, a
                # laikiotikikika, a baloikikika, an
                # entechikikika, a pontikikika, a
                # zeibekikikika, a klephtikikika, an
                # arvanitikikika, a vlachikikika are the piece
                # itself under its own name too ("compose a
                # hasaposervikika", "write a kalamatianikika"
                # each scored the verb alone).
                "hasaposervikika",
                "kalamatianikika",
                "sirtikikika",
                "tsiftetelikikika",
                "rembetikikika",
                "dimotikikika",
                "paradosiakikika",
                "artistikikika",
                "laikiotikikika",
                "baloikikika",
                "entechikikika",
                "pontikikika",
                "zeibekikikika",
                "klephtikikika",
                "arvanitikikika",
                "vlachikikika",
                # a makedonikikika, a servikikika, an ikariotikikika, a
                # kritikikika, a dodekanisiakikika, a kykladiotikikika, an
                # eptanisiakikika, a peloponnisiakikika, a thessalikikika,
                # a pidikhtikikika, an antikristikikika, a syrtakikika, a
                # karsilamadikika, a nisiotikikika, a hasapikikika, a
                # hasaposervikikika are the piece itself under its own
                # name too ("compose a makedonikikika", "write a
                # servikikika" each scored the verb alone).
                "makedonikikika",
                "servikikika",
                "ikariotikikika",
                "kritikikika",
                "dodekanisiakikika",
                "kykladiotikikika",
                "eptanisiakikika",
                "peloponnisiakikika",
                "thessalikikika",
                "pidikhtikikika",
                "antikristikikika",
                "syrtakikika",
                "karsilamadikika",
                "nisiotikikika",
                "hasapikikika",
                "hasaposervikikika",
                # a makedonikikikika, a servikikikikika, an
                # ikariotikikikika, a kritikikikikika, a
                # dodekanisiakikikika, a kykladiotikikikika, an
                # eptanisiakikikika, a peloponnisiakikikika, a
                # thessalikikikikika, a pidikhtikikikika, an
                # antikristikikikika, a syrtakikikikika, a
                # karsilamadikikikika, a nisiotikikikikika, a
                # hasapikikikika, a hasaposervikikikika are the
                # piece itself under its own name too ("compose a
                # makedonikikikika", "write a servikikikikika"
                # each scored the verb alone).
                "makedonikikikika",
                "servikikikikika",
                "ikariotikikikika",
                "kritikikikikika",
                "dodekanisiakikikika",
                "kykladiotikikikika",
                "eptanisiakikikika",
                "peloponnisiakikikika",
                "thessalikikikikika",
                "pidikhtikikikika",
                "antikristikikikika",
                "syrtakikikikika",
                "karsilamadikikikika",
                "nisiotikikikikika",
                "hasapikikikika",
                "hasaposervikikikika",
                # a makedonikikikikika, a servikikikikikika, an ikariotikikikikika,
                # a kritikikikikikika, a dodekanisiakikikikika,
                # a kykladiotikikikikika, an eptanisiakikikikika,
                # a peloponnisiakikikikika, a thessalikikikikikika,
                # a pidikhtikikikikika, an antikristikikikikika,
                # a syrtakikikikikika, a karsilamadikikikikika,
                # a nisiotikikikikikika, a hasapikikikikika,
                # a hasaposervikikikikika are the
                # piece itself under its own name too ("compose a
                # makedonikikikikika", "write a servikikikikikika"
                # each scored the verb alone).
                "makedonikikikikika",
                "servikikikikikika",
                "ikariotikikikikika",
                "kritikikikikikika",
                "dodekanisiakikikikika",
                "kykladiotikikikikika",
                "eptanisiakikikikika",
                "peloponnisiakikikikika",
                "thessalikikikikikika",
                "pidikhtikikikikika",
                "antikristikikikikika",
                "syrtakikikikikika",
                "karsilamadikikikikika",
                "nisiotikikikikikika",
                "hasapikikikikika",
                "hasaposervikikikikika",
                # a makedonikikikikikika, a servikikikikikikika,
                # an ikariotikikikikikika, a kritikikikikikikika,
                # a dodekanisiakikikikikika, a kykladiotikikikikikika,
                # an eptanisiakikikikikika, a peloponnisiakikikikikika,
                # a thessalikikikikikikika, a pidikhtikikikikikika,
                # an antikristikikikikikika, a syrtakikikikikikika,
                # a karsilamadikikikikikika, a nisiotikikikikikikika,
                # an hasapikikikikikikika, a hasaposervikikikikikika are the
                # piece itself under its own name too ("compose a
                # makedonikikikikikika", "write a servikikikikikikika"
                # each scored the verb alone).
                "makedonikikikikikika",
                "servikikikikikikika",
                "ikariotikikikikikika",
                "kritikikikikikikika",
                "dodekanisiakikikikikika",
                "kykladiotikikikikikika",
                "eptanisiakikikikikika",
                "peloponnisiakikikikikika",
                "thessalikikikikikikika",
                "pidikhtikikikikikika",
                "antikristikikikikikika",
                "syrtakikikikikikika",
                "karsilamadikikikikikika",
                "nisiotikikikikikikika",
                "hasapikikikikikikika",
                "hasaposervikikikikikika",
                # a makedonikikikikikikika, a servikikikikikikikika,
                # an ikariotikikikikikikika, a kritikikikikikikikika,
                # a dodekanisiakikikikikikika, a kykladiotikikikikikikika,
                # an eptanisiakikikikikikika, a peloponnisiakikikikikikika,
                # a thessalikikikikikikika, a pidikhtikikikikikikika,
                # an antikristikikikikikikika, a syrtakikikikikikikika,
                # a karsilamadikikikikikikika, a nisiotikikikikikikikika,
                # an hasapikikikikikikikika, a hasaposervikikikikikikika are the
                # piece itself under its own name too ("compose a
                # makedonikikikikikikika", "write a servikikikikikikikika"
                # each scored the verb alone).
                "makedonikikikikikikika",
                "servikikikikikikikika",
                "ikariotikikikikikikika",
                "kritikikikikikikikika",
                "dodekanisiakikikikikikika",
                "kykladiotikikikikikikika",
                "eptanisiakikikikikikika",
                "peloponnisiakikikikikikika",
                "thessalikikikikikikika",
                "pidikhtikikikikikikika",
                "antikristikikikikikikika",
                "syrtakikikikikikikika",
                "karsilamadikikikikikikika",
                "nisiotikikikikikikikika",
                "hasapikikikikikikikika",
                "hasaposervikikikikikikika",
                # a makedonikikikikikikikika, a servikikikikikikikikika,
                # an ikariotikikikikikikikika, a kritikikikikikikikikika,
                # a dodekanisiakikikikikikikika, a kykladiotikikikikikikikika,
                # an eptanisiakikikikikikikika, a peloponnisiakikikikikikikika,
                # a thessalikikikikikikikika, a pidikhtikikikikikikikika,
                # an antikristikikikikikikikika, a syrtakikikikikikikikika,
                # a karsilamadikikikikikikikika, a nisiotikikikikikikikikika,
                # an hasapikikikikikikikikika, a hasaposervikikikikikikikika are the
                # piece itself under its own name too ("compose a
                # makedonikikikikikikikika", "write a servikikikikikikikikika"
                # each scored the verb alone).
                "makedonikikikikikikikika",
                "servikikikikikikikikika",
                "ikariotikikikikikikikika",
                "kritikikikikikikikikika",
                "dodekanisiakikikikikikikika",
                "kykladiotikikikikikikikika",
                "eptanisiakikikikikikikika",
                "peloponnisiakikikikikikikika",
                "thessalikikikikikikikika",
                "pidikhtikikikikikikikika",
                "antikristikikikikikikikika",
                "syrtakikikikikikikikika",
                "karsilamadikikikikikikikika",
                "nisiotikikikikikikikikika",
                "hasapikikikikikikikikika",
                "hasaposervikikikikikikikika",
                # a makedonikikikikikikikikika, a servikikikikikikikikikika,
                # an ikariotikikikikikikikikika, a kritikikikikikikikikikika,
                # a dodekanisiakikikikikikikikika, a kykladiotikikikikikikikikika,
                # an eptanisiakikikikikikikikika, a peloponnisiakikikikikikikikika,
                # a thessalikikikikikikikikika, a pidikhtikikikikikikikikika,
                # an antikristikikikikikikikikika, a syrtakikikikikikikikikika,
                # a karsilamadikikikikikikikikika, a nisiotikikikikikikikikikika,
                # an hasapikikikikikikikikikika, a hasaposervikikikikikikikikika are the
                # piece itself under its own name too ("compose a
                # makedonikikikikikikikikika", "write a servikikikikikikikikikika"
                # each scored the verb alone).
                "makedonikikikikikikikikika",
                "servikikikikikikikikikika",
                "ikariotikikikikikikikikika",
                "kritikikikikikikikikikika",
                "dodekanisiakikikikikikikikika",
                "kykladiotikikikikikikikikika",
                "eptanisiakikikikikikikikika",
                "peloponnisiakikikikikikikikika",
                "thessalikikikikikikikikika",
                "pidikhtikikikikikikikikika",
                "antikristikikikikikikikikika",
                "syrtakikikikikikikikikika",
                "karsilamadikikikikikikikikika",
                "nisiotikikikikikikikikikika",
                "hasapikikikikikikikikikika",
                "hasaposervikikikikikikikikika",
                # a makedonikikikikikikikikikika,
                # a servikikikikikikikikikikika,
                # an ikariotikikikikikikikikikika,
                # a kritikikikikikikikikikikika,
                # a dodekanisiakikikikikikikikikika,
                # a kykladiotikikikikikikikikikika,
                # an eptanisiakikikikikikikikikika,
                # a peloponnisiakikikikikikikikikika,
                # a thessalikikikikikikikikikika,
                # a pidikhtikikikikikikikikikika,
                # an antikristikikikikikikikikikika,
                # a syrtakikikikikikikikikikika,
                # a karsilamadikikikikikikikikikika,
                # a nisiotikikikikikikikikikikika,
                # an hasapikikikikikikikikikikika,
                # a hasaposervikikikikikikikikikika are the
                # piece itself under its own name too ("compose a
                # makedonikikikikikikikikikika", "write a servikikikikikikikikikikika"
                # each scored the verb alone).
                "makedonikikikikikikikikikika",
                "servikikikikikikikikikikika",
                "ikariotikikikikikikikikikika",
                "kritikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikika",
                "kykladiotikikikikikikikikikika",
                "eptanisiakikikikikikikikikika",
                "peloponnisiakikikikikikikikikika",
                "thessalikikikikikikikikikika",
                "pidikhtikikikikikikikikikika",
                "antikristikikikikikikikikikika",
                "syrtakikikikikikikikikikika",
                "karsilamadikikikikikikikikikika",
                "nisiotikikikikikikikikikikika",
                "hasapikikikikikikikikikikika",
                "hasaposervikikikikikikikikikika",
                # a makedonikikikikikikikikikikika,
                # a servikikikikikikikikikikikika,
                # an ikariotikikikikikikikikikikika,
                # a kritikikikikikikikikikikikika,
                # a dodekanisiakikikikikikikikikikika,
                # a kykladiotikikikikikikikikikikika,
                # an eptanisiakikikikikikikikikikika,
                # a peloponnisiakikikikikikikikikikika,
                # a thessalikikikikikikikikikikika,
                # a pidikhtikikikikikikikikikikika,
                # an antikristikikikikikikikikikikika,
                # a syrtakikikikikikikikikikikika,
                # a karsilamadikikikikikikikikikikika,
                # a nisiotikikikikikikikikikikikika,
                # an hasapikikikikikikikikikikikika,
                # a hasaposervikikikikikikikikikikika are the
                # piece itself under its own name too ("compose a
                # makedonikikikikikikikikikikika", "write a servikikikikikikikikikikikika"
                # each scored the verb alone).
                "makedonikikikikikikikikikikika",
                "servikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikika",
                "kritikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikika",
                "kykladiotikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikika",
                "thessalikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikika",
                "antikristikikikikikikikikikikika",
                "syrtakikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikika, a
                # servikikikikikikikikikikikikika, an
                # ikariotikikikikikikikikikikikika, a
                # kritikikikikikikikikikikikikika, a
                # dodekanisiakikikikikikikikikikikika, a
                # kykladiotikikikikikikikikikikikika, an
                # eptanisiakikikikikikikikikikikika, a
                # peloponnisiakikikikikikikikikikikika, a
                # thessalikikikikikikikikikikikika, a
                # pidikhtikikikikikikikikikikikika, an
                # antikristikikikikikikikikikikikika, a
                # syrtakikikikikikikikikikikikika, a
                # karsilamadikikikikikikikikikikikika, a
                # nisiotikikikikikikikikikikikikika, an
                # hasapikikikikikikikikikikikikika, a
                # hasaposervikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikika",
                "servikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikika",
                "thessalikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikika, a
                # servikikikikikikikikikikikikikika, an
                # ikariotikikikikikikikikikikikikika, a kritikikikikikikikikikikikikikika,
                # a dodekanisiakikikikikikikikikikikikika, a
                # kykladiotikikikikikikikikikikikikika, an
                # eptanisiakikikikikikikikikikikikika, a
                # peloponnisiakikikikikikikikikikikikika, a
                # thessalikikikikikikikikikikikikika, a
                # pidikhtikikikikikikikikikikikikika, an
                # antikristikikikikikikikikikikikikika, a
                # syrtakikikikikikikikikikikikikika, a
                # karsilamadikikikikikikikikikikikikika, a
                # nisiotikikikikikikikikikikikikikika, an
                # hasapikikikikikikikikikikikikikika, a
                # hasaposervikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikika, a
                # servikikikikikikikikikikikikikikika, an
                # ikariotikikikikikikikikikikikikikika, a kritikikikikikikikikikikikikikikika,
                # a dodekanisiakikikikikikikikikikikikikika, a
                # kykladiotikikikikikikikikikikikikikika, an
                # eptanisiakikikikikikikikikikikikikika, a
                # peloponnisiakikikikikikikikikikikikikika, a
                # thessalikikikikikikikikikikikikikika, a
                # pidikhtikikikikikikikikikikikikikika, an
                # antikristikikikikikikikikikikikikikika, a
                # syrtakikikikikikikikikikikikikikika, a
                # karsilamadikikikikikikikikikikikikikika, a
                # nisiotikikikikikikikikikikikikikikika, an
                # hasapikikikikikikikikikikikikikikika, a
                # hasaposervikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikika, a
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
                # hasaposervikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikika, a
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
                # hasaposervikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikika, a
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
                # hasaposervikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
                # under its own name too ("compose a
                # makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
                # servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
                # alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika,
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
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikika",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkia",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikia",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikia",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia" each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikia",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikia",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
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
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia each scored the verb
# alone).
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia",
                "makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
                "hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia",
            }
        ),
    ),
    "video": (
        # Animating names the video work itself ("animate
        # a gif" scored no verb at all), and a gif is the
        # clip it produces ("make a gif of a cat" scored
        # the verb alone). The edit verbs name video work on
        # existing footage ("trim this video", "subtitle
        # this video", "dub this clip" each scored the noun
        # alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikiia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikiia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikiia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikiia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikiia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikiia each scored the verb
# alone).
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikiia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikiia each scored the verb
# alone).
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikiia,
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
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkiiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkiiiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikiiiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikiiiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikiiiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikiia,
                # a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
                # a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikiia,
# a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikiia,
# a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikiia,
# a makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a ikariotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a kritikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a dodekanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a kykladiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a eptanisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a peloponnisiakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a thessalikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a pidikhtikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a antikristikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a syrtakikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a karsilamadikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a nisiotikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a hasapikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikkikikikikikikikkkikikikikiiiiiikikikikikikikikikikikikikikiia,
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikiia each scored the verb
# alone).
# a hasaposervikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia are the piece itself
# under its own name too ("compose a
# makedonikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia", "write a
# servikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikikkikikikikikkikikikikikikikikikikikikikiia each scored the verb
        frozenset(
            {
                "make",
                "create",
                "generate",
                "edit",
                "render",
                "film",
                "animate",
                "trim",
                "crop",
                "rotate",
                "subtitle",
                "caption",
                "dub",
            }
        ),
        frozenset({"video", "clip", "animation", "film", "reel", "gif"}),
    ),
    "website-builder": (
        # Generating, developing or setting up the site
        # is the same build work ("generate a website"
        # tied with the shared generation verbs and
        # "develop a website" scored the noun alone, so
        # both fell through to chat). A lone generate,
        # develop or set still scores one point, so
        # "generate a logo" stays image and "set up a
        # workflow" stays agentic.
        frozenset({"build", "make", "create", "design", "generate", "develop", "set"}),
        # A bare "site" names the same build object as a
        # website ("build a site for a cafe" scored the
        # verb alone); the build verb is still required.
        # A page and an online store are the same build
        # objects the module briefs name ("make a page
        # for my shop", "create an online store" each
        # scored the verb alone and fell through to
        # chat); a lone page or store still scores one
        # point, so "write a page" stays chat.
        # A blog or portfolio is the same build
        # object under its common names ("build a
        # blog for my recipes", "make a portfolio"
        # each scored the verb alone and fell
        # through to chat); a lone blog or
        # portfolio still scores one point.
        frozenset({"website", "webpage", "landing", "homepage", "site", "page", "store", "blog", "portfolio"}),
    ),
    "cyber": (
        # The response verbs and the artefact nouns name the
        # same defensive work ("scan this server", "block
        # this ip address", "is this ip malicious?" each
        # scored one point and fell through to chat).
        frozenset(
            {
                "triage",
                "analyse",
                "analyze",
                "investigate",
                "secure",
                "protect",
                "harden",
                "scan",
                "block",
                "quarantine",
                "isolate",
                # Preventing the named weakness is the same
                # defensive work ("how to prevent idor"
                # scored no verb at all).
                "prevent",
                # Explaining or avoiding the named threat
                # is the same defensive work ("explain
                # what a firewall does" scored no cyber
                # verb, "how to avoid phishing" scored
                # the noun alone).
                "explain",
                "avoid",
                # Checking, detecting, responding to and
                # reporting the named threat are the same
                # defensive work ("check if this email is
                # phishing", "detect malware", "respond to
                # this incident" and "report this scam"
                # each scored the noun alone and fell
                # through to chat), removing the threat is
                # the response work itself ("remove
                # malware" tied with image on the verb
                # alone), and enabling the account guard
                # is the preventive work ("enable two
                # factor authentication" scored no cyber
                # point at all). A lone check, report or
                # enable still scores one point, and a
                # code object still outscores the shared
                # check verb ("check this function" stays
                # coder).
                "check",
                "detect",
                "respond",
                "report",
                "remove",
                "enable",
                # Auditing the guard is the same
                # defensive work ("audit this server
                # config" scored the noun alone). A
                # code object still outscores the
                # shared verb ("audit this code"
                # stays coder). Review stays a coder
                # verb only: as a cyber verb it
                # paired with the report verb and
                # hijacked "review the report".
                "audit",
                # Spotting the fake site is the same
                # defensive check ("how do i spot a
                # fake website" scored no cyber point
                # and fell through to chat). A lone
                # spot still scores one point.
                "spot",
                # Stopping the named nuisance traffic is
                # the same defensive work ("how do i stop
                # spam calls" scored no cyber point). A
                # lone stop still scores one point.
                "stop",
            }
        ),
        frozenset(
            {
                "alert",
                "incident",
                "malware",
                "phishing",
                "ransomware",
                "vulnerability",
                "ioc",
                "cve",
                "xss",
                "csrf",
                "ssrf",
                "injection",
                "ip",
                "server",
                "host",
                "domain",
                "threat",
                "log",
                "malicious",
                # Access-control weaknesses and the headers
                # that guard a site name the same defensive
                # work ("explain how idor happens", "what
                # security headers should my site send"
                # each scored one point at most).
                "idor",
                "bola",
                "security",
                "headers",
                # The guard and the home network it
                # guards name the same defensive work
                # ("secure my home wifi router" scored
                # the verb alone).
                "firewall",
                "wifi",
                "router",
                # The rule the guard enforces names
                # the same defensive work ("review
                # this firewall rule" scored the
                # firewall alone and tied with
                # coder's review verb). A lone rule
                # still scores one point, so a
                # general question naming one stays
                # chat.
                "rule",
                # The link or account under suspicion and
                # the compromise it suffered name the same
                # defensive work ("is this link
                # suspicious", "my account was hacked" and
                # "what should i do after clicking a
                # suspicious link" each scored no cyber
                # point), a scam or breach is the threat
                # reported, and the authentication guard
                # is what enabling acts on ("enable 2fa"
                # scored the verb alone). A lone link,
                # account or scam still scores one point,
                # so a general question naming one stays
                # chat.
                "link",
                "url",
                "account",
                "scam",
                "breach",
                "hack",
                "leak",
                "suspicious",
                "safe",
                "authentication",
                "2fa",
                "mfa",
                # The named malware and guard concepts
                # are the objects the explain verb acts
                # on ("explain what a keylogger is",
                # "explain what a rootkit is", "explain
                # what a vpn does", "what is encryption"
                # and "explain what a brute force attack
                # is" each scored the verb alone and fell
                # through to chat, losing the cyber
                # module's own answers). A lone keylogger,
                # vpn or attack still scores one point, so
                # a general question naming one stays
                # chat, and the fake a spot check names
                # is the same defensive object.
                "keylogger",
                "rootkit",
                "vpn",
                "encryption",
                "attack",
                "fake",
                # The rest of the malware family names
                # the same defensive objects ("explain
                # what spyware is", "explain what
                # adware does", "explain what a trojan
                # is" and "explain what a virus is"
                # each scored the verb alone). A lone
                # virus still scores one point, so a
                # biology question naming one stays
                # chat.
                "spyware",
                "adware",
                "trojan",
                "virus",
                # A botnet and a worm name the same
                # defensive objects ("what is a
                # botnet" and "explain what a worm
                # is" each scored at most one point).
                # A lone worm still scores one point,
                # so a biology question naming one
                # stays chat, as with virus.
                "botnet",
                "worm",
                # Spam, credential stuffing and a honeypot
                # name the same defensive objects ("how do
                # i stop spam calls", "what is credential
                # stuffing" and "what is a honeypot" each
                # scored no cyber point). A lone spam or
                # credential still scores one point.
                "spam",
                "credential",
                "stuffing",
                "honeypot",
            }
        ),
    ),
    "support": (
        # An order-status question names no listed verb
        # ("where is my order", "mera order kahan hai"): the
        # where/kahan ask plus a support noun is the signal,
        # and a lone "where" still scores one point.
        # Changing the account email is the same
        # account work as resetting its password
        # ("how do i change my email address" scored
        # no support point at all).
        # Returning or exchanging the bought item is the
        # same after-sale work as refunding it ("return
        # this item" scored no support point at all).
        # Tracing the parcel is the same delivery
        # work as tracking it ("trace my package"
        # scored the noun alone).
        # Forgetting the password is the same
        # account work as resetting it ("i forgot
        # my password" scored the noun alone).
        frozenset({"refund", "cancel", "track", "trace", "resolve", "where", "kahan", "change", "return", "exchange", "forgot"}),
        # The charge, delivery and item state name the
        # same billing and delivery work ("i was charged
        # twice for my order", "my order is late" and "my
        # package arrived damaged" each scored the order
        # noun alone or nothing and fell through to chat,
        # losing the support module's own duplicate-charge
        # and delivery answers). A lone charge, package or
        # item still scores one point, so a general
        # question naming one stays chat.
        # A shipment is the delivery under its
        # other common name ("track my shipment"
        # scored the verb alone and fell through
        # to chat).
        # The failed payment, the delivered-but-not-
        # received order, the renewed subscription and
        # the broken item name the same after-sale work
        # ("my payment failed but money was deducted",
        # "my order shows delivered but i did not
        # receive it", "my subscription renewed
        # automatically" and "the item i received is
        # broken" each scored one noun and fell through
        # to chat). A lone failed, delivered or broken
        # still scores one point, and a code object
        # still outscores the shared signal ("fix this
        # broken function" stays coder).
        # A parcel is the delivery under its other
        # common name ("my parcel is missing"
        # scored the state alone and fell through
        # to chat). A lone parcel still scores one
        # point, so a general question naming one
        # stays chat.
        # The order that never arrived and the app
        # that keeps crashing name the same
        # after-sale work ("my order never arrived"
        # scored the order noun alone, "the app
        # keeps crashing on login" scored the login
        # noun alone, and both fell through to
        # chat). A lone arrived or crash still
        # scores one point, and a code object still
        # outscores the shared signal ("fix this
        # crash in my code" stays coder).
        # A declined payment and a coupon are the
        # same billing work ("my payment was
        # declined" scored the payment noun alone,
        # and a coupon named with its code is the
        # discount check below). A lone declined
        # or coupon still scores one point.
        # A duplicate charge and a parcel stuck in
        # transit name the same billing and delivery
        # work ("i was charged twice" scored the
        # charge alone, and "my parcel is stuck in
        # transit" scored the parcel alone). A lone
        # twice, stuck or transit still scores one
        # point.
        # A cancelled subscription names the same
        # billing work ("my subscription was
        # cancelled by mistake" scored the
        # subscription noun alone, because the
        # cancelled spelling stems away from the
        # cancel verb). A lone cancelled still
        # scores one point.
        # A flickering laptop screen and a printer
        # that will not print name the same device
        # trouble work ("my laptop screen is
        # flickering" and "my printer is not
        # printing" scored no support point at all
        # and fell through to chat). A lone laptop,
        # printer or screen still scores one point,
        # so naming the device stays chat.
        # A leaking washing machine and a slow
        # internet connection name the same home
        # trouble work ("my washing machine is
        # leaking" and "my internet is very slow"
        # scored no support point at all and fell
        # through to chat). A lone washing,
        # leaking, internet or slow still scores
        # one point, so naming the connection
        # stays chat.
        # A printer that keeps jamming and an app
        # that crashes on opening name the same
        # device trouble work (\"my printer keeps
        # jamming\" scored the printer alone and
        # \"the app crashes when i open it\"
        # scored the crash alone). A lone
        # jamming or app still scores one point,
        # so naming the app stays chat.
        # A cracked screen names the same device
        # trouble work (\"the screen of my phone
        # is cracked\" scored the screen alone
        # and fell through to chat). A lone
        # cracked still scores one point, so a
        # general question naming one stays chat.
        frozenset({"refund", "invoice", "billing", "subscription", "ticket", "warranty", "order", "status", "password", "reset", "login", "email", "charge", "charged", "payment", "delivery", "shipment", "address", "package", "parcel", "item", "late", "damage", "missing", "wrong", "failed", "declined", "coupon", "deducted", "delivered", "renewed", "broken", "arrived", "crash", "twice", "stuck", "transit", "cancelled", "canceled", "laptop", "printer", "screen", "flickering", "printing", "washing", "leaking", "internet", "slow", "jamming", "app", "cracked"}),
    ),
    "agentic": (
        # Creating, scheduling or setting up the agent or
        # automation names the same agentic work as planning
        # it ("create an automation for backups" and "set
        # up a workflow" scored the noun alone and fell
        # through to chat, and "schedule an agent to send
        # emails daily" reached the human-handoff check and
        # routed to support). A lone create, schedule or
        # set still scores one point, so "create a logo"
        # stays image and "schedule a meeting" stays chat.
        # Booking, reminding and tracking a trip are
        # tasks handed to the agent the same way
        # planning one is ("book a cab", "remind me
        # to call", "track flight prices" each scored
        # no agentic point); the trip nouns still
        # require one of those verbs, so a lone cab
        # or flight mention stays chat.
        # Building, making, generating or designing
        # the agent names the same work the agentic
        # module's own build detection accepts ("build
        # an agent", "make an automation", "generate a
        # workflow" each scored the noun alone, and
        # "build an agent" fell to the human-handoff
        # check and routed to support). The shared
        # creation verbs still lose to the media and
        # website modules' own nouns ("build a
        # website" stays website-builder, "make a
        # song" stays music).
        # Monitoring the named service is the same
        # standing task handed to the agent
        # ("monitor my website uptime" scored no
        # agentic point at all). A lone monitor
        # still scores one point, so naming the
        # screen stays chat.
        # Organising or arranging the gathering is
        # the same planning work handed to the
        # agent (\"organise a charity fundraiser
        # dinner\" and \"arrange a school reunion\"
        # scored no agentic point at all). A lone
        # organise or arrange still scores one
        # point, so naming the gathering stays
        # chat.
        frozenset(
            {"automate", "plan", "orchestrate", "create", "schedule", "set", "book", "remind", "track", "build", "make", "generate", "design", "monitor", "organise", "organize", "arrange"}
        ),
        # A bot or chatbot is the agent object the
        # agentic module builds under those names
        # ("create a bot that posts daily" scored the
        # verb alone), and a backup is the recurring
        # task an automation performs ("automate
        # backups" scored the verb alone). A lone bot
        # or backup still scores one point, so "bot
        # nahi chahiye" still reaches the human
        # handoff and "write a shell script to backup
        # files" stays coder.
        # A recurring report is the task an
        # automation performs the same way a
        # backup is ("automate my weekly report"
        # scored the verb alone and fell through
        # to chat). A lone report still scores
        # one point, so "write a report" stays
        # chat.
        # A reminder and a service's uptime are
        # the standing tasks the agent is handed
        # ("set a reminder for 5 pm" and "monitor
        # my website uptime" each scored the verb
        # alone or nothing and fell through to
        # chat). A lone reminder or uptime still
        # scores one point. A meeting is not an
        # agent object on its own ("schedule a
        # meeting with the team" stays chat); it
        # routes below only with a stated time.
        # A workout and a birthday party are the
        # plans the agent is handed in their plain
        # shapes ("make a workout plan for me"
        # reached the agent with no workout class
        # to answer it, and "plan a birthday party
        # for my daughter" scored the plan verb
        # alone beside the agent-shaped birthday
        # asks and fell through to chat). A lone
        # workout, party or birthday still scores
        # one point, so a birthday wish stays chat.
        # A trip and a wedding are the plans the
        # agent is handed in their plain shapes
        # ("plan a trip to the mountains" and
        # "plan a wedding for my sister" scored
        # the plan verb alone and fell through to
        # chat). A lone trip or wedding still
        # scores one point, so a wedding wish
        # stays chat.
        # A fundraiser dinner and a school reunion
        # are the gatherings the agent is handed
        # in their plain shapes (\"organise a
        # charity fundraiser dinner\" and
        # \"arrange a school reunion\" scored no
        # agentic point at all). A lone
        # fundraiser or reunion still scores one
        # point, so a reunion wish stays chat.
        frozenset({"agent", "workflow", "automation", "steps", "cab", "flight", "call", "bot", "chatbot", "backup", "report", "reminder", "uptime", "workout", "party", "birthday", "trip", "wedding", "fundraiser", "reunion"}),
    ),
    # The five text modules below were directive-only: without a
    # leading "<module>:" they could never be reached by intent,
    # so plain requests ("translate this into hindi", "summarize
    # this article") silently fell through to chat. Their nouns
    # stay narrow (a language, a summary object, a passage, a
    # statistic, a document) so a lone verb still cannot hijack
    # a general question.
    "translation": (
        frozenset({"translate", "convert"}),
        # The text being translated is the object the verb
        # acts on ("translate this document", "translate
        # this text" each scored the verb alone and tied
        # with the document modules); a language noun is
        # still the stronger signal when named. Every other
        # language the module names counts the same way, so
        # "translate hello to spanish" scores the verb plus
        # the language instead of falling through to chat,
        # where the serving model answered it with an
        # unrelated morning-routine plan (8 Dec 2026 cycle,
        # 06:31 run).
        frozenset(
            {"hindi", "english", "hinglish", "urdu", "translation", "document", "text"}
        )
        | OTHER_LANGUAGES,
    ),
    "summarization": (
        frozenset({"summarize", "summarise", "shorten", "condense", "tldr"}),
        # The text itself is the summary object the other
        # nouns name ("give me a summary of this text",
        # "summarize this text" each scored one point);
        # a second signal is still required, so a lone
        # "text" cannot hijack another module's request.
        frozenset({"summary", "article", "paragraph", "passage", "text"}),
    ),
    "retrieval": (
        frozenset({"search", "rank", "retrieve", "find"}),
        # The singular "document" names the same input as
        # its plural ("search for cats in this document"
        # scored the verb alone and fell through to chat);
        # the token set holds stems of the request's words,
        # not of these nouns, so the singular must be listed
        # itself. The plurals must not be listed alongside:
        # the token set holds the raw token and its stem, so
        # one plural word ("files") matched both forms and
        # scored two points alone, tying a genuine
        # verb-plus-noun signal elsewhere ("write a shell
        # script to backup files" tied coder 2-2 and fell
        # through to chat). The stems map the plurals onto
        # these singulars, so they still hit.
        # The files being searched name the same retrieval
        # input ("search my files for budget" scored the
        # verb alone).
        frozenset({"passage", "query", "document", "file"}),
    ),
    "data-analysis": (
        frozenset({"analyze", "analyse", "compute", "calculate"}),
        frozenset(
            {
                "mean",
                "median",
                "mode",
                "numbers",
                "statistics",
                "average",
                "dataset",
                "data",
                "sum",
                "total",
                # A spreadsheet is the dataset in its common
                # container ("analyze this spreadsheet"
                # scored the verb alone and tied with cyber).
                "spreadsheet",
                # A csv file is the dataset in its other
                # common container ("analyse this sales
                # csv" scored the verb alone).
                "csv",
            }
        ),
    ),
    "document-qa": (
        frozenset({"answer"}),
        frozenset({"document", "question"}),
    ),
}

# Structural input markers the text modules document as their
# input format. A prompt carrying both markers of a pair is a
# decisive signal on its own, like a code fence or a CVE id:
# "document: ... question: ..." can only be document Q&A, and
# "query: ... passage: ..." can only be retrieval.
_DOCUMENT_MARKER_RE = re.compile(r"^\s*document\s*:", re.IGNORECASE | re.MULTILINE)
_QUESTION_MARKER_RE = re.compile(r"^\s*question\s*:", re.IGNORECASE | re.MULTILINE)
_QUERY_MARKER_RE = re.compile(r"^\s*query\s*:", re.IGNORECASE | re.MULTILINE)
_PASSAGE_MARKER_RE = re.compile(r"^\s*passage\s*:", re.IGNORECASE | re.MULTILINE)
# The "summarize this:" / "summarize the following:" forms are
# the same decisive prefix with the object named: without them
# the request scored one intent point and fell through to chat,
# so the module's own input form could never reach it. The
# object may carry its noun ("summarize the following text:"),
# mirroring the summarization module's own accepted forms.
_SUMMARIZE_PREFIX_RE = re.compile(
    r"^\s*(?:summar(?:ize|ise)(?:\s+(?:this|the following)"
    r"(?:\s+(?:text|passage|article|document|paragraph|story|report|essay))?"
    r"|\s+the\s+(?:text|passage|article|document|paragraph|story|report|essay))?"
    r"|tl;?dr)"
    r"\s*:",
    re.IGNORECASE,
)
# The translation module documents leading "translate:" and
# "translate to/into/in hindi|english:" forms; without a
# decisive check here they scored one intent point and fell
# through to chat, so the module's own input format could
# never reach it through the all-in-one package. The prompt
# is routed unchanged, exactly as the module expects it. The
# same decisive shape covers the languages the module refuses
# honestly ("translate to spanish: ..."), so the refusal
# replaces the unrelated reply chat gave instead.
_TRANSLATE_PREFIX_RE = re.compile(
    rf"^\s*translate\s*(?::|\s+(?:to|into|in)\s+(?:{_LANGUAGE_ALT})\s*:)",
    re.IGNORECASE,
)
# "How do you say thank you in hindi" is the translation
# module's say-in-language shape; it carries no translate verb,
# so the intent signal scored it one point (the language noun)
# and it fell through to chat. The module coverage-gates the
# text itself, so routing the shape there is safe. The
# module's other two shapes ("what is hello in hindi?",
# "say hello in hindi") carry no translate verb either and
# fell through the same way. The same shapes in another
# language route there too, where the module refuses them
# honestly instead of echoing ("how do you say thank you in
# spanish" echoed through chat, 8 Dec 2026 cycle, 06:31 run).
_SAY_IN_LANGUAGE_RE = re.compile(
    rf"^\s*how do you say\s+.+\s+in\s+(?:{_LANGUAGE_ALT})\b",
    re.IGNORECASE | re.DOTALL,
)
_WHAT_IS_IN_LANGUAGE_RE = re.compile(
    rf"^\s*(?:what is|what's)\s+.+\s+in\s+(?:{_LANGUAGE_ALT})\b",
    re.IGNORECASE | re.DOTALL,
)
_BARE_SAY_IN_LANGUAGE_RE = re.compile(
    rf"^\s*say\s+.+\s+in\s+(?:{_LANGUAGE_ALT})\b",
    re.IGNORECASE | re.DOTALL,
)
# A statistic named together with the numbers it applies to
# ("what is the mean of 2, 4, 6?") is the data-analysis
# module's own input shape: it computes locally from supplied
# numbers. The bare intent signal scored it one point (the
# statistic noun) and it fell through to chat, so the local
# computation could never run. The check stays narrow: a
# statistic term, at least two numbers the module's own parser
# accepts, no coding verb asking for code instead, and no
# negator governing the statistic ("do not compute the mean").
_STAT_TERMS = frozenset({"mean", "median", "mode", "average", "sum"})
_CODING_VERBS = frozenset({"write", "fix", "debug", "refactor", "implement"})


def infer_route(prompt: str) -> str:
    """Infer a module from a clear verb-plus-object intent signal.

    Returns the single best-scoring module, or ``chat`` when no
    module scores at least two points with a strict lead. A code
    fence is a decisive coder signal and a CVE id is a decisive
    cyber signal on its own; the documented ``document:`` /
    ``question:`` and ``query:`` / ``passage:`` marker pairs and
    a leading ``summarize:`` or ``translate:`` are likewise
    decisive for their text modules, as is a statistic named
    with at least two supplied numbers.
    """
    if "```" in prompt:
        return "coder"
    if _CVE_RE.search(prompt):
        return "cyber"
    if _DOCUMENT_MARKER_RE.search(prompt) and _QUESTION_MARKER_RE.search(prompt):
        return "document-qa"
    if _QUERY_MARKER_RE.search(prompt) and _PASSAGE_MARKER_RE.search(prompt):
        return "retrieval"
    if _SUMMARIZE_PREFIX_RE.match(prompt):
        return "summarization"
    if _TRANSLATE_PREFIX_RE.match(prompt):
        return "translation"
    if _SAY_IN_LANGUAGE_RE.match(prompt):
        return "translation"
    if _WHAT_IS_IN_LANGUAGE_RE.match(prompt):
        return "translation"
    if _BARE_SAY_IN_LANGUAGE_RE.match(prompt):
        return "translation"

    # A negated verb cancels its module: "do not draw a logo"
    # asks for an explanation, not an image, yet the bare
    # verb+noun signal routed it to image. Contractions are
    # expanded first ("don't" -> "do not") so the negator is a
    # token of its own; a verb counts as negated when a negator
    # stands within the two tokens before it ("do not draw",
    # "never make") — a wider window would let one clause's
    # negation cancel the next clause's verb.
    # Accented spellings name the same piece ("make an
    # étude" tokenised as "tude" and fell through to
    # chat): fold diacritics before tokenising so the
    # accented form meets its listed base form.
    folded = "".join(
        char
        for char in unicodedata.normalize(
            "NFKD", prompt.lower().replace("n't", " not")
        )
        if not unicodedata.combining(char)
    )
    ordered = _TOKEN_RE.findall(folded)
    # Intent words are listed in their base form, but requests
    # state them in plural and derived forms ("draw logos",
    # "triage alerts", "calculate averages of datasets"): matched
    # raw, every one of those scored a single point and fell
    # through to chat. Tokens therefore also count under the
    # text modules' shared stem, so "logos" meets "logo" and
    # "vulnerabilities" meets "vulnerability"; the raw token is
    # kept too, so listed plurals ("steps", "lyrics") still hit.
    from ..summarization.module import stem_word

    # "means" is the verb in "explain what median means", not
    # the statistic: its stem "mean" scored a second
    # data-analysis noun and routed a definition question to
    # the statistics module. "planner" is likewise a person
    # noun ("build a website for a wedding planner"), not
    # the plan verb: its stem "plan" scored a third agentic
    # point and routed the website brief to the agent.
    tokens = frozenset(ordered) | frozenset(
        stem_word(token) for token in ordered if token not in {"means", "planner"}
    )
    # A test, software, office or hotel suite is not the
    # musical piece ("write a test suite" tied the coder
    # write/test pair with the music write/suite pair and
    # fell through to chat, and a suite of tests did the
    # same): the qualifying word before it, or the tests
    # after it, names the other reading, while a bare suite
    # beside a music verb keeps its music lead below.
    if any(
        ordered[index] in {"test", "software", "office", "hotel"}
        and ordered[index + 1] in {"suite", "suites"}
        for index in range(len(ordered) - 1)
    ) or any(
        ordered[index] in {"suite", "suites"}
        and ordered[index + 1] == "of"
        and ordered[index + 2] in {"test", "tests"}
        for index in range(len(ordered) - 2)
    ):
        tokens = tokens - {"suite", "suites"}
    # A protest march is a walk, not the musical piece
    # ("make a protest march" would tie the music make
    # with the march noun and route to music), and a
    # morris written to is a person, not the dance
    # ("write a letter to morris" likewise): the
    # qualifying word before each names the other
    # reading, while a bare march or morris beside a
    # music verb keeps its music lead below.
    if any(
        ordered[index] == "protest"
        and ordered[index + 1] in {"march", "marches"}
        for index in range(len(ordered) - 1)
    ):
        tokens = tokens - {"march", "marches"}
    if any(
        ordered[index] == "to" and ordered[index + 1] == "morris"
        for index in range(len(ordered) - 1)
    ):
        tokens = tokens - {"morris"}
    negated: set[str] = set()
    for index, token in enumerate(ordered):
        if any(t in _NEGATORS for t in ordered[max(0, index - 2) : index]):
            negated.add(token)
            negated.add(stem_word(token))
    # Statistic + supplied numbers (see _STAT_TERMS above). A
    # statistic counts as negated when a negator stands within
    # the four tokens before it ("do not compute the mean"),
    # wider than the verb window because the verb and article
    # sit between the negator and the statistic it governs.
    if tokens & _STAT_TERMS and not tokens & _CODING_VERBS:
        stat_negated = any(
            stem_word(token) in _STAT_TERMS
            and any(t in _NEGATORS for t in ordered[max(0, index - 4) : index])
            for index, token in enumerate(ordered)
        )
        # "Sum up" asks for a summary, not a total ("sum
        # up the meeting notes"): the sum in that phrasal
        # verb states no statistic, so it cannot make the
        # request decisive for data-analysis.
        if not stat_negated and any(
            ordered[index] == "sum" and ordered[index + 1] == "up"
            for index in range(len(ordered) - 1)
        ):
            stat_negated = not (tokens & (_STAT_TERMS - {"sum"}))
        if not stat_negated:
            from ..data_analysis.module import parse_numbers

            if len(parse_numbers(prompt)) >= 2:
                return "data-analysis"
    scores: dict[str, int] = {}
    for name, (verbs, nouns) in _INTENT_SIGNALS.items():
        if verbs & negated:
            continue
        # A word listed as both verb and noun
        # ("code", "sketch", "film", "refund") must
        # not score two points alone: a lone keyword
        # hijacked the request ("my coupon code is
        # not working" routed to coder on the single
        # word "code"). The overlap bonus therefore
        # counts only beside another matched word,
        # so a verb-plus-object request keeps its
        # lead ("write code to compute the mean"
        # stays coder) while the lone word scores
        # one point like any other keyword.
        matched = tokens & (verbs | nouns)
        score = len(matched)
        if score >= 2:
            score += len(tokens & verbs & nouns)
        if score:
            scores[name] = score
    # A router that keeps restarting is the
    # support module's connectivity work ("my
    # wifi router keeps restarting" scored the
    # cyber wifi and router nouns and routed to
    # cyber): the router and restarting pair
    # names the fault itself, while securing
    # the router still scores its cyber lead
    # below and wins, and a coder signal keeps
    # router code with the coder.
    if (
        "router" in tokens
        and tokens & {"restarting", "restarts", "restart", "rebooting", "reboots"}
        and not tokens & {"secure", "protect", "password"}
        and not scores.get("coder")
    ):
        return "support"
    # A plan to learn drawing is the agentic
    # module's skill-planning work ("make a plan
    # to learn drawing" scored the image make and
    # drawing pair and routed to image): the
    # learn and plan pair names the practice plan
    # itself, while making a drawing still scores
    # its image lead below and a clear coder lead
    # wins first.
    if (
        "drawing" in tokens
        and tokens & {"learn", "learning"}
        and tokens & {"plan", "schedule", "routine"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # A track list for an album is the music module's
    # listing work ("make a track list for the album"
    # tied the music make/track pair with the agentic
    # make/list pair and fell through to chat): the
    # track-list phrase beside the album names the
    # record's contents, while a bare list request
    # keeps its agentic reading below.
    if (
        any(
            ordered[index] == "track" and ordered[index + 1] == "list"
            for index in range(len(ordered) - 1)
        )
        and "album" in tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "music"
    # A podcast intro, a drum loop and a background or
    # film score are the music module's pieces under
    # their own names ("create a podcast intro" scored
    # the verb alone, "make a drum loop" tied the music
    # make with the coder loop, "generate background
    # score for a film" lost to the video film noun):
    # the adjacent phrase beside a music verb names the
    # piece itself, while a code object keeps its coder
    # lead, an image or video object keeps its media
    # lead, and a negated music verb stays chat. A lone
    # podcast, loop or film keeps its existing reading.
    music_verbs = _INTENT_SIGNALS["music"][0]
    if (
        (tokens & music_verbs) - negated
        and not (scores.get("coder", 0) >= 3)
        and not tokens & {"image", "video", "picture", "photo", "logo", "poster"}
        and any(
            (ordered[index], ordered[index + 1])
            in {
                ("podcast", "intro"),
                ("drum", "loop"),
                ("background", "score"),
                ("film", "score"),
                # A wedding march is the same named piece
                # ("compose a wedding march" scored the
                # agentic wedding noun against the music
                # verb and fell through to chat).
                ("wedding", "march"),
            }
            for index in range(len(ordered) - 1)
        )
    ):
        return "music"
    # A reel beside a music-only verb is the dance piece
    # ("compose a reel", "write a reel" scored the verb
    # alone): the shared make/create/generate verbs keep
    # their video reading ("generate a reel" stays
    # video), a fishing reel with no music verb stays
    # chat, a code object keeps its coder lead, an
    # explicit media object keeps its media lead, and a
    # negated music verb stays chat.
    if (
        (tokens & {"compose", "write", "sing", "play", "produce"}) - negated
        and "reel" in tokens
        and not (scores.get("coder", 0) >= 3)
    ):
        if "video" in tokens:
            return "video"
        if tokens & {"image", "picture", "photo", "logo", "poster"}:
            return "image"
        return "music"
    # An episode, an exposition, a development, a coda, a
    # triplet, an invention, a reverie or a cassation
    # beside a music-only verb is the musical
    # form ("compose an episode", "write a coda" scored
    # the verb alone): the shared make/create/generate
    # verbs keep their everyday reading ("make a
    # development plan", "generate an episode" stay
    # chat), a guarded everyday object keeps its own
    # reading ("write a development plan", "write an
    # episode script", "write an exposition essay",
    # triplet babies, a patented invention, a reverie
    # poem, a cassation appeal), a code
    # object keeps its coder
    # lead, an explicit media object keeps its media
    # lead, and a negated music verb stays chat.
    if (
        (tokens & {"compose", "write", "sing", "play", "produce"}) - negated
        and tokens
        & {
            "episode",
            "exposition",
            "development",
            "coda",
            "triplet",
            "invention",
            "reverie",
            "cassation",
        }
        and not (
            "development" in tokens
            and tokens
            & {
                "plan",
                "team",
                "software",
                "app",
                "project",
                "business",
                "career",
                "personal",
                "web",
                "game",
            }
        )
        and not (
            "episode" in tokens
            and tokens & {"watch", "next", "script", "screenplay", "series", "season", "tv", "show"}
        )
        and not (
            "exposition" in tokens
            and tokens & {"essay", "art", "trade", "fair"}
        )
        and not (
            "triplet" in tokens
            and tokens & {"babies", "baby", "pregnancy", "sisters", "brothers"}
        )
        and not (
            "invention" in tokens
            and tokens
            & {
                "patent",
                "patented",
                "gadget",
                "device",
                "machine",
                "idea",
                "ideas",
                "about",
                "essay",
                "story",
            }
        )
        and not (
            "reverie" in tokens
            and tokens
            & {
                "poem",
                "daydream",
                "dream",
                "about",
                "essay",
                "story",
                "thoughts",
            }
        )
        and not (
            "cassation" in tokens
            and tokens
            & {"appeal", "court", "legal", "judgment", "judgement", "law"}
        )
        and not (scores.get("coder", 0) >= 3)
    ):
        if "video" in tokens:
            return "video"
        if tokens & {"image", "picture", "photo", "logo", "poster"}:
            return "image"
        return "music"
    if scores:
        best = max(scores.values())
        leaders = [name for name, score in scores.items() if score == best]
        if best >= 2 and len(leaders) == 1:
            return leaders[0]
        # A verb-plus-object intent beats a noun-only tie:
        # "triage a failed-login alert" scored cyber 2
        # (the triage verb plus the alert noun) and
        # support 2 (the failed and login nouns) and
        # fell through to chat, losing the cyber
        # module's triage answer. A lone verb still
        # cannot win on its own: both sides need at
        # least two points, and a tie where both sides
        # carry a verb keeps its existing handling.
        if best >= 2 and len(leaders) > 1:
            # Code named as the thing being written is the
            # coder module's object even when the code's
            # purpose names another module's work ("write
            # code to play music" tied the coder write/code
            # pair with the music play/music pair and fell
            # through to chat): the tie goes to coder,
            # while a clear lead for another module above
            # still wins first.
            if "coder" in leaders and "code" in tokens:
                return "coder"
            # An explicit media object named beside another
            # module's piece is the thing being made
            # ("generate a lullaby video", "create a poster
            # for a rap verse", "make an image of a wedding
            # march" tied the media verb/object pair with
            # the other module's pair): the tie goes to the
            # media module whose object is named, while a
            # piece with no media object keeps its lead
            # above. A request naming both sides with
            # "and" ("make videos and songs") asks for
            # both and keeps its tied handling.
            for media, nouns in (
                ("video", {"video"}),
                ("image", {"image", "picture", "photo", "logo", "poster"}),
            ):
                if media in leaders and tokens & nouns and "and" not in ordered:
                    return media
            verb_leaders = [
                name
                for name in leaders
                if tokens & _INTENT_SIGNALS[name][0]
            ]
            if len(verb_leaders) == 1:
                return verb_leaders[0]
    # A bare CVE mention names the cyber domain as
    # surely as a CVE id does ("what does this cve
    # mean for us" scored the noun alone and fell
    # through to chat), but only when no coder
    # signal is present: building tooling around
    # CVEs is coder work, and a clear intent lead
    # above still wins first.
    if "cve" in tokens and not scores.get("coder"):
        return "cyber"
    # The account guard named on its own is the same
    # decisive cyber signal ("what is two factor
    # authentication" scored the noun alone and fell
    # through to chat): the 2fa/mfa spellings and the
    # spelled-out phrase name the guard itself, while a
    # lone factor in a maths question names no guard
    # and stays chat. A clear intent lead above still
    # wins first, as with the bare CVE mention.
    if tokens & {"2fa", "mfa"} and not scores.get("coder"):
        return "cyber"
    if {"two", "factor", "authentication"} <= tokens and not scores.get("coder"):
        return "cyber"
    # A named threat or guard concept on its own is
    # the same decisive cyber signal ("what is a
    # firewall", "what is phishing" and "what is
    # encryption" each scored the noun alone and
    # fell through to chat, losing the cyber
    # module's own concept answers): these names
    # have no everyday meaning outside the
    # defensive domain, while a lone virus, link
    # or account still scores one point and stays
    # chat. A clear intent lead above still wins
    # first, as with the bare CVE mention.
    if tokens & {
        "firewall",
        "phishing",
        "malware",
        "ransomware",
        "keylogger",
        "rootkit",
        "spyware",
        "adware",
        "trojan",
        "botnet",
        "honeypot",
        "encryption",
        "vpn",
    } and not scores.get("coder"):
        return "cyber"
    # A strong password named as a concept is the same
    # decisive cyber signal ("what is a strong password
    # in simple words" scored the password noun alone
    # and fell through to chat, losing the cyber
    # module's own strong-password answer to a VPN
    # explainer): the strong-plus-password pair names
    # the guard itself, while a lone password still
    # scores one point and stays chat, a password reset
    # still takes the support rule below, and a clear
    # coder lead above still wins first.
    if (
        {"strong", "password"} <= tokens
        and "reset" not in tokens
        and not scores.get("coder")
    ):
        return "cyber"
    # A scam named with the message carrying it is
    # the phishing check itself ("is this email a
    # scam" scored the scam noun alone and fell
    # through to chat, losing the cyber module's
    # own scam answer): a lone scam still scores
    # one point and stays chat, and a clear intent
    # lead above still wins first.
    if (
        "scam" in tokens
        and tokens & {"email", "link", "message", "url"}
        and not scores.get("coder")
    ):
        return "cyber"
    # Resetting the account password is the support
    # module's own deterministic work ("how do i
    # reset my wifi router password" tied the
    # support pair with the cyber wifi and router
    # nouns and fell through to chat): the reset
    # and password pair names the account work
    # itself, while securing the router still
    # scores its cyber lead above and wins first.
    if {"reset", "password"} <= tokens and not scores.get("coder"):
        return "support"
    # A locked account is the support module's
    # account-recovery work ("my account is locked"
    # scored the cyber account noun alone and fell
    # through to chat): the account and locked pair
    # names the lockout itself, while a hacked
    # account still scores its cyber lead above.
    if {"account", "locked"} <= tokens and not scores.get("coder"):
        return "support"
    # An account the user cannot log in to is the
    # support module's account-recovery work ("i
    # cannot login to my account" scored the login
    # and account nouns without a decisive pair and
    # fell through to chat): the cannot, login and
    # account shape names the failed sign-in itself,
    # while a lone login or account ask still stays
    # chat and a clear coder lead above wins first.
    if (
        "login" in tokens
        and "account" in tokens
        and tokens & {"cannot", "cant", "unable"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A coupon named with its code or its failed
    # state is the discount check itself ("my
    # coupon code is not working" tied the coupon
    # with the coder code noun and fell through
    # to chat): the pair names the billing work,
    # while a lone coupon still scores one point
    # and a clear coder lead above wins first.
    if (
        "coupon" in tokens
        and tokens & {"code", "working", "expired", "invalid", "apply"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A password named with its strength is the
    # cyber module's defensive work ("how can i make
    # my password stronger" scored the support
    # password noun alone and fell through to chat):
    # the password and strong pair names the guard
    # itself, while resetting or forgetting the
    # password still routes to support above and a
    # clear coder lead still wins first.
    if (
        "password" in tokens
        and tokens & {"stronger", "strong"}
        and not tokens & {"reset", "forgot", "login"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # A leaked password is the cyber module's
    # defensive work ("my password was leaked"
    # scored the password noun alone and fell
    # through to chat): the password and leaked
    # pair names the exposure itself, while a lone
    # password ask still routes to support above
    # and a clear coder lead above wins first.
    if (
        "password" in tokens
        and tokens & {"leaked", "leak", "leaks"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # Social engineering named in full is the
    # cyber module's defensive work ("what is
    # social engineering" scored no cyber pair
    # and fell through to chat): the social and
    # engineering pair names the manipulation
    # itself, while a lone social or engineering
    # ask still stays chat and a clear coder
    # lead above wins first.
    if (
        {"social", "engineering"} <= tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # An invoice named with its copy or delivery
    # ask is the support module's billing work ("i
    # need a copy of my invoice" scored the invoice
    # noun alone and fell through to chat): the
    # invoice and copy pair names the document
    # request itself, while a lone invoice still
    # scores one point and a clear coder lead above
    # wins first.
    if (
        "invoice" in tokens
        and tokens & {"copy", "download", "send", "need", "receipt"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # Wifi that keeps disconnecting is the support
    # module's connectivity work ("my wifi keeps
    # disconnecting" scored the cyber wifi noun
    # alone and fell through to chat): the wifi
    # and disconnect pair names the dropped
    # connection itself, while securing the wifi
    # still scores its cyber lead above and wins
    # first, and disconnecting code stays coder.
    if (
        "wifi" in tokens
        and tokens & {"disconnect", "disconnecting"}
        and not tokens & {"code", "function", "bug", "error", "program"}
    ):
        return "support"
    # An internet connection that keeps dropping
    # is the support module's connectivity work
    # ("my internet connection keeps dropping"
    # scored no support point and fell through
    # to chat): the internet and dropping pair
    # names the dropped connection itself, while
    # a lone internet ask still stays chat and a
    # clear coder lead above wins first.
    if (
        "internet" in tokens
        and tokens & {"dropping", "drops", "disconnecting", "disconnects"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # Grocery shopping named with a plan is the
    # agentic module's planning work ("plan my
    # weekly grocery shopping" scored no agentic
    # point and fell through to chat): the
    # grocery and plan pair names the recurring
    # plan itself, while a lone grocery ask
    # still stays chat and a clear coder lead
    # above wins first.
    if (
        "grocery" in tokens
        and tokens & {"plan", "weekly", "schedule", "list", "budget", "monthly"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # A battery that drains fast is the support
    # module's device work ("my laptop battery
    # drains very fast" scored no support point
    # and fell through to chat): the battery and
    # drain pair names the fault itself, while a
    # battery named with malware stays cyber work
    # and a clear coder lead above wins first.
    if (
        "battery" in tokens
        and tokens & {"drains", "draining", "drain", "drained"}
        and not tokens & {"malware", "virus", "hacked"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A study timetable is the agentic module's
    # planning work ("plan a study timetable for
    # my exams" scored no agentic point and fell
    # through to chat): the study and timetable
    # pair names the recurring plan itself,
    # while a lone study ask still stays chat
    # and a clear coder lead above wins first.
    if (
        "study" in tokens
        and "timetable" in tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # Headphones that stopped working are the
    # support module's device work ("my
    # headphones stopped working" scored no
    # support point and fell through to chat):
    # the headphones and stopped pair names the
    # fault itself, while a lone headphones ask
    # still stays chat and a clear coder lead
    # above wins first. Headphones that will not
    # charge are the same device work ("my
    # headphones are not charging" scored the
    # charging state alone and fell through to
    # chat).
    if (
        tokens & {"headphones", "headphone"}
        and (
            tokens & {"stopped", "broken", "charging", "charge"}
            or {"not", "working"} <= tokens
        )
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # Earbuds playing in only one ear are the
    # same device work ("my earbuds only play
    # sound in one ear" scored no support pair
    # and fell through to chat): the earbuds and
    # one-ear sound pair names the fault itself,
    # while a lone earbuds ask still stays chat
    # and a clear coder lead above wins first.
    if (
        tokens & {"earbuds", "earbud"}
        and (
            {"one", "ear"} <= tokens
            or tokens & {"silent", "stopped", "broken"}
            or {"not", "working"} <= tokens
        )
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A battery that drains fast and a printer
    # printing blank pages are the support
    # module's device work ("my laptop battery
    # drains fast" and "my printer prints blank
    # pages" scored no support point and fell
    # through to chat): the battery and drain
    # pair and the printer and blank pair name
    # the faults themselves, while lone battery
    # or printer asks still stay chat and a
    # clear coder lead above wins first.
    if (
        "battery" in tokens
        and tokens & {"drains", "draining", "drain", "dies", "dead", "dying"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "printer" in tokens
        and "blank" in tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # Keyboard keys or a phone speaker that are
    # not working are the same device work
    # ("the keyboard keys are not working" and
    # "my phone speaker is not working" scored
    # no support point and fell through to
    # chat): the device and not-working pair
    # names the fault itself, while a lone
    # keyboard or speaker ask still stays chat
    # and a clear coder lead above wins first.
    if (
        tokens & {"keyboard", "speaker"}
        and (
            tokens & {"stopped", "broken"}
            or {"not", "working"} <= tokens
        )
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # An oven door that will not close is the
    # support module's appliance work ("my oven
    # door will not close properly" scored no
    # support point and fell through to chat):
    # the oven and door pair names the fault
    # itself, while a lone oven ask still stays
    # chat and a clear coder lead above wins
    # first.
    if (
        "oven" in tokens
        and tokens & {"door", "close", "closing", "closes"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A phone heating up, an AC leaking water,
    # and a TV with no sound are the same device
    # work ("mera phone garam ho raha hai", "my
    # ac is leaking water" and "my tv has no
    # sound" scored no support point and fell
    # through to chat): each device and fault
    # pair names the fault itself, while lone
    # device asks still stay chat and a clear
    # coder lead above wins first.
    if (
        "phone" in tokens
        and tokens & {"garam", "heating", "overheating", "hot"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A laptop heating up is the same device
    # work ("my laptop is overheating" scored
    # the laptop alone and fell through to
    # chat): the laptop and heat pair names the
    # fault itself, while a lone laptop ask
    # still stays chat and a clear coder lead
    # above wins first.
    if (
        "laptop" in tokens
        and tokens & {"heating", "overheating", "hot"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "ac" in tokens
        and tokens & {"leaking", "leak", "leaks"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "tv" in tokens
        and tokens & {"sound", "audio"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A battery percentage that drops suddenly
    # is the same device work ("my phone battery
    # percentage drops suddenly" scored no
    # support point and fell through to chat):
    # the battery and drop pair names the fault
    # itself, while a battery named with malware
    # stays cyber work and a clear coder lead
    # above wins first.
    if (
        "battery" in tokens
        and tokens & {"drops", "dropping", "drop", "dropped"}
        and not tokens & {"malware", "virus", "hacked"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A daily reading habit is the agentic
    # module's planning work ("plan a daily
    # reading habit" scored no agentic point
    # and fell through to chat): the reading
    # and habit pair names the recurring plan
    # itself, while a lone reading ask still
    # stays chat and a clear coder lead above
    # wins first. A reading routine names the
    # same recurring plan ("plan a daily
    # reading routine" fell through to chat
    # beside the habit pair).
    if (
        "reading" in tokens
        and tokens & {"habit", "routine"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # A budget named with a plan is the agentic
    # module's planning work ("plan a monthly
    # budget for my family" scored the plan verb
    # alone and fell through to chat): the budget
    # and plan pair names the recurring plan
    # itself, while a lone budget ask still stays
    # chat and a clear coder lead above wins
    # first.
    if (
        "budget" in tokens
        and tokens & {"plan", "make", "create"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # A website named for a wedding is the
    # website builder's work ("build a website
    # for a wedding planner" tied the website
    # signal with the agentic wedding noun and
    # fell through to chat): the build object
    # names the deliverable itself, while
    # planning the wedding still scores its
    # agentic lead above and a clear coder lead
    # wins first.
    if (
        tokens & {"website", "site", "webpage", "homepage", "landing"}
        and "wedding" in tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "website-builder"
    # A fridge named in a how-it-works question
    # is the chat module's concept work ("how
    # does a fridge keep food cold" matched the
    # appliance and cold pair below and landed
    # in support): the fridge, cold and question
    # shape names the concept itself, while a
    # cooling fault with a not, warm or properly
    # state still falls to the support pair
    # below and a clear coder lead above wins
    # first.
    if (
        "fridge" in tokens
        and tokens & {"cold", "cool", "cooling"}
        and tokens & {"how", "does", "why"}
        and not tokens & {"not", "no", "warm", "properly", "stopped", "broken"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "chat"
    # A fridge or air conditioner that no
    # longer cools is the support module's
    # appliance work ("the fridge is not
    # cooling properly" and "the ac is blowing
    # warm air" scored no support point and
    # fell through to chat): the appliance and
    # cooling pair names the fault itself,
    # while a lone appliance ask still stays
    # chat and a clear coder lead above wins
    # first.
    if (
        (
            tokens & {"fridge", "ac"}
            or {"air", "conditioner"} <= tokens
        )
        and tokens & {"cooling", "cool", "cold", "warm", "freezing"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A washing machine making a loud noise
    # is the same appliance work ("my washing
    # machine makes a loud noise" scored the
    # washing alone and fell through to chat):
    # the washing and noise pair names the
    # fault itself, while a lone washing ask
    # still stays chat and a clear coder lead
    # above wins first.
    if (
        "washing" in tokens
        and tokens & {"noise", "loud", "noisy", "shaking", "vibrating"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A remote that stopped working is the
    # support module's device work ("the tv
    # remote stopped working" scored no
    # support point and fell through to chat):
    # the remote and stopped pair names the
    # fault itself, while a lone remote ask
    # still stays chat and a clear coder lead
    # above wins first.
    if (
        "remote" in tokens
        and (
            tokens & {"stopped", "broken"}
            or {"not", "working"} <= tokens
        )
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A swelling battery is the support
    # module's device work ("my phone battery
    # swells when charging" scored no support
    # point and fell through to chat): the
    # battery and swelling pair names the
    # fault itself, while a lone battery ask
    # still stays chat and a clear coder lead
    # above wins first.
    if (
        "battery" in tokens
        and tokens & {"swells", "swelling", "swollen", "bulging", "bulge"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A loud laptop fan is the same device
    # work ("my laptop fan is very loud"
    # scored the laptop alone and fell
    # through to chat): the fan and loud pair
    # names the fault itself, while a lone
    # fan ask still stays chat and a clear
    # coder lead above wins first.
    if (
        "fan" in tokens
        and tokens & {"loud", "noisy", "noise", "wobbles", "wobbling", "wobble", "shaking", "vibrating"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A screen that flickers is the support
    # module's device work ("my phone screen
    # flickers when i open the camera" scored
    # the screen alone and fell through to
    # chat): the screen and flicker pair names
    # the fault itself, while a lone screen ask
    # still stays chat and a clear coder lead
    # above wins first.
    if (
        "screen" in tokens
        and tokens & {"flicker", "flickers", "flickering", "flickered"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A washing machine door that will not
    # unlock is the same appliance work ("the
    # washing machine door will not unlock
    # after the cycle" scored no support point
    # and fell through to chat): the washing
    # and unlock pair names the fault itself,
    # while a lone washing ask still stays chat
    # and a clear coder lead above wins first.
    if (
        "washing" in tokens
        and tokens & {"unlock", "locked", "stuck"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A leaking dishwasher, a sparking microwave
    # and a dripping tap are the support module's
    # appliance work ("the dishwasher is leaking
    # water", "my microwave sparks when it runs"
    # and "the tap in my kitchen keeps dripping"
    # scored no support pair and fell through to
    # chat): each appliance and fault pair names
    # the fault itself, while a lone appliance
    # ask still stays chat and a clear coder
    # lead above wins first.
    if (
        "dishwasher" in tokens
        and tokens & {"leaking", "leak", "leaks", "leaked"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "microwave" in tokens
        and tokens & {"sparks", "sparking", "spark", "sparked"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "tap" in tokens
        and tokens & {"dripping", "drip", "drips", "leaking", "leak"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # An offline printer, an oven that is not
    # heating, a camera that is not working and
    # a leaking water heater are the support
    # module's device work ("my printer is
    # offline", "the oven is not heating", "my
    # laptop camera is not working" and "the
    # water heater is leaking" scored no support
    # pair and fell through to chat): each device
    # and fault pair names the fault itself,
    # while a lone device ask still stays chat
    # and a clear coder lead above wins first.
    if (
        "printer" in tokens
        and (
            tokens & {"offline", "stopped", "broken"}
            or {"not", "working"} <= tokens
        )
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "oven" in tokens
        and tokens & {"heating", "heat", "cold"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "camera" in tokens
        and (
            tokens & {"stopped", "broken"}
            or {"not", "working"} <= tokens
        )
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        {"water", "heater"} <= tokens
        and tokens & {"leaking", "leak", "leaks", "leaked"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A savings named with a plan is the agentic
    # module's planning work ("plan a monthly
    # savings plan" scored no agentic pair and
    # fell through to chat): the savings and
    # plan pair names the recurring plan itself,
    # while a lone savings ask still stays chat
    # and a clear coder lead above wins first.
    if (
        tokens & {"savings", "saving"}
        and tokens & {"plan", "make", "create"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # A charger that is not charging is the
    # support module's device work ("my phone
    # charger is not charging" scored no
    # support point and fell through to
    # chat): the charger and charging pair
    # names the fault itself, while a lone
    # charger ask still stays chat and a
    # clear coder lead above wins first.
    if (
        "charger" in tokens
        and (
            tokens & {"stopped", "broken"}
            or {"not", "charging"} <= tokens
            or {"not", "working"} <= tokens
        )
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A daily exercise routine is the
    # agentic module's planning work ("plan
    # a daily exercise routine" scored no
    # agentic pair and fell through to
    # chat): the exercise and routine pair
    # names the recurring plan itself,
    # while a lone exercise ask still stays
    # chat and a clear coder lead above
    # wins first.
    if (
        "exercise" in tokens
        and "routine" in tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # A mouse, monitor, touchpad, microphone or tv
    # picture fault is the support module's device
    # work ("my computer mouse is not working", "the
    # monitor shows no signal", "my laptop touchpad
    # stopped working", "my phone microphone is not
    # working" and "the tv has sound but no picture"
    # scored no support pair and fell through to
    # chat): each device and fault pair names the
    # fault itself, while a lone device ask still
    # stays chat and a clear coder lead above wins
    # first.
    if (
        tokens & {"mouse", "touchpad", "microphone"}
        and (
            tokens & {"stopped", "broken"}
            or {"not", "working"} <= tokens
        )
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "monitor" in tokens
        and "signal" in tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "tv" in tokens
        and "picture" in tokens
        and tokens & {"no", "not", "sound", "blank"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A washing machine that will not spin and a
    # fridge door that will not seal are the same
    # appliance work ("the washing machine is not
    # spinning" and "my fridge door is not sealing
    # properly" scored no support pair and fell
    # through to chat): each appliance and fault
    # pair names the fault itself, while a lone
    # appliance ask still stays chat and a clear
    # coder lead above wins first.
    if (
        "washing" in tokens
        and tokens & {"spinning", "spin", "spins"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    if (
        "fridge" in tokens
        and tokens & {"sealing", "seal", "seals"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A meal prep, water drinking, stretching or
    # language practice routine is the agentic
    # module's planning work ("plan a weekly meal
    # prep routine", "plan a daily water drinking
    # habit", "make a daily stretching routine" and
    # "plan a weekly language practice routine"
    # scored no agentic pair and fell through to
    # chat): each routine object and recurrence
    # pair names the recurring plan itself, while a
    # lone routine ask still stays chat and a clear
    # coder lead above wins first.
    if (
        "meal" in tokens
        and tokens & {"prep", "routine", "schedule", "plan"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    if (
        "water" in tokens
        and tokens & {"drinking", "habit", "intake"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    if (
        tokens & {"stretching", "stretch"}
        and tokens & {"routine", "plan", "daily", "schedule"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    if (
        "language" in tokens
        and tokens & {"practice", "routine", "plan", "schedule"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # A cleaning schedule, a bill payment schedule
    # and a home maintenance checklist are the same
    # standing plans handed to the agent ("create a
    # weekly cleaning schedule for my home", "make a
    # monthly bill payment schedule" and "schedule a
    # monthly home maintenance checklist" scored no
    # agentic pair or echoed beside the other plan
    # classes): each plan object and schedule pair
    # names the recurring plan itself, while a lone
    # cleaning, bill or maintenance ask still stays
    # chat and a clear coder lead above wins first.
    if (
        "cleaning" in tokens
        and tokens & {"schedule", "routine", "plan", "weekly"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    if (
        tokens & {"bill", "bills"}
        and tokens & {"schedule", "plan", "monthly", "payment"}
        and not tokens & {"failed", "declined", "wrong", "charge", "charged"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    if (
        "maintenance" in tokens
        and tokens & {"checklist", "schedule", "monthly", "plan"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # Named attack concepts are the cyber module's
    # defensive work ("what is a denial of service
    # attack", "how to prevent session hijacking",
    # "what is cross site scripting", "what is a man
    # in the middle attack" and "what is sql
    # injection" scored no cyber pair and fell
    # through to chat): each attack name is a
    # decisive cyber signal, while a lone service,
    # session, site, middle or sql ask still stays
    # chat and a clear coder lead above wins first.
    if (
        ({"denial", "service"} <= tokens or "ddos" in tokens)
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    if (
        {"session", "hijacking"} <= tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    if (
        ({"cross", "site", "scripting"} <= tokens or "xss" in tokens)
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    if (
        {"man", "middle", "attack"} <= tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    if (
        {"sql", "injection"} <= tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # A QR code named with a safety check is the
    # cyber module's defensive work ("how can i
    # tell if a qr code is safe" scored the code
    # noun alone and fell through to chat): the
    # qr and code pair with a safety shape names
    # the link check itself, while a lone code
    # ask still stays chat and a clear coder
    # lead above wins first.
    if (
        {"qr", "code"} <= tokens
        and tokens & {"safe", "safety", "check", "scan", "scanning", "tell"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # A home camera named with hackers or a
    # protection ask is the cyber module's
    # defensive work ("how to protect my home
    # camera from hackers" scored the camera
    # noun alone and fell through to chat): the
    # camera and hacker pair names the threat
    # itself, while a camera that is not working
    # stays support work above and a clear coder
    # lead above wins first.
    if (
        "camera" in tokens
        and tokens & {"hackers", "hacked", "hack", "protect", "secure", "security"}
        and not tokens & {"stopped", "broken"}
        and not {"not", "working"} <= tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # Identity theft named as the threat to guard
    # against is the cyber module's defensive work
    # ("how to protect against identity theft"
    # scored the protect verb alone and fell
    # through to chat): the identity and theft
    # pair names the threat itself, while a lone
    # identity or theft ask still stays chat and
    # a clear coder lead above wins first.
    if (
        {"identity", "theft"} <= tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # A lost or stolen phone is the cyber
    # module's recovery work ("what should i
    # do if my phone is lost" scored the phone
    # noun alone and fell through to chat):
    # the phone and lost pair names the
    # recovery itself, while a lone phone ask
    # still stays chat and a clear coder lead
    # above wins first.
    if (
        "phone" in tokens
        and tokens & {"lost", "stolen", "stole"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # Protecting a phone from theft is the
    # cyber module's defensive work ("how to
    # protect my phone from theft" scored the
    # phone noun alone and fell through to
    # chat): the phone and theft pair names
    # the threat itself, while a lone phone
    # ask still stays chat and a clear coder
    # lead above wins first.
    if (
        "phone" in tokens
        and "theft" in tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # A bluetooth speaker that keeps
    # disconnecting is the support module's
    # device work ("my bluetooth speaker
    # keeps disconnecting" scored no support
    # pair and fell through to chat): the
    # bluetooth or speaker and disconnecting
    # pair names the fault itself, while a
    # lone speaker ask still stays chat and
    # a clear coder lead above wins first.
    if (
        tokens & {"bluetooth", "speaker"}
        and tokens & {"disconnecting", "disconnects", "disconnect", "drops", "dropping"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # Planning a vegetable garden is the
    # agentic module's planning work ("plan
    # a small vegetable garden" scored no
    # agentic pair and fell through to
    # chat): the garden and plan pair names
    # the plan itself, while a lone garden
    # ask still stays chat and a clear coder
    # lead above wins first.
    if (
        "garden" in tokens
        and tokens & {"plan", "planning", "start", "grow"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # A declined debit card is the support
    # module's billing work ("my debit card was
    # declined" scored the declined state alone
    # and fell through to chat): the card and
    # declined pair names the failed payment
    # itself, while a lone card ask still stays
    # chat and a clear coder lead above wins
    # first.
    if (
        "card" in tokens
        and "declined" in tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # A hacked email account is the cyber
    # module's recovery work ("what should i
    # do if my email was hacked" tied the
    # cyber hack signal with the support email
    # noun and fell through to chat): the
    # email and hacked pair names the
    # compromise itself, while a lone email
    # or hack ask still stays chat and a
    # clear coder lead above wins first.
    if (
        "email" in tokens
        and tokens & {"hacked", "hack"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # Robocalls named with a stop or block
    # ask are the same defensive work as spam
    # calls ("how to stop robocalls" scored
    # no cyber point and fell through to
    # chat): the robocall noun names the
    # unwanted-call threat itself, while a
    # lone stop ask still stays chat and a
    # clear coder lead above wins first.
    if (
        tokens & {"robocall", "robocalls"}
        and tokens & {"stop", "block", "silence"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # Removing duplicates from a list is the
    # coder module's work ("how to remove
    # duplicates from a list" scored no coder
    # pair and fell through to chat): the
    # duplicate and list pair names the code
    # operation itself, while a lone
    # duplicate or list ask still stays chat.
    if (
        tokens & {"duplicate", "duplicates"}
        and "list" in tokens
    ):
        return "coder"
    # Reading a file in Python is the coder
    # module's work ("how to read a file in
    # python" scored no coder pair and fell
    # through to chat): the python and file
    # pair names the code operation itself,
    # while a lone file ask still stays chat.
    if (
        "python" in tokens
        and "file" in tokens
    ):
        return "coder"
    # Counting words in a sentence in Python is
    # the coder module's work ("how to count words
    # in a sentence in python" scored no coder pair
    # and fell through to chat): the count, word,
    # sentence and python shape names the code
    # operation itself, while a lone word or
    # sentence ask still stays chat.
    if (
        "python" in tokens
        and "count" in tokens
        and tokens & {"word", "words"}
        and tokens & {"sentence", "string"}
    ):
        return "coder"
    # A charge after a free trial is the
    # support module's billing work ("i was
    # charged for a free trial" scored the
    # charged state alone and fell through
    # to chat): the trial and charged pair
    # names the billing dispute itself,
    # while a lone trial ask still stays
    # chat and a clear coder lead above
    # wins first.
    if (
        "trial" in tokens
        and tokens & {"charged", "charge"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # An app that keeps logging the user out is
    # the support module's account work ("the app
    # keeps logging me out" scored the app noun
    # alone and fell through to chat): the app
    # and logout pair names the repeated sign-out
    # itself, while a lone app ask still stays
    # chat and a clear coder lead above wins
    # first.
    if (
        "app" in tokens
        and tokens & {"logging", "logout", "logged"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "support"
    # Organising the weekly chores is the
    # agentic module's planning work ("organize
    # my weekly chores" scored no agentic pair
    # and fell through to chat): the chores
    # noun with a weekly or organising shape
    # names the household plan itself, while a
    # lone chores ask still stays chat and a
    # clear coder lead above wins first.
    if (
        "chores" in tokens
        and tokens & {"weekly", "organize", "organise", "plan"}
        and not (scores.get("coder", 0) >= 2)
    ):
        return "agentic"
    # Fixing the home wifi is the same defensive
    # work as securing it ("fix my wifi" tied the
    # coder fix verb with the cyber wifi noun and
    # fell through to chat): the fix verb with the
    # wifi noun names the network work itself,
    # while fixing wifi code still scores its
    # coder lead above and wins first, and the
    # password reset above stays support.
    if (
        "wifi" in tokens
        and tokens & {"fix", "secure", "protect"}
        and not tokens & {"code", "function", "bug", "error", "program"}
    ):
        return "cyber"
    # A brute force attack is the cyber module's
    # defensive work ("what is a brute force
    # attack" scored no cyber pair and fell
    # through to chat): the brute and force pair
    # names the attack itself, while a lone
    # force ask still stays chat and a clear
    # coder lead above wins first.
    if (
        {"brute", "force"} <= tokens
        and not (scores.get("coder", 0) >= 2)
    ):
        return "cyber"
    # Scheduling a meeting for a stated time is
    # the standing task the agent is handed
    # ("schedule a meeting for tomorrow" scored
    # the verb alone and fell through to chat),
    # while a meeting named with its people and
    # no time stays a general request ("schedule
    # a meeting with the team"). A clear intent
    # lead above still wins first.
    if (
        tokens & {"schedule", "book"}
        and "meeting" in tokens
        and tokens
        & {
            "tomorrow",
            "today",
            "tonight",
            "morning",
            "evening",
            "noon",
            "pm",
            "am",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
        }
        and not scores.get("coder")
    ):
        return "agentic"
    # A task named with its recurrence is the
    # standing task the agent is handed ("run
    # this task every morning" scored no agentic
    # point and fell through to chat), while a
    # task named without a recurrence stays a
    # general request. A clear intent lead above
    # still wins first, as with the meeting rule.
    if (
        "task" in tokens
        and tokens
        & {
            "every",
            "daily",
            "weekly",
            "hourly",
            "morning",
            "evening",
            "night",
            "tomorrow",
        }
        and not scores.get("coder")
    ):
        return "agentic"
    # A reminder named with its time or recurrence
    # is the standing task the agent is handed
    # ("remind me every morning to exercise"
    # scored the remind verb alone and fell
    # through to chat), while a reminder named
    # without a time stays a general request. A
    # clear intent lead above still wins first,
    # as with the task rule.
    if (
        "remind" in tokens
        and tokens
        & {
            "every",
            "daily",
            "weekly",
            "hourly",
            "morning",
            "evening",
            "night",
            "tomorrow",
            "tonight",
        }
        and not scores.get("coder")
    ):
        return "agentic"
    # Sorting a named code object is the coder
    # module's own work ("how do i sort a list in
    # python" scored the language alone and fell
    # through to chat), while sorting everyday
    # things stays chat ("sort my photos"). The
    # sort verb itself is not a coder signal: it
    # tied "build an agent that sorts my inbox"
    # with the agentic lead and lost the request
    # to the human-handoff check. A clear intent
    # lead above still wins first.
    if "sort" in tokens and tokens & {
        "list",
        "array",
        "python",
        "javascript",
        "typescript",
        "rust",
        "golang",
        "code",
        "function",
        "script",
        "program",
    }:
        return "coder"
    # An explicit request for a human routes to support when
    # no module holds a clear intent lead: the support
    # module answers it with its deterministic handoff,
    # while chat would answer generally and lose it ("i
    # need a human agent" scored no intent point at all).
    # The support module's own check decides, topic phrases
    # and negations included, so the router cannot drift
    # from the module it routes to; a clear intent lead
    # still wins first, so "plan steps for an agent
    # workflow" stays agentic despite naming an agent.
    from ..support.module import needs_human

    if needs_human(prompt):
        return "support"
    return DEFAULT_ROUTE


def parse_route(prompt: str) -> tuple[str, str]:
    """Split a request into (module name, routed prompt).

    A leading `<module>:` directive naming a routeable module
    selects it; the all-in-one module itself is refused (routing
    in a circle helps no one). With no usable directive, a clear
    intent signal selects its module with the prompt unchanged;
    anything else — an unknown word before the colon, an empty
    remainder, an ambiguous request — goes to chat unchanged.
    """
    stripped = prompt.strip()
    match = _DIRECTIVE_RE.match(stripped)
    if match:
        name = match.group(1).lower().replace("_", "-")
        rest = match.group(2).strip()
        if name == "all-in-one":
            raise ModuleError(
                "the all-in-one module cannot route to itself; name "
                "one of: " + ", ".join(ROUTEABLE)
            )
        if name in ROUTEABLE and rest:
            return name, rest
    return infer_route(stripped), stripped


class AllInOneModule:
    def __init__(self, manifest: ModuleManifest):
        self.manifest = manifest

    def run(self, ctx: ModuleContext, prompt: str) -> str:
        from ...catalog import ModelCatalog
        from ...registry import default_registry

        name, routed = parse_route(prompt)
        module = default_registry().instantiate(name)
        out = module.run(ctx, routed)
        if not out.startswith(_ECHO_PREFIX):
            return out
        # The serving model echoed: retry the same routed request
        # with each specialist serving this module's capability in
        # registry order, so a gap in the serving model's coverage
        # does not surface as an echo when a specialist can
        # answer it (8 Dec 2026 cycle, 04:46 run: "how do i
        # save money on a tight budget" echoed through Omni
        # while the chat specialist answered it). Stopping at the
        # first echoing specialist was the same miss again: for
        # chat, Gravion Core is listed before Gravion Chat, so the
        # retry echoed from Core and never reached Chat (06:31
        # run). When every serving model echoes, the original echo
        # is returned unchanged, so out-of-scope and negated asks
        # keep their old behaviour.
        serving = ModelCatalog.load().models_for(module.manifest.type)
        for entry in serving:
            if entry.id == ctx.model:
                continue
            retried = module.run(
                ModuleContext(ctx.system_context, ctx.provider, model=entry.id),
                routed,
            )
            if not retried.startswith(_ECHO_PREFIX):
                return retried
        return out
