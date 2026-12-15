"""CoderModule — the coding assistant (Piece 2).

The coder module writes, reviews and explains code. It follows the
reference module's shape (manifest in, `run(ctx, prompt)` out) and
adds one piece of its own logic: **task detection**. A coding request
is one of three tasks — generate, review, explain — and each task
gets its own guidance appended to the deployment's system context,
so the same model behaves as a generator, a reviewer or a teacher
depending on what was actually asked.

Detection is deterministic and deliberately simple, in priority
order: an explicit "review:" / "explain:" style prefix; a request
that opens with a generation verb ("write code to explain…") is
generation and one that opens with an explanation verb ("explain
code review…") is explanation, even when a later noun phrase
mentions the other task; then a "code review" request or a review
or explain verb aimed at code ("can you review my code", "what
does this code do") anywhere in the request. A negated signal
does not count ("do not review, just explain this code" is an
explanation request). Anything else is generation. The rules
are small enough to state in a docstring
and pin in tests — no hidden heuristics.

The coder module is served by **Gravion Code**, whose first trained
bundle ships at Tier 2 in this piece (see data/models.json). A
deployment therefore configures its model to `gravion-code` (or uses
its own endpoint model id) before running coder; the runtime's
registry check refuses a model that does not serve the coder
capability instead of silently answering with the wrong model.
"""

from __future__ import annotations

import re

from ...registry import ModuleContext, ModuleManifest

TASK_GENERATE = "generate"
TASK_REVIEW = "review"
TASK_EXPLAIN = "explain"

TASK_GUIDANCE = {
    TASK_GENERATE: """

# Coder mode: generate
Write the code the user asked for, in the stack and style of the
codebase in context. Return complete, runnable code — no placeholders,
no TODO stubs — with a one-line note on how to run or test it.""",
    TASK_REVIEW: """

# Coder mode: review
Review the code the user supplied. Lead with correctness and security
problems, then clarity and performance. Cite the exact lines you mean,
explain why each point matters, and show the corrected snippet for
anything you flag. Do not rewrite the whole file unless asked.""",
    TASK_EXPLAIN: """

# Coder mode: explain
Explain the code the user supplied so a competent developer new to
this codebase can follow it: what it does, the flow of control and
data, and any non-obvious choices or pitfalls. Use the code's own
names; do not change the code.""",
}

_REVIEW_PREFIXES = ("review:", "review this", "review the", "please review")
_EXPLAIN_PREFIXES = ("explain:", "explain this", "explain the", "please explain")

# A request that opens with a generation verb is generation even
# when it later mentions explaining or reviewing ("write code to
# explain how sorting works" asks for code, not an explanation).
_GENERATE_OPENERS = (
    "write",
    "create",
    "build",
    "implement",
    "generate",
    "make",
    "develop",
    "code",
    "add",
    "fix",
    "refactor",
)

# An algorithm, method, implementation or (in this module's
# context) file is supplied code just as a function is: "can
# you review this algorithm?", "check this method for bugs"
# and "is this algorithm correct?" fell through to generation,
# so a request to examine existing code was answered with new
# code instead of the problems in it. A loop or a line is
# supplied code the same way: "explain this loop" and "trace
# through this loop" fell through the same way.
_CODE_OBJECT = (
    r"(?:code|function|script|snippet|program|module|class"
    r"|algorithm|method|implementation|file|loops?|lines?)"
)
# Adding comments/handling/logging/hints to named supplied
# code, or making named supplied code faster/cleaner, is
# work on that code even when the request opens with the
# generation verb ("add comments to this code", "make this
# code faster" answered as new code from scratch). The code
# object (or the pronoun aiming at it) is still required, so
# "add a login page", "add comments to this document" and
# "make this image smaller" keep their generation reading,
# and writing tests stays generation: new test code is what
# was asked for.
_ADD_MAKE_TRANSFORM_RES = (
    re.compile(
        r"\badd(?:ing)?\s+(?:comments?|error handling|logging|"
        r"type hints?|docstrings?)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bmake\b[^.?!]*\b" + _CODE_OBJECT + r"\b[^.?!]*"
        r"\b(?:faster|more readable|more efficient|more secure|"
        r"cleaner|shorter)\b"
    ),
    re.compile(
        r"\bmake\s+(?:this|it)\s+(?:faster|more readable|"
        r"more efficient|more secure|cleaner)\b"
    ),
)
# "Look over" / "go over" ask for a review just as plainly as
# "review" does ("look over this function please" fell through
# to generation, so a review request was answered with new code).
# Debugging and correctness questions about supplied code ask
# for the same review ("debug this code", "find the bug in
# this function", "is this code correct?", "what's wrong with
# this code?"): without them they fell through to generation,
# so a request to examine existing code was answered with new
# code instead of the problems in it. Bug-hunt verbs beyond
# "find" ("look for bugs", "spot the error") and bug-presence
# questions ("is there a bug in this code?", "where is the
# bug in this function?", "does this code have any bugs?")
# ask for the same examination and fell through the same way.
# A pronoun object aims "debug" at the supplied code just as
# plainly ("can you debug this?"), a vulnerability hunt is a
# bug hunt ("find vulnerabilities in this code"), and a
# broken-code statement ("my code is broken", "this function
# throws an error") asks for the same examination with the
# code named before the problem instead of after it.
_REVIEW_RES = (
    # Examination verbs ask for the same review as "review"
    # itself ("inspect this code", "examine this function",
    # "analyse this code", "critique this code", "look at
    # this code"): with only review/audit/check/look over
    # listed they fell through to generation, so a request
    # to examine existing code was answered with new code.
    # The code object is still required, so "inspect the
    # element" and "analyse this data" keep their readings.
    re.compile(
        r"\b(?:review|reviewing|audit|auditing|check|checking|"
        r"inspect|inspecting|examine|examining|analyse|analysing|"
        r"analyze|analyzing|critique|critiquing|evaluate|evaluating|"
        r"assess|assessing|look over|go over|look at|"
        r"take a look at|have a look at)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b"
    ),
    # A pronoun object aims the review at the supplied code
    # just as plainly ("can you review this?"), and a bare
    # clause-final "review" states the task with its object
    # left elliptical ("just review, do not rewrite"): both
    # fell through to generation, so a review request was
    # answered with new code. The clause-final form requires
    # the punctuation, so "explain the code review process"
    # keeps its explanation reading.
    re.compile(
        r"\b(?:review|audit|check|inspect|examine|analyse|analyze|"
        r"critique|evaluate|assess)\s+(?:this|that|it)\b"
    ),
    re.compile(r"\breview\s*(?:,|;|\.|$)"),
    re.compile(r"\bdebug(?:ging)?\b[^.?!]*\b" + _CODE_OBJECT + r"\b"),
    re.compile(r"\bdebug(?:ging)?\s+(?:this|it)\b"),
    re.compile(
        r"\b(?:find|look for|search for|spot|hunt for)\b[^.?!]*"
        r"\b(?:bugs?|errors?|problems?|issues?|vulnerabilit(?:y|ies)|flaws?)\b"
    ),
    re.compile(
        r"\b" + _CODE_OBJECT + r"\b[^.?!]*"
        r"\b(?:is|are|was|were|keeps?|keep)?\s*"
        r"(?:broken|failing|fails?|not working|throws?|throwing|crashes?|crashing)\b"
    ),
    re.compile(
        r"\b" + _CODE_OBJECT + r"\b[^.?!]*"
        r"\bwhat(?:'s| is| went) wrong\b"
    ),
    # The bug-presence nouns include the security spellings
    # ("any security holes in this code?", "any
    # vulnerabilities in this function?"): with only
    # bugs/errors/problems/issues listed, a security audit
    # question fell through to generation.
    re.compile(
        r"\b(?:is|are) there\b[^.?!]*"
        r"\b(?:bugs?|errors?|problems?|issues?|vulnerabilit(?:y|ies)|flaws?|holes?)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bany\b[^.?!]*"
        r"\b(?:bugs?|errors?|problems?|issues?|vulnerabilit(?:y|ies)|flaws?|holes?)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhere\b[^.?!]*"
        r"\b(?:bugs?|errors?|problems?|issues?|vulnerabilit(?:y|ies)|flaws?|holes?)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bdoes (?:this|the|it)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bhave\b[^.?!]*"
        r"\b(?:bugs?|errors?|problems?|issues?|vulnerabilit(?:y|ies)|flaws?|holes?)\b"
    ),
    # A handling question asks whether supplied code copes
    # with an input ("does this function handle errors?",
    # "can this code handle null input?", "will this handle
    # empty input?"): it asks for the correctness verdict
    # review gives, and fell through to generation.
    re.compile(
        r"\b(?:does|can|will|would) (?:this|the|it)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b[^.?!]*\bhandle\b"
    ),
    re.compile(r"\b(?:does|can|will|would) (?:this|it) handle\b"),
    # Runtime and memory questions ask for the same
    # performance assessment as the speed question below
    # ("how long does this code take?", "how much memory
    # does this use?"): without them they fell through to
    # generation.
    re.compile(
        r"\bhow long\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bhow much memory\b[^.?!]*\b(?:this|it|" + _CODE_OBJECT + r")\b"
    ),
    # A malfunction statement names the code before its
    # problem the same way a broken-code statement does
    # ("this code is too slow", "my code has a memory
    # leak", "this function leaks memory", "this code loops
    # forever", "the program hangs", "infinite loop in this
    # code"): without them they fell through to generation,
    # so a request to examine existing code was answered
    # with new code instead of the problem in it.
    re.compile(
        r"\b" + _CODE_OBJECT + r"\b[^.?!]*"
        r"\b(?:is|are|was|were)?\s*too slow\b"
    ),
    re.compile(
        r"\b" + _CODE_OBJECT + r"\b[^.?!]*"
        r"\b(?:has|have|leaks?|leaking)\b[^.?!]*\b(?:memory leak|leak|memory)\b"
    ),
    re.compile(
        r"\b" + _CODE_OBJECT + r"\b[^.?!]*"
        r"\b(?:hangs?|hanging|loops forever|looping forever)\b"
    ),
    re.compile(
        r"\binfinite loop\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bis (?:this|the|it)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:correct|secure|safe|valid|working|efficient|right)\b"
    ),
    # A compile/run question asks the same correctness verdict
    # as "does this code work?", and the future forms ("will
    # this code work?") ask it too: with only does/work listed,
    # "does this code compile?" fell through to generation.
    re.compile(
        r"\b(?:does|will|would|can) (?:this|the|it)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:work|compile|run)\b"
    ),
    # A speed question about supplied code asks for the
    # performance assessment review gives ("how fast is this
    # algorithm?", "how efficient is this code?"): without it
    # they fell through to generation.
    re.compile(
        r"\bhow (?:fast|efficient|slow)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is| went) wrong\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    # A wrong-behaviour statement names the code before its
    # problem the same way a broken-code statement does
    # ("this code gives the wrong output", "this script
    # returns None instead of a list", "the output is
    # wrong"): without them they fell through to generation,
    # so a request to examine existing code was answered
    # with new code instead of the problem in it.
    re.compile(
        r"\b" + _CODE_OBJECT + r"\b[^.?!]*"
        r"\b(?:gives?|returns?|outputs?|produces?)\b[^.?!]*"
        r"\b(?:wrong|incorrect|instead)\b"
    ),
    re.compile(
        r"\b(?:output|result)\b[^.?!]*\b(?:is|was)?\s*"
        r"(?:wrong|incorrect)\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is| went) wrong\b[^.?!]*"
        r"\b(?:output|result)\b"
    ),
    # Transform verbs aimed at supplied code ask for work on
    # that code, not new code from scratch ("annotate this
    # code", "translate this code to python", "convert this
    # function to javascript", "port this code to rust",
    # "optimise this code", "improve this function", "test
    # this code"): with only examination verbs listed they
    # fell through to generation. The code object (or the
    # pronoun aiming at the supplied code) is still required,
    # so "translate this document", "convert this csv to
    # json" and "test this hypothesis" keep their readings,
    # and a generation opener still wins ("write code to
    # annotate images").
    re.compile(
        r"\b(?:annotate|annotating|comment|commenting|translate|"
        r"translating|convert|converting|port|porting|optimise|"
        r"optimising|optimize|optimizing|improve|improving|test|"
        r"testing)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b"
    ),
    # The pronoun form must end the clause: "annotate this
    # text" names its own object and keeps its reading.
    re.compile(
        r"\b(?:annotate|translate|convert|port|optimise|optimize|"
        r"improve|test)\s+(?:this|it)"
        r"(?=\s*(?:[?.!,;]|$|please\b|for me\b))"
    ),
    # The remaining transform verbs aimed at supplied code
    # ask for the same work on that code ("simplify this
    # code", "clean up this function", "document this
    # code", "speed up this script", "harden this code"):
    # they fell through to generation. The code object (or
    # the clause-final pronoun) is still required, so
    # "simplify this fraction", "document this process" and
    # "speed up this process" keep their readings.
    re.compile(
        r"\b(?:simplify|simplifying|clean up|cleaning up|tidy|"
        r"tidying|shorten|shortening|document|documenting|"
        r"speed up|speeding up|harden|hardening|secure|securing|"
        r"deduplicate|deduplicating)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b"
    ),
    re.compile(
        r"\b(?:simplify|clean up|tidy|shorten|document|speed up|"
        r"harden|secure|deduplicate)\s+(?:this|it)"
        r"(?=\s*(?:[?.!,;]|$|please\b|for me\b))"
    ),
    # A performance or best-practices verdict about supplied
    # code asks for the same assessment review gives ("is
    # this code fast?", "how performant is this code?", "what
    # is the performance of this code?", "does this code
    # follow best practices?", "is this code idiomatic?"):
    # the speed/efficiency spellings already review, but these
    # fell through to generation. A code object must be named
    # in its code sense, so "is this car fast?", "how clean is
    # this room?" and "does this essay follow conventions?"
    # keep their readings, and a generation opener still wins.
    # Property questions (testable, documented, readable)
    # stay explain: they ask what the code is like, not for
    # the quality verdict.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:fast|performant|optimized|optimised|"
        r"scalable|idiomatic|clean)\b"
    ),
    re.compile(
        r"\bhow (?:performant|scalable|clean|optimized|optimised)"
        r" is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the performance\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\b(?:does|is) (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:follow|following) (?:the )?"
        r"(?:best practices|coding standards|conventions|"
        r"style guide)\b"
    ),
    re.compile(
        r"\bwhat (?:best practices|coding standards|conventions)"
        r" does (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bfollow\b"
    ),
    # A reliability or robustness verdict about supplied code
    # asks for the same assessment review gives ("is this
    # code reliable?", "how robust is this module?", "what is
    # the reliability of this code?", "is this code fault
    # tolerant?"): the secure/correct/fast spellings already
    # review, but these fell through to generation. A code
    # object must be named in its code sense, so "is this car
    # reliable?" and "how robust is this bridge?" keep their
    # readings, and a generation opener still wins. Property
    # questions (maintainable, readable, testable) stay
    # explain: they ask what the code is like, not for the
    # quality verdict. The well-maintained, well-commented,
    # well-factored, well-abstracted, well-encapsulated,
    # well-architected, well-engineered, well-crafted,
    # well-built and well-formed shapes belong here the same
    # way: their gerunds and nouns are left out, as they can
    # ask for that aspect of the code, an explanation.
    # Well-optimized/optimised is deliberately excluded: the
    # bare optimized/optimised assessment already reviews in
    # the is-form while the how-form generates, so the pair
    # stays ambiguous rather than flipping. The well-tuned,
    # well-calibrated, well-balanced, well-separated,
    # well-isolated, well-defined, well-specified,
    # well-typed, well-scoped and well-layered shapes belong
    # here the same way: probing showed every how/is form
    # fell through to generation with no ambiguous split, and
    # their gerunds and nouns are left out, as they can ask
    # for that aspect of the code, an explanation.
    # The well-named, well-ordered, well-placed,
    # well-positioned, well-aligned, well-matched,
    # well-suited, well-fitted, well-composed and
    # well-assembled shapes belong here the same way:
    # probing showed every how/is form fell through to
    # generation with no ambiguous split, and their gerunds
    # and nouns are left out, as they can ask for that
    # aspect of the code, an explanation.
    # The well-grouped, well-arranged, well-classed,
    # well-sorted, well-categorized/categorised,
    # well-clustered, well-divided and well-segmented
    # shapes belong here the same way: probing showed
    # every how/is form fell through to generation with
    # no ambiguous split, and their gerunds and nouns
    # are left out, as they can ask for that aspect of
    # the code, an explanation.
    # The well-batched, well-partitioned and
    # well-apportioned shapes belong here the same way:
    # probing showed every how/is form fell through to
    # generation with no ambiguous split, and their
    # gerunds and nouns are left out, as they can ask
    # for that aspect of the code, an explanation.
    # The well-allocated, well-distributed and
    # well-shared shapes belong here the same way:
    # probing showed every how/is form fell through to
    # generation with no ambiguous split, and their
    # gerunds and nouns are left out, as they can ask
    # for that aspect of the code, an explanation.
    # The well-proportioned and well-scaled shapes
    # belong here the same way: probing showed every
    # how/is form fell through to generation with no
    # ambiguous split, and their gerunds and nouns
    # are left out, as they can ask for that aspect
    # of the code, an explanation.
    # The well-decoupled, well-modularized and
    # well-modularised shapes belong here the same way:
    # probing showed every how/is form fell through to
    # generation with no ambiguous split, and their
    # gerunds and nouns are left out, as they can ask
    # for that aspect of the code, an explanation.
    # (The modularity noun already reads review, so it
    # keeps that reading; decoupling stays generate.)
    # The well-formatted, well-indented and well-spaced
    # shapes belong here the same way: probing showed
    # every how/is form fell through to generation with
    # no ambiguous split, and their gerunds and nouns
    # are left out, as they can ask for that aspect
    # of the code, an explanation.
    # The well-polished and well-refined shapes belong
    # here the same way: probing showed every how/is
    # form fell through to generation with no ambiguous
    # split, and their gerunds and nouns are left out,
    # as they can ask for that aspect of the code, an
    # explanation. The also-probed well-annotated and
    # well-simplified shapes are excluded: their gerunds
    # (annotating, simplifying) already review, so the
    # pair stays ambiguous rather than flipping. The
    # well-secured, well-hardened and well-checked shapes
    # are excluded the same way: their gerunds and nouns
    # already review. The well-verified and well-validated
    # shapes are excluded too: their is-forms already
    # review while their how-forms generate, so the pair
    # stays ambiguous rather than flipping.
    # The well-streamlined, well-labelled, well-covered,
    # well-sequenced and well-honed shapes belong here
    # the same way: probing showed every how/is form
    # fell through to generation with no ambiguous
    # split, and their gerunds and nouns are left out,
    # as they can ask for that aspect of the code, an
    # explanation. (Well-labelled is covered in both
    # spellings, labelled and labeled, as modelled and
    # modeled are.)
    # The well-planned, well-rounded, well-thought-out,
    # well-behaved and well-curated shapes belong here
    # the same way: probing showed every how/is form
    # fell through to generation with no ambiguous
    # split, and their gerunds and nouns are left out,
    # as they can ask for that aspect of the code, an
    # explanation. Excluded: well-tested and
    # well-documented, whose is-forms already explain
    # while their how-forms generate; well-secured,
    # well-reviewed, well-audited, well-checked,
    # well-inspected and well-examined, whose gerunds
    # already review. Excluded this run: well-received,
    # whose gerund (receiving) already reviews.
    # The well-reasoned, well-argued, well-supported,
    # well-grounded and well-established shapes belong
    # here the same way: probing showed every how/is
    # form fell through to generation with no ambiguous
    # split, and their gerunds and nouns are left out,
    # as they can ask for that aspect of the code, an
    # explanation. The well-thought, well-chosen,
    # well-considered, well-informed, well-judged,
    # well-proven, well-regarded, well-timed, well-meant,
    # well-run, well-known, well-executed,
    # well-implemented and well-constructed shapes join
    # them this run on the same probe: every how/is form
    # generated, every gerund and noun form generated,
    # with no ambiguous split, and the gerunds
    # (thinking, choosing, considering, informing,
    # judging, proving, regarding, timing, meaning,
    # running, knowing, executing, implementing,
    # constructing) and nouns (thought, choice,
    # consideration, information, judgement, proof,
    # regard, timing, meaning, run, knowledge,
    # execution, implementation, construction) stay
    # generate for the same reason.
    # The well-conceived, well-founded, well-justified,
    # well-substantiated, well-evidenced, well-deliberated,
    # well-weighed, well-intentioned, well-motivated,
    # well-aimed and well-defended shapes join them this
    # run on the same probe: every how/is form generated,
    # every gerund and noun form generated, with no
    # ambiguous split, and the gerunds (conceiving,
    # founding, justifying, substantiating, evidencing,
    # deliberating, weighing, intending, motivating,
    # aiming, defending) and nouns (conception,
    # foundation, justification, substantiation,
    # evidence, deliberation, weight, intention,
    # motivation, aim, defence) stay generate for the
    # same reason. The well-targeted, well-focused/
    # focussed, well-articulated, well-expressed,
    # well-presented, well-illustrated, well-demonstrated,
    # well-phrased, well-worded and well-shaped shapes
    # join them the same way: probing showed every
    # how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their
    # gerunds (targeting, focusing, articulating,
    # expressing, presenting, illustrating,
    # demonstrating, phrasing, wording, shaping) and
    # nouns (target, focus, articulation, expression,
    # presentation, illustration, demonstration,
    # phrasing, wording, shape) stay generate for the
    # same reason. Excluded this run: well-described,
    # whose gerund (describing) already explains, and
    # well-purposed, whose noun (purpose) already
    # explains, so both pairs stay ambiguous rather
    # than flipping. The well-measured, well-weighted,
    # well-reckoned, well-counted, well-gauged and
    # well-appraised shapes join them this run on the
    # same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous
    # split, and their gerunds (measuring, weighing,
    # reckoning, counting, gauging, appraising) and
    # nouns (measure, weight, reckoning, count, gauge,
    # appraisal) stay generate for the same reason.
    # The well-paced, well-synchronized,
    # well-orchestrated, well-choreographed and
    # well-staged shapes join them this run on the
    # same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous
    # split, and their gerunds (pacing, synchronizing,
    # orchestrating, choreographing, staging) and
    # nouns (pace, synchronization, orchestration,
    # choreography, staging) stay generate for the
    # same reason. Excluded this run: well-coordinated,
    # whose gerund (coordinating) and noun
    # (coordination) already review, so the pair stays
    # ambiguous rather than flipping.
    # The well-accelerated, well-parallelized,
    # well-vectorized, well-memoized, well-threaded,
    # well-multithreaded, well-concurrent and
    # well-pipelined shapes join them this run on the
    # same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous
    # split, and their gerunds (accelerating,
    # parallelizing, vectorizing, memoizing, threading,
    # multithreading, pipelining) and nouns
    # (acceleration, parallelization, vectorization,
    # memoization, threading, multithreading,
    # concurrency, pipelining) stay generate for the
    # same reason. Excluded this run: well-optimized,
    # whose is-form and gerund (optimizing) already
    # review; well-cached, whose is-form already
    # explains; well-hardened, whose gerund and noun
    # (hardening) already review; well-annotated,
    # whose gerund (annotating) already reviews;
    # well-explained, whose gerund (explaining)
    # already explains; and well-verified, whose
    # is-form and noun (verification) already review.
    # Well-concurrent has no distinct gerund, so its
    # noun (concurrency) is the checked form.
    # The well-encrypted, well-sanitized and
    # well-fortified shapes join them this run on the
    # same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous
    # split, and their gerunds (encrypting, sanitizing,
    # fortifying) and nouns (encryption, sanitization/
    # sanitisation, fortification) stay generate for the
    # same reason. No member of this family was
    # excluded: none of the three was already review or
    # explain in any probed form.
    # The well-automated, well-generalized,
    # well-specialized, well-normalized and
    # well-parameterized shapes join them this run on
    # the same probe: every how/is form generated,
    # every gerund and noun form generated, with no
    # ambiguous split, and their gerunds (automating,
    # generalizing, specializing, normalizing,
    # parameterizing) and nouns (automation,
    # generalization, specialization, normalization,
    # parameterization) stay generate for the same
    # reason. Excluded again this run: well-coordinated,
    # re-probed this run — its gerund (coordinating)
    # and noun (coordination) already review, so the
    # pair stays ambiguous rather than flipping.
    # The well-compact, well-debounced, well-throttled,
    # well-profiled, well-benchmarked, well-instrumented,
    # well-queued, well-buffered, well-sharded,
    # well-replicated, well-pooled, well-prioritized,
    # well-compressed, well-minified, well-bundled,
    # well-tree-shaken, well-lazy-loaded and
    # well-prefetched shapes join them this run on the
    # same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous
    # split, and their gerunds (compacting, debouncing,
    # throttling, profiling, benchmarking,
    # instrumenting, queueing, buffering, sharding,
    # replicating, pooling, prioritizing, compressing,
    # minifying, bundling, tree-shaking, lazy-loading,
    # prefetching) and nouns (compactness, debounce,
    # throttle, profiling, benchmark, instrumentation,
    # queue, buffer, sharding, replication, pool,
    # priority, compression, minification, bundle,
    # tree-shaking, lazy-loading, prefetch) stay
    # generate for the same reason. Excluded again
    # this run: well-coordinated, re-probed this run —
    # its gerund (coordinating) and noun (coordination)
    # already review, so the pair stays ambiguous
    # rather than flipping.
    # The well-traced, well-metered, well-sampled,
    # well-paginated, well-retried, well-checkpointed,
    # well-versioned, well-migrated, well-seeded,
    # well-mocked, well-stubbed, well-fuzzed,
    # well-linted, well-sandboxed, well-containerized
    # and well-deployed shapes join them this run on
    # the same probe: every how/is form generated,
    # every gerund and noun form generated, with no
    # ambiguous split, and their gerunds (tracing,
    # metering, sampling, paginating, retrying,
    # checkpointing, versioning, migrating, seeding,
    # mocking, stubbing, fuzzing, linting, sandboxing,
    # containerizing, deploying) and nouns (tracing,
    # metering, sampling, pagination, retry,
    # checkpoint, versioning, migration, seeding,
    # mocking, stubbing, fuzzing, linting, sandboxing,
    # containerization, deployment) stay generate for
    # the same reason. Excluded again this run:
    # well-coordinated, re-probed this run — its gerund
    # (coordinating) and noun (coordination) already
    # review, so the pair stays ambiguous rather than
    # flipping.
    # The well-patched, well-refactored, well-restored,
    # well-recovered, well-backed-up, well-rolled-back,
    # well-feature-flagged, well-rate-limited,
    # well-load-balanced, well-canaried,
    # well-failover-ready and well-backed-off shapes
    # join them this run on the same probe: every
    # how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their
    # gerunds (patching, refactoring, restoring,
    # recovering, backing-up, rolling-back,
    # feature-flagging, rate-limiting, load-balancing,
    # canarying, failovering, backing-off) and nouns
    # (patching, refactoring, restoration, recovery,
    # backup, rollback, feature-flagging,
    # rate-limiting, load-balancing, canary, failover,
    # backoff) stay generate for the same reason.
    # Excluded again this run: well-coordinated,
    # re-probed this run — its gerund (coordinating)
    # and noun (coordination) already review, so the
    # pair stays ambiguous rather than flipping.
    # The well-snapshotted, well-mirrored, well-proxied,
    # well-gatewayed, well-meshed, well-federated,
    # well-autoscaled, well-provisioned, well-configured,
    # well-parameterised, well-templated, well-scaffolded,
    # well-generated, well-compiled, well-linked,
    # well-packaged, well-released, well-tagged,
    # well-branched, well-rebased, well-cherry-picked and
    # well-squashed shapes join them this run on the same
    # probe: every how/is form generated, every gerund and
    # noun form generated, with no ambiguous split, and
    # their gerunds (snapshotting, mirroring, proxying,
    # gatewaying, meshing, federating, autoscaling,
    # provisioning, configuring, parameterising,
    # templating, scaffolding, generating, compiling,
    # linking, packaging, releasing, tagging, branching,
    # rebasing, cherry-picking, squashing) and nouns
    # (snapshot, mirroring, proxying, gateway, meshing,
    # federation, autoscaling, provisioning,
    # configuration, parameterisation, templating,
    # scaffolding, generation, compilation, linking,
    # packaging, release, tagging, branching, rebase,
    # cherry-pick, squash) stay generate for the same
    # reason. Excluded again this run: well-coordinated,
    # re-probed this run — its gerund (coordinating) and
    # noun (coordination) already review, so the pair
    # stays ambiguous rather than flipping.
    # The well-hosted, well-served, well-routed,
    # well-forwarded, well-redirected, well-warmed,
    # well-primed, well-rotated, well-renewed,
    # well-revoked, well-expired, well-refreshed and
    # well-synced shapes join them this run on the same
    # probe: every how/is form generated, every gerund and
    # noun form generated, with no ambiguous split, and
    # their gerunds (hosting, serving, routing,
    # forwarding, redirecting, warming, priming,
    # rotating, renewing, revoking, expiring,
    # refreshing, syncing) and nouns (hosting, serving,
    # routing, forwarding, redirection, warming,
    # priming, rotation, renewal, revocation, expiry,
    # refresh, sync) stay generate for the same reason.
    # Excluded this run: well-cached, a split — its
    # how-form generates but its is-form already
    # explains; and well-coordinated, re-probed this
    # run — its gerund (coordinating) and noun
    # (coordination) already review, so the pair stays
    # ambiguous rather than flipping.
    # The well-drained, well-flushed, well-compacted,
    # well-vacuumed, well-cooled, well-heated,
    # well-frozen, well-thawed, well-shipped,
    # well-stored, well-warehoused, well-flagged,
    # well-marked, well-stamped, well-sealed,
    # well-dated, well-booked and well-reserved shapes
    # join them this run on the same probe: every how/is
    # form generated, every gerund and noun form
    # generated, with no ambiguous split, and their
    # gerunds (draining, flushing, compacting,
    # vacuuming, cooling, heating, freezing, thawing,
    # shipping, storing, warehousing, flagging,
    # marking, stamping, sealing, dating, booking,
    # reserving) and nouns (drainage, flush, compaction,
    # vacuum, cooling, heating, freeze, thaw, shipment,
    # storage, warehousing, flag, mark, stamp, seal,
    # date, booking, reservation) stay generate for the
    # same reason. Excluded this run: well-indexed,
    # well-delivered, well-inventoried, well-checked,
    # well-reported and well-scheduled, whose gerunds
    # and nouns already review; well-analyzed and
    # well-inspected, whose gerunds already review; and
    # well-signed, whose noun (signature) already
    # explains; and well-cached and well-coordinated
    # stay excluded, re-probed this run.
    # The well-painted, well-printed, well-bound,
    # well-wrapped, well-boxed, well-crated,
    # well-palletized, well-graded, well-priced,
    # well-costed, well-invoiced, well-billed,
    # well-paid, well-refunded, well-credited,
    # well-debited, well-settled, well-cleared,
    # well-reconciled, well-rejected, well-returned,
    # well-replaced, well-repaired and well-serviced
    # shapes join them this run on the same probe: every
    # how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their
    # gerunds (painting, printing, binding, wrapping,
    # boxing, crating, palletizing, grading, pricing,
    # costing, invoicing, billing, paying, refunding,
    # crediting, debiting, settling, clearing,
    # reconciling, rejecting, returning, replacing,
    # repairing, servicing) and nouns (paint, print,
    # binding, wrapping, boxing, crating, palletization,
    # grade, price, cost, invoice, billing, payment,
    # refund, credit, debit, settlement, clearance,
    # reconciliation, rejection, return, replacement,
    # repair, service) stay generate for the same
    # reason. Excluded this run: well-audited and
    # well-exchanged, whose gerunds (auditing,
    # exchanging) and nouns (audit, exchange) already
    # review; well-certified, well-licensed,
    # well-permitted, well-authorized, well-approved
    # and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached
    # and well-coordinated stay excluded, re-probed
    # this run.
    # The well-cleaned, well-washed, well-scrubbed, well-
    # waxed, well-buffed, well-sanded, well-varnished,
    # well-lacquered, well-stained, well-dyed, well-
    # bleached, well-ironed, well-pressed, well-folded,
    # well-hung, well-dried, well-aired, well-ventilated,
    # well-insulated, well-soundproofed, well-
    # waterproofed, well-fireproofed, well-rustproofed and
    # well-childproofed shapes join them this run on the
    # same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous
    # split, and their gerunds (cleaning, washing,
    # scrubbing, waxing, buffing, sanding, varnishing,
    # lacquering, staining, dyeing, bleaching, ironing,
    # pressing, folding, hanging, drying, airing,
    # ventilating, insulating, soundproofing,
    # waterproofing, fireproofing, rustproofing,
    # childproofing) and nouns (clean, wash, scrub, wax,
    # buff, sand, varnish, lacquer, stain, dye, bleach,
    # iron, press, fold, hang, dryness, air, ventilation,
    # insulation, soundproofing, waterproofing,
    # fireproofing, rustproofing, childproofing) stay
    # generate for the same reason. Excluded this run:
    # well-polished already reviews (how/is review, gerund
    # polishing and noun polish generate); well-audited
    # and well-exchanged, whose gerunds (auditing,
    # exchanging) and nouns (audit, exchange) already
    # review; well-certified, well-licensed, well-
    # permitted, well-authorized, well-approved and well-
    # accepted stay split-excluded (how-form generates,
    # is-form already reviews); well-cached and well-
    # coordinated stay excluded, re-probed this run.
    # The well-mopped, well-dusted, well-swept,
    # well-rinsed, well-soaked, well-shined,
    # well-brightened, well-whitened, well-darkened,
    # well-lightened, well-softened, well-loosened,
    # well-tightened, well-straightened, well-flattened,
    # well-smoothed, well-roughened, well-sharpened,
    # well-dulled, well-chilled, well-melted, well-boiled,
    # well-baked, well-fried, well-roasted, well-toasted,
    # well-grilled, well-steamed, well-smoked, well-cured,
    # well-pickled, well-fermented, well-aged,
    # well-seasoned, well-flavored, well-sweetened,
    # well-salted, well-peppered, well-buttered,
    # well-oiled, well-greased and well-lubricated shapes
    # join them this run on the same probe: every how/is
    # form generated, every gerund and noun form
    # generated, with no ambiguous split, and their
    # gerunds (mopping, dusting, sweeping, rinsing,
    # soaking, shining, brightening, whitening, darkening,
    # lightening, softening, loosening, tightening,
    # straightening, flattening, smoothing, roughening,
    # sharpening, dulling, chilling, melting, boiling,
    # baking, frying, roasting, toasting, grilling,
    # steaming, smoking, curing, pickling, fermenting,
    # aging, seasoning, flavoring, sweetening, salting,
    # peppering, buttering, oiling, greasing, lubricating)
    # and nouns (mop, dust, sweep, rinse, soak, shine,
    # brightness, whiteness, darkness, lightness,
    # softness, looseness, tightness, straightness,
    # flatness, smoothness, roughness, sharpness,
    # dullness, chill, melt, boil, bake, fry, roast,
    # toast, grill, steam, smoke, cure, pickle,
    # fermentation, age, seasoning, flavor, sweetness,
    # salt, pepper, butter, oil, grease, lubrication) stay
    # generate for the same reason. Excluded this run:
    # well-hardened, whose gerund hardening already
    # reviews (noun hardness generates), and
    # well-stiffened, whose noun stiffness already reviews
    # (gerund stiffening generates); well-polished already
    # reviews; well-audited and well-exchanged, whose
    # gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded,
    # re-probed this run.
    # The well-cut, well-sliced, well-diced, well-chopped,
    # well-minced, well-ground, well-grated, well-shredded,
    # well-peeled, well-cored, well-hulled, well-shelled,
    # well-cracked, well-crushed, well-mashed, well-blended,
    # well-whisked, well-beaten, well-stirred, well-mixed,
    # well-kneaded, well-rolled and well-stretched shapes join
    # them this run on the same probe: every how/is form
    # generated, every gerund and noun form generated, with no
    # ambiguous split, and their gerunds (cutting, slicing,
    # dicing, chopping, mincing, grinding, grating, shredding,
    # peeling, coring, hulling, shelling, cracking, crushing,
    # mashing, blending, whisking, beating, stirring, mixing,
    # kneading, rolling, stretching) and nouns (cut, slice,
    # dice, chop, mince, grind, grate, shred, peel, core,
    # hull, shell, crack, crush, mash, blend, whisk, beat,
    # stir, mix, knead, roll, stretch) stay generate for the
    # same reason. Excluded this run: well-hardened, whose
    # gerund hardening already reviews (noun hardness
    # generates), and well-stiffened, whose noun stiffness
    # already reviews (gerund stiffening generates); well-
    # polished, well-seeded and well-folded already review;
    # well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-
    # permitted, well-authorized, well-approved and well-
    # accepted stay split-excluded (how-form generates, is-
    # form already reviews); well-cached and well-coordinated
    # stay excluded, re-probed this run.
    # The well-poured, well-spread, well-scooped,
    # well-plated, well-garnished, well-dressed,
    # well-stuffed, well-filled, well-packed, well-stacked,
    # well-heaped, well-mounded, well-swirled,
    # well-drizzled, well-sprinkled, well-glazed,
    # well-frosted, well-iced, well-whipped and
    # well-churned shapes join them this run on the same
    # probe: every how/is form generated, every gerund and
    # noun form generated, with no ambiguous split, and
    # their gerunds (pouring, spreading, scooping, plating,
    # garnishing, dressing, stuffing, filling, packing,
    # stacking, heaping, mounding, swirling, drizzling,
    # sprinkling, glazing, frosting, icing, whipping,
    # churning) and nouns (pour, spread, scoop, plate,
    # garnish, dress, stuffing, fill, pack, stack, heap,
    # mound, swirl, drizzle, sprinkle, glaze, frosting,
    # icing, whip, churn) stay generate for the same
    # reason. Excluded, re-probed this run: well-hardened
    # and well-stiffened (gerund/noun already review in
    # part); well-polished, well-seeded and well-folded
    # already review; well-audited and well-exchanged,
    # whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted
    # stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated
    # stay excluded.
    # The well-carved, well-trimmed, well-shaved,
    # well-squeezed, well-strained, well-filtered,
    # well-sifted, well-topped, well-coated, well-crusted,
    # well-breaded, well-battered, well-marinated,
    # well-brined, well-canned, well-jarred and
    # well-bottled shapes join them this run on the same
    # probe: every how/is form generated, every gerund and
    # noun form generated, with no ambiguous split, and
    # their gerunds (carving, trimming, shaving, squeezing,
    # straining, filtering, sifting, topping, coating,
    # crusting, breading, battering, marinating, brining,
    # canning, jarring, bottling) and nouns (carve, trim,
    # shave, squeeze, strain, filter, sift, top, coat,
    # crust, bread, batter, marinade, brine, can, jar,
    # bottle) stay generate for the same reason. Excluded,
    # re-probed this run: well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review;
    # well-audited and well-exchanged, whose gerunds and
    # nouns already review; well-certified, well-licensed,
    # well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates,
    # is-form already reviews); well-cached and
    # well-coordinated stay excluded.
    # The well-seared, well-braised, well-stewed,
    # well-simmered, well-poached, well-blanched,
    # well-parboiled, well-scalded, well-singed,
    # well-charred, well-blackened, well-browned,
    # well-crisped, well-caramelized, well-candied,
    # well-sugared, well-honeyed, well-spiced, well-herbed
    # and well-sauced shapes join them this run on the same
    # probe: every how/is form generated, every gerund and
    # noun form generated, with no ambiguous split, and
    # their gerunds (searing, braising, stewing, simmering,
    # poaching, blanching, parboiling, scalding, singeing,
    # charring, blackening, browning, crisping,
    # caramelizing, candying, sugaring, honeying, spicing,
    # herbing, saucing) and nouns (sear, braise, stew,
    # simmer, poach, blanch, parboil, scald, singe, char,
    # blacken, brown, crisp, caramel, candy, sugar, honey,
    # spice, herb, sauce) stay generate for the same reason.
    # Excluded, re-probed this run: well-hardened and
    # well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds
    # and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded.
    # The well-soured, well-bittered, well-tarted,
    # well-zested, well-juiced, well-pulped, well-pureed,
    # well-sieved, well-defrosted, well-reheated,
    # well-preheated, well-overcooked, well-undercooked,
    # well-pressure-cooked, well-deep-fried,
    # well-pan-fried, well-stir-fried, well-air-fried,
    # well-oven-baked and well-sun-dried shapes join them
    # this run on the same probe: every how/is form
    # generated, every gerund and noun form generated,
    # with no ambiguous split, and their gerunds (souring,
    # bittering, tarting, zesting, juicing, pulping,
    # pureeing, sieving, defrosting, reheating,
    # preheating, overcooking, undercooking,
    # pressure-cooking, deep-frying, pan-frying,
    # stir-frying, air-frying, oven-baking, sun-drying)
    # and nouns (sour, bitter, tart, zest, juice, pulp,
    # puree, sieve, defrost, reheat, preheat, overcook,
    # undercook, pressure-cook, deep-fry, pan-fry,
    # stir-fry, air-fry, oven-bake, sun-dry) stay generate
    # for the same reason. Excluded, re-probed this run:
    # well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and
    # well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose
    # gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded.
    # The well-brewed, well-distilled, well-percolated,
    # well-infused, well-steeped, well-extracted,
    # well-concentrated, well-diluted, well-thickened,
    # well-thinned, well-reduced, well-evaporated,
    # well-condensed, well-crystallized, well-granulated,
    # well-powdered, well-flaked, well-crumbled,
    # well-microwaved and well-tempered shapes join them
    # this run on the same probe: every how/is form
    # generated, every gerund and noun form generated,
    # with no ambiguous split, and their gerunds (brewing,
    # distilling, percolating, infusing, steeping,
    # extracting, concentrating, diluting, thickening,
    # thinning, reducing, evaporating, condensing,
    # crystallizing, granulating, powdering, flaking,
    # crumbling, microwaving, tempering) and nouns (brew,
    # distill, percolate, infuse, steep, extract,
    # concentrate, dilute, thicken, thin, reduce,
    # evaporate, condense, crystallize, granulate, powder,
    # flake, crumble, microwave, temper) stay generate
    # for the same reason. Excluded, re-probed this run:
    # well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and
    # well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose
    # gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded.
    # The well-woven, well-knitted, well-stitched,
    # well-embroidered, well-quilted, well-spun,
    # well-twisted, well-braided, well-tied, well-knotted,
    # well-laced, well-buttoned, well-zipped, well-belted,
    # well-strapped, well-buckled, well-hooked, well-pinned,
    # well-nailed and well-screwed shapes join them
    # this run on the same probe: every how/is form
    # generated, every gerund and noun form generated,
    # with no ambiguous split, and their gerunds (weaving,
    # knitting, stitching, embroidering, quilting,
    # spinning, twisting, braiding, tying, knotting,
    # lacing, buttoning, zipping, belting, strapping,
    # buckling, hooking, pinning, nailing, screwing) and
    # nouns (weave, knit, stitch, embroider, quilt, spin,
    # twist, braid, tie, knot, lace, button, zip, belt,
    # strap, buckle, hook, pin, nail, screw) stay generate
    # for the same reason. Excluded, re-probed this run:
    # well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and
    # well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose
    # gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed,
    # well-patched, well-carved and well-sealed already
    # review.
    # The well-hemmed, well-sewn, well-mended, well-darned,
    # well-pleated, well-gathered, well-ruched, well-smocked,
    # well-appliqued, well-fringed, well-tasseled, well-
    # beaded, well-sequined, well-studded, well-riveted, well-
    # welded, well-soldered, well-glued, well-taped and well-
    # clamped shapes join them this run on the same probe:
    # every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (hemming, sewing, mending, darning, pleating, gathering,
    # ruching, smocking, appliqueing, fringing, tasseling,
    # beading, sequining, studding, riveting, welding,
    # soldering, gluing, taping, clamping) and nouns (hem,
    # sew, mend, darn, pleat, gather, ruche, smock, applique,
    # fringe, tassel, bead, sequin, stud, rivet, weld, solder,
    # glue, tape, clamp) stay generate for the same reason.
    # Excluded, re-probed this run: well-drained already
    # reviews and well-slow-cooked, whose gerund already
    # reviews; well-hardened and well-stiffened (gerund/noun
    # already review in part); well-polished, well-seeded and
    # well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-
    # authorized, well-approved and well-accepted stay split-
    # excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-
    # dyed, well-bleached, well-ironed, well-pressed, well-
    # patched, well-carved and well-sealed already review.
    # The well-bolted, well-hinged, well-latched, well-locked,
    # well-chained, well-shackled, well-padlocked, well-barred,
    # well-gated, well-fenced, well-walled, well-roofed, well-
    # floored, well-tiled, well-carpeted, well-curtained, well-
    # shuttered, well-paneled, well-plastered and well-bricked
    # shapes join them this run on the same probe: every how/is
    # form generated, every gerund and noun form generated, with
    # no ambiguous split, and their gerunds (bolting, hinging,
    # latching, locking, chaining, shackling, padlocking, barring,
    # gating, fencing, walling, roofing, flooring, tiling,
    # carpeting, curtaining, shuttering, paneling, plastering,
    # bricking) and nouns (bolt, hinge, latch, lock, chain,
    # shackle, padlock, bar, gate, fence, wall, roof, floor, tile,
    # carpet, curtain, shutter, panel, plaster, brick) stay
    # generate for the same reason. Excluded, re-probed this run:
    # well-glazed already reviews; well-drained already reviews
    # and well-slow-cooked, whose gerund already reviews; well-
    # hardened and well-stiffened (gerund/noun already review in
    # part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and
    # nouns already review; well-certified, well-licensed, well-
    # permitted, well-authorized, well-approved and well-accepted
    # stay split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-
    # patched, well-carved and well-sealed already review.
    # The well-paved, well-cobbled, well-gravelled, well-
    # mortared, well-grouted, well-caulked, well-wired, well-
    # plumbed, well-vented, well-ducted, well-piped, well-
    # cabled, well-socketed, well-switched, well-fused, well-
    # earthed, well-bonded, well-anchored, well-braced and
    # well-propped shapes join them this run on the same
    # probe: every how/is form generated, every gerund and
    # noun form generated, with no ambiguous split, and their
    # gerunds (paving, cobbling, gravelling, mortaring,
    # grouting, caulking, wiring, plumbing, venting, ducting,
    # piping, cabling, socketing, switching, fusing, earthing,
    # bonding, anchoring, bracing, propping) and nouns (pave,
    # cobble, gravel, mortar, grout, caulk, wire, plumb, vent,
    # duct, pipe, cable, socket, switch, fuse, earth, bond,
    # anchor, brace, prop) stay generate for the same reason.
    # Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-
    # cooked, whose gerund already reviews; well-hardened and
    # well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds
    # and nouns already review; well-certified, well-licensed,
    # well-permitted, well-authorized, well-approved and well-
    # accepted stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated stay
    # excluded; well-dyed, well-bleached, well-ironed, well-
    # pressed, well-patched, well-carved and well-sealed
    # already review.
    # The well-planked, well-boarded, well-shingled, well-
    # thatched, well-slated, well-rendered, well-stuccoed, well-
    # weatherboarded, well-clapboarded, well-lintelled, well-
    # underpinned, well-piled, well-sheeted, well-decked, well-
    # bridged, well-tunneled, well-dammed, well-diked, well-
    # embanked and well-terraced shapes join them this run on
    # the same probe: every how/is form generated, every gerund
    # and noun form generated, with no ambiguous split, and
    # their gerunds (planking, boarding, shingling, thatching,
    # slating, rendering, stuccoing, weatherboarding,
    # clapboarding, lintelling, underpinning, piling, sheeting,
    # decking, bridging, tunneling, damming, diking, embanking,
    # terracing) and nouns (plank, board, shingle, thatch,
    # slate, render, stucco, weatherboard, clapboard, lintel,
    # underpin, pile, sheet, deck, bridge, tunnel, dam, dike,
    # embank, terrace) stay generate for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose
    # gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted, well-
    # authorized, well-approved and well-accepted stay split-
    # excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-
    # scaffolded already reviews.
    # The well-curbed, well-guttered, well-trussed, well-
    # girdered, well-beamed, well-joisted, well-raftered, well-
    # footed, well-silled, well-shored, well-buttressed, well-
    # vaulted, well-arched, well-domed, well-turreted, well-
    # strutted, well-battened, well-lagged, well-cleated and
    # well-bracketed shapes join them this run on the same
    # probe: every how/is form generated, every gerund and noun
    # form generated, with no ambiguous split, and their
    # gerunds (curbing, guttering, trussing, girdering, beaming,
    # joisting, raftering, footing, silling, shoring,
    # buttressing, vaulting, arching, doming, turreting,
    # strutting, battening, lagging, cleating, bracketing) and
    # nouns (curb, gutter, truss, girder, beam, joist, rafter,
    # foot, sill, shore, buttress, vault, arch, dome, turret,
    # strut, batten, lag, cleat, bracket) stay generate for the
    # same reason. Excluded, re-probed this run: well-glazed
    # already reviews; well-drained already reviews and well-
    # slow-cooked, whose gerund already reviews; well-hardened
    # and well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds
    # and nouns already review; well-certified, well-licensed,
    # well-permitted, well-authorized, well-approved and well-
    # accepted stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated stay
    # excluded; well-dyed, well-bleached, well-ironed, well-
    # pressed, well-patched, well-carved and well-sealed
    # already review; well-scaffolded already reviews.
    # The well-mullioned, well-transomed, well-casemented, well-
    # dormered, well-gabled, well-hipped, well-mansarded, well-
    # gambrelled, well-jerkinheaded, well-parapeted, well-
    # crenellated, well-machicolated, well-corbelled, well-
    # dentilled, well-modillioned, well-rusticated, well-quoined,
    # well-ashlarred, well-rubbled and well-coursed shapes join them
    # this run on the same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous split, and
    # their gerunds (mullioning, transoming, casementing, dormering,
    # gabling, hipping, mansarding, gambrelling, jerkinheading,
    # parapeting, crenellating, machicolating, corbelling,
    # dentilling, modillioning, rusticating, quoining, ashlarring,
    # rubbling, coursing) and nouns (mullion, transom, casement,
    # dormer, gable, hip, mansard, gambrel, jerkinhead, parapet,
    # crenellation, machicolation, corbel, dentil, modillion,
    # rustication, quoin, ashlar, rubble, course) stay generate for
    # the same reason. Excluded, re-probed this run: well-glazed
    # already reviews; well-drained already reviews and well-slow-
    # cooked, whose gerund already reviews; well-hardened and well-
    # stiffened (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    # The well-pedimented, well-columned, well-pilastered, well-
    # friezed, well-corniced, well-eaved, well-soffited, well-
    # bargeboarded, well-verandahed, well-porched, well-balconied,
    # well-bayed, well-chimneyed, well-orielled, well-entablatured,
    # well-architraved, well-keystoned, well-voussoired, well-
    # imposted and well-abutted shapes join them this run on the
    # same probe: every how/is form generated, every gerund and
    # noun form generated, with no ambiguous split, and their
    # gerunds (pedimenting, columning, pilastering, friezing,
    # cornicing, eaving, soffiting, bargeboarding, verandahing,
    # porching, balconying, baying, chimneying, orielling,
    # entablaturing, architraving, keystoning, voussoiring,
    # imposting, abutting) and nouns (pediment, column, pilaster,
    # frieze, cornice, eave, soffit, bargeboard, verandah, porch,
    # balcony, bay, chimney, oriel, entablature, architrave,
    # keystone, voussoir, impost, abutment) stay generate for the
    # same reason. Excluded, re-probed this run: well-glazed
    # already reviews; well-drained already reviews and well-slow-
    # cooked, whose gerund already reviews; well-hardened and well-
    # stiffened (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    # The well-fenestrated, well-porticoed, well-colonnaded, well-
    # arcaded, well-cloistered, well-spired, well-pinnacled, well-
    # finialed, well-crocketed, well-traceried, well-lanceted, well-
    # splayed, well-chamfered, well-bevelled, well-moulded, well-
    # molded, well-panelled, well-coffered, well-ribbed and well-
    # groined shapes join them this run on the same probe: every
    # how/is form generated, every gerund and noun form generated,
    # with no ambiguous split, and their gerunds (fenestrating,
    # porticoing, colonnading, arcading, cloistering, spiring,
    # pinnacling, finialing, crocketing, tracerying, lanceting,
    # splaying, chamfering, bevelling, moulding, molding, panelling,
    # coffering, ribbing, groining) and nouns (fenestration,
    # portico, colonnade, arcade, cloister, spire, pinnacle, finial,
    # crocket, tracery, lancet, splay, chamfer, bevel, mould, mold,
    # panel, coffer, rib, groin) stay generate for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose
    # gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    # The well-shelved, well-cupboarded, well-closeted, well-
    # alcoved, well-recessed, well-niched, well-apsed, well-
    # chancelled, well-transepted, well-aisled, well-clerestoried,
    # well-triforied, well-galleried, well-mezzanined, well-
    # loggiaed, well-pergolaed, well-gazeboed, well-bossed, well-
    # lierned and well-tierceroned shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun
    # form generated, with no ambiguous split, and their gerunds
    # (shelving, cupboarding, closeting, alcoving, recessing,
    # niching, apsing, chancelling, transepting, aisling,
    # clerestorying, triforying, gallerying, mezzanining, loggiaing,
    # pergolaing, gazeboing, bossing, lierning, tierceroning) and
    # nouns (shelf, cupboard, closet, alcove, recess, niche, apse,
    # chancel, transept, aisle, clerestory, triforium, gallery,
    # mezzanine, loggia, pergola, gazebo, boss, lierne, tierceron)
    # stay generate for the same reason. Excluded, re-probed this
    # run: well-glazed already reviews; well-drained already reviews
    # and well-slow-cooked, whose gerund already reviews; well-
    # hardened and well-stiffened (gerund/noun already review in
    # part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and
    # nouns already review; well-certified, well-licensed, well-
    # permitted, well-authorized, well-approved and well-accepted
    # stay split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-
    # patched, well-carved and well-sealed already review; well-
    # scaffolded already reviews.
    # The well-balustraded, well-newelled, well-spindled,
    # well-treaded, well-risered, well-stringered, well-landinged,
    # well-staircased, well-banistered, well-voluted, well-stepped,
    # well-ramped, well-platformed, well-draped, well-blinded,
    # well-ceilinged, well-screened, well-latticed, well-trellised
    # and well-hedged shapes join them this run on the same probe:
    # every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (balustrading, newelling, spindling, treading, risering,
    # stringering, landing, staircasing, banistering, voluting,
    # stepping, ramping, platforming, draping, blinding, ceilinging,
    # screening, latticing, trellising, hedging) and nouns
    # (balustrade, newel, spindle, tread, riser, stringer, landing,
    # staircase, banister, volute, step, ramp, platform, drape,
    # blind, ceiling, screen, lattice, trellis, hedge) stay generate
    # for the same reason. Excluded, re-probed this run: well-glazed
    # already reviews; well-drained already reviews and
    # well-slow-cooked, whose gerund already reviews; well-hardened
    # and well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already review;
    # well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews.
    # The well-doored, well-windowed, well-handrailed, well-railed,
    # well-staired, well-skylighted, well-atticked, well-cellared,
    # well-basemented, well-lofted, well-garaged, well-kitchened,
    # well-bathroomed, well-bedroomed, well-hallwayed,
    # well-corridored, well-vestibuled, well-lobbied, well-foyered
    # and well-wardrobed shapes join them this run on the same
    # probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (dooring, windowing, handrailing, railing, stairing,
    # skylighting, atticking, cellaring, basementing, lofting,
    # garaging, kitchening, bathrooming, bedrooming, hallwaying,
    # corridoring, vestibuling, lobbying, foyering, wardrobing) and
    # nouns (door, window, handrail, rail, stair, skylight, attic,
    # cellar, basement, loft, garage, kitchen, bathroom, bedroom,
    # hallway, corridor, vestibule, lobby, foyer, wardrobe) stay
    # generate for the same reason. Excluded, re-probed this run:
    # well-glazed already reviews; well-drained already reviews and
    # well-slow-cooked, whose gerund already reviews; well-hardened
    # and well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already review;
    # well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews.
    # The well-framed, well-sunroomed, well-conservatoried, well-
    # atriumed, well-rotundaed, well-cupolaed, well-towered, well-
    # steepled, well-belfried, well-campaniled, well-minareted,
    # well-pagodaed, well-templed, well-chapelled, well-churched,
    # well-mosqued, well-synagogued, well-cathedraled, well-
    # basilicaed and well-abbeyed shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun
    # form generated, with no ambiguous split, and their gerunds
    # (framing, sunrooming, conservatorying, atriuming, rotundaing,
    # cupolaing, towering, steepling, belfrying, campaniling,
    # minareting, pagodaing, templing, chapelling, churching,
    # mosquing, synagoguing, cathedraling, basilicaing, abbeying)
    # and nouns (frame, sunroom, conservatory, atrium, rotunda,
    # cupola, tower, steeple, belfry, campanile, minaret, pagoda,
    # temple, chapel, church, mosque, synagogue, cathedral,
    # basilica, abbey) stay generate for the same reason. Excluded,
    # re-probed this run: well-glazed already reviews; well-drained
    # already reviews and well-slow-cooked, whose gerund already
    # reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded
    # already review; well-audited and well-exchanged, whose gerunds
    # and nouns already review; well-certified, well-licensed, well-
    # permitted, well-authorized, well-approved and well-accepted
    # stay split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-
    # patched, well-carved and well-sealed already review; well-
    # scaffolded already reviews.
    # The well-monasteried, well-prioryed, well-hermitaged, well-
    # convented, well-nunneryed, well-rectoryed, well-vicaraged,
    # well-parsonaged, well-mansed, well-presbyteried, well-barned,
    # well-cottaged, well-cabined, well-hutted, well-lodged, well-
    # inned, well-hoteled, well-moteled, well-hosteled and well-
    # dormitoried shapes join them this run on the same probe: every
    # how/is form generated, every gerund and noun form generated,
    # with no ambiguous split, and their gerunds (monasterying,
    # priorying, hermitaging, conventing, nunnerying, rectorying,
    # vicaraging, parsonaging, mansing, presbyterying, barning,
    # cottaging, cabining, hutting, lodging, inning, hoteling,
    # moteling, hosteling, dormitorying) and nouns (monastery,
    # priory, hermitage, convent, nunnery, rectory, vicarage,
    # parsonage, manse, presbytery, barn, cottage, cabin, hut,
    # lodge, inn, hotel, motel, hostel, dormitory) stay generate
    # for the same reason. Excluded, re-probed this run: well-glazed
    # already reviews; well-drained already reviews and well-slow-
    # cooked, whose gerund already reviews; well-hardened and well-
    # stiffened (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    # The well-apartmented, well-housed, well-mansioned, well-villaed,
    # well-bungalowed, well-chaleted, well-townhoused, well-penthoused,
    # well-duplexed, well-triplexed, well-condomed, well-studioed, well-
    # bedsitted, well-tenemented, well-brownstoned, well-rowhoused,
    # well-farmhoused, well-ranchhoused, well-lakehoused and well-
    # treehoused shapes join them this run on the same probe: every
    # how/is form generated, every gerund and noun form generated, with
    # no ambiguous split, and their gerunds (apartmenting, housing,
    # mansioning, villaing, bungalowing, chaleting, townhousing,
    # penthousing, duplexing, triplexing, condoing, studioing,
    # bedsitting, tenementing, brownstoning, rowhousing, farmhousing,
    # ranchhousing, lakehousing, treehousing) and nouns (apartment,
    # house, mansion, villa, bungalow, chalet, townhouse, penthouse,
    # duplex, triplex, condo, studio, bedsit, tenement, brownstone,
    # rowhouse, farmhouse, ranchhouse, lakehouse, treehouse) stay
    # generate for the same reason. Excluded, re-probed this run: well-
    # glazed already reviews; well-drained already reviews and well-
    # slow-cooked, whose gerund already reviews; well-hardened and well-
    # stiffened (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews.
    # The well-boathoused, well-guesthoused, well-clubhoused, well-
    # playhoused, well-dollhoused, well-greenhoused, well-storehoused,
    # well-icehoused, well-powerhoused, well-customhoused, well-
    # courthoused, well-jailhoused, well-workhoused, well-poorhoused,
    # well-almshoused, well-bunkhoused, well-roadhoused, well-
    # summerhoused, well-winterhoused and well-bathhoused shapes join them
    # this run on the same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous split, and their
    # gerunds (boathousing, guesthousing, clubhousing, playhousing,
    # dollhousing, greenhousing, storehousing, icehousing, powerhousing,
    # customhousing, courthousing, jailhousing, workhousing, poorhousing,
    # almshousing, bunkhousing, roadhousing, summerhousing, winterhousing,
    # bathhousing) and nouns (boathouse, guesthouse, clubhouse, playhouse,
    # dollhouse, greenhouse, storehouse, icehouse, powerhouse,
    # customhouse, courthouse, jailhouse, workhouse, poorhouse, almshouse,
    # bunkhouse, roadhouse, summerhouse, winterhouse, bathhouse) stay
    # generate for the same reason. Excluded, re-probed this run: well-
    # glazed already reviews; well-drained already reviews and well-slow-
    # cooked, whose gerund already reviews; well-hardened and well-
    # stiffened (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded already
    # reviews.
    # The well-firehoused, well-lighthoused, well-slaughterhoused, well-
    # packinghoused, well-countinghoused, well-clearinghoused, well-
    # boardinghoused, well-lodginghoused, well-eatinghoused, well-
    # alehoused, well-brewhoused, well-coffeehoused, well-teahoused, well-
    # washoused, well-bakehoused, well-smokehoused, well-springhoused,
    # well-millhoused, well-gatehoused and well-tollhoused shapes join
    # them this run on the same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous split, and their
    # gerunds (firehousing, lighthousing, slaughterhousing,
    # packinghousing, countinghousing, clearinghousing, boardinghousing,
    # lodginghousing, eatinghousing, alehousing, brewhousing,
    # coffeehousing, teahousing, washousing, bakehousing, smokehousing,
    # springhousing, millhousing, gatehousing, tollhousing) and nouns
    # (firehouse, lighthouse, slaughterhouse, packinghouse, countinghouse,
    # clearinghouse, boardinghouse, lodginghouse, eatinghouse, alehouse,
    # brewhouse, coffeehouse, teahouse, washouse, bakehouse, smokehouse,
    # springhouse, millhouse, gatehouse, tollhouse) stay generate for the
    # same reason. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked, whose
    # gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-seeded and
    # well-folded already review; well-audited and well-exchanged, whose
    # gerunds and nouns already review; well-certified, well-licensed,
    # well-permitted, well-authorized, well-approved and well-accepted
    # stay split-excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-dyed, well-
    # bleached, well-ironed, well-pressed, well-patched, well-carved and
    # well-sealed already review; well-scaffolded already reviews; well-
    # warehoused already reviews.
    # The well-guardhoused, well-watchhoused, well-pumphoused, well-
    # enginehoused, well-carriagehoused, well-coachhoused, well-doghoused,
    # well-cathoused, well-birdhoused, well-pigeonhoused, well-henhoused,
    # well-stablehoused, well-cowhoused, well-pighoused, well-sheephoused,
    # well-goathoused, well-monkeyhoused, well-lionhoused, well-
    # tigerhoused and well-bearhoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds (guardhousing,
    # watchhousing, pumphousing, enginehousing, carriagehousing,
    # coachhousing, doghousing, cathousing, birdhousing, pigeonhousing,
    # henhousing, stablehousing, cowhousing, pighousing, sheephousing,
    # goathousing, monkeyhousing, lionhousing, tigerhousing, bearhousing)
    # and nouns (guardhouse, watchhouse, pumphouse, enginehouse,
    # carriagehouse, coachhouse, doghouse, cathouse, birdhouse,
    # pigeonhouse, henhouse, stablehouse, cowhouse, pighouse, sheephouse,
    # goathouse, monkeyhouse, lionhouse, tigerhouse, bearhouse) stay
    # generate for the same reason. Excluded, re-probed this run: well-
    # glazed already reviews; well-drained already reviews and well-slow-
    # cooked, whose gerund already reviews; well-hardened and well-
    # stiffened (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded already
    # reviews; well-warehoused already reviews.
    # The well-wolfhoused, well-foxhoused, well-deerhoused, well-
    # rabbithoused, well-mousehoused, well-rathoused, well-bathoused, well-
    # snakehoused, well-froghoused, well-turtlehoused, well-fishhoused,
    # well-crabhoused, well-beehoused, well-anthoused, well-spiderhoused,
    # well-wormhoused, well-snailhoused, well-duckhoused, well-goosehoused
    # and well-turkeyhoused shapes join them this run on the same probe:
    # every how/is form generated, every gerund and noun form generated,
    # with no ambiguous split, and their gerunds (wolfhousing, foxhousing,
    # deerhousing, rabbithousing, mousehousing, rathousing, bathousing,
    # snakehousing, froghousing, turtlehousing, fishhousing, crabhousing,
    # beehousing, anthousing, spiderhousing, wormhousing, snailhousing,
    # duckhousing, goosehousing, turkeyhousing) and nouns (wolfhouse,
    # foxhouse, deerhouse, rabbithouse, mousehouse, rathouse, bathouse,
    # snakehouse, froghouse, turtlehouse, fishhouse, crabhouse, beehouse,
    # anthouse, spiderhouse, wormhouse, snailhouse, duckhouse, goosehouse,
    # turkeyhouse) stay generate for the same reason. Excluded, re-probed
    # this run: well-glazed already reviews; well-drained already reviews
    # and well-slow-cooked, whose gerund already reviews; well-hardened and
    # well-stiffened (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched, well-carved
    # and well-sealed already review; well-scaffolded already reviews; well-
    # warehoused already reviews.
    # The well-elephanthoused, well-zebrahoused, well-giraffehoused, well-
    # kangaroohoused, well-koalahoused, well-pandahoused, well-
    # hippohoused, well-rhinohoused, well-crocodilehoused, well-
    # alligatorhoused, well-penguinhoused, well-owlhoused, well-
    # eaglehoused, well-hawkhoused, well-falconhoused, well-crowhoused,
    # well-ravenhoused, well-sparrowhoused, well-robinhoused, well-
    # finchhoused shapes join them this run on the same probe: every
    # how/is form generated, every gerund and noun form generated, with no
    # ambiguous split, and their gerunds (elephanthousing, zebrahousing,
    # giraffehousing, kangaroohousing, koalahousing, pandahousing,
    # hippohousing, rhinohousing, crocodilehousing, alligatorhousing,
    # penguinhousing, owlhousing, eaglehousing, hawkhousing,
    # falconhousing, crowhousing, ravenhousing, sparrowhousing,
    # robinhousing, finchhousing) and nouns (elephanthouse, zebrahouse,
    # giraffehouse, kangaroohouse, koalahouse, pandahouse, hippohouse,
    # rhinohouse, crocodilehouse, alligatorhouse, penguinhouse, owlhouse,
    # eaglehouse, hawkhouse, falconhouse, crowhouse, ravenhouse,
    # sparrowhouse, robinhouse, finchhouse) stay generate for the same
    # reason. Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun
    # already review in part); well-polished, well-seeded and well-folded
    # already review; well-audited and well-exchanged, whose gerunds and
    # nouns already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-chickenhoused, well-larkhoused, well-wrenhoused,
    # well-dovehoused, well-swanhoused, well-cranehoused,
    # well-storkhoused, well-heronhoused, well-ibishoused, well-emuhoused,
    # well-ostrichhoused, well-peacockhoused, well-parrothoused,
    # well-canaryhoused, well-flamingohoused, well-pelicanhoused,
    # well-seagullhoused, well-puffinhoused, well-kiwihoused,
    # well-moosehoused shapes join them this run on the same probe: every
    # how/is form generated, every gerund and noun form generated, with no
    # ambiguous split, and their gerunds (chickenhousing, larkhousing,
    # wrenhousing, dovehousing, swanhousing, cranehousing, storkhousing,
    # heronhousing, ibishousing, emuhousing, ostrichhousing,
    # peacockhousing, parrothousing, canaryhousing, flamingohousing,
    # pelicanhousing, seagullhousing, puffinhousing, kiwihousing,
    # moosehousing) and nouns (chickenhouse, larkhouse, wrenhouse,
    # dovehouse, swanhouse, cranehouse, storkhouse, heronhouse, ibishouse,
    # emuhouse, ostrichhouse, peacockhouse, parrothouse, canaryhouse,
    # flamingohouse, pelicanhouse, seagullhouse, puffinhouse, kiwihouse,
    # moosehouse) stay generate for the same reason. Excluded, re-probed
    # this run: well-glazed already reviews; well-drained already reviews
    # and well-slow-cooked, whose gerund already reviews; well-hardened
    # and well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already review;
    # well-audited and well-exchanged, whose gerunds and nouns already
    # review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached,
    # well-ironed, well-pressed, well-patched, well-carved and well-sealed
    # already review; well-scaffolded already reviews; well-warehoused
    # already reviews.
    # The well-buffalohoused, well-bisonhoused, well-yakhoused,
    # well-llamahoused, well-alpacahoused, well-donkeyhoused,
    # well-mulehoused, well-horsehoused, well-camelhoused, well-reindeerhoused,
    # well-caribouhoused, well-elkhoused, well-antelopehoused,
    # well-gazellehoused, well-impalahoused, well-wildebeesthoused,
    # well-springbockhoused, well-oryxhoused, well-kuduhoused,
    # well-elandhoused shapes join them this run on the same probe: every
    # how/is form generated, every gerund and noun form generated, with no
    # ambiguous split, and their gerunds (buffalohousing, bisonhousing,
    # yakhousing, llamahousing, alpacahousing, donkeyhousing, mulehousing,
    # horsehousing, camelhousing, reindeerhousing, caribouhousing,
    # elkhousing, antelopehousing, gazellehousing, impalahousing,
    # wildebeesthousing, springbockhousing, oryxhousing, kuduhousing,
    # elandhousing) and nouns (buffalohouse, bisonhouse, yakhouse,
    # llamahouse, alpacahouse, donkeyhouse, mulehouse, horsehouse, camelhouse,
    # reindeerhouse, caribouhouse, elkhouse, antelopehouse, gazellehouse,
    # impalahouse, wildebeesthouse, springbockhouse, oryxhouse, kuduhouse,
    # elandhouse) stay generate for the same reason. Excluded, re-probed
    # this run: well-glazed already reviews; well-drained already reviews
    # and well-slow-cooked, whose gerund already reviews; well-hardened
    # and well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already review;
    # well-audited and well-exchanged, whose gerunds and nouns already
    # review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached,
    # well-ironed, well-pressed, well-patched, well-carved and well-sealed
    # already review; well-scaffolded already reviews; well-warehoused
    # already reviews.
    # The well-hartebeesthoused, well-gnuhoused, well-blesbokhoused, well-
    # bontebokhoused, well-topihoused, well-tsessebehoused, well-dikdikhoused,
    # well-steenbokhoused, well-duikerhoused, well-klipspringerhoused, well-
    # oribihoused, well-reedbuckhoused, well-waterbuckhoused, well-
    # lechwehoused, well-pukuhoused, well-kobhoused, well-sitatungahoused,
    # well-nyalahoused, well-bushbuckhoused, well-bongohoused shapes join them
    # this run on the same probe: every how/is form generated, every gerund
    # and noun form generated, with no ambiguous split, and their gerunds
    # (hartebeesthousing, gnuhousing, blesbokhousing, bontebokhousing,
    # topihousing, tsessebehousing, dikdikhousing, steenbokhousing,
    # duikerhousing, klipspringerhousing, oribihousing, reedbuckhousing,
    # waterbuckhousing, lechwehousing, pukuhousing, kobhousing,
    # sitatungahousing, nyalahousing, bushbuckhousing, bongohousing) and nouns
    # (hartebeesthouse, gnuhouse, blesbokhouse, bontebokhouse, topihouse,
    # tsessebehouse, dikdikhouse, steenbokhouse, duikerhouse,
    # klipspringerhouse, oribihouse, reedbuckhouse, waterbuckhouse,
    # lechwehouse, pukuhouse, kobhouse, sitatungahouse, nyalahouse,
    # bushbuckhouse, bongohouse) stay generate for the same reason. Excluded,
    # re-probed this run: well-glazed already reviews; well-drained already
    # reviews and well-slow-cooked, whose gerund already reviews; well-
    # hardened and well-stiffened (gerund/noun already review in part); well-
    # polished, well-seeded and well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and well-
    # accepted stay split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched, well-carved and
    # well-sealed already review; well-scaffolded already reviews; well-
    # warehoused already reviews.
    # The well-sablehoused, well-roanhoused, well-gemsbokhoused, well-
    # addaxhoused, well-dibataghoused, well-gerenukhoused, well-hirolahoused,
    # well-korrigumhoused, well-sassabyhoused, well-blackbuckhoused, well-
    # chinkarahoused, well-nilgaihoused, well-saigahoused, well-chiruhoused,
    # well-pronghornhoused, well-serowhoused, well-goralhoused, well-
    # takinhoused, well-muskdeerhoused, well-muntjachoused shapes join them
    # this run on the same probe: every how/is form generated, every gerund
    # and noun form generated, with no ambiguous split, and their gerunds
    # (sablehousing, roanhousing, gemsbokhousing, addaxhousing,
    # dibataghousing, gerenukhousing, hirolahousing, korrigumhousing,
    # sassabyhousing, blackbuckhousing, chinkarahousing, nilgaihousing,
    # saigahousing, chiruhousing, pronghornhousing, serowhousing,
    # goralhousing, takinhousing, muskdeerhousing, muntjachousing) and nouns
    # (sablehouse, roanhouse, gemsbokhouse, addaxhouse, dibataghouse,
    # gerenukhouse, hirolahouse, korrigumhouse, sassabyhouse, blackbuckhouse,
    # chinkarahouse, nilgaihouse, saigahouse, chiruhouse, pronghornhouse,
    # serowhouse, goralhouse, takinhouse, muskdeerhouse, muntjachouse) stay
    # generate for the same reason. Excluded, re-probed this run: well-glazed
    # already reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-seeded and
    # well-folded already review; well-audited and well-exchanged, whose
    # gerunds and nouns already review; well-certified, well-licensed, well-
    # permitted, well-authorized, well-approved and well-accepted stay split-
    # excluded (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already review;
    # well-scaffolded already reviews; well-warehoused already reviews.
    # The well-puduhoused, well-brockethoused, well-mazamahoused, well-
    # huemulhoused, well-tarucahoused, well-sambarhoused, well-chitalhoused,
    # well-axisdeerhoused, well-hogdeerhoused, well-barasinghahoused, well-
    # fallowdeerhoused, well-roedeerhoused, well-reddeerhoused, well-
    # sikadeerhoused, well-whitetailhoused, well-muledeerhoused, well-
    # wapitihoused, well-muskoxhoused, well-bharalhoused, well-argalihoused
    # shapes join them this run on the same probe: every how/is form
    # generated, every gerund and noun form generated, with no ambiguous
    # split, and their gerunds (puduhousing, brockethousing, mazamahousing,
    # huemulhousing, tarucahousing, sambarhousing, chitalhousing,
    # axisdeerhousing, hogdeerhousing, barasinghahousing, fallowdeerhousing,
    # roedeerhousing, reddeerhousing, sikadeerhousing, whitetailhousing,
    # muledeerhousing, wapitihousing, muskoxhousing, bharalhousing,
    # argalihousing) and nouns (puduhouse, brockethouse, mazamahouse,
    # huemulhouse, tarucahouse, sambarhouse, chitalhouse, axisdeerhouse,
    # hogdeerhouse, barasinghahouse, fallowdeerhouse, roedeerhouse,
    # reddeerhouse, sikadeerhouse, whitetailhouse, muledeerhouse,
    # wapitihouse, muskoxhouse, bharalhouse, argalihouse) stay generate for
    # the same reason. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked, whose
    # gerund already reviews; well-hardened and well-stiffened (gerund/noun
    # already review in part); well-polished, well-seeded and well-folded
    # already review; well-audited and well-exchanged, whose gerunds and
    # nouns already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-mouflonhoused, well-urialhoused, well-ibexhoused, well-
    # markhorhoused, well-tahrhoused, well-chamoishoused, well-aoudadhoused,
    # well-bighornhoused, well-thinhornhoused, well-dallsheephoused, well-
    # stonesheephoused, well-mountaingoathoused, well-nilgiritahrhoused,
    # well-himalayantahrhoused, well-arabiantahrhoused, well-
    # pyreneanchamoishoused, well-appenninechamoishoused, well-
    # balkansheephoused, well-corsicansheephoused, well-soaysheephoused
    # shapes join them this run on the same probe: every how/is form
    # generated, every gerund and noun form generated, with no ambiguous
    # split, and their gerunds (mouflonhousing, urialhousing, ibexhousing,
    # markhorhousing, tahrhousing, chamoishousing, aoudadhousing,
    # bighornhousing, thinhornhousing, dallsheephousing, stonesheephousing,
    # mountaingoathousing, nilgiritahrhousing, himalayantahrhousing,
    # arabiantahrhousing, pyreneanchamoishousing, appenninechamoishousing,
    # balkansheephousing, corsicansheephousing, soaysheephousing) and nouns
    # (mouflonhouse, urialhouse, ibexhouse, markhorhouse, tahrhouse,
    # chamoishouse, aoudadhouse, bighornhouse, thinhornhouse,
    # dallsheephouse, stonesheephouse, mountaingoathouse, nilgiritahrhouse,
    # himalayantahrhouse, arabiantahrhouse, pyreneanchamoishouse,
    # appenninechamoishouse, balkansheephouse, corsicansheephouse,
    # soaysheephouse) stay generate for the same reason. Excluded, re-probed
    # this run: well-glazed already reviews; well-drained already reviews
    # and well-slow-cooked, whose gerund already reviews; well-hardened and
    # well-stiffened (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched, well-carved
    # and well-sealed already review; well-scaffolded already reviews; well-
    # warehoused already reviews.
    # The well-hebrideansheephoused, well-manxsheephoused, well-
    # shetlandsheephoused, well-jacobsheephoused, well-
    # dorsetsheephoused, well-suffolksheephoused, well-
    # hampshiresheephoused, well-southdownsheephoused, well-
    # ryelandsheephoused, well-cotswoldsheephoused, well-
    # lincolnsheephoused, well-leicestersheephoused, well-
    # wensleydalesheephoused, well-teeswatersheephoused, well-
    # borderleicestersheephoused, well-bluefacedleicestersheephoused,
    # well-cheviotsheephoused, well-blackfacesheephoused, well-
    # swaledalesheephoused, well-herdwicksheephoused shapes join them
    # this run on the same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous split, and their
    # gerunds (hebrideansheephousing, manxsheephousing,
    # shetlandsheephousing, jacobsheephousing, dorsetsheephousing,
    # suffolksheephousing, hampshiresheephousing, southdownsheephousing,
    # ryelandsheephousing, cotswoldsheephousing, lincolnsheephousing,
    # leicestersheephousing, wensleydalesheephousing,
    # teeswatersheephousing, borderleicestersheephousing,
    # bluefacedleicestersheephousing, cheviotsheephousing,
    # blackfacesheephousing, swaledalesheephousing,
    # herdwicksheephousing) and nouns (hebrideansheephouse,
    # manxsheephouse, shetlandsheephouse, jacobsheephouse,
    # dorsetsheephouse, suffolksheephouse, hampshiresheephouse,
    # southdownsheephouse, ryelandsheephouse, cotswoldsheephouse,
    # lincolnsheephouse, leicestersheephouse, wensleydalesheephouse,
    # teeswatersheephouse, borderleicestersheephouse,
    # bluefacedleicestersheephouse, cheviotsheephouse,
    # blackfacesheephouse, swaledalesheephouse, herdwicksheephouse) stay
    # generate for the same reason. Excluded, re-probed this run: well-
    # glazed already reviews; well-drained already reviews and well-
    # slow-cooked, whose gerund already reviews; well-hardened and well-
    # stiffened (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews; well-warehoused already reviews.
    # The well-romneysheephoused, well-merinosheephoused, well-
    # rambouilletsheephoused, well-corriedalesheephoused, well-
    # polypaysheephoused, well-targheesheephoused, well-
    # columbiasheephoused, well-debouilletsheephoused, well-
    # finnsheephoused, well-icelandicsheephoused, well-
    # gotlandsheephoused, well-romanovsheephoused, well-
    # katahdinsheephoused, well-dorpersheephoused, well-
    # stcroixsheephoused, well-barbadossheephoused, well-
    # texelsheephoused, well-charollaissheephoused, well-
    # zwartblessheephoused, well-shropshiresheephoused shapes join them
    # this run on the same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous split, and their
    # gerunds (romneysheephousing, merinosheephousing,
    # rambouilletsheephousing, corriedalesheephousing,
    # polypaysheephousing, targheesheephousing, columbiasheephousing,
    # debouilletsheephousing, finnsheephousing, icelandicsheephousing,
    # gotlandsheephousing, romanovsheephousing, katahdinsheephousing,
    # dorpersheephousing, stcroixsheephousing, barbadossheephousing,
    # texelsheephousing, charollaissheephousing, zwartblessheephousing,
    # shropshiresheephousing) and nouns (romneysheephouse,
    # merinosheephouse, rambouilletsheephouse, corriedalesheephouse,
    # polypaysheephouse, targheesheephouse, columbiasheephouse,
    # debouilletsheephouse, finnsheephouse, icelandicsheephouse,
    # gotlandsheephouse, romanovsheephouse, katahdinsheephouse,
    # dorpersheephouse, stcroixsheephouse, barbadossheephouse,
    # texelsheephouse, charollaissheephouse, zwartblessheephouse,
    # shropshiresheephouse) stay generate for the same reason. Excluded,
    # re-probed this run: well-glazed already reviews; well-drained
    # already reviews and well-slow-cooked, whose gerund already
    # reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded
    # already review; well-audited and well-exchanged, whose gerunds and
    # nouns already review; well-certified, well-licensed, well-
    # permitted, well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-dyed, well-
    # bleached, well-ironed, well-pressed, well-patched, well-carved and
    # well-sealed already review; well-scaffolded already reviews; well-
    # warehoused already reviews.
    # The well-oxfordsheephoused, well-northcountrycheviotsheephoused,
    # well-southcountrycheviotsheephoused, well-hillradnorsheephoused,
    # well-kerryhillsheephoused, well-llanwenogsheephoused,
    # well-balwensheephoused, well-badgerfacesheephoused,
    # well-torwensheephoused, well-tordusheephoused,
    # well-whitefacedwoodlandsheephoused,
    # well-derbyshiregritstonesheephoused, well-lonksheephoused,
    # well-roughfellsheephoused, well-dalesbredsheephoused,
    # well-mashamsheephoused, well-greyfacesheephoused,
    # well-scotchmulesheephoused, well-welshmulesheephoused,
    # well-lleynsheephoused shapes join them this run on the same probe:
    # every how/is form generated, every gerund and noun form generated,
    # with no ambiguous split, and their gerunds (oxfordsheephousing,
    # northcountrycheviotsheephousing, southcountrycheviotsheephousing,
    # hillradnorsheephousing, kerryhillsheephousing, llanwenogsheephousing,
    # balwensheephousing, badgerfacesheephousing, torwensheephousing,
    # tordusheephousing, whitefacedwoodlandsheephousing,
    # derbyshiregritstonesheephousing, lonksheephousing,
    # roughfellsheephousing, dalesbredsheephousing, mashamsheephousing,
    # greyfacesheephousing, scotchmulesheephousing, welshmulesheephousing,
    # lleynsheephousing) and nouns (oxfordsheephouse,
    # northcountrycheviotsheephouse, southcountrycheviotsheephouse,
    # hillradnorsheephouse, kerryhillsheephouse, llanwenogsheephouse,
    # balwensheephouse, badgerfacesheephouse, torwensheephouse,
    # tordusheephouse, whitefacedwoodlandsheephouse,
    # derbyshiregritstonesheephouse, lonksheephouse, roughfellsheephouse,
    # dalesbredsheephouse, mashamsheephouse, greyfacesheephouse,
    # scotchmulesheephouse, welshmulesheephouse, lleynsheephouse) stay
    # generate for the same reason. Excluded, re-probed this run:
    # well-glazed already reviews; well-drained already reviews and
    # well-slow-cooked, whose gerund already reviews; well-hardened and
    # well-stiffened (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-coordinated
    # stay excluded; well-dyed, well-bleached, well-ironed, well-pressed,
    # well-patched, well-carved and well-sealed already review;
    # well-scaffolded already reviews; well-warehoused already reviews.
    # The well-beulahspeckledfacesheephoused,
    # well-castlemilkmooritsheephoused, well-manxloaghtansheephoused,
    # well-portlandsheephoused, well-wiltshirehornsheephoused,
    # well-dorsethornsheephoused, well-exmoorhornsheephoused,
    # well-whitefacedartmoorsheephoused, well-devonclosewoolsheephoused,
    # well-devonlongwoolsheephoused, well-dartmoorgreyfacesheephoused,
    # well-dartmoorwhitefacesheephoused, well-berrichondussheephoused,
    # well-berrichonduchersheephoused, well-rougeouestsheephoused,
    # well-iledefrancesheephoused, well-suffolkcrosssheephoused,
    # well-hampshiredownsheephoused, well-oxforddownsheephoused,
    # well-shropshirecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun
    # form generated, with no ambiguous split, and their gerunds
    # (beulahspeckledfacesheephousing, castlemilkmooritsheephousing,
    # manxloaghtansheephousing, portlandsheephousing,
    # wiltshirehornsheephousing, dorsethornsheephousing,
    # exmoorhornsheephousing, whitefacedartmoorsheephousing,
    # devonclosewoolsheephousing, devonlongwoolsheephousing,
    # dartmoorgreyfacesheephousing, dartmoorwhitefacesheephousing,
    # berrichondussheephousing, berrichonduchersheephousing,
    # rougeouestsheephousing, iledefrancesheephousing,
    # suffolkcrosssheephousing, hampshiredownsheephousing,
    # oxforddownsheephousing, shropshirecrosssheephousing) and nouns
    # (beulahspeckledfacesheephouse, castlemilkmooritsheephouse,
    # manxloaghtansheephouse, portlandsheephouse,
    # wiltshirehornsheephouse, dorsethornsheephouse,
    # exmoorhornsheephouse, whitefacedartmoorsheephouse,
    # devonclosewoolsheephouse, devonlongwoolsheephouse,
    # dartmoorgreyfacesheephouse, dartmoorwhitefacesheephouse,
    # berrichondussheephouse, berrichonduchersheephouse,
    # rougeouestsheephouse, iledefrancesheephouse,
    # suffolkcrosssheephouse, hampshiredownsheephouse,
    # oxforddownsheephouse, shropshirecrosssheephouse) stay generate for
    # the same reason. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked, whose
    # gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-seeded
    # and well-folded already review; well-audited and well-exchanged,
    # whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews; well-warehoused already reviews.
    # The well-southdowncrosssheephoused, well-hampshirecrosssheephoused,
    # well-dorsetcrosssheephoused, well-ryelandcrosssheephoused,
    # well-cotswoldcrosssheephoused, well-lincolncrosssheephoused,
    # well-leicestercrosssheephoused, well-wensleydalecrosssheephoused,
    # well-teeswatercrosssheephoused, well-cheviotcrosssheephoused,
    # well-blackfacecrosssheephoused, well-swaledalecrosssheephoused,
    # well-herdwickcrosssheephoused, well-romneycrosssheephoused,
    # well-merinocrosssheephoused, well-corriedalecrosssheephoused,
    # well-polypaycrosssheephoused, well-targheecrosssheephoused,
    # well-columbiacrosssheephoused,
    # well-finncrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun
    # form generated, with no ambiguous split, and their gerunds
    # (southdowncrosssheephousing, hampshirecrosssheephousing,
    # dorsetcrosssheephousing, ryelandcrosssheephousing,
    # cotswoldcrosssheephousing, lincolncrosssheephousing,
    # leicestercrosssheephousing, wensleydalecrosssheephousing,
    # teeswatercrosssheephousing, cheviotcrosssheephousing,
    # blackfacecrosssheephousing, swaledalecrosssheephousing,
    # herdwickcrosssheephousing, romneycrosssheephousing,
    # merinocrosssheephousing, corriedalecrosssheephousing,
    # polypaycrosssheephousing, targheecrosssheephousing,
    # columbiacrosssheephousing, finncrosssheephousing) and nouns
    # (southdowncrosssheephous, hampshirecrosssheephous,
    # dorsetcrosssheephous, ryelandcrosssheephous, cotswoldcrosssheephous,
    # lincolncrosssheephous, leicestercrosssheephous,
    # wensleydalecrosssheephous, teeswatercrosssheephous,
    # cheviotcrosssheephous, blackfacecrosssheephous,
    # swaledalecrosssheephous, herdwickcrosssheephous, romneycrosssheephous,
    # merinocrosssheephous, corriedalecrosssheephous, polypaycrosssheephous,
    # targheecrosssheephous, columbiacrosssheephous, finncrosssheephous)
    # stay generate for
    # the same reason. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked, whose
    # gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-seeded
    # and well-folded already review; well-audited and well-exchanged,
    # whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews; well-warehoused already reviews.
    # The well-icelandiccrosssheephoused, well-gotlandcrosssheephoused,
    # well-romanovcrosssheephoused, well-katahdincrosssheephoused,
    # well-dorpercrosssheephoused, well-stcroixcrosssheephoused,
    # well-barbadoscrosssheephoused, well-texelcrosssheephoused,
    # well-charollaiscrosssheephoused, well-zwartblescrosssheephoused,
    # well-oxfordcrosssheephoused, well-northcountrycheviotcrosssheephoused,
    # well-southcountrycheviotcrosssheephoused, well-hillradnorcrosssheephoused,
    # well-kerryhillcrosssheephoused, well-llanwenogcrosssheephoused,
    # well-balwencrosssheephoused, well-badgerfacecrosssheephoused,
    # well-torwencrosssheephoused,
    # well-torduscrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun
    # form generated, with no ambiguous split, and their gerunds
    # (icelandiccrosssheephousing, gotlandcrosssheephousing,
    # romanovcrosssheephousing, katahdincrosssheephousing,
    # dorpercrosssheephousing, stcroixcrosssheephousing,
    # barbadoscrosssheephousing, texelcrosssheephousing,
    # charollaiscrosssheephousing, zwartblescrosssheephousing,
    # oxfordcrosssheephousing, northcountrycheviotcrosssheephousing,
    # southcountrycheviotcrosssheephousing, hillradnorcrosssheephousing,
    # kerryhillcrosssheephousing, llanwenogcrosssheephousing,
    # balwencrosssheephousing, badgerfacecrosssheephousing,
    # torwencrosssheephousing, torduscrosssheephousing) and nouns
    # (icelandiccrosssheephous, gotlandcrosssheephous,
    # romanovcrosssheephous, katahdincrosssheephous, dorpercrosssheephous,
    # stcroixcrosssheephous, barbadoscrosssheephous,
    # texelcrosssheephous, charollaiscrosssheephous,
    # zwartblescrosssheephous, oxfordcrosssheephous,
    # northcountrycheviotcrosssheephous, southcountrycheviotcrosssheephous, hillradnorcrosssheephous,
    # kerryhillcrosssheephous, llanwenogcrosssheephous, balwencrosssheephous,
    # badgerfacecrosssheephous, torwencrosssheephous, torduscrosssheephous)
    # stay generate for
    # the same reason. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked, whose
    # gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-seeded
    # and well-folded already review; well-audited and well-exchanged,
    # whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews; well-warehoused already reviews.
    # The well-whitefacedwoodlandcrosssheephoused,
    # well-derbyshiregritstonecrosssheephoused, well-lonkcrosssheephoused,
    # well-roughfellcrosssheephoused, well-dalesbredcrosssheephoused,
    # well-mashamcrosssheephoused, well-greyfacecrosssheephoused,
    # well-scotchmulecrosssheephoused, well-welshmulecrosssheephoused,
    # well-lleyncrosssheephoused, well-beulahspeckledfacecrosssheephoused,
    # well-castlemilkmooritcrosssheephoused,
    # well-manxloaghtancrosssheephoused, well-portlandcrosssheephoused,
    # well-wiltshirehorncrosssheephoused, well-dorsethorncrosssheephoused,
    # well-exmoorhorncrosssheephoused,
    # well-whitefacedartmoorcrosssheephoused,
    # well-devonclosewoolcrosssheephoused,
    # well-devonlongwoolcrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (whitefacedwoodlandcrosssheephousing,
    # derbyshiregritstonecrosssheephousing, lonkcrosssheephousing,
    # roughfellcrosssheephousing, dalesbredcrosssheephousing,
    # mashamcrosssheephousing, greyfacecrosssheephousing,
    # scotchmulecrosssheephousing, welshmulecrosssheephousing,
    # lleyncrosssheephousing, beulahspeckledfacecrosssheephousing,
    # castlemilkmooritcrosssheephousing, manxloaghtancrosssheephousing,
    # portlandcrosssheephousing, wiltshirehorncrosssheephousing,
    # dorsethorncrosssheephousing, exmoorhorncrosssheephousing,
    # whitefacedartmoorcrosssheephousing, devonclosewoolcrosssheephousing,
    # devonlongwoolcrosssheephousing) and nouns
    # (whitefacedwoodlandcrosssheephous, derbyshiregritstonecrosssheephous,
    # lonkcrosssheephous, roughfellcrosssheephous, dalesbredcrosssheephous,
    # mashamcrosssheephous, greyfacecrosssheephous,
    # scotchmulecrosssheephous, welshmulecrosssheephous,
    # lleyncrosssheephous, beulahspeckledfacecrosssheephous,
    # castlemilkmooritcrosssheephous, manxloaghtancrosssheephous,
    # portlandcrosssheephous, wiltshirehorncrosssheephous,
    # dorsethorncrosssheephous, exmoorhorncrosssheephous,
    # whitefacedartmoorcrosssheephous, devonclosewoolcrosssheephous,
    # devonlongwoolcrosssheephous) stay generate for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-dartmoorgreyfacecrosssheephoused,
    # well-dartmoorwhitefacecrosssheephoused,
    # well-berrichonduscrosssheephoused,
    # well-berrichonduchercrosssheephoused, well-rougeouestcrosssheephoused,
    # well-iledefrancecrosssheephoused, well-hampshiredowncrosssheephoused,
    # well-oxforddowncrosssheephoused, well-norfolkhorncrosssheephoused,
    # well-jacobscrosssheephoused, well-hebrideancrosssheephoused,
    # well-northronaldsaycrosssheephoused, well-soaycrosssheephoused,
    # well-boreraycrosssheephoused, well-bluefacedleicestercrosssheephoused,
    # well-borderleicestercrosssheephoused,
    # well-englishleicestercrosssheephoused,
    # well-dorsetdowncrosssheephoused, well-suffolkdowncrosssheephoused,
    # well-wiltshiredowncrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (dartmoorgreyfacecrosssheephousing,
    # dartmoorwhitefacecrosssheephousing, berrichonduscrosssheephousing,
    # berrichonduchercrosssheephousing, rougeouestcrosssheephousing,
    # iledefrancecrosssheephousing, hampshiredowncrosssheephousing,
    # oxforddowncrosssheephousing, norfolkhorncrosssheephousing,
    # jacobscrosssheephousing, hebrideancrosssheephousing,
    # northronaldsaycrosssheephousing, soaycrosssheephousing,
    # boreraycrosssheephousing, bluefacedleicestercrosssheephousing,
    # borderleicestercrosssheephousing, englishleicestercrosssheephousing,
    # dorsetdowncrosssheephousing, suffolkdowncrosssheephousing,
    # wiltshiredowncrosssheephousing) and nouns
    # (dartmoorgreyfacecrosssheephous, dartmoorwhitefacecrosssheephous,
    # berrichonduscrosssheephous, berrichonduchercrosssheephous,
    # rougeouestcrosssheephous, iledefrancecrosssheephous,
    # hampshiredowncrosssheephous, oxforddowncrosssheephous,
    # norfolkhorncrosssheephous, jacobscrosssheephous,
    # hebrideancrosssheephous, northronaldsaycrosssheephous,
    # soaycrosssheephous, boreraycrosssheephous,
    # bluefacedleicestercrosssheephous, borderleicestercrosssheephous,
    # englishleicestercrosssheephous, dorsetdowncrosssheephous,
    # suffolkdowncrosssheephous, wiltshiredowncrosssheephous) stay generate
    # for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-clunforestcrosssheephoused,
    # well-kerrypolledcrosssheephoused,
    # well-galwaycrosssheephoused,
    # well-roslincrosssheephoused, well-hillswickcrosssheephoused,
    # well-northcountrycrosssheephoused, well-southcountrycrosssheephoused,
    # well-perendalecrosssheephoused, well-coopworthcrosssheephoused,
    # well-eastfriesiancrosssheephoused, well-awassicrosssheephoused,
    # well-assafcrosssheephoused, well-lacaunecrosssheephoused,
    # well-charmoisecrosssheephoused, well-vendeecrosssheephoused,
    # well-boulonnaiscrosssheephoused,
    # well-caussescrosssheephoused,
    # well-limousinecrosssheephoused, well-bizetcrosssheephoused,
    # well-ravacrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (clunforestcrosssheephousing,
    # kerrypolledcrosssheephousing, galwaycrosssheephousing,
    # roslincrosssheephousing, hillswickcrosssheephousing,
    # northcountrycrosssheephousing, southcountrycrosssheephousing,
    # perendalecrosssheephousing, coopworthcrosssheephousing,
    # eastfriesiancrosssheephousing, awassicrosssheephousing,
    # assafcrosssheephousing, lacaunecrosssheephousing,
    # charmoisecrosssheephousing, vendeecrosssheephousing,
    # boulonnaiscrosssheephousing, caussescrosssheephousing,
    # limousinecrosssheephousing, bizetcrosssheephousing,
    # ravacrosssheephousing) and nouns
    # (clunforestcrosssheephous, kerrypolledcrosssheephous,
    # galwaycrosssheephous, roslincrosssheephous,
    # hillswickcrosssheephous, northcountrycrosssheephous,
    # southcountrycrosssheephous, perendalecrosssheephous,
    # coopworthcrosssheephous, eastfriesiancrosssheephous,
    # awassicrosssheephous, assafcrosssheephous,
    # lacaunecrosssheephous, charmoisecrosssheephous,
    # vendeecrosssheephous, boulonnaiscrosssheephous,
    # caussescrosssheephous, limousinecrosssheephous,
    # bizetcrosssheephous, ravacrosssheephous) stay generate
    # for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-iomnesecrosssheephoused,
    # well-oomnesecrosssheephoused,
    # well-bumnesecrosssheephoused,
    # well-dumnesecrosssheephoused,
    # well-fumnesecrosssheephoused,
    # well-gumnesecrosssheephoused,
    # well-humnesecrosssheephoused,
    # well-jumnesecrosssheephoused,
    # well-kumnesecrosssheephoused,
    # well-lumnesecrosssheephoused,
    # well-mumnesecrosssheephoused,
    # well-numnesecrosssheephoused,
    # well-pumnesecrosssheephoused,
    # well-rumnesecrosssheephoused,
    # well-sumnesecrosssheephoused,
    # well-tumnesecrosssheephoused,
    # well-vumnesecrosssheephoused,
    # well-wumnesecrosssheephoused,
    # well-xumnesecrosssheephoused,
    # well-yumnesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # iomnesecrosssheephousing, oomnesecrosssheephousing, bumnesecrosssheephousing, dumnesecrosssheephousing, fumnesecrosssheephousing, gumnesecrosssheephousing, humnesecrosssheephousing, jumnesecrosssheephousing, kumnesecrosssheephousing, lumnesecrosssheephousing, mumnesecrosssheephousing, numnesecrosssheephousing, pumnesecrosssheephousing, rumnesecrosssheephousing, sumnesecrosssheephousing, tumnesecrosssheephousing, vumnesecrosssheephousing, wumnesecrosssheephousing, xumnesecrosssheephousing, yumnesecrosssheephousing,
    # (iomnesecrosssheephous, oomnesecrosssheephous, bumnesecrosssheephous, dumnesecrosssheephous, fumnesecrosssheephous, gumnesecrosssheephous, humnesecrosssheephous, jumnesecrosssheephous, kumnesecrosssheephous, lumnesecrosssheephous, mumnesecrosssheephous, numnesecrosssheephous, pumnesecrosssheephous, rumnesecrosssheephous, sumnesecrosssheephous, tumnesecrosssheephous, vumnesecrosssheephous, wumnesecrosssheephous, xumnesecrosssheephous, yumnesecrosssheephous)
    # for the same reason. Spare well-zumnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-lemnesecrosssheephoused,
    # well-memnesecrosssheephoused,
    # well-nemnesecrosssheephoused,
    # well-pemnesecrosssheephoused,
    # well-remnesecrosssheephoused,
    # well-semnesecrosssheephoused,
    # well-temnesecrosssheephoused,
    # well-vemnesecrosssheephoused,
    # well-wemnesecrosssheephoused,
    # well-xemnesecrosssheephoused,
    # well-yemnesecrosssheephoused,
    # well-zemnesecrosssheephoused,
    # well-aemnesecrosssheephoused,
    # well-eemnesecrosssheephoused,
    # well-iemnesecrosssheephoused,
    # well-oemnesecrosssheephoused,
    # well-bimnesecrosssheephoused,
    # well-dimnesecrosssheephoused,
    # well-fimnesecrosssheephoused,
    # well-gimnesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # lemnesecrosssheephousing, memnesecrosssheephousing, nemnesecrosssheephousing, pemnesecrosssheephousing, remnesecrosssheephousing, semnesecrosssheephousing, temnesecrosssheephousing, vemnesecrosssheephousing, wemnesecrosssheephousing, xemnesecrosssheephousing, yemnesecrosssheephousing, zemnesecrosssheephousing, aemnesecrosssheephousing, eemnesecrosssheephousing, iemnesecrosssheephousing, oemnesecrosssheephousing, bimnesecrosssheephousing, dimnesecrosssheephousing, fimnesecrosssheephousing, gimnesecrosssheephousing,
    # (lemnesecrosssheephous, memnesecrosssheephous, nemnesecrosssheephous, pemnesecrosssheephous, remnesecrosssheephous, semnesecrosssheephous, temnesecrosssheephous, vemnesecrosssheephous, wemnesecrosssheephous, xemnesecrosssheephous, yemnesecrosssheephous, zemnesecrosssheephous, aemnesecrosssheephous, eemnesecrosssheephous, iemnesecrosssheephous, oemnesecrosssheephous, bimnesecrosssheephous, dimnesecrosssheephous, fimnesecrosssheephous, gimnesecrosssheephous)
    # for the same reason. Spare well-himnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-pamnesecrosssheephoused,
    # well-ramnesecrosssheephoused,
    # well-samnesecrosssheephoused,
    # well-tamnesecrosssheephoused,
    # well-vamnesecrosssheephoused,
    # well-wamnesecrosssheephoused,
    # well-xamnesecrosssheephoused,
    # well-yamnesecrosssheephoused,
    # well-zamnesecrosssheephoused,
    # well-aamnesecrosssheephoused,
    # well-eamnesecrosssheephoused,
    # well-iamnesecrosssheephoused,
    # well-oamnesecrosssheephoused,
    # well-bemnesecrosssheephoused,
    # well-demnesecrosssheephoused,
    # well-femnesecrosssheephoused,
    # well-gemnesecrosssheephoused,
    # well-hemnesecrosssheephoused,
    # well-jemnesecrosssheephoused,
    # well-kemnesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # pamnesecrosssheephousing, ramnesecrosssheephousing, samnesecrosssheephousing, tamnesecrosssheephousing, vamnesecrosssheephousing, wamnesecrosssheephousing, xamnesecrosssheephousing, yamnesecrosssheephousing, zamnesecrosssheephousing, aamnesecrosssheephousing, eamnesecrosssheephousing, iamnesecrosssheephousing, oamnesecrosssheephousing, bemnesecrosssheephousing, demnesecrosssheephousing, femnesecrosssheephousing, gemnesecrosssheephousing, hemnesecrosssheephousing, jemnesecrosssheephousing, kemnesecrosssheephousing,
    # (pamnesecrosssheephous, ramnesecrosssheephous, samnesecrosssheephous, tamnesecrosssheephous, vamnesecrosssheephous, wamnesecrosssheephous, xamnesecrosssheephous, yamnesecrosssheephous, zamnesecrosssheephous, aamnesecrosssheephous, eamnesecrosssheephous, iamnesecrosssheephous, oamnesecrosssheephous, bemnesecrosssheephous, demnesecrosssheephous, femnesecrosssheephous, gemnesecrosssheephous, hemnesecrosssheephous, jemnesecrosssheephous, kemnesecrosssheephous)
    # for the same reason. Spare well-lemnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-culnesecrosssheephoused,
    # well-julnesecrosssheephoused,
    # well-qulnesecrosssheephoused,
    # well-rulnesecrosssheephoused,
    # well-tulnesecrosssheephoused,
    # well-wulnesecrosssheephoused,
    # well-aulnesecrosssheephoused,
    # well-eulnesecrosssheephoused,
    # well-iulnesecrosssheephoused,
    # well-oulnesecrosssheephoused,
    # well-bamnesecrosssheephoused,
    # well-damnesecrosssheephoused,
    # well-famnesecrosssheephoused,
    # well-gamnesecrosssheephoused,
    # well-hamnesecrosssheephoused,
    # well-jamnesecrosssheephoused,
    # well-kamnesecrosssheephoused,
    # well-lamnesecrosssheephoused,
    # well-mamnesecrosssheephoused,
    # well-namnesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # culnesecrosssheephousing, julnesecrosssheephousing, qulnesecrosssheephousing, rulnesecrosssheephousing, tulnesecrosssheephousing, wulnesecrosssheephousing, aulnesecrosssheephousing, eulnesecrosssheephousing, iulnesecrosssheephousing, oulnesecrosssheephousing, bamnesecrosssheephousing, damnesecrosssheephousing, famnesecrosssheephousing, gamnesecrosssheephousing, hamnesecrosssheephousing, jamnesecrosssheephousing, kamnesecrosssheephousing, lamnesecrosssheephousing, mamnesecrosssheephousing, namnesecrosssheephousing,
    # (culnesecrosssheephous, julnesecrosssheephous, qulnesecrosssheephous, rulnesecrosssheephous, tulnesecrosssheephous, wulnesecrosssheephous, aulnesecrosssheephous, eulnesecrosssheephous, iulnesecrosssheephous, oulnesecrosssheephous, bamnesecrosssheephous, damnesecrosssheephous, famnesecrosssheephous, gamnesecrosssheephous, hamnesecrosssheephous, jamnesecrosssheephous, kamnesecrosssheephous, lamnesecrosssheephous, mamnesecrosssheephous, namnesecrosssheephous)
    # for the same reason. Spare well-pamnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-tolnesecrosssheephoused,
    # well-bulnesecrosssheephoused,
    # well-dulnesecrosssheephoused,
    # well-fulnesecrosssheephoused,
    # well-gulnesecrosssheephoused,
    # well-hulnesecrosssheephoused,
    # well-kulnesecrosssheephoused,
    # well-lulnesecrosssheephoused,
    # well-mulnesecrosssheephoused,
    # well-nulnesecrosssheephoused,
    # well-pulnesecrosssheephoused,
    # well-sulnesecrosssheephoused,
    # well-vulnesecrosssheephoused,
    # well-xulnesecrosssheephoused,
    # well-yulnesecrosssheephoused,
    # well-zulnesecrosssheephoused,
    # well-alnesecrosssheephoused,
    # well-elnesecrosssheephoused,
    # well-ilnesecrosssheephoused,
    # well-olnesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # tolnesecrosssheephousing, bulnesecrosssheephousing, dulnesecrosssheephousing, fulnesecrosssheephousing, gulnesecrosssheephousing, hulnesecrosssheephousing, kulnesecrosssheephousing, lulnesecrosssheephousing, mulnesecrosssheephousing, nulnesecrosssheephousing, pulnesecrosssheephousing, sulnesecrosssheephousing, vulnesecrosssheephousing, xulnesecrosssheephousing, yulnesecrosssheephousing, zulnesecrosssheephousing, alnesecrosssheephousing, elnesecrosssheephousing, ilnesecrosssheephousing, olnesecrosssheephousing,
    # (tolnesecrosssheephous, bulnesecrosssheephous, dulnesecrosssheephous, fulnesecrosssheephous, gulnesecrosssheephous, hulnesecrosssheephous, kulnesecrosssheephous, lulnesecrosssheephous, mulnesecrosssheephous, nulnesecrosssheephous, pulnesecrosssheephous, sulnesecrosssheephous, vulnesecrosssheephous, xulnesecrosssheephous, yulnesecrosssheephous, zulnesecrosssheephous, alnesecrosssheephous, elnesecrosssheephous, ilnesecrosssheephous, olnesecrosssheephous)
    # for the same reason. Spare well-culnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-lelnesecrosssheephoused,
    # well-nelnesecrosssheephoused,
    # well-pelnesecrosssheephoused,
    # well-selnesecrosssheephoused,
    # well-telnesecrosssheephoused,
    # well-velnesecrosssheephoused,
    # well-xelnesecrosssheephoused,
    # well-yelnesecrosssheephoused,
    # well-zelnesecrosssheephoused,
    # well-bolnesecrosssheephoused,
    # well-dolnesecrosssheephoused,
    # well-folnesecrosssheephoused,
    # well-golnesecrosssheephoused,
    # well-holnesecrosssheephoused,
    # well-kolnesecrosssheephoused,
    # well-lolnesecrosssheephoused,
    # well-molnesecrosssheephoused,
    # well-nolnesecrosssheephoused,
    # well-polnesecrosssheephoused,
    # well-solnesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # lelnesecrosssheephousing, nelnesecrosssheephousing, pelnesecrosssheephousing, selnesecrosssheephousing, telnesecrosssheephousing, velnesecrosssheephousing, xelnesecrosssheephousing, yelnesecrosssheephousing, zelnesecrosssheephousing, bolnesecrosssheephousing, dolnesecrosssheephousing, folnesecrosssheephousing, golnesecrosssheephousing, holnesecrosssheephousing, kolnesecrosssheephousing, lolnesecrosssheephousing, molnesecrosssheephousing, nolnesecrosssheephousing, polnesecrosssheephousing, solnesecrosssheephousing,
    # (lelnesecrosssheephous, nelnesecrosssheephous, pelnesecrosssheephous, selnesecrosssheephous, telnesecrosssheephous, velnesecrosssheephous, xelnesecrosssheephous, yelnesecrosssheephous, zelnesecrosssheephous, bolnesecrosssheephous, dolnesecrosssheephous, folnesecrosssheephous, golnesecrosssheephous, holnesecrosssheephous, kolnesecrosssheephous, lolnesecrosssheephous, molnesecrosssheephous, nolnesecrosssheephous, polnesecrosssheephous, solnesecrosssheephous)
    # for the same reason. Spare well-tolnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-kalnesecrosssheephoused,
    # well-calnesecrosssheephoused,
    # well-ulnesecrosssheephoused,
    # well-malnesecrosssheephoused,
    # well-nalnesecrosssheephoused,
    # well-palnesecrosssheephoused,
    # well-salnesecrosssheephoused,
    # well-jalnesecrosssheephoused,
    # well-lalnesecrosssheephoused,
    # well-qalnesecrosssheephoused,
    # well-xalnesecrosssheephoused,
    # well-yalnesecrosssheephoused,
    # well-zalnesecrosssheephoused,
    # well-belnesecrosssheephoused,
    # well-delnesecrosssheephoused,
    # well-felnesecrosssheephoused,
    # well-gelnesecrosssheephoused,
    # well-helnesecrosssheephoused,
    # well-jelnesecrosssheephoused,
    # well-kelnesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # kalnesecrosssheephousing, calnesecrosssheephousing, ulnesecrosssheephousing, malnesecrosssheephousing, nalnesecrosssheephousing, palnesecrosssheephousing, salnesecrosssheephousing, jalnesecrosssheephousing, lalnesecrosssheephousing, qalnesecrosssheephousing, xalnesecrosssheephousing, yalnesecrosssheephousing, zalnesecrosssheephousing, belnesecrosssheephousing, delnesecrosssheephousing, felnesecrosssheephousing, gelnesecrosssheephousing, helnesecrosssheephousing, jelnesecrosssheephousing, kelnesecrosssheephousing and nouns
    # (kalnesecrosssheephous, calnesecrosssheephous, ulnesecrosssheephous, malnesecrosssheephous, nalnesecrosssheephous, palnesecrosssheephous, salnesecrosssheephous, jalnesecrosssheephous, lalnesecrosssheephous, qalnesecrosssheephous, xalnesecrosssheephous, yalnesecrosssheephous, zalnesecrosssheephous, belnesecrosssheephous, delnesecrosssheephous, felnesecrosssheephous, gelnesecrosssheephous, helnesecrosssheephous, jelnesecrosssheephous, kelnesecrosssheephous) stay generate
    # for the same reason. Spare well-lelnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-walnesecrosssheephoused,
    # well-gilnesecrosssheephoused,
    # well-hornesecrosssheephoused,
    # well-jolnesecrosssheephoused,
    # well-kornesecrosssheephoused,
    # well-melnesecrosssheephoused,
    # well-mornesecrosssheephoused,
    # well-nornesecrosssheephoused,
    # well-qornesecrosssheephoused,
    # well-rornesecrosssheephoused,
    # well-sornesecrosssheephoused,
    # well-tornesecrosssheephoused,
    # well-vornesecrosssheephoused,
    # well-xornesecrosssheephoused,
    # well-yornesecrosssheephoused,
    # well-zornesecrosssheephoused,
    # well-balnesecrosssheephoused,
    # well-dalnesecrosssheephoused,
    # well-falnesecrosssheephoused,
    # well-halnesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # walnesecrosssheephousing, gilnesecrosssheephousing, hornesecrosssheephousing, jolnesecrosssheephousing, kornesecrosssheephousing, melnesecrosssheephousing, mornesecrosssheephousing, nornesecrosssheephousing, qornesecrosssheephousing, rornesecrosssheephousing, sornesecrosssheephousing, tornesecrosssheephousing, vornesecrosssheephousing, xornesecrosssheephousing, yornesecrosssheephousing, zornesecrosssheephousing, balnesecrosssheephousing, dalnesecrosssheephousing, falnesecrosssheephousing, halnesecrosssheephousing,
    # (walnesecrosssheephous, gilnesecrosssheephous, hornesecrosssheephous, jolnesecrosssheephous, kornesecrosssheephous, melnesecrosssheephous, mornesecrosssheephous, nornesecrosssheephous, qornesecrosssheephous, rornesecrosssheephous, sornesecrosssheephous, tornesecrosssheephous, vornesecrosssheephous, xornesecrosssheephous, yornesecrosssheephous, zornesecrosssheephous, balnesecrosssheephous, dalnesecrosssheephous, falnesecrosssheephous, halnesecrosssheephous) stay generate
    # for the same reason. Spare well-kalnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-zulvesecrosssheephoused,
    # well-anvesecrosssheephoused,
    # well-belvesecrosssheephoused,
    # well-calvesecrosssheephoused,
    # well-delvesecrosssheephoused,
    # well-fenresecrosssheephoused,
    # well-galnesecrosssheephoused,
    # well-halvesecrosssheephoused,
    # well-ilmesecrosssheephoused,
    # well-jalvesecrosssheephoused,
    # well-kalvesecrosssheephoused,
    # well-lalvesecrosssheephoused,
    # well-malvesecrosssheephoused,
    # well-nalvesecrosssheephoused,
    # well-olvesecrosssheephoused,
    # well-palvesecrosssheephoused,
    # well-ralnesecrosssheephoused,
    # well-talnesecrosssheephoused,
    # well-ulvesecrosssheephoused,
    # well-valnesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # zulvesecrosssheephousing, anvesecrosssheephousing, belvesecrosssheephousing, calvesecrosssheephousing, delvesecrosssheephousing, fenresecrosssheephousing, galnesecrosssheephousing, halvesecrosssheephousing, ilmesecrosssheephousing, jalvesecrosssheephousing, kalvesecrosssheephousing, lalvesecrosssheephousing, malvesecrosssheephousing, nalvesecrosssheephousing, olvesecrosssheephousing, palvesecrosssheephousing, ralnesecrosssheephousing, talnesecrosssheephousing, ulvesecrosssheephousing, valnesecrosssheephousing and nouns
    # (zulvesecrosssheephous, anvesecrosssheephous, belvesecrosssheephous, calvesecrosssheephous, delvesecrosssheephous, fenresecrosssheephous, galnesecrosssheephous, halvesecrosssheephous, ilmesecrosssheephous, jalvesecrosssheephous, kalvesecrosssheephous, lalvesecrosssheephous, malvesecrosssheephous, nalvesecrosssheephous, olvesecrosssheephous, palvesecrosssheephous, ralnesecrosssheephous, talnesecrosssheephous, ulvesecrosssheephous, valnesecrosssheephous) stay generate
    # for the same reason. Spare well-walnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-urvesecrosssheephoused,
    # well-valesecrosssheephoused,
    # well-vandesecrosssheephoused,
    # well-velmesecrosssheephoused,
    # well-verlesecrosssheephoused,
    # well-vinvesecrosssheephoused,
    # well-vorlesecrosssheephoused,
    # well-vulvesecrosssheephoused,
    # well-walvesecrosssheephoused,
    # well-wanesecrosssheephoused,
    # well-warvesecrosssheephoused,
    # well-welvesecrosssheephoused,
    # well-wilvesecrosssheephoused,
    # well-wolvesecrosssheephoused,
    # well-xalvesecrosssheephoused,
    # well-xarnesecrosssheephoused,
    # well-yalvesecrosssheephoused,
    # well-yarvesecrosssheephoused,
    # well-zelvesecrosssheephoused,
    # well-zorvesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # urvesecrosssheephousing, valesecrosssheephousing, vandesecrosssheephousing, velmesecrosssheephousing, verlesecrosssheephousing, vinvesecrosssheephousing, vorlesecrosssheephousing, vulvesecrosssheephousing, walvesecrosssheephousing, wanesecrosssheephousing, warvesecrosssheephousing, welvesecrosssheephousing, wilvesecrosssheephousing, wolvesecrosssheephousing, xalvesecrosssheephousing, xarnesecrosssheephousing, yalvesecrosssheephousing, yarvesecrosssheephousing, zelvesecrosssheephousing, zorvesecrosssheephousing) and nouns
    # (urvesecrosssheephous, valesecrosssheephous, vandesecrosssheephous, velmesecrosssheephous, verlesecrosssheephous, vinvesecrosssheephous, vorlesecrosssheephous, vulvesecrosssheephous, walvesecrosssheephous, wanesecrosssheephous, warvesecrosssheephous, welvesecrosssheephous, wilvesecrosssheephous, wolvesecrosssheephous, xalvesecrosssheephous, xarnesecrosssheephous, yalvesecrosssheephous, yarvesecrosssheephous, zelvesecrosssheephous, zorvesecrosssheephous) stay generate
    # for the same reason. Spare well-zulvesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-zarnesecrosssheephoused,
    # well-bralesecrosssheephoused,
    # well-corvesecrosssheephoused,
    # well-darnesecrosssheephoused,
    # well-elvesecrosssheephoused,
    # well-fornesecrosssheephoused,
    # well-galvesecrosssheephoused,
    # well-harvesecrosssheephoused,
    # well-ilvesecrosssheephoused,
    # well-jarnesecrosssheephoused,
    # well-kelvesecrosssheephoused,
    # well-lorvesecrosssheephoused,
    # well-marvesecrosssheephoused,
    # well-norvesecrosssheephoused,
    # well-orvesecrosssheephoused,
    # well-parvesecrosssheephoused,
    # well-quilesecrosssheephoused,
    # well-ralvesecrosssheephoused,
    # well-salvesecrosssheephoused,
    # well-tarvesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # zarnesecrosssheephousing, bralesecrosssheephousing, corvesecrosssheephousing, darnesecrosssheephousing, elvesecrosssheephousing, fornesecrosssheephousing, galvesecrosssheephousing, harvesecrosssheephousing, ilvesecrosssheephousing, jarnesecrosssheephousing, kelvesecrosssheephousing, lorvesecrosssheephousing, marvesecrosssheephousing, norvesecrosssheephousing, orvesecrosssheephousing, parvesecrosssheephousing, quilesecrosssheephousing, ralvesecrosssheephousing, salvesecrosssheephousing, tarvesecrosssheephousing) and nouns
    # (zarnesecrosssheephous, bralesecrosssheephous, corvesecrosssheephous, darnesecrosssheephous, elvesecrosssheephous, fornesecrosssheephous, galvesecrosssheephous, harvesecrosssheephous, ilvesecrosssheephous, jarnesecrosssheephous, kelvesecrosssheephous, lorvesecrosssheephous, marvesecrosssheephous, norvesecrosssheephous, orvesecrosssheephous, parvesecrosssheephous, quilesecrosssheephous, ralvesecrosssheephous, salvesecrosssheephous, tarvesecrosssheephous) stay generate
    # for the same reason. Spare well-urvesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-serramanesecrosssheephoused,
    # well-alvernesecrosssheephoused,
    # well-caldaresecrosssheephoused,
    # well-feranesecrosssheephoused,
    # well-montelesecrosssheephoused,
    # well-rivanesecrosssheephoused,
    # well-brumesecrosssheephoused,
    # well-castelesecrosssheephoused,
    # well-dornesecrosssheephoused,
    # well-faranesecrosssheephoused,
    # well-garbesecrosssheephoused,
    # well-lontanesecrosssheephoused,
    # well-miranesecrosssheephoused,
    # well-talvesecrosssheephoused,
    # well-ostelesecrosssheephoused,
    # well-pelanesecrosssheephoused,
    # well-quarnesecrosssheephoused,
    # well-selvanesecrosssheephoused,
    # well-tarnesecrosssheephoused,
    # well-velanesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # serramanesecrosssheephousing, alvernesecrosssheephousing, caldaresecrosssheephousing, feranesecrosssheephousing, montelesecrosssheephousing, rivanesecrosssheephousing, brumesecrosssheephousing, castelesecrosssheephousing, dornesecrosssheephousing, faranesecrosssheephousing, garbesecrosssheephousing, lontanesecrosssheephousing, miranesecrosssheephousing, talvesecrosssheephousing, ostelesecrosssheephousing, pelanesecrosssheephousing, quarnesecrosssheephousing, selvanesecrosssheephousing, tarnesecrosssheephousing, velanesecrosssheephousing) and nouns
    # (serramanesecrosssheephous, alvernesecrosssheephous, caldaresecrosssheephous, feranesecrosssheephous, montelesecrosssheephous, rivanesecrosssheephous, brumesecrosssheephous, castelesecrosssheephous, dornesecrosssheephous, faranesecrosssheephous, garbesecrosssheephous, lontanesecrosssheephous, miranesecrosssheephous, talvesecrosssheephous, ostelesecrosssheephous, pelanesecrosssheephous, quarnesecrosssheephous, selvanesecrosssheephous, tarnesecrosssheephous, velanesecrosssheephous) stay generate
    # for the same reason. Spare well-zarnesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-sirisesecrosssheephoused,
    # well-pompuesecrosssheephoused,
    # well-baressesecrosssheephoused,
    # well-baradiliesecrosssheephoused,
    # well-gonnosnesecrosssheephoused,
    # well-siniesecrosssheephoused,
    # well-genuriesecrosssheephoused,
    # well-setzuesecrosssheephoused,
    # well-tuiliesecrosssheephoused,
    # well-turriesecrosssheephoused,
    # well-ussaramannesecrosssheephoused,
    # well-villanovafranchesecrosssheephoused,
    # well-baruminesecrosssheephoused,
    # well-gesturesecrosssheephoused,
    # well-lasplassesecrosssheephoused,
    # well-pauliarbareiesecrosssheephoused,
    # well-siddiesecrosssheephoused,
    # well-lunamatronesecrosssheephoused,
    # well-villamaresecrosssheephoused,
    # well-sanluresecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # sirisesecrosssheephousing, pompuesecrosssheephousing, baressesecrosssheephousing, baradiliesecrosssheephousing, gonnosnesecrosssheephousing, siniesecrosssheephousing, genuriesecrosssheephousing, setzuesecrosssheephousing, tuiliesecrosssheephousing, turriesecrosssheephousing, ussaramannesecrosssheephousing, villanovafranchesecrosssheephousing, baruminesecrosssheephousing, gesturesecrosssheephousing, lasplassesecrosssheephousing, pauliarbareiesecrosssheephousing, siddiesecrosssheephousing, lunamatronesecrosssheephousing, villamaresecrosssheephousing, sanluresecrosssheephousing) and nouns
    # sirisesecrosssheephous, pompuesecrosssheephous, baressesecrosssheephous, baradiliesecrosssheephous, gonnosnesecrosssheephous, siniesecrosssheephous, genuriesecrosssheephous, setzuesecrosssheephous, tuiliesecrosssheephous, turriesecrosssheephous, ussaramannesecrosssheephous, villanovafranchesecrosssheephous, baruminesecrosssheephous, gesturesecrosssheephous, lasplassesecrosssheephous, pauliarbareiesecrosssheephous, siddiesecrosssheephous, lunamatronesecrosssheephous, villamaresecrosssheephous, sanluresecrosssheephous) stay generate
    # for the same reason. Spare well-serramanesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-dualchiesecrosssheephoused,
    # well-masullesecrosssheephoused,
    # well-mogoresecrosssheephoused,
    # well-gonnostramatzesecrosssheephoused,
    # well-simalesecrosssheephoused,
    # well-gonnoscodiniesecrosssheephoused,
    # well-albagiaresecrosssheephoused,
    # well-usellesecrosssheephoused,
    # well-villasantantoniesecrosssheephoused,
    # well-assolesecrosssheephoused,
    # well-seniesecrosssheephoused,
    # well-nureciesecrosssheephoused,
    # well-asuniesecrosssheephoused,
    # well-ruinesesecrosssheephoused,
    # well-samugheesecrosssheephoused,
    # well-allaiesecrosssheephoused,
    # well-ollastresecrosssheephoused,
    # well-villanovatruschedesecrosssheephoused,
    # well-fordongianesecrosssheephoused,
    # well-busachiesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # dualchiesecrosssheephousing, masullesecrosssheephousing, mogoresecrosssheephousing, gonnostramatzesecrosssheephousing, simalesecrosssheephousing, gonnoscodiniesecrosssheephousing, albagiaresecrosssheephousing, usellesecrosssheephousing, villasantantoniesecrosssheephousing, assolesecrosssheephousing, seniesecrosssheephousing, nureciesecrosssheephousing, asuniesecrosssheephousing, ruinesesecrosssheephousing, samugheesecrosssheephousing, allaiesecrosssheephousing, ollastresecrosssheephousing, villanovatruschedesecrosssheephousing, fordongianesecrosssheephousing, busachiesecrosssheephousing) and nouns
    # dualchiesecrosssheephous, masullesecrosssheephous, mogoresecrosssheephous, gonnostramatzesecrosssheephous, simalesecrosssheephous, gonnoscodiniesecrosssheephous, albagiaresecrosssheephous, usellesecrosssheephous, villasantantoniesecrosssheephous, assolesecrosssheephous, seniesecrosssheephous, nureciesecrosssheephous, asuniesecrosssheephous, ruinesesecrosssheephous, samugheesecrosssheephous, allaiesecrosssheephous, ollastresecrosssheephous, villanovatruschedesecrosssheephous, fordongianesecrosssheephous, busachiesecrosssheephous) stay generate
    # for the same reason. Spare well-sirisesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-seuiesecrosssheephoused,
    # well-sadaliesecrosssheephoused,
    # well-escalaplanesecrosssheephoused,
    # well-nurallesecrosssheephoused,
    # well-isilesecrosssheephoused,
    # well-nuragusesecrosssheephoused,
    # well-genonesecrosssheephoused,
    # well-laconesecrosssheephoused,
    # well-meanaesecrosssheephoused,
    # well-atzaraesecrosssheephoused,
    # well-sorgonoesecrosssheephoused,
    # well-tonaraesecrosssheephoused,
    # well-ovoddaesecrosssheephoused,
    # well-ollolaiesecrosssheephoused,
    # well-oranesecrosssheephoused,
    # well-sarulesecrosssheephoused,
    # well-ottanesecrosssheephoused,
    # well-bolotanesecrosssheephoused,
    # well-noragugumesecrosssheephoused,
    # well-silaniesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # seuiesecrosssheephousing, sadaliesecrosssheephousing, escalaplanesecrosssheephousing, nurallesecrosssheephousing, isilesecrosssheephousing, nuragusesecrosssheephousing, genonesecrosssheephousing, laconesecrosssheephousing, meanaesecrosssheephousing, atzaraesecrosssheephousing, sorgonoesecrosssheephousing, tonaraesecrosssheephousing, ovoddaesecrosssheephousing, ollolaiesecrosssheephousing, oranesecrosssheephousing, sarulesecrosssheephousing, ottanesecrosssheephousing, bolotanesecrosssheephousing, noragugumesecrosssheephousing, silaniesecrosssheephousing) and nouns
    # seuiesecrosssheephous, sadaliesecrosssheephous, escalaplanesecrosssheephous, nurallesecrosssheephous, isilesecrosssheephous, nuragusesecrosssheephous, genonesecrosssheephous, laconesecrosssheephous, meanaesecrosssheephous, atzaraesecrosssheephous, sorgonoesecrosssheephous, tonaraesecrosssheephous, ovoddaesecrosssheephous, ollolaiesecrosssheephous, oranesecrosssheephous, sarulesecrosssheephous, ottanesecrosssheephous, bolotanesecrosssheephous, noragugumesecrosssheephous, silaniesecrosssheephous) stay generate
    # for the same reason. Spare well-dualchiesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-ozieresecrosssheephoused,
    # well-bonorvesecrosssheephoused,
    # well-siniscolesecrosssheephoused,
    # well-dorgalesecrosssheephoused,
    # well-baunesecrosssheephoused,
    # well-tortoliesecrosssheephoused,
    # well-lanuseesecrosssheephoused,
    # well-jerzuesecrosssheephoused,
    # well-arzachenesecrosssheephoused,
    # well-buddusoesecrosssheephoused,
    # well-bittesecrosssheephoused,
    # well-fonnesecrosssheephoused,
    # well-mamoiadesecrosssheephoused,
    # well-oroseiesecrosssheephoused,
    # well-gavoiesecrosssheephoused,
    # well-olienesecrosssheephoused,
    # well-orgosolesecrosssheephoused,
    # well-aritzesecrosssheephoused,
    # well-belviesecrosssheephoused,
    # well-desuloesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # ozieresecrosssheephousing, bonorvesecrosssheephousing, siniscolesecrosssheephousing, dorgalesecrosssheephousing, baunesecrosssheephousing, tortoliesecrosssheephousing, lanuseesecrosssheephousing, jerzuesecrosssheephousing, arzachenesecrosssheephousing, buddusoesecrosssheephousing, bittesecrosssheephousing, fonnesecrosssheephousing, mamoiadesecrosssheephousing, oroseiesecrosssheephousing, gavoiesecrosssheephousing, olienesecrosssheephousing, orgosolesecrosssheephousing, aritzesecrosssheephousing, belviesecrosssheephousing, desuloesecrosssheephousing) and nouns
    # ozieresecrosssheephous, bonorvesecrosssheephous, siniscolesecrosssheephous, dorgalesecrosssheephous, baunesecrosssheephous, tortoliesecrosssheephous, lanuseesecrosssheephous, jerzuesecrosssheephous, arzachenesecrosssheephous, buddusoesecrosssheephous, bittesecrosssheephous, fonnesecrosssheephous, mamoiadesecrosssheephous, oroseiesecrosssheephous, gavoiesecrosssheephous, olienesecrosssheephous, orgosolesecrosssheephous, aritzesecrosssheephous, belviesecrosssheephous, desuloesecrosssheephous) stay generate
    # for the same reason. Spare well-seuiesecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-agrigentinocrosssheephoused,
    # well-ennesecrosssheephoused,
    # well-nissenocrosssheephoused,
    # well-ragusanocrosssheephoused,
    # well-cagliaritanocrosssheephoused,
    # well-sassaresecrosssheephoused,
    # well-nuoresecrosssheephoused,
    # well-oristanesecrosssheephoused,
    # well-olbiesecrosssheephoused,
    # well-algheresecrosssheephoused,
    # well-iglesientecrosssheephoused,
    # well-carboniensecrosssheephoused,
    # well-tempiesecrosssheephoused,
    # well-ogliastrinocrosssheephoused,
    # well-sulcitanocrosssheephoused,
    # well-campidanesecrosssheephoused,
    # well-logudoresecrosssheephoused,
    # well-galluresecrosssheephoused,
    # well-barbaricinocrosssheephoused,
    # well-marittimocrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # agrigentinocrosssheephousing, ennesecrosssheephousing,
    # nissenocrosssheephousing, ragusanocrosssheephousing,
    # cagliaritanocrosssheephousing, sassaresecrosssheephousing,
    # nuoresecrosssheephousing, oristanesecrosssheephousing,
    # olbiesecrosssheephousing, algheresecrosssheephousing,
    # iglesientecrosssheephousing, carboniensecrosssheephousing,
    # tempiesecrosssheephousing, ogliastrinocrosssheephousing,
    # sulcitanocrosssheephousing, campidanesecrosssheephousing,
    # logudoresecrosssheephousing, galluresecrosssheephousing,
    # barbaricinocrosssheephousing, marittimocrosssheephousing) and nouns,
    # agrigentinocrosssheephous, ennesecrosssheephous,
    # nissenocrosssheephous, ragusanocrosssheephous,
    # cagliaritanocrosssheephous, sassaresecrosssheephous,
    # nuoresecrosssheephous, oristanesecrosssheephous,
    # olbiesecrosssheephous, algheresecrosssheephous,
    # iglesientecrosssheephous, carboniensecrosssheephous,
    # tempiesecrosssheephous, ogliastrinocrosssheephous,
    # sulcitanocrosssheephous, campidanesecrosssheephous,
    # logudoresecrosssheephous, galluresecrosssheephous,
    # barbaricinocrosssheephous, marittimocrosssheephous) stay generate,
    # for the same reason. Spare well-ozieresecrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The
    # well-tarantinocrosssheephoused,
    # well-brindisinocrosssheephoused,
    # well-materanocrosssheephoused,
    # well-potentinocrosssheephoused,
    # well-cosentinocrosssheephoused,
    # well-catanzaresecrosssheephoused,
    # well-crotonesecrosssheephoused,
    # well-vibonesecrosssheephoused,
    # well-lametinocrosssheephoused,
    # well-paolanocrosssheephoused,
    # well-rossanesecrosssheephoused,
    # well-castrovillaresecrosssheephoused,
    # well-coriglianesecrosssheephoused,
    # well-cirotanocrosssheephoused,
    # well-squillacesecrosssheephoused,
    # well-palermitanocrosssheephoused,
    # well-catanesecrosssheephoused,
    # well-messinesecrosssheephoused,
    # well-siracusanocrosssheephoused,
    # well-trapanesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # tarantinocrosssheephousing, brindisinocrosssheephousing, materanocrosssheephousing,
    # potentinocrosssheephousing, cosentinocrosssheephousing, catanzaresecrosssheephousing,
    # crotonesecrosssheephousing, vibonesecrosssheephousing, lametinocrosssheephousing,
    # paolanocrosssheephousing, rossanesecrosssheephousing, castrovillaresecrosssheephousing,
    # coriglianesecrosssheephousing, cirotanocrosssheephousing, squillacesecrosssheephousing,
    # palermitanocrosssheephousing, catanesecrosssheephousing, messinesecrosssheephousing,
    # siracusanocrosssheephousing, trapanesecrosssheephousin) and nouns
    # tarantinocrosssheephous, brindisinocrosssheephous, materanocrosssheephous,
    # potentinocrosssheephous, cosentinocrosssheephous, catanzaresecrosssheephous,
    # crotonesecrosssheephous, vibonesecrosssheephous, lametinocrosssheephous,
    # paolanocrosssheephous, rossanesecrosssheephous, castrovillaresecrosssheephous,
    # coriglianesecrosssheephous, cirotanocrosssheephous, squillacesecrosssheephous,
    # palermitanocrosssheephous, catanesecrosssheephous, messinesecrosssheephous,
    # siracusanocrosssheephous, trapanesecrosssheephou) stay generate
    # for the same reason. Spare well-agrigentinocrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-todinocrosssheephoused,
    # well-narnesecrosssheephoused,
    # well-amerinocrosssheephoused,
    # well-reatinocrosssheephoused,
    # well-viterbesecrosssheephoused,
    # well-frusinatecrosssheephoused,
    # well-latinensecrosssheephoused,
    # well-aquilanocrosssheephoused,
    # well-pescaresecrosssheephoused,
    # well-chietinocrosssheephoused,
    # well-teramanocrosssheephoused,
    # well-campobassanocrosssheephoused,
    # well-iserninocrosssheephoused,
    # well-beneventanocrosssheephoused,
    # well-avellinesecrosssheephoused,
    # well-salernitanocrosssheephoused,
    # well-casertanocrosssheephoused,
    # well-napoletanocrosssheephoused,
    # well-baresecrosssheephoused,
    # well-foggianocrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (todinocrosssheephousing, narnesecrosssheephousing, amerinocrosssheephousing, reatinocrosssheephousing,
    # viterbesecrosssheephousing, frusinatecrosssheephousing, latinensecrosssheephousing, aquilanocrosssheephousing,
    # pescaresecrosssheephousing, chietinocrosssheephousing, teramanocrosssheephousing, campobassanocrosssheephousing,
    # iserninocrosssheephousing, beneventanocrosssheephousing, avellinesecrosssheephousing, salernitanocrosssheephousing,
    # casertanocrosssheephousing, napoletanocrosssheephousing, baresecrosssheephousing, foggianocrosssheephousing) and nouns
    # (todinocrosssheephous, narnesecrosssheephous, amerinocrosssheephous, reatinocrosssheephous,
    # viterbesecrosssheephous, frusinatecrosssheephous, latinensecrosssheephous, aquilanocrosssheephous,
    # pescaresecrosssheephous, chietinocrosssheephous, teramanocrosssheephous, campobassanocrosssheephous,
    # iserninocrosssheephous, beneventanocrosssheephous, avellinesecrosssheephous, salernitanocrosssheephous,
    # casertanocrosssheephous, napoletanocrosssheephous, baresecrosssheephous, foggianocrosssheephous) stay generate
    # for the same reason. Spare well-tarantinocrosssheephoused not
    # needed; well-leccesecrosssheephoused already reviews.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-urbinatecrosssheephoused,
    # well-riminesecrosssheephoused,
    # well-forlivesecrosssheephoused,
    # well-ravennatecrosssheephoused,
    # well-ferraresecrosssheephoused,
    # well-bolognesecrosssheephoused,
    # well-cesenatecrosssheephoused,
    # well-faentinocrosssheephoused,
    # well-imolesecrosssheephoused,
    # well-carraresecrosssheephoused,
    # well-viaregginocrosssheephoused,
    # well-pontederesecrosssheephoused,
    # well-empolesecrosssheephoused,
    # well-volterranocrosssheephoused,
    # well-colligianocrosssheephoused,
    # well-chiusinocrosssheephoused,
    # well-orvietanocrosssheephoused,
    # well-spoletinocrosssheephoused,
    # well-folignatecrosssheephoused,
    # well-assisiatecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (urbinatecrosssheephousing, riminesecrosssheephousing, forlivesecrosssheephousing, ravennatecrosssheephousing,
    # ferraresecrosssheephousing, bolognesecrosssheephousing, cesenatecrosssheephousing, faentinocrosssheephousing,
    # imolesecrosssheephousing, carraresecrosssheephousing, viaregginocrosssheephousing, pontederesecrosssheephousing,
    # empolesecrosssheephousing, volterranocrosssheephousing, colligianocrosssheephousing, chiusinocrosssheephousing,
    # orvietanocrosssheephousing, spoletinocrosssheephousing, folignatecrosssheephousing, assisiatecrosssheephousing) and nouns
    # (urbinatecrosssheephous, riminesecrosssheephous, forlivesecrosssheephous, ravennatecrosssheephous,
    # ferraresecrosssheephous, bolognesecrosssheephous, cesenatecrosssheephous, faentinocrosssheephous,
    # imolesecrosssheephous, carraresecrosssheephous, viaregginocrosssheephous, pontederesecrosssheephous,
    # empolesecrosssheephous, volterranocrosssheephous, colligianocrosssheephous, chiusinocrosssheephous,
    # orvietanocrosssheephous, spoletinocrosssheephous, folignatecrosssheephous, assisiatecrosssheephous) stay generate
    # for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-savonesecrosssheephoused,
    # well-imperiesecrosssheephoused,
    # well-genovesecrosssheephoused,
    # well-spezzinocrosssheephoused,
    # well-lucchesecrosssheephoused,
    # well-pisanocrosssheephoused,
    # well-livornesecrosssheephoused,
    # well-grossetanocrosssheephoused,
    # well-senesecrosssheephoused,
    # well-aretinocrosssheephoused,
    # well-fiorentinocrosssheephoused,
    # well-pratesecrosssheephoused,
    # well-pistoiesecrosssheephoused,
    # well-peruginocrosssheephoused,
    # well-ternanocrosssheephoused,
    # well-anconetanocrosssheephoused,
    # well-pesaresecrosssheephoused,
    # well-maceratesecrosssheephoused,
    # well-ascolanocrosssheephoused,
    # well-fermanocrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (savonesecrosssheephousing, imperiesecrosssheephousing, genovesecrosssheephousing, spezzinocrosssheephousing,
    # lucchesecrosssheephousing, pisanocrosssheephousing, livornesecrosssheephousing, grossetanocrosssheephousing,
    # senesecrosssheephousing, aretinocrosssheephousing, fiorentinocrosssheephousing, pratesecrosssheephousing,
    # pistoiesecrosssheephousing, peruginocrosssheephousing, ternanocrosssheephousing, anconetanocrosssheephousing,
    # pesaresecrosssheephousing, maceratesecrosssheephousing, ascolanocrosssheephousing, fermanocrosssheephousing) and nouns
    # (savonesecrosssheephous, imperiesecrosssheephous, genovesecrosssheephous, spezzinocrosssheephous,
    # lucchesecrosssheephous, pisanocrosssheephous, livornesecrosssheephous, grossetanocrosssheephous,
    # senesecrosssheephous, aretinocrosssheephous, fiorentinocrosssheephous, pratesecrosssheephous,
    # pistoiesecrosssheephous, peruginocrosssheephous, ternanocrosssheephous, anconetanocrosssheephous,
    # pesaresecrosssheephous, maceratesecrosssheephous, ascolanocrosssheephous, fermanocrosssheephous) stay generate
    # for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-garfagninacrosssheephoused,
    # well-appenninicacrosssheephoused,
    # well-modenesecrosssheephoused,
    # well-reggianacrosssheephoused,
    # well-parmigianacrosssheephoused,
    # well-piacentinacrosssheephoused,
    # well-cremonesecrosssheephoused,
    # well-mantovanacrosssheephoused,
    # well-brescianacrosssheephoused,
    # well-pavesecrosssheephoused,
    # well-lodigianacrosssheephoused,
    # well-comascacrosssheephoused,
    # well-varesinacrosssheephoused,
    # well-lecchesecrosssheephoused,
    # well-sondriesecrosssheephoused,
    # well-novaresecrosssheephoused,
    # well-verbanacrosssheephoused,
    # well-astigianacrosssheephoused,
    # well-alessandrinacrosssheephoused,
    # well-cuneesecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (garfagninacrosssheephousing, appenninicacrosssheephousing, modenesecrosssheephousing,
    # reggianacrosssheephousing, parmigianacrosssheephousing, piacentinacrosssheephousing,
    # cremonesecrosssheephousing, mantovanacrosssheephousing, brescianacrosssheephousing,
    # pavesecrosssheephousing, lodigianacrosssheephousing, comascacrosssheephousing,
    # varesinacrosssheephousing, lecchesecrosssheephousing, sondriesecrosssheephousing,
    # novaresecrosssheephousing, verbanacrosssheephousing, astigianacrosssheephousing,
    # alessandrinacrosssheephousing, cuneesecrosssheephousing) and nouns
    # (garfagninacrosssheephous, appenninicacrosssheephous, modenesecrosssheephous,
    # reggianacrosssheephous, parmigianacrosssheephous, piacentinacrosssheephous, cremonesecrosssheephous,
    # mantovanacrosssheephous, brescianacrosssheephous, pavesecrosssheephous, lodigianacrosssheephous,
    # comascacrosssheephous, varesinacrosssheephous, lecchesecrosssheephous,
    # sondriesecrosssheephous, novaresecrosssheephous, verbanacrosssheephous,
    # astigianacrosssheephous, alessandrinacrosssheephous, cuneesecrosssheephous) stay generate
    # for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-ojaladacrosssheephoused,
    # well-cartujanacrosssheephoused,
    # well-bordaleiracrosssheephoused,
    # well-saloiacrosssheephoused,
    # well-campanicacrosssheephoused,
    # well-mondegueiracrosssheephoused,
    # well-sardacrosssheephoused,
    # well-comisanacrosssheephoused,
    # well-pinziritacrosssheephoused,
    # well-barbarescacrosssheephoused,
    # well-leccesecrosssheephoused,
    # well-altamuranacrosssheephoused,
    # well-massesecrosssheephoused,
    # well-bergamascacrosssheephoused,
    # well-biellesecrosssheephoused,
    # well-lamoncrosssheephoused,
    # well-alpagotacrosssheephoused,
    # well-brognacrosssheephoused,
    # well-fozacrosssheephoused,
    # well-vicentinacrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (ojaladacrosssheephousing, cartujanacrosssheephousing, bordaleiracrosssheephousing,
    # saloiacrosssheephousing, campanicacrosssheephousing, mondegueiracrosssheephousing,
    # sardacrosssheephousing, comisanacrosssheephousing, pinziritacrosssheephousing,
    # barbarescacrosssheephousing, leccesecrosssheephousing, altamuranacrosssheephousing,
    # massesecrosssheephousing, bergamascacrosssheephousing, biellesecrosssheephousing,
    # lamoncrosssheephousing, alpagotacrosssheephousing, brognacrosssheephousing,
    # fozacrosssheephousing, vicentinacrosssheephousing) and nouns
    # (ojaladacrosssheephous, cartujanacrosssheephous, bordaleiracrosssheephous,
    # saloiacrosssheephous, campanicacrosssheephous, mondegueiracrosssheephous, sardacrosssheephous,
    # comisanacrosssheephous, pinziritacrosssheephous, barbarescacrosssheephous, leccesecrosssheephous,
    # altamuranacrosssheephous, massesecrosssheephous, bergamascacrosssheephous,
    # biellesecrosssheephous, lamoncrosssheephous, alpagotacrosssheephous,
    # brognacrosssheephous, fozacrosssheephous, vicentinacrosssheephous) stay generate
    # for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-rubiadelmolarcrosssheephoused,
    # well-segovianacrosssheephoused,
    # well-sorianacrosssheephoused,
    # well-leonesacrosssheephoused,
    # well-zamoranacrosssheephoused,
    # well-salmantinacrosssheephoused,
    # well-abulensecrosssheephoused,
    # well-conquensecrosssheephoused,
    # well-turolensecrosssheephoused,
    # well-oscensecrosssheephoused,
    # well-leridanacrosssheephoused,
    # well-valencianacrosssheephoused,
    # well-murcianacrosssheephoused,
    # well-granadinacrosssheephoused,
    # well-malaguenacrosssheephoused,
    # well-cordobesacrosssheephoused,
    # well-sevillanacrosssheephoused,
    # well-gaditanacrosssheephoused,
    # well-jiennensecrosssheephoused,
    # well-almeriensecrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (rubiadelmolarcrosssheephousing, segovianacrosssheephousing, sorianacrosssheephousing,
    # leonesacrosssheephousing, zamoranacrosssheephousing, salmantinacrosssheephousing,
    # abulensecrosssheephousing, conquensecrosssheephousing, turolensecrosssheephousing,
    # oscensecrosssheephousing, leridanacrosssheephousing, valencianacrosssheephousing,
    # murcianacrosssheephousing, granadinacrosssheephousing, malaguenacrosssheephousing,
    # cordobesacrosssheephousing, sevillanacrosssheephousing, gaditanacrosssheephousing,
    # jiennensecrosssheephousing, almeriensecrosssheephousing) and nouns
    # (rubiadelmolarcrosssheephous, segovianacrosssheephous, sorianacrosssheephous,
    # leonesacrosssheephous, zamoranacrosssheephous, salmantinacrosssheephous, abulensecrosssheephous,
    # conquensecrosssheephous, turolensecrosssheephous, oscensecrosssheephous, leridanacrosssheephous,
    # valencianacrosssheephous, murcianacrosssheephous, granadinacrosssheephous,
    # malaguenacrosssheephous, cordobesacrosssheephous, sevillanacrosssheephous,
    # gaditanacrosssheephous, jiennensecrosssheephous, almeriensecrosssheephous) stay generate
    # for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-ojinegracrosssheephoused,
    # well-castellanacrosssheephoused,
    # well-colmenarenacrosssheephoused,
    # well-guirracrosssheephoused,
    # well-xisquetacrosssheephoused,
    # well-ripollesacrosssheephoused,
    # well-aranesacrosssheephoused,
    # well-carranzanacrosssheephoused,
    # well-sasiardicrosssheephoused,
    # well-lojenacrosssheephoused,
    # well-montesinacrosssheephoused,
    # well-alcarrenacrosssheephoused,
    # well-talaveranacrosssheephoused,
    # well-ansotanacrosssheephoused,
    # well-tensinacrosssheephoused,
    # well-jacetanacrosssheephoused,
    # well-maellanacrosssheephoused,
    # well-roncalesacrosssheephoused,
    # well-salacencacrosssheephoused,
    # well-baztanesacrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (ojinegracrosssheephousing, castellanacrosssheephousing, colmenarenacrosssheephousing,
    # guirracrosssheephousing, xisquetacrosssheephousing, ripollesacrosssheephousing,
    # aranesacrosssheephousing, carranzanacrosssheephousing, sasiardicrosssheephousing,
    # lojenacrosssheephousing, montesinacrosssheephousing, alcarrenacrosssheephousing,
    # talaveranacrosssheephousing, ansotanacrosssheephousing, tensinacrosssheephousing,
    # jacetanacrosssheephousing, maellanacrosssheephousing, roncalesacrosssheephousing,
    # salacencacrosssheephousing, baztanesacrosssheephousing,
    # baztanesacrosssheephousing) and nouns
    # (ojinegracrosssheephous, castellanacrosssheephous, colmenarenacrosssheephous,
    # guirracrosssheephous, xisquetacrosssheephous, ripollesacrosssheephous,
    # aranesacrosssheephous, carranzanacrosssheephous, sasiardicrosssheephous,
    # lojenacrosssheephous, montesinacrosssheephous, alcarrenacrosssheephous,
    # talaveranacrosssheephous, ansotanacrosssheephous, tensinacrosssheephous,
    # jacetanacrosssheephous, maellanacrosssheephous, roncalesacrosssheephous,
    # salacencacrosssheephous, baztanesacrosssheephous,
    # baztanesacrosssheephous) stay generate
    # for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-mourerouscrosssheephoused,
    # well-manechcrosssheephoused,
    # well-bascobearnaisecrosssheephoused,
    # well-tarasconnaisecrosssheephoused, well-prealpesdusudcrosssheephoused,
    # well-raiolecrosssheephoused, well-solognotecrosssheephoused,
    # well-berrichoncrosssheephoused, well-shropshiredowncrosssheephoused,
    # well-colbredcrosssheephoused, well-exmoorcrosssheephoused,
    # well-dartmoorcrosssheephoused, well-teesswatercrosssheephoused,
    # well-bordercrosssheephoused, well-manchegacrosssheephoused,
    # well-churracrosssheephoused,
    # well-latxacrosssheephoused,
    # well-merinacrosssheephoused, well-rasaaragonesacrosssheephoused,
    # well-segurenacrosssheephoused shapes join them this run on the
    # same probe: every how/is form generated, every gerund and noun form
    # generated, with no ambiguous split, and their gerunds
    # (mourerouscrosssheephousing,
    # manechcrosssheephousing, bascobearnaisecrosssheephousing,
    # tarasconnaisecrosssheephousing, prealpesdusudcrosssheephousing,
    # raiolecrosssheephousing, solognotecrosssheephousing,
    # berrichoncrosssheephousing, shropshiredowncrosssheephousing,
    # colbredcrosssheephousing, exmoorcrosssheephousing,
    # dartmoorcrosssheephousing, teesswatercrosssheephousing,
    # bordercrosssheephousing, manchegacrosssheephousing,
    # churracrosssheephousing, latxacrosssheephousing,
    # merinacrosssheephousing, rasaaragonesacrosssheephousing,
    # segurenacrosssheephousing) and nouns
    # (mourerouscrosssheephous, manechcrosssheephous,
    # bascobearnaisecrosssheephous, tarasconnaisecrosssheephous,
    # prealpesdusudcrosssheephous, raiolecrosssheephous,
    # solognotecrosssheephous, berrichoncrosssheephous,
    # shropshiredowncrosssheephous, colbredcrosssheephous,
    # exmoorcrosssheephous, dartmoorcrosssheephous,
    # teesswatercrosssheephous, bordercrosssheephous,
    # manchegacrosssheephous, churracrosssheephous,
    # latxacrosssheephous, merinacrosssheephous,
    # rasaaragonesacrosssheephous, segurenacrosssheephous) stay generate
    # for the same reason.
    # Excluded, re-probed this run: well-glazed already reviews;
    # well-drained already reviews and well-slow-cooked, whose gerund
    # already reviews; well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed already
    # review; well-scaffolded already reviews; well-warehoused already
    # reviews.
    # The well-coffred, well-fanvaulted, well-squinched,
    # well-pendentived, well-hammerbeamed, well-tiebeamed,
    # well-kingposted, well-queenposted, well-nogged, well-daubed,
    # well-pargetted, well-harled, well-roughcast, well-limewashed,
    # well-whitewashed, well-distempered, well-papered,
    # well-wainscoted, well-dadoed and well-coved shapes join them
    # this run on the same probe: every how/is form generated, every
    # gerund and noun form generated, with no ambiguous split, and
    # their gerunds (coffring, fanvaulting, squinching,
    # pendentiving, hammerbeaming, tiebeaming, kingposting,
    # queenposting, nogging, daubing, pargetting, harling,
    # roughcasting, limewashing, whitewashing, distempering,
    # papering, wainscoting, dadoing, coving) and nouns (coffre,
    # fanvault, squinch, pendentive, hammerbeam, tiebeam, kingpost,
    # queenpost, nog, daub, parget, harl, roughcast, limewash,
    # whitewash, distemper, paper, wainscot, dado, cove) stay
    # generate for the same reason. Excluded, re-probed this run:
    # well-glazed already reviews; well-drained already reviews and
    # well-slow-cooked, whose gerund already reviews; well-hardened
    # and well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already review;
    # well-audited and well-exchanged, whose gerunds and nouns
    # already review; well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:reliable|robust|resilient|dependable|"
        r"fault[ -]tolerant)\b"
    ),
    re.compile(
        r"\bhow (?:reliable|robust|resilient|dependable|"
        r"fault[ -]tolerant) is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:reliability|robustness|"
        r"resilience|dependability)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # A vulnerability or insecurity verdict about supplied
    # code asks for the same assessment review gives ("is
    # this code vulnerable?", "how exploitable is this
    # module?", "what is the vulnerability of this code?",
    # "is this code insecure?"): the secure/safe spellings
    # already review, but their negative counterparts fell
    # through to generation. A code object must be named in
    # its code sense, so "is this car vulnerable?" and "how
    # vulnerable is this bridge?" keep their readings, and a
    # generation opener still wins. Property questions
    # (maintainable, readable, testable) stay explain: they
    # ask what the code is like, not for the security
    # verdict.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:vulnerable|exploitable|insecure|"
        r"unsafe)\b"
    ),
    re.compile(
        r"\bhow (?:vulnerable|exploitable|insecure|unsafe)"
        r" is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:vulnerability|"
        r"exploitability|insecurity)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # A compatibility, extensibility, accessibility,
    # usability, observability or production-ready verdict
    # about supplied code asks for the same assessment review
    # gives ("is this code compatible?", "how extensible is
    # this code?", "what is the accessibility of this code?",
    # "is this code production ready?"), as do the portability
    # noun ("what is the portability of this code?") and the
    # how-thread-safe / how-broken shapes ("how thread safe
    # is this code?", "how broken is this function?"): the
    # reliable/secure spellings and the is-thread-safe /
    # is-broken shapes already review, but these fell through
    # to generation. A code object must be named in its code
    # sense, so "is this car compatible?" and "how accessible
    # is this building?" keep their readings, and a generation
    # opener still wins. Property questions (maintainable,
    # readable, portable) stay explain: they ask what the code
    # is like, not for the quality verdict.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:compatible|extensible|accessible|"
        r"usable|observable|production[ -]ready)\b"
    ),
    re.compile(
        r"\bhow (?:compatible|extensible|accessible|usable|"
        r"observable|production[ -]ready|thread[ -]safe|broken)"
        r" is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:compatibility|extensibility|"
        r"accessibility|usability|observability|portability)"
        r"\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The thread-safety, scalability and cleanliness nouns
    # ("what is the thread safety of this code?", "what is
    # the scalability of this function?", "what is the
    # cleanliness of this module?") and the how-safe /
    # how-correct shapes ("how safe is this code?", "how
    # correct is this module?") ask for the same assessment
    # review gives: the is-thread-safe / is-scalable /
    # is-clean / is-safe / is-correct spellings already
    # review, but these fell through to generation. A code
    # object must be named in its code sense, so "what is
    # the scalability of this building?", "how safe is this
    # bridge?" and "how correct is this answer?" keep their
    # readings, and a generation opener still wins. Property
    # questions (maintainable, readable, portable) stay
    # explain: they ask what the code is like, not for the
    # quality verdict.
    re.compile(
        r"\bhow (?:safe|correct) is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:thread[ -]safety|scalability|"
        r"cleanliness)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The safety, correctness, security, quality and
    # efficiency nouns ("what is the safety of this code?",
    # "what is the correctness of this function?", "what is
    # the security of this module?", "what is the quality of
    # this code?", "what is the efficiency of this code?")
    # and the how-valid / how-idiomatic shapes ("how valid
    # is this code?", "how idiomatic is this function?") ask
    # for the same assessment review gives: the is-safe /
    # is-correct / is-secure / is-valid / is-idiomatic and
    # performance-noun spellings already review, but these
    # fell through to generation. A code object must be
    # named in its code sense, so "what is the safety of
    # this bridge?", "how valid is this ticket?" and "how
    # idiomatic is this phrase?" keep their readings, and a
    # generation opener still wins. Property questions
    # (maintainable, readable, portable) stay explain.
    re.compile(
        r"\bhow (?:valid|idiomatic) is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:safety|correctness|security|"
        r"quality|efficiency)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The stability, maturity and production-readiness nouns
    # ("what is the stability of this code?", "what is the
    # maturity of this module?", "what is the production
    # readiness of this code?") and the how-stable /
    # how-mature shapes ("how stable is this code?", "how
    # mature is this module?") ask for the same assessment
    # review gives: the is-production-ready and
    # reliability/robustness spellings already review, but
    # these fell through to generation. A code object must
    # be named in its code sense, so "what is the stability
    # of this bridge?", "how mature is this cheese?" and
    # "what is the production readiness of this factory?"
    # keep their readings, and a generation opener still
    # wins. Property questions (stable, maintainable,
    # readable, portable) stay explain.
    re.compile(
        r"\bhow (?:stable|mature) is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:stability|maturity|"
        r"production[ -]readiness)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The durability, longevity and fault-tolerance nouns
    # ("what is the durability of this code?", "what is the
    # longevity of this module?", "what is the fault
    # tolerance of this code?") and the how-durable shape
    # ("how durable is this code?") ask for the same
    # assessment review gives: the how-long-lived /
    # how-fault-tolerant and is-fault-tolerant spellings
    # already review, but these fell through to generation.
    # A code object must be named in its code sense, so
    # "what is the durability of this bridge?", "how durable
    # is this table?" and "what is the fault tolerance of
    # this machine?" keep their readings, and a generation
    # opener still wins. Property questions (maintainable,
    # readable, portable) stay explain.
    re.compile(
        r"\bhow durable is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:durability|longevity|"
        r"fault[ -]tolerance)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The endurance, lifespan, hardiness and toughness nouns
    # ("what is the endurance of this code?", "what is the
    # lifespan of this module?", "what is the hardiness of
    # this code?", "what is the toughness of this function?")
    # and the how-enduring / how-hardy / how-tough and
    # is-durable / is-enduring / is-hardy / is-tough shapes
    # ask for the same assessment review gives: the
    # durability/longevity and how-durable spellings already
    # review, but these fell through to generation. A code
    # object must be named in its code sense, so "what is
    # the endurance of this bridge?", "how hardy is this
    # plant?" and "is this steak tough?" keep their
    # readings, and a generation opener still wins. Property
    # questions (maintainable, readable, portable) stay
    # explain.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:durable|enduring|hardy|tough)\b"
    ),
    re.compile(
        r"\bhow (?:enduring|hardy|tough) is (?:this|the)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:endurance|lifespan|"
        r"hardiness|toughness)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The ruggedness, soundness, sturdiness, firmness,
    # rigidity and stiffness nouns ("what is the ruggedness
    # of this code?", "what is the soundness of this
    # module?") and the how/is rugged, sound, sturdy, firm,
    # rigid and stiff shapes ask for the same assessment
    # review gives: the endurance/toughness spellings already
    # review, but these fell through to generation. A code
    # object must be named in its code sense, so "what is
    # the ruggedness of this bridge?", "how sturdy is this
    # table?" and "is this board rigid?" keep their
    # readings, and a generation opener still wins. Property
    # questions (maintainable, readable, portable) stay
    # explain.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:rugged|sound|sturdy|firm|rigid|stiff)\b"
    ),
    re.compile(
        r"\bhow (?:rugged|sound|sturdy|firm|rigid|stiff) "
        r"is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:ruggedness|soundness|"
        r"sturdiness|firmness|rigidity|stiffness)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The flexibility, elasticity, adaptability and
    # versatility nouns ("what is the flexibility of this
    # code?", "what is the adaptability of this module?")
    # and the how/is flexible, elastic, adaptable and
    # versatile shapes ask for the same assessment review
    # gives: the ruggedness/toughness spellings already
    # review, but these fell through to generation. A code
    # object must be named in its code sense, so "what is
    # the flexibility of this hose?", "how elastic is this
    # band?" and "is this dancer versatile?" keep their
    # readings, and a generation opener still wins. Property
    # questions (maintainable, readable, modular) stay
    # explain.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:flexible|elastic|adaptable|versatile)\b"
    ),
    re.compile(
        r"\bhow (?:flexible|elastic|adaptable|versatile) "
        r"is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:flexibility|elasticity|"
        r"adaptability|versatility)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The modularity, cohesion and simplicity nouns ("what
    # is the modularity of this code?", "what is the cohesion
    # of this module?") and the how/is cohesive and simple
    # shapes ask for the same assessment review gives: the
    # flexibility/toughness spellings already review, but
    # these fell through to generation. A code object must be
    # named in its code sense, so "what is the simplicity of
    # this recipe?", "how cohesive is this team?" and "is
    # this recipe simple?" keep their readings, and a
    # generation opener still wins. The modular/complex
    # property questions and the complexity noun stay
    # explain.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:cohesive|simple)\b"
    ),
    re.compile(
        r"\bhow (?:cohesive|simple) "
        r"is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:modularity|cohesion|"
        r"simplicity)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The coupling noun ("what is the coupling of this
    # code?") and the how/is coupled shapes ask for the same
    # assessment review gives: the modularity/cohesion
    # spellings already review, but these fell through to
    # generation. A code object must be named in its code
    # sense, so "what is the coupling of this furniture?",
    # "how coupled is this team?" and "is this recipe
    # coupled?" keep their readings, and a generation opener
    # still wins. The modular/complex property questions
    # and the complexity noun stay explain.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bcoupled\b"
    ),
    re.compile(
        r"\bhow coupled "
        r"is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the coupling\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # The clarity and reusability nouns ("what is the
    # clarity of this code?", "what is the reusability of
    # this function?") and the how/is clear shapes ask for
    # the same assessment review gives: the coupling/
    # modularity spellings already review, but these fell
    # through to generation. A code object must be named in
    # its code sense, so "what is the clarity of this
    # water?", "how clear is this water?" and "is this bag
    # clear?" keep their readings, and a generation opener
    # still wins. The reusable property question and the
    # readability/maintainability nouns stay explain.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bclear\b"
    ),
    re.compile(
        r"\bhow clear "
        r"is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:clarity|reusability)"
        r"\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    # The precision and validity nouns ("what is the
    # precision of this code?", "what is the validity of
    # this function?") and the how/is precise shapes ask
    # for the same assessment review gives: the clarity/
    # coupling spellings and how/is valid already review,
    # but these fell through to generation. A code object
    # must be named in its code sense, so "what is the
    # precision of this water?", "how precise is this
    # water?" and "is this bag precise?" keep their
    # readings, and a generation opener still wins. The
    # reusable property question and the readability noun
    # stay explain.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bprecise\b"
    ),
    re.compile(
        r"\bhow precise "
        r"is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:precision|validity)"
        r"\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    # The availability, consistency, accuracy, integrity,
    # confidentiality, authenticity, accountability and
    # nonrepudiation, privacy, anonymity, transparency,
    # compliance, governance, assurance, stewardship,
    # oversight, supervision, monitoring, enforcement,
    # custody, guardianship, administration, management,
    # control, regulation, policy, ownership, possession,
    # tenure, holding, retention, preservation,
    # safeguarding, protection, entitlement, access,
    # authorization, permission, licensing, approval,
    # consent, sanction, authentication, identification,
    # verification, validation, attestation, certification,
    # accreditation, endorsement, recognition, acceptance,
    # admission, enrollment, registration, membership,
    # affiliation, association, inclusion, integration,
    # incorporation, unification, consolidation,
    # amalgamation, merger, combination, participation,
    # engagement, involvement, contribution, collaboration,
    # cooperation, coordination, interaction, communication,
    # connection, contact, dialogue, discussion,
    # conversation, correspondence, messaging, exchange,
    # transmission, reception, delivery, dispatch, receipt,
    # acknowledgement, response, outreach, notification,
    # alerting, broadcast, publication, announcement,
    # declaration, statement, briefing, summary, report,
    # memo, note, update, advisory, bulletin, circular,
    # newsletter, digest, journal, log, record, archive,
    # file, register, ledger, index, catalogue, inventory,
    # directory, roster, schedule, timetable, calendar,
    # agenda, itinerary, table, chart, graph and plot nouns
    # (listing, map, plan, diagram, figure, sketch, drawing,
    # illustration, blueprint, outline, layout, template and
    # pattern are left out: like digesting they can ask for a
    # listing, map, plan, diagram, figure, sketch, drawing,
    # illustration, blueprint, outline, layout or template of
    # the code, an explanation, and the pattern question
    # already explains, so they stay ambiguous). The
    # well-drafted, well-designed and well-modelled/modeled
    # assessment shapes belong here too ("how well-designed
    # is this code?", "is this function well-modelled?"):
    # drafting, designing and modelling themselves are left
    # out, as they can ask for a draft, design or model of
    # the code, an explanation, so they stay ambiguous. The
    # well-structured, well-written and
    # well-organized/organised shapes belong here the same
    # way: structuring, writing and organizing/organising
    # and the structure, writing and organization/
    # organisation nouns are left out, as they can ask for
    # the structure, writing or organization of the code, an
    # explanation. Well-documented and well-tested are
    # deliberately excluded in both spellings: the spaced
    # forms are established explain property questions, so
    # the pair stays ambiguous rather than flipping to the
    # quality verdict.
    # ("what is the availability of
    # this code?", "what is the integrity of this code?")
    # and the how/is available, consistent, accurate,
    # integral, confidential, authentic, accountable,
    # private, anonymous, transparent, compliant,
    # governed, assured, stewarded, overseen, supervised,
    # monitored, enforced, custodial, guarded, administered,
    # managed, controlled, regulated, adopted, owned,
    # possessed, tenured, held, retained, preserved,
    # safeguarded, protected, entitled, accessed,
    # authorized, permitted, licensed, approved,
    # consented, sanctioned, authenticated, identified,
    # verified, validated, attested, certified,
    # accredited, endorsed, recognized, accepted, admitted,
    # enrolled, registered, affiliated, associated,
    # included, integrated, incorporated, unified,
    # consolidated, amalgamated, merged, combined,
    # participating, engaged, involved, contributing,
    # collaborating, cooperating, coordinating, interacting,
    # communicating, connected, contacting, dialoguing,
    # discussing, conversing, corresponding, messaging,
    # exchanging, transmitting, receiving, delivering,
    # dispatching, acknowledging, responding, outreaching,
    # notifying, alerting, broadcasting, publishing,
    # announcing, declaring, stating, briefing, reporting,
    # noting, updating, advising, circulating, journaling,
    # logging, recording, archiving, filing, registering,
    # indexing, cataloguing, inventorying, rostering,
    # scheduling, tabulating, charting, graphing and
    # plotting (digesting, listing, mapping, planning,
    # diagramming, sketching, drawing, illustrating and
    # outlining are left out: like summarizing they can ask
    # for a digest, listing, mapping, plan, diagram, sketch,
    # drawing, illustration or outline of the code, an
    # explanation, so they stay ambiguous)
    # shapes ask
    # for the same assessment
    # review gives: the clarity/precision spellings already
    # review, but these fell through to generation. A code
    # object must be named in its code sense, so "what is
    # the consistency of this bag?", "how available is
    # this water?" and "is this bag available?" keep their
    # readings, and a generation opener still wins. The
    # reusable property question and the readability noun
    # stay explain, as do summarizing, digesting, listing,
    # mapping and planning.
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:well[- ](?:drafted|designed|modelled|modeled|structured|written|organized|organised|maintained|commented|factored|abstracted|encapsulated|architected|engineered|crafted|built|formed|tuned|calibrated|balanced|separated|isolated|defined|specified|typed|scoped|layered|named|ordered|placed|positioned|aligned|matched|suited|fitted|composed|assembled|grouped|arranged|classed|sorted|categorized|categorised|clustered|divided|segmented|batched|partitioned|apportioned|allocated|distributed|shared|proportioned|scaled|decoupled|modularized|modularised|formatted|indented|spaced|polished|refined|streamlined|labelled|labeled|covered|sequenced|honed|planned|rounded|thought-out|behaved|curated|reasoned|argued|supported|grounded|established|thought|chosen|considered|informed|judged|proven|regarded|timed|meant|run|known|executed|implemented|constructed|conceived|founded|justified|substantiated|evidenced|deliberated|weighed|intentioned|motivated|aimed|defended|targeted|focused|focussed|articulated|expressed|presented|illustrated|demonstrated|phrased|worded|shaped|measured|weighted|reckoned|counted|gauged|appraised|paced|synchronized|orchestrated|choreographed|staged|accelerated|parallelized|vectorized|memoized|threaded|multithreaded|concurrent|pipelined|encrypted|sanitized|fortified|automated|generalized|specialized|normalized|parameterized|compact|debounced|throttled|profiled|benchmarked|instrumented|queued|buffered|sharded|replicated|pooled|prioritized|compressed|minified|bundled|tree-shaken|lazy-loaded|prefetched|traced|metered|sampled|paginated|retried|checkpointed|versioned|migrated|seeded|mocked|stubbed|fuzzed|linted|sandboxed|containerized|deployed|patched|refactored|restored|recovered|backed-up|rolled-back|feature-flagged|rate-limited|load-balanced|canaried|failover-ready|backed-off|snapshotted|mirrored|proxied|gatewayed|meshed|federated|autoscaled|provisioned|configured|parameterised|templated|scaffolded|generated|compiled|linked|packaged|released|tagged|branched|rebased|cherry-picked|squashed|hosted|served|routed|forwarded|redirected|warmed|primed|rotated|renewed|revoked|expired|refreshed|synced|drained|flushed|compacted|vacuumed|cooled|heated|frozen|thawed|shipped|stored|warehoused|flagged|marked|stamped|sealed|dated|booked|reserved|painted|printed|bound|wrapped|boxed|crated|palletized|graded|priced|costed|invoiced|billed|paid|refunded|credited|debited|settled|cleared|reconciled|rejected|returned|replaced|repaired|serviced|cleaned|washed|scrubbed|waxed|buffed|sanded|varnished|lacquered|stained|dyed|bleached|ironed|pressed|folded|hung|dried|aired|ventilated|insulated|soundproofed|waterproofed|fireproofed|rustproofed|childproofed|mopped|dusted|swept|rinsed|soaked|shined|brightened|whitened|darkened|lightened|softened|loosened|tightened|straightened|flattened|smoothed|roughened|sharpened|dulled|chilled|melted|boiled|baked|fried|roasted|toasted|grilled|steamed|smoked|cured|pickled|fermented|aged|seasoned|flavored|sweetened|salted|peppered|buttered|oiled|greased|lubricated|cut|sliced|diced|chopped|minced|ground|grated|shredded|peeled|cored|hulled|shelled|cracked|crushed|mashed|blended|whisked|beaten|stirred|mixed|kneaded|rolled|stretched|poured|spread|scooped|plated|garnished|dressed|stuffed|filled|packed|stacked|heaped|mounded|swirled|drizzled|sprinkled|glazed|frosted|iced|whipped|churned|carved|trimmed|shaved|squeezed|strained|filtered|sifted|topped|coated|crusted|breaded|battered|marinated|brined|canned|jarred|bottled|seared|braised|stewed|simmered|poached|blanched|parboiled|scalded|singed|charred|blackened|browned|crisped|caramelized|candied|sugared|honeyed|spiced|herbed|sauced|soured|bittered|tarted|zested|juiced|pulped|pureed|sieved|defrosted|reheated|preheated|overcooked|undercooked|pressure-cooked|deep-fried|pan-fried|stir-fried|air-fried|oven-baked|sun-dried|brewed|distilled|percolated|infused|steeped|extracted|concentrated|diluted|thickened|thinned|reduced|evaporated|condensed|crystallized|granulated|powdered|flaked|crumbled|microwaved|tempered|woven|knitted|stitched|embroidered|quilted|spun|twisted|braided|tied|knotted|laced|buttoned|zipped|belted|strapped|buckled|hooked|pinned|nailed|screwed|hemmed|sewn|mended|darned|pleated|gathered|ruched|smocked|appliqued|fringed|tasseled|beaded|sequined|studded|riveted|welded|soldered|glued|taped|clamped|bolted|hinged|latched|locked|chained|shackled|padlocked|barred|gated|fenced|walled|roofed|floored|tiled|carpeted|curtained|shuttered|paneled|plastered|bricked|paved|cobbled|gravelled|mortared|grouted|caulked|wired|plumbed|vented|ducted|piped|cabled|socketed|switched|fused|earthed|bonded|anchored|braced|propped|planked|boarded|shingled|thatched|slated|rendered|stuccoed|weatherboarded|clapboarded|lintelled|underpinned|piled|sheeted|decked|bridged|tunneled|dammed|diked|embanked|terraced|curbed|guttered|trussed|girdered|beamed|joisted|raftered|footed|silled|shored|buttressed|vaulted|arched|domed|turreted|strutted|battened|lagged|cleated|bracketed|mullioned|transomed|casemented|dormered|gabled|hipped|mansarded|gambrelled|jerkinheaded|parapeted|crenellated|machicolated|corbelled|dentilled|modillioned|rusticated|quoined|ashlarred|rubbled|coursed|pedimented|columned|pilastered|friezed|corniced|eaved|soffited|bargeboarded|verandahed|porched|balconied|bayed|chimneyed|orielled|entablatured|architraved|keystoned|voussoired|imposted|abutted|fenestrated|porticoed|colonnaded|arcaded|cloistered|spired|pinnacled|finialed|crocketed|traceried|lanceted|splayed|chamfered|bevelled|moulded|molded|panelled|coffered|ribbed|groined|coffred|fanvaulted|squinched|pendentived|hammerbeamed|tiebeamed|kingposted|queenposted|nogged|daubed|pargetted|harled|roughcast|limewashed|whitewashed|distempered|papered|wainscoted|dadoed|coved|shelved|cupboarded|closeted|alcoved|recessed|niched|apsed|chancelled|transepted|aisled|clerestoried|triforied|galleried|mezzanined|loggiaed|pergolaed|gazeboed|bossed|lierned|tierceroned|balustraded|newelled|spindled|treaded|risered|stringered|landinged|staircased|banistered|voluted|stepped|ramped|platformed|draped|blinded|ceilinged|screened|latticed|trellised|hedged|doored|windowed|handrailed|railed|staired|skylighted|atticked|cellared|basemented|lofted|garaged|kitchened|bathroomed|bedroomed|hallwayed|corridored|vestibuled|lobbied|foyered|wardrobed|framed|sunroomed|conservatoried|atriumed|rotundaed|cupolaed|towered|steepled|belfried|campaniled|minareted|pagodaed|templed|chapelled|churched|mosqued|synagogued|cathedraled|basilicaed|abbeyed|monasteried|prioryed|hermitaged|convented|nunneryed|rectoryed|vicaraged|parsonaged|mansed|presbyteried|barned|cottaged|cabined|hutted|lodged|inned|hoteled|moteled|hosteled|dormitoried|apartmented|housed|mansioned|villaed|bungalowed|chaleted|townhoused|penthoused|duplexed|triplexed|condomed|studioed|bedsitted|tenemented|brownstoned|rowhoused|farmhoused|ranchhoused|lakehoused|treehoused|boathoused|guesthoused|clubhoused|playhoused|dollhoused|greenhoused|storehoused|icehoused|powerhoused|customhoused|courthoused|jailhoused|workhoused|poorhoused|almshoused|bunkhoused|roadhoused|summerhoused|winterhoused|bathhoused|firehoused|lighthoused|slaughterhoused|packinghoused|countinghoused|clearinghoused|boardinghoused|lodginghoused|eatinghoused|alehoused|brewhoused|coffeehoused|teahoused|washoused|bakehoused|smokehoused|springhoused|millhoused|gatehoused|tollhoused|guardhoused|watchhoused|pumphoused|enginehoused|carriagehoused|coachhoused|doghoused|cathoused|birdhoused|pigeonhoused|henhoused|stablehoused|cowhoused|pighoused|sheephoused|goathoused|monkeyhoused|lionhoused|tigerhoused|bearhoused|wolfhoused|foxhoused|deerhoused|rabbithoused|mousehoused|rathoused|bathoused|snakehoused|froghoused|turtlehoused|fishhoused|crabhoused|beehoused|anthoused|spiderhoused|wormhoused|snailhoused|duckhoused|goosehoused|turkeyhoused|elephanthoused|zebrahoused|giraffehoused|kangaroohoused|koalahoused|pandahoused|hippohoused|rhinohoused|crocodilehoused|alligatorhoused|penguinhoused|owlhoused|eaglehoused|hawkhoused|falconhoused|crowhoused|ravenhoused|sparrowhoused|robinhoused|finchhoused|chickenhoused|larkhoused|wrenhoused|dovehoused|swanhoused|cranehoused|storkhoused|heronhoused|ibishoused|emuhoused|ostrichhoused|peacockhoused|parrothoused|canaryhoused|flamingohoused|pelicanhoused|seagullhoused|puffinhoused|kiwihoused|moosehoused|buffalohoused|bisonhoused|yakhoused|llamahoused|alpacahoused|donkeyhoused|mulehoused|horsehoused|camelhoused|reindeerhoused|caribouhoused|elkhoused|antelopehoused|gazellehoused|impalahoused|wildebeesthoused|springbockhoused|oryxhoused|kuduhoused|elandhoused|hartebeesthoused|gnuhoused|blesbokhoused|bontebokhoused|topihoused|tsessebehoused|dikdikhoused|steenbokhoused|duikerhoused|klipspringerhoused|oribihoused|reedbuckhoused|waterbuckhoused|lechwehoused|pukuhoused|kobhoused|sitatungahoused|nyalahoused|bushbuckhoused|bongohoused|sablehoused|roanhoused|gemsbokhoused|addaxhoused|dibataghoused|gerenukhoused|hirolahoused|korrigumhoused|sassabyhoused|blackbuckhoused|chinkarahoused|nilgaihoused|saigahoused|chiruhoused|pronghornhoused|serowhoused|goralhoused|takinhoused|muskdeerhoused|muntjachoused|puduhoused|brockethoused|mazamahoused|huemulhoused|tarucahoused|sambarhoused|chitalhoused|axisdeerhoused|hogdeerhoused|barasinghahoused|fallowdeerhoused|roedeerhoused|reddeerhoused|sikadeerhoused|whitetailhoused|muledeerhoused|wapitihoused|muskoxhoused|bharalhoused|argalihoused|mouflonhoused|urialhoused|ibexhoused|markhorhoused|tahrhoused|chamoishoused|aoudadhoused|bighornhoused|thinhornhoused|dallsheephoused|stonesheephoused|mountaingoathoused|nilgiritahrhoused|himalayantahrhoused|arabiantahrhoused|pyreneanchamoishoused|appenninechamoishoused|balkansheephoused|corsicansheephoused|soaysheephoused|hebrideansheephoused|manxsheephoused|shetlandsheephoused|jacobsheephoused|dorsetsheephoused|suffolksheephoused|hampshiresheephoused|southdownsheephoused|ryelandsheephoused|cotswoldsheephoused|lincolnsheephoused|leicestersheephoused|wensleydalesheephoused|teeswatersheephoused|borderleicestersheephoused|bluefacedleicestersheephoused|cheviotsheephoused|blackfacesheephoused|swaledalesheephoused|herdwicksheephoused|romneysheephoused|merinosheephoused|rambouilletsheephoused|corriedalesheephoused|polypaysheephoused|targheesheephoused|columbiasheephoused|debouilletsheephoused|finnsheephoused|icelandicsheephoused|gotlandsheephoused|romanovsheephoused|katahdinsheephoused|dorpersheephoused|stcroixsheephoused|barbadossheephoused|texelsheephoused|charollaissheephoused|zwartblessheephoused|shropshiresheephoused|oxfordsheephoused|northcountrycheviotsheephoused|southcountrycheviotsheephoused|hillradnorsheephoused|kerryhillsheephoused|llanwenogsheephoused|balwensheephoused|badgerfacesheephoused|torwensheephoused|tordusheephoused|whitefacedwoodlandsheephoused|derbyshiregritstonesheephoused|lonksheephoused|roughfellsheephoused|dalesbredsheephoused|mashamsheephoused|greyfacesheephoused|scotchmulesheephoused|welshmulesheephoused|lleynsheephoused|beulahspeckledfacesheephoused|castlemilkmooritsheephoused|manxloaghtansheephoused|portlandsheephoused|wiltshirehornsheephoused|dorsethornsheephoused|exmoorhornsheephoused|whitefacedartmoorsheephoused|devonclosewoolsheephoused|devonlongwoolsheephoused|dartmoorgreyfacesheephoused|dartmoorwhitefacesheephoused|berrichondussheephoused|berrichonduchersheephoused|rougeouestsheephoused|iledefrancesheephoused|suffolkcrosssheephoused|hampshiredownsheephoused|oxforddownsheephoused|shropshirecrosssheephoused|southdowncrosssheephoused|hampshirecrosssheephoused|dorsetcrosssheephoused|ryelandcrosssheephoused|cotswoldcrosssheephoused|lincolncrosssheephoused|leicestercrosssheephoused|wensleydalecrosssheephoused|teeswatercrosssheephoused|cheviotcrosssheephoused|blackfacecrosssheephoused|swaledalecrosssheephoused|herdwickcrosssheephoused|romneycrosssheephoused|merinocrosssheephoused|corriedalecrosssheephoused|polypaycrosssheephoused|targheecrosssheephoused|columbiacrosssheephoused|finncrosssheephoused|icelandiccrosssheephoused|gotlandcrosssheephoused|romanovcrosssheephoused|katahdincrosssheephoused|dorpercrosssheephoused|stcroixcrosssheephoused|barbadoscrosssheephoused|texelcrosssheephoused|charollaiscrosssheephoused|zwartblescrosssheephoused|oxfordcrosssheephoused|northcountrycheviotcrosssheephoused|southcountrycheviotcrosssheephoused|hillradnorcrosssheephoused|kerryhillcrosssheephoused|llanwenogcrosssheephoused|balwencrosssheephoused|badgerfacecrosssheephoused|torwencrosssheephoused|torduscrosssheephoused|whitefacedwoodlandcrosssheephoused|derbyshiregritstonecrosssheephoused|lonkcrosssheephoused|roughfellcrosssheephoused|dalesbredcrosssheephoused|mashamcrosssheephoused|greyfacecrosssheephoused|scotchmulecrosssheephoused|welshmulecrosssheephoused|lleyncrosssheephoused|beulahspeckledfacecrosssheephoused|castlemilkmooritcrosssheephoused|manxloaghtancrosssheephoused|portlandcrosssheephoused|wiltshirehorncrosssheephoused|dorsethorncrosssheephoused|exmoorhorncrosssheephoused|whitefacedartmoorcrosssheephoused|devonclosewoolcrosssheephoused|devonlongwoolcrosssheephoused|dartmoorgreyfacecrosssheephoused|dartmoorwhitefacecrosssheephoused|berrichonduscrosssheephoused|berrichonduchercrosssheephoused|rougeouestcrosssheephoused|iledefrancecrosssheephoused|hampshiredowncrosssheephoused|oxforddowncrosssheephoused|norfolkhorncrosssheephoused|jacobscrosssheephoused|hebrideancrosssheephoused|northronaldsaycrosssheephoused|soaycrosssheephoused|boreraycrosssheephoused|bluefacedleicestercrosssheephoused|borderleicestercrosssheephoused|englishleicestercrosssheephoused|dorsetdowncrosssheephoused|suffolkdowncrosssheephoused|wiltshiredowncrosssheephoused|clunforestcrosssheephoused|kerrypolledcrosssheephoused|galwaycrosssheephoused|roslincrosssheephoused|hillswickcrosssheephoused|northcountrycrosssheephoused|southcountrycrosssheephoused|perendalecrosssheephoused|coopworthcrosssheephoused|eastfriesiancrosssheephoused|awassicrosssheephoused|assafcrosssheephoused|lacaunecrosssheephoused|charmoisecrosssheephoused|vendeecrosssheephoused|boulonnaiscrosssheephoused|caussescrosssheephoused|limousinecrosssheephoused|bizetcrosssheephoused|ravacrosssheephoused|mourerouscrosssheephoused|manechcrosssheephoused|bascobearnaisecrosssheephoused|tarasconnaisecrosssheephoused|prealpesdusudcrosssheephoused|raiolecrosssheephoused|solognotecrosssheephoused|berrichoncrosssheephoused|shropshiredowncrosssheephoused|colbredcrosssheephoused|exmoorcrosssheephoused|dartmoorcrosssheephoused|teesswatercrosssheephoused|bordercrosssheephoused|manchegacrosssheephoused|churracrosssheephoused|latxacrosssheephoused|merinacrosssheephoused|rasaaragonesacrosssheephoused|segurenacrosssheephoused|ojinegracrosssheephoused|castellanacrosssheephoused|colmenarenacrosssheephoused|guirracrosssheephoused|xisquetacrosssheephoused|ripollesacrosssheephoused|aranesacrosssheephoused|carranzanacrosssheephoused|sasiardicrosssheephoused|lojenacrosssheephoused|montesinacrosssheephoused|alcarrenacrosssheephoused|talaveranacrosssheephoused|ansotanacrosssheephoused|tensinacrosssheephoused|jacetanacrosssheephoused|maellanacrosssheephoused|roncalesacrosssheephoused|salacencacrosssheephoused|baztanesacrosssheephoused|rubiadelmolarcrosssheephoused|segovianacrosssheephoused|sorianacrosssheephoused|leonesacrosssheephoused|zamoranacrosssheephoused|salmantinacrosssheephoused|abulensecrosssheephoused|conquensecrosssheephoused|turolensecrosssheephoused|oscensecrosssheephoused|leridanacrosssheephoused|valencianacrosssheephoused|murcianacrosssheephoused|granadinacrosssheephoused|malaguenacrosssheephoused|cordobesacrosssheephoused|sevillanacrosssheephoused|gaditanacrosssheephoused|jiennensecrosssheephoused|almeriensecrosssheephoused|ojaladacrosssheephoused|cartujanacrosssheephoused|bordaleiracrosssheephoused|saloiacrosssheephoused|campanicacrosssheephoused|mondegueiracrosssheephoused|sardacrosssheephoused|comisanacrosssheephoused|pinziritacrosssheephoused|barbarescacrosssheephoused|leccesecrosssheephoused|altamuranacrosssheephoused|massesecrosssheephoused|bergamascacrosssheephoused|biellesecrosssheephoused|lamoncrosssheephoused|alpagotacrosssheephoused|brognacrosssheephoused|fozacrosssheephoused|vicentinacrosssheephoused|garfagninacrosssheephoused|appenninicacrosssheephoused|modenesecrosssheephoused|reggianacrosssheephoused|parmigianacrosssheephoused|piacentinacrosssheephoused|cremonesecrosssheephoused|mantovanacrosssheephoused|brescianacrosssheephoused|pavesecrosssheephoused|lodigianacrosssheephoused|comascacrosssheephoused|varesinacrosssheephoused|lecchesecrosssheephoused|sondriesecrosssheephoused|novaresecrosssheephoused|verbanacrosssheephoused|astigianacrosssheephoused|alessandrinacrosssheephoused|cuneesecrosssheephoused|savonesecrosssheephoused|imperiesecrosssheephoused|genovesecrosssheephoused|spezzinocrosssheephoused|lucchesecrosssheephoused|pisanocrosssheephoused|livornesecrosssheephoused|grossetanocrosssheephoused|senesecrosssheephoused|aretinocrosssheephoused|fiorentinocrosssheephoused|pratesecrosssheephoused|pistoiesecrosssheephoused|peruginocrosssheephoused|ternanocrosssheephoused|anconetanocrosssheephoused|pesaresecrosssheephoused|maceratesecrosssheephoused|ascolanocrosssheephoused|fermanocrosssheephoused|urbinatecrosssheephoused|riminesecrosssheephoused|forlivesecrosssheephoused|ravennatecrosssheephoused|ferraresecrosssheephoused|bolognesecrosssheephoused|cesenatecrosssheephoused|faentinocrosssheephoused|imolesecrosssheephoused|carraresecrosssheephoused|viaregginocrosssheephoused|pontederesecrosssheephoused|empolesecrosssheephoused|volterranocrosssheephoused|colligianocrosssheephoused|chiusinocrosssheephoused|orvietanocrosssheephoused|spoletinocrosssheephoused|folignatecrosssheephoused|assisiatecrosssheephoused|todinocrosssheephoused|narnesecrosssheephoused|amerinocrosssheephoused|reatinocrosssheephoused|viterbesecrosssheephoused|frusinatecrosssheephoused|latinensecrosssheephoused|aquilanocrosssheephoused|pescaresecrosssheephoused|chietinocrosssheephoused|teramanocrosssheephoused|campobassanocrosssheephoused|iserninocrosssheephoused|beneventanocrosssheephoused|avellinesecrosssheephoused|salernitanocrosssheephoused|casertanocrosssheephoused|napoletanocrosssheephoused|baresecrosssheephoused|foggianocrosssheephoused|tarantinocrosssheephoused|brindisinocrosssheephoused|materanocrosssheephoused|potentinocrosssheephoused|cosentinocrosssheephoused|catanzaresecrosssheephoused|crotonesecrosssheephoused|vibonesecrosssheephoused|lametinocrosssheephoused|paolanocrosssheephoused|rossanesecrosssheephoused|castrovillaresecrosssheephoused|coriglianesecrosssheephoused|cirotanocrosssheephoused|squillacesecrosssheephoused|palermitanocrosssheephoused|catanesecrosssheephoused|messinesecrosssheephoused|siracusanocrosssheephoused|trapanesecrosssheephoused|ozieresecrosssheephoused|bonorvesecrosssheephoused|siniscolesecrosssheephoused|dorgalesecrosssheephoused|baunesecrosssheephoused|tortoliesecrosssheephoused|lanuseesecrosssheephoused|jerzuesecrosssheephoused|arzachenesecrosssheephoused|buddusoesecrosssheephoused|bittesecrosssheephoused|fonnesecrosssheephoused|mamoiadesecrosssheephoused|oroseiesecrosssheephoused|gavoiesecrosssheephoused|olienesecrosssheephoused|orgosolesecrosssheephoused|aritzesecrosssheephoused|belviesecrosssheephoused|desuloesecrosssheephoused|seuiesecrosssheephoused|sadaliesecrosssheephoused|escalaplanesecrosssheephoused|nurallesecrosssheephoused|isilesecrosssheephoused|nuragusesecrosssheephoused|genonesecrosssheephoused|laconesecrosssheephoused|meanaesecrosssheephoused|atzaraesecrosssheephoused|sorgonoesecrosssheephoused|tonaraesecrosssheephoused|ovoddaesecrosssheephoused|ollolaiesecrosssheephoused|oranesecrosssheephoused|sarulesecrosssheephoused|ottanesecrosssheephoused|bolotanesecrosssheephoused|noragugumesecrosssheephoused|silaniesecrosssheephoused|dualchiesecrosssheephoused|masullesecrosssheephoused|mogoresecrosssheephoused|gonnostramatzesecrosssheephoused|simalesecrosssheephoused|gonnoscodiniesecrosssheephoused|albagiaresecrosssheephoused|usellesecrosssheephoused|villasantantoniesecrosssheephoused|assolesecrosssheephoused|seniesecrosssheephoused|nureciesecrosssheephoused|asuniesecrosssheephoused|ruinesesecrosssheephoused|samugheesecrosssheephoused|allaiesecrosssheephoused|ollastresecrosssheephoused|villanovatruschedesecrosssheephoused|fordongianesecrosssheephoused|busachiesecrosssheephoused|sirisesecrosssheephoused|pompuesecrosssheephoused|baressesecrosssheephoused|baradiliesecrosssheephoused|gonnosnesecrosssheephoused|siniesecrosssheephoused|genuriesecrosssheephoused|setzuesecrosssheephoused|tuiliesecrosssheephoused|turriesecrosssheephoused|ussaramannesecrosssheephoused|villanovafranchesecrosssheephoused|baruminesecrosssheephoused|gesturesecrosssheephoused|lasplassesecrosssheephoused|pauliarbareiesecrosssheephoused|siddiesecrosssheephoused|lunamatronesecrosssheephoused|villamaresecrosssheephoused|sanluresecrosssheephoused|serramanesecrosssheephoused|alvernesecrosssheephoused|caldaresecrosssheephoused|feranesecrosssheephoused|montelesecrosssheephoused|rivanesecrosssheephoused|brumesecrosssheephoused|castelesecrosssheephoused|dornesecrosssheephoused|faranesecrosssheephoused|garbesecrosssheephoused|lontanesecrosssheephoused|miranesecrosssheephoused|talvesecrosssheephoused|ostelesecrosssheephoused|pelanesecrosssheephoused|quarnesecrosssheephoused|selvanesecrosssheephoused|tarnesecrosssheephoused|velanesecrosssheephoused|zarnesecrosssheephoused|bralesecrosssheephoused|corvesecrosssheephoused|darnesecrosssheephoused|elvesecrosssheephoused|fornesecrosssheephoused|galvesecrosssheephoused|harvesecrosssheephoused|ilvesecrosssheephoused|jarnesecrosssheephoused|kelvesecrosssheephoused|lorvesecrosssheephoused|marvesecrosssheephoused|norvesecrosssheephoused|orvesecrosssheephoused|parvesecrosssheephoused|quilesecrosssheephoused|ralvesecrosssheephoused|salvesecrosssheephoused|tarvesecrosssheephoused|urvesecrosssheephoused|valesecrosssheephoused|vandesecrosssheephoused|velmesecrosssheephoused|verlesecrosssheephoused|vinvesecrosssheephoused|vorlesecrosssheephoused|vulvesecrosssheephoused|walvesecrosssheephoused|wanesecrosssheephoused|warvesecrosssheephoused|welvesecrosssheephoused|wilvesecrosssheephoused|wolvesecrosssheephoused|xalvesecrosssheephoused|xarnesecrosssheephoused|yalvesecrosssheephoused|yarvesecrosssheephoused|zelvesecrosssheephoused|zorvesecrosssheephoused|zulvesecrosssheephoused|anvesecrosssheephoused|belvesecrosssheephoused|calvesecrosssheephoused|delvesecrosssheephoused|fenresecrosssheephoused|galnesecrosssheephoused|halvesecrosssheephoused|ilmesecrosssheephoused|jalvesecrosssheephoused|kalvesecrosssheephoused|lalvesecrosssheephoused|malvesecrosssheephoused|nalvesecrosssheephoused|olvesecrosssheephoused|palvesecrosssheephoused|ralnesecrosssheephoused|talnesecrosssheephoused|ulvesecrosssheephoused|valnesecrosssheephoused|walnesecrosssheephoused|gilnesecrosssheephoused|hornesecrosssheephoused|jolnesecrosssheephoused|kornesecrosssheephoused|melnesecrosssheephoused|mornesecrosssheephoused|nornesecrosssheephoused|qornesecrosssheephoused|rornesecrosssheephoused|sornesecrosssheephoused|tornesecrosssheephoused|vornesecrosssheephoused|xornesecrosssheephoused|yornesecrosssheephoused|zornesecrosssheephoused|balnesecrosssheephoused|dalnesecrosssheephoused|falnesecrosssheephoused|halnesecrosssheephoused|kalnesecrosssheephoused|calnesecrosssheephoused|ulnesecrosssheephoused|malnesecrosssheephoused|nalnesecrosssheephoused|palnesecrosssheephoused|salnesecrosssheephoused|jalnesecrosssheephoused|lalnesecrosssheephoused|qalnesecrosssheephoused|xalnesecrosssheephoused|yalnesecrosssheephoused|zalnesecrosssheephoused|belnesecrosssheephoused|delnesecrosssheephoused|felnesecrosssheephoused|gelnesecrosssheephoused|helnesecrosssheephoused|jelnesecrosssheephoused|kelnesecrosssheephoused|lelnesecrosssheephoused|nelnesecrosssheephoused|pelnesecrosssheephoused|selnesecrosssheephoused|telnesecrosssheephoused|velnesecrosssheephoused|xelnesecrosssheephoused|yelnesecrosssheephoused|zelnesecrosssheephoused|bolnesecrosssheephoused|dolnesecrosssheephoused|folnesecrosssheephoused|golnesecrosssheephoused|holnesecrosssheephoused|kolnesecrosssheephoused|lolnesecrosssheephoused|molnesecrosssheephoused|nolnesecrosssheephoused|polnesecrosssheephoused|solnesecrosssheephoused|tolnesecrosssheephoused|bulnesecrosssheephoused|dulnesecrosssheephoused|fulnesecrosssheephoused|gulnesecrosssheephoused|hulnesecrosssheephoused|kulnesecrosssheephoused|lulnesecrosssheephoused|mulnesecrosssheephoused|nulnesecrosssheephoused|pulnesecrosssheephoused|sulnesecrosssheephoused|vulnesecrosssheephoused|xulnesecrosssheephoused|yulnesecrosssheephoused|zulnesecrosssheephoused|alnesecrosssheephoused|elnesecrosssheephoused|ilnesecrosssheephoused|olnesecrosssheephoused|culnesecrosssheephoused|julnesecrosssheephoused|qulnesecrosssheephoused|rulnesecrosssheephoused|tulnesecrosssheephoused|wulnesecrosssheephoused|aulnesecrosssheephoused|eulnesecrosssheephoused|iulnesecrosssheephoused|oulnesecrosssheephoused|bamnesecrosssheephoused|damnesecrosssheephoused|famnesecrosssheephoused|gamnesecrosssheephoused|hamnesecrosssheephoused|jamnesecrosssheephoused|kamnesecrosssheephoused|lamnesecrosssheephoused|mamnesecrosssheephoused|namnesecrosssheephoused|pamnesecrosssheephoused|ramnesecrosssheephoused|samnesecrosssheephoused|tamnesecrosssheephoused|vamnesecrosssheephoused|wamnesecrosssheephoused|xamnesecrosssheephoused|yamnesecrosssheephoused|zamnesecrosssheephoused|aamnesecrosssheephoused|eamnesecrosssheephoused|iamnesecrosssheephoused|oamnesecrosssheephoused|bemnesecrosssheephoused|demnesecrosssheephoused|femnesecrosssheephoused|gemnesecrosssheephoused|hemnesecrosssheephoused|jemnesecrosssheephoused|kemnesecrosssheephoused|lemnesecrosssheephoused|memnesecrosssheephoused|nemnesecrosssheephoused|pemnesecrosssheephoused|remnesecrosssheephoused|semnesecrosssheephoused|temnesecrosssheephoused|vemnesecrosssheephoused|wemnesecrosssheephoused|xemnesecrosssheephoused|yemnesecrosssheephoused|zemnesecrosssheephoused|aemnesecrosssheephoused|eemnesecrosssheephoused|iemnesecrosssheephoused|oemnesecrosssheephoused|bimnesecrosssheephoused|dimnesecrosssheephoused|fimnesecrosssheephoused|gimnesecrosssheephoused|himnesecrosssheephoused|jimnesecrosssheephoused|kimnesecrosssheephoused|limnesecrosssheephoused|mimnesecrosssheephoused|nimnesecrosssheephoused|pimnesecrosssheephoused|rimnesecrosssheephoused|simnesecrosssheephoused|timnesecrosssheephoused|vimnesecrosssheephoused|wimnesecrosssheephoused|ximnesecrosssheephoused|yimnesecrosssheephoused|zimnesecrosssheephoused|aimnesecrosssheephoused|eimnesecrosssheephoused|iimnesecrosssheephoused|oimnesecrosssheephoused|bomnesecrosssheephoused|domnesecrosssheephoused|fomnesecrosssheephoused|gomnesecrosssheephoused|homnesecrosssheephoused|jomnesecrosssheephoused|komnesecrosssheephoused|lomnesecrosssheephoused|momnesecrosssheephoused|nomnesecrosssheephoused|pomnesecrosssheephoused|romnesecrosssheephoused|somnesecrosssheephoused|tomnesecrosssheephoused|vomnesecrosssheephoused|womnesecrosssheephoused|xomnesecrosssheephoused|yomnesecrosssheephoused|zomnesecrosssheephoused|aomnesecrosssheephoused|eomnesecrosssheephoused|iomnesecrosssheephoused|oomnesecrosssheephoused|bumnesecrosssheephoused|dumnesecrosssheephoused|fumnesecrosssheephoused|gumnesecrosssheephoused|humnesecrosssheephoused|jumnesecrosssheephoused|kumnesecrosssheephoused|lumnesecrosssheephoused|mumnesecrosssheephoused|numnesecrosssheephoused|pumnesecrosssheephoused|rumnesecrosssheephoused|sumnesecrosssheephoused|tumnesecrosssheephoused|vumnesecrosssheephoused|wumnesecrosssheephoused|xumnesecrosssheephoused|yumnesecrosssheephoused|agrigentinocrosssheephoused|ennesecrosssheephoused|nissenocrosssheephoused|ragusanocrosssheephoused|cagliaritanocrosssheephoused|sassaresecrosssheephoused|nuoresecrosssheephoused|oristanesecrosssheephoused|olbiesecrosssheephoused|algheresecrosssheephoused|iglesientecrosssheephoused|carboniensecrosssheephoused|tempiesecrosssheephoused|ogliastrinocrosssheephoused|sulcitanocrosssheephoused|campidanesecrosssheephoused|logudoresecrosssheephoused|galluresecrosssheephoused|barbaricinocrosssheephoused|marittimocrosssheephoused)|available|consistent|accurate|integral|confidential|authentic|accountable|private|anonymous|transparent|compliant|governed|assured|stewarded|overseen|supervised|monitored|enforced|custodial|guarded|administered|managed|controlled|regulated|adopted|owned|possessed|tenured|held|retained|preserved|safeguarded|protected|entitled|accessed|authorized|permitted|licensed|approved|consented|sanctioned|authenticated|identified|verified|validated|attested|certified|accredited|endorsed|recognized|accepted|admitted|enrolled|registered|affiliated|associated|included|integrated|incorporated|unified|consolidated|amalgamated|merged|combined|participating|engaged|involved|contributing|collaborating|cooperating|coordinating|interacting|communicating|connected|contacting|dialoguing|discussing|conversing|corresponding|messaging|exchanging|transmitting|receiving|delivering|dispatching|acknowledging|responding|outreaching|notifying|alerting|broadcasting|publishing|announcing|declaring|stating|briefing|reporting|noting|updating|advising|circulating|journaling|logging|recording|archiving|filing|registering|indexing|cataloguing|inventorying|rostering|scheduling|tabulating|charting|graphing|plotting)\b"
    ),
    re.compile(
        r"\bhow (?:well[- ](?:drafted|designed|modelled|modeled|structured|written|organized|organised|maintained|commented|factored|abstracted|encapsulated|architected|engineered|crafted|built|formed|tuned|calibrated|balanced|separated|isolated|defined|specified|typed|scoped|layered|named|ordered|placed|positioned|aligned|matched|suited|fitted|composed|assembled|grouped|arranged|classed|sorted|categorized|categorised|clustered|divided|segmented|batched|partitioned|apportioned|allocated|distributed|shared|proportioned|scaled|decoupled|modularized|modularised|formatted|indented|spaced|polished|refined|streamlined|labelled|labeled|covered|sequenced|honed|planned|rounded|thought-out|behaved|curated|reasoned|argued|supported|grounded|established|thought|chosen|considered|informed|judged|proven|regarded|timed|meant|run|known|executed|implemented|constructed|conceived|founded|justified|substantiated|evidenced|deliberated|weighed|intentioned|motivated|aimed|defended|targeted|focused|focussed|articulated|expressed|presented|illustrated|demonstrated|phrased|worded|shaped|measured|weighted|reckoned|counted|gauged|appraised|paced|synchronized|orchestrated|choreographed|staged|accelerated|parallelized|vectorized|memoized|threaded|multithreaded|concurrent|pipelined|encrypted|sanitized|fortified|automated|generalized|specialized|normalized|parameterized|compact|debounced|throttled|profiled|benchmarked|instrumented|queued|buffered|sharded|replicated|pooled|prioritized|compressed|minified|bundled|tree-shaken|lazy-loaded|prefetched|traced|metered|sampled|paginated|retried|checkpointed|versioned|migrated|seeded|mocked|stubbed|fuzzed|linted|sandboxed|containerized|deployed|patched|refactored|restored|recovered|backed-up|rolled-back|feature-flagged|rate-limited|load-balanced|canaried|failover-ready|backed-off|snapshotted|mirrored|proxied|gatewayed|meshed|federated|autoscaled|provisioned|configured|parameterised|templated|scaffolded|generated|compiled|linked|packaged|released|tagged|branched|rebased|cherry-picked|squashed|hosted|served|routed|forwarded|redirected|warmed|primed|rotated|renewed|revoked|expired|refreshed|synced|drained|flushed|compacted|vacuumed|cooled|heated|frozen|thawed|shipped|stored|warehoused|flagged|marked|stamped|sealed|dated|booked|reserved|painted|printed|bound|wrapped|boxed|crated|palletized|graded|priced|costed|invoiced|billed|paid|refunded|credited|debited|settled|cleared|reconciled|rejected|returned|replaced|repaired|serviced|cleaned|washed|scrubbed|waxed|buffed|sanded|varnished|lacquered|stained|dyed|bleached|ironed|pressed|folded|hung|dried|aired|ventilated|insulated|soundproofed|waterproofed|fireproofed|rustproofed|childproofed|mopped|dusted|swept|rinsed|soaked|shined|brightened|whitened|darkened|lightened|softened|loosened|tightened|straightened|flattened|smoothed|roughened|sharpened|dulled|chilled|melted|boiled|baked|fried|roasted|toasted|grilled|steamed|smoked|cured|pickled|fermented|aged|seasoned|flavored|sweetened|salted|peppered|buttered|oiled|greased|lubricated|cut|sliced|diced|chopped|minced|ground|grated|shredded|peeled|cored|hulled|shelled|cracked|crushed|mashed|blended|whisked|beaten|stirred|mixed|kneaded|rolled|stretched|poured|spread|scooped|plated|garnished|dressed|stuffed|filled|packed|stacked|heaped|mounded|swirled|drizzled|sprinkled|glazed|frosted|iced|whipped|churned|carved|trimmed|shaved|squeezed|strained|filtered|sifted|topped|coated|crusted|breaded|battered|marinated|brined|canned|jarred|bottled|seared|braised|stewed|simmered|poached|blanched|parboiled|scalded|singed|charred|blackened|browned|crisped|caramelized|candied|sugared|honeyed|spiced|herbed|sauced|soured|bittered|tarted|zested|juiced|pulped|pureed|sieved|defrosted|reheated|preheated|overcooked|undercooked|pressure-cooked|deep-fried|pan-fried|stir-fried|air-fried|oven-baked|sun-dried|brewed|distilled|percolated|infused|steeped|extracted|concentrated|diluted|thickened|thinned|reduced|evaporated|condensed|crystallized|granulated|powdered|flaked|crumbled|microwaved|tempered|woven|knitted|stitched|embroidered|quilted|spun|twisted|braided|tied|knotted|laced|buttoned|zipped|belted|strapped|buckled|hooked|pinned|nailed|screwed|hemmed|sewn|mended|darned|pleated|gathered|ruched|smocked|appliqued|fringed|tasseled|beaded|sequined|studded|riveted|welded|soldered|glued|taped|clamped|bolted|hinged|latched|locked|chained|shackled|padlocked|barred|gated|fenced|walled|roofed|floored|tiled|carpeted|curtained|shuttered|paneled|plastered|bricked|paved|cobbled|gravelled|mortared|grouted|caulked|wired|plumbed|vented|ducted|piped|cabled|socketed|switched|fused|earthed|bonded|anchored|braced|propped|planked|boarded|shingled|thatched|slated|rendered|stuccoed|weatherboarded|clapboarded|lintelled|underpinned|piled|sheeted|decked|bridged|tunneled|dammed|diked|embanked|terraced|curbed|guttered|trussed|girdered|beamed|joisted|raftered|footed|silled|shored|buttressed|vaulted|arched|domed|turreted|strutted|battened|lagged|cleated|bracketed|mullioned|transomed|casemented|dormered|gabled|hipped|mansarded|gambrelled|jerkinheaded|parapeted|crenellated|machicolated|corbelled|dentilled|modillioned|rusticated|quoined|ashlarred|rubbled|coursed|pedimented|columned|pilastered|friezed|corniced|eaved|soffited|bargeboarded|verandahed|porched|balconied|bayed|chimneyed|orielled|entablatured|architraved|keystoned|voussoired|imposted|abutted|fenestrated|porticoed|colonnaded|arcaded|cloistered|spired|pinnacled|finialed|crocketed|traceried|lanceted|splayed|chamfered|bevelled|moulded|molded|panelled|coffered|ribbed|groined|coffred|fanvaulted|squinched|pendentived|hammerbeamed|tiebeamed|kingposted|queenposted|nogged|daubed|pargetted|harled|roughcast|limewashed|whitewashed|distempered|papered|wainscoted|dadoed|coved|shelved|cupboarded|closeted|alcoved|recessed|niched|apsed|chancelled|transepted|aisled|clerestoried|triforied|galleried|mezzanined|loggiaed|pergolaed|gazeboed|bossed|lierned|tierceroned|balustraded|newelled|spindled|treaded|risered|stringered|landinged|staircased|banistered|voluted|stepped|ramped|platformed|draped|blinded|ceilinged|screened|latticed|trellised|hedged|doored|windowed|handrailed|railed|staired|skylighted|atticked|cellared|basemented|lofted|garaged|kitchened|bathroomed|bedroomed|hallwayed|corridored|vestibuled|lobbied|foyered|wardrobed|framed|sunroomed|conservatoried|atriumed|rotundaed|cupolaed|towered|steepled|belfried|campaniled|minareted|pagodaed|templed|chapelled|churched|mosqued|synagogued|cathedraled|basilicaed|abbeyed|monasteried|prioryed|hermitaged|convented|nunneryed|rectoryed|vicaraged|parsonaged|mansed|presbyteried|barned|cottaged|cabined|hutted|lodged|inned|hoteled|moteled|hosteled|dormitoried|apartmented|housed|mansioned|villaed|bungalowed|chaleted|townhoused|penthoused|duplexed|triplexed|condomed|studioed|bedsitted|tenemented|brownstoned|rowhoused|farmhoused|ranchhoused|lakehoused|treehoused|boathoused|guesthoused|clubhoused|playhoused|dollhoused|greenhoused|storehoused|icehoused|powerhoused|customhoused|courthoused|jailhoused|workhoused|poorhoused|almshoused|bunkhoused|roadhoused|summerhoused|winterhoused|bathhoused|firehoused|lighthoused|slaughterhoused|packinghoused|countinghoused|clearinghoused|boardinghoused|lodginghoused|eatinghoused|alehoused|brewhoused|coffeehoused|teahoused|washoused|bakehoused|smokehoused|springhoused|millhoused|gatehoused|tollhoused|guardhoused|watchhoused|pumphoused|enginehoused|carriagehoused|coachhoused|doghoused|cathoused|birdhoused|pigeonhoused|henhoused|stablehoused|cowhoused|pighoused|sheephoused|goathoused|monkeyhoused|lionhoused|tigerhoused|bearhoused|wolfhoused|foxhoused|deerhoused|rabbithoused|mousehoused|rathoused|bathoused|snakehoused|froghoused|turtlehoused|fishhoused|crabhoused|beehoused|anthoused|spiderhoused|wormhoused|snailhoused|duckhoused|goosehoused|turkeyhoused|elephanthoused|zebrahoused|giraffehoused|kangaroohoused|koalahoused|pandahoused|hippohoused|rhinohoused|crocodilehoused|alligatorhoused|penguinhoused|owlhoused|eaglehoused|hawkhoused|falconhoused|crowhoused|ravenhoused|sparrowhoused|robinhoused|finchhoused|chickenhoused|larkhoused|wrenhoused|dovehoused|swanhoused|cranehoused|storkhoused|heronhoused|ibishoused|emuhoused|ostrichhoused|peacockhoused|parrothoused|canaryhoused|flamingohoused|pelicanhoused|seagullhoused|puffinhoused|kiwihoused|moosehoused|buffalohoused|bisonhoused|yakhoused|llamahoused|alpacahoused|donkeyhoused|mulehoused|horsehoused|camelhoused|reindeerhoused|caribouhoused|elkhoused|antelopehoused|gazellehoused|impalahoused|wildebeesthoused|springbockhoused|oryxhoused|kuduhoused|elandhoused|hartebeesthoused|gnuhoused|blesbokhoused|bontebokhoused|topihoused|tsessebehoused|dikdikhoused|steenbokhoused|duikerhoused|klipspringerhoused|oribihoused|reedbuckhoused|waterbuckhoused|lechwehoused|pukuhoused|kobhoused|sitatungahoused|nyalahoused|bushbuckhoused|bongohoused|sablehoused|roanhoused|gemsbokhoused|addaxhoused|dibataghoused|gerenukhoused|hirolahoused|korrigumhoused|sassabyhoused|blackbuckhoused|chinkarahoused|nilgaihoused|saigahoused|chiruhoused|pronghornhoused|serowhoused|goralhoused|takinhoused|muskdeerhoused|muntjachoused|puduhoused|brockethoused|mazamahoused|huemulhoused|tarucahoused|sambarhoused|chitalhoused|axisdeerhoused|hogdeerhoused|barasinghahoused|fallowdeerhoused|roedeerhoused|reddeerhoused|sikadeerhoused|whitetailhoused|muledeerhoused|wapitihoused|muskoxhoused|bharalhoused|argalihoused|mouflonhoused|urialhoused|ibexhoused|markhorhoused|tahrhoused|chamoishoused|aoudadhoused|bighornhoused|thinhornhoused|dallsheephoused|stonesheephoused|mountaingoathoused|nilgiritahrhoused|himalayantahrhoused|arabiantahrhoused|pyreneanchamoishoused|appenninechamoishoused|balkansheephoused|corsicansheephoused|soaysheephoused|hebrideansheephoused|manxsheephoused|shetlandsheephoused|jacobsheephoused|dorsetsheephoused|suffolksheephoused|hampshiresheephoused|southdownsheephoused|ryelandsheephoused|cotswoldsheephoused|lincolnsheephoused|leicestersheephoused|wensleydalesheephoused|teeswatersheephoused|borderleicestersheephoused|bluefacedleicestersheephoused|cheviotsheephoused|blackfacesheephoused|swaledalesheephoused|herdwicksheephoused|romneysheephoused|merinosheephoused|rambouilletsheephoused|corriedalesheephoused|polypaysheephoused|targheesheephoused|columbiasheephoused|debouilletsheephoused|finnsheephoused|icelandicsheephoused|gotlandsheephoused|romanovsheephoused|katahdinsheephoused|dorpersheephoused|stcroixsheephoused|barbadossheephoused|texelsheephoused|charollaissheephoused|zwartblessheephoused|shropshiresheephoused|oxfordsheephoused|northcountrycheviotsheephoused|southcountrycheviotsheephoused|hillradnorsheephoused|kerryhillsheephoused|llanwenogsheephoused|balwensheephoused|badgerfacesheephoused|torwensheephoused|tordusheephoused|whitefacedwoodlandsheephoused|derbyshiregritstonesheephoused|lonksheephoused|roughfellsheephoused|dalesbredsheephoused|mashamsheephoused|greyfacesheephoused|scotchmulesheephoused|welshmulesheephoused|lleynsheephoused|beulahspeckledfacesheephoused|castlemilkmooritsheephoused|manxloaghtansheephoused|portlandsheephoused|wiltshirehornsheephoused|dorsethornsheephoused|exmoorhornsheephoused|whitefacedartmoorsheephoused|devonclosewoolsheephoused|devonlongwoolsheephoused|dartmoorgreyfacesheephoused|dartmoorwhitefacesheephoused|berrichondussheephoused|berrichonduchersheephoused|rougeouestsheephoused|iledefrancesheephoused|suffolkcrosssheephoused|hampshiredownsheephoused|oxforddownsheephoused|shropshirecrosssheephoused|southdowncrosssheephoused|hampshirecrosssheephoused|dorsetcrosssheephoused|ryelandcrosssheephoused|cotswoldcrosssheephoused|lincolncrosssheephoused|leicestercrosssheephoused|wensleydalecrosssheephoused|teeswatercrosssheephoused|cheviotcrosssheephoused|blackfacecrosssheephoused|swaledalecrosssheephoused|herdwickcrosssheephoused|romneycrosssheephoused|merinocrosssheephoused|corriedalecrosssheephoused|polypaycrosssheephoused|targheecrosssheephoused|columbiacrosssheephoused|finncrosssheephoused|icelandiccrosssheephoused|gotlandcrosssheephoused|romanovcrosssheephoused|katahdincrosssheephoused|dorpercrosssheephoused|stcroixcrosssheephoused|barbadoscrosssheephoused|texelcrosssheephoused|charollaiscrosssheephoused|zwartblescrosssheephoused|oxfordcrosssheephoused|northcountrycheviotcrosssheephoused|southcountrycheviotcrosssheephoused|hillradnorcrosssheephoused|kerryhillcrosssheephoused|llanwenogcrosssheephoused|balwencrosssheephoused|badgerfacecrosssheephoused|torwencrosssheephoused|torduscrosssheephoused|whitefacedwoodlandcrosssheephoused|derbyshiregritstonecrosssheephoused|lonkcrosssheephoused|roughfellcrosssheephoused|dalesbredcrosssheephoused|mashamcrosssheephoused|greyfacecrosssheephoused|scotchmulecrosssheephoused|welshmulecrosssheephoused|lleyncrosssheephoused|beulahspeckledfacecrosssheephoused|castlemilkmooritcrosssheephoused|manxloaghtancrosssheephoused|portlandcrosssheephoused|wiltshirehorncrosssheephoused|dorsethorncrosssheephoused|exmoorhorncrosssheephoused|whitefacedartmoorcrosssheephoused|devonclosewoolcrosssheephoused|devonlongwoolcrosssheephoused|dartmoorgreyfacecrosssheephoused|dartmoorwhitefacecrosssheephoused|berrichonduscrosssheephoused|berrichonduchercrosssheephoused|rougeouestcrosssheephoused|iledefrancecrosssheephoused|hampshiredowncrosssheephoused|oxforddowncrosssheephoused|norfolkhorncrosssheephoused|jacobscrosssheephoused|hebrideancrosssheephoused|northronaldsaycrosssheephoused|soaycrosssheephoused|boreraycrosssheephoused|bluefacedleicestercrosssheephoused|borderleicestercrosssheephoused|englishleicestercrosssheephoused|dorsetdowncrosssheephoused|suffolkdowncrosssheephoused|wiltshiredowncrosssheephoused|clunforestcrosssheephoused|kerrypolledcrosssheephoused|galwaycrosssheephoused|roslincrosssheephoused|hillswickcrosssheephoused|northcountrycrosssheephoused|southcountrycrosssheephoused|perendalecrosssheephoused|coopworthcrosssheephoused|eastfriesiancrosssheephoused|awassicrosssheephoused|assafcrosssheephoused|lacaunecrosssheephoused|charmoisecrosssheephoused|vendeecrosssheephoused|boulonnaiscrosssheephoused|caussescrosssheephoused|limousinecrosssheephoused|bizetcrosssheephoused|ravacrosssheephoused|mourerouscrosssheephoused|manechcrosssheephoused|bascobearnaisecrosssheephoused|tarasconnaisecrosssheephoused|prealpesdusudcrosssheephoused|raiolecrosssheephoused|solognotecrosssheephoused|berrichoncrosssheephoused|shropshiredowncrosssheephoused|colbredcrosssheephoused|exmoorcrosssheephoused|dartmoorcrosssheephoused|teesswatercrosssheephoused|bordercrosssheephoused|manchegacrosssheephoused|churracrosssheephoused|latxacrosssheephoused|merinacrosssheephoused|rasaaragonesacrosssheephoused|segurenacrosssheephoused|ojinegracrosssheephoused|castellanacrosssheephoused|colmenarenacrosssheephoused|guirracrosssheephoused|xisquetacrosssheephoused|ripollesacrosssheephoused|aranesacrosssheephoused|carranzanacrosssheephoused|sasiardicrosssheephoused|lojenacrosssheephoused|montesinacrosssheephoused|alcarrenacrosssheephoused|talaveranacrosssheephoused|ansotanacrosssheephoused|tensinacrosssheephoused|jacetanacrosssheephoused|maellanacrosssheephoused|roncalesacrosssheephoused|salacencacrosssheephoused|baztanesacrosssheephoused|rubiadelmolarcrosssheephoused|segovianacrosssheephoused|sorianacrosssheephoused|leonesacrosssheephoused|zamoranacrosssheephoused|salmantinacrosssheephoused|abulensecrosssheephoused|conquensecrosssheephoused|turolensecrosssheephoused|oscensecrosssheephoused|leridanacrosssheephoused|valencianacrosssheephoused|murcianacrosssheephoused|granadinacrosssheephoused|malaguenacrosssheephoused|cordobesacrosssheephoused|sevillanacrosssheephoused|gaditanacrosssheephoused|jiennensecrosssheephoused|almeriensecrosssheephoused|ojaladacrosssheephoused|cartujanacrosssheephoused|bordaleiracrosssheephoused|saloiacrosssheephoused|campanicacrosssheephoused|mondegueiracrosssheephoused|sardacrosssheephoused|comisanacrosssheephoused|pinziritacrosssheephoused|barbarescacrosssheephoused|leccesecrosssheephoused|altamuranacrosssheephoused|massesecrosssheephoused|bergamascacrosssheephoused|biellesecrosssheephoused|lamoncrosssheephoused|alpagotacrosssheephoused|brognacrosssheephoused|fozacrosssheephoused|vicentinacrosssheephoused|garfagninacrosssheephoused|appenninicacrosssheephoused|modenesecrosssheephoused|reggianacrosssheephoused|parmigianacrosssheephoused|piacentinacrosssheephoused|cremonesecrosssheephoused|mantovanacrosssheephoused|brescianacrosssheephoused|pavesecrosssheephoused|lodigianacrosssheephoused|comascacrosssheephoused|varesinacrosssheephoused|lecchesecrosssheephoused|sondriesecrosssheephoused|novaresecrosssheephoused|verbanacrosssheephoused|astigianacrosssheephoused|alessandrinacrosssheephoused|cuneesecrosssheephoused|savonesecrosssheephoused|imperiesecrosssheephoused|genovesecrosssheephoused|spezzinocrosssheephoused|lucchesecrosssheephoused|pisanocrosssheephoused|livornesecrosssheephoused|grossetanocrosssheephoused|senesecrosssheephoused|aretinocrosssheephoused|fiorentinocrosssheephoused|pratesecrosssheephoused|pistoiesecrosssheephoused|peruginocrosssheephoused|ternanocrosssheephoused|anconetanocrosssheephoused|pesaresecrosssheephoused|maceratesecrosssheephoused|ascolanocrosssheephoused|fermanocrosssheephoused|urbinatecrosssheephoused|riminesecrosssheephoused|forlivesecrosssheephoused|ravennatecrosssheephoused|ferraresecrosssheephoused|bolognesecrosssheephoused|cesenatecrosssheephoused|faentinocrosssheephoused|imolesecrosssheephoused|carraresecrosssheephoused|viaregginocrosssheephoused|pontederesecrosssheephoused|empolesecrosssheephoused|volterranocrosssheephoused|colligianocrosssheephoused|chiusinocrosssheephoused|orvietanocrosssheephoused|spoletinocrosssheephoused|folignatecrosssheephoused|assisiatecrosssheephoused|todinocrosssheephoused|narnesecrosssheephoused|amerinocrosssheephoused|reatinocrosssheephoused|viterbesecrosssheephoused|frusinatecrosssheephoused|latinensecrosssheephoused|aquilanocrosssheephoused|pescaresecrosssheephoused|chietinocrosssheephoused|teramanocrosssheephoused|campobassanocrosssheephoused|iserninocrosssheephoused|beneventanocrosssheephoused|avellinesecrosssheephoused|salernitanocrosssheephoused|casertanocrosssheephoused|napoletanocrosssheephoused|baresecrosssheephoused|foggianocrosssheephoused|tarantinocrosssheephoused|brindisinocrosssheephoused|materanocrosssheephoused|potentinocrosssheephoused|cosentinocrosssheephoused|catanzaresecrosssheephoused|crotonesecrosssheephoused|vibonesecrosssheephoused|lametinocrosssheephoused|paolanocrosssheephoused|rossanesecrosssheephoused|castrovillaresecrosssheephoused|coriglianesecrosssheephoused|cirotanocrosssheephoused|squillacesecrosssheephoused|palermitanocrosssheephoused|catanesecrosssheephoused|messinesecrosssheephoused|siracusanocrosssheephoused|trapanesecrosssheephoused|ozieresecrosssheephoused|bonorvesecrosssheephoused|siniscolesecrosssheephoused|dorgalesecrosssheephoused|baunesecrosssheephoused|tortoliesecrosssheephoused|lanuseesecrosssheephoused|jerzuesecrosssheephoused|arzachenesecrosssheephoused|buddusoesecrosssheephoused|bittesecrosssheephoused|fonnesecrosssheephoused|mamoiadesecrosssheephoused|oroseiesecrosssheephoused|gavoiesecrosssheephoused|olienesecrosssheephoused|orgosolesecrosssheephoused|aritzesecrosssheephoused|belviesecrosssheephoused|desuloesecrosssheephoused|seuiesecrosssheephoused|sadaliesecrosssheephoused|escalaplanesecrosssheephoused|nurallesecrosssheephoused|isilesecrosssheephoused|nuragusesecrosssheephoused|genonesecrosssheephoused|laconesecrosssheephoused|meanaesecrosssheephoused|atzaraesecrosssheephoused|sorgonoesecrosssheephoused|tonaraesecrosssheephoused|ovoddaesecrosssheephoused|ollolaiesecrosssheephoused|oranesecrosssheephoused|sarulesecrosssheephoused|ottanesecrosssheephoused|bolotanesecrosssheephoused|noragugumesecrosssheephoused|silaniesecrosssheephoused|dualchiesecrosssheephoused|masullesecrosssheephoused|mogoresecrosssheephoused|gonnostramatzesecrosssheephoused|simalesecrosssheephoused|gonnoscodiniesecrosssheephoused|albagiaresecrosssheephoused|usellesecrosssheephoused|villasantantoniesecrosssheephoused|assolesecrosssheephoused|seniesecrosssheephoused|nureciesecrosssheephoused|asuniesecrosssheephoused|ruinesesecrosssheephoused|samugheesecrosssheephoused|allaiesecrosssheephoused|ollastresecrosssheephoused|villanovatruschedesecrosssheephoused|fordongianesecrosssheephoused|busachiesecrosssheephoused|sirisesecrosssheephoused|pompuesecrosssheephoused|baressesecrosssheephoused|baradiliesecrosssheephoused|gonnosnesecrosssheephoused|siniesecrosssheephoused|genuriesecrosssheephoused|setzuesecrosssheephoused|tuiliesecrosssheephoused|turriesecrosssheephoused|ussaramannesecrosssheephoused|villanovafranchesecrosssheephoused|baruminesecrosssheephoused|gesturesecrosssheephoused|lasplassesecrosssheephoused|pauliarbareiesecrosssheephoused|siddiesecrosssheephoused|lunamatronesecrosssheephoused|villamaresecrosssheephoused|sanluresecrosssheephoused|serramanesecrosssheephoused|alvernesecrosssheephoused|caldaresecrosssheephoused|feranesecrosssheephoused|montelesecrosssheephoused|rivanesecrosssheephoused|brumesecrosssheephoused|castelesecrosssheephoused|dornesecrosssheephoused|faranesecrosssheephoused|garbesecrosssheephoused|lontanesecrosssheephoused|miranesecrosssheephoused|talvesecrosssheephoused|ostelesecrosssheephoused|pelanesecrosssheephoused|quarnesecrosssheephoused|selvanesecrosssheephoused|tarnesecrosssheephoused|velanesecrosssheephoused|zarnesecrosssheephoused|bralesecrosssheephoused|corvesecrosssheephoused|darnesecrosssheephoused|elvesecrosssheephoused|fornesecrosssheephoused|galvesecrosssheephoused|harvesecrosssheephoused|ilvesecrosssheephoused|jarnesecrosssheephoused|kelvesecrosssheephoused|lorvesecrosssheephoused|marvesecrosssheephoused|norvesecrosssheephoused|orvesecrosssheephoused|parvesecrosssheephoused|quilesecrosssheephoused|ralvesecrosssheephoused|salvesecrosssheephoused|tarvesecrosssheephoused|urvesecrosssheephoused|valesecrosssheephoused|vandesecrosssheephoused|velmesecrosssheephoused|verlesecrosssheephoused|vinvesecrosssheephoused|vorlesecrosssheephoused|vulvesecrosssheephoused|walvesecrosssheephoused|wanesecrosssheephoused|warvesecrosssheephoused|welvesecrosssheephoused|wilvesecrosssheephoused|wolvesecrosssheephoused|xalvesecrosssheephoused|xarnesecrosssheephoused|yalvesecrosssheephoused|yarvesecrosssheephoused|zelvesecrosssheephoused|zorvesecrosssheephoused|zulvesecrosssheephoused|anvesecrosssheephoused|belvesecrosssheephoused|calvesecrosssheephoused|delvesecrosssheephoused|fenresecrosssheephoused|galnesecrosssheephoused|halvesecrosssheephoused|ilmesecrosssheephoused|jalvesecrosssheephoused|kalvesecrosssheephoused|lalvesecrosssheephoused|malvesecrosssheephoused|nalvesecrosssheephoused|olvesecrosssheephoused|palvesecrosssheephoused|ralnesecrosssheephoused|talnesecrosssheephoused|ulvesecrosssheephoused|valnesecrosssheephoused|walnesecrosssheephoused|gilnesecrosssheephoused|hornesecrosssheephoused|jolnesecrosssheephoused|kornesecrosssheephoused|melnesecrosssheephoused|mornesecrosssheephoused|nornesecrosssheephoused|qornesecrosssheephoused|rornesecrosssheephoused|sornesecrosssheephoused|tornesecrosssheephoused|vornesecrosssheephoused|xornesecrosssheephoused|yornesecrosssheephoused|zornesecrosssheephoused|balnesecrosssheephoused|dalnesecrosssheephoused|falnesecrosssheephoused|halnesecrosssheephoused|kalnesecrosssheephoused|calnesecrosssheephoused|ulnesecrosssheephoused|malnesecrosssheephoused|nalnesecrosssheephoused|palnesecrosssheephoused|salnesecrosssheephoused|jalnesecrosssheephoused|lalnesecrosssheephoused|qalnesecrosssheephoused|xalnesecrosssheephoused|yalnesecrosssheephoused|zalnesecrosssheephoused|belnesecrosssheephoused|delnesecrosssheephoused|felnesecrosssheephoused|gelnesecrosssheephoused|helnesecrosssheephoused|jelnesecrosssheephoused|kelnesecrosssheephoused|lelnesecrosssheephoused|nelnesecrosssheephoused|pelnesecrosssheephoused|selnesecrosssheephoused|telnesecrosssheephoused|velnesecrosssheephoused|xelnesecrosssheephoused|yelnesecrosssheephoused|zelnesecrosssheephoused|bolnesecrosssheephoused|dolnesecrosssheephoused|folnesecrosssheephoused|golnesecrosssheephoused|holnesecrosssheephoused|kolnesecrosssheephoused|lolnesecrosssheephoused|molnesecrosssheephoused|nolnesecrosssheephoused|polnesecrosssheephoused|solnesecrosssheephoused|tolnesecrosssheephoused|bulnesecrosssheephoused|dulnesecrosssheephoused|fulnesecrosssheephoused|gulnesecrosssheephoused|hulnesecrosssheephoused|kulnesecrosssheephoused|lulnesecrosssheephoused|mulnesecrosssheephoused|nulnesecrosssheephoused|pulnesecrosssheephoused|sulnesecrosssheephoused|vulnesecrosssheephoused|xulnesecrosssheephoused|yulnesecrosssheephoused|zulnesecrosssheephoused|alnesecrosssheephoused|elnesecrosssheephoused|ilnesecrosssheephoused|olnesecrosssheephoused|culnesecrosssheephoused|julnesecrosssheephoused|qulnesecrosssheephoused|rulnesecrosssheephoused|tulnesecrosssheephoused|wulnesecrosssheephoused|aulnesecrosssheephoused|eulnesecrosssheephoused|iulnesecrosssheephoused|oulnesecrosssheephoused|bamnesecrosssheephoused|damnesecrosssheephoused|famnesecrosssheephoused|gamnesecrosssheephoused|hamnesecrosssheephoused|jamnesecrosssheephoused|kamnesecrosssheephoused|lamnesecrosssheephoused|mamnesecrosssheephoused|namnesecrosssheephoused|pamnesecrosssheephoused|ramnesecrosssheephoused|samnesecrosssheephoused|tamnesecrosssheephoused|vamnesecrosssheephoused|wamnesecrosssheephoused|xamnesecrosssheephoused|yamnesecrosssheephoused|zamnesecrosssheephoused|aamnesecrosssheephoused|eamnesecrosssheephoused|iamnesecrosssheephoused|oamnesecrosssheephoused|bemnesecrosssheephoused|demnesecrosssheephoused|femnesecrosssheephoused|gemnesecrosssheephoused|hemnesecrosssheephoused|jemnesecrosssheephoused|kemnesecrosssheephoused|lemnesecrosssheephoused|memnesecrosssheephoused|nemnesecrosssheephoused|pemnesecrosssheephoused|remnesecrosssheephoused|semnesecrosssheephoused|temnesecrosssheephoused|vemnesecrosssheephoused|wemnesecrosssheephoused|xemnesecrosssheephoused|yemnesecrosssheephoused|zemnesecrosssheephoused|aemnesecrosssheephoused|eemnesecrosssheephoused|iemnesecrosssheephoused|oemnesecrosssheephoused|bimnesecrosssheephoused|dimnesecrosssheephoused|fimnesecrosssheephoused|gimnesecrosssheephoused|himnesecrosssheephoused|jimnesecrosssheephoused|kimnesecrosssheephoused|limnesecrosssheephoused|mimnesecrosssheephoused|nimnesecrosssheephoused|pimnesecrosssheephoused|rimnesecrosssheephoused|simnesecrosssheephoused|timnesecrosssheephoused|vimnesecrosssheephoused|wimnesecrosssheephoused|ximnesecrosssheephoused|yimnesecrosssheephoused|zimnesecrosssheephoused|aimnesecrosssheephoused|eimnesecrosssheephoused|iimnesecrosssheephoused|oimnesecrosssheephoused|bomnesecrosssheephoused|domnesecrosssheephoused|fomnesecrosssheephoused|gomnesecrosssheephoused|homnesecrosssheephoused|jomnesecrosssheephoused|komnesecrosssheephoused|lomnesecrosssheephoused|momnesecrosssheephoused|nomnesecrosssheephoused|pomnesecrosssheephoused|romnesecrosssheephoused|somnesecrosssheephoused|tomnesecrosssheephoused|vomnesecrosssheephoused|womnesecrosssheephoused|xomnesecrosssheephoused|yomnesecrosssheephoused|zomnesecrosssheephoused|aomnesecrosssheephoused|eomnesecrosssheephoused|iomnesecrosssheephoused|oomnesecrosssheephoused|bumnesecrosssheephoused|dumnesecrosssheephoused|fumnesecrosssheephoused|gumnesecrosssheephoused|humnesecrosssheephoused|jumnesecrosssheephoused|kumnesecrosssheephoused|lumnesecrosssheephoused|mumnesecrosssheephoused|numnesecrosssheephoused|pumnesecrosssheephoused|rumnesecrosssheephoused|sumnesecrosssheephoused|tumnesecrosssheephoused|vumnesecrosssheephoused|wumnesecrosssheephoused|xumnesecrosssheephoused|yumnesecrosssheephoused|agrigentinocrosssheephoused|ennesecrosssheephoused|nissenocrosssheephoused|ragusanocrosssheephoused|cagliaritanocrosssheephoused|sassaresecrosssheephoused|nuoresecrosssheephoused|oristanesecrosssheephoused|olbiesecrosssheephoused|algheresecrosssheephoused|iglesientecrosssheephoused|carboniensecrosssheephoused|tempiesecrosssheephoused|ogliastrinocrosssheephoused|sulcitanocrosssheephoused|campidanesecrosssheephoused|logudoresecrosssheephoused|galluresecrosssheephoused|barbaricinocrosssheephoused|marittimocrosssheephoused)|available|consistent|accurate|integral|confidential|authentic|accountable|private|anonymous|transparent|compliant|governed|assured|stewarded|overseen|supervised|monitored|enforced|custodial|guarded|administered|managed|controlled|regulated|adopted|owned|possessed|tenured|held|retained|preserved|safeguarded|protected|entitled|accessed|authorized|permitted|licensed|approved|consented|sanctioned|authenticated|identified|verified|validated|attested|certified|accredited|endorsed|recognized|accepted|admitted|enrolled|registered|affiliated|associated|included|integrated|incorporated|unified|consolidated|amalgamated|merged|combined|participating|engaged|involved|contributing|collaborating|cooperating|coordinating|interacting|communicating|connected|contacting|dialoguing|discussing|conversing|corresponding|messaging|exchanging|transmitting|receiving|delivering|dispatching|acknowledging|responding|outreaching|notifying|alerting|broadcasting|publishing|announcing|declaring|stating|briefing|reporting|noting|updating|advising|circulating|journaling|logging|recording|archiving|filing|registering|indexing|cataloguing|inventorying|rostering|scheduling|tabulating|charting|graphing|plotting) "
        r"is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the "
        r"(?:availability|consistency|accuracy|integrity|confidentiality|authenticity|accountability|nonrepudiation|privacy|anonymity|transparency|compliance|governance|assurance|stewardship|oversight|supervision|monitoring|enforcement|custody|guardianship|administration|management|control|regulation|policy|ownership|possession|tenure|holding|retention|preservation|safeguarding|protection|entitlement|access|authorization|permission|licensing|approval|consent|sanction|authentication|identification|verification|validation|attestation|certification|accreditation|endorsement|recognition|acceptance|admission|enrollment|registration|membership|affiliation|association|inclusion|integration|incorporation|unification|consolidation|amalgamation|merger|combination|participation|engagement|involvement|contribution|collaboration|cooperation|coordination|interaction|communication|connection|contact|dialogue|discussion|conversation|correspondence|messaging|exchange|transmission|reception|delivery|dispatch|receipt|acknowledgement|response|outreach|notification|alerting|broadcast|publication|announcement|declaration|statement|briefing|summary|report|memo|note|update|advisory|bulletin|circular|newsletter|digest|journal|log|record|archive|file|register|ledger|index|catalogue|inventory|directory|roster|schedule|timetable|calendar|agenda|itinerary|table|chart|graph|plot)"
        r"\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    *_ADD_MAKE_TRANSFORM_RES,
)

# A negated task verb asks for the opposite task ("do not
# review, just explain this code" is an explanation request).
# A negator only cancels a signal when it governs that signal:
# it must sit in the same clause (commas break clauses, so
# "do not write code, review this function" still reviews) and
# within the few words immediately before the signal, mirroring
# the support module's escalation negation.
_NEGATOR_RE = re.compile(r"(?:\bno\b|\bnot\b|\bnever\b|\bwithout\b|n't\b)")
_CLAUSE_BREAKS = ".!?;,"
_NEGATION_WINDOW_WORDS = 4


def _is_negated(text: str, match_start: int) -> bool:
    clause_start = (
        max(text.rfind(break_char, 0, match_start) for break_char in _CLAUSE_BREAKS) + 1
    )
    words = text[clause_start:match_start].split()
    tail = " ".join(words[-_NEGATION_WINDOW_WORDS:])
    return bool(tail) and _NEGATOR_RE.search(tail) is not None
_EXPLAIN_RES = (
    re.compile(
        r"\b(?:explain|explaining|describe|describing)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b"
    ),
    # "What does this function return?" asks what the code
    # does just as plainly as "...do?": with only do/mean the
    # return/output forms fell through to generation, so a
    # question about existing code was answered with new
    # code. The same holds for the "what is this code
    # doing?", "what this code does" and "walk me through
    # this code" shapes.
    # The print/log/display/show forms ask what the code does
    # just as plainly as the output form ("what does this code
    # print?"): with only do/mean/return/output/produce listed,
    # they fell through to generation.
    re.compile(
        r"\bwhat does (?:this|the|it)\b[^.?!]*"
        r"\b(?:do|mean|return|output|produce|print|log|display|show)\b"
    ),
    re.compile(
        r"\bwhat (?:will|would) (?:this|the|it)\b[^.?!]*"
        r"\b(?:output|return|produce|print|log|display|show)\b"
    ),
    re.compile(r"\bwhat is (?:this|the|it)\b[^.?!]*\bdoing\b"),
    re.compile(r"\bwhat (?:this|the|it)\b[^.?!]*\b(?:does|do)\b"),
    re.compile(
        r"\bhow does (?:this|the|it)\b[^.?!]*\b(?:work|handle|behave|run|process|fail)\b"
    ),
    # Why/when questions aimed at existing code ("why does
    # this code fail?", "when does this function run?") ask
    # for an explanation of that code just as plainly as
    # "what does it do?": without them they fell through to
    # generation, so a question about supplied code was
    # answered with new code. The "what is this function
    # for?" shape is the same ask.
    re.compile(
        r"\bwhy (?:does|is|did|would|do)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhen (?:does|is|will|would)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat is (?:this|the|it)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b[^.?!]*\bfor\b"
    ),
    re.compile(
        r"\b(?:walk|trace|step)\b[^.?!]*\bthrough\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    # "What is the output of this code?" asks what the code
    # produces just as plainly as "what does this code
    # output?", and "what does return do in python?" asks
    # what a language concept does: both fell through to
    # generation, so a question about existing code or a
    # concept was answered with new code. A why-question
    # aimed at a failing pronoun subject ("why is this
    # failing?") is the same explanation ask as "why does
    # this code fail?" above.
    re.compile(
        r"\bwhat is the (?:output|result|return value)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b"
    ),
    re.compile(r"\bwhat does \w+ (?:do|mean)\b"),
    re.compile(
        r"\bwhy (?:is|does|did|would)\b[^.?!]*"
        r"\b(?:failing|broken|crashing|not working)\b"
    ),
    # An error is supplied code's artefact just as a
    # function is: "can you explain the error?", "why am I
    # getting this error?" and "walk through the error" ask
    # what the error means, and "help me understand this
    # code" / "break down this function" ask for the same
    # explanation as "explain this code": without them they
    # fell through to generation, so a question about
    # existing code was answered with new code.
    re.compile(
        r"\b(?:explain|explaining|describe|describing|understand|"
        r"understanding)\b[^.?!]*"
        r"\b(?:error|exception|traceback|message)\b"
    ),
    re.compile(
        r"\bunderstand(?:ing)?\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bbreak\b[^.?!]*\bdown\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bbreak\b[^.?!]*\b" + _CODE_OBJECT + r"\b[^.?!]*\bdown\b"
    ),
    re.compile(
        r"\bwhy\b[^.?!]*\b(?:error|exception)\b"
    ),
    re.compile(
        r"\b(?:walk|trace|step)\b[^.?!]*\bthrough\b[^.?!]*"
        r"\b(?:error|exception|traceback)\b"
    ),
    # "Why does this return None?" asks why the code
    # behaves as it does, the same explanation ask as
    # "why does this code fail?" above.
    re.compile(
        r"\bwhy (?:does|did|would)\b[^.?!]*"
        r"\b(?:return|give|output|produce)\b"
    ),
    # A complexity question asks what the supplied code costs
    # ("what is the time complexity of this code?"), a run
    # outcome question asks what executing it does ("what
    # happens when this code runs?", "how many times does this
    # loop run?"), a bare trace asks for the walk-through
    # without the word "through" ("trace this code"), and a
    # summary of supplied code is a short explanation of it:
    # without them they fell through to generation, so a
    # question about existing code was answered with new code.
    re.compile(
        r"\bwhat(?:'s| is) the (?:time |space )?complexity\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b"
    ),
    re.compile(
        r"\bwhat happens\b[^.?!]*\b(?:run|runs|running|execute|executes)\b"
    ),
    re.compile(r"\bwhat happens\b[^.?!]*\b" + _CODE_OBJECT + r"\b"),
    re.compile(
        r"\bhow (?:many times|often)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bhow (?:many times|often) does (?:this|it)\b[^.?!]*"
        r"\b(?:run|execute|loop)\b"
    ),
    re.compile(r"\btrace\b[^.?!]*\b" + _CODE_OBJECT + r"\b"),
    re.compile(
        r"\b(?:summarize|summarise|summarizing|summarising)\b[^.?!]*\b"
        + _CODE_OBJECT
        + r"\b"
    ),
    # A big-O question asks the complexity question above in
    # its other spelling ("what is the big o of this
    # algorithm?"), and a concept question ("what is
    # recursion?", "what is a decorator in python?", "how
    # does sorting work?", "how do lists work in python?")
    # asks for the same teaching explanation as "what does
    # return do?": without them they fell through to
    # generation, so a question about a concept was answered
    # with new code. The concept forms stay narrow — a
    # single named concept, never "how do i …", which asks
    # for code to copy.
    re.compile(
        r"\bwhat(?:'s| is) the big o\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(r"\bwhat is (?:a|an) \w+\b"),
    re.compile(r"\bwhat is [a-z]+\?"),
    re.compile(r"\bhow does \w+ work\b"),
    re.compile(r"\bhow do \w+ work\b"),
    # A comparison question asks for the same teaching
    # explanation as a concept question ("what is the
    # difference between a list and a tuple in python?",
    # "compare list and tuple"): without it they fell
    # through to generation, so a question about two
    # concepts was answered with new code. The compare
    # form needs both sides named, so "compare two lists"
    # (code that compares values) keeps its generation
    # reading, and a generation opener still wins
    # ("write code to compare list and tuple").
    re.compile(r"\bwhat(?:'s| is) the difference between\b"),
    re.compile(r"\bdifference between \w+ and \w+\b"),
    re.compile(r"\bcompare \w+ (?:and|with|to|vs\.?|versus) \w+\b"),
    # The same comparison with symbol operands ("difference
    # between == and is in python"), asked as pros and cons
    # ("pros and cons of microservices") or as a choice
    # ("when should i use a list vs a tuple") is still a
    # teaching question; the word-only forms above missed
    # all three, so they fell through to generation. A
    # generation opener still wins ("write code to list
    # pros and cons of caching").
    re.compile(r"\bdifference between \S+ and \S+\b"),
    re.compile(r"\b(?:pros and cons|advantages and disadvantages) of\b"),
    re.compile(
        r"\bwhen should (?:i|we) use (?:a |an |the )?\w+"
        r" (?:vs\.?|versus|or) (?:a |an |the )?\w+\b"
    ),
    # Predicting supplied code's output asks what that code
    # does just as plainly as "what will this code print?"
    # ("predict the output of this script", "predict what
    # this code prints", "what will be the output of this
    # code?"), and a two-word concept names the same teaching
    # question as a one-word one ("how does garbage
    # collection work?", "how does a hash map work?"): both
    # fell through to generation, so a question about
    # existing code or a concept was answered with new code.
    # The predict form needs the code named, so "predict the
    # weather" keeps its generation reading, and "how do i
    # make … work" still asks for code to copy.
    re.compile(
        r"\bpredict\b[^.?!]*\b(?:output|result|return value)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(r"\bpredict what\b[^.?!]*\b" + _CODE_OBJECT + r"\b"),
    re.compile(
        r"\bwhat will be the (?:output|result|return value)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(r"\bhow does (?:a |an |the )?\w+(?: \w+)? work\b"),
    # An input/parameter question asks what supplied code
    # takes, the same explanation ask as "what does this
    # function return?" ("what inputs does this function
    # take?", "what parameters does this function accept?",
    # "what arguments does this take?", "what does this
    # function take as input?", "what are the inputs to this
    # code?", "what should i pass to this function?"): with
    # only return/output forms listed they fell through to
    # generation. The take/accept verb or the code object is
    # still required, so "what input does the user provide
    # in the form?" and "what parameters does this model
    # have?" keep their readings.
    re.compile(
        r"\bwhat (?:inputs?|parameters?|arguments?)\b[^.?!]*"
        r"\b(?:does|do|will|would|can)\b[^.?!]*"
        r"\b(?:take|accept|need|require|expect)\b"
    ),
    re.compile(
        r"\bwhat does (?:this|the|it)\b[^.?!]*"
        r"\b(?:take|accept|need|require|expect)\b[^.?!]*"
        r"\b(?:input|inputs|parameter|parameters|argument|arguments)\b"
    ),
    re.compile(
        r"\bwhat are the (?:inputs?|parameters?|arguments?)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat should (?:i|we) pass\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    # A purpose, variable or library question asks what
    # supplied code (or a named part of it) is for, the same
    # explanation ask as "what is this function for?" ("what
    # is the purpose of this code?", "what is this variable
    # for?", "what does the count variable represent?",
    # "which library does this code use?", "why is this
    # library imported?"): they fell through to generation.
    # The code object, variable or library must be named, so
    # "what is the purpose of this meeting?" and "which
    # library is near me?" keep their readings, and a
    # generation opener still wins.
    re.compile(
        r"\bwhat(?:'s| is) the purpose of (?:this|the|a|an)\b"
        r"[^.?!]*\b(?:" + _CODE_OBJECT + r"|variables?|library|libraries|imports?)\b"
    ),
    re.compile(
        r"\bwhat purpose does (?:this|the|it)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b[^.?!]*\bserve\b"
    ),
    re.compile(
        r"\bwhat is (?:this|the|it)\b[^.?!]*\bvariables?\b"
        r"[^.?!]*\b(?:for|used for)\b"
    ),
    re.compile(
        r"\bwhat does (?:this|the) \w+ variables?\b"
        r"[^.?!]*\b(?:represent|mean|store|hold)\b"
    ),
    re.compile(
        r"\bwhy is (?:this|the)\b[^.?!]*\bvariables?\b"
        r"[^.?!]*\b(?:here|needed|used)\b"
    ),
    re.compile(
        r"\b(?:which|what) (?:library|libraries|imports?)\b"
        r"[^.?!]*\b(?:does|do|is|are)\b[^.?!]*"
        r"\b(?:use|used|imported|this)\b"
    ),
    re.compile(
        r"\bwhy is (?:this|the) (?:library|import)\b"
        r"[^.?!]*\b(?:imported|here|needed|used)\b"
    ),
    # A role, package or dependency question, and a
    # where-defined/called question, ask about supplied code
    # the same way ("what is the role of this function?",
    # "which package does this code use?", "what are the
    # dependencies of this code?", "where is this function
    # defined?", "where is this method called from?"): they
    # fell through to generation. A code object, variable,
    # package or dependency must be named in its code sense,
    # so "what is the role of a manager?", "which package
    # should i buy?", "what are the dependencies of this
    # project plan?" and "where is this meeting defined?"
    # keep their readings, and a generation opener still wins.
    re.compile(
        r"\bwhat(?:'s| is) the role of (?:this|the)\b[^.?!]*"
        r"\b(?:" + _CODE_OBJECT + r"|variables?|packages?|dependencies|dependency)\b"
    ),
    re.compile(
        r"\bwhat role does (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b[^.?!]*\b(?:play|serve|have)\b"
    ),
    re.compile(
        r"\bwhat is (?:this|the)\b[^.?!]*\bpackages?\b"
        r"[^.?!]*\b(?:for|used for)\b"
    ),
    re.compile(
        r"\b(?:which|what) packages?\b[^.?!]*"
        r"\b(?:does|do|is|are)\b[^.?!]*\b(?:use|used|depend|this)\b"
    ),
    re.compile(
        r"\bwhy is (?:this|the) (?:package|dependency)\b"
        r"[^.?!]*\b(?:imported|here|needed|used|required)\b"
    ),
    re.compile(
        r"\bwhat (?:are|is) the dependencies\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\b(?:which|what) dependencies\b[^.?!]*"
        r"\b(?:does|do)\b[^.?!]*\b(?:use|need|require|have|depend)\b"
    ),
    re.compile(
        r"\bwhat does (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b[^.?!]*\bdepend on\b"
    ),
    re.compile(
        r"\bwhere (?:is|are|was|were) (?:this|the)\b[^.?!]*"
        r"\b(?:" + _CODE_OBJECT + r"|variables?)\b[^.?!]*"
        r"\b(?:defined|declared|called|invoked|used|referenced)\b"
    ),
    re.compile(
        r"\bwhere does (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b[^.?!]*\bget (?:defined|called|used)\b"
    ),
    # A return-type, signature, structure, caller, belonging,
    # side-effect or exception question asks about supplied
    # code the same way ("what type does this function
    # return?", "what is the signature of this function?",
    # "what methods does this class have?", "who calls this
    # function?", "which file is this function in?", "what
    # are the side effects of this code?", "what exceptions
    # does this function raise?"): they fell through to
    # generation. A code object must be named in its code
    # sense, so "what type of car should i buy?", "which
    # file should i upload?", "who calls this meeting?" and
    # "what are the side effects of this medicine?" keep
    # their readings, and a generation opener still wins.
    re.compile(
        r"\bwhat (?:type|kind)(?: of \w+)? does (?:this|the)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b[^.?!]*\breturn\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:return type|signature)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat (?:fields|methods|properties|attributes) does "
        r"(?:this|the)\b[^.?!]*\b(?:class|object|module)\b"
        r"[^.?!]*\bhave\b"
    ),
    re.compile(
        r"\bwhat are the (?:fields|methods|properties|attributes)\b"
        r"[^.?!]*\b(?:class|object|module)\b"
    ),
    re.compile(
        r"\b(?:who|what) calls (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhich (?:functions?|methods?|classes|modules?) call "
        r"(?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\b(?:what|which) (?:class|module|file) does (?:this|the)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b[^.?!]*\bbelong to\b"
    ),
    re.compile(
        r"\bwhich file is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b[^.?!]*\bin\b"
    ),
    re.compile(
        r"\bhow is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bcalled\b"
    ),
    re.compile(
        r"\bwhat are the side effects\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat exceptions? does (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b[^.?!]*\b(?:raise|throw)\b"
    ),
    # An algorithm, data-structure, design-pattern, language,
    # inheritance, interface, base-case, assumption, purity or
    # test-coverage question asks about supplied code the same
    # way ("what algorithm does this code use?", "what does
    # this class inherit from?", "what language is this code
    # written in?", "is this function pure?"): they fell
    # through to generation. A code object must be named in
    # its code sense, so "what algorithm should i use for
    # sorting?", "what language should i learn?", "what
    # language is this document written in?" and "is this
    # medicine pure?" keep their readings, and a generation
    # opener still wins.
    re.compile(
        r"\bwhat (?:algorithm|data structure|design pattern|pattern)"
        r" does (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\buse\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:algorithm|data structure|"
        r"design pattern|pattern)\b[^.?!]*\b(?:used|in)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\b(?:what|which) language is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b[^.?!]*\bwritten in\b"
    ),
    re.compile(
        r"\bwhat does (?:this|the)\b[^.?!]*\bclass\b[^.?!]*"
        r"\b(?:inherit from|extend|implement)\b"
    ),
    re.compile(
        r"\bwhat (?:interface|interfaces) does (?:this|the)\b"
        r"[^.?!]*\bclass\b[^.?!]*\bimplement\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:parent|base|super) class\b"
        r"[^.?!]*\bclass\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the base case\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bhow does (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bterminate\b"
    ),
    re.compile(
        r"\bwhat (?:assumptions|preconditions|invariants) "
        r"(?:does|do|are)\b[^.?!]*\b(?:"
        + _CODE_OBJECT + r"|class)\b"
    ),
    re.compile(
        r"\bwhat are the (?:assumptions|preconditions|invariants)\b"
        r"[^.?!]*\b(?:" + _CODE_OBJECT + r"|class)\b"
    ),
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:pure|recursive|idempotent|tested)\b"
    ),
    re.compile(
        r"\bdoes (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bmutate\b"
    ),
    re.compile(
        r"\bwhat triggers (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bhow many (?:parameters|arguments) does (?:this|the)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b[^.?!]*\bhave\b"
    ),
    re.compile(
        r"\bwhich tests cover (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    # A data, state, configuration or external-call question
    # asks about supplied code the same way ("where does this
    # function get its data from?", "what state does this
    # class keep?", "which database does this code talk to?",
    # "what endpoints does this code expose?", "is this
    # function asynchronous?"): they fell through to
    # generation. A code object must be named in its code
    # sense, so "what api should i use?", "what state does
    # this country keep?", "what events does this venue
    # host?" and "is this medicine deterministic?" keep their
    # readings, and a generation opener still wins.
    re.compile(
        r"\bwhere does (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:get its data from|store its (?:state|data))\b"
    ),
    re.compile(
        r"\bwhat (?:state|data) does (?:this|the)\b[^.?!]*\b(?:"
        + _CODE_OBJECT + r"|class)\b[^.?!]*\b(?:keep|hold|store|read|write)\b"
    ),
    re.compile(
        r"\b(?:what|which) (?:database|api) does (?:this|the)\b"
        r"[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:talk to|call|use)\b"
    ),
    re.compile(
        r"\bwhat (?:endpoints|routes|events) does (?:this|the)\b"
        r"[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:expose|define|emit|listen for)\b"
    ),
    re.compile(
        r"\bwhat (?:caching|logging|validation|configuration|"
        r"settings) does (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:do|read|use)\b"
    ),
    re.compile(
        r"\bdoes (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:cache|log|validate|block)\b"
    ),
    re.compile(
        r"\b(?:what|which) (?:environment variables|global "
        r"variables|constants|configuration|settings) does "
        r"(?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:use|read|define)\b"
    ),
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:asynchronous|synchronous|deterministic|"
        r"blocking|cached|stable)\b"
    ),
    re.compile(
        r"\bwhat inputs would break (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:worst|best|average) case\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    # A framework, runtime, licence, platform, compiler,
    # interpreter, environment, version or optional/default
    # parameter question asks about supplied code the same way
    # ("which framework does this code use?", "what runtime
    # does this code need?", "what license is this code
    # under?", "what are the optional parameters of this
    # function?", "which parameters of this function are
    # optional?", "what is the default value of this
    # parameter?"): they fell through to generation. A code
    # object or a named parameter must be present, so "which
    # framework should i use?", "what license should i pick?",
    # "which runtime should i install?" and "what are the
    # optional extras for this trip?" keep their readings, and
    # a generation opener still wins.
    re.compile(
        r"\b(?:which|what) (?:framework|runtime|license|licence|"
        r"platform|compiler|interpreter|environment|operating "
        r"system)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\b(?:which|what) version\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:need|require|use|run|target)\b"
    ),
    re.compile(
        r"\bwhat are the optional (?:parameters|arguments)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhich (?:parameters|arguments)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b[^.?!]*\boptional\b"
    ),
    re.compile(
        r"\bwhich (?:parameters|arguments) are optional\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bis (?:this|the) (?:parameter|argument)\b[^.?!]*"
        r"\boptional\b"
    ),
    re.compile(
        r"\bwhat is the default value of (?:this|the) "
        r"(?:parameter|argument)\b"
    ),
    re.compile(
        r"\bwhich (?:parameters|arguments) have default "
        r"values?\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat are the default values?\b[^.?!]*"
        r"\b(?:parameters|arguments)\b"
    ),
    # An authorship, history, entry-point, call-graph or
    # structure question asks about supplied code the same way
    # ("who wrote this function?", "when was this code last
    # changed?", "what is the entry point of this code?",
    # "what functions does this code call?", "what classes
    # does this file define?", "how is this code
    # structured?"): they fell through to generation. A code
    # object must be named in its code sense, so "who wrote
    # this book?", "what is the entry point of this
    # building?" and "how is this essay structured?" keep
    # their readings, and a generation opener still wins.
    re.compile(
        r"\bwho (?:wrote|owns|maintains|authored|created) "
        r"(?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwho last (?:modified|changed|edited|touched) "
        r"(?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhen was (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:last )?(?:changed|modified|written|created|updated)\b"
    ),
    re.compile(
        r"\bhow old is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:history|entry point|main entry point)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhere does (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:start|begin)\b"
    ),
    re.compile(
        r"\bwhere does execution (?:start|begin)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\b(?:what|which) (?:functions?|methods?|classes|modules?) "
        r"does (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:call|use|define|contain)\b"
    ),
    re.compile(
        r"\bwhat does (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bcall\b"
    ),
    re.compile(
        r"\b(?:what|which) (?:classes|functions?|methods?) are "
        r"defined\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bhow is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:structured|organized|organised|laid out)\b"
    ),
    # A complexity, readability, maintainability or
    # statefulness question asks about a property of supplied
    # code the same way ("how complex is this function?",
    # "how readable is this code?", "what is the
    # maintainability of this module?", "is this class
    # stateless?", "can this function be called from multiple
    # threads?"): they fell through to generation. A code
    # object must be named in its code sense, so "how readable
    # is this book?", "how maintainable is this house?" and
    # "is this medicine stateless?" keep their readings, and a
    # generation opener still wins. The thread-safety verdict
    # itself ("is this function thread-safe?") stays review:
    # it asks the safe/secure correctness verdict the review
    # patterns already own, unlike these property questions.
    re.compile(
        r"\bhow (?:complex|complicated|readable|maintainable) "
        r"is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:cyclomatic |time |space )?"
        r"(?:complexity|readability|maintainability)"
        r"(?: index)?\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:complex|complicated|readable|"
        r"maintainable|stateless|stateful|reentrant|"
        r"re-entrant)\b"
    ),
    re.compile(
        r"\bhow easy is (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bto (?:read|maintain|understand)\b"
    ),
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\beasy to (?:read|maintain|understand)\b"
    ),
    re.compile(
        r"\bcan (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bbe called (?:from multiple threads|"
        r"concurrently)\b"
    ),
    re.compile(
        r"\bdoes (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:use locks|share state|"
        r"(?:keep|hold|have) (?:any )?state|"
        r"have (?:any )?side effects)\b"
    ),
    re.compile(
        r"\bwhat side effects does (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b[^.?!]*\bhave\b"
    ),
    # A testability, documentation, paradigm or modularity
    # question asks about a property of supplied code the same
    # way ("is this code testable?", "does this code have
    # tests?", "is this code documented?", "does this code have
    # comments?", "is this code object-oriented?", "how modular
    # is this code?"): they fell through to generation. A code
    # object must be named in its code sense, so "how testable
    # is this hypothesis?", "is this book well documented?" and
    # "how modular is this sofa?" keep their readings, and a
    # generation opener still wins. The secure/error-handling/
    # test-coverage verdicts stay review: they ask the
    # correctness verdict the review patterns already own,
    # unlike these property questions.
    re.compile(
        r"\bhow (?:testable|modular|portable|reusable|"
        r"well (?:documented|tested)) is (?:this|the)\b[^.?!]*\b"
        + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bis (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:testable|documented|well documented|"
        r"well tested|object-oriented|functional|procedural|"
        r"imperative|declarative|modular|portable|reusable)\b"
    ),
    re.compile(
        r"\bdoes (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bhave (?:any )?(?:unit )?tests\b"
    ),
    re.compile(
        r"\bdoes (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\bhave (?:any )?(?:comments|documentation|"
        r"docstrings|dependencies)\b"
    ),
    re.compile(
        r"\bare there (?:any )?(?:tests|comments) (?:for|in) "
        r"(?:this|the)\b[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bwhat (?:tests|paradigm|pattern) does (?:this|the)\b"
        r"[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:have|follow|use)\b"
    ),
    re.compile(
        r"\bwhat(?:'s| is) the (?:testability|documentation)\b"
        r"[^.?!]*\b" + _CODE_OBJECT + r"\b"
    ),
    re.compile(
        r"\bdoes (?:this|the)\b[^.?!]*\b" + _CODE_OBJECT
        + r"\b[^.?!]*\b(?:use (?:recursion|object-oriented "
        r"programming)|call itself|depend on anything)\b"
    ),
)


def detect_task(prompt: str) -> str:
    """Classify a coder prompt as generate / review / explain."""
    text = prompt.strip().lower()
    if text.startswith(_REVIEW_PREFIXES):
        return TASK_REVIEW
    if text.startswith(_EXPLAIN_PREFIXES):
        return TASK_EXPLAIN
    # A request opening with the noun phrase itself ("code review:
    # …") asks for a review; the verb "code" ("code a dashboard")
    # is a generation opener and is handled just below.
    if text.startswith("code review"):
        return TASK_REVIEW
    first_word = text.split(None, 1)[0].strip(",:;") if text else ""
    if first_word in _GENERATE_OPENERS:
        # The one opener exception: an add/make transform
        # aimed at named supplied code at the very start of
        # the request ("add comments to this code", "make
        # this code faster") is work on that code, not new
        # code. A later mention ("write code to add comments
        # to this code") keeps the generation reading.
        for pattern in _ADD_MAKE_TRANSFORM_RES:
            opener_match = pattern.search(text)
            if opener_match and opener_match.start() == 0:
                return TASK_REVIEW
        return TASK_GENERATE
    # An explanation verb opening the request ("explain code
    # review process") asks for an explanation, not a review of
    # the code named later.
    if first_word in ("explain", "describe"):
        return TASK_EXPLAIN
    # When both a review and an explanation signal are present,
    # the one the request states first governs: "can you explain
    # the code review process" asks for an explanation of the
    # process, while "do a code review and explain the issues"
    # asks for a review. The bare "code review" noun phrase is a
    # review signal at its own position. A negated signal does
    # not count at all: "do not review, just explain this code"
    # states the review only to cancel it, so the first
    # non-negated signal of each kind governs.
    review_at: int | None = None
    phrase_start = 0
    while True:
        phrase_at = text.find("code review", phrase_start)
        if phrase_at < 0:
            break
        if not _is_negated(text, phrase_at):
            review_at = phrase_at
            break
        phrase_start = phrase_at + 1
    for pattern in _REVIEW_RES:
        for review_match in pattern.finditer(text):
            if _is_negated(text, review_match.start()):
                continue
            if review_at is None or review_match.start() < review_at:
                review_at = review_match.start()
            break
    explain_at: int | None = None
    for pattern in _EXPLAIN_RES:
        for explain_match in pattern.finditer(text):
            if _is_negated(text, explain_match.start()):
                continue
            if explain_at is None or explain_match.start() < explain_at:
                explain_at = explain_match.start()
            break
    if review_at is not None and explain_at is not None:
        return TASK_EXPLAIN if explain_at < review_at else TASK_REVIEW
    if review_at is not None:
        return TASK_REVIEW
    if explain_at is not None:
        return TASK_EXPLAIN
    return TASK_GENERATE


class CoderModule:
    def __init__(self, manifest: ModuleManifest):
        self.manifest = manifest

    def run(self, ctx: ModuleContext, prompt: str) -> str:
        guidance = TASK_GUIDANCE[detect_task(prompt)]
        messages = [
            {"role": "system", "content": ctx.system_context + guidance},
            {"role": "user", "content": prompt},
        ]
        return ctx.provider.complete(messages, model=ctx.model)
