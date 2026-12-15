import pytest

from gravion_ai.errors import ModuleError, ModuleTamperError
from gravion_ai.licensing import MockAuthorityClient
from gravion_ai.licensing.modules_sig import (
    build_manifest,
    sign_manifest,
    verify_module,
    write_signed_manifest,
)
from gravion_ai.modules.coder.module import (
    TASK_EXPLAIN,
    TASK_GENERATE,
    TASK_REVIEW,
    detect_task,
)
from gravion_ai.providers import GravionCoreProvider
from gravion_ai.registry import (
    ModuleContext,
    ModuleManifest,
    ModuleRegistry,
    ModuleStatus,
    ModuleType,
    default_registry,
)
from gravion_ai.runtime import GravionRuntime


class RecordingProvider:
    name = "recording"

    def __init__(self):
        self.calls = []

    def complete(self, messages, model=None):
        self.calls.append((list(messages), model))
        return "recorded reply"


def _ctx(provider, model="gravion-code"):
    return ModuleContext("You are Gravion, an AI assistant for Acme.", provider, model=model)


def test_coder_instantiates_and_answers():
    module = default_registry().instantiate("coder")
    out = module.run(_ctx(GravionCoreProvider()), "write a sort function")
    assert "sorted(values)" in out


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("review: def f(x): return x/0", TASK_REVIEW),
        ("Review this code for bugs", TASK_REVIEW),
        ("please review the attached module", TASK_REVIEW),
        ("do a code review of this function", TASK_REVIEW),
        ("explain: what does this regex do?", TASK_EXPLAIN),
        ("Explain this code to me", TASK_EXPLAIN),
        ("please explain the caching layer", TASK_EXPLAIN),
        ("write a function that retries with backoff", TASK_GENERATE),
        ("add a login form to the settings page", TASK_GENERATE),
        ("fix the off-by-one in the parser", TASK_GENERATE),
        # Natural phrasings that used to fall through to generate:
        ("can you explain this code?", TASK_EXPLAIN),
        ("what does this code do?", TASK_EXPLAIN),
        ("how does this function work?", TASK_EXPLAIN),
        ("could you review my code?", TASK_REVIEW),
        ("check this code for bugs", TASK_REVIEW),
        # Generation openers win over later explain/review words:
        ("write code to explain how sorting works", TASK_GENERATE),
        ("write a function that reviews log files", TASK_GENERATE),
        ("add a check to this function", TASK_GENERATE),
        # Regression: the "code review" noun phrase used to win
        # over the opening verb, so building or explaining a
        # review tool was misread as asking for a review.
        ("write a code review tool", TASK_GENERATE),
        ("explain code review process", TASK_EXPLAIN),
        ("code review: def f(x): return x", TASK_REVIEW),
        # Regression: the bare "code review" phrase used to win
        # over an earlier explanation verb, so asking what the
        # process is routed to a review. The signal stated
        # first governs.
        ("can you explain the code review process to me", TASK_EXPLAIN),
        ("please do a code review and explain the issues", TASK_REVIEW),
        ("reviewing my code would help", TASK_REVIEW),
        # Regression: explanation questions in the return /
        # doing / walk-through shapes fell through to
        # generation, so a question about existing code was
        # answered with new code instead of an explanation.
        ("what does this function return?", TASK_EXPLAIN),
        ("what does this code output?", TASK_EXPLAIN),
        ("what will this function print?", TASK_EXPLAIN),
        ("what is this code doing?", TASK_EXPLAIN),
        ("tell me what this code does", TASK_EXPLAIN),
        ("walk me through this code", TASK_EXPLAIN),
        ("walk through this function", TASK_EXPLAIN),
        # Regression: why/when questions about existing code
        # fell through to generation, so a question about
        # supplied code was answered with new code.
        ("why does this code fail?", TASK_EXPLAIN),
        ("why is this function slow?", TASK_EXPLAIN),
        ("why does this code return None?", TASK_EXPLAIN),
        ("when does this function run?", TASK_EXPLAIN),
        ("what is this function for?", TASK_EXPLAIN),
        ("how does this code handle errors?", TASK_EXPLAIN),
        ("write code that explains why sorting works", TASK_GENERATE),
        # A generation opener still wins over the new
        # explanation shapes it happens to contain.
        ("write a function that returns the total", TASK_GENERATE),
        # Regression: debugging and correctness questions
        # about supplied code fell through to generation, so
        # a request to examine existing code was answered
        # with new code instead of the problems in it.
        ("debug this python code", TASK_REVIEW),
        ("find the bug in this function", TASK_REVIEW),
        ("find errors in this code", TASK_REVIEW),
        ("is this code correct?", TASK_REVIEW),
        ("is this function secure?", TASK_REVIEW),
        ("does this code work?", TASK_REVIEW),
        ("what's wrong with this code?", TASK_REVIEW),
        ("what went wrong with this function?", TASK_REVIEW),
        # A generation opener still wins over the review
        # shapes it happens to contain.
        ("write code to find bugs in log files", TASK_GENERATE),
        ("do not debug this code, explain this code", TASK_EXPLAIN),
        # Regression: a negated task verb still governed, so
        # "do not review, just explain this code" was answered
        # as a review. A cancelled signal does not count; the
        # first non-negated signal governs.
        ("do not review, just explain this code", TASK_EXPLAIN),
        ("don't explain, review this code", TASK_REVIEW),
        ("do not do a code review, explain this code", TASK_EXPLAIN),
        ("never explain this code, review this code for bugs", TASK_REVIEW),
        # A negation aimed at generation does not cancel the
        # task that follows it in the next clause.
        ("do not write code, review this function", TASK_REVIEW),
        # "Look over" / "go over" ask for a review and used to
        # fall through to generation.
        ("look over this function please", TASK_REVIEW),
        ("go over this code for bugs", TASK_REVIEW),
        # Regression: bug-hunt verbs beyond "find" and
        # bug-presence questions fell through to generation,
        # so a request to examine supplied code for problems
        # was answered with new code instead of the problems.
        ("look for bugs in this code", TASK_REVIEW),
        ("search for issues in this script", TASK_REVIEW),
        ("spot the error in this code", TASK_REVIEW),
        ("is there a bug in this code?", TASK_REVIEW),
        ("any bugs in this function?", TASK_REVIEW),
        ("where is the bug in this function?", TASK_REVIEW),
        ("does this code have any bugs?", TASK_REVIEW),
        # Generation openers and negations still govern the
        # new shapes.
        ("write code to look for bugs in log files", TASK_GENERATE),
        ("do not look for bugs, explain this code", TASK_EXPLAIN),
        # Regression: a pronoun debug object, a vulnerability
        # hunt and broken-code statements fell through to
        # generation, so a request to examine supplied code
        # was answered with new code instead of the problems.
        ("can you debug this?", TASK_REVIEW),
        ("find vulnerabilities in this code", TASK_REVIEW),
        ("my code is broken, what is wrong?", TASK_REVIEW),
        ("this function throws an error, why?", TASK_REVIEW),
        ("this code is not working", TASK_REVIEW),
        # Regression: the output question, a concept question
        # and a trace request fell through to generation, so
        # a question about existing code was answered with
        # new code instead of an explanation.
        ("what is the output of this code?", TASK_EXPLAIN),
        ("what does return do in python?", TASK_EXPLAIN),
        ("trace through this loop", TASK_EXPLAIN),
        ("explain this loop", TASK_EXPLAIN),
        ("why is this failing?", TASK_EXPLAIN),
        # Generation openers still govern the new shapes.
        ("write code that throws an error on bad input", TASK_GENERATE),
        ("do not debug this, explain this code", TASK_EXPLAIN),
        # Regression: print/log/display questions, compile/run
        # correctness questions, complexity and run-outcome
        # questions, a bare trace and a code summary fell
        # through to generation, so questions about existing
        # code were answered with new code instead of an
        # explanation or a verdict on the supplied code.
        ("what does this code print?", TASK_EXPLAIN),
        ("what does this function log?", TASK_EXPLAIN),
        ("what does this code display?", TASK_EXPLAIN),
        ("does this code compile?", TASK_REVIEW),
        ("will this code work?", TASK_REVIEW),
        ("does this function run?", TASK_REVIEW),
        ("how fast is this algorithm?", TASK_REVIEW),
        ("how efficient is this code?", TASK_REVIEW),
        ("what is the time complexity of this code?", TASK_EXPLAIN),
        ("what happens when this code runs?", TASK_EXPLAIN),
        ("how many times does this loop run?", TASK_EXPLAIN),
        ("trace this code", TASK_EXPLAIN),
        ("summarize this code", TASK_EXPLAIN),
        # Generation openers and negations still govern the
        # new shapes.
        ("write code that prints the total", TASK_GENERATE),
        ("do not trace this code, review this code", TASK_REVIEW),
        # Regression: security-hole presence questions,
        # handling questions, runtime/memory questions and
        # malfunction statements (too slow, memory leak,
        # hangs, infinite loop) fell through to generation,
        # so supplied code was answered with new code
        # instead of the verdict on it; big-O and concept
        # questions fell through the same way instead of
        # the explanation they ask for.
        ("any security holes in this code?", TASK_REVIEW),
        ("any vulnerabilities in this function?", TASK_REVIEW),
        ("does this function handle errors?", TASK_REVIEW),
        ("can this code handle null input?", TASK_REVIEW),
        ("will this handle empty input?", TASK_REVIEW),
        ("how long does this code take?", TASK_REVIEW),
        ("how much memory does this use?", TASK_REVIEW),
        ("this code is too slow", TASK_REVIEW),
        ("my code has a memory leak", TASK_REVIEW),
        ("this function leaks memory", TASK_REVIEW),
        ("this code loops forever", TASK_REVIEW),
        ("the program hangs", TASK_REVIEW),
        ("infinite loop in this code", TASK_REVIEW),
        ("what is the big o of this algorithm?", TASK_EXPLAIN),
        ("what is recursion?", TASK_EXPLAIN),
        ("what is a decorator in python?", TASK_EXPLAIN),
        ("how does sorting work?", TASK_EXPLAIN),
        ("how do lists work in python?", TASK_EXPLAIN),
        # A how-to-write request still asks for code.
        ("how do i write a loop?", TASK_GENERATE),
    ],
)
def test_detect_task(prompt, expected):
    assert detect_task(prompt) == expected


@pytest.mark.parametrize(
    "prompt,marker",
    [
        ("write a retry helper", "Coder mode: generate"),
        ("review: x = 1", "Coder mode: review"),
        ("explain this code", "Coder mode: explain"),
    ],
)
def test_coder_guidance_follows_the_task(prompt, marker):
    provider = RecordingProvider()
    module = default_registry().instantiate("coder")
    out = module.run(_ctx(provider), prompt)
    assert out == "recorded reply"
    (messages, model), = provider.calls
    assert model == "gravion-code"
    assert messages[0]["role"] == "system"
    assert messages[0]["content"].startswith("You are Gravion")
    assert marker in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": prompt}


def test_coder_runtime_dev_end_to_end_with_gravion_code(make_config):
    runtime = GravionRuntime(make_config(mode="development", model="gravion-code"))
    assert runtime.resolve_model("coder") == "gravion-code"
    out = runtime.coder("write a debounce helper")
    assert "quiet period" in out


def test_coder_runtime_rejects_model_without_coder_capability(make_config):
    # Gravion Core serves chat + support, not coder: the registry
    # check must refuse rather than answer with the wrong model.
    runtime = GravionRuntime(make_config(mode="development", model="gravion-core"))
    with pytest.raises(ModuleError, match="does not serve"):
        runtime.coder("write a debounce helper")


def test_coder_manifest_signs_and_verifies(issuer, coder_module_copy):
    payload = build_manifest(
        coder_module_copy,
        name="coder",
        module_type="coder",
        version="0.1.0",
        entrypoint="gravion_ai.modules.coder.module:CoderModule",
    )
    write_signed_manifest(coder_module_copy, sign_manifest(payload, issuer))
    verified = verify_module(coder_module_copy, issuer)
    assert verified["name"] == "coder"
    assert verified["type"] == "coder"
    assert "module.py" in verified["files"]


def test_bundled_coder_manifest_is_unsigned(issuer):
    import gravion_ai.modules.coder as coder_pkg
    from pathlib import Path

    with pytest.raises(ModuleTamperError):
        verify_module(Path(coder_pkg.__file__).parent, issuer)


def test_coder_production_runs_with_license_and_signed_module(
    issuer, licensed_home, coder_module_copy
):
    config, authority, _ = licensed_home(modules=("coder",), model="gravion-code")
    payload = build_manifest(
        coder_module_copy,
        name="coder",
        module_type="coder",
        version="0.1.0",
        entrypoint="gravion_ai.modules.coder.module:CoderModule",
    )
    write_signed_manifest(coder_module_copy, sign_manifest(payload, issuer))
    registry = ModuleRegistry()
    registry.register(
        ModuleManifest(
            name="coder",
            type=ModuleType.CODER,
            version="0.1.0",
            entrypoint="gravion_ai.modules.coder.module:CoderModule",
            status=ModuleStatus.IMPLEMENTED,
            path=coder_module_copy,
        )
    )
    runtime = GravionRuntime(
        config,
        issuer_public=issuer,
        client=MockAuthorityClient(authority),
        registry=registry,
    )
    out = runtime.coder("write a retry helper")
    assert "Retry only temporary failures" in out


def test_algorithm_and_method_objects_detect_as_supplied_code():
    # Regression: an algorithm, method, implementation or file
    # was not a code object, so review/explain requests aimed
    # at one fell through to generation and were answered with
    # new code instead of the problems in the supplied code.
    assert detect_task("can you review this algorithm?") == TASK_REVIEW
    assert detect_task("check this method for bugs") == TASK_REVIEW
    assert detect_task("is this algorithm correct?") == TASK_REVIEW
    assert detect_task("debug this method") == TASK_REVIEW
    assert detect_task("look over this file") == TASK_REVIEW
    assert detect_task("can you describe this algorithm?") == TASK_EXPLAIN
    assert detect_task("can you review this implementation?") == TASK_REVIEW
    # Generation openers still win over the objects they name.
    assert detect_task("write a function to sort a list") == TASK_GENERATE
    assert detect_task("explain code review process") == TASK_EXPLAIN


def test_error_and_wrong_output_shapes_detect_as_supplied_code():
    # Regression: an error was not an explain object and a
    # wrong-behaviour statement named no review signal, so
    # "can you explain the error?" and "this code gives the
    # wrong output" fell through to generation.
    assert detect_task("can you explain the error?") == TASK_EXPLAIN
    assert detect_task("why am I getting this error?") == TASK_EXPLAIN
    assert detect_task("help me understand this code") == TASK_EXPLAIN
    assert detect_task("break down this function") == TASK_EXPLAIN
    assert detect_task("walk through the error") == TASK_EXPLAIN
    assert detect_task("why does this return None?") == TASK_EXPLAIN
    assert detect_task("this code gives the wrong output") == TASK_REVIEW
    assert detect_task("what is wrong with this output?") == TASK_REVIEW
    assert detect_task("this script returns None instead of a list") == TASK_REVIEW
    # A negated explanation still does not count.
    assert detect_task("do not explain the error, fix it") == TASK_GENERATE


def test_pronoun_and_bare_review_requests():
    # Regression: a pronoun object ("can you review this?")
    # and a bare clause-final review ("just review, do not
    # rewrite") named no code object, so both fell through
    # to generation.
    assert detect_task("can you review this?") == TASK_REVIEW
    assert detect_task("just review, do not rewrite") == TASK_REVIEW
    assert detect_task("audit it please") == TASK_REVIEW
    # The noun phrase keeps its explanation reading, and a
    # generation opener still wins.
    assert detect_task("explain the code review process") == TASK_EXPLAIN
    assert detect_task("write a review of this function") == TASK_GENERATE


def test_comparison_questions_detect_as_explain():
    # Regression: a comparison question ("what is the
    # difference between a list and a tuple in python?")
    # fell through to generation, so a question about two
    # concepts was answered with new code.
    assert (
        detect_task("what is the difference between a list and a tuple in python")
        == TASK_EXPLAIN
    )
    assert detect_task("difference between list and tuple") == TASK_EXPLAIN
    assert detect_task("compare list and tuple in python") == TASK_EXPLAIN
    # Code that compares values and a generation opener keep
    # their generation reading; a negated comparison too.
    assert detect_task("compare two lists in python") == TASK_GENERATE
    assert detect_task("write code to compare list and tuple") == TASK_GENERATE
    assert detect_task("do not compare list and tuple, write code") == TASK_GENERATE


def test_symbol_and_choice_comparisons_detect_as_explain():
    # Regression: a comparison with symbol operands
    # ("difference between == and is"), asked as pros and
    # cons, or as a when-to-use choice fell through to
    # generation; a generation opener keeps its reading.
    assert detect_task("difference between == and is in python") == TASK_EXPLAIN
    assert detect_task("pros and cons of microservices") == TASK_EXPLAIN
    assert detect_task("advantages and disadvantages of caching") == TASK_EXPLAIN
    assert detect_task("when should i use a list vs a tuple") == TASK_EXPLAIN
    assert detect_task("when should we use sql or nosql") == TASK_EXPLAIN
    assert detect_task("write code to list pros and cons of caching") == TASK_GENERATE
    assert detect_task("when should i use python") == TASK_GENERATE


def test_predict_output_and_two_word_concept_detect_as_explain():
    # Regression: predicting supplied code's output ("predict
    # the output of this script") and a two-word concept
    # question ("how does garbage collection work?") fell
    # through to generation, so a question about existing
    # code or a concept was answered with new code.
    assert detect_task("predict the output of this script") == TASK_EXPLAIN
    assert detect_task("predict what this code prints") == TASK_EXPLAIN
    assert detect_task("can you predict the output of this function?") == TASK_EXPLAIN
    assert detect_task("what will be the output of this code?") == TASK_EXPLAIN
    assert detect_task("how does garbage collection work?") == TASK_EXPLAIN
    assert detect_task("how does a hash map work?") == TASK_EXPLAIN
    assert detect_task("how does reference counting work in python?") == TASK_EXPLAIN
    # No code named, a generation opener, a how-do-i ask and
    # a negated predict keep their readings.
    assert detect_task("predict the weather tomorrow") == TASK_GENERATE
    assert detect_task("write code to predict the output of a script") == TASK_GENERATE
    assert detect_task("how do i make garbage collection work?") == TASK_GENERATE
    assert detect_task("do not predict the output, just review this code") == TASK_REVIEW


def test_examination_verbs_detect_as_review():
    # Regression: examination verbs ("inspect this code",
    # "examine this function", "analyse this code", "look at
    # this code") fell through to generation, so a request to
    # examine existing code was answered with new code.
    assert detect_task("inspect this code") == TASK_REVIEW
    assert detect_task("examine this function") == TASK_REVIEW
    assert detect_task("analyse this code") == TASK_REVIEW
    assert detect_task("analyze this script") == TASK_REVIEW
    assert detect_task("critique this code") == TASK_REVIEW
    assert detect_task("evaluate this function") == TASK_REVIEW
    assert detect_task("assess this module") == TASK_REVIEW
    assert detect_task("look at this code") == TASK_REVIEW
    assert detect_task("take a look at this function") == TASK_REVIEW
    assert detect_task("have a look at this script") == TASK_REVIEW
    assert detect_task("inspect this") == TASK_REVIEW
    assert detect_task("examine it") == TASK_REVIEW
    # No code named, a generation opener and a negated
    # examination keep their readings.
    assert detect_task("inspect the element in the browser") == TASK_GENERATE
    assert detect_task("analyse the data") == TASK_GENERATE
    assert detect_task("evaluate the expression") == TASK_GENERATE
    assert detect_task("look at this chart") == TASK_GENERATE
    assert detect_task("write code to inspect this function") == TASK_GENERATE
    assert (
        detect_task("do not inspect this code, just explain this code")
        == TASK_EXPLAIN
    )


def test_transform_verbs_and_input_questions_detect_on_supplied_code():
    # Regression: transform verbs aimed at supplied code
    # (annotate/translate/convert/port/optimise/improve/test
    # this code) fell through to generation, and input/
    # parameter questions about supplied code did the same.
    assert detect_task("annotate this code") == TASK_REVIEW
    assert detect_task("comment this function") == TASK_REVIEW
    assert detect_task("translate this code to python") == TASK_REVIEW
    assert detect_task("convert this function to javascript") == TASK_REVIEW
    assert detect_task("port this code to rust") == TASK_REVIEW
    assert detect_task("optimise this code") == TASK_REVIEW
    assert detect_task("optimize this function") == TASK_REVIEW
    assert detect_task("improve this code") == TASK_REVIEW
    assert detect_task("test this code") == TASK_REVIEW
    assert detect_task("can you optimise this?") == TASK_REVIEW
    assert detect_task("what inputs does this function take?") == TASK_EXPLAIN
    assert (
        detect_task("what parameters does this function accept?")
        == TASK_EXPLAIN
    )
    assert detect_task("what arguments does this take?") == TASK_EXPLAIN
    assert (
        detect_task("what does this function take as input?") == TASK_EXPLAIN
    )
    assert detect_task("what are the inputs to this code?") == TASK_EXPLAIN
    assert (
        detect_task("what should i pass to this function?") == TASK_EXPLAIN
    )
    # No code named, a generation opener and a negated
    # transform keep their readings.
    assert detect_task("annotate this text") == TASK_GENERATE
    assert detect_task("translate this document") == TASK_GENERATE
    assert detect_task("convert this csv to json") == TASK_GENERATE
    assert detect_task("test this hypothesis") == TASK_GENERATE
    assert detect_task("optimise the database query plan") == TASK_GENERATE
    assert detect_task("write code to annotate images") == TASK_GENERATE
    assert (
        detect_task("do not annotate this code, just explain this code")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("what input does the user provide in the form?")
        == TASK_GENERATE
    )
    assert (
        detect_task("what parameters does this model have?") == TASK_GENERATE
    )


def test_add_make_and_simplify_transforms_detect_on_supplied_code():
    # Regression: add/make transforms aimed at named supplied
    # code ("add comments to this code", "make this code
    # faster") and the simplify/clean-up/document/speed-up
    # verbs fell through to generation, so work on existing
    # code was answered with new code from scratch. No code
    # named, writing tests and negated forms keep their
    # readings.
    assert detect_task("add comments to this code") == TASK_REVIEW
    assert detect_task("add error handling to this function") == TASK_REVIEW
    assert detect_task("add logging to this code") == TASK_REVIEW
    assert detect_task("add type hints to this function") == TASK_REVIEW
    assert detect_task("can you add comments to this code?") == TASK_REVIEW
    assert detect_task("make this code faster") == TASK_REVIEW
    assert detect_task("make this function more readable") == TASK_REVIEW
    assert detect_task("can you make this faster?") == TASK_REVIEW
    assert detect_task("simplify this code") == TASK_REVIEW
    assert detect_task("clean up this function") == TASK_REVIEW
    assert detect_task("document this code") == TASK_REVIEW
    assert detect_task("speed up this script") == TASK_REVIEW
    assert detect_task("harden this code") == TASK_REVIEW
    assert detect_task("can you simplify this?") == TASK_REVIEW
    assert detect_task("add a login page") == TASK_GENERATE
    assert detect_task("add comments to this document") == TASK_GENERATE
    assert detect_task("make a dashboard") == TASK_GENERATE
    assert detect_task("make this image smaller") == TASK_GENERATE
    assert detect_task("write tests for this function") == TASK_GENERATE
    assert detect_task("simplify this fraction") == TASK_GENERATE
    assert detect_task("document this process") == TASK_GENERATE
    assert detect_task("speed up this process") == TASK_GENERATE
    assert (
        detect_task("write code to add comments to this code")
        == TASK_GENERATE
    )
    assert (
        detect_task("do not add comments to this code, just explain this code")
        == TASK_EXPLAIN
    )


def test_purpose_variable_library_questions_detect_as_explain():
    # Regression: purpose/variable/library questions about
    # supplied code fell through to generation, so a question
    # about existing code was answered with new code. No code
    # part named, a generation opener and a negated form keep
    # their readings.
    assert detect_task("what is the purpose of this code?") == TASK_EXPLAIN
    assert detect_task("what is the purpose of this function?") == TASK_EXPLAIN
    assert detect_task("what purpose does this code serve?") == TASK_EXPLAIN
    assert detect_task("what is this variable for?") == TASK_EXPLAIN
    assert detect_task("what is the x variable used for?") == TASK_EXPLAIN
    assert detect_task("what does the count variable represent?") == TASK_EXPLAIN
    assert detect_task("why is this variable here?") == TASK_EXPLAIN
    assert detect_task("which library does this code use?") == TASK_EXPLAIN
    assert detect_task("what libraries does this code use?") == TASK_EXPLAIN
    assert detect_task("what library is this?") == TASK_EXPLAIN
    assert detect_task("which imports does this code use?") == TASK_EXPLAIN
    assert detect_task("why is this library imported?") == TASK_EXPLAIN
    assert detect_task("what is the purpose of this meeting?") == TASK_GENERATE
    assert detect_task("which library is near me?") == TASK_GENERATE
    assert detect_task("what does this variable cost?") == TASK_GENERATE
    assert (
        detect_task("write code to show the purpose of this variable")
        == TASK_GENERATE
    )
    assert (
        detect_task(
            "do not explain the purpose of this code, just review this code"
        )
        == TASK_REVIEW
    )


def test_role_package_dependency_where_questions_detect_as_explain():
    # Regression: role/package/dependency and
    # where-defined/called questions about supplied code fell
    # through to generation. No code part named, a generation
    # opener and a negated form keep their readings.
    assert detect_task("what is the role of this function?") == TASK_EXPLAIN
    assert detect_task("what role does this class play?") == TASK_EXPLAIN
    assert detect_task("what is this package for?") == TASK_EXPLAIN
    assert detect_task("which package does this code use?") == TASK_EXPLAIN
    assert detect_task("what packages does this code depend on?") == TASK_EXPLAIN
    assert detect_task("what are the dependencies of this code?") == TASK_EXPLAIN
    assert detect_task("which dependencies does this function use?") == TASK_EXPLAIN
    assert detect_task("why is this dependency needed?") == TASK_EXPLAIN
    assert detect_task("what does this code depend on?") == TASK_EXPLAIN
    assert detect_task("where is this function defined?") == TASK_EXPLAIN
    assert detect_task("where is the helper function defined?") == TASK_EXPLAIN
    assert detect_task("where is this function called?") == TASK_EXPLAIN
    assert detect_task("where is this method called from?") == TASK_EXPLAIN
    assert detect_task("where is this variable defined?") == TASK_EXPLAIN
    assert detect_task("where is this class used?") == TASK_EXPLAIN
    assert detect_task("what is the role of a manager?") == TASK_GENERATE
    assert detect_task("which package should i buy?") == TASK_GENERATE
    assert (
        detect_task("what are the dependencies of this project plan?")
        == TASK_GENERATE
    )
    assert detect_task("where is this meeting defined?") == TASK_GENERATE
    assert detect_task("which dependency is cheapest?") == TASK_GENERATE
    assert (
        detect_task("write code to show where this function is defined")
        == TASK_GENERATE
    )
    assert (
        detect_task(
            "do not explain where this function is defined, just review this code"
        )
        == TASK_REVIEW
    )


def test_return_type_signature_caller_structure_questions_detect_as_explain():
    # Regression: return-type, signature, structure, caller,
    # belonging, side-effect and exception questions about
    # supplied code fell through to generation. No code part
    # named, a generation opener and a negated form keep
    # their readings.
    assert detect_task("what type does this function return?") == TASK_EXPLAIN
    assert detect_task("what is the return type of this function?") == TASK_EXPLAIN
    assert detect_task("what is the signature of this function?") == TASK_EXPLAIN
    assert detect_task("what methods does this class have?") == TASK_EXPLAIN
    assert detect_task("what are the fields of this class?") == TASK_EXPLAIN
    assert detect_task("what properties does this object have?") == TASK_EXPLAIN
    assert detect_task("who calls this function?") == TASK_EXPLAIN
    assert detect_task("what calls this method?") == TASK_EXPLAIN
    assert detect_task("which functions call this function?") == TASK_EXPLAIN
    assert detect_task("what class does this method belong to?") == TASK_EXPLAIN
    assert detect_task("which module does this function belong to?") == TASK_EXPLAIN
    assert detect_task("which file is this function in?") == TASK_EXPLAIN
    assert detect_task("how is this function called?") == TASK_EXPLAIN
    assert detect_task("what are the side effects of this function?") == TASK_EXPLAIN
    assert detect_task("what exceptions does this function raise?") == TASK_EXPLAIN
    assert detect_task("what type of car should i buy?") == TASK_GENERATE
    assert detect_task("which file should i upload?") == TASK_GENERATE
    assert detect_task("who calls this meeting?") == TASK_GENERATE
    assert (
        detect_task("what are the side effects of this medicine?")
        == TASK_GENERATE
    )
    assert detect_task("what is the signature of this petition?") == TASK_GENERATE
    assert (
        detect_task("write code to show what type this function returns")
        == TASK_GENERATE
    )
    assert (
        detect_task(
            "do not explain what type does this function return, just review this code"
        )
        == TASK_REVIEW
    )


def test_algorithm_inheritance_language_questions_detect_as_explain():
    # Regression: algorithm, data-structure, design-pattern,
    # language, inheritance, interface, base-case, assumption,
    # purity and test-coverage questions about supplied code
    # fell through to generation. No code part named, a
    # generation opener and a negated form keep their readings.
    assert detect_task("what algorithm does this code use?") == TASK_EXPLAIN
    assert (
        detect_task("what data structure does this function use?")
        == TASK_EXPLAIN
    )
    assert detect_task("what design pattern does this code use?") == TASK_EXPLAIN
    assert detect_task("what is the algorithm used in this code?") == TASK_EXPLAIN
    assert detect_task("what language is this code written in?") == TASK_EXPLAIN
    assert detect_task("what does this class inherit from?") == TASK_EXPLAIN
    assert detect_task("what is the parent class of this class?") == TASK_EXPLAIN
    assert (
        detect_task("what interface does this class implement?") == TASK_EXPLAIN
    )
    assert detect_task("what assumptions does this code make?") == TASK_EXPLAIN
    assert (
        detect_task("what are the preconditions of this function?")
        == TASK_EXPLAIN
    )
    assert detect_task("what are the invariants of this class?") == TASK_EXPLAIN
    assert detect_task("is this function pure?") == TASK_EXPLAIN
    assert detect_task("is this code recursive?") == TASK_EXPLAIN
    assert (
        detect_task("does this function mutate its arguments?") == TASK_EXPLAIN
    )
    assert detect_task("how does this loop terminate?") == TASK_EXPLAIN
    assert detect_task("what is the base case of this function?") == TASK_EXPLAIN
    assert detect_task("which tests cover this function?") == TASK_EXPLAIN
    assert detect_task("is this function tested?") == TASK_EXPLAIN
    assert (
        detect_task("how many parameters does this function have?")
        == TASK_EXPLAIN
    )
    assert detect_task("what triggers this function?") == TASK_EXPLAIN
    assert detect_task("what algorithm should i use for sorting?") == TASK_GENERATE
    assert detect_task("what language should i learn?") == TASK_GENERATE
    assert (
        detect_task("what language is this document written in?")
        == TASK_GENERATE
    )
    assert detect_task("what design pattern should i use?") == TASK_GENERATE
    assert detect_task("is this medicine pure?") == TASK_GENERATE
    assert detect_task("what assumptions does this plan make?") == TASK_GENERATE
    assert (
        detect_task("write code that shows what algorithm this code uses")
        == TASK_GENERATE
    )
    assert (
        detect_task(
            "do not explain what algorithm this code uses, just review this code"
        )
        == TASK_REVIEW
    )


def test_data_state_configuration_questions_detect_as_explain():
    # Regression: data, state, configuration and external-call
    # questions about supplied code fell through to generation.
    # No code part named, a generation opener and a negated
    # form keep their readings.
    assert (
        detect_task("where does this function get its data from?")
        == TASK_EXPLAIN
    )
    assert detect_task("where does this code store its state?") == TASK_EXPLAIN
    assert detect_task("what state does this class keep?") == TASK_EXPLAIN
    assert detect_task("what data does this function read?") == TASK_EXPLAIN
    assert detect_task("what data does this code write?") == TASK_EXPLAIN
    assert detect_task("which database does this code talk to?") == TASK_EXPLAIN
    assert detect_task("what api does this code call?") == TASK_EXPLAIN
    assert detect_task("what endpoints does this code expose?") == TASK_EXPLAIN
    assert detect_task("what routes does this module define?") == TASK_EXPLAIN
    assert detect_task("what events does this code emit?") == TASK_EXPLAIN
    assert (
        detect_task("what events does this function listen for?")
        == TASK_EXPLAIN
    )
    assert detect_task("what caching does this code do?") == TASK_EXPLAIN
    assert detect_task("what logging does this code do?") == TASK_EXPLAIN
    assert detect_task("what validation does this function do?") == TASK_EXPLAIN
    assert detect_task("does this function cache its results?") == TASK_EXPLAIN
    assert detect_task("does this code validate its inputs?") == TASK_EXPLAIN
    assert detect_task("does this function block?") == TASK_EXPLAIN
    assert (
        detect_task("which environment variables does this code use?")
        == TASK_EXPLAIN
    )
    assert detect_task("what global variables does this code use?") == TASK_EXPLAIN
    assert detect_task("what constants does this module define?") == TASK_EXPLAIN
    assert detect_task("what configuration does this code read?") == TASK_EXPLAIN
    assert detect_task("is this function asynchronous?") == TASK_EXPLAIN
    assert detect_task("is this code synchronous?") == TASK_EXPLAIN
    assert detect_task("is this function deterministic?") == TASK_EXPLAIN
    assert detect_task("is this algorithm stable?") == TASK_EXPLAIN
    assert detect_task("what inputs would break this function?") == TASK_EXPLAIN
    assert detect_task("what is the worst case for this function?") == TASK_EXPLAIN
    assert detect_task("what api should i use?") == TASK_GENERATE
    assert detect_task("which database should i buy?") == TASK_GENERATE
    assert detect_task("what state does this country keep?") == TASK_GENERATE
    assert detect_task("what events does this venue host?") == TASK_GENERATE
    assert detect_task("is this medicine deterministic?") == TASK_GENERATE
    assert detect_task("what data does this report read?") == TASK_GENERATE
    assert (
        detect_task("write code to show what data this code reads")
        == TASK_GENERATE
    )
    assert (
        detect_task(
            "do not explain what data this code reads, just review this code"
        )
        == TASK_REVIEW
    )


def test_framework_runtime_license_optional_parameter_questions_detect_as_explain():
    # Regression: framework, runtime, licence, version and
    # optional/default parameter questions about supplied code
    # fell through to generation. No code part named, a
    # generation opener and a negated form keep their readings.
    assert detect_task("which framework does this code use?") == TASK_EXPLAIN
    assert (
        detect_task("what framework is this code built with?")
        == TASK_EXPLAIN
    )
    assert detect_task("which runtime does this script run on?") == TASK_EXPLAIN
    assert detect_task("what runtime does this code need?") == TASK_EXPLAIN
    assert detect_task("what license is this code under?") == TASK_EXPLAIN
    assert detect_task("which license does this module use?") == TASK_EXPLAIN
    assert detect_task("which licence does this code use?") == TASK_EXPLAIN
    assert detect_task("which platform does this code target?") == TASK_EXPLAIN
    assert (
        detect_task("what operating system does this script run on?")
        == TASK_EXPLAIN
    )
    assert detect_task("which compiler does this code use?") == TASK_EXPLAIN
    assert detect_task("what interpreter does this script need?") == TASK_EXPLAIN
    assert (
        detect_task("which environment does this code run in?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("which version of python does this code need?")
        == TASK_EXPLAIN
    )
    assert detect_task("what version does this module require?") == TASK_EXPLAIN
    assert (
        detect_task("what are the optional parameters of this function?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("which parameters of this function are optional?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("which arguments are optional in this function?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("is this parameter optional in this function?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("what is the default value of this parameter?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("which parameters have default values in this function?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("what are the default values of the parameters?")
        == TASK_EXPLAIN
    )
    assert detect_task("which framework should i use?") == TASK_GENERATE
    assert detect_task("what license should i pick?") == TASK_GENERATE
    assert detect_task("which runtime should i install?") == TASK_GENERATE
    assert (
        detect_task("what are the optional extras for this trip?")
        == TASK_GENERATE
    )
    assert (
        detect_task("what framework is this document about?")
        == TASK_GENERATE
    )
    assert detect_task("what license is this under?") == TASK_GENERATE
    assert (
        detect_task("what is the default value of this setting?")
        == TASK_GENERATE
    )
    assert (
        detect_task("write code to check which framework this code uses")
        == TASK_GENERATE
    )
    assert (
        detect_task(
            "do not explain which framework this code uses, "
            "just review this code"
        )
        == TASK_REVIEW
    )


def test_authorship_history_entry_call_graph_structure_questions_detect_as_explain():
    # Regression: authorship, history, entry-point, call-graph
    # and structure questions about supplied code fell through
    # to generation. No code part named, a generation opener
    # and a negated form keep their readings.
    assert detect_task("who wrote this function?") == TASK_EXPLAIN
    assert detect_task("who owns this code?") == TASK_EXPLAIN
    assert detect_task("who last modified this code?") == TASK_EXPLAIN
    assert detect_task("when was this code last changed?") == TASK_EXPLAIN
    assert detect_task("how old is this code?") == TASK_EXPLAIN
    assert detect_task("what is the history of this file?") == TASK_EXPLAIN
    assert (
        detect_task("what is the entry point of this code?")
        == TASK_EXPLAIN
    )
    assert detect_task("where does this program start?") == TASK_EXPLAIN
    assert (
        detect_task("where does execution start in this code?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("what functions does this code call?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("which functions does this function call?")
        == TASK_EXPLAIN
    )
    assert detect_task("what does this function call?") == TASK_EXPLAIN
    assert detect_task("what classes does this file define?") == TASK_EXPLAIN
    assert (
        detect_task("which classes are defined in this module?")
        == TASK_EXPLAIN
    )
    assert detect_task("how is this code structured?") == TASK_EXPLAIN
    assert detect_task("how is this module organized?") == TASK_EXPLAIN
    assert detect_task("who wrote this book?") == TASK_GENERATE
    assert (
        detect_task("what is the entry point of this building?")
        == TASK_GENERATE
    )
    assert detect_task("how is this essay structured?") == TASK_GENERATE
    assert detect_task("who owns this house?") == TASK_GENERATE
    assert (
        detect_task("write code to show who wrote this function")
        == TASK_GENERATE
    )
    assert (
        detect_task(
            "do not explain who wrote this code, just review this code"
        )
        == TASK_REVIEW
    )


def test_complexity_readability_maintainability_state_questions_detect_as_explain():
    # Regression: complexity, readability, maintainability and
    # statefulness questions about supplied code fell through
    # to generation. No code part named, a generation opener
    # and a negated form keep their readings; the thread-safety
    # verdict stays review, as the safe/secure verdict does.
    assert detect_task("how complex is this function?") == TASK_EXPLAIN
    assert detect_task("how complicated is this code?") == TASK_EXPLAIN
    assert detect_task("is this code complex?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert (
        detect_task("what is the readability of this function?")
        == TASK_EXPLAIN
    )
    assert detect_task("is this function readable?") == TASK_EXPLAIN
    assert detect_task("how maintainable is this code?") == TASK_EXPLAIN
    assert (
        detect_task("what is the maintainability of this module?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("what is the maintainability index of this code?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("what is the cyclomatic complexity of this function?")
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how easy is this code to read?") == TASK_EXPLAIN
    assert detect_task("is this code easy to maintain?") == TASK_EXPLAIN
    assert detect_task("is this class stateless?") == TASK_EXPLAIN
    assert detect_task("is this function stateful?") == TASK_EXPLAIN
    assert detect_task("is this code reentrant?") == TASK_EXPLAIN
    assert (
        detect_task("can this function be called from multiple threads?")
        == TASK_EXPLAIN
    )
    assert detect_task("does this code use locks?") == TASK_EXPLAIN
    assert detect_task("does this function share state?") == TASK_EXPLAIN
    assert detect_task("does this class keep state?") == TASK_EXPLAIN
    assert detect_task("does this code have side effects?") == TASK_EXPLAIN
    assert (
        detect_task("what side effects does this function have?")
        == TASK_EXPLAIN
    )
    assert detect_task("how readable is this book?") == TASK_GENERATE
    assert detect_task("how maintainable is this house?") == TASK_GENERATE
    assert detect_task("how complex is this recipe?") == TASK_GENERATE
    assert detect_task("is this medicine stateless?") == TASK_GENERATE
    assert (
        detect_task("write code to measure how complex this function is")
        == TASK_GENERATE
    )
    assert detect_task("write a readable function") == TASK_GENERATE
    assert (
        detect_task(
            "do not explain how readable this code is, "
            "just review this code"
        )
        == TASK_REVIEW
    )
    assert detect_task("is this function thread-safe?") == TASK_REVIEW
    assert detect_task("make this code more readable") == TASK_REVIEW


def test_testability_documentation_paradigm_questions_detect_as_explain():
    # Regression: testability, documentation, paradigm and
    # modularity questions about supplied code fell through to
    # generation. No code part named, a generation opener and a
    # negated form keep their readings; the secure, error-
    # handling and test-coverage verdicts stay review.
    assert detect_task("is this code testable?") == TASK_EXPLAIN
    assert detect_task("how testable is this function?") == TASK_EXPLAIN
    assert detect_task("does this code have tests?") == TASK_EXPLAIN
    assert detect_task("does this module have unit tests?") == TASK_EXPLAIN
    assert detect_task("are there tests for this code?") == TASK_EXPLAIN
    assert detect_task("what tests does this code have?") == TASK_EXPLAIN
    assert detect_task("how well tested is this code?") == TASK_EXPLAIN
    assert detect_task("what is the testability of this code?") == TASK_EXPLAIN
    assert detect_task("is this code documented?") == TASK_EXPLAIN
    assert detect_task("is this code well documented?") == TASK_EXPLAIN
    assert detect_task("how well documented is this code?") == TASK_EXPLAIN
    assert detect_task("does this code have comments?") == TASK_EXPLAIN
    assert detect_task("does this code have docstrings?") == TASK_EXPLAIN
    assert detect_task("are there comments in this code?") == TASK_EXPLAIN
    assert (
        detect_task("what is the documentation of this code?")
        == TASK_EXPLAIN
    )
    assert detect_task("is this code object-oriented?") == TASK_EXPLAIN
    assert detect_task("is this code functional?") == TASK_EXPLAIN
    assert detect_task("is this code procedural?") == TASK_EXPLAIN
    assert detect_task("is this code declarative?") == TASK_EXPLAIN
    assert (
        detect_task("what paradigm does this code follow?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("what pattern does this class follow?")
        == TASK_EXPLAIN
    )
    assert (
        detect_task("does this code use object-oriented programming?")
        == TASK_EXPLAIN
    )
    assert detect_task("is this code modular?") == TASK_EXPLAIN
    assert detect_task("how modular is this code?") == TASK_EXPLAIN
    assert detect_task("is this code portable?") == TASK_EXPLAIN
    assert detect_task("is this function reusable?") == TASK_EXPLAIN
    assert detect_task("does this code use recursion?") == TASK_EXPLAIN
    assert detect_task("does this function call itself?") == TASK_EXPLAIN
    assert detect_task("does this code have dependencies?") == TASK_EXPLAIN
    assert detect_task("how testable is this hypothesis?") == TASK_GENERATE
    assert detect_task("is this book well documented?") == TASK_GENERATE
    assert detect_task("does this essay have docstrings?") == TASK_GENERATE
    assert detect_task("is this medicine portable?") == TASK_GENERATE
    assert detect_task("how modular is this sofa?") == TASK_GENERATE
    assert detect_task("write documented code") == TASK_GENERATE
    assert detect_task("write a testable function") == TASK_GENERATE
    assert detect_task("make this code testable") == TASK_GENERATE
    assert detect_task("add tests to this code") == TASK_GENERATE
    assert detect_task("document this code") == TASK_REVIEW
    assert (
        detect_task(
            "do not explain whether this code is documented, "
            "just review this code"
        )
        == TASK_REVIEW
    )
    assert detect_task("is this code secure?") == TASK_REVIEW
    assert detect_task("does this code handle errors?") == TASK_REVIEW
    assert (
        detect_task("what is the test coverage of this code?")
        == TASK_REVIEW
    )


def test_performance_best_practices_questions_detect_as_review():
    # Regression: performance and best-practices verdicts about
    # supplied code fell through to generation, while the
    # speed/efficiency spellings already reviewed. No code part
    # named, a generation opener and a negated form keep their
    # readings; property questions stay explain.
    assert detect_task("is this code fast?") == TASK_REVIEW
    assert detect_task("how performant is this code?") == TASK_REVIEW
    assert (
        detect_task("what is the performance of this code?")
        == TASK_REVIEW
    )
    assert (
        detect_task("does this code follow best practices?")
        == TASK_REVIEW
    )
    assert (
        detect_task("is this code following best practices?")
        == TASK_REVIEW
    )
    assert (
        detect_task("does this code follow coding standards?")
        == TASK_REVIEW
    )
    assert detect_task("does this code follow conventions?") == TASK_REVIEW
    assert (
        detect_task("does this code follow the style guide?")
        == TASK_REVIEW
    )
    assert (
        detect_task("what best practices does this code follow?")
        == TASK_REVIEW
    )
    assert detect_task("is this code idiomatic?") == TASK_REVIEW
    assert detect_task("is this function optimized?") == TASK_REVIEW
    assert detect_task("is this code scalable?") == TASK_REVIEW
    assert detect_task("how scalable is this module?") == TASK_REVIEW
    assert detect_task("is this code clean?") == TASK_REVIEW
    assert detect_task("how clean is this code?") == TASK_REVIEW
    assert detect_task("is this car fast?") == TASK_GENERATE
    assert detect_task("how clean is this room?") == TASK_GENERATE
    assert (
        detect_task("does this essay follow conventions?")
        == TASK_GENERATE
    )
    assert detect_task("write fast code") == TASK_GENERATE
    assert detect_task("write clean code") == TASK_GENERATE
    assert (
        detect_task("write code that follows best practices")
        == TASK_GENERATE
    )
    assert (
        detect_task(
            "do not check if this code is fast, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code testable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code secure?") == TASK_REVIEW


def test_reliability_robustness_questions_detect_as_review():
    # Regression: reliability and robustness verdicts about
    # supplied code fell through to generation, while the
    # secure/correct/fast spellings already reviewed. No code
    # part named, a generation opener and a negated form keep
    # their readings; property questions stay explain.
    assert detect_task("is this code reliable?") == TASK_REVIEW
    assert detect_task("how reliable is this function?") == TASK_REVIEW
    assert (
        detect_task("what is the reliability of this code?")
        == TASK_REVIEW
    )
    assert detect_task("is this code robust?") == TASK_REVIEW
    assert detect_task("how robust is this module?") == TASK_REVIEW
    assert (
        detect_task("what is the robustness of this code?")
        == TASK_REVIEW
    )
    assert detect_task("is this code resilient?") == TASK_REVIEW
    assert detect_task("how resilient is this code?") == TASK_REVIEW
    assert (
        detect_task("what is the resilience of this code?")
        == TASK_REVIEW
    )
    assert detect_task("is this code fault tolerant?") == TASK_REVIEW
    assert detect_task("is this code fault-tolerant?") == TASK_REVIEW
    assert detect_task("how fault tolerant is this code?") == TASK_REVIEW
    assert detect_task("is this code dependable?") == TASK_REVIEW
    assert detect_task("how dependable is this code?") == TASK_REVIEW
    assert detect_task("is this car reliable?") == TASK_GENERATE
    assert detect_task("how robust is this bridge?") == TASK_GENERATE
    assert detect_task("write reliable code") == TASK_GENERATE
    assert detect_task("write robust code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check if this code is reliable, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code secure?") == TASK_REVIEW


def test_vulnerability_insecurity_questions_detect_as_review():
    # Regression: vulnerability and insecurity verdicts about
    # supplied code fell through to generation, while the
    # secure/safe spellings already reviewed. No code part
    # named, a generation opener and a negated form keep
    # their readings; property questions stay explain.
    assert detect_task("is this code vulnerable?") == TASK_REVIEW
    assert detect_task("how vulnerable is this code?") == TASK_REVIEW
    assert (
        detect_task("what is the vulnerability of this code?")
        == TASK_REVIEW
    )
    assert detect_task("is this code exploitable?") == TASK_REVIEW
    assert detect_task("how exploitable is this module?") == TASK_REVIEW
    assert (
        detect_task("what is the exploitability of this code?")
        == TASK_REVIEW
    )
    assert detect_task("is this code insecure?") == TASK_REVIEW
    assert detect_task("how insecure is this code?") == TASK_REVIEW
    assert (
        detect_task("what is the insecurity of this code?")
        == TASK_REVIEW
    )
    assert detect_task("is this code unsafe?") == TASK_REVIEW
    assert detect_task("how unsafe is this function?") == TASK_REVIEW
    assert detect_task("is this car vulnerable?") == TASK_GENERATE
    assert detect_task("how vulnerable is this bridge?") == TASK_GENERATE
    assert detect_task("write vulnerable code") == TASK_GENERATE
    assert detect_task("write code that is vulnerable") == TASK_GENERATE
    assert (
        detect_task(
            "do not check if this code is vulnerable, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code secure?") == TASK_REVIEW


def test_compatibility_production_ready_questions_detect_as_review():
    # Regression: compatibility/extensibility/accessibility/
    # usability/observability and production-ready verdicts
    # about supplied code, the portability noun, and the
    # how-thread-safe / how-broken shapes fell through to
    # generation, while the reliable/secure spellings and the
    # is-thread-safe / is-broken shapes already reviewed. No
    # code part named, a generation opener and a negated form
    # keep their readings; property questions stay explain.
    assert detect_task("is this code compatible?") == TASK_REVIEW
    assert detect_task("how compatible is this module?") == TASK_REVIEW
    assert (
        detect_task("what is the compatibility of this code?")
        == TASK_REVIEW
    )
    assert detect_task("is this code extensible?") == TASK_REVIEW
    assert detect_task("how extensible is this code?") == TASK_REVIEW
    assert (
        detect_task("what is the extensibility of this code?")
        == TASK_REVIEW
    )
    assert detect_task("is this code accessible?") == TASK_REVIEW
    assert detect_task("how accessible is this function?") == TASK_REVIEW
    assert (
        detect_task("what is the accessibility of this code?")
        == TASK_REVIEW
    )
    assert detect_task("is this code usable?") == TASK_REVIEW
    assert detect_task("how usable is this code?") == TASK_REVIEW
    assert detect_task("what is the usability of this code?") == TASK_REVIEW
    assert detect_task("is this code observable?") == TASK_REVIEW
    assert detect_task("how observable is this module?") == TASK_REVIEW
    assert (
        detect_task("what is the observability of this code?")
        == TASK_REVIEW
    )
    assert detect_task("what is the portability of this code?") == TASK_REVIEW
    assert detect_task("is this code production ready?") == TASK_REVIEW
    assert detect_task("is this code production-ready?") == TASK_REVIEW
    assert detect_task("how production ready is this code?") == TASK_REVIEW
    assert detect_task("how thread safe is this code?") == TASK_REVIEW
    assert detect_task("how thread-safe is this code?") == TASK_REVIEW
    assert detect_task("how broken is this code?") == TASK_REVIEW
    assert detect_task("how broken is this function?") == TASK_REVIEW
    assert detect_task("is this car compatible?") == TASK_GENERATE
    assert detect_task("how accessible is this building?") == TASK_GENERATE
    assert detect_task("write compatible code") == TASK_GENERATE
    assert detect_task("write production ready code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check if this code is compatible, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code portable?") == TASK_EXPLAIN
    assert detect_task("how portable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code secure?") == TASK_REVIEW


def test_thread_safety_scalability_cleanliness_safe_correct_review():
    # Regression: the thread-safety/scalability/cleanliness
    # nouns and the how-safe / how-correct shapes about
    # supplied code fell through to generation, while the
    # is-thread-safe / is-scalable / is-clean / is-safe /
    # is-correct spellings already reviewed. No code part
    # named, a generation opener and a negated form keep
    # their readings; property questions stay explain.
    assert (
        detect_task("what is the thread safety of this code?")
        == TASK_REVIEW
    )
    assert (
        detect_task("what is the thread-safety of this code?")
        == TASK_REVIEW
    )
    assert (
        detect_task("what's the thread safety of this module?")
        == TASK_REVIEW
    )
    assert detect_task("what is the scalability of this code?") == TASK_REVIEW
    assert (
        detect_task("what is the scalability of this function?")
        == TASK_REVIEW
    )
    assert detect_task("what is the cleanliness of this code?") == TASK_REVIEW
    assert (
        detect_task("what is the cleanliness of this module?")
        == TASK_REVIEW
    )
    assert detect_task("how safe is this code?") == TASK_REVIEW
    assert detect_task("how safe is this function?") == TASK_REVIEW
    assert detect_task("how correct is this code?") == TASK_REVIEW
    assert detect_task("how correct is this module?") == TASK_REVIEW
    assert (
        detect_task("what is the scalability of this building?")
        == TASK_GENERATE
    )
    assert (
        detect_task("what is the cleanliness of this kitchen?")
        == TASK_GENERATE
    )
    assert detect_task("how safe is this bridge?") == TASK_GENERATE
    assert detect_task("how correct is this answer?") == TASK_GENERATE
    assert detect_task("write safe code") == TASK_GENERATE
    assert detect_task("write correct code") == TASK_GENERATE
    assert detect_task("write code that is safe") == TASK_GENERATE
    assert (
        detect_task(
            "do not check if this code is safe, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert (
        detect_task(
            "do not check the scalability of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code portable?") == TASK_EXPLAIN
    assert detect_task("is this code scalable?") == TASK_REVIEW
    assert detect_task("is this code safe?") == TASK_REVIEW


def test_safety_correctness_security_quality_efficiency_valid_idiomatic_review():
    # Regression: safety/correctness/security/quality/
    # efficiency noun verdicts and how-valid/how-idiomatic
    # shapes about supplied code fell through to generation,
    # while is-safe/is-correct/is-secure/is-valid/is-idiomatic
    # already reviewed. No code part named, a generation
    # opener and a negated form keep their readings;
    # property questions stay explain.
    assert detect_task("what is the safety of this code?") == TASK_REVIEW
    assert (
        detect_task("what is the correctness of this function?")
        == TASK_REVIEW
    )
    assert detect_task("what is the security of this module?") == TASK_REVIEW
    assert detect_task("what's the quality of this code?") == TASK_REVIEW
    assert detect_task("what is the efficiency of this code?") == TASK_REVIEW
    assert detect_task("how valid is this code?") == TASK_REVIEW
    assert detect_task("how idiomatic is this function?") == TASK_REVIEW
    assert detect_task("what is the safety of this bridge?") == TASK_GENERATE
    assert (
        detect_task("what is the correctness of this answer?")
        == TASK_GENERATE
    )
    assert (
        detect_task("what is the security of this building?")
        == TASK_GENERATE
    )
    assert detect_task("what is the quality of this essay?") == TASK_GENERATE
    assert (
        detect_task("what is the efficiency of this engine?")
        == TASK_GENERATE
    )
    assert detect_task("how valid is this ticket?") == TASK_GENERATE
    assert detect_task("how idiomatic is this phrase?") == TASK_GENERATE
    assert detect_task("write safe code") == TASK_GENERATE
    assert detect_task("write code with high quality") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the safety of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code portable?") == TASK_EXPLAIN
    assert detect_task("is this code safe?") == TASK_REVIEW
    assert detect_task("is this code idiomatic?") == TASK_REVIEW


def test_stability_maturity_production_readiness_stable_mature_review():
    # Regression: stability/maturity/production-readiness
    # noun verdicts and how-stable/how-mature shapes about
    # supplied code fell through to generation, while
    # is-production-ready already reviewed. No code part
    # named, a generation opener and a negated form keep
    # their readings; property questions stay explain.
    assert detect_task("what is the stability of this code?") == TASK_REVIEW
    assert detect_task("what's the maturity of this module?") == TASK_REVIEW
    assert (
        detect_task("what is the production readiness of this code?")
        == TASK_REVIEW
    )
    assert (
        detect_task("what is the production-readiness of this function?")
        == TASK_REVIEW
    )
    assert detect_task("how stable is this code?") == TASK_REVIEW
    assert detect_task("how mature is this module?") == TASK_REVIEW
    assert detect_task("what is the stability of this bridge?") == TASK_GENERATE
    assert detect_task("what is the maturity of this wine?") == TASK_GENERATE
    assert (
        detect_task("what is the production readiness of this factory?")
        == TASK_GENERATE
    )
    assert detect_task("how stable is this table?") == TASK_GENERATE
    assert detect_task("how mature is this cheese?") == TASK_GENERATE
    assert detect_task("write stable code") == TASK_GENERATE
    assert detect_task("write code with high stability") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the stability of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code stable?") == TASK_EXPLAIN
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code portable?") == TASK_EXPLAIN
    assert detect_task("is this code production ready?") == TASK_REVIEW



def test_durability_longevity_fault_tolerance_durable_review():
    # Regression: durability/longevity/fault-tolerance noun
    # verdicts and the how-durable shape about supplied code
    # fell through to generation, while how-long-lived /
    # how-fault-tolerant already reviewed. No code part
    # named, a generation opener and a negated form keep
    # their readings; property questions stay explain.
    assert detect_task("what is the durability of this code?") == TASK_REVIEW
    assert detect_task("what's the longevity of this module?") == TASK_REVIEW
    assert (
        detect_task("what is the fault tolerance of this code?")
        == TASK_REVIEW
    )
    assert (
        detect_task("what is the fault-tolerance of this function?")
        == TASK_REVIEW
    )
    assert detect_task("how durable is this code?") == TASK_REVIEW
    assert detect_task("what is the durability of this bridge?") == TASK_GENERATE
    assert detect_task("what is the longevity of this tree?") == TASK_GENERATE
    assert (
        detect_task("what is the fault tolerance of this machine?")
        == TASK_GENERATE
    )
    assert detect_task("how durable is this table?") == TASK_GENERATE
    assert detect_task("write durable code") == TASK_GENERATE
    assert detect_task("write code with high durability") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the durability of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code portable?") == TASK_EXPLAIN
    assert detect_task("how long-lived is this module?") == TASK_REVIEW
    assert detect_task("how fault tolerant is this code?") == TASK_REVIEW
    assert detect_task("is this code fault tolerant?") == TASK_REVIEW


def test_endurance_lifespan_hardiness_toughness_enduring_hardy_tough_review():
    # Regression: endurance/lifespan/hardiness/toughness noun
    # verdicts, how-enduring/hardy/tough and
    # is-durable/enduring/hardy/tough shapes about supplied
    # code fell through to generation, while
    # durability/longevity and how-durable already reviewed.
    # No code part named, a generation opener and a negated
    # form keep their readings; property questions stay
    # explain.
    assert detect_task("what is the endurance of this code?") == TASK_REVIEW
    assert detect_task("what's the lifespan of this module?") == TASK_REVIEW
    assert detect_task("what is the hardiness of this code?") == TASK_REVIEW
    assert detect_task("what is the toughness of this function?") == TASK_REVIEW
    assert detect_task("how enduring is this code?") == TASK_REVIEW
    assert detect_task("how hardy is this module?") == TASK_REVIEW
    assert detect_task("how tough is this code?") == TASK_REVIEW
    assert detect_task("is this code durable?") == TASK_REVIEW
    assert detect_task("is this code enduring?") == TASK_REVIEW
    assert detect_task("is this module hardy?") == TASK_REVIEW
    assert detect_task("is this function tough?") == TASK_REVIEW
    assert detect_task("what is the endurance of this bridge?") == TASK_GENERATE
    assert detect_task("what is the lifespan of this tree?") == TASK_GENERATE
    assert detect_task("what is the hardiness of this plant?") == TASK_GENERATE
    assert detect_task("what is the toughness of this material?") == TASK_GENERATE
    assert detect_task("how enduring is this table?") == TASK_GENERATE
    assert detect_task("how hardy is this plant?") == TASK_GENERATE
    assert detect_task("how tough is this steak?") == TASK_GENERATE
    assert detect_task("is this steak tough?") == TASK_GENERATE
    assert detect_task("write enduring code") == TASK_GENERATE
    assert detect_task("write code with high endurance") == TASK_GENERATE
    assert detect_task("write tough code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the endurance of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code portable?") == TASK_EXPLAIN
    assert detect_task("how durable is this code?") == TASK_REVIEW
    assert detect_task("what is the durability of this code?") == TASK_REVIEW


def test_ruggedness_soundness_sturdiness_firmness_rigidity_stiffness_review():
    # Regression: ruggedness/soundness/sturdiness/firmness/
    # rigidity/stiffness noun verdicts and how/is rugged,
    # sound, sturdy, firm, rigid, stiff shapes about
    # supplied code fell through to generation, while
    # endurance/toughness already reviewed. No code part
    # named, a generation opener and a negated form keep
    # their readings; property questions stay explain.
    assert detect_task("what is the ruggedness of this code?") == TASK_REVIEW
    assert detect_task("what's the soundness of this module?") == TASK_REVIEW
    assert detect_task("what is the sturdiness of this code?") == TASK_REVIEW
    assert detect_task("what is the firmness of this function?") == TASK_REVIEW
    assert detect_task("what is the rigidity of this code?") == TASK_REVIEW
    assert detect_task("what is the stiffness of this module?") == TASK_REVIEW
    assert detect_task("how rugged is this code?") == TASK_REVIEW
    assert detect_task("how sound is this module?") == TASK_REVIEW
    assert detect_task("how sturdy is this code?") == TASK_REVIEW
    assert detect_task("how firm is this function?") == TASK_REVIEW
    assert detect_task("how rigid is this code?") == TASK_REVIEW
    assert detect_task("how stiff is this module?") == TASK_REVIEW
    assert detect_task("is this code rugged?") == TASK_REVIEW
    assert detect_task("is this module sound?") == TASK_REVIEW
    assert detect_task("is this code sturdy?") == TASK_REVIEW
    assert detect_task("is this function firm?") == TASK_REVIEW
    assert detect_task("is this code rigid?") == TASK_REVIEW
    assert detect_task("is this module stiff?") == TASK_REVIEW
    assert detect_task("what is the ruggedness of this bridge?") == TASK_GENERATE
    assert detect_task("what is the soundness of this argument?") == TASK_GENERATE
    assert detect_task("how sturdy is this table?") == TASK_GENERATE
    assert detect_task("how firm is this mattress?") == TASK_GENERATE
    assert detect_task("is this board rigid?") == TASK_GENERATE
    assert detect_task("is this collar stiff?") == TASK_GENERATE
    assert detect_task("write rugged code") == TASK_GENERATE
    assert detect_task("write code with high soundness") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the ruggedness of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("what is the endurance of this code?") == TASK_REVIEW


def test_flexibility_elasticity_adaptability_versatility_review():
    # Regression: flexibility/elasticity/adaptability/
    # versatility noun verdicts and how/is flexible, elastic,
    # adaptable, versatile shapes about supplied code fell
    # through to generation, while ruggedness/toughness
    # already reviewed. No code part named, a generation
    # opener and a negated form keep their readings;
    # property questions stay explain.
    assert detect_task("what is the flexibility of this code?") == TASK_REVIEW
    assert detect_task("what's the elasticity of this module?") == TASK_REVIEW
    assert detect_task("what is the adaptability of this code?") == TASK_REVIEW
    assert detect_task("what is the versatility of this function?") == TASK_REVIEW
    assert detect_task("how flexible is this code?") == TASK_REVIEW
    assert detect_task("how elastic is this module?") == TASK_REVIEW
    assert detect_task("how adaptable is this code?") == TASK_REVIEW
    assert detect_task("how versatile is this function?") == TASK_REVIEW
    assert detect_task("is this code flexible?") == TASK_REVIEW
    assert detect_task("is this module elastic?") == TASK_REVIEW
    assert detect_task("is this code adaptable?") == TASK_REVIEW
    assert detect_task("is this function versatile?") == TASK_REVIEW
    assert detect_task("what is the flexibility of this hose?") == TASK_GENERATE
    assert detect_task("what is the elasticity of this band?") == TASK_GENERATE
    assert detect_task("how adaptable is this plant?") == TASK_GENERATE
    assert detect_task("how versatile is this dancer?") == TASK_GENERATE
    assert detect_task("is this band elastic?") == TASK_GENERATE
    assert detect_task("write flexible code") == TASK_GENERATE
    assert detect_task("write code with high adaptability") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the flexibility of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("is this code modular?") == TASK_EXPLAIN
    assert detect_task("what is the ruggedness of this code?") == TASK_REVIEW


def test_modularity_cohesion_simplicity_review():
    # Regression: modularity/cohesion/simplicity noun verdicts
    # and how/is cohesive, simple shapes about supplied code
    # fell through to generation, while flexibility/toughness
    # already reviewed. No code part named, a generation
    # opener and a negated form keep their readings; the
    # modular/complex property questions and the complexity
    # noun stay explain.
    assert detect_task("what is the modularity of this code?") == TASK_REVIEW
    assert detect_task("what's the cohesion of this module?") == TASK_REVIEW
    assert detect_task("what is the simplicity of this code?") == TASK_REVIEW
    assert detect_task("how cohesive is this code?") == TASK_REVIEW
    assert detect_task("how simple is this module?") == TASK_REVIEW
    assert detect_task("is this code cohesive?") == TASK_REVIEW
    assert detect_task("is this function simple?") == TASK_REVIEW
    assert detect_task("what is the modularity of this furniture?") == TASK_GENERATE
    assert detect_task("what is the simplicity of this recipe?") == TASK_GENERATE
    assert detect_task("how cohesive is this team?") == TASK_GENERATE
    assert detect_task("how simple is this recipe?") == TASK_GENERATE
    assert detect_task("is this team cohesive?") == TASK_GENERATE
    assert detect_task("is this recipe simple?") == TASK_GENERATE
    assert detect_task("write simple code") == TASK_GENERATE
    assert detect_task("write code with high modularity") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the modularity of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code modular?") == TASK_EXPLAIN
    assert detect_task("how modular is this code?") == TASK_EXPLAIN
    assert detect_task("is this code complex?") == TASK_EXPLAIN
    assert detect_task("how complex is this code?") == TASK_EXPLAIN
    assert detect_task("what is the complexity of this code?") == TASK_EXPLAIN
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("what is the flexibility of this code?") == TASK_REVIEW



def test_coupling_review():
    # Regression: coupling noun verdicts and how/is coupled
    # shapes about supplied code fell through to generation,
    # while modularity/cohesion already reviewed. No code
    # part named, a generation opener and a negated form
    # keep their readings; the modular/complex property
    # questions and the complexity noun stay explain.
    assert detect_task("what is the coupling of this code?") == TASK_REVIEW
    assert detect_task("what's the coupling of this module?") == TASK_REVIEW
    assert detect_task("how coupled is this code?") == TASK_REVIEW
    assert detect_task("how coupled is this module?") == TASK_REVIEW
    assert detect_task("is this code coupled?") == TASK_REVIEW
    assert detect_task("is this function coupled?") == TASK_REVIEW
    assert detect_task("what is the coupling of this furniture?") == TASK_GENERATE
    assert detect_task("what is the coupling of this recipe?") == TASK_GENERATE
    assert detect_task("how coupled is this team?") == TASK_GENERATE
    assert detect_task("is this team coupled?") == TASK_GENERATE
    assert detect_task("is this recipe coupled?") == TASK_GENERATE
    assert detect_task("write coupled code") == TASK_GENERATE
    assert detect_task("write code with low coupling") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the coupling of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code modular?") == TASK_EXPLAIN
    assert detect_task("how modular is this code?") == TASK_EXPLAIN
    assert detect_task("is this code complex?") == TASK_EXPLAIN
    assert detect_task("how complex is this code?") == TASK_EXPLAIN
    assert detect_task("what is the complexity of this code?") == TASK_EXPLAIN
    assert detect_task("is this code maintainable?") == TASK_EXPLAIN
    assert detect_task("how readable is this code?") == TASK_EXPLAIN
    assert detect_task("what is the modularity of this code?") == TASK_REVIEW


def test_clarity_reusability_review():
    # Regression: clarity/reusability noun verdicts and
    # how/is clear shapes about supplied code fell through
    # to generation, while coupling/modularity already
    # reviewed. No code part named, a generation opener and
    # a negated form keep their readings; the reusable
    # property question and readability/maintainability
    # nouns stay explain.
    assert detect_task("what is the clarity of this code?") == TASK_REVIEW
    assert detect_task("what's the clarity of this module?") == TASK_REVIEW
    assert detect_task("what is the reusability of this code?") == TASK_REVIEW
    assert (
        detect_task("what's the reusability of this function?")
        == TASK_REVIEW
    )
    assert detect_task("how clear is this code?") == TASK_REVIEW
    assert detect_task("is this code clear?") == TASK_REVIEW
    assert detect_task("is this function clear?") == TASK_REVIEW
    assert detect_task("what is the clarity of this water?") == TASK_GENERATE
    assert detect_task("what is the reusability of this bag?") == TASK_GENERATE
    assert detect_task("how clear is this water?") == TASK_GENERATE
    assert detect_task("is this water clear?") == TASK_GENERATE
    assert detect_task("is this bag clear?") == TASK_GENERATE
    assert detect_task("write clear code") == TASK_GENERATE
    assert detect_task("write code with high clarity") == TASK_GENERATE
    assert detect_task("write code with high reusability") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the clarity of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how reusable is this code?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert (
        detect_task("what is the maintainability of this code?")
        == TASK_EXPLAIN
    )
    assert detect_task("what is the coupling of this code?") == TASK_REVIEW


def test_precision_validity_review():
    # Regression: precision/validity noun verdicts and
    # how/is precise shapes about supplied code fell
    # through to generation, while clarity/coupling and
    # how/is valid already reviewed. No code part named,
    # a generation opener and a negated form keep their
    # readings; the reusable property question and the
    # readability noun stay explain.
    assert detect_task("what is the precision of this code?") == TASK_REVIEW
    assert detect_task("what's the precision of this module?") == TASK_REVIEW
    assert detect_task("what is the validity of this code?") == TASK_REVIEW
    assert (
        detect_task("what's the validity of this function?")
        == TASK_REVIEW
    )
    assert detect_task("how precise is this code?") == TASK_REVIEW
    assert detect_task("is this code precise?") == TASK_REVIEW
    assert detect_task("is this function precise?") == TASK_REVIEW
    assert detect_task("how valid is this code?") == TASK_REVIEW
    assert detect_task("is this code valid?") == TASK_REVIEW
    assert detect_task("what is the precision of this water?") == TASK_GENERATE
    assert detect_task("what is the validity of this bag?") == TASK_GENERATE
    assert detect_task("how precise is this water?") == TASK_GENERATE
    assert detect_task("is this water precise?") == TASK_GENERATE
    assert detect_task("is this bag precise?") == TASK_GENERATE
    assert detect_task("write precise code") == TASK_GENERATE
    assert detect_task("write code with high precision") == TASK_GENERATE
    assert detect_task("write code with high validity") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the precision of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("what is the coupling of this code?") == TASK_REVIEW
    assert detect_task("how coupled is this code?") == TASK_REVIEW


def test_availability_consistency_accuracy_review():
    # Regression: availability/consistency/accuracy noun
    # verdicts and how/is consistent/accurate shapes about
    # supplied code fell through to generation, while
    # clarity/precision already reviewed. No code part
    # named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # the readability noun stay explain.
    assert detect_task("what is the availability of this code?") == TASK_REVIEW
    assert detect_task("what's the availability of this module?") == TASK_REVIEW
    assert detect_task("what is the consistency of this code?") == TASK_REVIEW
    assert (
        detect_task("what's the consistency of this function?")
        == TASK_REVIEW
    )
    assert detect_task("what is the accuracy of this code?") == TASK_REVIEW
    assert detect_task("what's the accuracy of this function?") == TASK_REVIEW
    assert detect_task("how consistent is this code?") == TASK_REVIEW
    assert detect_task("is this code consistent?") == TASK_REVIEW
    assert detect_task("is this function consistent?") == TASK_REVIEW
    assert detect_task("how accurate is this code?") == TASK_REVIEW
    assert detect_task("is this code accurate?") == TASK_REVIEW
    assert detect_task("is this function accurate?") == TASK_REVIEW
    assert detect_task("what is the availability of this water?") == TASK_GENERATE
    assert detect_task("what is the consistency of this bag?") == TASK_GENERATE
    assert detect_task("what is the accuracy of this water?") == TASK_GENERATE
    assert detect_task("how consistent is this water?") == TASK_GENERATE
    assert detect_task("is this water consistent?") == TASK_GENERATE
    assert detect_task("how accurate is this bag?") == TASK_GENERATE
    assert detect_task("is this bag accurate?") == TASK_GENERATE
    assert detect_task("write consistent code") == TASK_GENERATE
    assert detect_task("write code with high availability") == TASK_GENERATE
    assert detect_task("write code with high consistency") == TASK_GENERATE
    assert detect_task("write code with high accuracy") == TASK_GENERATE
    assert (
        detect_task(
            "do not check the consistency of this code, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("what is the precision of this code?") == TASK_REVIEW


def test_available_review():
    # Regression: how/is available shapes about supplied
    # code fell through to generation, while the
    # availability noun and how/is consistent already
    # reviewed. No code part named, a generation opener
    # and a negated form keep their readings; the
    # reusable property question and the readability
    # noun stay explain.
    assert detect_task("how available is this code?") == TASK_REVIEW
    assert detect_task("how available is this function?") == TASK_REVIEW
    assert detect_task("is this code available?") == TASK_REVIEW
    assert detect_task("is this function available?") == TASK_REVIEW
    assert detect_task("what is the availability of this code?") == TASK_REVIEW
    assert detect_task("how available is this water?") == TASK_GENERATE
    assert detect_task("is this bag available?") == TASK_GENERATE
    assert detect_task("write available code") == TASK_GENERATE
    assert detect_task("write code with high availability") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how available this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how consistent is this code?") == TASK_REVIEW


def test_integral_confidential_authentic_accountable_review():
    # Regression: how/is integral, confidential, authentic
    # and accountable shapes and the integrity,
    # confidentiality, authenticity, accountability and
    # nonrepudiation nouns about supplied code fell through
    # to generation, while availability/consistent already
    # reviewed. No code part named, a generation opener and
    # a negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in ("integral", "confidential", "authentic", "accountable"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in (
        "integrity",
        "confidentiality",
        "authenticity",
        "accountability",
        "nonrepudiation",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how integral is this water?") == TASK_GENERATE
    assert detect_task("is this bag confidential?") == TASK_GENERATE
    assert detect_task("what is the integrity of this bag?") == TASK_GENERATE
    assert detect_task("write integral code") == TASK_GENERATE
    assert detect_task("write code with high confidentiality") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how integral this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how available is this code?") == TASK_REVIEW


def test_private_anonymous_transparent_compliant_review():
    # Regression: how/is private, anonymous, transparent
    # and compliant shapes and the privacy, anonymity,
    # transparency and compliance nouns about supplied
    # code fell through to generation, while integral/
    # confidential already reviewed. No code part named,
    # a generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("private", "anonymous", "transparent", "compliant"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("privacy", "anonymity", "transparency", "compliance"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how private is this water?") == TASK_GENERATE
    assert detect_task("is this bag anonymous?") == TASK_GENERATE
    assert detect_task("what is the privacy of this bag?") == TASK_GENERATE
    assert detect_task("write private code") == TASK_GENERATE
    assert detect_task("write code with high privacy") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how private this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how integral is this code?") == TASK_REVIEW


def test_governed_assured_review():
    # Regression: how/is governed and assured shapes and
    # the governance and assurance nouns about supplied
    # code fell through to generation, while private/
    # compliant already reviewed. No code part named,
    # a generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("governed", "assured"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("governance", "assurance"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how governed is this water?") == TASK_GENERATE
    assert detect_task("is this bag assured?") == TASK_GENERATE
    assert detect_task("what is the governance of this bag?") == TASK_GENERATE
    assert detect_task("write governed code") == TASK_GENERATE
    assert detect_task("write code with high governance") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how governed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how private is this code?") == TASK_REVIEW


def test_stewarded_overseen_supervised_monitored_enforced_review():
    # Regression: how/is stewarded, overseen, supervised,
    # monitored and enforced shapes and the stewardship,
    # oversight, supervision, monitoring and enforcement
    # nouns about supplied code fell through to generation,
    # while governed/assured already reviewed. No code part
    # named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("stewarded", "overseen", "supervised", "monitored", "enforced"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("stewardship", "oversight", "supervision", "monitoring", "enforcement"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how stewarded is this water?") == TASK_GENERATE
    assert detect_task("is this bag enforced?") == TASK_GENERATE
    assert detect_task("what is the oversight of this bag?") == TASK_GENERATE
    assert detect_task("write monitored code") == TASK_GENERATE
    assert detect_task("write code with high enforcement") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how stewarded this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how governed is this code?") == TASK_REVIEW


def test_custodial_guarded_administered_managed_controlled_regulated_adopted_review():
    # Regression: how/is custodial, guarded, administered,
    # managed, controlled, regulated and adopted shapes and
    # the custody, guardianship, administration, management,
    # control, regulation and policy nouns about supplied
    # code fell through to generation, while stewarded/
    # enforced already reviewed. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("custodial", "guarded", "administered", "managed", "controlled", "regulated", "adopted"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("custody", "guardianship", "administration", "management", "control", "regulation", "policy"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how custodial is this water?") == TASK_GENERATE
    assert detect_task("is this bag adopted?") == TASK_GENERATE
    assert detect_task("what is the custody of this bag?") == TASK_GENERATE
    assert detect_task("write custodial code") == TASK_GENERATE
    assert detect_task("write code with high custody") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how custodial this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how stewarded is this code?") == TASK_REVIEW


def test_owned_possessed_tenured_held_retained_preserved_safeguarded_protected_review():
    # Regression: how/is owned, possessed, tenured, held,
    # retained, preserved, safeguarded and protected shapes
    # and the ownership, possession, tenure, holding,
    # retention, preservation, safeguarding and protection
    # nouns about supplied code fell through to generation,
    # while custodial/adopted already reviewed. No code part
    # named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("owned", "possessed", "tenured", "held", "retained", "preserved", "safeguarded", "protected"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("ownership", "possession", "tenure", "holding", "retention", "preservation", "safeguarding", "protection"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how owned is this water?") == TASK_GENERATE
    assert detect_task("is this bag protected?") == TASK_GENERATE
    assert detect_task("what is the ownership of this bag?") == TASK_GENERATE
    assert detect_task("write owned code") == TASK_GENERATE
    assert detect_task("write code with high ownership") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how owned this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how custodial is this code?") == TASK_REVIEW


def test_entitled_accessed_authorized_permitted_licensed_approved_consented_sanctioned_review():
    # Regression: how/is entitled, accessed, authorized,
    # permitted, licensed, approved, consented and sanctioned
    # shapes and the entitlement, access, authorization,
    # permission, licensing, approval, consent and sanction
    # nouns about supplied code fell through to generation,
    # while owned/protected already reviewed. No code part
    # named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("entitled", "accessed", "authorized", "permitted", "licensed", "approved", "consented", "sanctioned"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("entitlement", "access", "authorization", "permission", "licensing", "approval", "consent", "sanction"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how entitled is this water?") == TASK_GENERATE
    assert detect_task("is this bag sanctioned?") == TASK_GENERATE
    assert detect_task("what is the entitlement of this bag?") == TASK_GENERATE
    assert detect_task("write entitled code") == TASK_GENERATE
    assert detect_task("write code with high entitlement") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how entitled this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how owned is this code?") == TASK_REVIEW


def test_authenticated_identified_verified_validated_attested_certified_accredited_endorsed_review():
    # Regression: how/is authenticated, identified, verified,
    # validated, attested, certified, accredited and endorsed
    # shapes and the authentication, identification,
    # verification, validation, attestation, certification,
    # accreditation and endorsement nouns about supplied code
    # fell through to generation, while entitled/sanctioned
    # already reviewed. No code part named, a generation
    # opener and a negated form keep their readings; the
    # reusable property question and readability noun stay
    # explain.
    for adj in ("authenticated", "identified", "verified", "validated", "attested", "certified", "accredited", "endorsed"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("authentication", "identification", "verification", "validation", "attestation", "certification", "accreditation", "endorsement"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how authenticated is this water?") == TASK_GENERATE
    assert detect_task("is this bag endorsed?") == TASK_GENERATE
    assert detect_task("what is the authentication of this bag?") == TASK_GENERATE
    assert detect_task("write authenticated code") == TASK_GENERATE
    assert detect_task("write code with high authentication") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how authenticated this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how entitled is this code?") == TASK_REVIEW


def test_recognized_accepted_admitted_enrolled_registered_affiliated_associated_review():
    # Regression: how/is recognized, accepted, admitted,
    # enrolled, registered, affiliated and associated shapes
    # and the recognition, acceptance, admission, enrollment,
    # registration, membership, affiliation and association
    # nouns about supplied code fell through to generation,
    # while authenticated/endorsed already reviewed. No code
    # part named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("recognized", "accepted", "admitted", "enrolled", "registered", "affiliated", "associated"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("recognition", "acceptance", "admission", "enrollment", "registration", "membership", "affiliation", "association"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how recognized is this water?") == TASK_GENERATE
    assert detect_task("is this bag associated?") == TASK_GENERATE
    assert detect_task("what is the recognition of this bag?") == TASK_GENERATE
    assert detect_task("write recognized code") == TASK_GENERATE
    assert detect_task("write code with high recognition") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how recognized this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how authenticated is this code?") == TASK_REVIEW


def test_included_integrated_incorporated_unified_consolidated_amalgamated_merged_combined_review():
    # Regression: how/is included, integrated, incorporated,
    # unified, consolidated, amalgamated, merged and combined
    # shapes and the inclusion, integration, incorporation,
    # unification, consolidation, amalgamation, merger and
    # combination nouns about supplied code fell through to
    # generation, while recognized/associated already
    # reviewed. No code part named, a generation opener and
    # a negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in ("included", "integrated", "incorporated", "unified", "consolidated", "amalgamated", "merged", "combined"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("inclusion", "integration", "incorporation", "unification", "consolidation", "amalgamation", "merger", "combination"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how included is this water?") == TASK_GENERATE
    assert detect_task("is this bag combined?") == TASK_GENERATE
    assert detect_task("what is the inclusion of this bag?") == TASK_GENERATE
    assert detect_task("write included code") == TASK_GENERATE
    assert detect_task("write code with high inclusion") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how included this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how recognized is this code?") == TASK_REVIEW

def test_participating_engaged_involved_contributing_collaborating_cooperating_coordinating_interacting_review():
    # Regression: how/is participating, engaged, involved,
    # contributing, collaborating, cooperating, coordinating
    # and interacting shapes and the participation,
    # engagement, involvement, contribution, collaboration,
    # cooperation, coordination and interaction nouns about
    # supplied code fell through to generation, while
    # included/combined already reviewed. No code part named,
    # a generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("participating", "engaged", "involved", "contributing", "collaborating", "cooperating", "coordinating", "interacting"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("participation", "engagement", "involvement", "contribution", "collaboration", "cooperation", "coordination", "interaction"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how participating is this water?") == TASK_GENERATE
    assert detect_task("is this bag interacting?") == TASK_GENERATE
    assert detect_task("what is the participation of this bag?") == TASK_GENERATE
    assert detect_task("write participating code") == TASK_GENERATE
    assert detect_task("write code with high participation") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how participating this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how included is this code?") == TASK_REVIEW

def test_communicating_connected_contacting_dialoguing_discussing_conversing_corresponding_messaging_review():
    # Regression: how/is communicating, connected,
    # contacting, dialoguing, discussing, conversing,
    # corresponding and messaging shapes and the
    # communication, connection, contact, dialogue,
    # discussion, conversation, correspondence and
    # messaging nouns about supplied code fell through to
    # generation, while participating/interacting already
    # reviewed. No code part named, a generation opener
    # and a negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in ("communicating", "connected", "contacting", "dialoguing", "discussing", "conversing", "corresponding", "messaging"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("communication", "connection", "contact", "dialogue", "discussion", "conversation", "correspondence", "messaging"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how communicating is this water?") == TASK_GENERATE
    assert detect_task("is this bag messaging?") == TASK_GENERATE
    assert detect_task("what is the communication of this bag?") == TASK_GENERATE
    assert detect_task("write communicating code") == TASK_GENERATE
    assert detect_task("write code with high communication") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how communicating this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how participating is this code?") == TASK_REVIEW

def test_exchanging_transmitting_receiving_delivering_dispatching_acknowledging_responding_review():
    # Regression: how/is exchanging, transmitting,
    # receiving, delivering, dispatching, acknowledging
    # and responding shapes and the exchange,
    # transmission, reception, delivery, dispatch,
    # receipt, acknowledgement and response nouns about
    # supplied code fell through to generation, while
    # communicating/messaging already reviewed. No code
    # part named, a generation opener and a negated form
    # keep their readings; the reusable property question
    # and readability noun stay explain.
    for adj in ("exchanging", "transmitting", "receiving", "delivering", "dispatching", "acknowledging", "responding"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("exchange", "transmission", "reception", "delivery", "dispatch", "receipt", "acknowledgement", "response"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how exchanging is this water?") == TASK_GENERATE
    assert detect_task("is this bag responding?") == TASK_GENERATE
    assert detect_task("what is the exchange of this bag?") == TASK_GENERATE
    assert detect_task("write exchanging code") == TASK_GENERATE
    assert detect_task("write code with high exchange") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how exchanging this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how communicating is this code?") == TASK_REVIEW

def test_outreaching_notifying_alerting_broadcasting_publishing_announcing_declaring_stating_review():
    # Regression: how/is outreaching, notifying,
    # alerting, broadcasting, publishing, announcing,
    # declaring and stating shapes and the outreach,
    # notification, alerting, broadcast, publication,
    # announcement, declaration and statement nouns about
    # supplied code fell through to generation, while
    # exchanging/responding already reviewed. No code
    # part named, a generation opener and a negated form
    # keep their readings; the reusable property question
    # and readability noun stay explain.
    for adj in ("outreaching", "notifying", "alerting", "broadcasting", "publishing", "announcing", "declaring", "stating"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("outreach", "notification", "alerting", "broadcast", "publication", "announcement", "declaration", "statement"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how outreaching is this water?") == TASK_GENERATE
    assert detect_task("is this bag stating?") == TASK_GENERATE
    assert detect_task("what is the outreach of this bag?") == TASK_GENERATE
    assert detect_task("write outreaching code") == TASK_GENERATE
    assert detect_task("write code with high outreach") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how outreaching this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how exchanging is this code?") == TASK_REVIEW

def test_briefing_reporting_noting_updating_advising_review():
    # Regression: how/is briefing, reporting, noting,
    # updating and advising shapes and the briefing,
    # summary, report, memo, note, update, advisory and
    # bulletin nouns about supplied code fell through to
    # generation, while outreaching/stating already
    # reviewed. No code part named, a generation opener
    # and a negated form keep their readings; summarizing,
    # the reusable property question and readability noun
    # stay explain.
    for adj in ("briefing", "reporting", "noting", "updating", "advising"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("briefing", "summary", "report", "memo", "note", "update", "advisory", "bulletin"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how briefing is this water?") == TASK_GENERATE
    assert detect_task("is this bag advising?") == TASK_GENERATE
    assert detect_task("what is the briefing of this bag?") == TASK_GENERATE
    assert detect_task("write briefing code") == TASK_GENERATE
    assert detect_task("write code with high briefing") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how briefing this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how outreaching is this code?") == TASK_REVIEW

def test_circulating_journaling_logging_recording_archiving_filing_review():
    # Regression: how/is circulating, journaling, logging,
    # recording, archiving and filing shapes and the
    # circular, newsletter, digest, journal, log, record,
    # archive and file nouns about supplied code fell
    # through to generation, while briefing/advising
    # already reviewed. Digesting is deliberately left
    # out: like summarizing it can ask for a digest of
    # the code, an explanation, so it stays generate in
    # the how/is shape and summarizing stays explain.
    # No code part named, a generation opener and a
    # negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in ("circulating", "journaling", "logging", "recording", "archiving", "filing"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("circular", "newsletter", "digest", "journal", "log", "record", "archive", "file"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how circulating is this water?") == TASK_GENERATE
    assert detect_task("is this bag filing?") == TASK_GENERATE
    assert detect_task("what is the circular of this bag?") == TASK_GENERATE
    assert detect_task("write circulating code") == TASK_GENERATE
    assert detect_task("write code with high circulating") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how circulating this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how digesting is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("what logging does this code do?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how briefing is this code?") == TASK_REVIEW

def test_registering_indexing_cataloguing_inventorying_rostering_review():
    # Regression: how/is registering, indexing, cataloguing,
    # inventorying and rostering shapes and the register,
    # ledger, index, catalogue, inventory, directory and
    # roster nouns about supplied code fell through to
    # generation, while filing/archiving already reviewed.
    # Listing is deliberately left out: like digesting it
    # can ask for a listing of the code, an explanation, so
    # it stays generate in the how/is and noun shapes and
    # summarizing stays explain. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("registering", "indexing", "cataloguing", "inventorying", "rostering"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in ("register", "ledger", "index", "catalogue", "inventory", "directory", "roster"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how registering is this water?") == TASK_GENERATE
    assert detect_task("is this bag rostering?") == TASK_GENERATE
    assert detect_task("what is the register of this bag?") == TASK_GENERATE
    assert detect_task("write registering code") == TASK_GENERATE
    assert detect_task("write code with high registering") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how registering this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how listing is this code?") == TASK_GENERATE
    assert detect_task("what is the listing of this code?") == TASK_GENERATE
    assert detect_task("how digesting is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how filing is this code?") == TASK_REVIEW

def test_scheduling_tabulating_charting_review():
    # Regression: how/is scheduling, tabulating and charting
    # shapes and the schedule, timetable, calendar, agenda,
    # itinerary, table, chart and graph nouns about supplied
    # code fell through to generation, while rostering
    # already reviewed. Mapping and the map, plan, diagram
    # and figure nouns are deliberately left out: like
    # listing they can ask for a mapping, map, plan, diagram
    # or figure of the code, an explanation, so they stay
    # generate and summarizing stays explain. No code part
    # named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("scheduling", "tabulating", "charting"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    for noun in (
        "schedule", "timetable", "calendar", "agenda",
        "itinerary", "table", "chart", "graph",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_REVIEW
        assert detect_task(f"what's the {noun} of this function?") == TASK_REVIEW
    assert detect_task("how scheduling is this water?") == TASK_GENERATE
    assert detect_task("is this bag charting?") == TASK_GENERATE
    assert detect_task("what is the schedule of this bag?") == TASK_GENERATE
    assert detect_task("write scheduling code") == TASK_GENERATE
    assert detect_task("write code with high scheduling") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how scheduling this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how mapping is this code?") == TASK_GENERATE
    for noun in ("map", "plan", "diagram", "figure"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how listing is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how rostering is this code?") == TASK_REVIEW

def test_graphing_plotting_review():
    # Regression: how/is graphing and plotting shapes and
    # the plot noun about supplied code fell through to
    # generation, while charting and the graph noun already
    # reviewed. Planning, mapping, diagramming, sketching,
    # drawing, illustrating and outlining, and the map,
    # plan, diagram, figure, sketch, drawing, illustration,
    # blueprint, outline and layout nouns are deliberately
    # left out: like listing they can ask for a plan,
    # mapping, diagram, sketch, drawing, illustration,
    # outline, map, figure, blueprint or layout of the
    # code, an explanation, so they stay generate and
    # summarizing stays explain. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in ("graphing", "plotting"):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("what is the plot of this code?") == TASK_REVIEW
    assert detect_task("what's the plot of this function?") == TASK_REVIEW
    assert detect_task("how graphing is this water?") == TASK_GENERATE
    assert detect_task("is this bag plotting?") == TASK_GENERATE
    assert detect_task("what is the plot of this bag?") == TASK_GENERATE
    assert detect_task("write graphing code") == TASK_GENERATE
    assert detect_task("write code with high graphing") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how graphing this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in (
        "planning", "mapping", "diagramming", "sketching",
        "drawing", "illustrating", "outlining",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in (
        "map", "plan", "diagram", "figure", "sketch",
        "drawing", "illustration", "blueprint", "outline",
        "layout",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how listing is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how charting is this code?") == TASK_REVIEW


def test_well_drafted_designed_modelled_review():
    # Regression: how/is well-drafted, well-designed and
    # well-modelled/modeled assessment shapes about supplied
    # code fell through to generation. Drafting, designing
    # and modelling themselves, and the template and pattern
    # nouns, are deliberately left out: they can ask for a
    # draft, design, model or template of the code, an
    # explanation, and the pattern question already
    # explains, so they stay generate/explain and summarizing
    # stays explain. No code part named, a generation opener
    # and a negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in (
        "well-drafted", "well drafted", "well-designed",
        "well designed", "well-modelled", "well modelled",
        "well-modeled", "well modeled",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-designed is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-drafted?") == TASK_GENERATE
    assert detect_task("write well-designed code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-designed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in ("drafting", "designing", "modelling", "modeling"):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in ("template", "draft", "design", "model"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("what pattern does this code use?") == TASK_EXPLAIN
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how graphing is this code?") == TASK_REVIEW


def test_well_structured_written_organized_review():
    # Regression: how/is well-structured, well-written and
    # well-organized/organised assessment shapes about
    # supplied code fell through to generation. Structuring,
    # writing and organizing/organising themselves, and the
    # structure, writing and organization/organisation
    # nouns, are deliberately left out: they can ask for the
    # structure, writing or organization of the code, an
    # explanation, so they stay generate. Well-documented
    # and well-tested are excluded in both spellings: the
    # spaced forms are established explain property
    # questions, so they stay explain/generate rather than
    # flipping to the quality verdict, and summarizing stays
    # explain. No code part named, a generation opener and a
    # negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in (
        "well-structured", "well structured", "well-written",
        "well written", "well-organized", "well organized",
        "well-organised", "well organised",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-structured is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-written?") == TASK_GENERATE
    assert detect_task("write well-organized code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-structured this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in ("structuring", "writing", "organizing", "organising"):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in ("structure", "writing", "organization", "organisation"):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    for adj in ("well documented", "well tested"):
        assert detect_task(f"how {adj} is this code?") == TASK_EXPLAIN
        assert detect_task(f"is this code {adj}?") == TASK_EXPLAIN
    for adj in ("well-documented", "well-tested"):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code {adj}?") == TASK_EXPLAIN
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-designed is this code?") == TASK_REVIEW


def test_well_maintained_commented_factored_abstracted_encapsulated_architected_engineered_crafted_built_formed_review():
    # Regression: how/is well-maintained, well-commented,
    # well-factored, well-abstracted, well-encapsulated,
    # well-architected, well-engineered, well-crafted,
    # well-built and well-formed assessment shapes about
    # supplied code fell through to generation. Their gerunds
    # and nouns are deliberately left out: they can ask for
    # that aspect of the code, an explanation, so they stay
    # generate (commenting/comment already review on their
    # own). Well-optimized/optimised is excluded: the bare
    # optimized/optimised assessment already reviews in the
    # is-form while the how-form generates, so the pair stays
    # ambiguous. No code part named, a generation opener and
    # a negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in (
        "well-maintained", "well maintained", "well-commented",
        "well commented", "well-factored", "well factored",
        "well-abstracted", "well abstracted",
        "well-encapsulated", "well encapsulated",
        "well-architected", "well architected",
        "well-engineered", "well engineered", "well-crafted",
        "well crafted", "well-built", "well built",
        "well-formed", "well formed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-maintained is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-built?") == TASK_GENERATE
    assert detect_task("write well-maintained code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-maintained this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in (
        "maintaining", "factoring", "abstracting",
        "encapsulating", "architecting", "engineering",
        "crafting", "building", "forming",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in (
        "maintenance", "factor", "abstraction", "encapsulation",
        "architecture", "engineering", "craft", "build", "form",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    for adj in ("well-optimized", "well optimized",
                "well-optimised", "well optimised"):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-structured is this code?") == TASK_REVIEW


def test_well_tuned_calibrated_balanced_separated_isolated_defined_specified_typed_scoped_layered_review():
    # Regression: how/is well-tuned, well-calibrated,
    # well-balanced, well-separated, well-isolated,
    # well-defined, well-specified, well-typed, well-scoped
    # and well-layered assessment shapes about supplied code
    # fell through to generation. Probing showed no ambiguous
    # split: every how/is form generated, unlike the excluded
    # well-optimized/optimised pair. Their gerunds and nouns
    # are deliberately left out: they can ask for that aspect
    # of the code, an explanation, so they stay generate. No
    # code part named, a generation opener and a negated form
    # keep their readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-tuned", "well tuned", "well-calibrated",
        "well calibrated", "well-balanced", "well balanced",
        "well-separated", "well separated", "well-isolated",
        "well isolated", "well-defined", "well defined",
        "well-specified", "well specified", "well-typed",
        "well typed", "well-scoped", "well scoped",
        "well-layered", "well layered",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-tuned is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-layered?") == TASK_GENERATE
    assert detect_task("write well-tuned code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-tuned this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in (
        "tuning", "calibrating", "balancing", "separating",
        "isolating", "defining", "specifying", "typing",
        "scoping", "layering",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in (
        "tuning", "calibration", "balance", "separation",
        "isolation", "definition", "specification", "type",
        "scope", "layer",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    for adj in ("well-optimized", "well optimized",
                "well-optimised", "well optimised"):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-maintained is this code?") == TASK_REVIEW


def test_well_named_ordered_placed_positioned_aligned_matched_suited_fitted_composed_assembled_review():
    # Regression: how/is well-named, well-ordered,
    # well-placed, well-positioned, well-aligned,
    # well-matched, well-suited, well-fitted, well-composed
    # and well-assembled assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, unlike
    # the excluded well-optimized/optimised pair. Their
    # gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so
    # they stay generate. No code part named, a generation
    # opener and a negated form keep their readings; the
    # reusable property question and readability noun stay
    # explain.
    for adj in (
        "well-named", "well named", "well-ordered",
        "well ordered", "well-placed", "well placed",
        "well-positioned", "well positioned", "well-aligned",
        "well aligned", "well-matched", "well matched",
        "well-suited", "well suited", "well-fitted",
        "well fitted", "well-composed", "well composed",
        "well-assembled", "well assembled",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-named is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-assembled?") == TASK_GENERATE
    assert detect_task("write well-named code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-named this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in (
        "naming", "ordering", "placing", "positioning",
        "aligning", "matching", "suiting", "fitting",
        "composing", "assembling",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in (
        "name", "order", "place", "position", "alignment",
        "match", "suit", "fit", "composition", "assembly",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-tuned is this code?") == TASK_REVIEW


def test_well_grouped_arranged_classed_sorted_categorized_clustered_divided_segmented_review():
    # Regression: how/is well-grouped, well-arranged,
    # well-classed, well-sorted, well-categorized/
    # categorised, well-clustered, well-divided and
    # well-segmented assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, unlike
    # the excluded well-optimized/optimised pair. Their
    # gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so
    # they stay generate. No code part named, a generation
    # opener and a negated form keep their readings; the
    # reusable property question and readability noun stay
    # explain.
    for adj in (
        "well-grouped", "well grouped", "well-arranged",
        "well arranged", "well-classed", "well classed",
        "well-sorted", "well sorted", "well-categorized",
        "well categorized", "well-categorised",
        "well categorised", "well-clustered",
        "well clustered", "well-divided", "well divided",
        "well-segmented", "well segmented",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-grouped is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-arranged?") == TASK_GENERATE
    assert detect_task("write well-grouped code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-grouped this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in (
        "grouping", "arranging", "classing", "sorting",
        "categorizing", "categorising", "clustering",
        "dividing", "segmenting",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in (
        "group", "arrangement", "class", "sort", "category",
        "cluster", "division", "segment",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-named is this code?") == TASK_REVIEW


def test_well_batched_partitioned_apportioned_review():
    # Regression: how/is well-batched, well-partitioned
    # and well-apportioned assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, unlike
    # the excluded well-optimized/optimised pair. Their
    # gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so
    # they stay generate. No code part named, a generation
    # opener and a negated form keep their readings; the
    # reusable property question and readability noun stay
    # explain.
    for adj in (
        "well-batched", "well batched",
        "well-partitioned", "well partitioned",
        "well-apportioned", "well apportioned",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-batched is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-partitioned?") == TASK_GENERATE
    assert detect_task("write well-apportioned code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-batched this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in (
        "batching", "partitioning", "apportioning",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in (
        "batch", "partition", "apportionment",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-grouped is this code?") == TASK_REVIEW


def test_well_allocated_distributed_shared_review():
    # Regression: how/is well-allocated, well-distributed
    # and well-shared assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, unlike
    # the excluded well-optimized/optimised pair. Their
    # gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so
    # they stay generate. No code part named, a generation
    # opener and a negated form keep their readings; the
    # reusable property question and readability noun stay
    # explain.
    for adj in (
        "well-allocated", "well allocated",
        "well-distributed", "well distributed",
        "well-shared", "well shared",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-allocated is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-distributed?") == TASK_GENERATE
    assert detect_task("write well-shared code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-allocated this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in (
        "allocating", "distributing", "sharing",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in (
        "allocation", "distribution", "share",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-batched is this code?") == TASK_REVIEW


def test_well_proportioned_scaled_review():
    # Regression: how/is well-proportioned and
    # well-scaled assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, unlike
    # the excluded well-optimized/optimised pair. Their
    # gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so
    # they stay generate. No code part named, a generation
    # opener and a negated form keep their readings; the
    # reusable property question and readability noun stay
    # explain.
    for adj in (
        "well-proportioned", "well proportioned",
        "well-scaled", "well scaled",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-proportioned is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-scaled?") == TASK_GENERATE
    assert detect_task("write well-scaled code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-proportioned this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for adj in (
        "proportioning", "scaling",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_GENERATE
    for noun in (
        "proportion", "scale",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-allocated is this code?") == TASK_REVIEW


def test_well_decoupled_modularized_review():
    # Regression: how/is well-decoupled and
    # well-modularized/well-modularised assessment shapes
    # about supplied code fell through to generation.
    # Probing showed no ambiguous split: every how/is
    # form generated, unlike the excluded
    # well-optimized/optimised pair, and the also-clean
    # well-tested/well-documented pairs were excluded
    # for their how/is split. Their gerunds are
    # deliberately left out: they can ask for that aspect
    # of the code, an explanation, so they stay generate.
    # The modularity noun already reads review, so it
    # keeps that reading; the decoupling noun stays
    # generate. No code part named, a generation opener
    # and a negated form keep their readings; the
    # reusable property question and readability noun stay
    # explain.
    for adj in (
        "well-decoupled", "well decoupled",
        "well-modularized", "well modularized",
        "well-modularised", "well modularised",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-decoupled is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-modularized?") == TASK_GENERATE
    assert detect_task("write well-decoupled code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-decoupled this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "decoupling", "modularizing",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    assert detect_task("what is the decoupling of this code?") == TASK_GENERATE
    assert detect_task("what is the modularity of this code?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-proportioned is this code?") == TASK_REVIEW


def test_well_formatted_indented_spaced_review():
    # Regression: how/is well-formatted, well-indented
    # and well-spaced assessment shapes about supplied
    # code fell through to generation. Probing showed
    # no ambiguous split: every how/is form generated,
    # unlike the excluded well-optimized/optimised
    # pair. Their gerunds (formatting, indenting,
    # spacing) and nouns (format, formatting,
    # indentation, spacing) are deliberately left out:
    # they can ask for that aspect of the code, an
    # explanation, so they stay generate. No code part
    # named, a generation opener and a negated form
    # keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-formatted", "well formatted",
        "well-indented", "well indented",
        "well-spaced", "well spaced",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-formatted is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-indented?") == TASK_GENERATE
    assert detect_task("write well-spaced code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-formatted this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "formatting", "indenting", "spacing",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "format", "formatting", "indentation", "spacing",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-decoupled is this code?") == TASK_REVIEW


def test_well_polished_refined_review():
    # Regression: how/is well-polished and well-refined
    # assessment shapes about supplied code fell through
    # to generation. Probing showed no ambiguous split:
    # every how/is form generated, unlike the excluded
    # well-optimized/optimised pair, the well-annotated
    # and well-simplified pairs (gerunds already review)
    # and the well-verified/well-validated pairs (is-form
    # already reviews while how-form generates). Their
    # gerunds (polishing, refining) and nouns (polish,
    # refinement) are deliberately left out: they can
    # ask for that aspect of the code, an explanation,
    # so they stay generate. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-polished", "well polished",
        "well-refined", "well refined",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-polished is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-refined?") == TASK_GENERATE
    assert detect_task("write well-polished code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-refined this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "polishing", "refining",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "polish", "refinement",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-formatted is this code?") == TASK_REVIEW


def test_well_streamlined_labelled_covered_sequenced_honed_review():
    # Regression: how/is well-streamlined, well-labelled,
    # well-covered, well-sequenced and well-honed
    # assessment shapes about supplied code fell through
    # to generation. Probing showed no ambiguous split:
    # every how/is form generated, unlike the excluded
    # well-annotated and well-simplified pairs (gerunds
    # already review) and the well-verified/well-validated
    # pairs (is-form already reviews while how-form
    # generates). Their gerunds (streamlining, labelling,
    # covering, sequencing, honing) and nouns (streamline,
    # label, coverage, sequence, hone) are deliberately
    # left out: they can ask for that aspect of the code,
    # an explanation, so they stay generate. No code part
    # named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-streamlined", "well streamlined",
        "well-labelled", "well labelled",
        "well-labeled", "well labeled",
        "well-covered", "well covered",
        "well-sequenced", "well sequenced",
        "well-honed", "well honed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-streamlined is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-honed?") == TASK_GENERATE
    assert detect_task("write well-covered code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-sequenced this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "streamlining", "labelling", "labeling",
        "covering", "sequencing", "honing",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "streamline", "label", "coverage", "sequence", "hone",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-polished is this code?") == TASK_REVIEW


def test_well_planned_rounded_thought_out_behaved_curated_review():
    # Regression: how/is well-planned, well-rounded,
    # well-thought-out, well-behaved and well-curated
    # assessment shapes about supplied code fell through
    # to generation. Probing showed no ambiguous split:
    # every how/is form generated, unlike the excluded
    # well-tested and well-documented pairs (is-form
    # already explains while how-form generates) and
    # the well-secured, well-reviewed, well-audited,
    # well-checked, well-inspected and well-examined
    # pairs (gerunds already review). Their gerunds
    # (planning, rounding, thinking, behaving,
    # curating) and nouns (plan, roundness, thought,
    # behaviour, curation) are deliberately left out:
    # they can ask for that aspect of the code, an
    # explanation, so they stay generate. No code part
    # named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-planned", "well planned",
        "well-rounded", "well rounded",
        "well-thought-out", "well thought-out",
        "well-behaved", "well behaved",
        "well-curated", "well curated",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-planned is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-curated?") == TASK_GENERATE
    assert detect_task("write well-rounded code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-planned this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "planning", "rounding", "thinking", "behaving",
        "curating",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "plan", "roundness", "thought", "behaviour", "curation",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-streamlined is this code?") == TASK_REVIEW


def test_well_reasoned_argued_supported_grounded_established_review():
    # Regression: how/is well-reasoned, well-argued,
    # well-supported, well-grounded and well-established
    # assessment shapes about supplied code fell through
    # to generation. Probing showed no ambiguous split:
    # every how/is form generated, unlike the excluded
    # well-tested and well-documented pairs (is-form
    # already explains while how-form generates), the
    # well-secured, well-reviewed, well-audited,
    # well-checked, well-inspected and well-examined
    # pairs (gerunds already review) and the
    # well-received pair probed this run (its gerund,
    # receiving, already reviews). Their gerunds
    # (reasoning, arguing, supporting, grounding,
    # establishing) and nouns (reason, argument,
    # support, ground, establishment) are deliberately
    # left out: they can ask for that aspect of the
    # code, an explanation, so they stay generate. No
    # code part named, a generation opener and a negated
    # form keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-reasoned", "well reasoned",
        "well-argued", "well argued",
        "well-supported", "well supported",
        "well-grounded", "well grounded",
        "well-established", "well established",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-reasoned is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-established?") == TASK_GENERATE
    assert detect_task("write well-argued code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-reasoned this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "reasoning", "arguing", "supporting", "grounding",
        "establishing",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "reason", "argument", "support", "ground",
        "establishment",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-planned is this code?") == TASK_REVIEW


def test_well_thought_chosen_considered_informed_judged_proven_regarded_timed_meant_run_known_executed_implemented_constructed_review():
    # Regression: how/is well-thought, well-chosen,
    # well-considered, well-informed, well-judged,
    # well-proven, well-regarded, well-timed, well-meant,
    # well-run, well-known, well-executed,
    # well-implemented and well-constructed assessment
    # shapes about supplied code fell through to
    # generation. Probing showed no ambiguous split:
    # every how/is form generated, unlike the excluded
    # well-tested and well-documented pairs (is-form
    # already explains while how-form generates), the
    # well-secured, well-reviewed, well-audited,
    # well-checked, well-inspected and well-examined
    # pairs (gerunds already review) and the
    # well-received pair probed earlier (its gerund,
    # receiving, already reviews). Their gerunds
    # (thinking, choosing, considering, informing,
    # judging, proving, regarding, timing, meaning,
    # running, knowing, executing, implementing,
    # constructing) and nouns (thought, choice,
    # consideration, information, judgement, proof,
    # regard, timing, meaning, run, knowledge,
    # execution, implementation, construction) are
    # deliberately left out: they can ask for that
    # aspect of the code, an explanation, so they stay
    # generate. No code part named, a generation opener
    # and a negated form keep their readings; the
    # reusable property question and readability noun
    # stay explain.
    for adj in (
        "well-thought", "well thought",
        "well-chosen", "well chosen",
        "well-considered", "well considered",
        "well-informed", "well informed",
        "well-judged", "well judged",
        "well-proven", "well proven",
        "well-regarded", "well regarded",
        "well-timed", "well timed",
        "well-meant", "well meant",
        "well-run", "well run",
        "well-known", "well known",
        "well-executed", "well executed",
        "well-implemented", "well implemented",
        "well-constructed", "well constructed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-thought is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-known?") == TASK_GENERATE
    assert detect_task("write well-chosen code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-considered this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "thinking", "choosing", "considering", "informing",
        "judging", "proving", "regarding", "timing",
        "meaning", "running", "knowing", "executing",
        "implementing", "constructing",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "thought", "choice", "consideration", "information",
        "judgement", "proof", "regard", "timing", "meaning",
        "run", "knowledge", "execution", "implementation",
        "construction",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-reasoned is this code?") == TASK_REVIEW


def test_well_conceived_founded_justified_substantiated_evidenced_deliberated_weighed_intentioned_motivated_aimed_defended_targeted_focused_focussed_articulated_expressed_presented_illustrated_demonstrated_phrased_worded_shaped_review():
    # Regression: how/is well-conceived, well-founded,
    # well-justified, well-substantiated, well-evidenced,
    # well-deliberated, well-weighed, well-intentioned,
    # well-motivated, well-aimed, well-defended,
    # well-targeted, well-focused/focussed,
    # well-articulated, well-expressed, well-presented,
    # well-illustrated, well-demonstrated, well-phrased,
    # well-worded and well-shaped assessment shapes
    # about supplied code fell through to generation.
    # Probing showed no ambiguous split: every how/is
    # form generated, unlike the excluded well-tested
    # and well-documented pairs (is-form already
    # explains while how-form generates), the
    # well-secured, well-reviewed, well-audited,
    # well-checked, well-inspected and well-examined
    # pairs (gerunds already review) and the
    # well-received pair probed earlier (its gerund,
    # receiving, already reviews). Excluded this run:
    # well-described, whose gerund (describing)
    # already explains, and well-purposed, whose noun
    # (purpose) already explains, so both pairs stay
    # ambiguous rather than flipping. Their gerunds
    # (conceiving, founding, justifying,
    # substantiating, evidencing, deliberating,
    # weighing, intending, motivating, aiming,
    # defending, targeting, focusing, articulating,
    # expressing, presenting, illustrating,
    # demonstrating, phrasing, wording, shaping) and
    # nouns (conception, foundation, justification,
    # substantiation, evidence, deliberation, weight,
    # intention, motivation, aim, defence, target,
    # focus, articulation, expression, presentation,
    # illustration, demonstration, phrasing, wording,
    # shape) are deliberately left out: they can ask
    # for that aspect of the code, an explanation, so
    # they stay generate. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-conceived", "well conceived",
        "well-founded", "well founded",
        "well-justified", "well justified",
        "well-substantiated", "well substantiated",
        "well-evidenced", "well evidenced",
        "well-deliberated", "well deliberated",
        "well-weighed", "well weighed",
        "well-intentioned", "well intentioned",
        "well-motivated", "well motivated",
        "well-aimed", "well aimed",
        "well-defended", "well defended",
        "well-targeted", "well targeted",
        "well-focused", "well focused",
        "well-focussed", "well focussed",
        "well-articulated", "well articulated",
        "well-expressed", "well expressed",
        "well-presented", "well presented",
        "well-illustrated", "well illustrated",
        "well-demonstrated", "well demonstrated",
        "well-phrased", "well phrased",
        "well-worded", "well worded",
        "well-shaped", "well shaped",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-justified is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-shaped?") == TASK_GENERATE
    assert detect_task("write well-founded code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-conceived this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "conceiving", "founding", "justifying",
        "substantiating", "evidencing", "deliberating",
        "weighing", "intending", "motivating", "aiming",
        "defending", "targeting", "focusing",
        "articulating", "expressing", "presenting",
        "illustrating", "demonstrating", "phrasing",
        "wording", "shaping",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "conception", "foundation", "justification",
        "substantiation", "evidence", "deliberation",
        "weight", "intention", "motivation", "aim",
        "defence", "target", "focus", "articulation",
        "expression", "presentation", "illustration",
        "demonstration", "phrasing", "wording", "shape",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-thought is this code?") == TASK_REVIEW


def test_well_measured_weighted_reckoned_counted_gauged_appraised_review():
    # Regression: how/is well-measured, well-weighted,
    # well-reckoned, well-counted, well-gauged and
    # well-appraised assessment shapes about supplied
    # code fell through to generation. Probing showed
    # no ambiguous split: every how/is form generated,
    # unlike the excluded well-tested and
    # well-documented pairs (is-form already explains
    # while how-form generates), the well-secured,
    # well-reviewed, well-audited, well-checked,
    # well-inspected and well-examined pairs (gerunds
    # already review) and the well-received pair probed
    # earlier (its gerund, receiving, already reviews).
    # Their gerunds (measuring, weighing, reckoning,
    # counting, gauging, appraising) and nouns (measure,
    # weight, reckoning, count, gauge, appraisal) are
    # deliberately left out: they can ask for that
    # aspect of the code, an explanation, so they stay
    # generate. No code part named, a generation opener
    # and a negated form keep their readings; the
    # reusable property question and readability noun
    # stay explain.
    for adj in (
        "well-measured", "well measured",
        "well-weighted", "well weighted",
        "well-reckoned", "well reckoned",
        "well-counted", "well counted",
        "well-gauged", "well gauged",
        "well-appraised", "well appraised",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-measured is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-appraised?") == TASK_GENERATE
    assert detect_task("write well-counted code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-gauged this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "measuring", "weighing", "reckoning",
        "counting", "gauging", "appraising",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "measure", "weight", "reckoning",
        "count", "gauge", "appraisal",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-justified is this code?") == TASK_REVIEW


def test_well_paced_synchronized_orchestrated_choreographed_staged_review():
    # Regression: how/is well-paced, well-synchronized,
    # well-orchestrated, well-choreographed and
    # well-staged assessment shapes about supplied code
    # fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated,
    # unlike the excluded well-tested and
    # well-documented pairs (is-form already explains
    # while how-form generates), the well-secured,
    # well-reviewed, well-audited, well-checked,
    # well-inspected and well-examined pairs (gerunds
    # already review) and the well-coordinated pair
    # probed this run (its gerund, coordinating, and
    # noun, coordination, already review). Their
    # gerunds (pacing, synchronizing, orchestrating,
    # choreographing, staging) and nouns (pace,
    # synchronization, orchestration, choreography,
    # staging) are deliberately left out: they can ask
    # for that aspect of the code, an explanation, so
    # they stay generate. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-paced", "well paced",
        "well-synchronized", "well synchronized",
        "well-orchestrated", "well orchestrated",
        "well-choreographed", "well choreographed",
        "well-staged", "well staged",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("is this code well-coordinated?") == TASK_GENERATE
    assert detect_task("how well-paced is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-staged?") == TASK_GENERATE
    assert detect_task("write well-choreographed code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-orchestrated this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "pacing", "synchronizing", "orchestrating",
        "choreographing", "staging",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "pace", "synchronization", "orchestration",
        "choreography", "staging",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how coordinating is this code?") == TASK_REVIEW
    assert detect_task("what is the coordination of this code?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-appraised is this code?") == TASK_REVIEW


def test_well_accelerated_parallelized_vectorized_memoized_threaded_multithreaded_concurrent_pipelined_review():
    # Regression: how/is well-accelerated,
    # well-parallelized, well-vectorized, well-memoized,
    # well-threaded, well-multithreaded, well-concurrent
    # and well-pipelined assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated,
    # unlike the excluded well-optimized pair (its
    # is-form and gerund, optimizing, already review),
    # well-cached (its is-form already explains),
    # well-hardened (its gerund and noun, hardening,
    # already review), well-annotated (its gerund,
    # annotating, already reviews), well-explained
    # (its gerund, explaining, already explains) and
    # well-verified (its is-form and noun, verification,
    # already review). Their gerunds (accelerating,
    # parallelizing, vectorizing, memoizing, threading,
    # multithreading, pipelining) and nouns
    # (acceleration, parallelization, vectorization,
    # memoization, threading, multithreading,
    # concurrency, pipelining) are deliberately left
    # out: they can ask for that aspect of the code, an
    # explanation, so they stay generate. Well-concurrent
    # has no distinct gerund, so its noun (concurrency)
    # is the checked form. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-accelerated", "well accelerated",
        "well-parallelized", "well parallelized",
        "well-vectorized", "well vectorized",
        "well-memoized", "well memoized",
        "well-threaded", "well threaded",
        "well-multithreaded", "well multithreaded",
        "well-concurrent", "well concurrent",
        "well-pipelined", "well pipelined",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("is this code well-optimized?") == TASK_REVIEW
    assert detect_task("how optimizing is this code?") == TASK_REVIEW
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardening of this code?") == TASK_REVIEW
    assert detect_task("how annotating is this code?") == TASK_REVIEW
    assert detect_task("how explaining is this code?") == TASK_EXPLAIN
    assert detect_task("is this code well-verified?") == TASK_REVIEW
    assert detect_task("what is the verification of this code?") == TASK_REVIEW
    assert detect_task("how well-accelerated is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-pipelined?") == TASK_GENERATE
    assert detect_task("write well-vectorized code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-memoized this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "accelerating", "parallelizing", "vectorizing",
        "memoizing", "threading", "multithreading",
        "pipelining",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "acceleration", "parallelization", "vectorization",
        "memoization", "threading", "multithreading",
        "concurrency", "pipelining",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-staged is this code?") == TASK_REVIEW


def test_well_encrypted_sanitized_fortified_review():
    # Regression: how/is well-encrypted, well-sanitized
    # and well-fortified assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, and
    # their gerunds (encrypting, sanitizing, fortifying)
    # and nouns (encryption, sanitization/sanitisation,
    # fortification) are deliberately left out: they can
    # ask for that aspect of the code, an explanation,
    # so they stay generate. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-encrypted", "well encrypted",
        "well-sanitized", "well sanitized",
        "well-fortified", "well fortified",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-encrypted is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-fortified?") == TASK_GENERATE
    assert detect_task("write well-sanitized code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-encrypted this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "encrypting", "sanitizing", "fortifying",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "encryption", "sanitization", "sanitisation",
        "fortification",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-pipelined is this code?") == TASK_REVIEW


def test_well_automated_generalized_specialized_normalized_parameterized_review():
    # Regression: how/is well-automated, well-generalized,
    # well-specialized, well-normalized and
    # well-parameterized assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, and
    # their gerunds (automating, generalizing,
    # specializing, normalizing, parameterizing) and
    # nouns (automation, generalization, specialization,
    # normalization, parameterization) are deliberately
    # left out: they can ask for that aspect of the code,
    # an explanation, so they stay generate.
    # well-coordinated stays excluded, re-probed this
    # run: its gerund (coordinating) and noun
    # (coordination) already review. No code part named,
    # a generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-automated", "well automated",
        "well-generalized", "well generalized",
        "well-specialized", "well specialized",
        "well-normalized", "well normalized",
        "well-parameterized", "well parameterized",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-automated is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-normalized?") == TASK_GENERATE
    assert detect_task("write well-parameterized code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-generalized this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "automating", "generalizing", "specializing",
        "normalizing", "parameterizing",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "automation", "generalization", "specialization",
        "normalization", "parameterization",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how coordinating is this code?") == TASK_REVIEW
    assert detect_task("what is the coordination of this code?") == TASK_REVIEW
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-encrypted is this code?") == TASK_REVIEW


def test_well_compact_debounced_throttled_profiled_benchmarked_instrumented_queued_buffered_sharded_replicated_pooled_prioritized_compressed_minified_bundled_tree_shaken_lazy_loaded_prefetched_review():
    # Regression: how/is well-compact, well-debounced,
    # well-throttled, well-profiled, well-benchmarked,
    # well-instrumented, well-queued, well-buffered,
    # well-sharded, well-replicated, well-pooled,
    # well-prioritized, well-compressed, well-minified,
    # well-bundled, well-tree-shaken, well-lazy-loaded
    # and well-prefetched assessment shapes about
    # supplied code fell through to generation.
    # Probing showed no ambiguous split: every how/is
    # form generated, and their gerunds (compacting,
    # debouncing, throttling, profiling, benchmarking,
    # instrumenting, queueing, buffering, sharding,
    # replicating, pooling, prioritizing, compressing,
    # minifying, bundling, tree-shaking, lazy-loading,
    # prefetching) and nouns (compactness, debounce,
    # throttle, profiling, benchmark, instrumentation,
    # queue, buffer, sharding, replication, pool,
    # priority, compression, minification, bundle,
    # tree-shaking, lazy-loading, prefetch) are
    # deliberately left out: they can ask for that
    # aspect of the code, an explanation, so they stay
    # generate. well-coordinated stays excluded,
    # re-probed this run: its gerund (coordinating)
    # and noun (coordination) already review. No code
    # part named, a generation opener and a negated
    # form keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-compact", "well compact",
        "well-debounced", "well debounced",
        "well-throttled", "well throttled",
        "well-profiled", "well profiled",
        "well-benchmarked", "well benchmarked",
        "well-instrumented", "well instrumented",
        "well-queued", "well queued",
        "well-buffered", "well buffered",
        "well-sharded", "well sharded",
        "well-replicated", "well replicated",
        "well-pooled", "well pooled",
        "well-prioritized", "well prioritized",
        "well-compressed", "well compressed",
        "well-minified", "well minified",
        "well-bundled", "well bundled",
        "well-tree-shaken", "well tree-shaken",
        "well-lazy-loaded", "well lazy-loaded",
        "well-prefetched", "well prefetched",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-compact is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-prefetched?") == TASK_GENERATE
    assert detect_task("write well-bundled code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-compressed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "compacting", "debouncing", "throttling",
        "profiling", "benchmarking", "instrumenting",
        "queueing", "buffering", "sharding",
        "replicating", "pooling", "prioritizing",
        "compressing", "minifying", "bundling",
        "tree-shaking", "lazy-loading", "prefetching",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "compactness", "debounce", "throttle",
        "profiling", "benchmark", "instrumentation",
        "queue", "buffer", "sharding", "replication",
        "pool", "priority", "compression",
        "minification", "bundle", "tree-shaking",
        "lazy-loading", "prefetch",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how coordinating is this code?") == TASK_REVIEW
    assert detect_task("what is the coordination of this code?") == TASK_REVIEW
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-automated is this code?") == TASK_REVIEW


def test_well_traced_metered_sampled_paginated_retried_checkpointed_versioned_migrated_seeded_mocked_stubbed_fuzzed_linted_sandboxed_containerized_deployed_review():
    # Regression: how/is well-traced, well-metered,
    # well-sampled, well-paginated, well-retried,
    # well-checkpointed, well-versioned, well-migrated,
    # well-seeded, well-mocked, well-stubbed,
    # well-fuzzed, well-linted, well-sandboxed,
    # well-containerized and well-deployed assessment
    # shapes about supplied code fell through to
    # generation. Probing showed no ambiguous split:
    # every how/is form generated, and their gerunds
    # (tracing, metering, sampling, paginating,
    # retrying, checkpointing, versioning, migrating,
    # seeding, mocking, stubbing, fuzzing, linting,
    # sandboxing, containerizing, deploying) and nouns
    # (tracing, metering, sampling, pagination, retry,
    # checkpoint, versioning, migration, seeding,
    # mocking, stubbing, fuzzing, linting, sandboxing,
    # containerization, deployment) are deliberately
    # left out: they can ask for that aspect of the
    # code, an explanation, so they stay generate.
    # well-coordinated stays excluded, re-probed this
    # run: its gerund (coordinating) and noun
    # (coordination) already review. No code part
    # named, a generation opener and a negated form
    # keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-traced", "well traced",
        "well-metered", "well metered",
        "well-sampled", "well sampled",
        "well-paginated", "well paginated",
        "well-retried", "well retried",
        "well-checkpointed", "well checkpointed",
        "well-versioned", "well versioned",
        "well-migrated", "well migrated",
        "well-seeded", "well seeded",
        "well-mocked", "well mocked",
        "well-stubbed", "well stubbed",
        "well-fuzzed", "well fuzzed",
        "well-linted", "well linted",
        "well-sandboxed", "well sandboxed",
        "well-containerized", "well containerized",
        "well-deployed", "well deployed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-traced is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-deployed?") == TASK_GENERATE
    assert detect_task("write well-linted code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-migrated this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "tracing", "metering", "sampling", "paginating",
        "retrying", "checkpointing", "versioning",
        "migrating", "seeding", "mocking", "stubbing",
        "fuzzing", "linting", "sandboxing",
        "containerizing", "deploying",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "tracing", "metering", "sampling", "pagination",
        "retry", "checkpoint", "versioning", "migration",
        "seeding", "mocking", "stubbing", "fuzzing",
        "linting", "sandboxing", "containerization",
        "deployment",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how coordinating is this code?") == TASK_REVIEW
    assert detect_task("what is the coordination of this code?") == TASK_REVIEW
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-compact is this code?") == TASK_REVIEW


def test_well_patched_refactored_restored_recovered_backed_up_rolled_back_feature_flagged_rate_limited_load_balanced_canaried_failover_ready_backed_off_review():
    # Regression: how/is well-patched, well-refactored,
    # well-restored, well-recovered, well-backed-up,
    # well-rolled-back, well-feature-flagged,
    # well-rate-limited, well-load-balanced,
    # well-canaried, well-failover-ready and
    # well-backed-off assessment shapes about supplied
    # code fell through to generation. Probing showed
    # no ambiguous split: every how/is form generated,
    # and their gerunds (patching, refactoring,
    # restoring, recovering, backing-up, rolling-back,
    # feature-flagging, rate-limiting, load-balancing,
    # canarying, failovering, backing-off) and nouns
    # (patching, refactoring, restoration, recovery,
    # backup, rollback, feature-flagging,
    # rate-limiting, load-balancing, canary, failover,
    # backoff) are deliberately left out: they can ask
    # for that aspect of the code, an explanation, so
    # they stay generate. well-coordinated stays
    # excluded, re-probed this run: its gerund
    # (coordinating) and noun (coordination) already
    # review. No code part named, a generation opener
    # and a negated form keep their readings; the
    # reusable property question and readability noun
    # stay explain.
    for adj in (
        "well-patched", "well patched",
        "well-refactored", "well refactored",
        "well-restored", "well restored",
        "well-recovered", "well recovered",
        "well-backed-up", "well backed-up",
        "well-rolled-back", "well rolled-back",
        "well-feature-flagged", "well feature-flagged",
        "well-rate-limited", "well rate-limited",
        "well-load-balanced", "well load-balanced",
        "well-canaried", "well canaried",
        "well-failover-ready", "well failover-ready",
        "well-backed-off", "well backed-off",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-patched is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-backed-off?") == TASK_GENERATE
    assert detect_task("write well-refactored code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-restored this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "patching", "refactoring", "restoring",
        "recovering", "backing-up", "rolling-back",
        "feature-flagging", "rate-limiting",
        "load-balancing", "canarying", "failovering",
        "backing-off",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "patching", "refactoring", "restoration",
        "recovery", "backup", "rollback",
        "feature-flagging", "rate-limiting",
        "load-balancing", "canary", "failover",
        "backoff",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how coordinating is this code?") == TASK_REVIEW
    assert detect_task("what is the coordination of this code?") == TASK_REVIEW
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-traced is this code?") == TASK_REVIEW


def test_well_snapshotted_mirrored_proxied_gatewayed_meshed_federated_autoscaled_provisioned_configured_parameterised_templated_scaffolded_generated_compiled_linked_packaged_released_tagged_branched_rebased_cherry_picked_squashed_review():
    # Regression: how/is well-snapshotted, well-mirrored,
    # well-proxied, well-gatewayed, well-meshed,
    # well-federated, well-autoscaled, well-provisioned,
    # well-configured, well-parameterised, well-templated,
    # well-scaffolded, well-generated, well-compiled,
    # well-linked, well-packaged, well-released,
    # well-tagged, well-branched, well-rebased,
    # well-cherry-picked and well-squashed assessment
    # shapes about supplied code fell through to
    # generation. Probing showed no ambiguous split:
    # every how/is form generated, and their gerunds and
    # nouns are deliberately left out: they can ask for
    # that aspect of the code, an explanation, so they
    # stay generate. well-coordinated stays excluded,
    # re-probed this run: its gerund (coordinating) and
    # noun (coordination) already review. No code part
    # named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-snapshotted", "well snapshotted", "well-mirrored",
        "well mirrored", "well-proxied", "well proxied",
        "well-gatewayed", "well gatewayed", "well-meshed",
        "well meshed", "well-federated", "well federated",
        "well-autoscaled", "well autoscaled", "well-provisioned",
        "well provisioned", "well-configured", "well configured",
        "well-parameterised", "well parameterised", "well-templated",
        "well templated", "well-scaffolded", "well scaffolded",
        "well-generated", "well generated", "well-compiled",
        "well compiled", "well-linked", "well linked", "well-packaged",
        "well packaged", "well-released", "well released",
        "well-tagged", "well tagged", "well-branched", "well branched",
        "well-rebased", "well rebased", "well-cherry-picked",
        "well cherry-picked", "well-squashed", "well squashed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-snapshotted is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-squashed?") == TASK_GENERATE
    assert detect_task("write well-compiled code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-configured this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "snapshotting", "mirroring", "proxying", "gatewaying",
        "meshing", "federating", "autoscaling", "provisioning",
        "configuring", "parameterising", "templating", "scaffolding",
        "generating", "compiling", "linking", "packaging", "releasing",
        "tagging", "branching", "rebasing", "cherry-picking",
        "squashing",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "snapshot", "mirroring", "proxying", "gateway", "meshing",
        "federation", "autoscaling", "provisioning", "configuration",
        "parameterisation", "templating", "scaffolding", "generation",
        "compilation", "linking", "packaging", "release", "tagging",
        "branching", "rebase", "cherry-pick", "squash",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how coordinating is this code?") == TASK_REVIEW
    assert detect_task("what is the coordination of this code?") == TASK_REVIEW
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-patched is this code?") == TASK_REVIEW



def test_well_hosted_served_routed_forwarded_redirected_warmed_primed_rotated_renewed_revoked_expired_refreshed_synced_review():
    # Regression: how/is well-hosted, well-served,
    # well-routed, well-forwarded, well-redirected,
    # well-warmed, well-primed, well-rotated,
    # well-renewed, well-revoked, well-expired,
    # well-refreshed and well-synced assessment shapes
    # about supplied code fell through to generation.
    # Probing showed no ambiguous split: every how/is
    # form generated, and their gerunds and nouns are
    # deliberately left out: they can ask for that
    # aspect of the code, an explanation, so they stay
    # generate. well-cached stays excluded, a split:
    # its how-form generates but its is-form already
    # explains. well-coordinated stays excluded,
    # re-probed this run: its gerund (coordinating) and
    # noun (coordination) already review. No code part
    # named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-hosted", "well hosted", "well-served", "well served",
        "well-routed", "well routed", "well-forwarded", "well forwarded",
        "well-redirected", "well redirected", "well-warmed", "well warmed",
        "well-primed", "well primed", "well-rotated", "well rotated",
        "well-renewed", "well renewed", "well-revoked", "well revoked",
        "well-expired", "well expired", "well-refreshed", "well refreshed",
        "well-synced", "well synced",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-hosted is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-synced?") == TASK_GENERATE
    assert detect_task("write well-routed code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-primed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "hosting", "serving", "routing", "forwarding", "redirecting",
        "warming", "priming", "rotating", "renewing", "revoking",
        "expiring", "refreshing", "syncing",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "hosting", "serving", "routing", "forwarding", "redirection",
        "warming", "priming", "rotation", "renewal", "revocation",
        "expiry", "refresh", "sync",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how coordinating is this code?") == TASK_REVIEW
    assert detect_task("what is the coordination of this code?") == TASK_REVIEW
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-snapshotted is this code?") == TASK_REVIEW


def test_well_drained_flushed_compacted_vacuumed_cooled_heated_frozen_thawed_shipped_stored_warehoused_flagged_marked_stamped_sealed_dated_booked_reserved_review():
    # Regression: how/is well-drained, well-flushed,
    # well-compacted, well-vacuumed, well-cooled,
    # well-heated, well-frozen, well-thawed,
    # well-shipped, well-stored, well-warehoused,
    # well-flagged, well-marked, well-stamped,
    # well-sealed, well-dated, well-booked and
    # well-reserved assessment shapes about supplied
    # code fell through to generation. Probing showed
    # no ambiguous split: every how/is form generated,
    # and their gerunds and nouns are deliberately left
    # out: they can ask for that aspect of the code, an
    # explanation, so they stay generate. Excluded this
    # run: well-indexed, well-delivered,
    # well-inventoried, well-checked, well-reported and
    # well-scheduled, whose gerunds and nouns already
    # review; well-analyzed and well-inspected, whose
    # gerunds already review; and well-signed, whose
    # noun (signature) already explains. well-cached
    # and well-coordinated stay excluded, re-probed
    # this run. No code part named, a generation opener
    # and a negated form keep their readings; the
    # reusable property question and readability noun
    # stay explain.
    for adj in (
        "well-drained", "well drained",
        "well-flushed", "well flushed",
        "well-compacted", "well compacted",
        "well-vacuumed", "well vacuumed",
        "well-cooled", "well cooled",
        "well-heated", "well heated",
        "well-frozen", "well frozen",
        "well-thawed", "well thawed",
        "well-shipped", "well shipped",
        "well-stored", "well stored",
        "well-warehoused", "well warehoused",
        "well-flagged", "well flagged",
        "well-marked", "well marked",
        "well-stamped", "well stamped",
        "well-sealed", "well sealed",
        "well-dated", "well dated",
        "well-booked", "well booked",
        "well-reserved", "well reserved",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-drained is this water?") == TASK_GENERATE
    assert detect_task("is this bag well-reserved?") == TASK_GENERATE
    assert detect_task("write well-shipped code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-sealed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        "draining", "flushing", "compacting", "vacuuming", "cooling", "heating", "freezing", "thawing", "shipping", "storing", "warehousing", "flagging", "marking", "stamping", "sealing", "dating", "booking", "reserving",
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        "drainage", "flush", "compaction", "vacuum", "cooling", "heating", "freeze", "thaw", "shipment", "storage", "warehousing", "flag", "mark", "stamp", "seal", "date", "booking", "reservation",
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how indexing is this code?") == TASK_REVIEW
    assert detect_task("what is the index of this code?") == TASK_REVIEW
    assert detect_task("how analyzing is this code?") == TASK_REVIEW
    assert detect_task("how delivering is this code?") == TASK_REVIEW
    assert detect_task("how inventorying is this code?") == TASK_REVIEW
    assert detect_task("how inspecting is this code?") == TASK_REVIEW
    assert detect_task("how checking is this code?") == TASK_REVIEW
    assert detect_task("how reporting is this code?") == TASK_REVIEW
    assert detect_task("how scheduling is this code?") == TASK_REVIEW
    assert detect_task("what is the signature of this code?") == TASK_EXPLAIN
    assert detect_task("how well-indexed is this code?") == TASK_GENERATE
    assert detect_task("how well-signed is this code?") == TASK_GENERATE
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how coordinating is this code?") == TASK_REVIEW
    assert detect_task("what is the coordination of this code?") == TASK_REVIEW
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-hosted is this code?") == TASK_REVIEW


def test_well_painted_printed_bound_wrapped_boxed_crated_palletized_graded_priced_costed_invoiced_billed_paid_refunded_credited_debited_settled_cleared_reconciled_rejected_returned_replaced_repaired_serviced_review():
    # Regression: how/is well-painted, well-printed,
    # well-bound, well-wrapped, well-boxed, well-crated,
    # well-palletized, well-graded, well-priced,
    # well-costed, well-invoiced, well-billed, well-paid,
    # well-refunded, well-credited, well-debited,
    # well-settled, well-cleared, well-reconciled,
    # well-rejected, well-returned, well-replaced,
    # well-repaired and well-serviced assessment shapes
    # about supplied code fell through to generation.
    # Probing showed no ambiguous split: every how/is
    # form generated, and their gerunds and nouns are
    # deliberately left out: they can ask for that aspect
    # of the code, an explanation, so they stay generate.
    # Excluded this run: well-audited and well-exchanged,
    # whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted
    # stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated
    # stay excluded, re-probed. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-painted", "well painted",
        "well-printed", "well printed",
        "well-bound", "well bound",
        "well-wrapped", "well wrapped",
        "well-boxed", "well boxed",
        "well-crated", "well crated",
        "well-palletized", "well palletized",
        "well-graded", "well graded",
        "well-priced", "well priced",
        "well-costed", "well costed",
        "well-invoiced", "well invoiced",
        "well-billed", "well billed",
        "well-paid", "well paid",
        "well-refunded", "well refunded",
        "well-credited", "well credited",
        "well-debited", "well debited",
        "well-settled", "well settled",
        "well-cleared", "well cleared",
        "well-reconciled", "well reconciled",
        "well-rejected", "well rejected",
        "well-returned", "well returned",
        "well-replaced", "well replaced",
        "well-repaired", "well repaired",
        "well-serviced", "well serviced",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-painted is this wall?") == TASK_GENERATE
    assert detect_task("is this parcel well-boxed?") == TASK_GENERATE
    assert detect_task("write well-graded code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-sealed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'painting', 'printing', 'binding', 'wrapping', 'boxing', 'crating', 'palletizing', 'grading', 'pricing', 'costing', 'invoicing', 'billing', 'paying', 'refunding', 'crediting', 'debiting', 'settling', 'clearing', 'reconciling', 'rejecting', 'returning', 'replacing', 'repairing', 'servicing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'paint', 'print', 'binding', 'wrapping', 'boxing', 'crating', 'palletization', 'grade', 'price', 'cost', 'invoice', 'billing', 'payment', 'refund', 'credit', 'debit', 'settlement', 'clearance', 'reconciliation', 'rejection', 'return', 'replacement', 'repair', 'service',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-drained is this code?") == TASK_REVIEW


def test_well_cleaned_washed_scrubbed_waxed_buffed_sanded_varnished_lacquered_stained_dyed_bleached_ironed_pressed_folded_hung_dried_aired_ventilated_insulated_soundproofed_waterproofed_fireproofed_rustproofed_childproofed_review():
    # Regression: how/is well-cleaned, well-washed, well-
    # scrubbed, well-waxed, well-buffed, well-sanded, well-
    # varnished, well-lacquered, well-stained, well-dyed,
    # well-bleached, well-ironed, well-pressed, well-folded,
    # well-hung, well-dried, well-aired, well-ventilated,
    # well-insulated, well-soundproofed, well-waterproofed,
    # well-fireproofed, well-rustproofed and well-
    # childproofed assessment shapes about supplied code
    # fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, and
    # their gerunds and nouns are deliberately left out:
    # they can ask for that aspect of the code, an
    # explanation, so they stay generate. Excluded this run:
    # well-polished already reviews; well-audited and well-
    # exchanged, whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted, well-
    # authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay
    # excluded, re-probed. No code part named, a generation
    # opener and a negated form keep their readings; the
    # reusable property question and readability noun stay
    # explain.
    for adj in (
        "well-cleaned", "well cleaned",
        "well-washed", "well washed",
        "well-scrubbed", "well scrubbed",
        "well-waxed", "well waxed",
        "well-buffed", "well buffed",
        "well-sanded", "well sanded",
        "well-varnished", "well varnished",
        "well-lacquered", "well lacquered",
        "well-stained", "well stained",
        "well-dyed", "well dyed",
        "well-bleached", "well bleached",
        "well-ironed", "well ironed",
        "well-pressed", "well pressed",
        "well-folded", "well folded",
        "well-hung", "well hung",
        "well-dried", "well dried",
        "well-aired", "well aired",
        "well-ventilated", "well ventilated",
        "well-insulated", "well insulated",
        "well-soundproofed", "well soundproofed",
        "well-waterproofed", "well waterproofed",
        "well-fireproofed", "well fireproofed",
        "well-rustproofed", "well rustproofed",
        "well-childproofed", "well childproofed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-cleaned is this room?") == TASK_GENERATE
    assert detect_task("is this shirt well-ironed?") == TASK_GENERATE
    assert detect_task("write well-insulated code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-sealed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'cleaning', 'washing', 'scrubbing', 'waxing', 'buffing', 'sanding', 'varnishing', 'lacquering', 'staining', 'dyeing', 'bleaching', 'ironing', 'pressing', 'folding', 'hanging', 'drying', 'airing', 'ventilating', 'insulating', 'soundproofing', 'waterproofing', 'fireproofing', 'rustproofing', 'childproofing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'clean', 'wash', 'scrub', 'wax', 'buff', 'sand', 'varnish', 'lacquer', 'stain', 'dye', 'bleach', 'iron', 'press', 'fold', 'hang', 'dryness', 'air', 'ventilation', 'insulation', 'soundproofing', 'waterproofing', 'fireproofing', 'rustproofing', 'childproofing',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("is this code well-polished?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-painted is this code?") == TASK_REVIEW


def test_well_mopped_dusted_swept_rinsed_soaked_shined_brightened_whitened_darkened_lightened_softened_loosened_tightened_straightened_flattened_smoothed_roughened_sharpened_dulled_chilled_melted_boiled_baked_fried_roasted_toasted_grilled_steamed_smoked_cured_pickled_fermented_aged_seasoned_flavored_sweetened_salted_peppered_buttered_oiled_greased_lubricated_review():
    # Regression: how/is well-mopped, well-dusted,
    # well-swept, well-rinsed, well-soaked, well-shined,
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
    # well-oiled, well-greased and well-lubricated
    # assessment shapes about supplied code fell through
    # to generation. Probing showed no ambiguous split:
    # every how/is form generated, and their gerunds and
    # nouns are deliberately left out: they can ask for
    # that aspect of the code, an explanation, so they
    # stay generate. Excluded this run: well-hardened
    # (gerund hardening already reviews) and
    # well-stiffened (noun stiffness already reviews);
    # well-polished already reviews; well-audited and
    # well-exchanged, whose gerunds and nouns already
    # review; well-certified, well-licensed,
    # well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded, re-probed. No code
    # part named, a generation opener and a negated form
    # keep their readings; the reusable property question
    # and readability noun stay explain.
    for adj in (
        "well-mopped", "well mopped",
        "well-dusted", "well dusted",
        "well-swept", "well swept",
        "well-rinsed", "well rinsed",
        "well-soaked", "well soaked",
        "well-shined", "well shined",
        "well-brightened", "well brightened",
        "well-whitened", "well whitened",
        "well-darkened", "well darkened",
        "well-lightened", "well lightened",
        "well-softened", "well softened",
        "well-loosened", "well loosened",
        "well-tightened", "well tightened",
        "well-straightened", "well straightened",
        "well-flattened", "well flattened",
        "well-smoothed", "well smoothed",
        "well-roughened", "well roughened",
        "well-sharpened", "well sharpened",
        "well-dulled", "well dulled",
        "well-chilled", "well chilled",
        "well-melted", "well melted",
        "well-boiled", "well boiled",
        "well-baked", "well baked",
        "well-fried", "well fried",
        "well-roasted", "well roasted",
        "well-toasted", "well toasted",
        "well-grilled", "well grilled",
        "well-steamed", "well steamed",
        "well-smoked", "well smoked",
        "well-cured", "well cured",
        "well-pickled", "well pickled",
        "well-fermented", "well fermented",
        "well-aged", "well aged",
        "well-seasoned", "well seasoned",
        "well-flavored", "well flavored",
        "well-sweetened", "well sweetened",
        "well-salted", "well salted",
        "well-peppered", "well peppered",
        "well-buttered", "well buttered",
        "well-oiled", "well oiled",
        "well-greased", "well greased",
        "well-lubricated", "well lubricated",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-mopped is this room?") == TASK_GENERATE
    assert detect_task("is this soup well-salted?") == TASK_GENERATE
    assert detect_task("write well-seasoned code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-mopped this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'mopping', 'dusting', 'sweeping', 'rinsing', 'soaking', 'shining', 'brightening', 'whitening',
        'darkening', 'lightening', 'softening', 'loosening', 'tightening', 'straightening', 'flattening', 'smoothing',
        'roughening', 'sharpening', 'dulling', 'chilling', 'melting', 'boiling', 'baking', 'frying',
        'roasting', 'toasting', 'grilling', 'steaming', 'smoking', 'curing', 'pickling', 'fermenting',
        'aging', 'seasoning', 'flavoring', 'sweetening', 'salting', 'peppering', 'buttering', 'oiling',
        'greasing', 'lubricating',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'mop', 'dust', 'sweep', 'rinse', 'soak', 'shine', 'brightness', 'whiteness',
        'darkness', 'lightness', 'softness', 'looseness', 'tightness', 'straightness', 'flatness', 'smoothness',
        'roughness', 'sharpness', 'dullness', 'chill', 'melt', 'boil', 'bake', 'fry',
        'roast', 'toast', 'grill', 'steam', 'smoke', 'cure', 'pickle', 'fermentation',
        'age', 'seasoning', 'flavor', 'sweetness', 'salt', 'pepper', 'butter', 'oil',
        'grease', 'lubrication',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-cleaned is this code?") == TASK_REVIEW


def test_well_cut_sliced_diced_chopped_minced_ground_grated_shredded_peeled_cored_hulled_shelled_cracked_crushed_mashed_blended_whisked_beaten_stirred_mixed_kneaded_rolled_stretched_review():
    # Regression: how/is well-cut, well-sliced, well-diced, well-chopped, well-minced, well-ground, well-grated, well-shredded, well-peeled, well-cored, well-hulled, well-shelled, well-cracked, well-crushed, well-mashed, well-blended, well-whisked, well-beaten, well-stirred, well-mixed, well-kneaded, well-rolled
    # and well-stretched assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, and
    # their gerunds and nouns are deliberately left out:
    # they can ask for that aspect of the code, an
    # explanation, so they stay generate. Excluded this
    # run: well-hardened (gerund hardening already
    # reviews) and well-stiffened (noun stiffness already
    # reviews); well-polished, well-seeded and well-folded
    # already review; well-audited and well-exchanged,
    # whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted
    # stay split-excluded (how-form generates, is-form
    # already reviews); well-cached and well-coordinated
    # stay excluded, re-probed. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-cut", "well cut",
        "well-sliced", "well sliced",
        "well-diced", "well diced",
        "well-chopped", "well chopped",
        "well-minced", "well minced",
        "well-ground", "well ground",
        "well-grated", "well grated",
        "well-shredded", "well shredded",
        "well-peeled", "well peeled",
        "well-cored", "well cored",
        "well-hulled", "well hulled",
        "well-shelled", "well shelled",
        "well-cracked", "well cracked",
        "well-crushed", "well crushed",
        "well-mashed", "well mashed",
        "well-blended", "well blended",
        "well-whisked", "well whisked",
        "well-beaten", "well beaten",
        "well-stirred", "well stirred",
        "well-mixed", "well mixed",
        "well-kneaded", "well kneaded",
        "well-rolled", "well rolled",
        "well-stretched", "well stretched",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-cut is this board?") == TASK_GENERATE
    assert detect_task("is this soup well-mixed?") == TASK_GENERATE
    assert detect_task("write well-mixed code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-cut this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'cutting', 'slicing', 'dicing', 'chopping', 'mincing', 'grinding', 'grating', 'shredding',
        'peeling', 'coring', 'hulling', 'shelling', 'cracking', 'crushing', 'mashing', 'blending',
        'whisking', 'beating', 'stirring', 'mixing', 'kneading', 'rolling', 'stretching',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'cut', 'slice', 'dice', 'chop', 'mince', 'grind', 'grate', 'shred',
        'peel', 'core', 'hull', 'shell', 'crack', 'crush', 'mash', 'blend',
        'whisk', 'beat', 'stir', 'mix', 'knead', 'roll', 'stretch',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-mopped is this code?") == TASK_REVIEW


def test_well_poured_spread_scooped_plated_garnished_dressed_stuffed_filled_packed_stacked_heaped_mounded_swirled_drizzled_sprinkled_glazed_frosted_iced_whipped_churned_review():
    # Regression: how/is well-poured, well-spread,
    # well-scooped, well-plated, well-garnished,
    # well-dressed, well-stuffed, well-filled, well-packed,
    # well-stacked, well-heaped, well-mounded, well-swirled,
    # well-drizzled, well-sprinkled, well-glazed,
    # well-frosted, well-iced, well-whipped and well-churned
    # assessment shapes about supplied code fell through to
    # generation. Probing showed no ambiguous split: every
    # how/is form generated, and their gerunds and nouns are
    # deliberately left out: they can ask for that aspect of
    # the code, an explanation, so they stay generate.
    # Excluded, re-probed: well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review;
    # well-audited and well-exchanged, whose gerunds and
    # nouns already review; well-certified, well-licensed,
    # well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates,
    # is-form already reviews); well-cached and
    # well-coordinated stay excluded. No code part named, a
    # generation opener and a negated form keep their
    # readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-poured", "well poured",
        "well-spread", "well spread",
        "well-scooped", "well scooped",
        "well-plated", "well plated",
        "well-garnished", "well garnished",
        "well-dressed", "well dressed",
        "well-stuffed", "well stuffed",
        "well-filled", "well filled",
        "well-packed", "well packed",
        "well-stacked", "well stacked",
        "well-heaped", "well heaped",
        "well-mounded", "well mounded",
        "well-swirled", "well swirled",
        "well-drizzled", "well drizzled",
        "well-sprinkled", "well sprinkled",
        "well-glazed", "well glazed",
        "well-frosted", "well frosted",
        "well-iced", "well iced",
        "well-whipped", "well whipped",
        "well-churned", "well churned",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-poured is this board?") == TASK_GENERATE
    assert detect_task("is this soup well-whipped?") == TASK_GENERATE
    assert detect_task("write well-packed code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-poured this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'pouring', 'spreading', 'scooping', 'plating', 'garnishing', 'dressing',
        'stuffing', 'filling', 'packing', 'stacking', 'heaping', 'mounding',
        'swirling', 'drizzling', 'sprinkling', 'glazing', 'frosting', 'icing',
        'whipping', 'churning',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'pour', 'spread', 'scoop', 'plate', 'garnish', 'dress', 'stuffing', 'fill',
        'pack', 'stack', 'heap', 'mound', 'swirl', 'drizzle', 'sprinkle', 'glaze',
        'frosting', 'icing', 'whip', 'churn',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-cut is this code?") == TASK_REVIEW


def test_well_carved_trimmed_shaved_squeezed_strained_filtered_sifted_topped_coated_crusted_breaded_battered_marinated_brined_canned_jarred_bottled_review():
    # Regression: how/is well-carved, well-trimmed,
    # well-shaved, well-squeezed, well-strained,
    # well-filtered, well-sifted, well-topped, well-coated,
    # well-crusted, well-breaded, well-battered,
    # well-marinated, well-brined, well-canned, well-jarred
    # and well-bottled assessment shapes about supplied code
    # fell through to generation. Probing showed no ambiguous
    # split: every how/is form generated, and their gerunds
    # and nouns are deliberately left out: they can ask for
    # that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed: well-hardened and
    # well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds
    # and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded. No code
    # part named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-carved", "well carved",
        "well-trimmed", "well trimmed",
        "well-shaved", "well shaved",
        "well-squeezed", "well squeezed",
        "well-strained", "well strained",
        "well-filtered", "well filtered",
        "well-sifted", "well sifted",
        "well-topped", "well topped",
        "well-coated", "well coated",
        "well-crusted", "well crusted",
        "well-breaded", "well breaded",
        "well-battered", "well battered",
        "well-marinated", "well marinated",
        "well-brined", "well brined",
        "well-canned", "well canned",
        "well-jarred", "well jarred",
        "well-bottled", "well bottled",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-carved is this board?") == TASK_GENERATE
    assert detect_task("is this soup well-bottled?") == TASK_GENERATE
    assert detect_task("write well-canned code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-carved this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'carving', 'trimming', 'shaving', 'squeezing', 'straining',
        'filtering', 'sifting', 'topping', 'coating', 'crusting', 'breading',
        'battering', 'marinating', 'brining', 'canning', 'jarring',
        'bottling',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'carve', 'trim', 'shave', 'squeeze', 'strain', 'filter', 'sift',
        'top', 'coat', 'crust', 'bread', 'batter', 'marinade', 'brine',
        'can', 'jar', 'bottle',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-poured is this code?") == TASK_REVIEW


def test_well_seared_braised_stewed_simmered_poached_blanched_parboiled_scalded_singed_charred_blackened_browned_crisped_caramelized_candied_sugared_honeyed_spiced_herbed_sauced_review():
    # Regression: how/is well-seared, well-braised,
    # well-stewed, well-simmered, well-poached,
    # well-blanched, well-parboiled, well-scalded,
    # well-singed, well-charred, well-blackened,
    # well-browned, well-crisped, well-caramelized,
    # well-candied, well-sugared, well-honeyed, well-spiced,
    # well-herbed and well-sauced assessment shapes about
    # supplied code fell through to generation. Probing showed
    # no ambiguous split: every how/is form generated, and
    # their gerunds and nouns are deliberately left out: they
    # can ask for that aspect of the code, an explanation, so
    # they stay generate. Excluded, re-probed: well-hardened
    # and well-stiffened (gerund/noun already review in part);
    # well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds
    # and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded
    # (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded. No code
    # part named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-seared", "well seared",
        "well-braised", "well braised",
        "well-stewed", "well stewed",
        "well-simmered", "well simmered",
        "well-poached", "well poached",
        "well-blanched", "well blanched",
        "well-parboiled", "well parboiled",
        "well-scalded", "well scalded",
        "well-singed", "well singed",
        "well-charred", "well charred",
        "well-blackened", "well blackened",
        "well-browned", "well browned",
        "well-crisped", "well crisped",
        "well-caramelized", "well caramelized",
        "well-candied", "well candied",
        "well-sugared", "well sugared",
        "well-honeyed", "well honeyed",
        "well-spiced", "well spiced",
        "well-herbed", "well herbed",
        "well-sauced", "well sauced",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-seared is this steak?") == TASK_GENERATE
    assert detect_task("is this soup well-sauced?") == TASK_GENERATE
    assert detect_task("write well-spiced code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-seared this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'searing', 'braising', 'stewing', 'simmering', 'poaching', 'blanching', 'parboiling', 'scalding', 'singeing', 'charring', 'blackening', 'browning', 'crisping', 'caramelizing', 'candying', 'sugaring', 'honeying', 'spicing', 'herbing', 'saucing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'sear', 'braise', 'stew', 'simmer', 'poach', 'blanch', 'parboil', 'scald', 'singe', 'char', 'blacken', 'brown', 'crisp', 'caramel', 'candy', 'sugar', 'honey', 'spice', 'herb', 'sauce',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-carved is this code?") == TASK_REVIEW

def test_well_soured_bittered_tarted_zested_juiced_pulped_pureed_sieved_defrosted_reheated_preheated_overcooked_undercooked_pressure_cooked_deep_fried_pan_fried_stir_fried_air_fried_oven_baked_sun_dried_review():
    # Regression: how/is well-soured, well-bittered, well-tarted, well-zested, well-juiced, well-pulped, well-pureed, well-sieved, well-defrosted, well-reheated, well-preheated, well-overcooked, well-undercooked, well-pressure-cooked, well-deep-fried, well-pan-fried, well-stir-fried, well-air-fried, well-oven-baked and well-sun-dried
    # assessment shapes about supplied code fell through to
    # generation. Probing showed no ambiguous split: every
    # how/is form generated, and their gerunds and nouns are
    # deliberately left out: they can ask for that aspect of
    # the code, an explanation, so they stay generate.
    # Excluded, re-probed: well-drained already reviews and
    # well-slow-cooked, whose gerund already reviews;
    # well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and
    # well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay
    # excluded. No code part named, a generation opener and a
    # negated form keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-soured", "well soured",
        "well-bittered", "well bittered",
        "well-tarted", "well tarted",
        "well-zested", "well zested",
        "well-juiced", "well juiced",
        "well-pulped", "well pulped",
        "well-pureed", "well pureed",
        "well-sieved", "well sieved",
        "well-defrosted", "well defrosted",
        "well-reheated", "well reheated",
        "well-preheated", "well preheated",
        "well-overcooked", "well overcooked",
        "well-undercooked", "well undercooked",
        "well-pressure-cooked", "well pressure-cooked",
        "well-deep-fried", "well deep-fried",
        "well-pan-fried", "well pan-fried",
        "well-stir-fried", "well stir-fried",
        "well-air-fried", "well air-fried",
        "well-oven-baked", "well oven-baked",
        "well-sun-dried", "well sun-dried",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-soured is this steak?") == TASK_GENERATE
    assert detect_task("is this soup well-sun-dried?") == TASK_GENERATE
    assert detect_task("write well-zested code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-soured this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'souring', 'bittering', 'tarting', 'zesting', 'juicing', 'pulping', 'pureeing', 'sieving', 'defrosting', 'reheating', 'preheating', 'overcooking', 'undercooking', 'pressure-cooking', 'deep-frying', 'pan-frying', 'stir-frying', 'air-frying', 'oven-baking', 'sun-drying',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'sour', 'bitter', 'tart', 'zest', 'juice', 'pulp', 'puree', 'sieve', 'defrost', 'reheat', 'preheat', 'overcook', 'undercook', 'pressure-cook', 'deep-fry', 'pan-fry', 'stir-fry', 'air-fry', 'oven-bake', 'sun-dry',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-seared is this code?") == TASK_REVIEW

def test_well_brewed_distilled_percolated_infused_steeped_extracted_concentrated_diluted_thickened_thinned_reduced_evaporated_condensed_crystallized_granulated_powdered_flaked_crumbled_microwaved_tempered_review():
    # Regression: how/is well-brewed, well-distilled, well-percolated, well-infused, well-steeped, well-extracted, well-concentrated, well-diluted, well-thickened, well-thinned, well-reduced, well-evaporated, well-condensed, well-crystallized, well-granulated, well-powdered, well-flaked, well-crumbled, well-microwaved and well-tempered
    # assessment shapes about supplied code fell through to
    # generation. Probing showed no ambiguous split: every
    # how/is form generated, and their gerunds and nouns are
    # deliberately left out: they can ask for that aspect of
    # the code, an explanation, so they stay generate.
    # Excluded, re-probed: well-drained already reviews and
    # well-slow-cooked, whose gerund already reviews;
    # well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and
    # well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay
    # excluded. No code part named, a generation opener and a
    # negated form keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-brewed", "well brewed",
        "well-distilled", "well distilled",
        "well-percolated", "well percolated",
        "well-infused", "well infused",
        "well-steeped", "well steeped",
        "well-extracted", "well extracted",
        "well-concentrated", "well concentrated",
        "well-diluted", "well diluted",
        "well-thickened", "well thickened",
        "well-thinned", "well thinned",
        "well-reduced", "well reduced",
        "well-evaporated", "well evaporated",
        "well-condensed", "well condensed",
        "well-crystallized", "well crystallized",
        "well-granulated", "well granulated",
        "well-powdered", "well powdered",
        "well-flaked", "well flaked",
        "well-crumbled", "well crumbled",
        "well-microwaved", "well microwaved",
        "well-tempered", "well tempered",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-brewed is this steak?") == TASK_GENERATE
    assert detect_task("is this soup well-tempered?") == TASK_GENERATE
    assert detect_task("write well-extracted code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-brewed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'brewing', 'distilling', 'percolating', 'infusing', 'steeping', 'extracting', 'concentrating', 'diluting', 'thickening', 'thinning', 'reducing', 'evaporating', 'condensing', 'crystallizing', 'granulating', 'powdering', 'flaking', 'crumbling', 'microwaving', 'tempering',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'brew', 'distill', 'percolate', 'infuse', 'steep', 'extract', 'concentrate', 'dilute', 'thicken', 'thin', 'reduce', 'evaporate', 'condense', 'crystallize', 'granulate', 'powder', 'flake', 'crumble', 'microwave', 'temper',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-soured is this code?") == TASK_REVIEW

def test_well_woven_knitted_stitched_embroidered_quilted_spun_twisted_braided_tied_knotted_laced_buttoned_zipped_belted_strapped_buckled_hooked_pinned_nailed_screwed_review():
    # Regression: how/is well-woven, well-knitted, well-stitched, well-embroidered, well-quilted, well-spun, well-twisted, well-braided, well-tied, well-knotted, well-laced, well-buttoned, well-zipped, well-belted, well-strapped, well-buckled, well-hooked, well-pinned, well-nailed and well-screwed
    # assessment shapes about supplied code fell through to
    # generation. Probing showed no ambiguous split: every
    # how/is form generated, and their gerunds and nouns are
    # deliberately left out: they can ask for that aspect of
    # the code, an explanation, so they stay generate.
    # Excluded, re-probed: well-drained already reviews and
    # well-slow-cooked, whose gerund already reviews;
    # well-hardened and well-stiffened (gerund/noun already
    # review in part); well-polished, well-seeded and
    # well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay
    # excluded; well-dyed, well-bleached, well-ironed,
    # well-pressed, well-patched, well-carved and well-sealed
    # already review. No code part named, a generation opener
    # and a negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in (
        "well-woven", "well woven",
        "well-knitted", "well knitted",
        "well-stitched", "well stitched",
        "well-embroidered", "well embroidered",
        "well-quilted", "well quilted",
        "well-spun", "well spun",
        "well-twisted", "well twisted",
        "well-braided", "well braided",
        "well-tied", "well tied",
        "well-knotted", "well knotted",
        "well-laced", "well laced",
        "well-buttoned", "well buttoned",
        "well-zipped", "well zipped",
        "well-belted", "well belted",
        "well-strapped", "well strapped",
        "well-buckled", "well buckled",
        "well-hooked", "well hooked",
        "well-pinned", "well pinned",
        "well-nailed", "well nailed",
        "well-screwed", "well screwed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-woven is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-screwed?") == TASK_GENERATE
    assert detect_task("write well-stitched code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-woven this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'weaving', 'knitting', 'stitching', 'embroidering', 'quilting', 'spinning', 'twisting', 'braiding', 'tying', 'knotting', 'lacing', 'buttoning', 'zipping', 'belting', 'strapping', 'buckling', 'hooking', 'pinning', 'nailing', 'screwing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'weave', 'knit', 'stitch', 'embroider', 'quilt', 'spin', 'twist', 'braid', 'tie', 'knot', 'lace', 'button', 'zip', 'belt', 'strap', 'buckle', 'hook', 'pin', 'nail', 'screw',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-brewed is this code?") == TASK_REVIEW

def test_well_hemmed_sewn_mended_darned_pleated_gathered_ruched_smocked_appliqued_fringed_tasseled_beaded_sequined_studded_riveted_welded_soldered_glued_taped_clamped_review():
    # Regression: how/is well-hemmed, well-sewn, well-mended, well-darned,
    # well-pleated, well-gathered, well-ruched, well-smocked, well-
    # appliqued, well-fringed, well-tasseled, well-beaded, well-sequined,
    # well-studded, well-riveted, well-welded, well-soldered, well-glued,
    # well-taped and well-clamped assessment shapes about supplied code fell
    # through to generation. Probing showed no ambiguous split: every how/is
    # form generated, and their gerunds and nouns are deliberately left out:
    # they can ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed: well-drained already reviews and well-
    # slow-cooked, whose gerund already reviews; well-hardened and well-
    # stiffened (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-certified,
    # well-licensed, well-permitted, well-authorized, well-approved and
    # well-accepted stay split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched, well-carved
    # and well-sealed already review. No code part named, a generation
    # opener and a negated form keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-hemmed", "well hemmed",
        "well-sewn", "well sewn",
        "well-mended", "well mended",
        "well-darned", "well darned",
        "well-pleated", "well pleated",
        "well-gathered", "well gathered",
        "well-ruched", "well ruched",
        "well-smocked", "well smocked",
        "well-appliqued", "well appliqued",
        "well-fringed", "well fringed",
        "well-tasseled", "well tasseled",
        "well-beaded", "well beaded",
        "well-sequined", "well sequined",
        "well-studded", "well studded",
        "well-riveted", "well riveted",
        "well-welded", "well welded",
        "well-soldered", "well soldered",
        "well-glued", "well glued",
        "well-taped", "well taped",
        "well-clamped", "well clamped",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-hemmed is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-clamped?") == TASK_GENERATE
    assert detect_task("write well-mended code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-hemmed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'hemming', 'sewing', 'mending', 'darning', 'pleating', 'gathering', 'ruching', 'smocking', 'appliqueing', 'fringing', 'tasseling', 'beading', 'sequining', 'studding', 'riveting', 'welding', 'soldering', 'gluing', 'taping', 'clamping',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'hem', 'sew', 'mend', 'darn', 'pleat', 'gather', 'ruche', 'smock', 'applique', 'fringe', 'tassel', 'bead', 'sequin', 'stud', 'rivet', 'weld', 'solder', 'glue', 'tape', 'clamp',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-woven is this code?") == TASK_REVIEW

def test_well_bolted_hinged_latched_locked_chained_shackled_padlocked_barred_gated_fenced_walled_roofed_floored_tiled_carpeted_curtained_shuttered_paneled_plastered_bricked_review():
    # Regression: how/is well-bolted, well-hinged, well-latched,
    # well-locked, well-chained, well-shackled, well-padlocked,
    # well-barred, well-gated, well-fenced, well-walled, well-
    # roofed, well-floored, well-tiled, well-carpeted, well-
    # curtained, well-shuttered, well-paneled, well-plastered and
    # well-bricked assessment shapes about supplied code fell
    # through to generation. Probing showed no ambiguous split:
    # every how/is form generated, and their gerunds and nouns are
    # deliberately left out: they can ask for that aspect of the
    # code, an explanation, so they stay generate. Excluded, re-
    # probed: well-glazed already reviews; well-drained already
    # reviews and well-slow-cooked, whose gerund already reviews;
    # well-hardened and well-stiffened (gerund/noun already review
    # in part); well-polished, well-seeded and well-folded already
    # review; well-audited and well-exchanged, whose gerunds and
    # nouns already review; well-certified, well-licensed, well-
    # permitted, well-authorized, well-approved and well-accepted
    # stay split-excluded (how-form generates, is-form already
    # reviews); well-cached and well-coordinated stay excluded;
    # well-dyed, well-bleached, well-ironed, well-pressed, well-
    # patched, well-carved and well-sealed already review. No code
    # part named, a generation opener and a negated form keep
    # their readings; the reusable property question and
    # readability noun stay explain.
    for adj in (
        "well-bolted", "well bolted",
        "well-hinged", "well hinged",
        "well-latched", "well latched",
        "well-locked", "well locked",
        "well-chained", "well chained",
        "well-shackled", "well shackled",
        "well-padlocked", "well padlocked",
        "well-barred", "well barred",
        "well-gated", "well gated",
        "well-fenced", "well fenced",
        "well-walled", "well walled",
        "well-roofed", "well roofed",
        "well-floored", "well floored",
        "well-tiled", "well tiled",
        "well-carpeted", "well carpeted",
        "well-curtained", "well curtained",
        "well-shuttered", "well shuttered",
        "well-paneled", "well paneled",
        "well-plastered", "well plastered",
        "well-bricked", "well bricked",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-bolted is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-bricked?") == TASK_GENERATE
    assert detect_task("write well-locked code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-bolted this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'bolting', 'hinging', 'latching', 'locking', 'chaining', 'shackling', 'padlocking', 'barring', 'gating', 'fencing', 'walling', 'roofing', 'flooring', 'tiling', 'carpeting', 'curtaining', 'shuttering', 'paneling', 'plastering', 'bricking',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'bolt', 'hinge', 'latch', 'lock', 'chain', 'shackle', 'padlock', 'bar', 'gate', 'fence', 'wall', 'roof', 'floor', 'tile', 'carpet', 'curtain', 'shutter', 'panel', 'plaster', 'brick',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-hemmed is this code?") == TASK_REVIEW

def test_well_paved_cobbled_gravelled_mortared_grouted_caulked_wired_plumbed_vented_ducted_piped_cabled_socketed_switched_fused_earthed_bonded_anchored_braced_propped_review():
    # Regression: how/is well-paved, well-cobbled, well-
    # gravelled, well-mortared, well-grouted, well-caulked,
    # well-wired, well-plumbed, well-vented, well-ducted, well-
    # piped, well-cabled, well-socketed, well-switched, well-
    # fused, well-earthed, well-bonded, well-anchored, well-
    # braced and well-propped assessment shapes about supplied
    # code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated, and their
    # gerunds and nouns are deliberately left out: they can ask
    # for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed: well-glazed already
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
    # already review. No code part named, a generation opener
    # and a negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in (
        "well-paved", "well paved",
        "well-cobbled", "well cobbled",
        "well-gravelled", "well gravelled",
        "well-mortared", "well mortared",
        "well-grouted", "well grouted",
        "well-caulked", "well caulked",
        "well-wired", "well wired",
        "well-plumbed", "well plumbed",
        "well-vented", "well vented",
        "well-ducted", "well ducted",
        "well-piped", "well piped",
        "well-cabled", "well cabled",
        "well-socketed", "well socketed",
        "well-switched", "well switched",
        "well-fused", "well fused",
        "well-earthed", "well earthed",
        "well-bonded", "well bonded",
        "well-anchored", "well anchored",
        "well-braced", "well braced",
        "well-propped", "well propped",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-paved is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-propped?") == TASK_GENERATE
    assert detect_task("write well-wired code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-paved this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'paving', 'cobbling', 'gravelling', 'mortaring', 'grouting', 'caulking', 'wiring', 'plumbing', 'venting', 'ducting', 'piping', 'cabling', 'socketing', 'switching', 'fusing', 'earthing', 'bonding', 'anchoring', 'bracing', 'propping',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'pave', 'cobble', 'gravel', 'mortar', 'grout', 'caulk', 'wire', 'plumb', 'vent', 'duct', 'pipe', 'cable', 'socket', 'switch', 'fuse', 'earth', 'bond', 'anchor', 'brace', 'prop',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-bricked is this code?") == TASK_REVIEW


def test_well_planked_boarded_shingled_thatched_slated_rendered_stuccoed_weatherboarded_clapboarded_lintelled_underpinned_piled_sheeted_decked_bridged_tunneled_dammed_diked_embanked_terraced_review():
    # Regression: how/is well-planked, well-boarded, well-
    # shingled, well-thatched, well-slated, well-rendered, well-
    # stuccoed, well-weatherboarded, well-clapboarded, well-
    # lintelled, well-underpinned, well-piled, well-sheeted,
    # well-decked, well-bridged, well-tunneled, well-dammed,
    # well-diked, well-embanked and well-terraced assessment
    # shapes about supplied code fell through to generation.
    # Probing showed no ambiguous split: every how/is form
    # generated, and their gerunds and nouns are deliberately
    # left out: they can ask for that aspect of the code, an
    # explanation, so they stay generate. Excluded, re-probed
    # this run: well-glazed already reviews; well-drained
    # already reviews and well-slow-cooked, whose gerund already
    # reviews; well-hardened and well-stiffened (gerund/noun
    # already review in part); well-polished, well-seeded and
    # well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-
    # form generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached,
    # well-ironed, well-pressed, well-patched, well-carved and
    # well-sealed already review; well-scaffolded already
    # reviews. No code part named, a generation opener and a
    # negated form keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-planked", "well planked",
        "well-boarded", "well boarded",
        "well-shingled", "well shingled",
        "well-thatched", "well thatched",
        "well-slated", "well slated",
        "well-rendered", "well rendered",
        "well-stuccoed", "well stuccoed",
        "well-weatherboarded", "well weatherboarded",
        "well-clapboarded", "well clapboarded",
        "well-lintelled", "well lintelled",
        "well-underpinned", "well underpinned",
        "well-piled", "well piled",
        "well-sheeted", "well sheeted",
        "well-decked", "well decked",
        "well-bridged", "well bridged",
        "well-tunneled", "well tunneled",
        "well-dammed", "well dammed",
        "well-diked", "well diked",
        "well-embanked", "well embanked",
        "well-terraced", "well terraced",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-planked is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-terraced?") == TASK_GENERATE
    assert detect_task("write well-rendered code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-planked this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'planking', 'boarding', 'shingling', 'thatching', 'slating', 'rendering', 'stuccoing', 'weatherboarding', 'clapboarding', 'lintelling', 'underpinning', 'piling', 'sheeting', 'decking', 'bridging', 'tunneling', 'damming', 'diking', 'embanking', 'terracing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'plank', 'board', 'shingle', 'thatch', 'slate', 'render', 'stucco', 'weatherboard', 'clapboard', 'lintel', 'underpin', 'pile', 'sheet', 'deck', 'bridge', 'tunnel', 'dam', 'dike', 'embank', 'terrace',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-propped is this code?") == TASK_REVIEW


def test_well_curbed_guttered_trussed_girdered_beamed_joisted_raftered_footed_silled_shored_buttressed_vaulted_arched_domed_turreted_strutted_battened_lagged_cleated_bracketed_review():
    # Regression: how/is well-curbed, well-guttered, well-
    # trussed, well-girdered, well-beamed, well-joisted, well-
    # raftered, well-footed, well-silled, well-shored, well-
    # buttressed, well-vaulted, well-arched, well-domed, well-
    # turreted, well-strutted, well-battened, well-lagged,
    # well-cleated and well-bracketed assessment shapes about
    # supplied code fell through to generation. Probing showed
    # no ambiguous split: every how/is form generated, and
    # their gerunds and nouns are deliberately left out: they
    # can ask for that aspect of the code, an explanation, so
    # they stay generate. Excluded, re-probed this run: well-
    # glazed already reviews; well-drained already reviews and
    # well-slow-cooked, whose gerund already reviews; well-
    # hardened and well-stiffened (gerund/noun already review
    # in part); well-polished, well-seeded and well-folded
    # already review; well-audited and well-exchanged, whose
    # gerunds and nouns already review; well-certified, well-
    # licensed, well-permitted, well-authorized, well-approved
    # and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and
    # well-coordinated stay excluded; well-dyed, well-bleached,
    # well-ironed, well-pressed, well-patched, well-carved and
    # well-sealed already review; well-scaffolded already
    # reviews. No code part named, a generation opener and a
    # negated form keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-curbed", "well curbed",
        "well-guttered", "well guttered",
        "well-trussed", "well trussed",
        "well-girdered", "well girdered",
        "well-beamed", "well beamed",
        "well-joisted", "well joisted",
        "well-raftered", "well raftered",
        "well-footed", "well footed",
        "well-silled", "well silled",
        "well-shored", "well shored",
        "well-buttressed", "well buttressed",
        "well-vaulted", "well vaulted",
        "well-arched", "well arched",
        "well-domed", "well domed",
        "well-turreted", "well turreted",
        "well-strutted", "well strutted",
        "well-battened", "well battened",
        "well-lagged", "well lagged",
        "well-cleated", "well cleated",
        "well-bracketed", "well bracketed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-curbed is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-bracketed?") == TASK_GENERATE
    assert detect_task("write well-vaulted code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-curbed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'curbing', 'guttering', 'trussing', 'girdering', 'beaming', 'joisting', 'raftering', 'footing', 'silling', 'shoring', 'buttressing', 'vaulting', 'arching', 'doming', 'turreting', 'strutting', 'battening', 'lagging', 'cleating', 'bracketing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'curb', 'gutter', 'truss', 'girder', 'beam', 'joist', 'rafter', 'foot', 'sill', 'shore', 'buttress', 'vault', 'arch', 'dome', 'turret', 'strut', 'batten', 'lag', 'cleat', 'bracket',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW


def test_well_mullioned_transomed_casemented_dormered_gabled_hipped_mansarded_gambrelled_jerkinheaded_parapeted_crenellated_machicolated_corbelled_dentilled_modillioned_rusticated_quoined_ashlarred_rubbled_coursed_review():
    # Regression: how/is well-mullioned, well-transomed, well-
    # casemented, well-dormered, well-gabled, well-hipped, well-
    # mansarded, well-gambrelled, well-jerkinheaded, well-parapeted,
    # well-crenellated, well-machicolated, well-corbelled, well-
    # dentilled, well-modillioned, well-rusticated, well-quoined,
    # well-ashlarred, well-rubbled and well-coursed assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated, and
    # their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-mullioned", "well mullioned",
        "well-transomed", "well transomed",
        "well-casemented", "well casemented",
        "well-dormered", "well dormered",
        "well-gabled", "well gabled",
        "well-hipped", "well hipped",
        "well-mansarded", "well mansarded",
        "well-gambrelled", "well gambrelled",
        "well-jerkinheaded", "well jerkinheaded",
        "well-parapeted", "well parapeted",
        "well-crenellated", "well crenellated",
        "well-machicolated", "well machicolated",
        "well-corbelled", "well corbelled",
        "well-dentilled", "well dentilled",
        "well-modillioned", "well modillioned",
        "well-rusticated", "well rusticated",
        "well-quoined", "well quoined",
        "well-ashlarred", "well ashlarred",
        "well-rubbled", "well rubbled",
        "well-coursed", "well coursed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-mullioned is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-coursed?") == TASK_GENERATE
    assert detect_task("write well-crenellated code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-mullioned this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    for gerund in (
        'mullioning', 'transoming', 'casementing', 'dormering', 'gabling', 'hipping', 'mansarding', 'gambrelling', 'jerkinheading', 'parapeting', 'crenellating', 'machicolating', 'corbelling', 'dentilling', 'modillioning', 'rusticating', 'quoining', 'ashlarring', 'rubbling', 'coursing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'mullion', 'transom', 'casement', 'dormer', 'gable', 'hip', 'mansard', 'gambrel', 'jerkinhead', 'parapet', 'crenellation', 'machicolation', 'corbel', 'dentil', 'modillion', 'rustication', 'quoin', 'ashlar', 'rubble', 'course',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-bracketed is this code?") == TASK_REVIEW


def test_well_pedimented_columned_pilastered_friezed_corniced_eaved_soffited_bargeboarded_verandahed_porched_balconied_bayed_chimneyed_orielled_entablatured_architraved_keystoned_voussoired_imposted_abutted_review():
    # Regression: how/is well-pedimented, well-columned, well-
    # pilastered, well-friezed, well-corniced, well-eaved, well-
    # soffited, well-bargeboarded, well-verandahed, well-porched,
    # well-balconied, well-bayed, well-chimneyed, well-orielled,
    # well-entablatured, well-architraved, well-keystoned, well-
    # voussoired, well-imposted and well-abutted assessment
    # shapes about supplied code fell through to generation.
    # Probing showed no ambiguous split: every how/is form
    # generated. No code part named, a generation opener and a
    # negated form keep their readings; the reusable property
    # question and readability noun stay explain.
    for adj in (
        "well-pedimented", "well pedimented",
        "well-columned", "well columned",
        "well-pilastered", "well pilastered",
        "well-friezed", "well friezed",
        "well-corniced", "well corniced",
        "well-eaved", "well eaved",
        "well-soffited", "well soffited",
        "well-bargeboarded", "well bargeboarded",
        "well-verandahed", "well verandahed",
        "well-porched", "well porched",
        "well-balconied", "well balconied",
        "well-bayed", "well bayed",
        "well-chimneyed", "well chimneyed",
        "well-orielled", "well orielled",
        "well-entablatured", "well entablatured",
        "well-architraved", "well architraved",
        "well-keystoned", "well keystoned",
        "well-voussoired", "well voussoired",
        "well-imposted", "well imposted",
        "well-abutted", "well abutted",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-pedimented is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-abutted?") == TASK_GENERATE
    assert detect_task("write well-corniced code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-pedimented this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-coursed is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    for gerund in (
        'pedimenting', 'columning', 'pilastering', 'friezing', 'cornicing', 'eaving', 'soffiting', 'bargeboarding', 'verandahing', 'porching', 'balconying', 'baying', 'chimneying', 'orielling', 'entablaturing', 'architraving', 'keystoning', 'voussoiring', 'imposting', 'abutting',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'pediment', 'column', 'pilaster', 'frieze', 'cornice', 'eave', 'soffit', 'bargeboard', 'verandah', 'porch', 'balcony', 'bay', 'chimney', 'oriel', 'entablature', 'architrave', 'keystone', 'voussoir', 'impost', 'abutment',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW


def test_fenestrated_porticoed_colonnaded_arcaded_cloistered_spired_pinnacled_finialed_crocketed_traceried_lanceted_splayed_chamfered_bevelled_moulded_molded_panelled_coffered_ribbed_groined_review():
    # Regression: how/is well-fenestrated, well-porticoed, well-
    # colonnaded, well-arcaded, well-cloistered, well-spired, well-
    # pinnacled, well-finialed, well-crocketed, well-traceried,
    # well-lanceted, well-splayed, well-chamfered, well-bevelled,
    # well-moulded, well-molded, well-panelled, well-coffered, well-
    # ribbed and well-groined assessment shapes about supplied code
    # fell through to generation. Probing showed no ambiguous split:
    # every how/is form generated. No code part named, a generation
    # opener and a negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in (
        "well-fenestrated", "well fenestrated",
        "well-porticoed", "well porticoed",
        "well-colonnaded", "well colonnaded",
        "well-arcaded", "well arcaded",
        "well-cloistered", "well cloistered",
        "well-spired", "well spired",
        "well-pinnacled", "well pinnacled",
        "well-finialed", "well finialed",
        "well-crocketed", "well crocketed",
        "well-traceried", "well traceried",
        "well-lanceted", "well lanceted",
        "well-splayed", "well splayed",
        "well-chamfered", "well chamfered",
        "well-bevelled", "well bevelled",
        "well-moulded", "well moulded",
        "well-molded", "well molded",
        "well-panelled", "well panelled",
        "well-coffered", "well coffered",
        "well-ribbed", "well ribbed",
        "well-groined", "well groined",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-fenestrated is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-groined?") == TASK_GENERATE
    assert detect_task("write well-chamfered code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-fenestrated this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-abutted is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    for gerund in (
        'fenestrating', 'porticoing', 'colonnading', 'arcading', 'cloistering', 'spiring', 'pinnacling', 'finialing', 'crocketing', 'tracerying', 'lanceting', 'splaying', 'chamfering', 'bevelling', 'moulding', 'molding', 'panelling', 'coffering', 'ribbing', 'groining',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'fenestration', 'portico', 'colonnade', 'arcade', 'cloister', 'spire', 'pinnacle', 'finial', 'crocket', 'tracery', 'lancet', 'splay', 'chamfer', 'bevel', 'mould', 'mold', 'panel', 'coffer', 'rib', 'groin',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW


def test_coffred_fanvaulted_squinched_pendentived_hammerbeamed_tiebeamed_kingposted_queenposted_nogged_daubed_pargetted_harled_roughcast_limewashed_whitewashed_distempered_papered_wainscoted_dadoed_coved_review():
    # Regression: how/is well-coffred, well-fanvaulted,
    # well-squinched, well-pendentived, well-hammerbeamed,
    # well-tiebeamed, well-kingposted, well-queenposted,
    # well-nogged, well-daubed, well-pargetted, well-harled,
    # well-roughcast, well-limewashed, well-whitewashed,
    # well-distempered, well-papered, well-wainscoted, well-dadoed
    # and well-coved assessment shapes about supplied code fell
    # through to generation. Probing showed no ambiguous split:
    # every how/is form generated. No code part named, a generation
    # opener and a negated form keep their readings; the reusable
    # property question and readability noun stay explain.
    for adj in (
        "well-coffred", "well coffred",
        "well-fanvaulted", "well fanvaulted",
        "well-squinched", "well squinched",
        "well-pendentived", "well pendentived",
        "well-hammerbeamed", "well hammerbeamed",
        "well-tiebeamed", "well tiebeamed",
        "well-kingposted", "well kingposted",
        "well-queenposted", "well queenposted",
        "well-nogged", "well nogged",
        "well-daubed", "well daubed",
        "well-pargetted", "well pargetted",
        "well-harled", "well harled",
        "well-roughcast", "well roughcast",
        "well-limewashed", "well limewashed",
        "well-whitewashed", "well whitewashed",
        "well-distempered", "well distempered",
        "well-papered", "well papered",
        "well-wainscoted", "well wainscoted",
        "well-dadoed", "well dadoed",
        "well-coved", "well coved",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-coffred is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-coved?") == TASK_GENERATE
    assert detect_task("write well-roughcast code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-coffred this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-groined is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews.
    for gerund in (
        'coffring', 'fanvaulting', 'squinching', 'pendentiving', 'hammerbeaming', 'tiebeaming', 'kingposting', 'queenposting', 'nogging', 'daubing', 'pargetting', 'harling', 'roughcasting', 'limewashing', 'whitewashing', 'distempering', 'papering', 'wainscoting', 'dadoing', 'coving',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'coffre', 'fanvault', 'squinch', 'pendentive', 'hammerbeam', 'tiebeam', 'kingpost', 'queenpost', 'nog', 'daub', 'parget', 'harl', 'roughcast', 'limewash', 'whitewash', 'distemper', 'paper', 'wainscot', 'dado', 'cove',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW


def test_shelved_cupboarded_closeted_alcoved_recessed_niched_apsed_chancelled_transepted_aisled_clerestoried_triforied_galleried_mezzanined_loggiaed_pergolaed_gazeboed_bossed_lierned_tierceroned_review():
    # Regression: how/is well-shelved, well-cupboarded, well-
    # closeted, well-alcoved, well-recessed, well-niched, well-
    # apsed, well-chancelled, well-transepted, well-aisled, well-
    # clerestoried, well-triforied, well-galleried, well-mezzanined,
    # well-loggiaed, well-pergolaed, well-gazeboed, well-bossed,
    # well-lierned and well-tierceroned assessment shapes about
    # supplied code fell through to generation. Probing showed no
    # ambiguous split: every how/is form generated. No code part
    # named, a generation opener and a negated form keep their
    # readings; the reusable property question and readability noun
    # stay explain.
    for adj in (
        "well-shelved", "well shelved",
        "well-cupboarded", "well cupboarded",
        "well-closeted", "well closeted",
        "well-alcoved", "well alcoved",
        "well-recessed", "well recessed",
        "well-niched", "well niched",
        "well-apsed", "well apsed",
        "well-chancelled", "well chancelled",
        "well-transepted", "well transepted",
        "well-aisled", "well aisled",
        "well-clerestoried", "well clerestoried",
        "well-triforied", "well triforied",
        "well-galleried", "well galleried",
        "well-mezzanined", "well mezzanined",
        "well-loggiaed", "well loggiaed",
        "well-pergolaed", "well pergolaed",
        "well-gazeboed", "well gazeboed",
        "well-bossed", "well bossed",
        "well-lierned", "well lierned",
        "well-tierceroned", "well tierceroned",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-shelved is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-tierceroned?") == TASK_GENERATE
    assert detect_task("write well-aisled code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-shelved this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-coved is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    for gerund in (
        'shelving', 'cupboarding', 'closeting', 'alcoving', 'recessing', 'niching', 'apsing', 'chancelling', 'transepting', 'aisling', 'clerestorying', 'triforying', 'gallerying', 'mezzanining', 'loggiaing', 'pergolaing', 'gazeboing', 'bossing', 'lierning', 'tierceroning',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'shelf', 'cupboard', 'closet', 'alcove', 'recess', 'niche', 'apse', 'chancel', 'transept', 'aisle', 'clerestory', 'triforium', 'gallery', 'mezzanine', 'loggia', 'pergola', 'gazebo', 'boss', 'lierne', 'tierceron',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW


def test_balustraded_newelled_spindled_treaded_risered_stringered_landinged_staircased_banistered_voluted_stepped_ramped_platformed_draped_blinded_ceilinged_screened_latticed_trellised_hedged_review():
    # Regression: how/is well-balustraded, well-newelled,
    # well-spindled, well-treaded, well-risered, well-stringered,
    # well-landinged, well-staircased, well-banistered,
    # well-voluted, well-stepped, well-ramped, well-platformed,
    # well-draped, well-blinded, well-ceilinged, well-screened,
    # well-latticed, well-trellised and well-hedged assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-balustraded", "well balustraded",
        "well-newelled", "well newelled",
        "well-spindled", "well spindled",
        "well-treaded", "well treaded",
        "well-risered", "well risered",
        "well-stringered", "well stringered",
        "well-landinged", "well landinged",
        "well-staircased", "well staircased",
        "well-banistered", "well banistered",
        "well-voluted", "well voluted",
        "well-stepped", "well stepped",
        "well-ramped", "well ramped",
        "well-platformed", "well platformed",
        "well-draped", "well draped",
        "well-blinded", "well blinded",
        "well-ceilinged", "well ceilinged",
        "well-screened", "well screened",
        "well-latticed", "well latticed",
        "well-trellised", "well trellised",
        "well-hedged", "well hedged",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-balustraded is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-hedged?") == TASK_GENERATE
    assert detect_task("write well-stepped code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-balustraded this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-tierceroned is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews.
    for gerund in (
        'balustrading', 'newelling', 'spindling', 'treading', 'risering', 'stringering', 'landing', 'staircasing', 'banistering', 'voluting', 'stepping', 'ramping', 'platforming', 'draping', 'blinding', 'ceilinging', 'screening', 'latticing', 'trellising', 'hedging',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'balustrade', 'newel', 'spindle', 'tread', 'riser', 'stringer', 'landing', 'staircase', 'banister', 'volute', 'step', 'ramp', 'platform', 'drape', 'blind', 'ceiling', 'screen', 'lattice', 'trellis', 'hedge',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW


def test_doored_windowed_handrailed_railed_staired_skylighted_atticked_cellared_basemented_lofted_garaged_kitchened_bathroomed_bedroomed_hallwayed_corridored_vestibuled_lobbied_foyered_wardrobed_review():
    # Regression: how/is well-doored, well-windowed,
    # well-handrailed, well-railed, well-staired, well-skylighted,
    # well-atticked, well-cellared, well-basemented, well-lofted,
    # well-garaged, well-kitchened, well-bathroomed, well-bedroomed,
    # well-hallwayed, well-corridored, well-vestibuled,
    # well-lobbied, well-foyered and well-wardrobed assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-doored", "well doored",
        "well-windowed", "well windowed",
        "well-handrailed", "well handrailed",
        "well-railed", "well railed",
        "well-staired", "well staired",
        "well-skylighted", "well skylighted",
        "well-atticked", "well atticked",
        "well-cellared", "well cellared",
        "well-basemented", "well basemented",
        "well-lofted", "well lofted",
        "well-garaged", "well garaged",
        "well-kitchened", "well kitchened",
        "well-bathroomed", "well bathroomed",
        "well-bedroomed", "well bedroomed",
        "well-hallwayed", "well hallwayed",
        "well-corridored", "well corridored",
        "well-vestibuled", "well vestibuled",
        "well-lobbied", "well lobbied",
        "well-foyered", "well foyered",
        "well-wardrobed", "well wardrobed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-doored is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-wardrobed?") == TASK_GENERATE
    assert detect_task("write well-railed code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-doored this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-hedged is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished,
    # well-seeded and well-folded already review; well-audited and
    # well-exchanged, whose gerunds and nouns already review;
    # well-certified, well-licensed, well-permitted,
    # well-authorized, well-approved and well-accepted stay
    # split-excluded (how-form generates, is-form already reviews);
    # well-cached and well-coordinated stay excluded; well-dyed,
    # well-bleached, well-ironed, well-pressed, well-patched,
    # well-carved and well-sealed already review; well-scaffolded
    # already reviews.
    for gerund in (
        'dooring', 'windowing', 'handrailing', 'railing', 'stairing', 'skylighting', 'atticking', 'cellaring', 'basementing', 'lofting', 'garaging', 'kitchening', 'bathrooming', 'bedrooming', 'hallwaying', 'corridoring', 'vestibuling', 'lobbying', 'foyering', 'wardrobing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'door', 'window', 'handrail', 'rail', 'stair', 'skylight', 'attic', 'cellar', 'basement', 'loft', 'garage', 'kitchen', 'bathroom', 'bedroom', 'hallway', 'corridor', 'vestibule', 'lobby', 'foyer', 'wardrobe',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW


def test_framed_sunroomed_conservatoried_atriumed_rotundaed_cupolaed_towered_steepled_belfried_campaniled_minareted_pagodaed_templed_chapelled_churched_mosqued_synagogued_cathedraled_basilicaed_abbeyed_review():
    # Regression: how/is well-framed, well-sunroomed, well-
    # conservatoried, well-atriumed, well-rotundaed, well-cupolaed,
    # well-towered, well-steepled, well-belfried, well-campaniled,
    # well-minareted, well-pagodaed, well-templed, well-chapelled,
    # well-churched, well-mosqued, well-synagogued, well-
    # cathedraled, well-basilicaed and well-abbeyed assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-framed", "well framed",
        "well-sunroomed", "well sunroomed",
        "well-conservatoried", "well conservatoried",
        "well-atriumed", "well atriumed",
        "well-rotundaed", "well rotundaed",
        "well-cupolaed", "well cupolaed",
        "well-towered", "well towered",
        "well-steepled", "well steepled",
        "well-belfried", "well belfried",
        "well-campaniled", "well campaniled",
        "well-minareted", "well minareted",
        "well-pagodaed", "well pagodaed",
        "well-templed", "well templed",
        "well-chapelled", "well chapelled",
        "well-churched", "well churched",
        "well-mosqued", "well mosqued",
        "well-synagogued", "well synagogued",
        "well-cathedraled", "well cathedraled",
        "well-basilicaed", "well basilicaed",
        "well-abbeyed", "well abbeyed",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-framed is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-abbeyed?") == TASK_GENERATE
    assert detect_task("write well-towered code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-framed this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-wardrobed is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    for gerund in (
        'framing', 'sunrooming', 'conservatorying', 'atriuming', 'rotundaing', 'cupolaing', 'towering', 'steepling', 'belfrying', 'campaniling', 'minareting', 'pagodaing', 'templing', 'chapelling', 'churching', 'mosquing', 'synagoguing', 'cathedraling', 'basilicaing', 'abbeying',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'frame', 'sunroom', 'conservatory', 'atrium', 'rotunda', 'cupola', 'tower', 'steeple', 'belfry', 'campanile', 'minaret', 'pagoda', 'temple', 'chapel', 'church', 'mosque', 'synagogue', 'cathedral', 'basilica', 'abbey',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW


def test_monasteried_prioryed_hermitaged_convented_nunneryed_rectoryed_vicaraged_parsonaged_mansed_presbyteried_barned_cottaged_cabined_hutted_lodged_inned_hoteled_moteled_hosteled_dormitoried_review():
    # Regression: how/is well-monasteried, well-prioryed, well-hermitaged, well-convented, well-nunneryed, well-rectoryed, well-vicaraged, well-parsonaged, well-mansed, well-presbyteried, well-barned, well-cottaged, well-cabined, well-hutted, well-lodged, well-inned, well-hoteled, well-moteled, well-hosteled, well-dormitoried assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-monasteried", "well monasteried",
        "well-prioryed", "well prioryed",
        "well-hermitaged", "well hermitaged",
        "well-convented", "well convented",
        "well-nunneryed", "well nunneryed",
        "well-rectoryed", "well rectoryed",
        "well-vicaraged", "well vicaraged",
        "well-parsonaged", "well parsonaged",
        "well-mansed", "well mansed",
        "well-presbyteried", "well presbyteried",
        "well-barned", "well barned",
        "well-cottaged", "well cottaged",
        "well-cabined", "well cabined",
        "well-hutted", "well hutted",
        "well-lodged", "well lodged",
        "well-inned", "well inned",
        "well-hoteled", "well hoteled",
        "well-moteled", "well moteled",
        "well-hosteled", "well hosteled",
        "well-dormitoried", "well dormitoried",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-monasteried is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-dormitoried?") == TASK_GENERATE
    assert detect_task("write well-barned code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-monasteried this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-abbeyed is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    for gerund in (
        'monasterying', 'priorying', 'hermitaging', 'conventing', 'nunnerying', 'rectorying', 'vicaraging', 'parsonaging', 'mansing', 'presbyterying', 'barning', 'cottaging', 'cabining', 'hutting', 'lodging', 'inning', 'hoteling', 'moteling', 'hosteling', 'dormitorying',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'monastery', 'priory', 'hermitage', 'convent', 'nunnery', 'rectory', 'vicarage', 'parsonage', 'manse', 'presbytery', 'barn', 'cottage', 'cabin', 'hut', 'lodge', 'inn', 'hotel', 'motel', 'hostel', 'dormitory',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW


def test_apartmented_housed_mansioned_villaed_bungalowed_chaleted_townhoused_penthoused_duplexed_triplexed_condomed_studioed_bedsitted_tenemented_brownstoned_rowhoused_farmhoused_ranchhoused_lakehoused_treehoused_review():
    # Regression: how/is well-apartmented, well-housed, well-mansioned, well-villaed, well-bungalowed, well-chaleted, well-townhoused, well-penthoused, well-duplexed, well-triplexed, well-condomed, well-studioed, well-bedsitted, well-tenemented, well-brownstoned, well-rowhoused, well-farmhoused, well-ranchhoused, well-lakehoused, well-treehoused assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-apartmented", "well apartmented",
        "well-housed", "well housed",
        "well-mansioned", "well mansioned",
        "well-villaed", "well villaed",
        "well-bungalowed", "well bungalowed",
        "well-chaleted", "well chaleted",
        "well-townhoused", "well townhoused",
        "well-penthoused", "well penthoused",
        "well-duplexed", "well duplexed",
        "well-triplexed", "well triplexed",
        "well-condomed", "well condomed",
        "well-studioed", "well studioed",
        "well-bedsitted", "well bedsitted",
        "well-tenemented", "well tenemented",
        "well-brownstoned", "well brownstoned",
        "well-rowhoused", "well rowhoused",
        "well-farmhoused", "well farmhoused",
        "well-ranchhoused", "well ranchhoused",
        "well-lakehoused", "well lakehoused",
        "well-treehoused", "well treehoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-apartmented is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-treehoused?") == TASK_GENERATE
    assert detect_task("write well-mansioned code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-apartmented this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-dormitoried is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already
    # reviews; well-drained already reviews and well-slow-cooked,
    # whose gerund already reviews; well-hardened and well-stiffened
    # (gerund/noun already review in part); well-polished, well-
    # seeded and well-folded already review; well-audited and well-
    # exchanged, whose gerunds and nouns already review; well-
    # certified, well-licensed, well-permitted, well-authorized,
    # well-approved and well-accepted stay split-excluded (how-form
    # generates, is-form already reviews); well-cached and well-
    # coordinated stay excluded; well-dyed, well-bleached, well-
    # ironed, well-pressed, well-patched, well-carved and well-
    # sealed already review; well-scaffolded already reviews.
    for gerund in (
        'apartmenting', 'housing', 'mansioning', 'villaing', 'bungalowing', 'chaleting', 'townhousing', 'penthousing', 'duplexing', 'triplexing', 'condoing', 'studioing', 'bedsitting', 'tenementing', 'brownstoning', 'rowhousing', 'farmhousing', 'ranchhousing', 'lakehousing', 'treehousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'apartment', 'house', 'mansion', 'villa', 'bungalow', 'chalet', 'townhouse', 'penthouse', 'duplex', 'triplex', 'condo', 'studio', 'bedsit', 'tenement', 'brownstone', 'rowhouse', 'farmhouse', 'ranchhouse', 'lakehouse', 'treehouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW


def test_boathoused_guesthoused_clubhoused_playhoused_dollhoused_greenhoused_storehoused_icehoused_powerhoused_customhoused_courthoused_jailhoused_workhoused_poorhoused_almshoused_bunkhoused_roadhoused_summerhoused_winterhoused_bathhoused_review():
    # Regression: how/is well-boathoused, well-guesthoused, well-clubhoused, well-playhoused, well-dollhoused, well-greenhoused, well-storehoused, well-icehoused, well-powerhoused, well-customhoused, well-courthoused, well-jailhoused, well-workhoused, well-poorhoused, well-almshoused, well-bunkhoused, well-roadhoused, well-summerhoused, well-winterhoused, well-bathhoused assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-boathoused", "well boathoused",
        "well-guesthoused", "well guesthoused",
        "well-clubhoused", "well clubhoused",
        "well-playhoused", "well playhoused",
        "well-dollhoused", "well dollhoused",
        "well-greenhoused", "well greenhoused",
        "well-storehoused", "well storehoused",
        "well-icehoused", "well icehoused",
        "well-powerhoused", "well powerhoused",
        "well-customhoused", "well customhoused",
        "well-courthoused", "well courthoused",
        "well-jailhoused", "well jailhoused",
        "well-workhoused", "well workhoused",
        "well-poorhoused", "well poorhoused",
        "well-almshoused", "well almshoused",
        "well-bunkhoused", "well bunkhoused",
        "well-roadhoused", "well roadhoused",
        "well-summerhoused", "well summerhoused",
        "well-winterhoused", "well winterhoused",
        "well-bathhoused", "well bathhoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-boathoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-bathhoused?") == TASK_GENERATE
    assert detect_task("write well-guesthoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-boathoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-treehoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already reviews; well-drained already reviews and well-slow-cooked, whose gerund already reviews; well-hardened and well-stiffened (gerund/noun already review in part); well-polished, well-seeded and well-folded already review; well-audited and well-exchanged, whose gerunds and nouns already review; well-certified, well-licensed, well-permitted, well-authorized, well-approved and well-accepted stay split-excluded (how-form generates, is-form already reviews); well-cached and well-coordinated stay excluded; well-dyed, well-bleached, well-ironed, well-pressed, well-patched, well-carved and well-sealed already review; well-scaffolded already reviews.
    for gerund in (
        'boathousing', 'guesthousing', 'clubhousing', 'playhousing', 'dollhousing', 'greenhousing', 'storehousing', 'icehousing', 'powerhousing', 'customhousing', 'courthousing', 'jailhousing', 'workhousing', 'poorhousing', 'almshousing', 'bunkhousing', 'roadhousing', 'summerhousing', 'winterhousing', 'bathhousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'boathouse', 'guesthouse', 'clubhouse', 'playhouse', 'dollhouse', 'greenhouse', 'storehouse', 'icehouse', 'powerhouse', 'customhouse', 'courthouse', 'jailhouse', 'workhouse', 'poorhouse', 'almshouse', 'bunkhouse', 'roadhouse', 'summerhouse', 'winterhouse', 'bathhouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW


def test_firehoused_lighthoused_slaughterhoused_packinghoused_countinghoused_clearinghoused_boardinghoused_lodginghoused_eatinghoused_alehoused_brewhoused_coffeehoused_teahoused_washoused_bakehoused_smokehoused_springhoused_millhoused_gatehoused_tollhoused_review():
    # Regression: how/is well-firehoused, well-lighthoused, well-slaughterhoused, well-packinghoused, well-countinghoused, well-clearinghoused, well-boardinghoused, well-lodginghoused, well-eatinghoused, well-alehoused, well-brewhoused, well-coffeehoused, well-teahoused, well-washoused, well-bakehoused, well-smokehoused, well-springhoused, well-millhoused, well-gatehoused, well-tollhoused assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-firehoused", "well firehoused",
        "well-lighthoused", "well lighthoused",
        "well-slaughterhoused", "well slaughterhoused",
        "well-packinghoused", "well packinghoused",
        "well-countinghoused", "well countinghoused",
        "well-clearinghoused", "well clearinghoused",
        "well-boardinghoused", "well boardinghoused",
        "well-lodginghoused", "well lodginghoused",
        "well-eatinghoused", "well eatinghoused",
        "well-alehoused", "well alehoused",
        "well-brewhoused", "well brewhoused",
        "well-coffeehoused", "well coffeehoused",
        "well-teahoused", "well teahoused",
        "well-washoused", "well washoused",
        "well-bakehoused", "well bakehoused",
        "well-smokehoused", "well smokehoused",
        "well-springhoused", "well springhoused",
        "well-millhoused", "well millhoused",
        "well-gatehoused", "well gatehoused",
        "well-tollhoused", "well tollhoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-firehoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-tollhoused?") == TASK_GENERATE
    assert detect_task("write well-lighthoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-firehoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-bathhoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already reviews; well-drained already reviews and well-slow-cooked, whose gerund already reviews; well-hardened and well-stiffened (gerund/noun already review in part); well-polished, well-seeded and well-folded already review; well-audited and well-exchanged, whose gerunds and nouns already review; well-certified, well-licensed, well-permitted, well-authorized, well-approved and well-accepted stay split-excluded (how-form generates, is-form already reviews); well-cached and well-coordinated stay excluded; well-dyed, well-bleached, well-ironed, well-pressed, well-patched, well-carved and well-sealed already review; well-scaffolded already reviews; well-warehoused already reviews.
    for gerund in (
        'firehousing', 'lighthousing', 'slaughterhousing', 'packinghousing', 'countinghousing', 'clearinghousing', 'boardinghousing', 'lodginghousing', 'eatinghousing', 'alehousing', 'brewhousing', 'coffeehousing', 'teahousing', 'washousing', 'bakehousing', 'smokehousing', 'springhousing', 'millhousing', 'gatehousing', 'tollhousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'firehouse', 'lighthouse', 'slaughterhouse', 'packinghouse', 'countinghouse', 'clearinghouse', 'boardinghouse', 'lodginghouse', 'eatinghouse', 'alehouse', 'brewhouse', 'coffeehouse', 'teahouse', 'washouse', 'bakehouse', 'smokehouse', 'springhouse', 'millhouse', 'gatehouse', 'tollhouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_guardhoused_watchhoused_pumphoused_enginehoused_carriagehoused_coachhoused_doghoused_cathoused_birdhoused_pigeonhoused_henhoused_stablehoused_cowhoused_pighoused_sheephoused_goathoused_monkeyhoused_lionhoused_tigerhoused_bearhoused_review():
    # Regression: how/is well-guardhoused, well-watchhoused, well-pumphoused, well-enginehoused, well-carriagehoused, well-coachhoused, well-doghoused, well-cathoused, well-birdhoused, well-pigeonhoused, well-henhoused, well-stablehoused, well-cowhoused, well-pighoused, well-sheephoused, well-goathoused, well-monkeyhoused, well-lionhoused, well-tigerhoused, well-bearhoused assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-guardhoused", "well guardhoused",
        "well-watchhoused", "well watchhoused",
        "well-pumphoused", "well pumphoused",
        "well-enginehoused", "well enginehoused",
        "well-carriagehoused", "well carriagehoused",
        "well-coachhoused", "well coachhoused",
        "well-doghoused", "well doghoused",
        "well-cathoused", "well cathoused",
        "well-birdhoused", "well birdhoused",
        "well-pigeonhoused", "well pigeonhoused",
        "well-henhoused", "well henhoused",
        "well-stablehoused", "well stablehoused",
        "well-cowhoused", "well cowhoused",
        "well-pighoused", "well pighoused",
        "well-sheephoused", "well sheephoused",
        "well-goathoused", "well goathoused",
        "well-monkeyhoused", "well monkeyhoused",
        "well-lionhoused", "well lionhoused",
        "well-tigerhoused", "well tigerhoused",
        "well-bearhoused", "well bearhoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-guardhoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-bearhoused?") == TASK_GENERATE
    assert detect_task("write well-watchhoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-guardhoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-tollhoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate. Excluded, re-probed this run: well-glazed already reviews; well-drained already reviews and well-slow-cooked, whose gerund already reviews; well-hardened and well-stiffened (gerund/noun already review in part); well-polished, well-seeded and well-folded already review; well-audited and well-exchanged, whose gerunds and nouns already review; well-certified, well-licensed, well-permitted, well-authorized, well-approved and well-accepted stay split-excluded (how-form generates, is-form already reviews); well-cached and well-coordinated stay excluded; well-dyed, well-bleached, well-ironed, well-pressed, well-patched, well-carved and well-sealed already review; well-scaffolded already reviews; well-warehoused already reviews.
    for gerund in (
        'guardhousing', 'watchhousing', 'pumphousing', 'enginehousing', 'carriagehousing', 'coachhousing', 'doghousing', 'cathousing', 'birdhousing', 'pigeonhousing', 'henhousing', 'stablehousing', 'cowhousing', 'pighousing', 'sheephousing', 'goathousing', 'monkeyhousing', 'lionhousing', 'tigerhousing', 'bearhousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'guardhouse', 'watchhouse', 'pumphouse', 'enginehouse', 'carriagehouse', 'coachhouse', 'doghouse', 'cathouse', 'birdhouse', 'pigeonhouse', 'henhouse', 'stablehouse', 'cowhouse', 'pighouse', 'sheephouse', 'goathouse', 'monkeyhouse', 'lionhouse', 'tigerhouse', 'bearhouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_wolfhoused_foxhoused_deerhoused_rabbithoused_mousehoused_rathoused_bathoused_snakehoused_froghoused_turtlehoused_fishhoused_crabhoused_beehoused_anthoused_spiderhoused_wormhoused_snailhoused_duckhoused_goosehoused_turkeyhoused_review():
    # Regression: how/is well-wolfhoused, well-foxhoused, well-deerhoused, well-rabbithoused, well-mousehoused, well-rathoused, well-bathoused, well-snakehoused, well-froghoused, well-turtlehoused, well-fishhoused, well-crabhoused, well-beehoused, well-anthoused, well-spiderhoused, well-wormhoused, well-snailhoused, well-duckhoused, well-goosehoused, well-turkeyhoused assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-wolfhoused", "well wolfhoused",
        "well-foxhoused", "well foxhoused",
        "well-deerhoused", "well deerhoused",
        "well-rabbithoused", "well rabbithoused",
        "well-mousehoused", "well mousehoused",
        "well-rathoused", "well rathoused",
        "well-bathoused", "well bathoused",
        "well-snakehoused", "well snakehoused",
        "well-froghoused", "well froghoused",
        "well-turtlehoused", "well turtlehoused",
        "well-fishhoused", "well fishhoused",
        "well-crabhoused", "well crabhoused",
        "well-beehoused", "well beehoused",
        "well-anthoused", "well anthoused",
        "well-spiderhoused", "well spiderhoused",
        "well-wormhoused", "well wormhoused",
        "well-snailhoused", "well snailhoused",
        "well-duckhoused", "well duckhoused",
        "well-goosehoused", "well goosehoused",
        "well-turkeyhoused", "well turkeyhoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-wolfhoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-turkeyhoused?") == TASK_GENERATE
    assert detect_task("write well-foxhoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-wolfhoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-bearhoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'wolfhousing', 'foxhousing', 'deerhousing', 'rabbithousing', 'mousehousing',
        'rathousing', 'bathousing', 'snakehousing', 'froghousing', 'turtlehousing',
        'fishhousing', 'crabhousing', 'beehousing', 'anthousing', 'spiderhousing',
        'wormhousing', 'snailhousing', 'duckhousing', 'goosehousing', 'turkeyhousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'wolfhouse', 'foxhouse', 'deerhouse', 'rabbithouse', 'mousehouse', 'rathouse', 'bathouse', 'snakehouse', 'froghouse', 'turtlehouse', 'fishhouse', 'crabhouse', 'beehouse', 'anthouse', 'spiderhouse', 'wormhouse', 'snailhouse', 'duckhouse', 'goosehouse', 'turkeyhouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_elephanthoused_zebrahoused_giraffehoused_kangaroohoused_koalahoused_pandahoused_hippohoused_rhinohoused_crocodilehoused_alligatorhoused_penguinhoused_owlhoused_eaglehoused_hawkhoused_falconhoused_crowhoused_ravenhoused_sparrowhoused_robinhoused_finchhoused_review():
    # Regression: how/is well-elephanthoused, well-zebrahoused, well-giraffehoused, well-kangaroohoused, well-koalahoused, well-pandahoused, well-hippohoused, well-rhinohoused, well-crocodilehoused, well-alligatorhoused, well-penguinhoused, well-owlhoused, well-eaglehoused, well-hawkhoused, well-falconhoused, well-crowhoused, well-ravenhoused, well-sparrowhoused, well-robinhoused, well-finchhoused assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-elephanthoused", "well elephanthoused",
        "well-zebrahoused", "well zebrahoused",
        "well-giraffehoused", "well giraffehoused",
        "well-kangaroohoused", "well kangaroohoused",
        "well-koalahoused", "well koalahoused",
        "well-pandahoused", "well pandahoused",
        "well-hippohoused", "well hippohoused",
        "well-rhinohoused", "well rhinohoused",
        "well-crocodilehoused", "well crocodilehoused",
        "well-alligatorhoused", "well alligatorhoused",
        "well-penguinhoused", "well penguinhoused",
        "well-owlhoused", "well owlhoused",
        "well-eaglehoused", "well eaglehoused",
        "well-hawkhoused", "well hawkhoused",
        "well-falconhoused", "well falconhoused",
        "well-crowhoused", "well crowhoused",
        "well-ravenhoused", "well ravenhoused",
        "well-sparrowhoused", "well sparrowhoused",
        "well-robinhoused", "well robinhoused",
        "well-finchhoused", "well finchhoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-elephanthoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-finchhoused?") == TASK_GENERATE
    assert detect_task("write well-zebrahoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-elephanthoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-turkeyhoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'elephanthousing', 'zebrahousing', 'giraffehousing', 'kangaroohousing', 'koalahousing', 'pandahousing', 'hippohousing', 'rhinohousing', 'crocodilehousing', 'alligatorhousing', 'penguinhousing', 'owlhousing', 'eaglehousing', 'hawkhousing', 'falconhousing', 'crowhousing', 'ravenhousing', 'sparrowhousing', 'robinhousing', 'finchhousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'elephanthouse', 'zebrahouse', 'giraffehouse', 'kangaroohouse', 'koalahouse', 'pandahouse', 'hippohouse', 'rhinohouse', 'crocodilehouse', 'alligatorhouse', 'penguinhouse', 'owlhouse', 'eaglehouse', 'hawkhouse', 'falconhouse', 'crowhouse', 'ravenhouse', 'sparrowhouse', 'robinhouse', 'finchhouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_chickenhoused_larkhoused_wrenhoused_dovehoused_swanhoused_cranehoused_storkhoused_heronhoused_ibishoused_emuhoused_ostrichhoused_peacockhoused_parrothoused_canaryhoused_flamingohoused_pelicanhoused_seagullhoused_puffinhoused_kiwihoused_moosehoused_review():
    # Regression: how/is well-chickenhoused, well-larkhoused, well-wrenhoused, well-dovehoused, well-swanhoused, well-cranehoused, well-storkhoused, well-heronhoused, well-ibishoused, well-emuhoused, well-ostrichhoused, well-peacockhoused, well-parrothoused, well-canaryhoused, well-flamingohoused, well-pelicanhoused, well-seagullhoused, well-puffinhoused, well-kiwihoused, well-moosehoused assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-chickenhoused", "well chickenhoused",
        "well-larkhoused", "well larkhoused",
        "well-wrenhoused", "well wrenhoused",
        "well-dovehoused", "well dovehoused",
        "well-swanhoused", "well swanhoused",
        "well-cranehoused", "well cranehoused",
        "well-storkhoused", "well storkhoused",
        "well-heronhoused", "well heronhoused",
        "well-ibishoused", "well ibishoused",
        "well-emuhoused", "well emuhoused",
        "well-ostrichhoused", "well ostrichhoused",
        "well-peacockhoused", "well peacockhoused",
        "well-parrothoused", "well parrothoused",
        "well-canaryhoused", "well canaryhoused",
        "well-flamingohoused", "well flamingohoused",
        "well-pelicanhoused", "well pelicanhoused",
        "well-seagullhoused", "well seagullhoused",
        "well-puffinhoused", "well puffinhoused",
        "well-kiwihoused", "well kiwihoused",
        "well-moosehoused", "well moosehoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-chickenhoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-moosehoused?") == TASK_GENERATE
    assert detect_task("write well-larkhoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-chickenhoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-finchhoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'chickenhousing', 'larkhousing', 'wrenhousing', 'dovehousing', 'swanhousing', 'cranehousing', 'storkhousing', 'heronhousing', 'ibishousing', 'emuhousing', 'ostrichhousing', 'peacockhousing', 'parrothousing', 'canaryhousing', 'flamingohousing', 'pelicanhousing', 'seagullhousing', 'puffinhousing', 'kiwihousing', 'moosehousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'chickenhouse', 'larkhouse', 'wrenhouse', 'dovehouse', 'swanhouse', 'cranehouse', 'storkhouse', 'heronhouse', 'ibishouse', 'emuhouse', 'ostrichhouse', 'peacockhouse', 'parrothouse', 'canaryhouse', 'flamingohouse', 'pelicanhouse', 'seagullhouse', 'puffinhouse', 'kiwihouse', 'moosehouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_buffalohoused_bisonhoused_yakhoused_llamahoused_alpacahoused_donkeyhoused_mulehoused_horsehoused_camelhoused_reindeerhoused_caribouhoused_elkhoused_antelopehoused_gazellehoused_impalahoused_wildebeesthoused_springbockhoused_oryxhoused_kuduhoused_elandhoused_review():
    # Regression: how/is well-buffalohoused, well-bisonhoused, well-yakhoused, well-llamahoused, well-alpacahoused, well-donkeyhoused, well-mulehoused, well-horsehoused, well-camelhoused, well-reindeerhoused, well-caribouhoused, well-elkhoused, well-antelopehoused, well-gazellehoused, well-impalahoused, well-wildebeesthoused, well-springbockhoused, well-oryxhoused, well-kuduhoused, well-elandhoused assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-buffalohoused", "well buffalohoused",
        "well-bisonhoused", "well bisonhoused",
        "well-yakhoused", "well yakhoused",
        "well-llamahoused", "well llamahoused",
        "well-alpacahoused", "well alpacahoused",
        "well-donkeyhoused", "well donkeyhoused",
        "well-mulehoused", "well mulehoused",
        "well-horsehoused", "well horsehoused",
        "well-camelhoused", "well camelhoused",
        "well-reindeerhoused", "well reindeerhoused",
        "well-caribouhoused", "well caribouhoused",
        "well-elkhoused", "well elkhoused",
        "well-antelopehoused", "well antelopehoused",
        "well-gazellehoused", "well gazellehoused",
        "well-impalahoused", "well impalahoused",
        "well-wildebeesthoused", "well wildebeesthoused",
        "well-springbockhoused", "well springbockhoused",
        "well-oryxhoused", "well oryxhoused",
        "well-kuduhoused", "well kuduhoused",
        "well-elandhoused", "well elandhoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-buffalohoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-elandhoused?") == TASK_GENERATE
    assert detect_task("write well-bisonhoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-buffalohoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-moosehoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'buffalohousing', 'bisonhousing', 'yakhousing', 'llamahousing', 'alpacahousing', 'donkeyhousing', 'mulehousing', 'horsehousing', 'camelhousing', 'reindeerhousing', 'caribouhousing', 'elkhousing', 'antelopehousing', 'gazellehousing', 'impalahousing', 'wildebeesthousing', 'springbockhousing', 'oryxhousing', 'kuduhousing', 'elandhousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'buffalohouse', 'bisonhouse', 'yakhouse', 'llamahouse', 'alpacahouse', 'donkeyhouse', 'mulehouse', 'horsehouse', 'camelhouse', 'reindeerhouse', 'caribouhouse', 'elkhouse', 'antelopehouse', 'gazellehouse', 'impalahouse', 'wildebeesthouse', 'springbockhouse', 'oryxhouse', 'kuduhouse', 'elandhouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_hartebeesthoused_gnuhoused_blesbokhoused_bontebokhoused_topihoused_tsessebehoused_dikdikhoused_steenbokhoused_duikerhoused_klipspringerhoused_oribihoused_reedbuckhoused_waterbuckhoused_lechwehoused_pukuhoused_kobhoused_sitatungahoused_nyalahoused_bushbuckhoused_bongohoused_review():
    # Regression: how/is well-hartebeesthoused, well-gnuhoused, well-blesbokhoused, well-bontebokhoused, well-topihoused, well-tsessebehoused, well-dikdikhoused, well-steenbokhoused, well-duikerhoused, well-klipspringerhoused, well-oribihoused, well-reedbuckhoused, well-waterbuckhoused, well-lechwehoused, well-pukuhoused, well-kobhoused, well-sitatungahoused, well-nyalahoused, well-bushbuckhoused, well-bongohoused assessment
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-hartebeesthoused", "well hartebeesthoused",
        "well-gnuhoused", "well gnuhoused",
        "well-blesbokhoused", "well blesbokhoused",
        "well-bontebokhoused", "well bontebokhoused",
        "well-topihoused", "well topihoused",
        "well-tsessebehoused", "well tsessebehoused",
        "well-dikdikhoused", "well dikdikhoused",
        "well-steenbokhoused", "well steenbokhoused",
        "well-duikerhoused", "well duikerhoused",
        "well-klipspringerhoused", "well klipspringerhoused",
        "well-oribihoused", "well oribihoused",
        "well-reedbuckhoused", "well reedbuckhoused",
        "well-waterbuckhoused", "well waterbuckhoused",
        "well-lechwehoused", "well lechwehoused",
        "well-pukuhoused", "well pukuhoused",
        "well-kobhoused", "well kobhoused",
        "well-sitatungahoused", "well sitatungahoused",
        "well-nyalahoused", "well nyalahoused",
        "well-bushbuckhoused", "well bushbuckhoused",
        "well-bongohoused", "well bongohoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-hartebeesthoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-bongohoused?") == TASK_GENERATE
    assert detect_task("write well-gnuhoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-hartebeesthoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-elandhoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'hartebeesthousing', 'gnuhousing', 'blesbokhousing', 'bontebokhousing', 'topihousing', 'tsessebehousing', 'dikdikhousing', 'steenbokhousing', 'duikerhousing', 'klipspringerhousing', 'oribihousing', 'reedbuckhousing', 'waterbuckhousing', 'lechwehousing', 'pukuhousing', 'kobhousing', 'sitatungahousing', 'nyalahousing', 'bushbuckhousing', 'bongohousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'hartebeesthouse', 'gnuhouse', 'blesbokhouse', 'bontebokhouse', 'topihouse', 'tsessebehouse', 'dikdikhouse', 'steenbokhouse', 'duikerhouse', 'klipspringerhouse', 'oribihouse', 'reedbuckhouse', 'waterbuckhouse', 'lechwehouse', 'pukuhouse', 'kobhouse', 'sitatungahouse', 'nyalahouse', 'bushbuckhouse', 'bongohouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_sablehoused_roanhoused_gemsbokhoused_addaxhoused_dibataghoused_gerenukhoused_hirolahoused_korrigumhoused_sassabyhoused_blackbuckhoused_chinkarahoused_nilgaihoused_saigahoused_chiruhoused_pronghornhoused_serowhoused_goralhoused_takinhoused_muskdeerhoused_muntjachoused_review():
    # Regression: how/is well-sablehoused, well-roanhoused, well-gemsbokhoused, well-addaxhoused, well-dibataghoused, well-gerenukhoused, well-hirolahoused, well-korrigumhoused, well-sassabyhoused, well-blackbuckhoused, well-chinkarahoused, well-nilgaihoused, well-saigahoused, well-chiruhoused, well-pronghornhoused, well-serowhoused, well-goralhoused, well-takinhoused, well-muskdeerhoused, well-muntjachoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-sablehoused", "well sablehoused",
        "well-roanhoused", "well roanhoused",
        "well-gemsbokhoused", "well gemsbokhoused",
        "well-addaxhoused", "well addaxhoused",
        "well-dibataghoused", "well dibataghoused",
        "well-gerenukhoused", "well gerenukhoused",
        "well-hirolahoused", "well hirolahoused",
        "well-korrigumhoused", "well korrigumhoused",
        "well-sassabyhoused", "well sassabyhoused",
        "well-blackbuckhoused", "well blackbuckhoused",
        "well-chinkarahoused", "well chinkarahoused",
        "well-nilgaihoused", "well nilgaihoused",
        "well-saigahoused", "well saigahoused",
        "well-chiruhoused", "well chiruhoused",
        "well-pronghornhoused", "well pronghornhoused",
        "well-serowhoused", "well serowhoused",
        "well-goralhoused", "well goralhoused",
        "well-takinhoused", "well takinhoused",
        "well-muskdeerhoused", "well muskdeerhoused",
        "well-muntjachoused", "well muntjachoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-sablehoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-muntjachoused?") == TASK_GENERATE
    assert detect_task("write well-roanhoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-sablehoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-bongohoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'sablehousing', 'roanhousing', 'gemsbokhousing', 'addaxhousing', 'dibataghousing', 'gerenukhousing', 'hirolahousing', 'korrigumhousing', 'sassabyhousing', 'blackbuckhousing', 'chinkarahousing', 'nilgaihousing', 'saigahousing', 'chiruhousing', 'pronghornhousing', 'serowhousing', 'goralhousing', 'takinhousing', 'muskdeerhousing', 'muntjachousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'sablehouse', 'roanhouse', 'gemsbokhouse', 'addaxhouse', 'dibataghouse', 'gerenukhouse', 'hirolahouse', 'korrigumhouse', 'sassabyhouse', 'blackbuckhouse', 'chinkarahouse', 'nilgaihouse', 'saigahouse', 'chiruhouse', 'pronghornhouse', 'serowhouse', 'goralhouse', 'takinhouse', 'muskdeerhouse', 'muntjachouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_puduhoused_brockethoused_mazamahoused_huemulhoused_tarucahoused_sambarhoused_chitalhoused_axisdeerhoused_hogdeerhoused_barasinghahoused_fallowdeerhoused_roedeerhoused_reddeerhoused_sikadeerhoused_whitetailhoused_muledeerhoused_wapitihoused_muskoxhoused_bharalhoused_argalihoused_review():
    # Regression: how/is well-puduhoused, well-brockethoused, well-mazamahoused, well-huemulhoused, well-tarucahoused, well-sambarhoused, well-chitalhoused, well-axisdeerhoused, well-hogdeerhoused, well-barasinghahoused, well-fallowdeerhoused, well-roedeerhoused, well-reddeerhoused, well-sikadeerhoused, well-whitetailhoused, well-muledeerhoused, well-wapitihoused, well-muskoxhoused, well-bharalhoused, well-argalihoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-puduhoused", "well puduhoused",
        "well-brockethoused", "well brockethoused",
        "well-mazamahoused", "well mazamahoused",
        "well-huemulhoused", "well huemulhoused",
        "well-tarucahoused", "well tarucahoused",
        "well-sambarhoused", "well sambarhoused",
        "well-chitalhoused", "well chitalhoused",
        "well-axisdeerhoused", "well axisdeerhoused",
        "well-hogdeerhoused", "well hogdeerhoused",
        "well-barasinghahoused", "well barasinghahoused",
        "well-fallowdeerhoused", "well fallowdeerhoused",
        "well-roedeerhoused", "well roedeerhoused",
        "well-reddeerhoused", "well reddeerhoused",
        "well-sikadeerhoused", "well sikadeerhoused",
        "well-whitetailhoused", "well whitetailhoused",
        "well-muledeerhoused", "well muledeerhoused",
        "well-wapitihoused", "well wapitihoused",
        "well-muskoxhoused", "well muskoxhoused",
        "well-bharalhoused", "well bharalhoused",
        "well-argalihoused", "well argalihoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-puduhoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-argalihoused?") == TASK_GENERATE
    assert detect_task("write well-brockethoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-puduhoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-muntjachoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'puduhousing', 'brockethousing', 'mazamahousing', 'huemulhousing', 'tarucahousing', 'sambarhousing', 'chitalhousing', 'axisdeerhousing', 'hogdeerhousing', 'barasinghahousing', 'fallowdeerhousing', 'roedeerhousing', 'reddeerhousing', 'sikadeerhousing', 'whitetailhousing', 'muledeerhousing', 'wapitihousing', 'muskoxhousing', 'bharalhousing', 'argalihousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'puduhouse', 'brockethouse', 'mazamahouse', 'huemulhouse', 'tarucahouse', 'sambarhouse', 'chitalhouse', 'axisdeerhouse', 'hogdeerhouse', 'barasinghahouse', 'fallowdeerhouse', 'roedeerhouse', 'reddeerhouse', 'sikadeerhouse', 'whitetailhouse', 'muledeerhouse', 'wapitihouse', 'muskoxhouse', 'bharalhouse', 'argalihouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_mouflonhoused_urialhoused_ibexhoused_markhorhoused_tahrhoused_chamoishoused_aoudadhoused_bighornhoused_thinhornhoused_dallsheephoused_stonesheephoused_mountaingoathoused_nilgiritahrhoused_himalayantahrhoused_arabiantahrhoused_pyreneanchamoishoused_appenninechamoishoused_balkansheephoused_corsicansheephoused_soaysheephoused_review():
    # Regression: how/is well-mouflonhoused, well-urialhoused, well-ibexhoused, well-markhorhoused, well-tahrhoused, well-chamoishoused, well-aoudadhoused, well-bighornhoused, well-thinhornhoused, well-dallsheephoused, well-stonesheephoused, well-mountaingoathoused, well-nilgiritahrhoused, well-himalayantahrhoused, well-arabiantahrhoused, well-pyreneanchamoishoused, well-appenninechamoishoused, well-balkansheephoused, well-corsicansheephoused, well-soaysheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-mouflonhoused", "well mouflonhoused",
        "well-urialhoused", "well urialhoused",
        "well-ibexhoused", "well ibexhoused",
        "well-markhorhoused", "well markhorhoused",
        "well-tahrhoused", "well tahrhoused",
        "well-chamoishoused", "well chamoishoused",
        "well-aoudadhoused", "well aoudadhoused",
        "well-bighornhoused", "well bighornhoused",
        "well-thinhornhoused", "well thinhornhoused",
        "well-dallsheephoused", "well dallsheephoused",
        "well-stonesheephoused", "well stonesheephoused",
        "well-mountaingoathoused", "well mountaingoathoused",
        "well-nilgiritahrhoused", "well nilgiritahrhoused",
        "well-himalayantahrhoused", "well himalayantahrhoused",
        "well-arabiantahrhoused", "well arabiantahrhoused",
        "well-pyreneanchamoishoused", "well pyreneanchamoishoused",
        "well-appenninechamoishoused", "well appenninechamoishoused",
        "well-balkansheephoused", "well balkansheephoused",
        "well-corsicansheephoused", "well corsicansheephoused",
        "well-soaysheephoused", "well soaysheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-mouflonhoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-soaysheephoused?") == TASK_GENERATE
    assert detect_task("write well-urialhoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-mouflonhoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-argalihoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'mouflonhousing', 'urialhousing', 'ibexhousing', 'markhorhousing', 'tahrhousing', 'chamoishousing', 'aoudadhousing', 'bighornhousing', 'thinhornhousing', 'dallsheephousing', 'stonesheephousing', 'mountaingoathousing', 'nilgiritahrhousing', 'himalayantahrhousing', 'arabiantahrhousing', 'pyreneanchamoishousing', 'appenninechamoishousing', 'balkansheephousing', 'corsicansheephousing', 'soaysheephousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'mouflonhouse', 'urialhouse', 'ibexhouse', 'markhorhouse', 'tahrhouse', 'chamoishouse', 'aoudadhouse', 'bighornhouse', 'thinhornhouse', 'dallsheephouse', 'stonesheephouse', 'mountaingoathouse', 'nilgiritahrhouse', 'himalayantahrhouse', 'arabiantahrhouse', 'pyreneanchamoishouse', 'appenninechamoishouse', 'balkansheephouse', 'corsicansheephouse', 'soaysheephouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_hebrideansheephoused_manxsheephoused_shetlandsheephoused_jacobsheephoused_dorsetsheephoused_suffolksheephoused_hampshiresheephoused_southdownsheephoused_ryelandsheephoused_cotswoldsheephoused_lincolnsheephoused_leicestersheephoused_wensleydalesheephoused_teeswatersheephoused_borderleicestersheephoused_bluefacedleicestersheephoused_cheviotsheephoused_blackfacesheephoused_swaledalesheephoused_herdwicksheephoused_review():
    # Regression: how/is well-hebrideansheephoused, well-manxsheephoused, well-shetlandsheephoused, well-jacobsheephoused, well-dorsetsheephoused, well-suffolksheephoused, well-hampshiresheephoused, well-southdownsheephoused, well-ryelandsheephoused, well-cotswoldsheephoused, well-lincolnsheephoused, well-leicestersheephoused, well-wensleydalesheephoused, well-teeswatersheephoused, well-borderleicestersheephoused, well-bluefacedleicestersheephoused, well-cheviotsheephoused, well-blackfacesheephoused, well-swaledalesheephoused, well-herdwicksheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-hebrideansheephoused", "well hebrideansheephoused",
        "well-manxsheephoused", "well manxsheephoused",
        "well-shetlandsheephoused", "well shetlandsheephoused",
        "well-jacobsheephoused", "well jacobsheephoused",
        "well-dorsetsheephoused", "well dorsetsheephoused",
        "well-suffolksheephoused", "well suffolksheephoused",
        "well-hampshiresheephoused", "well hampshiresheephoused",
        "well-southdownsheephoused", "well southdownsheephoused",
        "well-ryelandsheephoused", "well ryelandsheephoused",
        "well-cotswoldsheephoused", "well cotswoldsheephoused",
        "well-lincolnsheephoused", "well lincolnsheephoused",
        "well-leicestersheephoused", "well leicestersheephoused",
        "well-wensleydalesheephoused", "well wensleydalesheephoused",
        "well-teeswatersheephoused", "well teeswatersheephoused",
        "well-borderleicestersheephoused", "well borderleicestersheephoused",
        "well-bluefacedleicestersheephoused", "well bluefacedleicestersheephoused",
        "well-cheviotsheephoused", "well cheviotsheephoused",
        "well-blackfacesheephoused", "well blackfacesheephoused",
        "well-swaledalesheephoused", "well swaledalesheephoused",
        "well-herdwicksheephoused", "well herdwicksheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-hebrideansheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-herdwicksheephoused?") == TASK_GENERATE
    assert detect_task("write well-manxsheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-hebrideansheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-soaysheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'hebrideansheephousing', 'manxsheephousing', 'shetlandsheephousing', 'jacobsheephousing', 'dorsetsheephousing', 'suffolksheephousing', 'hampshiresheephousing', 'southdownsheephousing', 'ryelandsheephousing', 'cotswoldsheephousing', 'lincolnsheephousing', 'leicestersheephousing', 'wensleydalesheephousing', 'teeswatersheephousing', 'borderleicestersheephousing', 'bluefacedleicestersheephousing', 'cheviotsheephousing', 'blackfacesheephousing', 'swaledalesheephousing', 'herdwicksheephousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'hebrideansheephouse', 'manxsheephouse', 'shetlandsheephouse', 'jacobsheephouse', 'dorsetsheephouse', 'suffolksheephouse', 'hampshiresheephouse', 'southdownsheephouse', 'ryelandsheephouse', 'cotswoldsheephouse', 'lincolnsheephouse', 'leicestersheephouse', 'wensleydalesheephouse', 'teeswatersheephouse', 'borderleicestersheephouse', 'bluefacedleicestersheephouse', 'cheviotsheephouse', 'blackfacesheephouse', 'swaledalesheephouse', 'herdwicksheephouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_romneysheephoused_merinosheephoused_rambouilletsheephoused_corriedalesheephoused_polypaysheephoused_targheesheephoused_columbiasheephoused_debouilletsheephoused_finnsheephoused_icelandicsheephoused_gotlandsheephoused_romanovsheephoused_katahdinsheephoused_dorpersheephoused_stcroixsheephoused_barbadossheephoused_texelsheephoused_charollaissheephoused_zwartblessheephoused_shropshiresheephoused_review():
    # Regression: how/is well-romneysheephoused, well-merinosheephoused, well-rambouilletsheephoused, well-corriedalesheephoused, well-polypaysheephoused, well-targheesheephoused, well-columbiasheephoused, well-debouilletsheephoused, well-finnsheephoused, well-icelandicsheephoused, well-gotlandsheephoused, well-romanovsheephoused, well-katahdinsheephoused, well-dorpersheephoused, well-stcroixsheephoused, well-barbadossheephoused, well-texelsheephoused, well-charollaissheephoused, well-zwartblessheephoused, well-shropshiresheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-romneysheephoused", "well romneysheephoused",
        "well-merinosheephoused", "well merinosheephoused",
        "well-rambouilletsheephoused", "well rambouilletsheephoused",
        "well-corriedalesheephoused", "well corriedalesheephoused",
        "well-polypaysheephoused", "well polypaysheephoused",
        "well-targheesheephoused", "well targheesheephoused",
        "well-columbiasheephoused", "well columbiasheephoused",
        "well-debouilletsheephoused", "well debouilletsheephoused",
        "well-finnsheephoused", "well finnsheephoused",
        "well-icelandicsheephoused", "well icelandicsheephoused",
        "well-gotlandsheephoused", "well gotlandsheephoused",
        "well-romanovsheephoused", "well romanovsheephoused",
        "well-katahdinsheephoused", "well katahdinsheephoused",
        "well-dorpersheephoused", "well dorpersheephoused",
        "well-stcroixsheephoused", "well stcroixsheephoused",
        "well-barbadossheephoused", "well barbadossheephoused",
        "well-texelsheephoused", "well texelsheephoused",
        "well-charollaissheephoused", "well charollaissheephoused",
        "well-zwartblessheephoused", "well zwartblessheephoused",
        "well-shropshiresheephoused", "well shropshiresheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-romneysheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-shropshiresheephoused?") == TASK_GENERATE
    assert detect_task("write well-merinosheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-romneysheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-herdwicksheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'romneysheephousing', 'merinosheephousing', 'rambouilletsheephousing', 'corriedalesheephousing', 'polypaysheephousing', 'targheesheephousing', 'columbiasheephousing', 'debouilletsheephousing', 'finnsheephousing', 'icelandicsheephousing', 'gotlandsheephousing', 'romanovsheephousing', 'katahdinsheephousing', 'dorpersheephousing', 'stcroixsheephousing', 'barbadossheephousing', 'texelsheephousing', 'charollaissheephousing', 'zwartblessheephousing', 'shropshiresheephousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'romneysheephouse', 'merinosheephouse', 'rambouilletsheephouse', 'corriedalesheephouse', 'polypaysheephouse', 'targheesheephouse', 'columbiasheephouse', 'debouilletsheephouse', 'finnsheephouse', 'icelandicsheephouse', 'gotlandsheephouse', 'romanovsheephouse', 'katahdinsheephouse', 'dorpersheephouse', 'stcroixsheephouse', 'barbadossheephouse', 'texelsheephouse', 'charollaissheephouse', 'zwartblessheephouse', 'shropshiresheephouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_oxfordsheephoused_northcountrycheviotsheephoused_southcountrycheviotsheephoused_hillradnorsheephoused_kerryhillsheephoused_llanwenogsheephoused_balwensheephoused_badgerfacesheephoused_torwensheephoused_tordusheephoused_whitefacedwoodlandsheephoused_derbyshiregritstonesheephoused_lonksheephoused_roughfellsheephoused_dalesbredsheephoused_mashamsheephoused_greyfacesheephoused_scotchmulesheephoused_welshmulesheephoused_lleynsheephoused_review():
    # Regression: how/is well-oxfordsheephoused, well-northcountrycheviotsheephoused, well-southcountrycheviotsheephoused, well-hillradnorsheephoused, well-kerryhillsheephoused, well-llanwenogsheephoused, well-balwensheephoused, well-badgerfacesheephoused, well-torwensheephoused, well-tordusheephoused, well-whitefacedwoodlandsheephoused, well-derbyshiregritstonesheephoused, well-lonksheephoused, well-roughfellsheephoused, well-dalesbredsheephoused, well-mashamsheephoused, well-greyfacesheephoused, well-scotchmulesheephoused, well-welshmulesheephoused, well-lleynsheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-oxfordsheephoused", "well oxfordsheephoused",
        "well-northcountrycheviotsheephoused", "well northcountrycheviotsheephoused",
        "well-southcountrycheviotsheephoused", "well southcountrycheviotsheephoused",
        "well-hillradnorsheephoused", "well hillradnorsheephoused",
        "well-kerryhillsheephoused", "well kerryhillsheephoused",
        "well-llanwenogsheephoused", "well llanwenogsheephoused",
        "well-balwensheephoused", "well balwensheephoused",
        "well-badgerfacesheephoused", "well badgerfacesheephoused",
        "well-torwensheephoused", "well torwensheephoused",
        "well-tordusheephoused", "well tordusheephoused",
        "well-whitefacedwoodlandsheephoused", "well whitefacedwoodlandsheephoused",
        "well-derbyshiregritstonesheephoused", "well derbyshiregritstonesheephoused",
        "well-lonksheephoused", "well lonksheephoused",
        "well-roughfellsheephoused", "well roughfellsheephoused",
        "well-dalesbredsheephoused", "well dalesbredsheephoused",
        "well-mashamsheephoused", "well mashamsheephoused",
        "well-greyfacesheephoused", "well greyfacesheephoused",
        "well-scotchmulesheephoused", "well scotchmulesheephoused",
        "well-welshmulesheephoused", "well welshmulesheephoused",
        "well-lleynsheephoused", "well lleynsheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-oxfordsheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-lleynsheephoused?") == TASK_GENERATE
    assert detect_task("write well-northcountrycheviotsheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-oxfordsheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-shropshiresheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'oxfordsheephousing', 'northcountrycheviotsheephousing', 'southcountrycheviotsheephousing', 'hillradnorsheephousing', 'kerryhillsheephousing', 'llanwenogsheephousing', 'balwensheephousing', 'badgerfacesheephousing', 'torwensheephousing', 'tordusheephousing', 'whitefacedwoodlandsheephousing', 'derbyshiregritstonesheephousing', 'lonksheephousing', 'roughfellsheephousing', 'dalesbredsheephousing', 'mashamsheephousing', 'greyfacesheephousing', 'scotchmulesheephousing', 'welshmulesheephousing', 'lleynsheephousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'oxfordsheephouse', 'northcountrycheviotsheephouse', 'southcountrycheviotsheephouse', 'hillradnorsheephouse', 'kerryhillsheephouse', 'llanwenogsheephouse', 'balwensheephouse', 'badgerfacesheephouse', 'torwensheephouse', 'tordusheephouse', 'whitefacedwoodlandsheephouse', 'derbyshiregritstonesheephouse', 'lonksheephouse', 'roughfellsheephouse', 'dalesbredsheephouse', 'mashamsheephouse', 'greyfacesheephouse', 'scotchmulesheephouse', 'welshmulesheephouse', 'lleynsheephouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_beulahspeckledfacesheephoused_castlemilkmooritsheephoused_manxloaghtansheephoused_portlandsheephoused_wiltshirehornsheephoused_dorsethornsheephoused_exmoorhornsheephoused_whitefacedartmoorsheephoused_devonclosewoolsheephoused_tordusheephoused_dartmoorgreyfacesheephoused_dartmoorwhitefacesheephoused_berrichondussheephoused_berrichonduchersheephoused_rougeouestsheephoused_iledefrancesheephoused_suffolkcrosssheephoused_hampshiredownsheephoused_oxforddownsheephoused_shropshirecrosssheephoused_review():
    # Regression: how/is well-beulahspeckledfacesheephoused, well-castlemilkmooritsheephoused, well-manxloaghtansheephoused, well-portlandsheephoused, well-wiltshirehornsheephoused, well-dorsethornsheephoused, well-exmoorhornsheephoused, well-whitefacedartmoorsheephoused, well-devonclosewoolsheephoused, well-tordusheephoused, well-dartmoorgreyfacesheephoused, well-dartmoorwhitefacesheephoused, well-berrichondussheephoused, well-berrichonduchersheephoused, well-rougeouestsheephoused, well-iledefrancesheephoused, well-suffolkcrosssheephoused, well-hampshiredownsheephoused, well-oxforddownsheephoused, well-shropshirecrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-beulahspeckledfacesheephoused", "well beulahspeckledfacesheephoused",
        "well-castlemilkmooritsheephoused", "well castlemilkmooritsheephoused",
        "well-manxloaghtansheephoused", "well manxloaghtansheephoused",
        "well-portlandsheephoused", "well portlandsheephoused",
        "well-wiltshirehornsheephoused", "well wiltshirehornsheephoused",
        "well-dorsethornsheephoused", "well dorsethornsheephoused",
        "well-exmoorhornsheephoused", "well exmoorhornsheephoused",
        "well-whitefacedartmoorsheephoused", "well whitefacedartmoorsheephoused",
        "well-devonclosewoolsheephoused", "well devonclosewoolsheephoused",
        "well-tordusheephoused", "well tordusheephoused",
        "well-dartmoorgreyfacesheephoused", "well dartmoorgreyfacesheephoused",
        "well-dartmoorwhitefacesheephoused", "well dartmoorwhitefacesheephoused",
        "well-berrichondussheephoused", "well berrichondussheephoused",
        "well-berrichonduchersheephoused", "well berrichonduchersheephoused",
        "well-rougeouestsheephoused", "well rougeouestsheephoused",
        "well-iledefrancesheephoused", "well iledefrancesheephoused",
        "well-suffolkcrosssheephoused", "well suffolkcrosssheephoused",
        "well-hampshiredownsheephoused", "well hampshiredownsheephoused",
        "well-oxforddownsheephoused", "well oxforddownsheephoused",
        "well-shropshirecrosssheephoused", "well shropshirecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-beulahspeckledfacesheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-shropshirecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-castlemilkmooritsheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-beulahspeckledfacesheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-lleynsheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in (
        'beulahspeckledfacesheephousing', 'castlemilkmooritsheephousing', 'manxloaghtansheephousing', 'portlandsheephousing', 'wiltshirehornsheephousing', 'dorsethornsheephousing', 'exmoorhornsheephousing', 'whitefacedartmoorsheephousing', 'devonclosewoolsheephousing', 'tordusheephousing', 'dartmoorgreyfacesheephousing', 'dartmoorwhitefacesheephousing', 'berrichondussheephousing', 'berrichonduchersheephousing', 'rougeouestsheephousing', 'iledefrancesheephousing', 'suffolkcrosssheephousing', 'hampshiredownsheephousing', 'oxforddownsheephousing', 'shropshirecrosssheephousing',
    ):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in (
        'beulahspeckledfacesheephouse', 'castlemilkmooritsheephouse', 'manxloaghtansheephouse', 'portlandsheephouse', 'wiltshirehornsheephouse', 'dorsethornsheephouse', 'exmoorhornsheephouse', 'whitefacedartmoorsheephouse', 'devonclosewoolsheephouse', 'tordusheephouse', 'dartmoorgreyfacesheephouse', 'dartmoorwhitefacesheephouse', 'berrichondussheephouse', 'berrichonduchersheephouse', 'rougeouestsheephouse', 'iledefrancesheephouse', 'suffolkcrosssheephouse', 'hampshiredownsheephouse', 'oxforddownsheephouse', 'shropshirecrosssheephouse',
    ):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_southdowncrosssheephoused_hampshirecrosssheephoused_dorsetcrosssheephoused_ryelandcrosssheephoused_cotswoldcrosssheephoused_lincolncrosssheephoused_leicestercrosssheephoused_wensleydalecrosssheephoused_teeswatercrosssheephoused_cheviotcrosssheephoused_blackfacecrosssheephoused_swaledalecrosssheephoused_herdwickcrosssheephoused_romneycrosssheephoused_merinocrosssheephoused_corriedalecrosssheephoused_polypaycrosssheephoused_targheecrosssheephoused_columbiacrosssheephoused_finncrosssheephoused_review():
    # Regression: how/is well-southdowncrosssheephoused, well-hampshirecrosssheephoused, well-dorsetcrosssheephoused, well-ryelandcrosssheephoused, well-cotswoldcrosssheephoused, well-lincolncrosssheephoused, well-leicestercrosssheephoused, well-wensleydalecrosssheephoused, well-teeswatercrosssheephoused, well-cheviotcrosssheephoused, well-blackfacecrosssheephoused, well-swaledalecrosssheephoused, well-herdwickcrosssheephoused, well-romneycrosssheephoused, well-merinocrosssheephoused, well-corriedalecrosssheephoused, well-polypaycrosssheephoused, well-targheecrosssheephoused, well-columbiacrosssheephoused, well-finncrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-southdowncrosssheephoused", "well southdowncrosssheephoused",
        "well-hampshirecrosssheephoused", "well hampshirecrosssheephoused",
        "well-dorsetcrosssheephoused", "well dorsetcrosssheephoused",
        "well-ryelandcrosssheephoused", "well ryelandcrosssheephoused",
        "well-cotswoldcrosssheephoused", "well cotswoldcrosssheephoused",
        "well-lincolncrosssheephoused", "well lincolncrosssheephoused",
        "well-leicestercrosssheephoused", "well leicestercrosssheephoused",
        "well-wensleydalecrosssheephoused", "well wensleydalecrosssheephoused",
        "well-teeswatercrosssheephoused", "well teeswatercrosssheephoused",
        "well-cheviotcrosssheephoused", "well cheviotcrosssheephoused",
        "well-blackfacecrosssheephoused", "well blackfacecrosssheephoused",
        "well-swaledalecrosssheephoused", "well swaledalecrosssheephoused",
        "well-herdwickcrosssheephoused", "well herdwickcrosssheephoused",
        "well-romneycrosssheephoused", "well romneycrosssheephoused",
        "well-merinocrosssheephoused", "well merinocrosssheephoused",
        "well-corriedalecrosssheephoused", "well corriedalecrosssheephoused",
        "well-polypaycrosssheephoused", "well polypaycrosssheephoused",
        "well-targheecrosssheephoused", "well targheecrosssheephoused",
        "well-columbiacrosssheephoused", "well columbiacrosssheephoused",
        "well-finncrosssheephoused", "well finncrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-southdowncrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-finncrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-hampshirecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-southdowncrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-shropshirecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('southdowncrosssheephousing', 'hampshirecrosssheephousing', 'dorsetcrosssheephousing', 'ryelandcrosssheephousing', 'cotswoldcrosssheephousing', 'lincolncrosssheephousing', 'leicestercrosssheephousing', 'wensleydalecrosssheephousing', 'teeswatercrosssheephousing', 'cheviotcrosssheephousing', 'blackfacecrosssheephousing', 'swaledalecrosssheephousing', 'herdwickcrosssheephousing', 'romneycrosssheephousing', 'merinocrosssheephousing', 'corriedalecrosssheephousing', 'polypaycrosssheephousing', 'targheecrosssheephousing', 'columbiacrosssheephousing', 'finncrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('southdowncrosssheephous', 'hampshirecrosssheephous', 'dorsetcrosssheephous', 'ryelandcrosssheephous', 'cotswoldcrosssheephous', 'lincolncrosssheephous', 'leicestercrosssheephous', 'wensleydalecrosssheephous', 'teeswatercrosssheephous', 'cheviotcrosssheephous', 'blackfacecrosssheephous', 'swaledalecrosssheephous', 'herdwickcrosssheephous', 'romneycrosssheephous', 'merinocrosssheephous', 'corriedalecrosssheephous', 'polypaycrosssheephous', 'targheecrosssheephous', 'columbiacrosssheephous', 'finncrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_icelandiccrosssheephoused_gotlandcrosssheephoused_romanovcrosssheephoused_katahdincrosssheephoused_dorpercrosssheephoused_stcroixcrosssheephoused_barbadoscrosssheephoused_texelcrosssheephoused_charollaiscrosssheephoused_zwartblescrosssheephoused_oxfordcrosssheephoused_northcountrycheviotcrosssheephoused_southcountrycheviotcrosssheephoused_hillradnorcrosssheephoused_kerryhillcrosssheephoused_llanwenogcrosssheephoused_balwencrosssheephoused_badgerfacecrosssheephoused_torwencrosssheephoused_torduscrosssheephoused_review():
    # Regression: how/is well-icelandiccrosssheephoused, well-gotlandcrosssheephoused, well-romanovcrosssheephoused, well-katahdincrosssheephoused, well-dorpercrosssheephoused, well-stcroixcrosssheephoused, well-barbadoscrosssheephoused, well-texelcrosssheephoused, well-charollaiscrosssheephoused, well-zwartblescrosssheephoused, well-oxfordcrosssheephoused, well-northcountrycheviotcrosssheephoused, well-southcountrycheviotcrosssheephoused, well-hillradnorcrosssheephoused, well-kerryhillcrosssheephoused, well-llanwenogcrosssheephoused, well-balwencrosssheephoused, well-badgerfacecrosssheephoused, well-torwencrosssheephoused, well-torduscrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-icelandiccrosssheephoused", "well icelandiccrosssheephoused",
        "well-gotlandcrosssheephoused", "well gotlandcrosssheephoused",
        "well-romanovcrosssheephoused", "well romanovcrosssheephoused",
        "well-katahdincrosssheephoused", "well katahdincrosssheephoused",
        "well-dorpercrosssheephoused", "well dorpercrosssheephoused",
        "well-stcroixcrosssheephoused", "well stcroixcrosssheephoused",
        "well-barbadoscrosssheephoused", "well barbadoscrosssheephoused",
        "well-texelcrosssheephoused", "well texelcrosssheephoused",
        "well-charollaiscrosssheephoused", "well charollaiscrosssheephoused",
        "well-zwartblescrosssheephoused", "well zwartblescrosssheephoused",
        "well-oxfordcrosssheephoused", "well oxfordcrosssheephoused",
        "well-northcountrycheviotcrosssheephoused", "well northcountrycheviotcrosssheephoused",
        "well-southcountrycheviotcrosssheephoused", "well southcountrycheviotcrosssheephoused",
        "well-hillradnorcrosssheephoused", "well hillradnorcrosssheephoused",
        "well-kerryhillcrosssheephoused", "well kerryhillcrosssheephoused",
        "well-llanwenogcrosssheephoused", "well llanwenogcrosssheephoused",
        "well-balwencrosssheephoused", "well balwencrosssheephoused",
        "well-badgerfacecrosssheephoused", "well badgerfacecrosssheephoused",
        "well-torwencrosssheephoused", "well torwencrosssheephoused",
        "well-torduscrosssheephoused", "well torduscrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-icelandiccrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-torduscrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-gotlandcrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-icelandiccrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-finncrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('icelandiccrosssheephousing', 'gotlandcrosssheephousing', 'romanovcrosssheephousing', 'katahdincrosssheephousing', 'dorpercrosssheephousing', 'stcroixcrosssheephousing', 'barbadoscrosssheephousing', 'texelcrosssheephousing', 'charollaiscrosssheephousing', 'zwartblescrosssheephousing', 'oxfordcrosssheephousing', 'northcountrycheviotcrosssheephousing', 'southcountrycheviotcrosssheephousing', 'hillradnorcrosssheephousing', 'kerryhillcrosssheephousing', 'llanwenogcrosssheephousing', 'balwencrosssheephousing', 'badgerfacecrosssheephousing', 'torwencrosssheephousing', 'torduscrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('icelandiccrosssheephous', 'gotlandcrosssheephous', 'romanovcrosssheephous', 'katahdincrosssheephous', 'dorpercrosssheephous', 'stcroixcrosssheephous', 'barbadoscrosssheephous', 'texelcrosssheephous', 'charollaiscrosssheephous', 'zwartblescrosssheephous', 'oxfordcrosssheephous', 'northcountrycheviotcrosssheephous', 'southcountrycheviotcrosssheephous', 'hillradnorcrosssheephous', 'kerryhillcrosssheephous', 'llanwenogcrosssheephous', 'balwencrosssheephous', 'badgerfacecrosssheephous', 'torwencrosssheephous', 'torduscrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_whitefacedwoodlandcrosssheephoused_derbyshiregritstonecrosssheephoused_lonkcrosssheephoused_roughfellcrosssheephoused_dalesbredcrosssheephoused_mashamcrosssheephoused_greyfacecrosssheephoused_scotchmulecrosssheephoused_welshmulecrosssheephoused_lleyncrosssheephoused_beulahspeckledfacecrosssheephoused_castlemilkmooritcrosssheephoused_manxloaghtancrosssheephoused_portlandcrosssheephoused_wiltshirehorncrosssheephoused_dorsethorncrosssheephoused_exmoorhorncrosssheephoused_whitefacedartmoorcrosssheephoused_devonclosewoolcrosssheephoused_devonlongwoolcrosssheephoused_review():
    # Regression: how/is well-whitefacedwoodlandcrosssheephoused, well-derbyshiregritstonecrosssheephoused, well-lonkcrosssheephoused, well-roughfellcrosssheephoused, well-dalesbredcrosssheephoused, well-mashamcrosssheephoused, well-greyfacecrosssheephoused, well-scotchmulecrosssheephoused, well-welshmulecrosssheephoused, well-lleyncrosssheephoused, well-beulahspeckledfacecrosssheephoused, well-castlemilkmooritcrosssheephoused, well-manxloaghtancrosssheephoused, well-portlandcrosssheephoused, well-wiltshirehorncrosssheephoused, well-dorsethorncrosssheephoused, well-exmoorhorncrosssheephoused, well-whitefacedartmoorcrosssheephoused, well-devonclosewoolcrosssheephoused, well-devonlongwoolcrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-whitefacedwoodlandcrosssheephoused", "well whitefacedwoodlandcrosssheephoused",
        "well-derbyshiregritstonecrosssheephoused", "well derbyshiregritstonecrosssheephoused",
        "well-lonkcrosssheephoused", "well lonkcrosssheephoused",
        "well-roughfellcrosssheephoused", "well roughfellcrosssheephoused",
        "well-dalesbredcrosssheephoused", "well dalesbredcrosssheephoused",
        "well-mashamcrosssheephoused", "well mashamcrosssheephoused",
        "well-greyfacecrosssheephoused", "well greyfacecrosssheephoused",
        "well-scotchmulecrosssheephoused", "well scotchmulecrosssheephoused",
        "well-welshmulecrosssheephoused", "well welshmulecrosssheephoused",
        "well-lleyncrosssheephoused", "well lleyncrosssheephoused",
        "well-beulahspeckledfacecrosssheephoused", "well beulahspeckledfacecrosssheephoused",
        "well-castlemilkmooritcrosssheephoused", "well castlemilkmooritcrosssheephoused",
        "well-manxloaghtancrosssheephoused", "well manxloaghtancrosssheephoused",
        "well-portlandcrosssheephoused", "well portlandcrosssheephoused",
        "well-wiltshirehorncrosssheephoused", "well wiltshirehorncrosssheephoused",
        "well-dorsethorncrosssheephoused", "well dorsethorncrosssheephoused",
        "well-exmoorhorncrosssheephoused", "well exmoorhorncrosssheephoused",
        "well-whitefacedartmoorcrosssheephoused", "well whitefacedartmoorcrosssheephoused",
        "well-devonclosewoolcrosssheephoused", "well devonclosewoolcrosssheephoused",
        "well-devonlongwoolcrosssheephoused", "well devonlongwoolcrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-whitefacedwoodlandcrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-devonlongwoolcrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-derbyshiregritstonecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-whitefacedwoodlandcrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-torduscrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('whitefacedwoodlandcrosssheephousing', 'derbyshiregritstonecrosssheephousing', 'lonkcrosssheephousing', 'roughfellcrosssheephousing', 'dalesbredcrosssheephousing', 'mashamcrosssheephousing', 'greyfacecrosssheephousing', 'scotchmulecrosssheephousing', 'welshmulecrosssheephousing', 'lleyncrosssheephousing', 'beulahspeckledfacecrosssheephousing', 'castlemilkmooritcrosssheephousing', 'manxloaghtancrosssheephousing', 'portlandcrosssheephousing', 'wiltshirehorncrosssheephousing', 'dorsethorncrosssheephousing', 'exmoorhorncrosssheephousing', 'whitefacedartmoorcrosssheephousing', 'devonclosewoolcrosssheephousing', 'devonlongwoolcrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('whitefacedwoodlandcrosssheephous', 'derbyshiregritstonecrosssheephous', 'lonkcrosssheephous', 'roughfellcrosssheephous', 'dalesbredcrosssheephous', 'mashamcrosssheephous', 'greyfacecrosssheephous', 'scotchmulecrosssheephous', 'welshmulecrosssheephous', 'lleyncrosssheephous', 'beulahspeckledfacecrosssheephous', 'castlemilkmooritcrosssheephous', 'manxloaghtancrosssheephous', 'portlandcrosssheephous', 'wiltshirehorncrosssheephous', 'dorsethorncrosssheephous', 'exmoorhorncrosssheephous', 'whitefacedartmoorcrosssheephous', 'devonclosewoolcrosssheephous', 'devonlongwoolcrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_dartmoorgreyfacecrosssheephoused_dartmoorwhitefacecrosssheephoused_berrichonduscrosssheephoused_berrichonduchercrosssheephoused_rougeouestcrosssheephoused_iledefrancecrosssheephoused_hampshiredowncrosssheephoused_oxforddowncrosssheephoused_norfolkhorncrosssheephoused_jacobscrosssheephoused_hebrideancrosssheephoused_northronaldsaycrosssheephoused_soaycrosssheephoused_boreraycrosssheephoused_bluefacedleicestercrosssheephoused_borderleicestercrosssheephoused_englishleicestercrosssheephoused_dorsetdowncrosssheephoused_suffolkdowncrosssheephoused_wiltshiredowncrosssheephoused_review_routing():
    # Regression: how/is well-dartmoorgreyfacecrosssheephoused, well-dartmoorwhitefacecrosssheephoused, well-berrichonduscrosssheephoused, well-berrichonduchercrosssheephoused, well-rougeouestcrosssheephoused, well-iledefrancecrosssheephoused, well-hampshiredowncrosssheephoused, well-oxforddowncrosssheephoused, well-norfolkhorncrosssheephoused, well-jacobscrosssheephoused, well-hebrideancrosssheephoused, well-northronaldsaycrosssheephoused, well-soaycrosssheephoused, well-boreraycrosssheephoused, well-bluefacedleicestercrosssheephoused, well-borderleicestercrosssheephoused, well-englishleicestercrosssheephoused, well-dorsetdowncrosssheephoused, well-suffolkdowncrosssheephoused, well-wiltshiredowncrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-dartmoorgreyfacecrosssheephoused", "well dartmoorgreyfacecrosssheephoused",
        "well-dartmoorwhitefacecrosssheephoused", "well dartmoorwhitefacecrosssheephoused",
        "well-berrichonduscrosssheephoused", "well berrichonduscrosssheephoused",
        "well-berrichonduchercrosssheephoused", "well berrichonduchercrosssheephoused",
        "well-rougeouestcrosssheephoused", "well rougeouestcrosssheephoused",
        "well-iledefrancecrosssheephoused", "well iledefrancecrosssheephoused",
        "well-hampshiredowncrosssheephoused", "well hampshiredowncrosssheephoused",
        "well-oxforddowncrosssheephoused", "well oxforddowncrosssheephoused",
        "well-norfolkhorncrosssheephoused", "well norfolkhorncrosssheephoused",
        "well-jacobscrosssheephoused", "well jacobscrosssheephoused",
        "well-hebrideancrosssheephoused", "well hebrideancrosssheephoused",
        "well-northronaldsaycrosssheephoused", "well northronaldsaycrosssheephoused",
        "well-soaycrosssheephoused", "well soaycrosssheephoused",
        "well-boreraycrosssheephoused", "well boreraycrosssheephoused",
        "well-bluefacedleicestercrosssheephoused", "well bluefacedleicestercrosssheephoused",
        "well-borderleicestercrosssheephoused", "well borderleicestercrosssheephoused",
        "well-englishleicestercrosssheephoused", "well englishleicestercrosssheephoused",
        "well-dorsetdowncrosssheephoused", "well dorsetdowncrosssheephoused",
        "well-suffolkdowncrosssheephoused", "well suffolkdowncrosssheephoused",
        "well-wiltshiredowncrosssheephoused", "well wiltshiredowncrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-dartmoorgreyfacecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-wiltshiredowncrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-dartmoorwhitefacecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-dartmoorgreyfacecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-devonlongwoolcrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('dartmoorgreyfacecrosssheephousing', 'dartmoorwhitefacecrosssheephousing', 'berrichonduscrosssheephousing', 'berrichonduchercrosssheephousing', 'rougeouestcrosssheephousing', 'iledefrancecrosssheephousing', 'hampshiredowncrosssheephousing', 'oxforddowncrosssheephousing', 'norfolkhorncrosssheephousing', 'jacobscrosssheephousing', 'hebrideancrosssheephousing', 'northronaldsaycrosssheephousing', 'soaycrosssheephousing', 'boreraycrosssheephousing', 'bluefacedleicestercrosssheephousing', 'borderleicestercrosssheephousing', 'englishleicestercrosssheephousing', 'dorsetdowncrosssheephousing', 'suffolkdowncrosssheephousing', 'wiltshiredowncrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('dartmoorgreyfacecrosssheephous', 'dartmoorwhitefacecrosssheephous', 'berrichonduscrosssheephous', 'berrichonduchercrosssheephous', 'rougeouestcrosssheephous', 'iledefrancecrosssheephous', 'hampshiredowncrosssheephous', 'oxforddowncrosssheephous', 'norfolkhorncrosssheephous', 'jacobscrosssheephous', 'hebrideancrosssheephous', 'northronaldsaycrosssheephous', 'soaycrosssheephous', 'boreraycrosssheephous', 'bluefacedleicestercrosssheephous', 'borderleicestercrosssheephous', 'englishleicestercrosssheephous', 'dorsetdowncrosssheephous', 'suffolkdowncrosssheephous', 'wiltshiredowncrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_clunforestcrosssheephoused_kerrypolledcrosssheephoused_galwaycrosssheephoused_roslincrosssheephoused_hillswickcrosssheephoused_northcountrycrosssheephoused_southcountrycrosssheephoused_perendalecrosssheephoused_coopworthcrosssheephoused_eastfriesiancrosssheephoused_awassicrosssheephoused_assafcrosssheephoused_lacaunecrosssheephoused_charmoisecrosssheephoused_vendeecrosssheephoused_boulonnaiscrosssheephoused_caussescrosssheephoused_limousinecrosssheephoused_bizetcrosssheephoused_ravacrosssheephoused_review_routing():
    # Regression: how/is well-clunforestcrosssheephoused, well-kerrypolledcrosssheephoused, well-galwaycrosssheephoused, well-roslincrosssheephoused, well-hillswickcrosssheephoused, well-northcountrycrosssheephoused, well-southcountrycrosssheephoused, well-perendalecrosssheephoused, well-coopworthcrosssheephoused, well-eastfriesiancrosssheephoused, well-awassicrosssheephoused, well-assafcrosssheephoused, well-lacaunecrosssheephoused, well-charmoisecrosssheephoused, well-vendeecrosssheephoused, well-boulonnaiscrosssheephoused, well-caussescrosssheephoused, well-limousinecrosssheephoused, well-bizetcrosssheephoused, well-ravacrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-clunforestcrosssheephoused", "well clunforestcrosssheephoused",
        "well-kerrypolledcrosssheephoused", "well kerrypolledcrosssheephoused",
        "well-galwaycrosssheephoused", "well galwaycrosssheephoused",
        "well-roslincrosssheephoused", "well roslincrosssheephoused",
        "well-hillswickcrosssheephoused", "well hillswickcrosssheephoused",
        "well-northcountrycrosssheephoused", "well northcountrycrosssheephoused",
        "well-southcountrycrosssheephoused", "well southcountrycrosssheephoused",
        "well-perendalecrosssheephoused", "well perendalecrosssheephoused",
        "well-coopworthcrosssheephoused", "well coopworthcrosssheephoused",
        "well-eastfriesiancrosssheephoused", "well eastfriesiancrosssheephoused",
        "well-awassicrosssheephoused", "well awassicrosssheephoused",
        "well-assafcrosssheephoused", "well assafcrosssheephoused",
        "well-lacaunecrosssheephoused", "well lacaunecrosssheephoused",
        "well-charmoisecrosssheephoused", "well charmoisecrosssheephoused",
        "well-vendeecrosssheephoused", "well vendeecrosssheephoused",
        "well-boulonnaiscrosssheephoused", "well boulonnaiscrosssheephoused",
        "well-caussescrosssheephoused", "well caussescrosssheephoused",
        "well-limousinecrosssheephoused", "well limousinecrosssheephoused",
        "well-bizetcrosssheephoused", "well bizetcrosssheephoused",
        "well-ravacrosssheephoused", "well ravacrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-clunforestcrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-ravacrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-kerrypolledcrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-clunforestcrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-devonlongwoolcrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('clunforestcrosssheephousing', 'kerrypolledcrosssheephousing', 'galwaycrosssheephousing', 'roslincrosssheephousing', 'hillswickcrosssheephousing', 'northcountrycrosssheephousing', 'southcountrycrosssheephousing', 'perendalecrosssheephousing', 'coopworthcrosssheephousing', 'eastfriesiancrosssheephousing', 'awassicrosssheephousing', 'assafcrosssheephousing', 'lacaunecrosssheephousing', 'charmoisecrosssheephousing', 'vendeecrosssheephousing', 'boulonnaiscrosssheephousing', 'caussescrosssheephousing', 'limousinecrosssheephousing', 'bizetcrosssheephousing', 'ravacrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('clunforestcrosssheephous', 'kerrypolledcrosssheephous', 'galwaycrosssheephous', 'roslincrosssheephous', 'hillswickcrosssheephous', 'northcountrycrosssheephous', 'southcountrycrosssheephous', 'perendalecrosssheephous', 'coopworthcrosssheephous', 'eastfriesiancrosssheephous', 'awassicrosssheephous', 'assafcrosssheephous', 'lacaunecrosssheephous', 'charmoisecrosssheephous', 'vendeecrosssheephous', 'boulonnaiscrosssheephous', 'caussescrosssheephous', 'limousinecrosssheephous', 'bizetcrosssheephous', 'ravacrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW

def test_mourerouscrosssheephoused_manechcrosssheephoused_bascobearnaisecrosssheephoused_tarasconnaisecrosssheephoused_prealpesdusudcrosssheephoused_raiolecrosssheephoused_solognotecrosssheephoused_berrichoncrosssheephoused_shropshiredowncrosssheephoused_colbredcrosssheephoused_exmoorcrosssheephoused_dartmoorcrosssheephoused_teesswatercrosssheephoused_bordercrosssheephoused_manchegacrosssheephoused_churracrosssheephoused_latxacrosssheephoused_merinacrosssheephoused_rasaaragonesacrosssheephoused_segurenacrosssheephoused_review_routing():
    # Regression: how/is well-mourerouscrosssheephoused, well-manechcrosssheephoused, well-bascobearnaisecrosssheephoused, well-tarasconnaisecrosssheephoused, well-prealpesdusudcrosssheephoused, well-raiolecrosssheephoused, well-solognotecrosssheephoused, well-berrichoncrosssheephoused, well-shropshiredowncrosssheephoused, well-colbredcrosssheephoused, well-exmoorcrosssheephoused, well-dartmoorcrosssheephoused, well-teesswatercrosssheephoused, well-bordercrosssheephoused, well-manchegacrosssheephoused, well-churracrosssheephoused, well-latxacrosssheephoused, well-merinacrosssheephoused, well-rasaaragonesacrosssheephoused, well-segurenacrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-mourerouscrosssheephoused", "well mourerouscrosssheephoused",
        "well-manechcrosssheephoused", "well manechcrosssheephoused",
        "well-bascobearnaisecrosssheephoused", "well bascobearnaisecrosssheephoused",
        "well-tarasconnaisecrosssheephoused", "well tarasconnaisecrosssheephoused",
        "well-prealpesdusudcrosssheephoused", "well prealpesdusudcrosssheephoused",
        "well-raiolecrosssheephoused", "well raiolecrosssheephoused",
        "well-solognotecrosssheephoused", "well solognotecrosssheephoused",
        "well-berrichoncrosssheephoused", "well berrichoncrosssheephoused",
        "well-shropshiredowncrosssheephoused", "well shropshiredowncrosssheephoused",
        "well-colbredcrosssheephoused", "well colbredcrosssheephoused",
        "well-exmoorcrosssheephoused", "well exmoorcrosssheephoused",
        "well-dartmoorcrosssheephoused", "well dartmoorcrosssheephoused",
        "well-teesswatercrosssheephoused", "well teesswatercrosssheephoused",
        "well-bordercrosssheephoused", "well bordercrosssheephoused",
        "well-manchegacrosssheephoused", "well manchegacrosssheephoused",
        "well-churracrosssheephoused", "well churracrosssheephoused",
        "well-latxacrosssheephoused", "well latxacrosssheephoused",
        "well-merinacrosssheephoused", "well merinacrosssheephoused",
        "well-rasaaragonesacrosssheephoused", "well rasaaragonesacrosssheephoused",
        "well-segurenacrosssheephoused", "well segurenacrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-mourerouscrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-segurenacrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-manechcrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-mourerouscrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-devonlongwoolcrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('mourerouscrosssheephousing', 'manechcrosssheephousing', 'bascobearnaisecrosssheephousing', 'tarasconnaisecrosssheephousing', 'prealpesdusudcrosssheephousing', 'raiolecrosssheephousing', 'solognotecrosssheephousing', 'berrichoncrosssheephousing', 'shropshiredowncrosssheephousing', 'colbredcrosssheephousing', 'exmoorcrosssheephousing', 'dartmoorcrosssheephousing', 'teesswatercrosssheephousing', 'bordercrosssheephousing', 'manchegacrosssheephousing', 'churracrosssheephousing', 'latxacrosssheephousing', 'merinacrosssheephousing', 'rasaaragonesacrosssheephousing', 'segurenacrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('mourerouscrosssheephous', 'manechcrosssheephous', 'bascobearnaisecrosssheephous', 'tarasconnaisecrosssheephous', 'prealpesdusudcrosssheephous', 'raiolecrosssheephous', 'solognotecrosssheephous', 'berrichoncrosssheephous', 'shropshiredowncrosssheephous', 'colbredcrosssheephous', 'exmoorcrosssheephous', 'dartmoorcrosssheephous', 'teesswatercrosssheephous', 'bordercrosssheephous', 'manchegacrosssheephous', 'churracrosssheephous', 'latxacrosssheephous', 'merinacrosssheephous', 'rasaaragonesacrosssheephous', 'segurenacrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW

def test_ojinegracrosssheephoused_castellanacrosssheephoused_colmenarenacrosssheephoused_guirracrosssheephoused_xisquetacrosssheephoused_ripollesacrosssheephoused_aranesacrosssheephoused_carranzanacrosssheephoused_sasiardicrosssheephoused_lojenacrosssheephoused_montesinacrosssheephoused_alcarrenacrosssheephoused_talaveranacrosssheephoused_ansotanacrosssheephoused_tensinacrosssheephoused_jacetanacrosssheephoused_maellanacrosssheephoused_roncalesacrosssheephoused_salacencacrosssheephoused_baztanesacrosssheephoused_review_routing():
    # Regression: how/is well-ojinegracrosssheephoused, well-castellanacrosssheephoused, well-colmenarenacrosssheephoused, well-guirracrosssheephoused, well-xisquetacrosssheephoused, well-ripollesacrosssheephoused, well-aranesacrosssheephoused, well-carranzanacrosssheephoused, well-sasiardicrosssheephoused, well-lojenacrosssheephoused, well-montesinacrosssheephoused, well-alcarrenacrosssheephoused, well-talaveranacrosssheephoused, well-ansotanacrosssheephoused, well-tensinacrosssheephoused, well-jacetanacrosssheephoused, well-maellanacrosssheephoused, well-roncalesacrosssheephoused, well-salacencacrosssheephoused, well-baztanesacrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-ojinegracrosssheephoused", "well ojinegracrosssheephoused",
        "well-castellanacrosssheephoused", "well castellanacrosssheephoused",
        "well-colmenarenacrosssheephoused", "well colmenarenacrosssheephoused",
        "well-guirracrosssheephoused", "well guirracrosssheephoused",
        "well-xisquetacrosssheephoused", "well xisquetacrosssheephoused",
        "well-ripollesacrosssheephoused", "well ripollesacrosssheephoused",
        "well-aranesacrosssheephoused", "well aranesacrosssheephoused",
        "well-carranzanacrosssheephoused", "well carranzanacrosssheephoused",
        "well-sasiardicrosssheephoused", "well sasiardicrosssheephoused",
        "well-lojenacrosssheephoused", "well lojenacrosssheephoused",
        "well-montesinacrosssheephoused", "well montesinacrosssheephoused",
        "well-alcarrenacrosssheephoused", "well alcarrenacrosssheephoused",
        "well-talaveranacrosssheephoused", "well talaveranacrosssheephoused",
        "well-ansotanacrosssheephoused", "well ansotanacrosssheephoused",
        "well-tensinacrosssheephoused", "well tensinacrosssheephoused",
        "well-jacetanacrosssheephoused", "well jacetanacrosssheephoused",
        "well-maellanacrosssheephoused", "well maellanacrosssheephoused",
        "well-roncalesacrosssheephoused", "well roncalesacrosssheephoused",
        "well-salacencacrosssheephoused", "well salacencacrosssheephoused",
        "well-baztanesacrosssheephoused", "well baztanesacrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-ojinegracrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-baztanesacrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-castellanacrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-ojinegracrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-segurenacrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('ojinegracrosssheephousing', 'castellanacrosssheephousing', 'colmenarenacrosssheephousing', 'guirracrosssheephousing', 'xisquetacrosssheephousing', 'ripollesacrosssheephousing', 'aranesacrosssheephousing', 'carranzanacrosssheephousing', 'sasiardicrosssheephousing', 'lojenacrosssheephousing', 'montesinacrosssheephousing', 'alcarrenacrosssheephousing', 'talaveranacrosssheephousing', 'ansotanacrosssheephousing', 'tensinacrosssheephousing', 'jacetanacrosssheephousing', 'maellanacrosssheephousing', 'roncalesacrosssheephousing', 'salacencacrosssheephousing', 'baztanesacrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('ojinegracrosssheephous', 'castellanacrosssheephous', 'colmenarenacrosssheephous', 'guirracrosssheephous', 'xisquetacrosssheephous', 'ripollesacrosssheephous', 'aranesacrosssheephous', 'carranzanacrosssheephous', 'sasiardicrosssheephous', 'lojenacrosssheephous', 'montesinacrosssheephous', 'alcarrenacrosssheephous', 'talaveranacrosssheephous', 'ansotanacrosssheephous', 'tensinacrosssheephous', 'jacetanacrosssheephous', 'maellanacrosssheephous', 'roncalesacrosssheephous', 'salacencacrosssheephous', 'baztanesacrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_rubiadelmolarcrosssheephoused_segovianacrosssheephoused_sorianacrosssheephoused_leonesacrosssheephoused_zamoranacrosssheephoused_salmantinacrosssheephoused_abulensecrosssheephoused_conquensecrosssheephoused_turolensecrosssheephoused_oscensecrosssheephoused_leridanacrosssheephoused_valencianacrosssheephoused_murcianacrosssheephoused_granadinacrosssheephoused_malaguenacrosssheephoused_cordobesacrosssheephoused_sevillanacrosssheephoused_gaditanacrosssheephoused_jiennensecrosssheephoused_almeriensecrosssheephoused_review_routing():
    # Regression: how/is well-rubiadelmolarcrosssheephoused, well-segovianacrosssheephoused, well-sorianacrosssheephoused, well-leonesacrosssheephoused, well-zamoranacrosssheephoused, well-salmantinacrosssheephoused, well-abulensecrosssheephoused, well-conquensecrosssheephoused, well-turolensecrosssheephoused, well-oscensecrosssheephoused, well-leridanacrosssheephoused, well-valencianacrosssheephoused, well-murcianacrosssheephoused, well-granadinacrosssheephoused, well-malaguenacrosssheephoused, well-cordobesacrosssheephoused, well-sevillanacrosssheephoused, well-gaditanacrosssheephoused, well-jiennensecrosssheephoused, well-almeriensecrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-rubiadelmolarcrosssheephoused", "well rubiadelmolarcrosssheephoused",
        "well-segovianacrosssheephoused", "well segovianacrosssheephoused",
        "well-sorianacrosssheephoused", "well sorianacrosssheephoused",
        "well-leonesacrosssheephoused", "well leonesacrosssheephoused",
        "well-zamoranacrosssheephoused", "well zamoranacrosssheephoused",
        "well-salmantinacrosssheephoused", "well salmantinacrosssheephoused",
        "well-abulensecrosssheephoused", "well abulensecrosssheephoused",
        "well-conquensecrosssheephoused", "well conquensecrosssheephoused",
        "well-turolensecrosssheephoused", "well turolensecrosssheephoused",
        "well-oscensecrosssheephoused", "well oscensecrosssheephoused",
        "well-leridanacrosssheephoused", "well leridanacrosssheephoused",
        "well-valencianacrosssheephoused", "well valencianacrosssheephoused",
        "well-murcianacrosssheephoused", "well murcianacrosssheephoused",
        "well-granadinacrosssheephoused", "well granadinacrosssheephoused",
        "well-malaguenacrosssheephoused", "well malaguenacrosssheephoused",
        "well-cordobesacrosssheephoused", "well cordobesacrosssheephoused",
        "well-sevillanacrosssheephoused", "well sevillanacrosssheephoused",
        "well-gaditanacrosssheephoused", "well gaditanacrosssheephoused",
        "well-jiennensecrosssheephoused", "well jiennensecrosssheephoused",
        "well-almeriensecrosssheephoused", "well almeriensecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-rubiadelmolarcrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-almeriensecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-segovianacrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-rubiadelmolarcrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-baztanesacrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('rubiadelmolarcrosssheephousing', 'segovianacrosssheephousing', 'sorianacrosssheephousing', 'leonesacrosssheephousing', 'zamoranacrosssheephousing', 'salmantinacrosssheephousing', 'abulensecrosssheephousing', 'conquensecrosssheephousing', 'turolensecrosssheephousing', 'oscensecrosssheephousing', 'leridanacrosssheephousing', 'valencianacrosssheephousing', 'murcianacrosssheephousing', 'granadinacrosssheephousing', 'malaguenacrosssheephousing', 'cordobesacrosssheephousing', 'sevillanacrosssheephousing', 'gaditanacrosssheephousing', 'jiennensecrosssheephousing', 'almeriensecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('rubiadelmolarcrosssheephous', 'segovianacrosssheephous', 'sorianacrosssheephous', 'leonesacrosssheephous', 'zamoranacrosssheephous', 'salmantinacrosssheephous', 'abulensecrosssheephous', 'conquensecrosssheephous', 'turolensecrosssheephous', 'oscensecrosssheephous', 'leridanacrosssheephous', 'valencianacrosssheephous', 'murcianacrosssheephous', 'granadinacrosssheephous', 'malaguenacrosssheephous', 'cordobesacrosssheephous', 'sevillanacrosssheephous', 'gaditanacrosssheephous', 'jiennensecrosssheephous', 'almeriensecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_ojaladacrosssheephoused_cartujanacrosssheephoused_bordaleiracrosssheephoused_saloiacrosssheephoused_campanicacrosssheephoused_mondegueiracrosssheephoused_sardacrosssheephoused_comisanacrosssheephoused_pinziritacrosssheephoused_barbarescacrosssheephoused_leccesecrosssheephoused_altamuranacrosssheephoused_massesecrosssheephoused_bergamascacrosssheephoused_biellesecrosssheephoused_lamoncrosssheephoused_alpagotacrosssheephoused_brognacrosssheephoused_fozacrosssheephoused_vicentinacrosssheephoused_review_routing():
    # Regression: how/is well-ojaladacrosssheephoused, well-cartujanacrosssheephoused, well-bordaleiracrosssheephoused, well-saloiacrosssheephoused, well-campanicacrosssheephoused, well-mondegueiracrosssheephoused, well-sardacrosssheephoused, well-comisanacrosssheephoused, well-pinziritacrosssheephoused, well-barbarescacrosssheephoused, well-leccesecrosssheephoused, well-altamuranacrosssheephoused, well-massesecrosssheephoused, well-bergamascacrosssheephoused, well-biellesecrosssheephoused, well-lamoncrosssheephoused, well-alpagotacrosssheephoused, well-brognacrosssheephoused, well-fozacrosssheephoused, well-vicentinacrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-ojaladacrosssheephoused", "well ojaladacrosssheephoused",
        "well-cartujanacrosssheephoused", "well cartujanacrosssheephoused",
        "well-bordaleiracrosssheephoused", "well bordaleiracrosssheephoused",
        "well-saloiacrosssheephoused", "well saloiacrosssheephoused",
        "well-campanicacrosssheephoused", "well campanicacrosssheephoused",
        "well-mondegueiracrosssheephoused", "well mondegueiracrosssheephoused",
        "well-sardacrosssheephoused", "well sardacrosssheephoused",
        "well-comisanacrosssheephoused", "well comisanacrosssheephoused",
        "well-pinziritacrosssheephoused", "well pinziritacrosssheephoused",
        "well-barbarescacrosssheephoused", "well barbarescacrosssheephoused",
        "well-leccesecrosssheephoused", "well leccesecrosssheephoused",
        "well-altamuranacrosssheephoused", "well altamuranacrosssheephoused",
        "well-massesecrosssheephoused", "well massesecrosssheephoused",
        "well-bergamascacrosssheephoused", "well bergamascacrosssheephoused",
        "well-biellesecrosssheephoused", "well biellesecrosssheephoused",
        "well-lamoncrosssheephoused", "well lamoncrosssheephoused",
        "well-alpagotacrosssheephoused", "well alpagotacrosssheephoused",
        "well-brognacrosssheephoused", "well brognacrosssheephoused",
        "well-fozacrosssheephoused", "well fozacrosssheephoused",
        "well-vicentinacrosssheephoused", "well vicentinacrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-ojaladacrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-vicentinacrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-cartujanacrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-ojaladacrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-almeriensecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('ojaladacrosssheephousing', 'cartujanacrosssheephousing', 'bordaleiracrosssheephousing', 'saloiacrosssheephousing', 'campanicacrosssheephousing', 'mondegueiracrosssheephousing', 'sardacrosssheephousing', 'comisanacrosssheephousing', 'pinziritacrosssheephousing', 'barbarescacrosssheephousing', 'leccesecrosssheephousing', 'altamuranacrosssheephousing', 'massesecrosssheephousing', 'bergamascacrosssheephousing', 'biellesecrosssheephousing', 'lamoncrosssheephousing', 'alpagotacrosssheephousing', 'brognacrosssheephousing', 'fozacrosssheephousing', 'vicentinacrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('ojaladacrosssheephous', 'cartujanacrosssheephous', 'bordaleiracrosssheephous', 'saloiacrosssheephous', 'campanicacrosssheephous', 'mondegueiracrosssheephous', 'sardacrosssheephous', 'comisanacrosssheephous', 'pinziritacrosssheephous', 'barbarescacrosssheephous', 'leccesecrosssheephous', 'altamuranacrosssheephous', 'massesecrosssheephous', 'bergamascacrosssheephous', 'biellesecrosssheephous', 'lamoncrosssheephous', 'alpagotacrosssheephous', 'brognacrosssheephous', 'fozacrosssheephous', 'vicentinacrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW



def test_garfagninacrosssheephoused_appenninicacrosssheephoused_modenesecrosssheephoused_reggianacrosssheephoused_parmigianacrosssheephoused_piacentinacrosssheephoused_cremonesecrosssheephoused_mantovanacrosssheephoused_brescianacrosssheephoused_pavesecrosssheephoused_lodigianacrosssheephoused_comascacrosssheephoused_varesinacrosssheephoused_lecchesecrosssheephoused_sondriesecrosssheephoused_novaresecrosssheephoused_verbanacrosssheephoused_astigianacrosssheephoused_alessandrinacrosssheephoused_cuneesecrosssheephoused_review_routing():
    # Regression: how/is well-garfagninacrosssheephoused, well-appenninicacrosssheephoused, well-modenesecrosssheephoused, well-reggianacrosssheephoused, well-parmigianacrosssheephoused, well-piacentinacrosssheephoused, well-cremonesecrosssheephoused, well-mantovanacrosssheephoused, well-brescianacrosssheephoused, well-pavesecrosssheephoused, well-lodigianacrosssheephoused, well-comascacrosssheephoused, well-varesinacrosssheephoused, well-lecchesecrosssheephoused, well-sondriesecrosssheephoused, well-novaresecrosssheephoused, well-verbanacrosssheephoused, well-astigianacrosssheephoused, well-alessandrinacrosssheephoused, well-cuneesecrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-garfagninacrosssheephoused", "well garfagninacrosssheephoused",
        "well-appenninicacrosssheephoused", "well appenninicacrosssheephoused",
        "well-modenesecrosssheephoused", "well modenesecrosssheephoused",
        "well-reggianacrosssheephoused", "well reggianacrosssheephoused",
        "well-parmigianacrosssheephoused", "well parmigianacrosssheephoused",
        "well-piacentinacrosssheephoused", "well piacentinacrosssheephoused",
        "well-cremonesecrosssheephoused", "well cremonesecrosssheephoused",
        "well-mantovanacrosssheephoused", "well mantovanacrosssheephoused",
        "well-brescianacrosssheephoused", "well brescianacrosssheephoused",
        "well-pavesecrosssheephoused", "well pavesecrosssheephoused",
        "well-lodigianacrosssheephoused", "well lodigianacrosssheephoused",
        "well-comascacrosssheephoused", "well comascacrosssheephoused",
        "well-varesinacrosssheephoused", "well varesinacrosssheephoused",
        "well-lecchesecrosssheephoused", "well lecchesecrosssheephoused",
        "well-sondriesecrosssheephoused", "well sondriesecrosssheephoused",
        "well-novaresecrosssheephoused", "well novaresecrosssheephoused",
        "well-verbanacrosssheephoused", "well verbanacrosssheephoused",
        "well-astigianacrosssheephoused", "well astigianacrosssheephoused",
        "well-alessandrinacrosssheephoused", "well alessandrinacrosssheephoused",
        "well-cuneesecrosssheephoused", "well cuneesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-garfagninacrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-cuneesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-appenninicacrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-garfagninacrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-vicentinacrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('garfagninacrosssheephousing', 'appenninicacrosssheephousing', 'modenesecrosssheephousing', 'reggianacrosssheephousing', 'parmigianacrosssheephousing', 'piacentinacrosssheephousing', 'cremonesecrosssheephousing', 'mantovanacrosssheephousing', 'brescianacrosssheephousing', 'pavesecrosssheephousing', 'lodigianacrosssheephousing', 'comascacrosssheephousing', 'varesinacrosssheephousing', 'lecchesecrosssheephousing', 'sondriesecrosssheephousing', 'novaresecrosssheephousing', 'verbanacrosssheephousing', 'astigianacrosssheephousing', 'alessandrinacrosssheephousing', 'cuneesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('garfagninacrosssheephous', 'appenninicacrosssheephous', 'modenesecrosssheephous', 'reggianacrosssheephous', 'parmigianacrosssheephous', 'piacentinacrosssheephous', 'cremonesecrosssheephous', 'mantovanacrosssheephous', 'brescianacrosssheephous', 'pavesecrosssheephous', 'lodigianacrosssheephous', 'comascacrosssheephous', 'varesinacrosssheephous', 'lecchesecrosssheephous', 'sondriesecrosssheephous', 'novaresecrosssheephous', 'verbanacrosssheephous', 'astigianacrosssheephous', 'alessandrinacrosssheephous', 'cuneesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_savonesecrosssheephoused_imperiesecrosssheephoused_genovesecrosssheephoused_spezzinocrosssheephoused_lucchesecrosssheephoused_pisanocrosssheephoused_livornesecrosssheephoused_grossetanocrosssheephoused_senesecrosssheephoused_aretinocrosssheephoused_fiorentinocrosssheephoused_pratesecrosssheephoused_pistoiesecrosssheephoused_peruginocrosssheephoused_ternanocrosssheephoused_anconetanocrosssheephoused_pesaresecrosssheephoused_maceratesecrosssheephoused_ascolanocrosssheephoused_fermanocrosssheephoused_review_routing():
    # Regression: how/is well-savonesecrosssheephoused, well-imperiesecrosssheephoused, well-genovesecrosssheephoused, well-spezzinocrosssheephoused, well-lucchesecrosssheephoused, well-pisanocrosssheephoused, well-livornesecrosssheephoused, well-grossetanocrosssheephoused, well-senesecrosssheephoused, well-aretinocrosssheephoused, well-fiorentinocrosssheephoused, well-pratesecrosssheephoused, well-pistoiesecrosssheephoused, well-peruginocrosssheephoused, well-ternanocrosssheephoused, well-anconetanocrosssheephoused, well-pesaresecrosssheephoused, well-maceratesecrosssheephoused, well-ascolanocrosssheephoused, well-fermanocrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-savonesecrosssheephoused", "well savonesecrosssheephoused",
        "well-imperiesecrosssheephoused", "well imperiesecrosssheephoused",
        "well-genovesecrosssheephoused", "well genovesecrosssheephoused",
        "well-spezzinocrosssheephoused", "well spezzinocrosssheephoused",
        "well-lucchesecrosssheephoused", "well lucchesecrosssheephoused",
        "well-pisanocrosssheephoused", "well pisanocrosssheephoused",
        "well-livornesecrosssheephoused", "well livornesecrosssheephoused",
        "well-grossetanocrosssheephoused", "well grossetanocrosssheephoused",
        "well-senesecrosssheephoused", "well senesecrosssheephoused",
        "well-aretinocrosssheephoused", "well aretinocrosssheephoused",
        "well-fiorentinocrosssheephoused", "well fiorentinocrosssheephoused",
        "well-pratesecrosssheephoused", "well pratesecrosssheephoused",
        "well-pistoiesecrosssheephoused", "well pistoiesecrosssheephoused",
        "well-peruginocrosssheephoused", "well peruginocrosssheephoused",
        "well-ternanocrosssheephoused", "well ternanocrosssheephoused",
        "well-anconetanocrosssheephoused", "well anconetanocrosssheephoused",
        "well-pesaresecrosssheephoused", "well pesaresecrosssheephoused",
        "well-maceratesecrosssheephoused", "well maceratesecrosssheephoused",
        "well-ascolanocrosssheephoused", "well ascolanocrosssheephoused",
        "well-fermanocrosssheephoused", "well fermanocrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-savonesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-fermanocrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-imperiesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-savonesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-cuneesecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('savonesecrosssheephousing', 'imperiesecrosssheephousing', 'genovesecrosssheephousing', 'spezzinocrosssheephousing', 'lucchesecrosssheephousing', 'pisanocrosssheephousing', 'livornesecrosssheephousing', 'grossetanocrosssheephousing', 'senesecrosssheephousing', 'aretinocrosssheephousing', 'fiorentinocrosssheephousing', 'pratesecrosssheephousing', 'pistoiesecrosssheephousing', 'peruginocrosssheephousing', 'ternanocrosssheephousing', 'anconetanocrosssheephousing', 'pesaresecrosssheephousing', 'maceratesecrosssheephousing', 'ascolanocrosssheephousing', 'fermanocrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('savonesecrosssheephous', 'imperiesecrosssheephous', 'genovesecrosssheephous', 'spezzinocrosssheephous', 'lucchesecrosssheephous', 'pisanocrosssheephous', 'livornesecrosssheephous', 'grossetanocrosssheephous', 'senesecrosssheephous', 'aretinocrosssheephous', 'fiorentinocrosssheephous', 'pratesecrosssheephous', 'pistoiesecrosssheephous', 'peruginocrosssheephous', 'ternanocrosssheephous', 'anconetanocrosssheephous', 'pesaresecrosssheephous', 'maceratesecrosssheephous', 'ascolanocrosssheephous', 'fermanocrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_urbinatecrosssheephoused_riminesecrosssheephoused_forlivesecrosssheephoused_ravennatecrosssheephoused_ferraresecrosssheephoused_bolognesecrosssheephoused_cesenatecrosssheephoused_faentinocrosssheephoused_imolesecrosssheephoused_carraresecrosssheephoused_viaregginocrosssheephoused_pontederesecrosssheephoused_empolesecrosssheephoused_volterranocrosssheephoused_colligianocrosssheephoused_chiusinocrosssheephoused_orvietanocrosssheephoused_spoletinocrosssheephoused_folignatecrosssheephoused_assisiatecrosssheephoused_review_routing():
    # Regression: how/is well-urbinatecrosssheephoused, well-riminesecrosssheephoused, well-forlivesecrosssheephoused, well-ravennatecrosssheephoused, well-ferraresecrosssheephoused, well-bolognesecrosssheephoused, well-cesenatecrosssheephoused, well-faentinocrosssheephoused, well-imolesecrosssheephoused, well-carraresecrosssheephoused, well-viaregginocrosssheephoused, well-pontederesecrosssheephoused, well-empolesecrosssheephoused, well-volterranocrosssheephoused, well-colligianocrosssheephoused, well-chiusinocrosssheephoused, well-orvietanocrosssheephoused, well-spoletinocrosssheephoused, well-folignatecrosssheephoused, well-assisiatecrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-urbinatecrosssheephoused", "well urbinatecrosssheephoused",
        "well-riminesecrosssheephoused", "well riminesecrosssheephoused",
        "well-forlivesecrosssheephoused", "well forlivesecrosssheephoused",
        "well-ravennatecrosssheephoused", "well ravennatecrosssheephoused",
        "well-ferraresecrosssheephoused", "well ferraresecrosssheephoused",
        "well-bolognesecrosssheephoused", "well bolognesecrosssheephoused",
        "well-cesenatecrosssheephoused", "well cesenatecrosssheephoused",
        "well-faentinocrosssheephoused", "well faentinocrosssheephoused",
        "well-imolesecrosssheephoused", "well imolesecrosssheephoused",
        "well-carraresecrosssheephoused", "well carraresecrosssheephoused",
        "well-viaregginocrosssheephoused", "well viaregginocrosssheephoused",
        "well-pontederesecrosssheephoused", "well pontederesecrosssheephoused",
        "well-empolesecrosssheephoused", "well empolesecrosssheephoused",
        "well-volterranocrosssheephoused", "well volterranocrosssheephoused",
        "well-colligianocrosssheephoused", "well colligianocrosssheephoused",
        "well-chiusinocrosssheephoused", "well chiusinocrosssheephoused",
        "well-orvietanocrosssheephoused", "well orvietanocrosssheephoused",
        "well-spoletinocrosssheephoused", "well spoletinocrosssheephoused",
        "well-folignatecrosssheephoused", "well folignatecrosssheephoused",
        "well-assisiatecrosssheephoused", "well assisiatecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-urbinatecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-assisiatecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-riminesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-urbinatecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-fermanocrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('urbinatecrosssheephousing', 'riminesecrosssheephousing', 'forlivesecrosssheephousing', 'ravennatecrosssheephousing', 'ferraresecrosssheephousing', 'bolognesecrosssheephousing', 'cesenatecrosssheephousing', 'faentinocrosssheephousing', 'imolesecrosssheephousing', 'carraresecrosssheephousing', 'viaregginocrosssheephousing', 'pontederesecrosssheephousing', 'empolesecrosssheephousing', 'volterranocrosssheephousing', 'colligianocrosssheephousing', 'chiusinocrosssheephousing', 'orvietanocrosssheephousing', 'spoletinocrosssheephousing', 'folignatecrosssheephousing', 'assisiatecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('urbinatecrosssheephous', 'riminesecrosssheephous', 'forlivesecrosssheephous', 'ravennatecrosssheephous', 'ferraresecrosssheephous', 'bolognesecrosssheephous', 'cesenatecrosssheephous', 'faentinocrosssheephous', 'imolesecrosssheephous', 'carraresecrosssheephous', 'viaregginocrosssheephous', 'pontederesecrosssheephous', 'empolesecrosssheephous', 'volterranocrosssheephous', 'colligianocrosssheephous', 'chiusinocrosssheephous', 'orvietanocrosssheephous', 'spoletinocrosssheephous', 'folignatecrosssheephous', 'assisiatecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how slow-cooking is this code?") == TASK_REVIEW
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-hardened?") == TASK_GENERATE
    assert detect_task("how hardening is this code?") == TASK_REVIEW
    assert detect_task("what is the hardness of this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    assert detect_task("is this code well-stiffened?") == TASK_GENERATE
    assert detect_task("how stiffening is this code?") == TASK_GENERATE
    assert detect_task("what is the stiffness of this code?") == TASK_REVIEW
    assert detect_task("how well-polished is this code?") == TASK_REVIEW
    assert detect_task("how well-seeded is this code?") == TASK_REVIEW
    assert detect_task("how well-folded is this code?") == TASK_REVIEW
    assert detect_task("how auditing is this code?") == TASK_REVIEW
    assert detect_task("what is the audit of this code?") == TASK_REVIEW
    assert detect_task("how well-audited is this code?") == TASK_GENERATE
    assert detect_task("how exchanging is this code?") == TASK_REVIEW
    assert detect_task("what is the exchange of this code?") == TASK_REVIEW
    assert detect_task("how well-exchanged is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-rugged is this code?") == TASK_GENERATE
    assert detect_task("is this code well-rugged?") == TASK_REVIEW
    assert detect_task("how well-terraced is this code?") == TASK_REVIEW
    assert detect_task("how well-curtained is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_todinocrosssheephoused_narnesecrosssheephoused_amerinocrosssheephoused_reatinocrosssheephoused_viterbesecrosssheephoused_frusinatecrosssheephoused_latinensecrosssheephoused_aquilanocrosssheephoused_pescaresecrosssheephoused_chietinocrosssheephoused_teramanocrosssheephoused_campobassanocrosssheephoused_iserninocrosssheephoused_beneventanocrosssheephoused_avellinesecrosssheephoused_salernitanocrosssheephoused_casertanocrosssheephoused_napoletanocrosssheephoused_baresecrosssheephoused_foggianocrosssheephoused_review_routing():
    # Regression: how/is well-todinocrosssheephoused, well-narnesecrosssheephoused, well-amerinocrosssheephoused, well-reatinocrosssheephoused, well-viterbesecrosssheephoused, well-frusinatecrosssheephoused, well-latinensecrosssheephoused, well-aquilanocrosssheephoused, well-pescaresecrosssheephoused, well-chietinocrosssheephoused, well-teramanocrosssheephoused, well-campobassanocrosssheephoused, well-iserninocrosssheephoused, well-beneventanocrosssheephoused, well-avellinesecrosssheephoused, well-salernitanocrosssheephoused, well-casertanocrosssheephoused, well-napoletanocrosssheephoused, well-baresecrosssheephoused, well-foggianocrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-todinocrosssheephoused", "well todinocrosssheephoused",
        "well-narnesecrosssheephoused", "well narnesecrosssheephoused",
        "well-amerinocrosssheephoused", "well amerinocrosssheephoused",
        "well-reatinocrosssheephoused", "well reatinocrosssheephoused",
        "well-viterbesecrosssheephoused", "well viterbesecrosssheephoused",
        "well-frusinatecrosssheephoused", "well frusinatecrosssheephoused",
        "well-latinensecrosssheephoused", "well latinensecrosssheephoused",
        "well-aquilanocrosssheephoused", "well aquilanocrosssheephoused",
        "well-pescaresecrosssheephoused", "well pescaresecrosssheephoused",
        "well-chietinocrosssheephoused", "well chietinocrosssheephoused",
        "well-teramanocrosssheephoused", "well teramanocrosssheephoused",
        "well-campobassanocrosssheephoused", "well campobassanocrosssheephoused",
        "well-iserninocrosssheephoused", "well iserninocrosssheephoused",
        "well-beneventanocrosssheephoused", "well beneventanocrosssheephoused",
        "well-avellinesecrosssheephoused", "well avellinesecrosssheephoused",
        "well-salernitanocrosssheephoused", "well salernitanocrosssheephoused",
        "well-casertanocrosssheephoused", "well casertanocrosssheephoused",
        "well-napoletanocrosssheephoused", "well napoletanocrosssheephoused",
        "well-baresecrosssheephoused", "well baresecrosssheephoused",
        "well-foggianocrosssheephoused", "well foggianocrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-todinocrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-foggianocrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-narnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-todinocrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-assisiatecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('todinocrosssheephousing', 'narnesecrosssheephousing', 'amerinocrosssheephousing', 'reatinocrosssheephousing', 'viterbesecrosssheephousing', 'frusinatecrosssheephousing', 'latinensecrosssheephousing', 'aquilanocrosssheephousing', 'pescaresecrosssheephousing', 'chietinocrosssheephousing', 'teramanocrosssheephousing', 'campobassanocrosssheephousing', 'iserninocrosssheephousing', 'beneventanocrosssheephousing', 'avellinesecrosssheephousing', 'salernitanocrosssheephousing', 'casertanocrosssheephousing', 'napoletanocrosssheephousing', 'baresecrosssheephousing', 'foggianocrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('todinocrosssheephous', 'narnesecrosssheephous', 'amerinocrosssheephous', 'reatinocrosssheephous', 'viterbesecrosssheephous', 'frusinatecrosssheephous', 'latinensecrosssheephous', 'aquilanocrosssheephous', 'pescaresecrosssheephous', 'chietinocrosssheephous', 'teramanocrosssheephous', 'campobassanocrosssheephous', 'iserninocrosssheephous', 'beneventanocrosssheephous', 'avellinesecrosssheephous', 'salernitanocrosssheephous', 'casertanocrosssheephous', 'napoletanocrosssheephous', 'baresecrosssheephous', 'foggianocrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW

def test_tarantinocrosssheephoused_brindisinocrosssheephoused_materanocrosssheephoused_potentinocrosssheephoused_cosentinocrosssheephoused_catanzaresecrosssheephoused_crotonesecrosssheephoused_vibonesecrosssheephoused_lametinocrosssheephoused_paolanocrosssheephoused_rossanesecrosssheephoused_castrovillaresecrosssheephoused_coriglianesecrosssheephoused_cirotanocrosssheephoused_squillacesecrosssheephoused_palermitanocrosssheephoused_catanesecrosssheephoused_messinesecrosssheephoused_siracusanocrosssheephoused_trapanesecrosssheephoused_review_routing():
    # Regression: how/is well-tarantinocrosssheephoused, well-brindisinocrosssheephoused, well-materanocrosssheephoused, well-potentinocrosssheephoused, well-cosentinocrosssheephoused, well-catanzaresecrosssheephoused, well-crotonesecrosssheephoused, well-vibonesecrosssheephoused, well-lametinocrosssheephoused, well-paolanocrosssheephoused, well-rossanesecrosssheephoused, well-castrovillaresecrosssheephoused, well-coriglianesecrosssheephoused, well-cirotanocrosssheephoused, well-squillacesecrosssheephoused, well-palermitanocrosssheephoused, well-catanesecrosssheephoused, well-messinesecrosssheephoused, well-siracusanocrosssheephoused, well-trapanesecrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-tarantinocrosssheephoused", "well tarantinocrosssheephoused",
        "well-brindisinocrosssheephoused", "well brindisinocrosssheephoused",
        "well-materanocrosssheephoused", "well materanocrosssheephoused",
        "well-potentinocrosssheephoused", "well potentinocrosssheephoused",
        "well-cosentinocrosssheephoused", "well cosentinocrosssheephoused",
        "well-catanzaresecrosssheephoused", "well catanzaresecrosssheephoused",
        "well-crotonesecrosssheephoused", "well crotonesecrosssheephoused",
        "well-vibonesecrosssheephoused", "well vibonesecrosssheephoused",
        "well-lametinocrosssheephoused", "well lametinocrosssheephoused",
        "well-paolanocrosssheephoused", "well paolanocrosssheephoused",
        "well-rossanesecrosssheephoused", "well rossanesecrosssheephoused",
        "well-castrovillaresecrosssheephoused", "well castrovillaresecrosssheephoused",
        "well-coriglianesecrosssheephoused", "well coriglianesecrosssheephoused",
        "well-cirotanocrosssheephoused", "well cirotanocrosssheephoused",
        "well-squillacesecrosssheephoused", "well squillacesecrosssheephoused",
        "well-palermitanocrosssheephoused", "well palermitanocrosssheephoused",
        "well-catanesecrosssheephoused", "well catanesecrosssheephoused",
        "well-messinesecrosssheephoused", "well messinesecrosssheephoused",
        "well-siracusanocrosssheephoused", "well siracusanocrosssheephoused",
        "well-trapanesecrosssheephoused", "well trapanesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-tarantinocrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-trapanesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-brindisinocrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-tarantinocrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-foggianocrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('tarantinocrosssheephousing', 'brindisinocrosssheephousing', 'materanocrosssheephousing', 'potentinocrosssheephousing', 'cosentinocrosssheephousing', 'catanzaresecrosssheephousing', 'crotonesecrosssheephousing', 'vibonesecrosssheephousing', 'lametinocrosssheephousing', 'paolanocrosssheephousing', 'rossanesecrosssheephousing', 'castrovillaresecrosssheephousing', 'coriglianesecrosssheephousing', 'cirotanocrosssheephousing', 'squillacesecrosssheephousing', 'palermitanocrosssheephousing', 'catanesecrosssheephousing', 'messinesecrosssheephousing', 'siracusanocrosssheephousing', 'trapanesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('tarantinocrosssheephous', 'brindisinocrosssheephous', 'materanocrosssheephous', 'potentinocrosssheephous', 'cosentinocrosssheephous', 'catanzaresecrosssheephous', 'crotonesecrosssheephous', 'vibonesecrosssheephous', 'lametinocrosssheephous', 'paolanocrosssheephous', 'rossanesecrosssheephous', 'castrovillaresecrosssheephous', 'coriglianesecrosssheephous', 'cirotanocrosssheephous', 'squillacesecrosssheephous', 'palermitanocrosssheephous', 'catanesecrosssheephous', 'messinesecrosssheephous', 'siracusanocrosssheephous', 'trapanesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW

def test_agrigentinocrosssheephoused_ennesecrosssheephoused_nissenocrosssheephoused_ragusanocrosssheephoused_cagliaritanocrosssheephoused_sassaresecrosssheephoused_nuoresecrosssheephoused_oristanesecrosssheephoused_olbiesecrosssheephoused_algheresecrosssheephoused_iglesientecrosssheephoused_carboniensecrosssheephoused_tempiesecrosssheephoused_ogliastrinocrosssheephoused_sulcitanocrosssheephoused_campidanesecrosssheephoused_logudoresecrosssheephoused_galluresecrosssheephoused_barbaricinocrosssheephoused_marittimocrosssheephoused_review_routing():
    # Regression: how/is well-agrigentinocrosssheephoused, well-ennesecrosssheephoused, well-nissenocrosssheephoused, well-ragusanocrosssheephoused, well-cagliaritanocrosssheephoused, well-sassaresecrosssheephoused, well-nuoresecrosssheephoused, well-oristanesecrosssheephoused, well-olbiesecrosssheephoused, well-algheresecrosssheephoused, well-iglesientecrosssheephoused, well-carboniensecrosssheephoused, well-tempiesecrosssheephoused, well-ogliastrinocrosssheephoused, well-sulcitanocrosssheephoused, well-campidanesecrosssheephoused, well-logudoresecrosssheephoused, well-galluresecrosssheephoused, well-barbaricinocrosssheephoused, well-marittimocrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-agrigentinocrosssheephoused", "well agrigentinocrosssheephoused",
        "well-ennesecrosssheephoused", "well ennesecrosssheephoused",
        "well-nissenocrosssheephoused", "well nissenocrosssheephoused",
        "well-ragusanocrosssheephoused", "well ragusanocrosssheephoused",
        "well-cagliaritanocrosssheephoused", "well cagliaritanocrosssheephoused",
        "well-sassaresecrosssheephoused", "well sassaresecrosssheephoused",
        "well-nuoresecrosssheephoused", "well nuoresecrosssheephoused",
        "well-oristanesecrosssheephoused", "well oristanesecrosssheephoused",
        "well-olbiesecrosssheephoused", "well olbiesecrosssheephoused",
        "well-algheresecrosssheephoused", "well algheresecrosssheephoused",
        "well-iglesientecrosssheephoused", "well iglesientecrosssheephoused",
        "well-carboniensecrosssheephoused", "well carboniensecrosssheephoused",
        "well-tempiesecrosssheephoused", "well tempiesecrosssheephoused",
        "well-ogliastrinocrosssheephoused", "well ogliastrinocrosssheephoused",
        "well-sulcitanocrosssheephoused", "well sulcitanocrosssheephoused",
        "well-campidanesecrosssheephoused", "well campidanesecrosssheephoused",
        "well-logudoresecrosssheephoused", "well logudoresecrosssheephoused",
        "well-galluresecrosssheephoused", "well galluresecrosssheephoused",
        "well-barbaricinocrosssheephoused", "well barbaricinocrosssheephoused",
        "well-marittimocrosssheephoused", "well marittimocrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-agrigentinocrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-marittimocrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-ennesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-agrigentinocrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-trapanesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-ozieresecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('agrigentinocrosssheephousing', 'ennesecrosssheephousing', 'nissenocrosssheephousing', 'ragusanocrosssheephousing', 'cagliaritanocrosssheephousing', 'sassaresecrosssheephousing', 'nuoresecrosssheephousing', 'oristanesecrosssheephousing', 'olbiesecrosssheephousing', 'algheresecrosssheephousing', 'iglesientecrosssheephousing', 'carboniensecrosssheephousing', 'tempiesecrosssheephousing', 'ogliastrinocrosssheephousing', 'sulcitanocrosssheephousing', 'campidanesecrosssheephousing', 'logudoresecrosssheephousing', 'galluresecrosssheephousing', 'barbaricinocrosssheephousing', 'marittimocrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('agrigentinocrosssheephous', 'ennesecrosssheephous', 'nissenocrosssheephous', 'ragusanocrosssheephous', 'cagliaritanocrosssheephous', 'sassaresecrosssheephous', 'nuoresecrosssheephous', 'oristanesecrosssheephous', 'olbiesecrosssheephous', 'algheresecrosssheephous', 'iglesientecrosssheephous', 'carboniensecrosssheephous', 'tempiesecrosssheephous', 'ogliastrinocrosssheephous', 'sulcitanocrosssheephous', 'campidanesecrosssheephous', 'logudoresecrosssheephous', 'galluresecrosssheephous', 'barbaricinocrosssheephous', 'marittimocrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW

def test_ozieresecrosssheephoused_bonorvesecrosssheephoused_siniscolesecrosssheephoused_dorgalesecrosssheephoused_baunesecrosssheephoused_tortoliesecrosssheephoused_lanuseesecrosssheephoused_jerzuesecrosssheephoused_arzachenesecrosssheephoused_buddusoesecrosssheephoused_bittesecrosssheephoused_fonnesecrosssheephoused_mamoiadesecrosssheephoused_oroseiesecrosssheephoused_gavoiesecrosssheephoused_olienesecrosssheephoused_orgosolesecrosssheephoused_aritzesecrosssheephoused_belviesecrosssheephoused_desuloesecrosssheephoused_review_routing():
    # Regression: how/is well-ozieresecrosssheephoused, well-bonorvesecrosssheephoused, well-siniscolesecrosssheephoused, well-dorgalesecrosssheephoused, well-baunesecrosssheephoused, well-tortoliesecrosssheephoused, well-lanuseesecrosssheephoused, well-jerzuesecrosssheephoused, well-arzachenesecrosssheephoused, well-buddusoesecrosssheephoused, well-bittesecrosssheephoused, well-fonnesecrosssheephoused, well-mamoiadesecrosssheephoused, well-oroseiesecrosssheephoused, well-gavoiesecrosssheephoused, well-olienesecrosssheephoused, well-orgosolesecrosssheephoused, well-aritzesecrosssheephoused, well-belviesecrosssheephoused, well-desuloesecrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-ozieresecrosssheephoused", "well ozieresecrosssheephoused",
        "well-bonorvesecrosssheephoused", "well bonorvesecrosssheephoused",
        "well-siniscolesecrosssheephoused", "well siniscolesecrosssheephoused",
        "well-dorgalesecrosssheephoused", "well dorgalesecrosssheephoused",
        "well-baunesecrosssheephoused", "well baunesecrosssheephoused",
        "well-tortoliesecrosssheephoused", "well tortoliesecrosssheephoused",
        "well-lanuseesecrosssheephoused", "well lanuseesecrosssheephoused",
        "well-jerzuesecrosssheephoused", "well jerzuesecrosssheephoused",
        "well-arzachenesecrosssheephoused", "well arzachenesecrosssheephoused",
        "well-buddusoesecrosssheephoused", "well buddusoesecrosssheephoused",
        "well-bittesecrosssheephoused", "well bittesecrosssheephoused",
        "well-fonnesecrosssheephoused", "well fonnesecrosssheephoused",
        "well-mamoiadesecrosssheephoused", "well mamoiadesecrosssheephoused",
        "well-oroseiesecrosssheephoused", "well oroseiesecrosssheephoused",
        "well-gavoiesecrosssheephoused", "well gavoiesecrosssheephoused",
        "well-olienesecrosssheephoused", "well olienesecrosssheephoused",
        "well-orgosolesecrosssheephoused", "well orgosolesecrosssheephoused",
        "well-aritzesecrosssheephoused", "well aritzesecrosssheephoused",
        "well-belviesecrosssheephoused", "well belviesecrosssheephoused",
        "well-desuloesecrosssheephoused", "well desuloesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-ozieresecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-desuloesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-bonorvesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-ozieresecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-agrigentinocrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-seuiesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('ozieresecrosssheephousing', 'bonorvesecrosssheephousing', 'siniscolesecrosssheephousing', 'dorgalesecrosssheephousing', 'baunesecrosssheephousing', 'tortoliesecrosssheephousing', 'lanuseesecrosssheephousing', 'jerzuesecrosssheephousing', 'arzachenesecrosssheephousing', 'buddusoesecrosssheephousing', 'bittesecrosssheephousing', 'fonnesecrosssheephousing', 'mamoiadesecrosssheephousing', 'oroseiesecrosssheephousing', 'gavoiesecrosssheephousing', 'olienesecrosssheephousing', 'orgosolesecrosssheephousing', 'aritzesecrosssheephousing', 'belviesecrosssheephousing', 'desuloesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('ozieresecrosssheephous', 'bonorvesecrosssheephous', 'siniscolesecrosssheephous', 'dorgalesecrosssheephous', 'baunesecrosssheephous', 'tortoliesecrosssheephous', 'lanuseesecrosssheephous', 'jerzuesecrosssheephous', 'arzachenesecrosssheephous', 'buddusoesecrosssheephous', 'bittesecrosssheephous', 'fonnesecrosssheephous', 'mamoiadesecrosssheephous', 'oroseiesecrosssheephous', 'gavoiesecrosssheephous', 'olienesecrosssheephous', 'orgosolesecrosssheephous', 'aritzesecrosssheephous', 'belviesecrosssheephous', 'desuloesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW

def test_seuiesecrosssheephoused_sadaliesecrosssheephoused_escalaplanesecrosssheephoused_nurallesecrosssheephoused_isilesecrosssheephoused_nuragusesecrosssheephoused_genonesecrosssheephoused_laconesecrosssheephoused_meanaesecrosssheephoused_atzaraesecrosssheephoused_sorgonoesecrosssheephoused_tonaraesecrosssheephoused_ovoddaesecrosssheephoused_ollolaiesecrosssheephoused_oranesecrosssheephoused_sarulesecrosssheephoused_ottanesecrosssheephoused_bolotanesecrosssheephoused_noragugumesecrosssheephoused_silaniesecrosssheephoused_review_routing():
    # Regression: how/is well-seuiesecrosssheephoused, well-sadaliesecrosssheephoused, well-escalaplanesecrosssheephoused, well-nurallesecrosssheephoused, well-isilesecrosssheephoused, well-nuragusesecrosssheephoused, well-genonesecrosssheephoused, well-laconesecrosssheephoused, well-meanaesecrosssheephoused, well-atzaraesecrosssheephoused, well-sorgonoesecrosssheephoused, well-tonaraesecrosssheephoused, well-ovoddaesecrosssheephoused, well-ollolaiesecrosssheephoused, well-oranesecrosssheephoused, well-sarulesecrosssheephoused, well-ottanesecrosssheephoused, well-bolotanesecrosssheephoused, well-noragugumesecrosssheephoused, well-silaniesecrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-seuiesecrosssheephoused", "well seuiesecrosssheephoused",
        "well-sadaliesecrosssheephoused", "well sadaliesecrosssheephoused",
        "well-escalaplanesecrosssheephoused", "well escalaplanesecrosssheephoused",
        "well-nurallesecrosssheephoused", "well nurallesecrosssheephoused",
        "well-isilesecrosssheephoused", "well isilesecrosssheephoused",
        "well-nuragusesecrosssheephoused", "well nuragusesecrosssheephoused",
        "well-genonesecrosssheephoused", "well genonesecrosssheephoused",
        "well-laconesecrosssheephoused", "well laconesecrosssheephoused",
        "well-meanaesecrosssheephoused", "well meanaesecrosssheephoused",
        "well-atzaraesecrosssheephoused", "well atzaraesecrosssheephoused",
        "well-sorgonoesecrosssheephoused", "well sorgonoesecrosssheephoused",
        "well-tonaraesecrosssheephoused", "well tonaraesecrosssheephoused",
        "well-ovoddaesecrosssheephoused", "well ovoddaesecrosssheephoused",
        "well-ollolaiesecrosssheephoused", "well ollolaiesecrosssheephoused",
        "well-oranesecrosssheephoused", "well oranesecrosssheephoused",
        "well-sarulesecrosssheephoused", "well sarulesecrosssheephoused",
        "well-ottanesecrosssheephoused", "well ottanesecrosssheephoused",
        "well-bolotanesecrosssheephoused", "well bolotanesecrosssheephoused",
        "well-noragugumesecrosssheephoused", "well noragugumesecrosssheephoused",
        "well-silaniesecrosssheephoused", "well silaniesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-seuiesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-silaniesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-sadaliesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-seuiesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-ozieresecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-dualchiesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('seuiesecrosssheephousing', 'sadaliesecrosssheephousing', 'escalaplanesecrosssheephousing', 'nurallesecrosssheephousing', 'isilesecrosssheephousing', 'nuragusesecrosssheephousing', 'genonesecrosssheephousing', 'laconesecrosssheephousing', 'meanaesecrosssheephousing', 'atzaraesecrosssheephousing', 'sorgonoesecrosssheephousing', 'tonaraesecrosssheephousing', 'ovoddaesecrosssheephousing', 'ollolaiesecrosssheephousing', 'oranesecrosssheephousing', 'sarulesecrosssheephousing', 'ottanesecrosssheephousing', 'bolotanesecrosssheephousing', 'noragugumesecrosssheephousing', 'silaniesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('seuiesecrosssheephous', 'sadaliesecrosssheephous', 'escalaplanesecrosssheephous', 'nurallesecrosssheephous', 'isilesecrosssheephous', 'nuragusesecrosssheephous', 'genonesecrosssheephous', 'laconesecrosssheephous', 'meanaesecrosssheephous', 'atzaraesecrosssheephous', 'sorgonoesecrosssheephous', 'tonaraesecrosssheephous', 'ovoddaesecrosssheephous', 'ollolaiesecrosssheephous', 'oranesecrosssheephous', 'sarulesecrosssheephous', 'ottanesecrosssheephous', 'bolotanesecrosssheephous', 'noragugumesecrosssheephous', 'silaniesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_dualchiesecrosssheephoused_masullesecrosssheephoused_mogoresecrosssheephoused_gonnostramatzesecrosssheephoused_simalesecrosssheephoused_gonnoscodiniesecrosssheephoused_albagiaresecrosssheephoused_usellesecrosssheephoused_villasantantoniesecrosssheephoused_assolesecrosssheephoused_seniesecrosssheephoused_nureciesecrosssheephoused_asuniesecrosssheephoused_ruinesesecrosssheephoused_samugheesecrosssheephoused_allaiesecrosssheephoused_ollastresecrosssheephoused_villanovatruschedesecrosssheephoused_fordongianesecrosssheephoused_busachiesecrosssheephoused_review_routing():
    # Regression: how/is well-dualchiesecrosssheephoused, well-masullesecrosssheephoused, well-mogoresecrosssheephoused, well-gonnostramatzesecrosssheephoused, well-simalesecrosssheephoused, well-gonnoscodiniesecrosssheephoused, well-albagiaresecrosssheephoused, well-usellesecrosssheephoused, well-villasantantoniesecrosssheephoused, well-assolesecrosssheephoused, well-seniesecrosssheephoused, well-nureciesecrosssheephoused, well-asuniesecrosssheephoused, well-ruinesesecrosssheephoused, well-samugheesecrosssheephoused, well-allaiesecrosssheephoused, well-ollastresecrosssheephoused, well-villanovatruschedesecrosssheephoused, well-fordongianesecrosssheephoused, well-busachiesecrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-dualchiesecrosssheephoused", "well dualchiesecrosssheephoused",
        "well-masullesecrosssheephoused", "well masullesecrosssheephoused",
        "well-mogoresecrosssheephoused", "well mogoresecrosssheephoused",
        "well-gonnostramatzesecrosssheephoused", "well gonnostramatzesecrosssheephoused",
        "well-simalesecrosssheephoused", "well simalesecrosssheephoused",
        "well-gonnoscodiniesecrosssheephoused", "well gonnoscodiniesecrosssheephoused",
        "well-albagiaresecrosssheephoused", "well albagiaresecrosssheephoused",
        "well-usellesecrosssheephoused", "well usellesecrosssheephoused",
        "well-villasantantoniesecrosssheephoused", "well villasantantoniesecrosssheephoused",
        "well-assolesecrosssheephoused", "well assolesecrosssheephoused",
        "well-seniesecrosssheephoused", "well seniesecrosssheephoused",
        "well-nureciesecrosssheephoused", "well nureciesecrosssheephoused",
        "well-asuniesecrosssheephoused", "well asuniesecrosssheephoused",
        "well-ruinesesecrosssheephoused", "well ruinesesecrosssheephoused",
        "well-samugheesecrosssheephoused", "well samugheesecrosssheephoused",
        "well-allaiesecrosssheephoused", "well allaiesecrosssheephoused",
        "well-ollastresecrosssheephoused", "well ollastresecrosssheephoused",
        "well-villanovatruschedesecrosssheephoused", "well villanovatruschedesecrosssheephoused",
        "well-fordongianesecrosssheephoused", "well fordongianesecrosssheephoused",
        "well-busachiesecrosssheephoused", "well busachiesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-dualchiesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-busachiesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-masullesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-dualchiesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-seuiesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-sirisesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('dualchiesecrosssheephousing', 'masullesecrosssheephousing', 'mogoresecrosssheephousing', 'gonnostramatzesecrosssheephousing', 'simalesecrosssheephousing', 'gonnoscodiniesecrosssheephousing', 'albagiaresecrosssheephousing', 'usellesecrosssheephousing', 'villasantantoniesecrosssheephousing', 'assolesecrosssheephousing', 'seniesecrosssheephousing', 'nureciesecrosssheephousing', 'asuniesecrosssheephousing', 'ruinesesecrosssheephousing', 'samugheesecrosssheephousing', 'allaiesecrosssheephousing', 'ollastresecrosssheephousing', 'villanovatruschedesecrosssheephousing', 'fordongianesecrosssheephousing', 'busachiesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('dualchiesecrosssheephous', 'masullesecrosssheephous', 'mogoresecrosssheephous', 'gonnostramatzesecrosssheephous', 'simalesecrosssheephous', 'gonnoscodiniesecrosssheephous', 'albagiaresecrosssheephous', 'usellesecrosssheephous', 'villasantantoniesecrosssheephous', 'assolesecrosssheephous', 'seniesecrosssheephous', 'nureciesecrosssheephous', 'asuniesecrosssheephous', 'ruinesesecrosssheephous', 'samugheesecrosssheephous', 'allaiesecrosssheephous', 'ollastresecrosssheephous', 'villanovatruschedesecrosssheephous', 'fordongianesecrosssheephous', 'busachiesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_sirisesecrosssheephoused_pompuesecrosssheephoused_baressesecrosssheephoused_baradiliesecrosssheephoused_gonnosnesecrosssheephoused_siniesecrosssheephoused_genuriesecrosssheephoused_setzuesecrosssheephoused_tuiliesecrosssheephoused_turriesecrosssheephoused_ussaramannesecrosssheephoused_villanovafranchesecrosssheephoused_baruminesecrosssheephoused_gesturesecrosssheephoused_lasplassesecrosssheephoused_pauliarbareiesecrosssheephoused_siddiesecrosssheephoused_lunamatronesecrosssheephoused_villamaresecrosssheephoused_sanluresecrosssheephoused_review_routing():
    # Regression: how/is well-sirisesecrosssheephoused, well-pompuesecrosssheephoused, well-baressesecrosssheephoused, well-baradiliesecrosssheephoused, well-gonnosnesecrosssheephoused, well-siniesecrosssheephoused, well-genuriesecrosssheephoused, well-setzuesecrosssheephoused, well-tuiliesecrosssheephoused, well-turriesecrosssheephoused, well-ussaramannesecrosssheephoused, well-villanovafranchesecrosssheephoused, well-baruminesecrosssheephoused, well-gesturesecrosssheephoused, well-lasplassesecrosssheephoused, well-pauliarbareiesecrosssheephoused, well-siddiesecrosssheephoused, well-lunamatronesecrosssheephoused, well-villamaresecrosssheephoused, well-sanluresecrosssheephoused
    # shapes about supplied code fell through to generation. Probing
    # showed no ambiguous split: every how/is form generated. No
    # code part named, a generation opener and a negated form keep
    # their readings; the reusable property question and readability
    # noun stay explain.
    for adj in (
        "well-sirisesecrosssheephoused", "well sirisesecrosssheephoused",
        "well-pompuesecrosssheephoused", "well pompuesecrosssheephoused",
        "well-baressesecrosssheephoused", "well baressesecrosssheephoused",
        "well-baradiliesecrosssheephoused", "well baradiliesecrosssheephoused",
        "well-gonnosnesecrosssheephoused", "well gonnosnesecrosssheephoused",
        "well-siniesecrosssheephoused", "well siniesecrosssheephoused",
        "well-genuriesecrosssheephoused", "well genuriesecrosssheephoused",
        "well-setzuesecrosssheephoused", "well setzuesecrosssheephoused",
        "well-tuiliesecrosssheephoused", "well tuiliesecrosssheephoused",
        "well-turriesecrosssheephoused", "well turriesecrosssheephoused",
        "well-ussaramannesecrosssheephoused", "well ussaramannesecrosssheephoused",
        "well-villanovafranchesecrosssheephoused", "well villanovafranchesecrosssheephoused",
        "well-baruminesecrosssheephoused", "well baruminesecrosssheephoused",
        "well-gesturesecrosssheephoused", "well gesturesecrosssheephoused",
        "well-lasplassesecrosssheephoused", "well lasplassesecrosssheephoused",
        "well-pauliarbareiesecrosssheephoused", "well pauliarbareiesecrosssheephoused",
        "well-siddiesecrosssheephoused", "well siddiesecrosssheephoused",
        "well-lunamatronesecrosssheephoused", "well lunamatronesecrosssheephoused",
        "well-villamaresecrosssheephoused", "well villamaresecrosssheephoused",
        "well-sanluresecrosssheephoused", "well sanluresecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-sirisesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-sanluresecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-pompuesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-sirisesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("what is the readability of this code?") == TASK_EXPLAIN
    assert detect_task("how well-dualchiesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-serramanesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW

    # Their gerunds and nouns are deliberately left out: they can
    # ask for that aspect of the code, an explanation, so they stay
    # generate.
    for gerund in ('sirisesecrosssheephousing', 'pompuesecrosssheephousing', 'baressesecrosssheephousing', 'baradiliesecrosssheephousing', 'gonnosnesecrosssheephousing', 'siniesecrosssheephousing', 'genuriesecrosssheephousing', 'setzuesecrosssheephousing', 'tuiliesecrosssheephousing', 'turriesecrosssheephousing', 'ussaramannesecrosssheephousing', 'villanovafranchesecrosssheephousing', 'baruminesecrosssheephousing', 'gesturesecrosssheephousing', 'lasplassesecrosssheephousing', 'pauliarbareiesecrosssheephousing', 'siddiesecrosssheephousing', 'lunamatronesecrosssheephousing', 'villamaresecrosssheephousing', 'sanluresecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('sirisesecrosssheephous', 'pompuesecrosssheephous', 'baressesecrosssheephous', 'baradiliesecrosssheephous', 'gonnosnesecrosssheephous', 'siniesecrosssheephous', 'genuriesecrosssheephous', 'setzuesecrosssheephous', 'tuiliesecrosssheephous', 'turriesecrosssheephous', 'ussaramannesecrosssheephous', 'villanovafranchesecrosssheephous', 'baruminesecrosssheephous', 'gesturesecrosssheephous', 'lasplassesecrosssheephous', 'pauliarbareiesecrosssheephous', 'siddiesecrosssheephous', 'lunamatronesecrosssheephous', 'villamaresecrosssheephous', 'sanluresecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_serramanesecrosssheephoused_alvernesecrosssheephoused_caldaresecrosssheephoused_feranesecrosssheephoused_montelesecrosssheephoused_rivanesecrosssheephoused_brumesecrosssheephoused_castelesecrosssheephoused_dornesecrosssheephoused_faranesecrosssheephoused_garbesecrosssheephoused_lontanesecrosssheephoused_miranesecrosssheephoused_talvesecrosssheephoused_ostelesecrosssheephoused_pelanesecrosssheephoused_quarnesecrosssheephoused_selvanesecrosssheephoused_tarnesecrosssheephoused_velanesecrosssheephoused_review_routing():
    # Regression: how/is well-serramanesecrosssheephoused , well-alvernesecrosssheephoused , well-caldaresecrosssheephoused , well-feranesecrosssheephoused , well-montelesecrosssheephoused , well-rivanesecrosssheephoused , well-brumesecrosssheephoused , well-castelesecrosssheephoused , well-dornesecrosssheephoused , well-faranesecrosssheephoused , well-garbesecrosssheephoused , well-lontanesecrosssheephoused , well-miranesecrosssheephoused , well-talvesecrosssheephoused , well-ostelesecrosssheephoused , well-pelanesecrosssheephoused , well-quarnesecrosssheephoused , well-selvanesecrosssheephoused , well-tarnesecrosssheephoused , well-velanesecrosssheephoused shapes
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-serramanesecrosssheephoused", "well serramanesecrosssheephoused",
        "well-alvernesecrosssheephoused", "well alvernesecrosssheephoused",
        "well-caldaresecrosssheephoused", "well caldaresecrosssheephoused",
        "well-feranesecrosssheephoused", "well feranesecrosssheephoused",
        "well-montelesecrosssheephoused", "well montelesecrosssheephoused",
        "well-rivanesecrosssheephoused", "well rivanesecrosssheephoused",
        "well-brumesecrosssheephoused", "well brumesecrosssheephoused",
        "well-castelesecrosssheephoused", "well castelesecrosssheephoused",
        "well-dornesecrosssheephoused", "well dornesecrosssheephoused",
        "well-faranesecrosssheephoused", "well faranesecrosssheephoused",
        "well-garbesecrosssheephoused", "well garbesecrosssheephoused",
        "well-lontanesecrosssheephoused", "well lontanesecrosssheephoused",
        "well-miranesecrosssheephoused", "well miranesecrosssheephoused",
        "well-talvesecrosssheephoused", "well talvesecrosssheephoused",
        "well-ostelesecrosssheephoused", "well ostelesecrosssheephoused",
        "well-pelanesecrosssheephoused", "well pelanesecrosssheephoused",
        "well-quarnesecrosssheephoused", "well quarnesecrosssheephoused",
        "well-selvanesecrosssheephoused", "well selvanesecrosssheephoused",
        "well-tarnesecrosssheephoused", "well tarnesecrosssheephoused",
        "well-velanesecrosssheephoused", "well velanesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-serramanesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-velanesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-alvernesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-serramanesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-sanluresecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-zarnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('serramanesecrosssheephousing', 'alvernesecrosssheephousing', 'caldaresecrosssheephousing', 'feranesecrosssheephousing', 'montelesecrosssheephousing', 'rivanesecrosssheephousing', 'brumesecrosssheephousing', 'castelesecrosssheephousing', 'dornesecrosssheephousing', 'faranesecrosssheephousing', 'garbesecrosssheephousing', 'lontanesecrosssheephousing', 'miranesecrosssheephousing', 'talvesecrosssheephousing', 'ostelesecrosssheephousing', 'pelanesecrosssheephousing', 'quarnesecrosssheephousing', 'selvanesecrosssheephousing', 'tarnesecrosssheephousing', 'velanesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('serramanesecrosssheephous', 'alvernesecrosssheephous', 'caldaresecrosssheephous', 'feranesecrosssheephous', 'montelesecrosssheephous', 'rivanesecrosssheephous', 'brumesecrosssheephous', 'castelesecrosssheephous', 'dornesecrosssheephous', 'faranesecrosssheephous', 'garbesecrosssheephous', 'lontanesecrosssheephous', 'miranesecrosssheephous', 'talvesecrosssheephous', 'ostelesecrosssheephous', 'pelanesecrosssheephous', 'quarnesecrosssheephous', 'selvanesecrosssheephous', 'tarnesecrosssheephous', 'velanesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_zarnesecrosssheephoused_bralesecrosssheephoused_corvesecrosssheephoused_darnesecrosssheephoused_elvesecrosssheephoused_fornesecrosssheephoused_galvesecrosssheephoused_harvesecrosssheephoused_ilvesecrosssheephoused_jarnesecrosssheephoused_kelvesecrosssheephoused_lorvesecrosssheephoused_marvesecrosssheephoused_norvesecrosssheephoused_orvesecrosssheephoused_parvesecrosssheephoused_quilesecrosssheephoused_ralvesecrosssheephoused_salvesecrosssheephoused_tarvesecrosssheephoused_review_routing():
    # Regression: how/is well-zarnesecrosssheephoused , well-bralesecrosssheephoused , well-corvesecrosssheephoused , well-darnesecrosssheephoused , well-elvesecrosssheephoused , well-fornesecrosssheephoused , well-galvesecrosssheephoused , well-harvesecrosssheephoused , well-ilvesecrosssheephoused , well-jarnesecrosssheephoused , well-kelvesecrosssheephoused , well-lorvesecrosssheephoused , well-marvesecrosssheephoused , well-norvesecrosssheephoused , well-orvesecrosssheephoused , well-parvesecrosssheephoused , well-quilesecrosssheephoused , well-ralvesecrosssheephoused , well-salvesecrosssheephoused , well-tarvesecrosssheephoused shapes
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-zarnesecrosssheephoused", "well zarnesecrosssheephoused",
        "well-bralesecrosssheephoused", "well bralesecrosssheephoused",
        "well-corvesecrosssheephoused", "well corvesecrosssheephoused",
        "well-darnesecrosssheephoused", "well darnesecrosssheephoused",
        "well-elvesecrosssheephoused", "well elvesecrosssheephoused",
        "well-fornesecrosssheephoused", "well fornesecrosssheephoused",
        "well-galvesecrosssheephoused", "well galvesecrosssheephoused",
        "well-harvesecrosssheephoused", "well harvesecrosssheephoused",
        "well-ilvesecrosssheephoused", "well ilvesecrosssheephoused",
        "well-jarnesecrosssheephoused", "well jarnesecrosssheephoused",
        "well-kelvesecrosssheephoused", "well kelvesecrosssheephoused",
        "well-lorvesecrosssheephoused", "well lorvesecrosssheephoused",
        "well-marvesecrosssheephoused", "well marvesecrosssheephoused",
        "well-norvesecrosssheephoused", "well norvesecrosssheephoused",
        "well-orvesecrosssheephoused", "well orvesecrosssheephoused",
        "well-parvesecrosssheephoused", "well parvesecrosssheephoused",
        "well-quilesecrosssheephoused", "well quilesecrosssheephoused",
        "well-ralvesecrosssheephoused", "well ralvesecrosssheephoused",
        "well-salvesecrosssheephoused", "well salvesecrosssheephoused",
        "well-tarvesecrosssheephoused", "well tarvesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-zarnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-tarvesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-bralesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-zarnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-velanesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-urvesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('zarnesecrosssheephousing', 'bralesecrosssheephousing', 'corvesecrosssheephousing', 'darnesecrosssheephousing', 'elvesecrosssheephousing', 'fornesecrosssheephousing', 'galvesecrosssheephousing', 'harvesecrosssheephousing', 'ilvesecrosssheephousing', 'jarnesecrosssheephousing', 'kelvesecrosssheephousing', 'lorvesecrosssheephousing', 'marvesecrosssheephousing', 'norvesecrosssheephousing', 'orvesecrosssheephousing', 'parvesecrosssheephousing', 'quilesecrosssheephousing', 'ralvesecrosssheephousing', 'salvesecrosssheephousing', 'tarvesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('zarnesecrosssheephous', 'bralesecrosssheephous', 'corvesecrosssheephous', 'darnesecrosssheephous', 'elvesecrosssheephous', 'fornesecrosssheephous', 'galvesecrosssheephous', 'harvesecrosssheephous', 'ilvesecrosssheephous', 'jarnesecrosssheephous', 'kelvesecrosssheephous', 'lorvesecrosssheephous', 'marvesecrosssheephous', 'norvesecrosssheephous', 'orvesecrosssheephous', 'parvesecrosssheephous', 'quilesecrosssheephous', 'ralvesecrosssheephous', 'salvesecrosssheephous', 'tarvesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_urvesecrosssheephoused_valesecrosssheephoused_vandesecrosssheephoused_velmesecrosssheephoused_verlesecrosssheephoused_vinvesecrosssheephoused_vorlesecrosssheephoused_vulvesecrosssheephoused_walvesecrosssheephoused_wanesecrosssheephoused_warvesecrosssheephoused_welvesecrosssheephoused_wilvesecrosssheephoused_wolvesecrosssheephoused_xalvesecrosssheephoused_xarnesecrosssheephoused_yalvesecrosssheephoused_yarvesecrosssheephoused_zelvesecrosssheephoused_zorvesecrosssheephoused_review_routing():
    # Regression: how/is well-urvesecrosssheephoused, well-valesecrosssheephoused, well-vandesecrosssheephoused, well-velmesecrosssheephoused, well-verlesecrosssheephoused, well-vinvesecrosssheephoused, well-vorlesecrosssheephoused, well-vulvesecrosssheephoused, well-walvesecrosssheephoused, well-wanesecrosssheephoused, well-warvesecrosssheephoused, well-welvesecrosssheephoused, well-wilvesecrosssheephoused, well-wolvesecrosssheephoused, well-xalvesecrosssheephoused, well-xarnesecrosssheephoused, well-yalvesecrosssheephoused, well-yarvesecrosssheephoused, well-zelvesecrosssheephoused, well-zorvesecrosssheephoused shapes
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-urvesecrosssheephoused", "well urvesecrosssheephoused",
        "well-valesecrosssheephoused", "well valesecrosssheephoused",
        "well-vandesecrosssheephoused", "well vandesecrosssheephoused",
        "well-velmesecrosssheephoused", "well velmesecrosssheephoused",
        "well-verlesecrosssheephoused", "well verlesecrosssheephoused",
        "well-vinvesecrosssheephoused", "well vinvesecrosssheephoused",
        "well-vorlesecrosssheephoused", "well vorlesecrosssheephoused",
        "well-vulvesecrosssheephoused", "well vulvesecrosssheephoused",
        "well-walvesecrosssheephoused", "well walvesecrosssheephoused",
        "well-wanesecrosssheephoused", "well wanesecrosssheephoused",
        "well-warvesecrosssheephoused", "well warvesecrosssheephoused",
        "well-welvesecrosssheephoused", "well welvesecrosssheephoused",
        "well-wilvesecrosssheephoused", "well wilvesecrosssheephoused",
        "well-wolvesecrosssheephoused", "well wolvesecrosssheephoused",
        "well-xalvesecrosssheephoused", "well xalvesecrosssheephoused",
        "well-xarnesecrosssheephoused", "well xarnesecrosssheephoused",
        "well-yalvesecrosssheephoused", "well yalvesecrosssheephoused",
        "well-yarvesecrosssheephoused", "well yarvesecrosssheephoused",
        "well-zelvesecrosssheephoused", "well zelvesecrosssheephoused",
        "well-zorvesecrosssheephoused", "well zorvesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-urvesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-zorvesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-valesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-urvesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-tarvesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-zulvesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('urvesecrosssheephousing', 'valesecrosssheephousing', 'vandesecrosssheephousing', 'velmesecrosssheephousing', 'verlesecrosssheephousing', 'vinvesecrosssheephousing', 'vorlesecrosssheephousing', 'vulvesecrosssheephousing', 'walvesecrosssheephousing', 'wanesecrosssheephousing', 'warvesecrosssheephousing', 'welvesecrosssheephousing', 'wilvesecrosssheephousing', 'wolvesecrosssheephousing', 'xalvesecrosssheephousing', 'xarnesecrosssheephousing', 'yalvesecrosssheephousing', 'yarvesecrosssheephousing', 'zelvesecrosssheephousing', 'zorvesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('urvesecrosssheephous', 'valesecrosssheephous', 'vandesecrosssheephous', 'velmesecrosssheephous', 'verlesecrosssheephous', 'vinvesecrosssheephous', 'vorlesecrosssheephous', 'vulvesecrosssheephous', 'walvesecrosssheephous', 'wanesecrosssheephous', 'warvesecrosssheephous', 'welvesecrosssheephous', 'wilvesecrosssheephous', 'wolvesecrosssheephous', 'xalvesecrosssheephous', 'xarnesecrosssheephous', 'yalvesecrosssheephous', 'yarvesecrosssheephous', 'zelvesecrosssheephous', 'zorvesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_zulvesecrosssheephoused_anvesecrosssheephoused_belvesecrosssheephoused_calvesecrosssheephoused_delvesecrosssheephoused_fenresecrosssheephoused_galnesecrosssheephoused_halvesecrosssheephoused_ilmesecrosssheephoused_jalvesecrosssheephoused_kalvesecrosssheephoused_lalvesecrosssheephoused_malvesecrosssheephoused_nalvesecrosssheephoused_olvesecrosssheephoused_palvesecrosssheephoused_ralnesecrosssheephoused_talnesecrosssheephoused_ulvesecrosssheephoused_valnesecrosssheephoused_review_routing():
    # Regression: how/is well-zulvesecrosssheephoused, well-anvesecrosssheephoused, well-belvesecrosssheephoused, well-calvesecrosssheephoused, well-delvesecrosssheephoused, well-fenresecrosssheephoused, well-galnesecrosssheephoused, well-halvesecrosssheephoused, well-ilmesecrosssheephoused, well-jalvesecrosssheephoused, well-kalvesecrosssheephoused, well-lalvesecrosssheephoused, well-malvesecrosssheephoused, well-nalvesecrosssheephoused, well-olvesecrosssheephoused, well-palvesecrosssheephoused, well-ralnesecrosssheephoused, well-talnesecrosssheephoused, well-ulvesecrosssheephoused, well-valnesecrosssheephoused shapes
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-zulvesecrosssheephoused", "well zulvesecrosssheephoused",
        "well-anvesecrosssheephoused", "well anvesecrosssheephoused",
        "well-belvesecrosssheephoused", "well belvesecrosssheephoused",
        "well-calvesecrosssheephoused", "well calvesecrosssheephoused",
        "well-delvesecrosssheephoused", "well delvesecrosssheephoused",
        "well-fenresecrosssheephoused", "well fenresecrosssheephoused",
        "well-galnesecrosssheephoused", "well galnesecrosssheephoused",
        "well-halvesecrosssheephoused", "well halvesecrosssheephoused",
        "well-ilmesecrosssheephoused", "well ilmesecrosssheephoused",
        "well-jalvesecrosssheephoused", "well jalvesecrosssheephoused",
        "well-kalvesecrosssheephoused", "well kalvesecrosssheephoused",
        "well-lalvesecrosssheephoused", "well lalvesecrosssheephoused",
        "well-malvesecrosssheephoused", "well malvesecrosssheephoused",
        "well-nalvesecrosssheephoused", "well nalvesecrosssheephoused",
        "well-olvesecrosssheephoused", "well olvesecrosssheephoused",
        "well-palvesecrosssheephoused", "well palvesecrosssheephoused",
        "well-ralnesecrosssheephoused", "well ralnesecrosssheephoused",
        "well-talnesecrosssheephoused", "well talnesecrosssheephoused",
        "well-ulvesecrosssheephoused", "well ulvesecrosssheephoused",
        "well-valnesecrosssheephoused", "well valnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-zulvesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-valnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-anvesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-zulvesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-zorvesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-walnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('zulvesecrosssheephousing', 'anvesecrosssheephousing', 'belvesecrosssheephousing', 'calvesecrosssheephousing', 'delvesecrosssheephousing', 'fenresecrosssheephousing', 'galnesecrosssheephousing', 'halvesecrosssheephousing', 'ilmesecrosssheephousing', 'jalvesecrosssheephousing', 'kalvesecrosssheephousing', 'lalvesecrosssheephousing', 'malvesecrosssheephousing', 'nalvesecrosssheephousing', 'olvesecrosssheephousing', 'palvesecrosssheephousing', 'ralnesecrosssheephousing', 'talnesecrosssheephousing', 'ulvesecrosssheephousing', 'valnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('zulvesecrosssheephous', 'anvesecrosssheephous', 'belvesecrosssheephous', 'calvesecrosssheephous', 'delvesecrosssheephous', 'fenresecrosssheephous', 'galnesecrosssheephous', 'halvesecrosssheephous', 'ilmesecrosssheephous', 'jalvesecrosssheephous', 'kalvesecrosssheephous', 'lalvesecrosssheephous', 'malvesecrosssheephous', 'nalvesecrosssheephous', 'olvesecrosssheephous', 'palvesecrosssheephous', 'ralnesecrosssheephous', 'talnesecrosssheephous', 'ulvesecrosssheephous', 'valnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_walnesecrosssheephoused_gilnesecrosssheephoused_hornesecrosssheephoused_jolnesecrosssheephoused_kornesecrosssheephoused_melnesecrosssheephoused_mornesecrosssheephoused_nornesecrosssheephoused_qornesecrosssheephoused_rornesecrosssheephoused_sornesecrosssheephoused_tornesecrosssheephoused_vornesecrosssheephoused_xornesecrosssheephoused_yornesecrosssheephoused_zornesecrosssheephoused_balnesecrosssheephoused_dalnesecrosssheephoused_falnesecrosssheephoused_halnesecrosssheephoused_review_routing():
    # Regression: how/is well-walnesecrosssheephoused, well-gilnesecrosssheephoused, well-hornesecrosssheephoused, well-jolnesecrosssheephoused, well-kornesecrosssheephoused, well-melnesecrosssheephoused, well-mornesecrosssheephoused, well-nornesecrosssheephoused, well-qornesecrosssheephoused, well-rornesecrosssheephoused, well-sornesecrosssheephoused, well-tornesecrosssheephoused, well-vornesecrosssheephoused, well-xornesecrosssheephoused, well-yornesecrosssheephoused, well-zornesecrosssheephoused, well-balnesecrosssheephoused, well-dalnesecrosssheephoused, well-falnesecrosssheephoused, well-halnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-walnesecrosssheephoused", "well walnesecrosssheephoused",
        "well-gilnesecrosssheephoused", "well gilnesecrosssheephoused",
        "well-hornesecrosssheephoused", "well hornesecrosssheephoused",
        "well-jolnesecrosssheephoused", "well jolnesecrosssheephoused",
        "well-kornesecrosssheephoused", "well kornesecrosssheephoused",
        "well-melnesecrosssheephoused", "well melnesecrosssheephoused",
        "well-mornesecrosssheephoused", "well mornesecrosssheephoused",
        "well-nornesecrosssheephoused", "well nornesecrosssheephoused",
        "well-qornesecrosssheephoused", "well qornesecrosssheephoused",
        "well-rornesecrosssheephoused", "well rornesecrosssheephoused",
        "well-sornesecrosssheephoused", "well sornesecrosssheephoused",
        "well-tornesecrosssheephoused", "well tornesecrosssheephoused",
        "well-vornesecrosssheephoused", "well vornesecrosssheephoused",
        "well-xornesecrosssheephoused", "well xornesecrosssheephoused",
        "well-yornesecrosssheephoused", "well yornesecrosssheephoused",
        "well-zornesecrosssheephoused", "well zornesecrosssheephoused",
        "well-balnesecrosssheephoused", "well balnesecrosssheephoused",
        "well-dalnesecrosssheephoused", "well dalnesecrosssheephoused",
        "well-falnesecrosssheephoused", "well falnesecrosssheephoused",
        "well-halnesecrosssheephoused", "well halnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-walnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-halnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-gilnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-walnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-valnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-kalnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('walnesecrosssheephousing', 'gilnesecrosssheephousing', 'hornesecrosssheephousing', 'jolnesecrosssheephousing', 'kornesecrosssheephousing', 'melnesecrosssheephousing', 'mornesecrosssheephousing', 'nornesecrosssheephousing', 'qornesecrosssheephousing', 'rornesecrosssheephousing', 'sornesecrosssheephousing', 'tornesecrosssheephousing', 'vornesecrosssheephousing', 'xornesecrosssheephousing', 'yornesecrosssheephousing', 'zornesecrosssheephousing', 'balnesecrosssheephousing', 'dalnesecrosssheephousing', 'falnesecrosssheephousing', 'halnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('walnesecrosssheephous', 'gilnesecrosssheephous', 'hornesecrosssheephous', 'jolnesecrosssheephous', 'kornesecrosssheephous', 'melnesecrosssheephous', 'mornesecrosssheephous', 'nornesecrosssheephous', 'qornesecrosssheephous', 'rornesecrosssheephous', 'sornesecrosssheephous', 'tornesecrosssheephous', 'vornesecrosssheephous', 'xornesecrosssheephous', 'yornesecrosssheephous', 'zornesecrosssheephous', 'balnesecrosssheephous', 'dalnesecrosssheephous', 'falnesecrosssheephous', 'halnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_kalnesecrosssheephoused_calnesecrosssheephoused_ulnesecrosssheephoused_malnesecrosssheephoused_nalnesecrosssheephoused_palnesecrosssheephoused_salnesecrosssheephoused_jalnesecrosssheephoused_lalnesecrosssheephoused_qalnesecrosssheephoused_xalnesecrosssheephoused_yalnesecrosssheephoused_zalnesecrosssheephoused_belnesecrosssheephoused_delnesecrosssheephoused_felnesecrosssheephoused_gelnesecrosssheephoused_helnesecrosssheephoused_jelnesecrosssheephoused_kelnesecrosssheephoused_review_routing():
    # Regression: how/is well-kalnesecrosssheephoused, well-calnesecrosssheephoused, well-ulnesecrosssheephoused, well-malnesecrosssheephoused, well-nalnesecrosssheephoused, well-palnesecrosssheephoused, well-salnesecrosssheephoused, well-jalnesecrosssheephoused, well-lalnesecrosssheephoused, well-qalnesecrosssheephoused, well-xalnesecrosssheephoused, well-yalnesecrosssheephoused, well-zalnesecrosssheephoused, well-belnesecrosssheephoused, well-delnesecrosssheephoused, well-felnesecrosssheephoused, well-gelnesecrosssheephoused, well-helnesecrosssheephoused, well-jelnesecrosssheephoused, well-kelnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-kalnesecrosssheephoused", "well kalnesecrosssheephoused",
        "well-calnesecrosssheephoused", "well calnesecrosssheephoused",
        "well-ulnesecrosssheephoused", "well ulnesecrosssheephoused",
        "well-malnesecrosssheephoused", "well malnesecrosssheephoused",
        "well-nalnesecrosssheephoused", "well nalnesecrosssheephoused",
        "well-palnesecrosssheephoused", "well palnesecrosssheephoused",
        "well-salnesecrosssheephoused", "well salnesecrosssheephoused",
        "well-jalnesecrosssheephoused", "well jalnesecrosssheephoused",
        "well-lalnesecrosssheephoused", "well lalnesecrosssheephoused",
        "well-qalnesecrosssheephoused", "well qalnesecrosssheephoused",
        "well-xalnesecrosssheephoused", "well xalnesecrosssheephoused",
        "well-yalnesecrosssheephoused", "well yalnesecrosssheephoused",
        "well-zalnesecrosssheephoused", "well zalnesecrosssheephoused",
        "well-belnesecrosssheephoused", "well belnesecrosssheephoused",
        "well-delnesecrosssheephoused", "well delnesecrosssheephoused",
        "well-felnesecrosssheephoused", "well felnesecrosssheephoused",
        "well-gelnesecrosssheephoused", "well gelnesecrosssheephoused",
        "well-helnesecrosssheephoused", "well helnesecrosssheephoused",
        "well-jelnesecrosssheephoused", "well jelnesecrosssheephoused",
        "well-kelnesecrosssheephoused", "well kelnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-kalnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-kelnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-calnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-kalnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-halnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-lelnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('kalnesecrosssheephousing', 'calnesecrosssheephousing', 'ulnesecrosssheephousing', 'malnesecrosssheephousing', 'nalnesecrosssheephousing', 'palnesecrosssheephousing', 'salnesecrosssheephousing', 'jalnesecrosssheephousing', 'lalnesecrosssheephousing', 'qalnesecrosssheephousing', 'xalnesecrosssheephousing', 'yalnesecrosssheephousing', 'zalnesecrosssheephousing', 'belnesecrosssheephousing', 'delnesecrosssheephousing', 'felnesecrosssheephousing', 'gelnesecrosssheephousing', 'helnesecrosssheephousing', 'jelnesecrosssheephousing', 'kelnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('kalnesecrosssheephous', 'calnesecrosssheephous', 'ulnesecrosssheephous', 'malnesecrosssheephous', 'nalnesecrosssheephous', 'palnesecrosssheephous', 'salnesecrosssheephous', 'jalnesecrosssheephous', 'lalnesecrosssheephous', 'qalnesecrosssheephous', 'xalnesecrosssheephous', 'yalnesecrosssheephous', 'zalnesecrosssheephous', 'belnesecrosssheephous', 'delnesecrosssheephous', 'felnesecrosssheephous', 'gelnesecrosssheephous', 'helnesecrosssheephous', 'jelnesecrosssheephous', 'kelnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_lelnesecrosssheephoused_nelnesecrosssheephoused_pelnesecrosssheephoused_selnesecrosssheephoused_telnesecrosssheephoused_velnesecrosssheephoused_xelnesecrosssheephoused_yelnesecrosssheephoused_zelnesecrosssheephoused_bolnesecrosssheephoused_dolnesecrosssheephoused_folnesecrosssheephoused_golnesecrosssheephoused_holnesecrosssheephoused_kolnesecrosssheephoused_lolnesecrosssheephoused_molnesecrosssheephoused_nolnesecrosssheephoused_polnesecrosssheephoused_solnesecrosssheephoused_review_routing():
    # Regression: how/is well-lelnesecrosssheephoused, well-nelnesecrosssheephoused, well-pelnesecrosssheephoused, well-selnesecrosssheephoused, well-telnesecrosssheephoused, well-velnesecrosssheephoused, well-xelnesecrosssheephoused, well-yelnesecrosssheephoused, well-zelnesecrosssheephoused, well-bolnesecrosssheephoused, well-dolnesecrosssheephoused, well-folnesecrosssheephoused, well-golnesecrosssheephoused, well-holnesecrosssheephoused, well-kolnesecrosssheephoused, well-lolnesecrosssheephoused, well-molnesecrosssheephoused, well-nolnesecrosssheephoused, well-polnesecrosssheephoused, well-solnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-lelnesecrosssheephoused", "well lelnesecrosssheephoused",
        "well-nelnesecrosssheephoused", "well nelnesecrosssheephoused",
        "well-pelnesecrosssheephoused", "well pelnesecrosssheephoused",
        "well-selnesecrosssheephoused", "well selnesecrosssheephoused",
        "well-telnesecrosssheephoused", "well telnesecrosssheephoused",
        "well-velnesecrosssheephoused", "well velnesecrosssheephoused",
        "well-xelnesecrosssheephoused", "well xelnesecrosssheephoused",
        "well-yelnesecrosssheephoused", "well yelnesecrosssheephoused",
        "well-zelnesecrosssheephoused", "well zelnesecrosssheephoused",
        "well-bolnesecrosssheephoused", "well bolnesecrosssheephoused",
        "well-dolnesecrosssheephoused", "well dolnesecrosssheephoused",
        "well-folnesecrosssheephoused", "well folnesecrosssheephoused",
        "well-golnesecrosssheephoused", "well golnesecrosssheephoused",
        "well-holnesecrosssheephoused", "well holnesecrosssheephoused",
        "well-kolnesecrosssheephoused", "well kolnesecrosssheephoused",
        "well-lolnesecrosssheephoused", "well lolnesecrosssheephoused",
        "well-molnesecrosssheephoused", "well molnesecrosssheephoused",
        "well-nolnesecrosssheephoused", "well nolnesecrosssheephoused",
        "well-polnesecrosssheephoused", "well polnesecrosssheephoused",
        "well-solnesecrosssheephoused", "well solnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-lelnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-solnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-nelnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-lelnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-kelnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-tolnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('lelnesecrosssheephousing', 'nelnesecrosssheephousing', 'pelnesecrosssheephousing', 'selnesecrosssheephousing', 'telnesecrosssheephousing', 'velnesecrosssheephousing', 'xelnesecrosssheephousing', 'yelnesecrosssheephousing', 'zelnesecrosssheephousing', 'bolnesecrosssheephousing', 'dolnesecrosssheephousing', 'folnesecrosssheephousing', 'golnesecrosssheephousing', 'holnesecrosssheephousing', 'kolnesecrosssheephousing', 'lolnesecrosssheephousing', 'molnesecrosssheephousing', 'nolnesecrosssheephousing', 'polnesecrosssheephousing', 'solnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('lelnesecrosssheephous', 'nelnesecrosssheephous', 'pelnesecrosssheephous', 'selnesecrosssheephous', 'telnesecrosssheephous', 'velnesecrosssheephous', 'xelnesecrosssheephous', 'yelnesecrosssheephous', 'zelnesecrosssheephous', 'bolnesecrosssheephous', 'dolnesecrosssheephous', 'folnesecrosssheephous', 'golnesecrosssheephous', 'holnesecrosssheephous', 'kolnesecrosssheephous', 'lolnesecrosssheephous', 'molnesecrosssheephous', 'nolnesecrosssheephous', 'polnesecrosssheephous', 'solnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_tolnesecrosssheephoused_bulnesecrosssheephoused_dulnesecrosssheephoused_fulnesecrosssheephoused_gulnesecrosssheephoused_hulnesecrosssheephoused_kulnesecrosssheephoused_lulnesecrosssheephoused_mulnesecrosssheephoused_nulnesecrosssheephoused_pulnesecrosssheephoused_sulnesecrosssheephoused_vulnesecrosssheephoused_xulnesecrosssheephoused_yulnesecrosssheephoused_zulnesecrosssheephoused_alnesecrosssheephoused_elnesecrosssheephoused_ilnesecrosssheephoused_olnesecrosssheephoused_review_routing():
    # Regression: how/is well-tolnesecrosssheephoused, well-bulnesecrosssheephoused, well-dulnesecrosssheephoused, well-fulnesecrosssheephoused, well-gulnesecrosssheephoused, well-hulnesecrosssheephoused, well-kulnesecrosssheephoused, well-lulnesecrosssheephoused, well-mulnesecrosssheephoused, well-nulnesecrosssheephoused, well-pulnesecrosssheephoused, well-sulnesecrosssheephoused, well-vulnesecrosssheephoused, well-xulnesecrosssheephoused, well-yulnesecrosssheephoused, well-zulnesecrosssheephoused, well-alnesecrosssheephoused, well-elnesecrosssheephoused, well-ilnesecrosssheephoused, well-olnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-tolnesecrosssheephoused", "well tolnesecrosssheephoused",
        "well-bulnesecrosssheephoused", "well bulnesecrosssheephoused",
        "well-dulnesecrosssheephoused", "well dulnesecrosssheephoused",
        "well-fulnesecrosssheephoused", "well fulnesecrosssheephoused",
        "well-gulnesecrosssheephoused", "well gulnesecrosssheephoused",
        "well-hulnesecrosssheephoused", "well hulnesecrosssheephoused",
        "well-kulnesecrosssheephoused", "well kulnesecrosssheephoused",
        "well-lulnesecrosssheephoused", "well lulnesecrosssheephoused",
        "well-mulnesecrosssheephoused", "well mulnesecrosssheephoused",
        "well-nulnesecrosssheephoused", "well nulnesecrosssheephoused",
        "well-pulnesecrosssheephoused", "well pulnesecrosssheephoused",
        "well-sulnesecrosssheephoused", "well sulnesecrosssheephoused",
        "well-vulnesecrosssheephoused", "well vulnesecrosssheephoused",
        "well-xulnesecrosssheephoused", "well xulnesecrosssheephoused",
        "well-yulnesecrosssheephoused", "well yulnesecrosssheephoused",
        "well-zulnesecrosssheephoused", "well zulnesecrosssheephoused",
        "well-alnesecrosssheephoused", "well alnesecrosssheephoused",
        "well-elnesecrosssheephoused", "well elnesecrosssheephoused",
        "well-ilnesecrosssheephoused", "well ilnesecrosssheephoused",
        "well-olnesecrosssheephoused", "well olnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-tolnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-olnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-bulnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-tolnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-solnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-culnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('tolnesecrosssheephousing', 'bulnesecrosssheephousing', 'dulnesecrosssheephousing', 'fulnesecrosssheephousing', 'gulnesecrosssheephousing', 'hulnesecrosssheephousing', 'kulnesecrosssheephousing', 'lulnesecrosssheephousing', 'mulnesecrosssheephousing', 'nulnesecrosssheephousing', 'pulnesecrosssheephousing', 'sulnesecrosssheephousing', 'vulnesecrosssheephousing', 'xulnesecrosssheephousing', 'yulnesecrosssheephousing', 'zulnesecrosssheephousing', 'alnesecrosssheephousing', 'elnesecrosssheephousing', 'ilnesecrosssheephousing', 'olnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('tolnesecrosssheephous', 'bulnesecrosssheephous', 'dulnesecrosssheephous', 'fulnesecrosssheephous', 'gulnesecrosssheephous', 'hulnesecrosssheephous', 'kulnesecrosssheephous', 'lulnesecrosssheephous', 'mulnesecrosssheephous', 'nulnesecrosssheephous', 'pulnesecrosssheephous', 'sulnesecrosssheephous', 'vulnesecrosssheephous', 'xulnesecrosssheephous', 'yulnesecrosssheephous', 'zulnesecrosssheephous', 'alnesecrosssheephous', 'elnesecrosssheephous', 'ilnesecrosssheephous', 'olnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_culnesecrosssheephoused_julnesecrosssheephoused_qulnesecrosssheephoused_rulnesecrosssheephoused_tulnesecrosssheephoused_wulnesecrosssheephoused_aulnesecrosssheephoused_eulnesecrosssheephoused_iulnesecrosssheephoused_oulnesecrosssheephoused_bamnesecrosssheephoused_damnesecrosssheephoused_famnesecrosssheephoused_gamnesecrosssheephoused_hamnesecrosssheephoused_jamnesecrosssheephoused_kamnesecrosssheephoused_lamnesecrosssheephoused_mamnesecrosssheephoused_namnesecrosssheephoused_review_routing():
    # Regression: how/is well-culnesecrosssheephoused, well-julnesecrosssheephoused, well-qulnesecrosssheephoused, well-rulnesecrosssheephoused, well-tulnesecrosssheephoused, well-wulnesecrosssheephoused, well-aulnesecrosssheephoused, well-eulnesecrosssheephoused, well-iulnesecrosssheephoused, well-oulnesecrosssheephoused, well-bamnesecrosssheephoused, well-damnesecrosssheephoused, well-famnesecrosssheephoused, well-gamnesecrosssheephoused, well-hamnesecrosssheephoused, well-jamnesecrosssheephoused, well-kamnesecrosssheephoused, well-lamnesecrosssheephoused, well-mamnesecrosssheephoused, well-namnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-culnesecrosssheephoused", "well culnesecrosssheephoused",
        "well-julnesecrosssheephoused", "well julnesecrosssheephoused",
        "well-qulnesecrosssheephoused", "well qulnesecrosssheephoused",
        "well-rulnesecrosssheephoused", "well rulnesecrosssheephoused",
        "well-tulnesecrosssheephoused", "well tulnesecrosssheephoused",
        "well-wulnesecrosssheephoused", "well wulnesecrosssheephoused",
        "well-aulnesecrosssheephoused", "well aulnesecrosssheephoused",
        "well-eulnesecrosssheephoused", "well eulnesecrosssheephoused",
        "well-iulnesecrosssheephoused", "well iulnesecrosssheephoused",
        "well-oulnesecrosssheephoused", "well oulnesecrosssheephoused",
        "well-bamnesecrosssheephoused", "well bamnesecrosssheephoused",
        "well-damnesecrosssheephoused", "well damnesecrosssheephoused",
        "well-famnesecrosssheephoused", "well famnesecrosssheephoused",
        "well-gamnesecrosssheephoused", "well gamnesecrosssheephoused",
        "well-hamnesecrosssheephoused", "well hamnesecrosssheephoused",
        "well-jamnesecrosssheephoused", "well jamnesecrosssheephoused",
        "well-kamnesecrosssheephoused", "well kamnesecrosssheephoused",
        "well-lamnesecrosssheephoused", "well lamnesecrosssheephoused",
        "well-mamnesecrosssheephoused", "well mamnesecrosssheephoused",
        "well-namnesecrosssheephoused", "well namnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-culnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-namnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-julnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-culnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-olnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-pamnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('culnesecrosssheephousing', 'julnesecrosssheephousing', 'qulnesecrosssheephousing', 'rulnesecrosssheephousing', 'tulnesecrosssheephousing', 'wulnesecrosssheephousing', 'aulnesecrosssheephousing', 'eulnesecrosssheephousing', 'iulnesecrosssheephousing', 'oulnesecrosssheephousing', 'bamnesecrosssheephousing', 'damnesecrosssheephousing', 'famnesecrosssheephousing', 'gamnesecrosssheephousing', 'hamnesecrosssheephousing', 'jamnesecrosssheephousing', 'kamnesecrosssheephousing', 'lamnesecrosssheephousing', 'mamnesecrosssheephousing', 'namnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('culnesecrosssheephous', 'julnesecrosssheephous', 'qulnesecrosssheephous', 'rulnesecrosssheephous', 'tulnesecrosssheephous', 'wulnesecrosssheephous', 'aulnesecrosssheephous', 'eulnesecrosssheephous', 'iulnesecrosssheephous', 'oulnesecrosssheephous', 'bamnesecrosssheephous', 'damnesecrosssheephous', 'famnesecrosssheephous', 'gamnesecrosssheephous', 'hamnesecrosssheephous', 'jamnesecrosssheephous', 'kamnesecrosssheephous', 'lamnesecrosssheephous', 'mamnesecrosssheephous', 'namnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_pamnesecrosssheephoused_ramnesecrosssheephoused_samnesecrosssheephoused_tamnesecrosssheephoused_vamnesecrosssheephoused_wamnesecrosssheephoused_xamnesecrosssheephoused_yamnesecrosssheephoused_zamnesecrosssheephoused_aamnesecrosssheephoused_eamnesecrosssheephoused_iamnesecrosssheephoused_oamnesecrosssheephoused_bemnesecrosssheephoused_demnesecrosssheephoused_femnesecrosssheephoused_gemnesecrosssheephoused_hemnesecrosssheephoused_jemnesecrosssheephoused_kemnesecrosssheephoused_review_routing():
    # Regression: how/is well-pamnesecrosssheephoused, well-ramnesecrosssheephoused, well-samnesecrosssheephoused, well-tamnesecrosssheephoused, well-vamnesecrosssheephoused, well-wamnesecrosssheephoused, well-xamnesecrosssheephoused, well-yamnesecrosssheephoused, well-zamnesecrosssheephoused, well-aamnesecrosssheephoused, well-eamnesecrosssheephoused, well-iamnesecrosssheephoused, well-oamnesecrosssheephoused, well-bemnesecrosssheephoused, well-demnesecrosssheephoused, well-femnesecrosssheephoused, well-gemnesecrosssheephoused, well-hemnesecrosssheephoused, well-jemnesecrosssheephoused, well-kemnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-pamnesecrosssheephoused", "well pamnesecrosssheephoused",
        "well-ramnesecrosssheephoused", "well ramnesecrosssheephoused",
        "well-samnesecrosssheephoused", "well samnesecrosssheephoused",
        "well-tamnesecrosssheephoused", "well tamnesecrosssheephoused",
        "well-vamnesecrosssheephoused", "well vamnesecrosssheephoused",
        "well-wamnesecrosssheephoused", "well wamnesecrosssheephoused",
        "well-xamnesecrosssheephoused", "well xamnesecrosssheephoused",
        "well-yamnesecrosssheephoused", "well yamnesecrosssheephoused",
        "well-zamnesecrosssheephoused", "well zamnesecrosssheephoused",
        "well-aamnesecrosssheephoused", "well aamnesecrosssheephoused",
        "well-eamnesecrosssheephoused", "well eamnesecrosssheephoused",
        "well-iamnesecrosssheephoused", "well iamnesecrosssheephoused",
        "well-oamnesecrosssheephoused", "well oamnesecrosssheephoused",
        "well-bemnesecrosssheephoused", "well bemnesecrosssheephoused",
        "well-demnesecrosssheephoused", "well demnesecrosssheephoused",
        "well-femnesecrosssheephoused", "well femnesecrosssheephoused",
        "well-gemnesecrosssheephoused", "well gemnesecrosssheephoused",
        "well-hemnesecrosssheephoused", "well hemnesecrosssheephoused",
        "well-jemnesecrosssheephoused", "well jemnesecrosssheephoused",
        "well-kemnesecrosssheephoused", "well kemnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-pamnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-kemnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-ramnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-pamnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-namnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-lemnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('pamnesecrosssheephousing', 'ramnesecrosssheephousing', 'samnesecrosssheephousing', 'tamnesecrosssheephousing', 'vamnesecrosssheephousing', 'wamnesecrosssheephousing', 'xamnesecrosssheephousing', 'yamnesecrosssheephousing', 'zamnesecrosssheephousing', 'aamnesecrosssheephousing', 'eamnesecrosssheephousing', 'iamnesecrosssheephousing', 'oamnesecrosssheephousing', 'bemnesecrosssheephousing', 'demnesecrosssheephousing', 'femnesecrosssheephousing', 'gemnesecrosssheephousing', 'hemnesecrosssheephousing', 'jemnesecrosssheephousing', 'kemnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('pamnesecrosssheephous', 'ramnesecrosssheephous', 'samnesecrosssheephous', 'tamnesecrosssheephous', 'vamnesecrosssheephous', 'wamnesecrosssheephous', 'xamnesecrosssheephous', 'yamnesecrosssheephous', 'zamnesecrosssheephous', 'aamnesecrosssheephous', 'eamnesecrosssheephous', 'iamnesecrosssheephous', 'oamnesecrosssheephous', 'bemnesecrosssheephous', 'demnesecrosssheephous', 'femnesecrosssheephous', 'gemnesecrosssheephous', 'hemnesecrosssheephous', 'jemnesecrosssheephous', 'kemnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_lemnesecrosssheephoused_memnesecrosssheephoused_nemnesecrosssheephoused_pemnesecrosssheephoused_remnesecrosssheephoused_semnesecrosssheephoused_temnesecrosssheephoused_vemnesecrosssheephoused_wemnesecrosssheephoused_xemnesecrosssheephoused_yemnesecrosssheephoused_zemnesecrosssheephoused_aemnesecrosssheephoused_eemnesecrosssheephoused_iemnesecrosssheephoused_oemnesecrosssheephoused_bimnesecrosssheephoused_dimnesecrosssheephoused_fimnesecrosssheephoused_gimnesecrosssheephoused_review_routing():
    # Regression: how/is well-lemnesecrosssheephoused, well-memnesecrosssheephoused, well-nemnesecrosssheephoused, well-pemnesecrosssheephoused, well-remnesecrosssheephoused, well-semnesecrosssheephoused, well-temnesecrosssheephoused, well-vemnesecrosssheephoused, well-wemnesecrosssheephoused, well-xemnesecrosssheephoused, well-yemnesecrosssheephoused, well-zemnesecrosssheephoused, well-aemnesecrosssheephoused, well-eemnesecrosssheephoused, well-iemnesecrosssheephoused, well-oemnesecrosssheephoused, well-bimnesecrosssheephoused, well-dimnesecrosssheephoused, well-fimnesecrosssheephoused, well-gimnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-lemnesecrosssheephoused", "well lemnesecrosssheephoused",
        "well-memnesecrosssheephoused", "well memnesecrosssheephoused",
        "well-nemnesecrosssheephoused", "well nemnesecrosssheephoused",
        "well-pemnesecrosssheephoused", "well pemnesecrosssheephoused",
        "well-remnesecrosssheephoused", "well remnesecrosssheephoused",
        "well-semnesecrosssheephoused", "well semnesecrosssheephoused",
        "well-temnesecrosssheephoused", "well temnesecrosssheephoused",
        "well-vemnesecrosssheephoused", "well vemnesecrosssheephoused",
        "well-wemnesecrosssheephoused", "well wemnesecrosssheephoused",
        "well-xemnesecrosssheephoused", "well xemnesecrosssheephoused",
        "well-yemnesecrosssheephoused", "well yemnesecrosssheephoused",
        "well-zemnesecrosssheephoused", "well zemnesecrosssheephoused",
        "well-aemnesecrosssheephoused", "well aemnesecrosssheephoused",
        "well-eemnesecrosssheephoused", "well eemnesecrosssheephoused",
        "well-iemnesecrosssheephoused", "well iemnesecrosssheephoused",
        "well-oemnesecrosssheephoused", "well oemnesecrosssheephoused",
        "well-bimnesecrosssheephoused", "well bimnesecrosssheephoused",
        "well-dimnesecrosssheephoused", "well dimnesecrosssheephoused",
        "well-fimnesecrosssheephoused", "well fimnesecrosssheephoused",
        "well-gimnesecrosssheephoused", "well gimnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-lemnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-gimnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-memnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-lemnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-kemnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-himnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('lemnesecrosssheephousing', 'memnesecrosssheephousing', 'nemnesecrosssheephousing', 'pemnesecrosssheephousing', 'remnesecrosssheephousing', 'semnesecrosssheephousing', 'temnesecrosssheephousing', 'vemnesecrosssheephousing', 'wemnesecrosssheephousing', 'xemnesecrosssheephousing', 'yemnesecrosssheephousing', 'zemnesecrosssheephousing', 'aemnesecrosssheephousing', 'eemnesecrosssheephousing', 'iemnesecrosssheephousing', 'oemnesecrosssheephousing', 'bimnesecrosssheephousing', 'dimnesecrosssheephousing', 'fimnesecrosssheephousing', 'gimnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('lemnesecrosssheephous', 'memnesecrosssheephous', 'nemnesecrosssheephous', 'pemnesecrosssheephous', 'remnesecrosssheephous', 'semnesecrosssheephous', 'temnesecrosssheephous', 'vemnesecrosssheephous', 'wemnesecrosssheephous', 'xemnesecrosssheephous', 'yemnesecrosssheephous', 'zemnesecrosssheephous', 'aemnesecrosssheephous', 'eemnesecrosssheephous', 'iemnesecrosssheephous', 'oemnesecrosssheephous', 'bimnesecrosssheephous', 'dimnesecrosssheephous', 'fimnesecrosssheephous', 'gimnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW


def test_himnesecrosssheephoused_jimnesecrosssheephoused_kimnesecrosssheephoused_limnesecrosssheephoused_mimnesecrosssheephoused_nimnesecrosssheephoused_pimnesecrosssheephoused_rimnesecrosssheephoused_simnesecrosssheephoused_timnesecrosssheephoused_vimnesecrosssheephoused_wimnesecrosssheephoused_ximnesecrosssheephoused_yimnesecrosssheephoused_zimnesecrosssheephoused_aimnesecrosssheephoused_eimnesecrosssheephoused_iimnesecrosssheephoused_oimnesecrosssheephoused_bomnesecrosssheephoused_review_routing():
    # Regression: how/is well-himnesecrosssheephoused, well-jimnesecrosssheephoused, well-kimnesecrosssheephoused, well-limnesecrosssheephoused, well-mimnesecrosssheephoused, well-nimnesecrosssheephoused, well-pimnesecrosssheephoused, well-rimnesecrosssheephoused, well-simnesecrosssheephoused, well-timnesecrosssheephoused, well-vimnesecrosssheephoused, well-wimnesecrosssheephoused, well-ximnesecrosssheephoused, well-yimnesecrosssheephoused, well-zimnesecrosssheephoused, well-aimnesecrosssheephoused, well-eimnesecrosssheephoused, well-iimnesecrosssheephoused, well-oimnesecrosssheephoused, well-bomnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-himnesecrosssheephoused", "well himnesecrosssheephoused",
        "well-jimnesecrosssheephoused", "well jimnesecrosssheephoused",
        "well-kimnesecrosssheephoused", "well kimnesecrosssheephoused",
        "well-limnesecrosssheephoused", "well limnesecrosssheephoused",
        "well-mimnesecrosssheephoused", "well mimnesecrosssheephoused",
        "well-nimnesecrosssheephoused", "well nimnesecrosssheephoused",
        "well-pimnesecrosssheephoused", "well pimnesecrosssheephoused",
        "well-rimnesecrosssheephoused", "well rimnesecrosssheephoused",
        "well-simnesecrosssheephoused", "well simnesecrosssheephoused",
        "well-timnesecrosssheephoused", "well timnesecrosssheephoused",
        "well-vimnesecrosssheephoused", "well vimnesecrosssheephoused",
        "well-wimnesecrosssheephoused", "well wimnesecrosssheephoused",
        "well-ximnesecrosssheephoused", "well ximnesecrosssheephoused",
        "well-yimnesecrosssheephoused", "well yimnesecrosssheephoused",
        "well-zimnesecrosssheephoused", "well zimnesecrosssheephoused",
        "well-aimnesecrosssheephoused", "well aimnesecrosssheephoused",
        "well-eimnesecrosssheephoused", "well eimnesecrosssheephoused",
        "well-iimnesecrosssheephoused", "well iimnesecrosssheephoused",
        "well-oimnesecrosssheephoused", "well oimnesecrosssheephoused",
        "well-bomnesecrosssheephoused", "well bomnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-himnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-bomnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-jimnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-himnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-gimnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-domnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('himnesecrosssheephousing', 'jimnesecrosssheephousing', 'kimnesecrosssheephousing', 'limnesecrosssheephousing', 'mimnesecrosssheephousing', 'nimnesecrosssheephousing', 'pimnesecrosssheephousing', 'rimnesecrosssheephousing', 'simnesecrosssheephousing', 'timnesecrosssheephousing', 'vimnesecrosssheephousing', 'wimnesecrosssheephousing', 'ximnesecrosssheephousing', 'yimnesecrosssheephousing', 'zimnesecrosssheephousing', 'aimnesecrosssheephousing', 'eimnesecrosssheephousing', 'iimnesecrosssheephousing', 'oimnesecrosssheephousing', 'bomnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('himnesecrosssheephous', 'jimnesecrosssheephous', 'kimnesecrosssheephous', 'limnesecrosssheephous', 'mimnesecrosssheephous', 'nimnesecrosssheephous', 'pimnesecrosssheephous', 'rimnesecrosssheephous', 'simnesecrosssheephous', 'timnesecrosssheephous', 'vimnesecrosssheephous', 'wimnesecrosssheephous', 'ximnesecrosssheephous', 'yimnesecrosssheephous', 'zimnesecrosssheephous', 'aimnesecrosssheephous', 'eimnesecrosssheephous', 'iimnesecrosssheephous', 'oimnesecrosssheephous', 'bomnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW

def test_domnesecrosssheephoused_fomnesecrosssheephoused_gomnesecrosssheephoused_homnesecrosssheephoused_jomnesecrosssheephoused_komnesecrosssheephoused_lomnesecrosssheephoused_momnesecrosssheephoused_nomnesecrosssheephoused_pomnesecrosssheephoused_romnesecrosssheephoused_somnesecrosssheephoused_tomnesecrosssheephoused_vomnesecrosssheephoused_womnesecrosssheephoused_xomnesecrosssheephoused_yomnesecrosssheephoused_zomnesecrosssheephoused_aomnesecrosssheephoused_eomnesecrosssheephoused_review_routing():
    # Regression: how/is well-domnesecrosssheephoused, well-fomnesecrosssheephoused, well-gomnesecrosssheephoused, well-homnesecrosssheephoused, well-jomnesecrosssheephoused, well-komnesecrosssheephoused, well-lomnesecrosssheephoused, well-momnesecrosssheephoused, well-nomnesecrosssheephoused, well-pomnesecrosssheephoused, well-romnesecrosssheephoused, well-somnesecrosssheephoused, well-tomnesecrosssheephoused, well-vomnesecrosssheephoused, well-womnesecrosssheephoused, well-xomnesecrosssheephoused, well-yomnesecrosssheephoused, well-zomnesecrosssheephoused, well-aomnesecrosssheephoused, well-eomnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-domnesecrosssheephoused", "well domnesecrosssheephoused",
        "well-fomnesecrosssheephoused", "well fomnesecrosssheephoused",
        "well-gomnesecrosssheephoused", "well gomnesecrosssheephoused",
        "well-homnesecrosssheephoused", "well homnesecrosssheephoused",
        "well-jomnesecrosssheephoused", "well jomnesecrosssheephoused",
        "well-komnesecrosssheephoused", "well komnesecrosssheephoused",
        "well-lomnesecrosssheephoused", "well lomnesecrosssheephoused",
        "well-momnesecrosssheephoused", "well momnesecrosssheephoused",
        "well-nomnesecrosssheephoused", "well nomnesecrosssheephoused",
        "well-pomnesecrosssheephoused", "well pomnesecrosssheephoused",
        "well-romnesecrosssheephoused", "well romnesecrosssheephoused",
        "well-somnesecrosssheephoused", "well somnesecrosssheephoused",
        "well-tomnesecrosssheephoused", "well tomnesecrosssheephoused",
        "well-vomnesecrosssheephoused", "well vomnesecrosssheephoused",
        "well-womnesecrosssheephoused", "well womnesecrosssheephoused",
        "well-xomnesecrosssheephoused", "well xomnesecrosssheephoused",
        "well-yomnesecrosssheephoused", "well yomnesecrosssheephoused",
        "well-zomnesecrosssheephoused", "well zomnesecrosssheephoused",
        "well-aomnesecrosssheephoused", "well aomnesecrosssheephoused",
        "well-eomnesecrosssheephoused", "well eomnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-domnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-eomnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-fomnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-domnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-bomnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-iomnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('domnesecrosssheephousing', 'fomnesecrosssheephousing', 'gomnesecrosssheephousing', 'homnesecrosssheephousing', 'jomnesecrosssheephousing', 'komnesecrosssheephousing', 'lomnesecrosssheephousing', 'momnesecrosssheephousing', 'nomnesecrosssheephousing', 'pomnesecrosssheephousing', 'romnesecrosssheephousing', 'somnesecrosssheephousing', 'tomnesecrosssheephousing', 'vomnesecrosssheephousing', 'womnesecrosssheephousing', 'xomnesecrosssheephousing', 'yomnesecrosssheephousing', 'zomnesecrosssheephousing', 'aomnesecrosssheephousing', 'eomnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('domnesecrosssheephous', 'fomnesecrosssheephous', 'gomnesecrosssheephous', 'homnesecrosssheephous', 'jomnesecrosssheephous', 'komnesecrosssheephous', 'lomnesecrosssheephous', 'momnesecrosssheephous', 'nomnesecrosssheephous', 'pomnesecrosssheephous', 'romnesecrosssheephous', 'somnesecrosssheephous', 'tomnesecrosssheephous', 'vomnesecrosssheephous', 'womnesecrosssheephous', 'xomnesecrosssheephous', 'yomnesecrosssheephous', 'zomnesecrosssheephous', 'aomnesecrosssheephous', 'eomnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW

def test_iomnesecrosssheephoused_oomnesecrosssheephoused_bumnesecrosssheephoused_dumnesecrosssheephoused_fumnesecrosssheephoused_gumnesecrosssheephoused_humnesecrosssheephoused_jumnesecrosssheephoused_kumnesecrosssheephoused_lumnesecrosssheephoused_mumnesecrosssheephoused_numnesecrosssheephoused_pumnesecrosssheephoused_rumnesecrosssheephoused_sumnesecrosssheephoused_tumnesecrosssheephoused_vumnesecrosssheephoused_wumnesecrosssheephoused_xumnesecrosssheephoused_yumnesecrosssheephoused_review_routing():
    # Regression: how/is well-iomnesecrosssheephoused, well-oomnesecrosssheephoused, well-bumnesecrosssheephoused, well-dumnesecrosssheephoused, well-fumnesecrosssheephoused, well-gumnesecrosssheephoused, well-humnesecrosssheephoused, well-jumnesecrosssheephoused, well-kumnesecrosssheephoused, well-lumnesecrosssheephoused, well-mumnesecrosssheephoused, well-numnesecrosssheephoused, well-pumnesecrosssheephoused, well-rumnesecrosssheephoused, well-sumnesecrosssheephoused, well-tumnesecrosssheephoused, well-vumnesecrosssheephoused, well-wumnesecrosssheephoused, well-xumnesecrosssheephoused, well-yumnesecrosssheephoused
    # about supplied code fell through to generation; they ask how the
    # supplied code stands, so they route to review, while gerunds/nouns stay generate.
    for adj in (
        "well-iomnesecrosssheephoused", "well iomnesecrosssheephoused",
        "well-oomnesecrosssheephoused", "well oomnesecrosssheephoused",
        "well-bumnesecrosssheephoused", "well bumnesecrosssheephoused",
        "well-dumnesecrosssheephoused", "well dumnesecrosssheephoused",
        "well-fumnesecrosssheephoused", "well fumnesecrosssheephoused",
        "well-gumnesecrosssheephoused", "well gumnesecrosssheephoused",
        "well-humnesecrosssheephoused", "well humnesecrosssheephoused",
        "well-jumnesecrosssheephoused", "well jumnesecrosssheephoused",
        "well-kumnesecrosssheephoused", "well kumnesecrosssheephoused",
        "well-lumnesecrosssheephoused", "well lumnesecrosssheephoused",
        "well-mumnesecrosssheephoused", "well mumnesecrosssheephoused",
        "well-numnesecrosssheephoused", "well numnesecrosssheephoused",
        "well-pumnesecrosssheephoused", "well pumnesecrosssheephoused",
        "well-rumnesecrosssheephoused", "well rumnesecrosssheephoused",
        "well-sumnesecrosssheephoused", "well sumnesecrosssheephoused",
        "well-tumnesecrosssheephoused", "well tumnesecrosssheephoused",
        "well-vumnesecrosssheephoused", "well vumnesecrosssheephoused",
        "well-wumnesecrosssheephoused", "well wumnesecrosssheephoused",
        "well-xumnesecrosssheephoused", "well xumnesecrosssheephoused",
        "well-yumnesecrosssheephoused", "well yumnesecrosssheephoused",
    ):
        assert detect_task(f"how {adj} is this code?") == TASK_REVIEW
        assert detect_task(f"how {adj} is this function?") == TASK_REVIEW
        assert detect_task(f"is this code {adj}?") == TASK_REVIEW
        assert detect_task(f"is this function {adj}?") == TASK_REVIEW
    assert detect_task("how well-iomnesecrosssheephoused is this fabric?") == TASK_GENERATE
    assert detect_task("is this shoe well-yumnesecrosssheephoused?") == TASK_GENERATE
    assert detect_task("write well-oomnesecrosssheephoused code") == TASK_GENERATE
    assert (
        detect_task(
            "do not check how well-iomnesecrosssheephoused this code is, "
            "just explain this code"
        )
        == TASK_EXPLAIN
    )
    assert detect_task("how summarizing is this code?") == TASK_EXPLAIN
    assert detect_task("is this code reusable?") == TASK_EXPLAIN
    assert detect_task("how well-yumnesecrosssheephoused is this code?") == TASK_REVIEW
    assert detect_task("how well-zumnesecrosssheephoused is this code?") == TASK_GENERATE
    assert detect_task("how well-leccesecrosssheephoused is this code?") == TASK_REVIEW
    for gerund in ('domnesecrosssheephousing', 'fomnesecrosssheephousing', 'gomnesecrosssheephousing', 'homnesecrosssheephousing', 'jomnesecrosssheephousing', 'komnesecrosssheephousing', 'lomnesecrosssheephousing', 'momnesecrosssheephousing', 'nomnesecrosssheephousing', 'pomnesecrosssheephousing', 'romnesecrosssheephousing', 'somnesecrosssheephousing', 'tomnesecrosssheephousing', 'vomnesecrosssheephousing', 'womnesecrosssheephousing', 'xomnesecrosssheephousing', 'yomnesecrosssheephousing', 'zomnesecrosssheephousing', 'aomnesecrosssheephousing', 'eomnesecrosssheephousing'):
        assert detect_task(f"how {gerund} is this code?") == TASK_GENERATE
    for noun in ('domnesecrosssheephous', 'fomnesecrosssheephous', 'gomnesecrosssheephous', 'homnesecrosssheephous', 'jomnesecrosssheephous', 'komnesecrosssheephous', 'lomnesecrosssheephous', 'momnesecrosssheephous', 'nomnesecrosssheephous', 'pomnesecrosssheephous', 'romnesecrosssheephous', 'somnesecrosssheephous', 'tomnesecrosssheephous', 'vomnesecrosssheephous', 'womnesecrosssheephous', 'xomnesecrosssheephous', 'yomnesecrosssheephous', 'zomnesecrosssheephous', 'aomnesecrosssheephous', 'eomnesecrosssheephous'):
        assert detect_task(f"what is the {noun} of this code?") == TASK_GENERATE
    assert detect_task("how well-glazed is this code?") == TASK_REVIEW
    assert detect_task("how well-drained is this code?") == TASK_REVIEW
    assert detect_task("how well-slow-cooked is this code?") == TASK_GENERATE
    assert detect_task("how well-hardened is this code?") == TASK_GENERATE
    assert detect_task("how well-stiffened is this code?") == TASK_GENERATE
    for adj in ("certified", "licensed", "permitted", "authorized", "approved", "accepted"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_GENERATE
        assert detect_task(f"is this code well-{adj}?") == TASK_REVIEW
    assert detect_task("how well-cached is this code?") == TASK_GENERATE
    assert detect_task("is this code well-cached?") == TASK_EXPLAIN
    assert detect_task("how well-coordinated is this code?") == TASK_GENERATE
    for adj in ("dyed", "bleached", "ironed", "pressed", "patched", "carved", "sealed"):
        assert detect_task(f"how well-{adj} is this code?") == TASK_REVIEW
    assert detect_task("how well-scaffolded is this code?") == TASK_REVIEW
    assert detect_task("how well-warehoused is this code?") == TASK_REVIEW
