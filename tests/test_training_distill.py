import json

from gravion_ai.training.distill import (
    GeneratedWording,
    class_id_for,
    merge_examples,
    normalize_prompt,
    overlap,
    prompt_tokens,
    read_generated,
    reject_reason,
    split_holdout,
)


def test_class_id_is_stable_and_answer_specific():
    assert class_id_for("Hello there.") == class_id_for("Hello there.")
    assert class_id_for("Hello there.") != class_id_for("Goodbye there.")
    assert len(class_id_for("Hello there.")) == 16


def test_normalize_prompt_collapses_case_and_punctuation():
    assert normalize_prompt("  How does Gravion CORE work? ") == "how does gravion core work"


def test_overlap_is_jaccard():
    assert overlap(frozenset({"a", "b"}), frozenset({"a", "b"})) == 1.0
    assert overlap(frozenset({"a"}), frozenset({"b"})) == 0.0


def test_prompt_tokens_are_the_distinct_normalized_words():
    assert prompt_tokens("How does Gravion CORE work?") == frozenset(
        {"how", "does", "gravion", "core", "work"}
    )


def test_wording_with_unknown_class_is_rejected():
    reason = reject_reason(
        "how does it work",
        class_id=class_id_for("Some answer."),
        known_class_ids={class_id_for("Other answer.")},
        base_prompts=set(),
        heldout_prompts=set(),
        accepted=[],
    )
    assert reason == "unknown class"


def test_wording_matching_a_heldout_prompt_is_rejected():
    answer = "Some answer."
    reason = reject_reason(
        "how does gravion core work",
        class_id=class_id_for(answer),
        known_class_ids={class_id_for(answer)},
        base_prompts=set(),
        heldout_prompts={"how does gravion core work"},
        accepted=[],
    )
    assert reason == "held-out wording"


def test_wording_matching_a_base_prompt_is_rejected():
    answer = "Some answer."
    reason = reject_reason(
        "what is gravion core",
        class_id=class_id_for(answer),
        known_class_ids={class_id_for(answer)},
        base_prompts={"what is gravion core"},
        heldout_prompts=set(),
        accepted=[],
    )
    assert reason == "duplicate wording"


def test_wording_too_close_to_an_accepted_one_is_rejected():
    answer = "Some answer."
    accepted = [
        GeneratedWording(prompt="how does gravion core work", class_id=class_id_for(answer))
    ]
    reason = reject_reason(
        "how does gravion core work here",
        class_id=class_id_for(answer),
        known_class_ids={class_id_for(answer)},
        base_prompts=set(),
        heldout_prompts=set(),
        accepted=accepted,
    )
    assert reason == "overlaps an accepted wording"


def test_wording_too_close_to_a_heldout_wording_is_rejected():
    answer = "Some answer."
    reason = reject_reason(
        "how does gravion core work here",
        class_id=class_id_for(answer),
        known_class_ids={class_id_for(answer)},
        base_prompts=set(),
        heldout_prompts={"how does gravion core work"},
        accepted=[],
        heldout_by_class_id={class_id_for(answer): {"how does gravion core work"}},
    )
    assert reason == "overlaps a held-out wording"


def test_short_and_long_wording_is_rejected():
    answer = "Some answer."
    known = {class_id_for(answer)}
    assert reject_reason(
        "hi",
        class_id=class_id_for(answer),
        known_class_ids=known,
        base_prompts=set(),
        heldout_prompts=set(),
        accepted=[],
    ) == "too short"
    long = "word " * 40
    assert reject_reason(
        long,
        class_id=class_id_for(answer),
        known_class_ids=known,
        base_prompts=set(),
        heldout_prompts=set(),
        accepted=[],
    ) == "too long"


def test_merge_preserves_base_order_and_appends_generated():
    base = [("what is a", "Answer A."), ("what is b", "Answer B.")]
    generated = [
        GeneratedWording(prompt="tell me about a", class_id=class_id_for("Answer A.")),
        GeneratedWording(prompt="tell me about b", class_id=class_id_for("Answer B.")),
    ]
    answers = {"Answer A.": "Answer A.", "Answer B.": "Answer B."}
    answers_by_class_id = {class_id_for(k): v for k, v in answers.items()}
    merged = merge_examples(base, generated, answers_by_class_id=answers_by_class_id)
    assert merged[:2] == base
    assert ("tell me about a", "Answer A.") in merged
    assert ("tell me about b", "Answer B.") in merged
    assert len(merged) == 4


def test_merge_ignores_a_generated_wording_with_no_answer():
    base = [("what is a", "Answer A.")]
    generated = [GeneratedWording(prompt="tell me about z", class_id="deadbeefdeadbeef")]
    merged = merge_examples(base, generated, answers_by_class_id={})
    assert merged == base


def test_merge_skips_a_wording_that_conflicts_with_another_class():
    base = [("what is a", "Answer A.")]
    generated = [
        GeneratedWording(prompt="what is a", class_id=class_id_for("Answer B.")),
    ]
    answers_by_class_id = {class_id_for("Answer B."): "Answer B."}
    merged = merge_examples(base, generated, answers_by_class_id=answers_by_class_id)
    assert merged == base


def test_merge_skips_a_second_wording_for_a_request_already_used():
    base = [("what is a", "Answer A.")]
    generated = [
        GeneratedWording(prompt="tell me about a", class_id=class_id_for("Answer A.")),
        GeneratedWording(prompt="tell me about a", class_id=class_id_for("Answer B.")),
    ]
    answers_by_class_id = {
        class_id_for("Answer A."): "Answer A.",
        class_id_for("Answer B."): "Answer B.",
    }
    merged = merge_examples(base, generated, answers_by_class_id=answers_by_class_id)
    assert merged == [("what is a", "Answer A."), ("tell me about a", "Answer A.")]


def test_split_holdout_removes_one_wording_per_class():
    examples = [("p1", "A."), ("p2", "A."), ("p3", "B."), ("p4", "B.")]
    train, heldout = split_holdout(examples)
    assert len(train) == 2
    assert len(heldout) == 2
    assert {c for _, c in heldout} == {"A.", "B."}
    assert not set(train) & set(heldout)


def test_read_generated_skips_blank_and_malformed_lines(tmp_path):
    path = tmp_path / "wordings.jsonl"
    path.write_text(
        "\n"
        + json.dumps({"prompt": "tell me more", "class_id": "abc123"}) + "\n"
        + "not json\n"
        + json.dumps(
            {"prompt": "explain it", "class_id": "abc123", "source_id": "deadbeef"}
        )
        + "\n",
        encoding="utf-8",
    )

    rows = read_generated(path)

    assert [row.prompt for row in rows] == ["tell me more", "explain it"]
    assert rows[0].source == "generated"
    assert rows[1].source_id == "deadbeef"
