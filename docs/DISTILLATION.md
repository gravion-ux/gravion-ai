# Distilling wider wordings for Gravion Core

Gravion Core answers a fixed set of questions. The distillation pipeline in
this repository widens the *ways a prompt can ask* for an answer the model
already knows — without ever changing what the model says.

## The rule that makes it safe

A generated wording carries a **class id** and never an answer. The answer is
resolved from the base corpus when the two are merged, so generated text
cannot alter a model's output. The merge also drops a wording whose
normalized prompt already belongs to another answer, so two classes can never
claim the same request.

## The gates

Every gate is a rejection, not a repair. A wording that fails a gate is
dropped and counted:

| Gate | What it refuses |
|---|---|
| Length | A wording that is too short or too long |
| Shape | A wording that is not a plain one-line request |
| Known class | A wording whose class id is not in the corpus |
| Held-out wording | A wording that matches a held-out prompt |
| Duplicate | A wording that matches a prompt already in the corpus |
| Overlap | A wording that overlaps an accepted wording for the same class |
| Conflict | A wording whose normalized prompt already belongs to another answer |

## The tools

| Tool | What it does |
|---|---|
| `tools/generate_paraphrases.py` | Generates new wordings for existing classes and writes them as JSONL |
| `tools/train_core.py` | Trains the Core weights from the corpus, optionally merged with generated wordings, and can update the registry entry |
| `tools/eval_local_models.py` | Measures the accuracy of the local models over a held-out set |
| `tools/build_core_corpus.py` | Builds the Core corpus from the repository's own documentation |
| `tools/train_specialists.py` | Trains the specialist models from their own seed corpora |

The generator reads its base URLs, model names and the environment variables
that hold the keys from a local endpoints file that is never committed. The
file marks each endpoint with a role: `train` endpoints may produce training
wordings, `eval` endpoints produce only evaluation ones, so the same source
never trains and tests a model.

## The gates on shipping

Generated wordings are only worth shipping if they make the model better. Two
measurements decide it:

1. **Official held-out accuracy** — the shipped evaluation set, frozen and
   never regenerated, never extended from generated text.
2. **Cross-generator accuracy** — wordings produced by an evaluation-role
   endpoint, which never contributes training data.

The shipped model is accepted only when the official held-out accuracy
**strictly improves** and the cross-generator accuracy improves for every
model. A run that improves only one of the two does not ship.

## The measured result

The pilot covered 100 answer classes with four wordings each.

| Measurement | Shipped weights | Pilot model | Decision |
|---|---|---|---|
| Official held-out | 1,180 / 1,530 (77.1%) | 1,135 / 1,530 (74.2%) | **Rejected** |
| Cross-generator | 1 / 207 (0.5%) | 22 / 207 (10.6%) | Improved |

The pilot widened the recognised wordings considerably and still lost almost
three points of official held-out accuracy. Under the rule above, the
generated data **does not ship**. The tooling ships; the data stays out until
a run passes the gate.

## Reproducibility

`tools/train_core.py` on the committed corpus reproduces the shipped Core
weights byte for byte, with payload hash
`d7b9db30b1e54a631e8935ebf7b737326f1051e5100a2362bb4f9afe3c089add`,
5,657 examples across 779 answer classes and 10,586,543 counted parameters.
The corpus is read in file order and the model is trained with the defaults
the shipped weights were trained with, so the result depends only on the
corpus.
