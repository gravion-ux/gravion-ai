# gravion-ai

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/gravion-ux/gravion-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/gravion-ux/gravion-ai/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-4000%2B%20passed-brightgreen.svg)](#testing)
[![codecov](https://codecov.io/gh/gravion-ux/gravion-ai/branch/main/graph/badge.svg)](https://codecov.io/gh/gravion-ux/gravion-ai)

> **Status: Active** — actively developed flagship platform. The detailed
> capability and limitation notes below are the source of truth for what is
> implemented locally, provider-backed, or still an operations decision.

**Gravion AI — one modular AI platform, every kind of AI a startup needs, ready to rename, re-policy and run as your own.**

**At a glance (verified 19 Dec 2026):** 19 specialist models · 15 modules
(chat, support, coder, cyber, agentic, website-builder, image, music,
video, translation, summarization, retrieval, data-analysis, document-qa,
all-in-one) · 64,001,285 catalog parameters counted from stored weights ·
4,143 tests · live browser demo:
<https://gravion-ux.github.io/gravion-ai/> · built by Priyanshu Kumar Thakur.
Open to investors and acquisition interest — see the demo, then the code.

Startups building an AI product today start from zero: months of plumbing
before the first useful answer. Gravion AI is the base they should start
from instead — a single module system that carries many kinds of AI
(chat, support, coding, website building, music, image, video, security,
agentic tools, and an all-in-one package), offered at four tiers of
readiness, under one licensing and identity layer.

You give it a name (the default is **Gravion**), teach it your company
and your work policy, and run it — on the built-in **Gravion Core**
engine, or on any inference endpoint you operate, with your own API key.

> **Status — read this before expecting magic.** Gravion AI is
> built in pieces, and the piece roadmap in
> [ARCHITECTURE.md](ARCHITECTURE.md) is **complete**: every module
> is implemented, every tier bundle is packaged, and the services
> (licensing authority, governed self-upgrade, training pipelines)
> are built. Gravion Core now includes compact local trained weights
> (`src/gravion_ai/data/gravion-core-weights.json`, 10,586,543
> parameters counted from the stored quantized weights) trained
> only from the bundled Gravion corpus. Each specialist bundle now
> also includes compact local trained weights, trained only from
> its bundled Gravion-owned seed corpus and counted from the stored
> artifacts in the model registry; public hosting remains an
> operations step.
> Piece 1 shipped the *foundation*: the core scaffold,
> the module registry with one module (chat) wired end-to-end, the
> Gravion model registry with starter data, and the complete licensing
> subsystem. Piece 2 adds the **support** and **coder** modules, wired
> end-to-end on the same path, and the Tier 2 (Basic) registry/bundle packaging entries for
> **Gravion Chat** and **Gravion Code**. Piece 3 adds
> the **image** and **music** modules on the same path — each turns a
> request into a structured brief (mode/kind, aspect, duration, mood)
> for its model — and the Tier 2 (Basic) registry/bundle packaging entries for **Gravion Vision**
> and **Gravion Audio**. Piece 4 adds the **video**
> module on the same path — a structured brief (mode, duration,
> aspect, reference frames) for **Gravion Video**, whose Tier 2 (Basic)
> registry/bundle packaging entry ships in this build — plus an offline local renderer
> that turns a request into a real short MP4 for development. The
> long-form pipeline (scene planning and stitching, up to ~1 hour)
> remains **planned** with the higher-tier bundles. Piece 5 adds the
> **website-builder** module on the same path — a structured brief
> (mode, site type, pages, style) for **Gravion Builder**, whose
> Tier 2 (Basic) registry/bundle packaging entry ships in this build — plus an offline
> local builder that turns a brief into a real static website
> (HTML, CSS and JS files) for development. Piece 6 adds the
> **cyber** and **agentic** modules on the same path — cyber briefs
> (task, deterministically extracted indicators, stated severity)
> for **Gravion Shield** and agent briefs (task, tools, steps) for
> **Gravion Agent**, whose Tier 2 (Basic) registry/bundle packaging entries ship in this build — plus an offline local planner that writes structured
> agent plan files (plans only; the local planner executes
> nothing). Piece 7 packages the tiers: every specialist model is
> now offered as **Tier 1 (Complete)** and **Tier 3
> (Intermediate)** bundles alongside Tier 2, tier bundles get
> completeness checks and deterministic hashed descriptors
> (`gravion bundles`), and training jobs get a spec + validator
> (`gravion train`) — Gravion Core and specialist jobs train
> locally from bundled Gravion-owned seed corpora. Piece 8 completes the platform:
> the **all-in-one** module (routing by `<module>:` directive,
> chat by default) and **Gravion Omni**, the Tier 4 (Advanced)
> flagship serving every capability — every module is now
> implemented and every tier bundle is complete. What remains on
> the roadmap is services, not modules: the hosted licensing
> authority, the governed self-upgrade service, and the customer
> training pipelines. Piece 9 implements the **hosted licensing
> authority service**: a standard-library HTTP service running the
> §8.4 entitlement protocol (`gravion authority serve`), verified
> end-to-end against a live server in the test suite — where it is
> publicly hosted is an operations decision, not a code one.
> Piece 10 implements the **governed self-upgrade service** (§9):
> a standing operator permission, issuer-signed update packages,
> bugfix/enhancement scope only, changelogs written before
> activation, retained previous versions, and automatic rollback
> on a failed self-check (`gravion upgrade`). Piece 11 completes
> the roadmap with the **training pipelines**: dataset preparation
> for customer fine-tuning — strict validation, deduplication, a
> deterministic train/validation split and a hashed dataset
> report (`gravion train prepare`) — feeding the job pipeline
> from Piece 7.

---

## The four tiers

Tiers are readiness levels over the *same* modules — what changes is
how trained each module is when it reaches you.

| Tier | Name | What you get |
|---|---|---|
| 1 | **Complete** | A complete, ready AI. Name it, teach it your company + policy, use it. |
| 2 | **Basic** | Basic-trained variants of every module — a working base you keep training on your own data. |
| 3 | **Intermediate** | Already trained to a level that takes a startup years to reach in-house. |
| 4 | **Advanced** | The top tier: advanced-trained modules on the full Gravion platform, headroom to go further. |

Every tier: renameable (default name *Gravion*), company-policy
injection, your own endpoint + API key if you want one, and **governed
self-upgrade** — Gravion may propose bug fixes and enhancements, but it
applies them only after your one-time explicit permission, with every
change logged and reversible.

## Modules

| Module | Type | Status |
|---|---|---|
| chat | Chat bot | ✅ implemented (reference module) |
| support | Support bot | ✅ implemented (Piece 2) |
| coder | Coding assistant | ✅ implemented (Piece 2) |
| website-builder | Website builder | ✅ implemented (Piece 5) |
| music | Music generation | ✅ implemented (Piece 3) |
| image | Image generation/editing | ✅ implemented (Piece 3) |
| video | Video generation/editing (long-form pipeline planned) | ✅ implemented (Piece 4) |
| cyber | Cyber/security AI | ✅ implemented (Piece 6) |
| agentic | Agentic tool developer | ✅ implemented (Piece 6) |
| all-in-one | Every module, one deployment | ✅ implemented (Piece 8) |

Modules are sold/used individually (variant packages) or together
(all-in-one). Each module declares the capability it needs; the
**Gravion model registry** resolves which Gravion model serves it.

## Gravion Agent

`gravion_ai.agent` is Gravion's own personal agent, built clean-room by
Priyanshu Kumar Thakur: chat, plan, tools, memory and screen
click/type in one loop. It answers openly and directly — normal
questions are not refused and no fake restrictions are added. The
only hard limits are protector safety gates on actions: other
people's data, payments, deletion and illegal harm need the user's
approval, and mail/payment/delete tools do not exist in the agent at
all. Screen click/type/form actions always go through an approval
gate and every action is logged. That is safety, not censorship.

- Tools that actually run: local memory save/recall/reminders, files
  inside a sandbox folder only, an allowlisted safe shell, public
  web fetch, and a headless-browser screen lane (open page, list
  elements, screenshot, click/type with approval).
- Backends: Gravion Core answers free chat locally (tool intents use
  a deterministic router), or connect any chat-completions style
  endpoint with your own key (BYOK) via
  `GRAVION_AGENT_ENDPOINT_URL` / `GRAVION_AGENT_ENDPOINT_KEY` /
  `GRAVION_AGENT_ENDPOINT_MODEL`, or a `config.json` beside the agent
  home. Keys are read from the environment only, never stored.
- Local HTTP API + web UI: `python3 -m gravion_ai.agent.api`
  (127.0.0.1:8765 by default). CLI:
  `python3 -m gravion_ai.agent.cli "yaad rakho kal call hai"`.
- Honest limit: Gravion Core is a small local classifier, not a big
  model. Real conversation and planning come from the endpoint you
  connect; without one the agent still runs its tools offline.

The agent is a package inside Gravion AI, not a new catalog model or
module, so the model/module counts above are unchanged.

## The Gravion model registry

Gravion's own models, registered as data (`src/gravion_ai/data/models.json`),
not hardcoded logic: **Gravion Core** (the built-in offline engine —
*available now* with included compact local weights), **Gravion Chat** and **Gravion Code** (*available
since Piece 2* as Tier 2 registry/bundle packaging entries), **Gravion Vision** and
**Gravion Audio** (*available since Piece 3* as Tier 2 registry/bundle packaging entries), **Gravion Video** (*available since Piece 4* as a Tier 2
registry/bundle packaging entry), **Gravion Builder** (*available since
Piece 5* as a Tier 2 registry/bundle packaging entry), **Gravion Shield** and
**Gravion Agent** (*available since Piece 6* as Tier 2
registry/bundle packaging entries),
and **Gravion Omni** (*available since Piece 8*), the all-in-one flagship at the Advanced tier.
**Gravion Support** (dedicated customer-support specialist) and
**Gravion Review** (code-review specialist) join the registry with
included local weights trained from their own Gravion-owned seed corpora.
**Gravion Translate** (Hindi/English/Hinglish phrasebook translation),
**Gravion Summary** (extractive summarization), **Gravion Search**
(sparse-embedding passage retrieval), **Gravion Analyst** (descriptive
statistics from supplied numbers) and **Gravion DocQA** (extractive
document Q&A) extend the catalog to text-understanding types, each
with its own module, included local weights and deterministic local
engine.
Deployments can register private variants by dropping their own
`models.json` into the deployment home — same schema, same validation.

Every entry that ships weights also has a **measured specification**
(`src/gravion_ai/data/model_specs.json`): the architecture, the
embedding width, the vocabulary and class counts, the storage dtype,
the quantization method, the parameter count split by storage dtype,
the licence, and a SHA-256 digest of the whole specification. Every
measured field is computed from the shipped weights artifact, and the
test suite fails if the specification file drifts away from the
weights, so the registry can never claim a size the model does not
have. Storage dtype and quantization method are reported separately —
`int8` is how a tensor is stored, `symmetric-int8` is how it was
quantized — and the parameters are counted per dtype, so a float32
bias vector is never counted as an int8 weight. The bundled models
declare no base model: each is trained from its own bundled
Gravion-owned seed corpus, not from another model.

```bash
gravion models list                         # the whole registry
gravion models list --capability video      # only models that serve video
gravion models list --min-parameters 1000000 # only models at least this large
gravion models spec gravion-core            # the measured specification
```

### The periodic table of models

The catalog also reads as a periodic table (`src/gravion_ai/periodic.py`):
every model is an element with its own unique element-style name and
two-letter symbol derived from it, named from Greek mythology and
Latin roots so each is remembered at first hearing (Core **Zeusium**
`Zy`, Chat **Hermium** `Hr`, Shield **Aegium** `Ae`, Omni **Pantium**
`Pn`, Canvas **Pictorium** `Pi`, Melody **Orphium** `Or`, … — each
name tied to what the model does, checked against all 118 real element names
and symbols with no collision), an atomic
number (catalog order) and an atomic mass (its counted parameter
count, exactly as registered). The **group** column is the capability
family — Language, Code, Security & Agents, Media, Knowledge, and
Omni for models serving many families at once — and the **period**
row is the size band (period 1 under 100k parameters, period 4 at 10M
and above). Empty cells are *predicted slots*: the places a future
model would sit, each with a suggestion for what could fill it. It is
a view over the registry, not a second registry, so a deployment's
own `models.json` gets its own table.

```bash
gravion models periodic                     # terminal grid + legend
gravion models periodic --symbol Sv         # one element
gravion models periodic --group media       # one family column
gravion models periodic --period 1          # one size-band row
gravion models periodic --compare Sv Gv     # two elements side by side
gravion models periodic --suggest           # predicted empty slots
gravion models periodic --html table.html   # standalone HTML grid
gravion models periodic --svg table.svg     # standalone SVG grid
```

## Quickstart

Requires Python 3.10+.

```bash
git clone https://github.com/gravion-ux/gravion-ai.git
cd gravion-ai
pip install -e .

gravion init --name Gravion --company "Acme Robotics"
gravion status
gravion doctor
gravion chat "hello, what are you?"
gravion support "where is my invoice?"
gravion web serve
gravion export --out my-deployment.zip
```

`gravion doctor` runs read-only production-readiness checks.
`gravion web serve` opens a modern local browser dashboard with
module cards, model-catalog status, a run timeline, file
attachments and roadmap items labelled separately from current
capability; see [docs/WEB.md](docs/WEB.md). An operator-owned bot
can be connected unchanged through the drop-in bot slot; see
[docs/BOT-SLOT.md](docs/BOT-SLOT.md). Production operations are
covered in [docs/PRODUCTION.md](docs/PRODUCTION.md).

**Parameter honesty:** Gravion Core includes a local sparse
n-gram embedding + direct linear softmax classifier trained only from the
bundled Gravion corpus (`src/gravion_ai/data/gravion-core-corpus.jsonl`,
5,657 examples across 779 answer classes, built from this repository's
own documentation and seed dataset). The saved artifact
(`src/gravion_ai/data/gravion-core-weights.json`) contains
**10,586,543 parameters**, counted from its stored quantized
direct, embedding, classifier, bias, transition, and unigram weights. On the
held-out set of 1,530 paraphrased prompts it answers 1,180 correctly
(77.1%), versus 0 for the earlier 750-parameter seed model. Gravion
Core is not a billions-of-parameters model. Across the seventeen
bundled models the registry holds **18,696,282 counted parameters**,
of which Gravion Core alone carries 10,586,543 — 10,575,629 of them
stored as int8 and quantized symmetrically, and 10,914 stored as
float32 in the bias and transition weights. Each specialist registry
entry (Chat, Code, Builder, Vision, Video, Audio, Shield, Agent and
Omni) also includes local sparse n-gram classifier weights trained
only from its bundled Gravion-owned seed corpus; the per-model
parameter counts and SHA-256 hashes in
`src/gravion_ai/data/models.json` are computed from the stored
artifacts, and every specialist keeps the same deterministic
offline fallback when no confident trained match is available. When a deployment
connects an inference endpoint, that endpoint model's parameter
count belongs to the connected model; Gravion provides the
platform, licensing, modules and packaging around it.

Local Gravion Core training uses local prompt/completion dataset
files only. Prepare a dataset with `gravion train prepare`, then run
a `gravion-core` job with `gravion train run --job job.json`; the
trained artifact is written under the deployment `data/models/`
path. If weights are missing, invalid, or not confident for a
prompt, Gravion Core falls back to its deterministic offline
responder.

Development mode needs **no license** and runs fully offline on
Gravion Core. Edit `policy.md` in the deployment home
(`~/.gravion-ai` by default, or `$GRAVION_HOME`) — that file is your
company policy, injected into every module's system context.

## Distilling wider wordings for Gravion Core

The repository also ships the tooling for widening the set of ways a prompt
can ask for an answer the model already knows. Generated wordings carry a
class id and never an answer, so a generated wording cannot change what the
model says. The pipeline, its gates and the measured result are described in
[docs/DISTILLATION.md](docs/DISTILLATION.md).

## Licensing — the short version

Gravion AI is built to be a commercial platform, and its licensing is
designed in two separate layers (full detail: [docs/LICENSING.md](docs/LICENSING.md)):

- **Legal entitlement.** Development and evaluation are free. Running
  Gravion in **production** requires a signed commercial agreement,
  which includes a negotiated **10–20% equity partnership**. The
  agreement commits Gravion to **no destructive kill switch**: the
  worst outcome of a lapsed agreement is suspension, never data loss.
- **Technical enforcement.** Every deployment has a cryptographic
  identity (Ed25519). Licenses and module manifests are issuer-signed
  and verified before anything runs in production. A server-side
  entitlement protocol (four fields only — deployment id, license
  hash, module, timestamp; no user data, ever) issues short-lived
  signed tokens, with a signed cache for offline grace. Every
  licensing event lands in a **tamper-evident, hash-chained audit
  log**. Suspended? `gravion export` still gives you everything —
  config, policy, registry, audit log and all your data.

```bash
gravion license identity        # this deployment's cryptographic identity
gravion license audit verify    # check the audit chain
```

## Repository layout

```
src/gravion_ai/
  config.py       deployment config, naming, company-policy injection
  registry.py     the module system (manifest + entrypoint, catalogue)
  catalog.py      the Gravion model registry (loader + validation)
  model_spec.py   measured model specifications (shape, dtype, digest)
  bundles.py      tier bundles: completeness checks + hashed descriptors
  upgrades.py     governed self-upgrade (§9): permission, signed
                  update packages, self-check, rollback
  training/       training jobs: spec, validation, honest run refusal
  data/models.json  the registry's starter data
  data/model_specs.json  measured specs for every shipped model
  providers.py    Gravion Core (built-in) + generic endpoint plumbing
  runtime.py      gate → verify → resolve → run; export
  modules/chat/   the reference module, wired end-to-end
  modules/support/  support bot: policy-grounded answers, human escalation
  modules/coder/    coding assistant: generate / review / explain tasks
  modules/image/    image generation/editing: generate / edit briefs
  modules/music/    music generation: track / jingle / score briefs
  modules/video/    video generation/editing: generate / edit briefs
                    + the local MP4 render pipeline
  modules/website_builder/  website building: build / iterate briefs
                    + the local static-site builder
  modules/cyber/    defensive security: analyse / triage / report
                    briefs with indicator extraction
  modules/agentic/  tool-using agents: plan / build / run briefs
                    + the local plan writer
  modules/all_in_one/  every module under one deployment: routing
                    by directive to the target module
  agent/          personal agent: chat/plan/tools/memory, screen
                  click/type with approval gate, custom API (BYOK),
                  local HTTP API + web UI
  licensing/      identity, signed licenses, signed modules, audit log,
                  entitlement protocol + gate — the licensing subsystem;
                  authority_server.py is the hosted authority service
docs/LICENSING.md       licensing design + protocol specification
LICENSE-COMMERCIAL.md   commercial agreement template (summary terms)
ARCHITECTURE.md         the full vision and piece-by-piece roadmap
```

## Testing

```bash
pip install -e ".[dev]"
python -m pytest -q
```

Of the 4,143 tests, 1,292 cover the licensing subsystem end-to-end (identity, signed
licenses, tamper rejection, audit-chain verification, the entitlement
protocol and its pinned privacy field set, gate states, suspension,
export-while-suspended), the Piece 2 support and coder modules
(grounding addendum, human escalation that never reaches the model,
coder task detection, Tier 2 bundle resolution, production runs of
both modules under signed manifests), the Piece 3 image and music
modules (mode/kind detection, aspect/duration/mood brief parsing,
Tier 2 bundle resolution for Gravion Vision and Gravion Audio), the
Piece 4 video module (mode/duration/aspect/reference-frame brief
parsing, the local MP4 render pipeline — real renders verified with
ffprobe, missing-frame and long-form refusals — and Tier 2 bundle
resolution for Gravion Video), the
Piece 5 website-builder module (mode/site-type/pages/style brief
parsing, the local static-site builder — real HTML/CSS/JS sites
written to disk, determinism, empty-brief refusals — and Tier 2
bundle resolution for Gravion Builder), the
Piece 6 cyber and agentic modules (task detection, indicator
extraction and severity parsing for cyber briefs; tool/step
parsing and the local plan writer — honest plan files, never
executions — for agent briefs; Tier 2 bundle resolution for
Gravion Shield and Gravion Agent), the
Piece 7 tier bundles (completeness per tier, deterministic hashed
descriptors, the honest Tier 4 refusal) and training jobs (spec
validation against the catalog, the no-backend run refusal), the
Piece 8 all-in-one module (directive routing with the target
module's own briefs, self-routing refusal, Omni-only model
resolution for the package) and Tier 4 completeness, the
Piece 9 authority service (health + entitlement over real HTTP,
malformed/unknown-license refusals, a production gate running
against the live service), the
Piece 10 governed self-upgrade (permission refusals, tampered /
unsigned / out-of-scope package refusals, changelog-before-
activation, retained backups, automatic rollback on a failed
self-check, manual rollback, grant/revoke persistence), the
Piece 11 dataset preparation (strict line validation, dedupe,
deterministic hashed splits, directory sources, refusal of
invalid or empty datasets), plus
config, providers, registry, catalog, the CLI, production doctor
checks, web file attachments and the drop-in bot slot.

## Sponsors

Sponsorship pays for the maintenance, triage and release time behind this tool. Sponsors are
listed here by name, and name placement starts at the $25 a month Sponsor tier or the $50
one-time Sponsor tier.

- [Sponsor on GitHub](https://github.com/sponsors/gravion-ux)

## Author

Priyanshu Kumar Thakur — [github.com/gravion-ux](https://github.com/gravion-ux)

## Licence

Source code: MIT (see [LICENSE](LICENSE)). Production deployments are
additionally governed by the commercial agreement —
[LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md).
