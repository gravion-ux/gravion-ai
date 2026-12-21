# The Gravion local model store

Gravion can talk to a locally installed model that lives outside this
repository. The weights, their manifest and the notice that credits them are
local files. Nothing about them is committed here, and no provider, endpoint
or model identifier appears in this source tree.

The store answers three questions, and every answer is a measurement: what is
installed, is it intact, and can this machine host it. Asking a slot returns
the answer together with the time it took and the tokens it used.

## Layout

```
<store root>/
  <slot name>/
    manifest.json      the description of the slot
    <weight files>     the weights themselves
```

The store root is the `--store` flag, or the `GRAVION_MODEL_STORE` environment
variable, or `~/.gravion/models` when neither is given.

## The manifest

`manifest.json` is a small JSON document. It is written by `register_slot`,
and it is read back by `load_manifest`, which rejects anything that does not
match this contract.

| Field | Requirement |
|---|---|
| `slot` | Name of the slot; letters, digits, dots, dashes and underscores |
| `display_name` | Optional human-readable name |
| `format` | `gguf` or `safetensors` |
| `parameter_count` | Number of parameters in the model, as a non-negative integer |
| `quantization` | Optional quantization label, for example `Q4_K_M` |
| `context_length` | Context window in tokens, as a non-negative integer |
| `files` | Non-empty list of `{name, bytes, sha256}`; `name` is a plain file name |
| `server` | The command that serves the slot, as a list of strings |
| `attribution` | Path of the NOTICE file that credits the weights |

### Server placeholders

The `server` list is the command line that serves the slot. Four placeholders
are filled in when the server starts:

| Placeholder | Becomes |
|---|---|
| `{model}` | The path of the first weight file |
| `{weights_dir}` | The slot directory |
| `{host}` | The loopback address the server binds to |
| `{port}` | The port the server listens on |

Because the command lives in the manifest and not in the source, the runtime
that serves a given model is a local choice. This repository never names it.

### Attribution

`attribution` points at a NOTICE file kept next to the weights and outside the
repository. The manifest records where the credit is; the notice itself is not
committed. Keeping provenance out of the repository keeps the weights' origin
attributable without putting a third party's name in the source tree.

## Registering weights

```bash
gravion store register \
  --slot primary \
  --weights-dir /path/to/weights \
  --parameter-count 30000000000 \
  --quantization Q4_K_M \
  --context-length 8192 \
  --server serve --server --model --server {model} \
  --attribution /path/to/NOTICE.txt
```

Registering reads the size and SHA-256 of every weight file. It never loads a
model into memory, so a 30-billion-parameter model costs a hash pass rather
than 30 billion parameters of RAM.

If `--store` is given, the weights must already be inside that store. Adding
`--copy` copies them in first. The copy is explicit on purpose: a large model
should never be duplicated by accident.

## Checking what a machine can host

`gravion store capacity` compares the weight bytes against the machine's own
readings and returns a verdict:

| Verdict | Meaning |
|---|---|
| `fits_graphics_memory` | The weights fit in the graphics memory |
| `fits_memory` | The weights fit in the installed memory |
| `fits_memory_now` | The weights fit in the memory that is free right now |
| `too_large_for_this_machine` | The weights do not fit here |
| `missing` | The weight files are not on disk |

The report also lists the reasons, so "too large" always comes with the
numbers behind it. A model that does not fit is reported as such and is never
forced onto the machine.

The graphics-memory probe shells out to a vendor tool that can take seconds to
answer, so its reading is cached for a short window and refreshed on demand.

## Asking a model

```bash
gravion store ask --slot primary "what does this deployment do?"
```

The command starts the server the manifest names, asks it one question, prints
the answer and writes the timing and token count to stderr. The server is
always stopped again, including after a failure.

## Safety rules

- Plain HTTP is accepted only on the loopback interface; a remote endpoint must use HTTPS.
- Redirects are never followed, so a credential is never forwarded to a redirected address.
- No weight file is ever loaded into the Gravion process, and no weight file is ever written into the repository.

## What this does not do

It does not download weights, judge a model's reasoning, or decide that a
model is good enough to ship. It measures, compares and proposes; the decision
to promote a model stays with a human reading the numbers.
