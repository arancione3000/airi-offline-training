# AIRI offline training and assistant

AIRI is an experimental assistant that combines three separate components:
explicit conversation recall, small learned procedures, and a verified native
model. This repository also contains the offline training and evaluation
workflows. The assistant demo does **not** train or download neural weights.

## Quick start: try AIRI without weights

From the repository root with Python 3:

```sh
python3 scripts/assistant-runtime/chat.py --no-native
```

At the prompt, enter `Mi chiamo Áda e vivo a Torino. Come mi chiamo?`.
AIRI answers `Áda` from explicit conversation memory. Then ask
`In quale città vivo?` to recall `Torino`. Use `/reset` to clear the
conversation and `/exit` to leave. This example needs only Python's standard
library and does not attempt to load or download a model. An unsupported
request is reported without guessing. To enable native fallback, omit
`--no-native` and see the runtime guide for checkpoint, Torch and GitHub
requirements.

| What you want to do | Where to start |
| --- | --- |
| Chat, pass a JSON conversation, or configure the native fallback | [Assistant runtime guide](scripts/assistant-runtime/README.md) |
| Run assistant regression tests locally | `python3 -m unittest discover -s tests/assistant-runtime -v` |
| Try a separate browser demo for adaptive field reconciliation | [Browser demo](https://airi-riconciliazione.arancione3000.chatgpt.site/) |
| Reproduce the reconciliation experiment | [Pilot](scripts/research-training/adaptive-format-repair/README.md), [API examples](scripts/research-training/adaptive-format-repair/api/README.md), [frozen benchmark](scripts/research-training/adaptive-format-repair/BENCHMARK.md) |

The reconciliation pilot learns field mappings from examples and evaluates them
against independent cases before it accepts an update; it is not the native
chat model.

## Current experimental assistant

Run `python scripts/assistant-runtime/chat.py` for the new assistant entry point.
It includes a persistent procedural bank learned from examples, initially six experts. Use
`/learn FILE` or the trusted local lesson watcher to qualify and append more
experts without rewriting the approved neural weights. On precommitted tasks,
the learned bank answers 96/96 unseen-value final cases; on a fixed 24-case sample,
the same native model answers 0/24 both without examples and with eight TRAIN
examples in context, versus 24/24 with the learned bank. This is bounded program
induction with fixed wording and a seven-operation library, not evidence of
general Transformer superiority. See [growth results and limits](docs/MODULAR_GROWTH_RESULTS_20261116.md).

The [automatic update workflow](docs/AUTOMATIC_MODULAR_UPDATES_20261116.md) now learns
up to two additional procedural families per hourly cycle, publishes only after
regression checks, and audits without duplicate training when its 12-family catalog
is complete. It uses exact reference labels and no paid model/API. Local private
banks preserve their additions when importing newly installed bundled experts.

The [latest review and repairs](docs/MODULAR_REVIEW_20261116.md) document explicit
supervisor renewal, two registry fixes, and a fresh comparison that exposes both
procedural gains and failure on new question wording.

The [next research phase](scripts/research-training/semantic-routing-20261116/RESULTS.md)
records four learned-question routing hypotheses, including a pinned open
multilingual Transformer encoder. None cleared the predefined qualification
gate, so none replaces default routing. A gated research workflow retries only
when trusted examples, learner code or program bindings change. The [research
objective](docs/RESEARCH_OBJECTIVE.md) defines the evidence required before making
any claim of superiority over modern strong Transformers.

It can recall explicit names, residences and topics from the current conversation,
with source spans, corrections and conservative abstention. Native fallback uses the
existing hash-verified approved model loader and requires the usual native runtime
dependencies and GitHub access. See [setup, examples and limits](scripts/assistant-runtime/README.md).

Measurements are separate: the approved **native model remains revision 4, 23/92**.
The **composed assistant scores 27/92** in actual inference with the same weights and
memory, preserving all 23 earlier successes. New explicit-memory tests score 96/96
positive and 0/68 unsupported false answers. This is software recall, not a claim that
the neural weights learned those cases. The certified 897 TRAIN routes are preserved:
20 memory answers match their gold and 877 calls inherit unchanged native behavior.

The [architecture plan](docs/ARCHITECTURE_IMPROVEMENT_PLAN_20261115.md) and
[results](docs/ARCHITECTURE_IMPROVEMENT_RESULTS_20261115.md) document both the useful
memory component and the rejected broad-curriculum neural candidate. The
[continuous service](docs/AUTONOMOUS_RECOVERY_20261115.md) retains its checkpoint,
integrity and adoption gates; experimental weights are not silently activated.

## Historical October runner

The original October instructions below describe a different, bounded cycle. They
are not required to try the assistant or run the tests above.

This manual workflow resumes the native 1024-context experiment from update 1280,
using its original optimizer, RNG, data and reference. The CPU variant uses FP32
instead of BF16, with a new recipe fingerprint; only the verified original seed
is allowed to migrate. Subsequent checkpoints must match the FP32 recipe.
It stops after 13,107 updates, evaluates the original gates and 50 frozen prompts,
and leaves conversation assessment pending. It never promotes weights or writes
`generalist-state`.

Each standard public GitHub runner trains for at most four hours, stopping at the
next 16-update checkpoint. Model and optimizer are archived in a dedicated
prerelease; the SHA256 index is uploaded last and the release made visible only
after all uploads succeed. A successful chunk dispatches the next job. Failed
jobs do not chain; resume manually from the last committed release. Concurrency
prevents overlapping writers. The chain is capped at 64 jobs.

Before first launch, transfer the two original 1,280 ZIP archives and their index
to the dedicated `airi-offline-seed-01280` release. The user explicitly authorized the checkpoint transfer and public release
publication on 2026-10-06. The initial release contains six verified parts and a
committed index. The runner reconstructs the original ZIP archives and verifies
every part plus both original SHA256 digests before loading tensors.

Run **AIRI offline background training** on `main` with
`checkpoint_release=airi-offline-seed-01280` and `continuation=0`.
The index must contain the original experiment fingerprint and both archive
SHA256 digests and sizes. The downloader rejects other release namespaces,
unsafe archive paths, corrupt files and mismatched lineage.

Disable the workflow or cancel the active run to stop the chain. Existing
committed checkpoints remain available. The runner modifies only its ephemeral
checkout with the verified recovery patch; normal repository training stays
unchanged. `run.py` and `session.py` derive from the original frozen experiment with explicit
FP32 precision and 16-step checkpoint cadence. `persist.py` remains unchanged.
All script hashes and the new recipe are verified before training.

The runner lives in a small dedicated repository because the canonical AIRI
repository exceeded its GitHub size quota. AIRI source and native reference are
checked out from their immutable canonical commits.

The first job uses a short time budget and stops at the next 16-update snapshot
to verify remote persistence and continuation. Later jobs use four hours. Each
job also uploads an AIRI_PROGRESS_<run-id>.json status asset to its input
checkpoint release after its first 16 updates and then every 128 updates. Status
assets are separate from the immutable checkpoint index and model archives.
