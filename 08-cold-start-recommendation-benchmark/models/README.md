# Local new-user model

From the experiment directory, run `& .\.venv\Scripts\python.exe -m src.train`
to create or regenerate `models/new_user_v1.npz`. Training replaces that
generated file after checking a temporary copy. Keep it local. Never publish
the model, histories, or recommendation responses.

Version 1 uses numeric arrays for sorted catalog IDs, normalized known genres,
positive counts, tie priorities and the selected neighbor matrix. The last
array is empty for a policy without CF. A byte array encodes JSON with the
schema version, seed, release digest, method, settings and array checksum.
No user histories are stored. The loader disables pickles and checks fields,
array layout, ranges, settings and integrity. Use locally generated files only.
A checksum detects accidental changes and cannot authenticate a file.

Use Python 3.11 and the [pinned dependencies](../requirements.txt).
Regenerate after changes to the release, scoring code, split, version or
configuration. If the model is missing, damaged or incompatible, rerun
training before using [the CLI](../README.md#local-recommendations).
