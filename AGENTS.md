# Track2Gallery development guide

## Start with the current assignment

Use the user's request, this file, the assigned specification in `docs/spec/`, and the
current implementation and tests. Inspect the relevant call path before editing.
Completed specifications are historical context. Consult a specific section only if a
concrete ambiguity remains. The roadmap records progress and does not queue work.

Work in the existing repository. Check the Git root, branch, working tree and index.
Preserve user edits and staged changes. Never rerun repository initialization, bootstrap,
legacy import or checkpoint conversion as a routine development step.

Keep the legacy project read-only. Do not create a remote repository, set a remote,
push, release, upload or change global Git configuration unless the user explicitly
authorizes that action.

## Engineering conventions

- Reuse the production pipeline for the CLI, Python API and experiments. Keep domain
  logic independent of disk layout, model imports and report generation.
- Preserve existing defaults and behavior outside the assigned change. Keep source IDs,
  frame indices, original prediction indices, detection IDs, tracklets and identities
  distinct. Scope person IDs to one run of one video.
- Use typed Python, small testable functions and English docstrings. Follow the existing
  config schema. Validate unknown fields, avoid hidden defaults and keep CLI and API
  behavior consistent. Manage dependencies with uv and update uv.lock when needed.
- Keep default tests CPU-friendly and independent of model downloads, private footage
  or network access. Use synthetic fixtures and explicit test doubles. Keep real-model
  checks opt-in. Never silently substitute a fake model in production.
- Keep original inputs read-only. Never commit local configs, credentials, photos,
  weights, embeddings, prediction caches, experiment outputs or machine-specific paths.
  Preserve model provenance and license notices. Do not use unrestricted pickle loading
  in the application or for reading caches.
- Do not change dual-NMS, duplicate merging, occlusion matching, tracking, Re-ID or
  identity association semantics merely to make caching or experiments easier.

## Verify and document

Run focused tests during development and the existing regression suite before handoff.
Use the repository's CI commands if they have changed. The standard checks are below.

```bash
uv sync --locked
uv run --locked ruff format --check src tests scripts
uv run --locked ruff check src tests scripts
uv run --locked pytest -q tests
git diff --check
git status --short
```

Update README.md when user-facing behavior changes. Update only the relevant roadmap
entry when progress changes. Keep verified evidence and outstanding limitations separate.
Report unavailable assets honestly and continue independent tests. Never change expected
answers merely to make a regression pass.

## Git and handoff

When authorized to commit, review and stage only the requested paths or hunks using
`git add --` followed by exact paths. Never use `git add .`, `git add -A` or `git add -f`.
Check `git diff --cached --name-status`, `git diff --cached` and `git diff --cached --check`.
Ensure `git ls-files -- data weights outputs cache` is empty. Do not include unrelated
staged work. Do not blanket-stage, reset, amend, bypass hooks, change Git identity, push,
or publish without explicit authorization. Report what changed, the checks actually run,
unresolved issues, and the local commit if created.
