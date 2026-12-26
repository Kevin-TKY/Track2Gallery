# Track2Gallery agent instructions

For a full handoff read START_HERE.md, docs/roadmap.md and all three files under docs/spec/.
The user authorizes the initial local commit and one local commit per completed task.
Do not create a remote repository, set a remote, push, release, upload or change global Git
configuration. Do not overwrite unrelated work. Keep the legacy project read-only.

## First commit

1. Verify the working directory, Git root, current branch, index, untracked files and
   any history. Work in the extracted directory, never a parent or legacy repository.
   Use Git, uv, and Python 3.12. Use existing tools or a user-local environment.
   Never invent a Git identity or bypass hooks. If no usable author or committer exists,
   report the missing setting. Continue independent work. Do not merge implementation
   changes into the initial snapshot. A separate clean copy of the starter can be used
   to retain the snapshot until the identity is available.
2. In a fresh directory or empty main repository run the commands below. The preview
   initializes an empty main branch when needed and prints the exact 19 starter files.
   Review those paths and contents before committing. Do not add local assets.
   The bootstrap script only stages the explicit list. It never pushes.

```bash
uv sync --locked
uv run --locked python scripts/bootstrap.py
uv run --locked ruff format --check src tests scripts
uv run --locked ruff check src tests scripts
uv run --locked pytest -q tests
uv run --locked track2gallery --version
uv run --locked python scripts/bootstrap.py --commit
git show --stat --oneline HEAD
git status --short
```

3. If the root already has commits, inspect history and continue from the first unfinished
   task. Never run bootstrap again on an initialized history. Do not create empty commits
   or reset, rebase, amend or force an existing branch. If another repo encloses this
   directory, leave it untouched. Work from a separate standalone project directory.
   An interrupted staging step requires review of the entire index before retrying.
   On an empty repository, if the exact reviewed starter set is already staged with no
   unrelated changes, finish that commit directly using the subject in bootstrap.py.

## Task loop

- Implement tasks in order. Read legacy source as evidence only. Never run legacy scripts
  or install legacy environments blindly. Do not change any legacy file or nested .git.
  Do not commit images, weights, private paths, credentials, personal data or copied
  third-party trees. Preserve fixture expectations. Document intentional behavior changes.
- Keep algorithms separate from model I/O. Keep IDs and metadata explicit. Use English
  docstrings and type hints. Limit identity scope to one video. Add dependencies with uv
  only as needed. Keep the lockfile synchronized. Keep CPU tests independent of downloads
  and private files. Put any real-model test behind explicit opt-in outside default CI.
- For each task update docs/roadmap.md with status and evidence. Run the checks below.
  Fix failures without weakening assertions. Review the diff, then stage only individually
  reviewed source, config, docs and tests using git add -- followed by exact paths.
  Never use git add ., git add -A or git add -f. Inspect git diff --cached --name-status,
  git diff --cached and git diff --cached --check. Ensure git ls-files -- data weights
  outputs is empty and verify no external data or unrelated edits are in the index.
  Commit the verified work locally with the subject listed in docs/roadmap.md.
- When external assets are unavailable, complete the independent implementation and test
  it with explicit substitutes. Commit the verified subset with a truthful, narrower subject
  and mark the real integration pending. Do not treat synthetic output as real parity.
  Continue later independent tasks. Avoid redoing completed work if resumed.
- Report commit hashes, checks, remaining uncertainties, model verification levels and
  the actual command to run the pipeline. Do not mark tasks complete with failing tests.

```bash
uv sync --locked
uv run --locked ruff format --check src tests scripts
uv run --locked ruff check src tests scripts
uv run --locked pytest -q tests
git diff --check
git status --short
```
