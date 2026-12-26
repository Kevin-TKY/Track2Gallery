"""Prepare a new local repository and optionally create its first commit."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBJECT = "chore: initialize Track2Gallery and define implementation tasks"
FILES = (
    ".github/workflows/ci.yml",
    ".gitignore",
    ".python-version",
    "AGENTS.md",
    "README.md",
    "START_HERE.md",
    "docs/roadmap.md",
    "docs/spec/task01.md",
    "docs/spec/task02.md",
    "docs/spec/task03.md",
    "pyproject.toml",
    "scripts/bootstrap.py",
    "src/track2gallery/__init__.py",
    "src/track2gallery/__main__.py",
    "src/track2gallery/cli.py",
    "tests/fixtures/task01.json",
    "tests/fixtures/task02.json",
    "tests/test_cli.py",
    "uv.lock",
)


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=ROOT, check=check, capture_output=True, text=True)


def git(*args: str) -> str:
    return run("git", *args).stdout.strip()


def verify_root() -> None:
    if any(
        k in os.environ
        for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")
    ):
        raise SystemExit("Refusing Git directory or index overrides.")
    if (ROOT / ".git").is_symlink():
        raise SystemExit("Refusing a symlinked .git directory.")
    top = run("git", "rev-parse", "--show-toplevel", check=False)
    if top.returncode == 0:
        if Path(top.stdout.strip()).resolve() != ROOT:
            raise SystemExit("Parent Git repository detected. Use a separate directory.")
    else:
        if any((p / ".git").exists() for p in (ROOT, *ROOT.parents)):
            raise SystemExit("Existing Git metadata detected. Check the working tree.")
        git("init", "-b", "main")
    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise SystemExit("Unexpected Git root.")
    if not run("git", "rev-parse", "--verify", "HEAD", check=False).returncode:
        raise SystemExit("History already exists. No new commit created. Follow AGENTS.md.")
    if git("symbolic-ref", "--short", "HEAD") != "main":
        raise SystemExit("Expected an unborn main branch. Inspect before continuing.")
    if git("for-each-ref", "--count=1", "--format=%(refname)"):
        raise SystemExit("Unexpected refs in a new repository. Inspect before continuing.")


def bootstrap(commit: bool) -> None:
    verify_root()
    for name in FILES:
        path = ROOT / name
        if not path.is_file() or path.resolve() != path:
            raise SystemExit(f"Expected regular starter file: {name}")
    for name in ("data/legacy/", "weights/", "outputs/"):
        if run("git", "check-ignore", "-q", "--", name, check=False).returncode:
            raise SystemExit(f"Missing ignore rule for {name}")
    staged = set(git("diff", "--cached", "--name-only", "-z").split("\0")) - {""}
    if staged:
        raise SystemExit(
            "Index is not empty. Inspect staged changes before doing anything else."
        )
    print(f"First commit candidate ({len(FILES)} files):", *FILES, sep="\n", flush=True)
    if not commit:
        print("Preview complete. No files staged.")
        return
    for key in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
        git("var", key)
    git("add", "--", *FILES)
    actual = set(git("diff", "--cached", "--name-only", "-z").split("\0")) - {""}
    if actual != set(FILES):
        raise SystemExit("Unexpected staged paths. Inspect the index. No commit created.")
    git("diff", "--cached", "--check")
    print(git("commit", "-m", SUBJECT))
    print(git("log", "-1", "--oneline"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", action="store_true", help="Stage starter files and commit.")
    try:
        bootstrap(parser.parse_args().commit)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.stderr or exc.stdout or str(exc)) from exc
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
