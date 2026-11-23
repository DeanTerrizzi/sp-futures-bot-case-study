"""Push to GitHub, both places at once: the private repo (everything) and the public case study
(a sanitized copy, for showing the project to employers).

  .venv/bin/python tools/publish.py "What changed"   # run the tests, commit, push private, then sync public
  .venv/bin/python tools/publish.py --public-only      # only re-sync the public copy from the last commit
  .venv/bin/python tools/publish.py --dry-run          # build and scan the public copy; push nothing

How the public copy is made:
  * Only from files COMMITTED to the private repo (`git archive HEAD`), so anything .gitignore keeps out
    (.env with the tastytrade login, data/, models/, reports/, logs) can never be in it.
  * Minus the private-only files below; plus the public/ folder (the case-study README, docs, screenshots, CI)
    copied to the top level.
  * Scanned before every push: the values in your .env, your git email, tokens, keys, email addresses and
    local folder paths. If anything is found, nothing is pushed and the file is named (never the secret).
  * Committed under GitHub's private "noreply" address, not your real email.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_REPO = "DeanTerrizzi/sp-futures-bot-case-study"
NOREPLY = "11674389+DeanTerrizzi@users.noreply.github.com"
BUILD = ROOT / ".public-build"          # a local clone of the public repo (gitignored)
OVERLAY = "public/"                     # its contents become the public repo's top level
PRIVATE_ONLY = {"README.md", "CLAUDE.md"}  # the private README (replaced by public/README.md), assistant notes

NEVER = re.compile(r"(^|/)(\.env(\..+)?$|data/|models/|reports/|logs/|\.public-build/)|\.(db|sqlite|pkl|bi5|log)$")
ALLOWED_ENV_FILES = {".env.example"}  # placeholders only - still scanned like everything else
SECRET_PATTERNS = {
    "a private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "a GitHub token": r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    "a JSON web token": r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.",
    # real values are letters, digits and - _ . (a test's fake "TT_SECRET=x" isn't flagged)
    "a filled-in tastytrade setting": r"\bTT_(SECRET|REFRESH)\s*=\s*['\"]?(?!your-)[A-Za-z0-9_.\-]{6,}",
    "a filled-in ntfy topic": r"\bNTFY_TOPIC\s*=\s*['\"]?[A-Za-z0-9_.\-]{3,}",
    "a key or token in quotes": r"(?i)\b(api[_-]?key|secret|token|password)\b\s*[:=]\s*['\"][A-Za-z0-9/+_\-]{16,}['\"]",
    "a local folder path": r"/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+",
}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ALLOWED_EMAILS = re.compile(r"@(users\.noreply\.github\.com|anthropic\.com|example\.(com|org))$", re.I)


def sh(*cmd, cwd=ROOT, check=True, capture=False, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, capture_output=capture, **kw)


def out(*cmd, cwd=ROOT) -> str:
    return sh(*cmd, cwd=cwd, capture=True).stdout.strip()


# ------------------------------------------------------------------ the public copy

def build_snapshot(dest: Path) -> list[str]:
    """The public files, from the private repo's last commit, written under dest. Returns their paths."""
    archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, check=True,
                             capture_output=True).stdout
    files = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = member.name
            if name.startswith(OVERLAY):
                target = name[len(OVERLAY):]
            elif name in PRIVATE_ONLY:
                continue
            else:
                target = name
            if any(f == target for f in files):
                raise SystemExit(f"public/{target} and {target} would both be published - rename one")
            path = dest / target
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(tar.extractfile(member).read())
            files.append(target)
    return sorted(files)


def private_values() -> dict[str, str]:
    """Strings that must never appear in public: the .env values (read here, never printed) and your git email."""
    values = {}
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                value = value.strip().strip("\"'")
                if len(value) >= 6:
                    values[f"the value of {key.strip()} in .env"] = value
    email = out("git", "config", "user.email")
    if email:
        values["your git email address"] = email
    return values


def scan(dest: Path, files: list[str]) -> list[str]:
    problems = []
    secrets = private_values()
    for name in files:
        if NEVER.search(name) and name not in ALLOWED_ENV_FILES:
            problems.append(f"{name}: private file type or folder")
            continue
        data = (dest / name).read_bytes()
        if b"\0" in data[:4096]:
            continue  # binary (images): checked by eye when they're made - see tools/make_docs.py
        text = data.decode("utf-8", errors="replace")
        for what, value in secrets.items():
            if value in text:
                problems.append(f"{name}: contains {what}")
        for what, pattern in SECRET_PATTERNS.items():
            if re.search(pattern, text):
                problems.append(f"{name}: looks like it contains {what}")
        for email in set(EMAIL.findall(text)):
            if not ALLOWED_EMAILS.search(email):
                problems.append(f"{name}: contains an email address")
                break
    return problems


def sync_public(message: str, dry_run: bool = False) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp)
        files = build_snapshot(snap)
        problems = scan(snap, files)
        if problems:
            print("NOT published - the public copy failed the privacy scan:")
            for p in problems:
                print("  - " + p)
            raise SystemExit(1)
        print(f"Public copy: {len(files)} files, privacy scan passed.")
        if not BUILD.exists():
            sh("gh", "repo", "clone", PUBLIC_REPO, str(BUILD), capture=True)
        # start from what's on GitHub now (the public/ folder here is the source of truth: edits made
        # directly on GitHub are replaced by the next sync)
        sh("git", "fetch", "-q", "origin", cwd=BUILD)
        if sh("git", "rev-parse", "-q", "--verify", "origin/main", cwd=BUILD, check=False,
              capture=True).returncode == 0:
            sh("git", "checkout", "-q", "-B", "main", "origin/main", cwd=BUILD)
            sh("git", "reset", "-q", "--hard", "origin/main", cwd=BUILD)
        else:
            sh("git", "checkout", "-q", "--orphan", "main", cwd=BUILD, check=False, capture=True)
        for item in BUILD.iterdir():  # replace everything but the clone's git folder
            if item.name != ".git":
                shutil.rmtree(item) if item.is_dir() else item.unlink()
        for name in files:
            (BUILD / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snap / name, BUILD / name)
    sh("git", "add", "-A", cwd=BUILD)
    changes = out("git", "status", "--short", cwd=BUILD)
    if not changes:
        print("Public repo already up to date.")
        return
    print(changes)
    if dry_run:
        sh("git", "reset", "-q", cwd=BUILD)
        print("Dry run: nothing pushed.")
        return
    name = out("git", "config", "user.name") or "DeanTerrizzi"
    sh("git", "-c", f"user.name={name}", "-c", f"user.email={NOREPLY}", "commit", "-q", "-m", message, cwd=BUILD)
    sh("git", "push", "-q", "-u", "origin", "HEAD:main", cwd=BUILD)
    print(f"Pushed the public copy: https://github.com/{PUBLIC_REPO}")


# ------------------------------------------------------------------ the private repo

def run_tests() -> None:
    print("Running the tests...")
    result = sh(sys.executable, "-m", "unittest", "discover", "tests", check=False, capture=True)
    tail = (result.stderr or "").strip().splitlines()[-3:]
    if result.returncode != 0:
        print("\n".join((result.stderr or "").strip().splitlines()[-30:]))
        raise SystemExit("Tests failed - nothing was pushed. Fix them first.")
    print("  " + " | ".join(line for line in tail if line))


def push_private(message: str | None) -> None:
    sh("git", "add", "-A")
    if sh("git", "diff", "--cached", "--quiet", check=False).returncode != 0:
        if not message:
            raise SystemExit('There are changes to commit: say what changed, e.g.  tools/publish.py "Fix X"')
        sh("git", "commit", "-q", "-m", message)
        print(f"Committed: {message.splitlines()[0]}")
    sh("git", "push", "-q")
    print("Pushed the private repo.")


def main(argv: list[str]) -> None:
    os.chdir(ROOT)
    flags = {a for a in argv if a.startswith("--")}
    words = [a for a in argv if not a.startswith("--")]
    message = words[0] if words else None
    if flags - {"--dry-run", "--public-only"}:
        raise SystemExit(__doc__)
    if "--dry-run" in flags:
        sync_public("dry run", dry_run=True)
        return
    if "--public-only" not in flags:
        run_tests()
        push_private(message)
    sync_public(out("git", "log", "-1", "--format=%B"))


if __name__ == "__main__":
    main(sys.argv[1:])
