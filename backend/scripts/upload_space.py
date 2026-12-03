"""Upload this repository to a Hugging Face Space over the HTTP API.

An alternative to `git push` for when git credential helpers get in the way.
It authenticates with a token directly, so Windows Credential Manager, cached
GitHub logins and the git-credential-manager browser flow are all out of the
picture.

The token is read from the HF_TOKEN environment variable, or prompted for
without echo. It is never written to disk, never printed, and never stored in
.git/config - which is the thing to avoid about putting a token in a remote
URL.

Usage:
    python -m scripts.upload_space maryam1017/document-intelligence

    # or, to avoid the prompt
    $env:HF_TOKEN = "hf_..."        # PowerShell
    python -m scripts.upload_space maryam1017/document-intelligence
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Everything the Space does NOT need. node_modules and .venv are the ones that
# matter: together they are several gigabytes and would take hours to upload.
IGNORE = [
    ".git/**",
    "**/node_modules/**",
    "**/.venv/**",
    "**/venv/**",
    "**/__pycache__/**",
    "**/*.pyc",
    "**/.pytest_cache/**",
    "**/.ruff_cache/**",
    "**/.mypy_cache/**",
    "data/**",
    "**/*.db",
    "**/*.db-wal",
    "**/*.db-shm",
    ".env",
    ".env.*",
    "**/*.key",
    "**/*.pem",
    # Generated at runtime by scripts/seed_demo.py.
    "evaluation/datasets/sample_documents/**",
    # Build inputs the Space has no use for; it serves frontend/dist.
    "frontend/.vite/**",
]

REQUIRED = [
    "app.py",
    "requirements.txt",
    "packages.txt",
    "README.md",
    "frontend/dist/index.html",
    "backend/app/main.py",
    "backend/scripts/seed_demo.py",
    "evaluation/datasets/questions.json",
]


def preflight() -> bool:
    missing = [p for p in REQUIRED if not (ROOT / p).is_file()]
    if missing:
        print("Missing files the Space needs:", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
        if "frontend/dist/index.html" in missing:
            print("\nRun `npm run build` in frontend/ first.", file=sys.stderr)
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id", help='Space id, e.g. "maryam1017/document-intelligence"')
    parser.add_argument("--message", default="Upload Space files")
    args = parser.parse_args()

    if not preflight():
        return 1

    token = os.environ.get("HF_TOKEN") or getpass.getpass(
        "Hugging Face write token (input hidden, starts with hf_): "
    )
    token = token.strip()
    if not token.startswith("hf_"):
        print("That does not look like an HF token. Create one with the 'Write' "
              "role at https://huggingface.co/settings/tokens", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    api = HfApi(token=token)

    try:
        who = api.whoami()
        print(f"Signed in as {who.get('name')}")
    except HfHubHTTPError as exc:
        print(f"Token rejected: {exc}", file=sys.stderr)
        return 1

    print(f"Uploading {ROOT} -> {args.repo_id} (this takes a minute)…")
    try:
        api.upload_folder(
            folder_path=str(ROOT),
            repo_id=args.repo_id,
            repo_type="space",
            commit_message=args.message,
            ignore_patterns=IGNORE,
        )
    except HfHubHTTPError as exc:
        print(f"\nUpload failed: {exc}", file=sys.stderr)
        print("If this says the repo was not found, check the Space id and that "
              "the token has write access.", file=sys.stderr)
        return 1

    print(f"\nDone. Watch the build at https://huggingface.co/spaces/{args.repo_id}")
    print("It moves to Building, then Running in 10-20 minutes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
