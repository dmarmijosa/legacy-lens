"""Fetch a repository to analyse: a shallow ``git clone`` of a public HTTPS URL."""

import os
import re
import subprocess
from pathlib import Path

_ALLOWED_URL = re.compile(r"^https://[\w.-]+/[\w.-]+/[\w.-]+(\.git)?/?$")


class RepoFetchError(RuntimeError):
    pass


def validate_repo_url(url: str) -> str:
    if not _ALLOWED_URL.match(url):
        raise RepoFetchError("Only public HTTPS repository URLs are supported (https://host/owner/repo)")
    return url


def clone(url: str, dest: Path, *, timeout_s: int = 120) -> Path:
    """Shallow-clone ``url`` into ``dest``. ``--`` stops the URL being read as an option."""
    validate_repo_url(url)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", "--", url, str(dest)],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except subprocess.CalledProcessError as exc:
        raise RepoFetchError(f"git clone failed: {exc.stderr.strip()}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RepoFetchError("git clone timed out") from exc
    return dest
