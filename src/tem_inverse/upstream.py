"""Pinned checkouts of the organizer kit and TEM-view, and SHA-256 checks of what they provide."""

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

RECORDED_NODE = "24.15.0"


class UpstreamError(RuntimeError):
    """A problem with git, Node.js, the network or a hash that the user can act on."""


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(root, expected, label):
    """Raise UpstreamError naming every file of 'expected' (name -> SHA-256) that is missing or differs."""
    missing, differing = [], []
    for name, digest in expected.items():
        path = Path(root) / name
        if not path.is_file():
            missing.append(name)
        elif sha256_file(path) != digest:
            differing.append(name)
    if missing or differing:
        parts = [f"{len(missing)} missing: {', '.join(missing[:5])}"] if missing else []
        parts += [f"{len(differing)} differs: {', '.join(differing[:5])}"] if differing else []
        raise UpstreamError(f"{label} in {root} does not match the recorded hashes ({'; '.join(parts)})")


def _capture(*cmd):
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as error:
        raise UpstreamError(f"{cmd[0]} was not found on PATH") from error
    except subprocess.CalledProcessError as error:
        raise UpstreamError(f"{' '.join(cmd[:3])} failed: {error.stderr.strip()[-400:]}") from error
    return done.stdout


def require_git():
    if shutil.which("git") is None:
        raise UpstreamError(
            "git was not found on PATH: install git, or pass an existing copy with the path option"
        )


def node_version():
    """Version of the node on PATH as a tuple of integers."""
    text = _capture("node", "--version").strip()
    match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", text)
    if match is None:
        raise UpstreamError(f"cannot read the Node.js version from {text!r}")
    return tuple(int(part) for part in match.groups())


def require_node(minimum):
    version = node_version()
    if version[0] < minimum:
        raise UpstreamError(f"Node.js {minimum} or newer is needed, found {'.'.join(map(str, version))}")
    return version


def head_commit(repo):
    return _capture("git", "-C", str(repo), "rev-parse", "HEAD").strip()


def checkout(url, commit, dest, sparse=None):
    """Shallow checkout of one commit into 'dest'. An existing checkout of that commit is left as it is.

    With 'sparse' (gitignore-style patterns) only those paths are written and blobs are fetched on demand.
    """
    require_git()
    dest = Path(dest)
    if (dest / ".git").exists():
        head = head_commit(dest)
        if head != commit:
            raise UpstreamError(
                f"{dest} is at {head[:12]}, expected {commit[:12]}: remove it or use another folder"
            )
        if _capture("git", "-C", str(dest), "status", "--porcelain", "--untracked-files=no").strip():
            raise UpstreamError(f"{dest} has modified files: remove it or use another folder")
        return dest
    if dest.exists() and any(dest.iterdir()):
        raise UpstreamError(f"{dest} exists and is not empty: remove it or use another folder")
    created = not dest.exists()
    dest.mkdir(parents=True, exist_ok=True)
    try:
        _fetch(url, commit, dest, sparse)
    except UpstreamError:
        shutil.rmtree(dest if created else dest / ".git", ignore_errors=True)
        raise
    return dest


def _fetch(url, commit, dest, sparse):
    git = ["git", "-C", str(dest)]
    _capture(*git, "init", "-q")
    _capture(*git, "config", "core.autocrlf", "false")  # keeps the hashed bytes on Windows
    _capture(*git, "remote", "add", "origin", url)
    fetch = [*git, "fetch", "-q", "--depth", "1"]
    if sparse:
        _capture(*git, "sparse-checkout", "set", "--no-cone", *sparse)
        fetch.append("--filter=blob:none")
    try:
        _capture(*fetch, "origin", commit)
    except UpstreamError as error:
        raise UpstreamError(
            f"fetch of {commit[:12]} from {url} failed, check the network: {error}"
        ) from error
    _capture(*git, "checkout", "-q", "FETCH_HEAD")


def replace_dir(src, dst):
    """Move the folder 'src' to 'dst'. An existing 'dst' is removed only if 'src' has all its entries."""
    dst = Path(dst)
    if dst.exists():
        generated = {p.name for p in Path(src).iterdir()}
        foreign = {
            p.name for p in dst.iterdir() if p.name not in generated or p.is_symlink() or not p.is_file()
        }
        if foreign:
            raise UpstreamError(f"{dst} holds other files ({', '.join(sorted(foreign)[:5])}): not replaced")
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Path(src).rename(dst)
