"""Hash checks, pinned checkouts and the prepare scripts, all offline."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from tem_inverse import upstream
from tem_inverse.upstream import UpstreamError

ROOT = Path(__file__).resolve().parents[1]
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]


def _run(*cmd, cwd):
    subprocess.run(cmd, cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def source_repo(tmp_path):
    """A local repository with a js folder, a docs folder and one commit; returns (url, commit)."""
    repo = tmp_path / "source"
    (repo / "js").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "js" / "sim.js").write_text("export const a = 1\n")
    (repo / "docs" / "big.txt").write_text("not needed\n")
    (repo / "LICENSE").write_text("licence\n")
    _run("git", "init", "-q", cwd=repo)
    _run("git", "config", "uploadpack.allowFilter", "true", cwd=repo)
    _run(*GIT, "add", ".", cwd=repo)
    _run(*GIT, "commit", "-q", "-m", "one", cwd=repo)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    (repo / "later.txt").write_text("a later commit\n")
    _run(*GIT, "add", ".", cwd=repo)
    _run(*GIT, "commit", "-q", "-m", "two", cwd=repo)
    return repo.as_uri(), commit


def test_sha256_file(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    assert upstream.sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_verify_accepts_matching_files(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"abc")
    upstream.verify(tmp_path, {"a.txt": hashlib.sha256(b"abc").hexdigest()}, "demo")


def test_verify_names_missing_and_changed_files(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"abc")
    expected = {"a.txt": "0" * 64, "b.txt": "1" * 64}
    with pytest.raises(UpstreamError) as err:
        upstream.verify(tmp_path, expected, "demo")
    message = str(err.value)
    assert "demo" in message and "a.txt" in message and "b.txt" in message
    assert "differs" in message and "missing" in message


def test_checkout_fetches_the_pinned_commit(source_repo, tmp_path):
    url, commit = source_repo
    dest = tmp_path / "ext" / "src"
    upstream.checkout(url, commit, dest)
    assert upstream.head_commit(dest) == commit
    assert (dest / "js" / "sim.js").is_file() and not (dest / "later.txt").exists()


def test_checkout_is_idempotent_and_keeps_local_files(source_repo, tmp_path):
    url, commit = source_repo
    dest = tmp_path / "src"
    upstream.checkout(url, commit, dest)
    (dest / "mine.txt").write_text("kept")
    upstream.checkout("file:///does/not/exist", commit, dest)
    assert (dest / "mine.txt").read_text() == "kept"


def test_checkout_refuses_a_different_commit_or_a_foreign_folder(source_repo, tmp_path):
    url, commit = source_repo
    dest = tmp_path / "src"
    upstream.checkout(url, commit, dest)
    with pytest.raises(UpstreamError, match="expected"):
        upstream.checkout(url, "f" * 40, dest)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "file.txt").write_text("x")
    with pytest.raises(UpstreamError, match="not empty"):
        upstream.checkout(url, commit, foreign)


def test_checkout_sparse_leaves_other_folders_out(source_repo, tmp_path):
    url, commit = source_repo
    dest = tmp_path / "sparse"
    upstream.checkout(url, commit, dest, sparse=["/js/", "/LICENSE"])
    assert (dest / "js" / "sim.js").is_file() and (dest / "LICENSE").is_file()
    assert not (dest / "docs").exists()


def test_failed_fetch_leaves_no_half_made_folder(tmp_path):
    dest = tmp_path / "src"
    with pytest.raises(UpstreamError, match="network|fetch"):
        upstream.checkout((tmp_path / "missing").as_uri(), "a" * 40, dest)
    assert not dest.exists()


def test_missing_git_is_reported(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(UpstreamError, match="git"):
        upstream.require_git()


@pytest.mark.parametrize(("text", "major"), [("v24.15.0\n", 24), ("v18.19.1", 18)])
def test_node_version_is_parsed(monkeypatch, text, major):
    monkeypatch.setattr(upstream, "_capture", lambda *cmd: text)
    assert upstream.node_version()[0] == major


def test_old_node_is_rejected(monkeypatch):
    monkeypatch.setattr(upstream, "_capture", lambda *cmd: "v18.19.1")
    with pytest.raises(UpstreamError, match="20"):
        upstream.require_node(20)


def test_replace_dir_swaps_the_content(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    (old / "a").write_text("1")
    new.mkdir()
    (new / "a").write_text("2")
    (new / "b").write_text("3")
    upstream.replace_dir(new, old)
    assert (old / "a").read_text() == "2" and (old / "b").exists() and not new.exists()


def test_prepare_data_rejects_a_kit_whose_hashes_differ(tmp_path):
    (tmp_path / "cases.csv").write_text("case\n")
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "prepare_data.py"), "--kit", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0 and "cases.csv" in done.stderr and "--data" not in done.stdout


def test_prepare_assets_needs_a_temview_checkout(tmp_path):
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "prepare_assets.py"), "--temview", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0 and "js" in done.stderr
