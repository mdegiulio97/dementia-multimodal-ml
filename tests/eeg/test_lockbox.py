import subprocess

import pytest

from dementia_ml.eeg import lockbox


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def fake_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(
        repo,
        "-c",
        "user.email=t@t",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "x",
    )
    return repo


def test_lockbox_requires_tag(tmp_path, fake_repo):
    with pytest.raises(RuntimeError, match="eeg-leakage-plan-v2"):
        lockbox.open("caueeg_test", repo=fake_repo, log=tmp_path / "lock.log")


def test_lockbox_single_use(tmp_path, fake_repo):
    _git(fake_repo, "tag", "eeg-leakage-plan-v2")
    log = tmp_path / "lock.log"
    lockbox.open("caueeg_test", repo=fake_repo, log=log)
    assert "caueeg_test" in log.read_text()
    with pytest.raises(RuntimeError, match="already opened"):
        lockbox.open("caueeg_test", repo=fake_repo, log=log)
    lockbox.open("ds004504_external", repo=fake_repo, log=log)


def test_lockbox_ignores_v1_tag(tmp_path, fake_repo):
    _git(fake_repo, "tag", "eeg-leakage-plan-v1")
    with pytest.raises(RuntimeError, match="eeg-leakage-plan-v2"):
        lockbox.open("caueeg_test", repo=fake_repo, log=tmp_path / "lock.log")
