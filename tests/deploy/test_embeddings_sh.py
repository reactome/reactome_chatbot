"""deploy/release/embeddings.sh, the release step's host side (spec 016, T009).

Run for real, with a stub `docker` first on PATH that records each call and
plays the image's part: `absent` answers as the test says, and `make` leaves a
finished bundle in the mounted folder. Nothing is pulled, built or uploaded.
"""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash") or "bash"
GIT = shutil.which("git") or "git"
SCRIPT = ROOT / "deploy/release/embeddings.sh"
BUNDLE = "openai/text-embedding-3-large/reactome/Release99"
SECRETS = {
    "NEO4J_USERNAME": "reader-name-for-test",
    "NEO4J_PASSWORD": "neo4j-password-for-test",
    "OPENAI_API_KEY": "openai-key-for-test",
}

STUB = r"""#!/usr/bin/env bash
# A stand-in for docker: one line per call, then the image's part.
printf '%s\n' "$*" >> "$STUB_LOG"
[ "$1" = pull ] && exit "${STUB_PULL:-0}"
[ "$1" = run ] || exit 0
mount=""
for arg in "$@"; do
    case $arg in *:/app/embeddings) mount=${arg%:/app/embeddings} ;; esac
done
case " $* " in
*" absent "*) exit "${STUB_ABSENT:-0}" ;;
*" make "*)
    mkdir -p "$mount/$STUB_BUNDLE"
    echo '{}' > "$mount/$STUB_BUNDLE/manifest.json"
    rm -f "$mount/$STUB_BUNDLE/.incomplete"
    ;;
esac
exit "${STUB_RUN:-0}"
"""


class Run:
    def __init__(self, tmp_path: Path) -> None:
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        docker = self.bin / "docker"
        docker.write_text(STUB)
        docker.chmod(docker.stat().st_mode | stat.S_IEXEC)
        self.log = tmp_path / "docker.log"
        self.work = tmp_path / "work"

    def __call__(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        environment = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(self.bin.parent),
            "STUB_LOG": str(self.log),
            "STUB_BUNDLE": BUNDLE,
            "WORK": str(self.work),
            "IMAGE": "chatbot:test",
            "MIN_FREE_GB": "0",
            **env,
        }
        return subprocess.run(  # noqa: S603 - the script under test, no shell
            [BASH, str(SCRIPT), *args],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def runs(self, word: str) -> list[str]:
        return [c for c in self.calls() if c.startswith("run ") and f" {word} " in c]


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path)


def test_usage_is_refused(run: Run) -> None:
    assert run("preflight").returncode == 64
    assert run("deploy", "99").returncode == 64
    assert run("build", "99; rm -rf x").returncode == 64
    assert run.calls() == []


def test_the_image_is_this_commits(run: Run) -> None:
    commit = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [GIT, "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    result = run("check", "99", IMAGE="")
    assert result.returncode == 0, result.stderr
    image = f"public.ecr.aws/reactome/reactome-chatbot:{commit[:7]}"
    assert f" {image} " in run.calls()[0]


def test_preflight_pulls_checks_disk_then_asks_s3(run: Run) -> None:
    result = run("preflight", "99")
    assert result.returncode == 0, result.stderr
    assert run.calls()[0] == "pull --quiet chatbot:test"
    (absent,) = run.runs("absent")
    assert absent.endswith(f"release_bundle absent {BUNDLE}")
    assert "--net=host" in absent
    assert stat.S_IMODE(run.work.stat().st_mode) == 0o777


def test_preflight_stops_without_the_image(run: Run) -> None:
    result = run("preflight", "99", STUB_PULL="1")
    assert result.returncode != 0
    assert "No image chatbot:test" in result.stderr
    assert run.runs("absent") == []


def test_preflight_stops_on_too_little_disk(run: Run) -> None:
    result = run("preflight", "99", MIN_FREE_GB="999999")
    assert result.returncode != 0
    assert "the build needs 999999 GB" in result.stderr
    assert run.runs("absent") == []


@pytest.mark.parametrize("answer", ["1", "2"])
def test_preflight_stops_when_published_or_unknown(run: Run, answer: str) -> None:
    assert run("preflight", "99", STUB_ABSENT=answer).returncode == int(answer)


def test_build_passes_secrets_by_name_only(run: Run) -> None:
    result = run("build", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    (make,) = run.runs("make")
    assert make.endswith(f"./bin/embeddings_manager make {BUNDLE}")
    for name, value in SECRETS.items():
        assert f"-e {name} " in make
        assert value not in "\n".join(run.calls())
    assert "-e NEO4J_URI " in make


def test_build_refuses_without_its_secrets(run: Run) -> None:
    secrets = dict(SECRETS, OPENAI_API_KEY="")
    result = run("build", "99", **secrets)
    assert result.returncode != 0
    assert "OPENAI_API_KEY is not set" in result.stderr
    assert run.runs("make") == []


def test_build_reuses_a_finished_bundle(run: Run) -> None:
    bundle = run.work / BUNDLE
    bundle.mkdir(parents=True)
    (bundle / "manifest.json").write_text("{}")
    result = run("build", "99")  # no secrets: they are not needed
    assert result.returncode == 0, result.stderr
    assert "reused, not rebuilt" in result.stdout
    assert run.runs("make") == []


def test_build_rebuilds_an_unfinished_bundle(run: Run) -> None:
    bundle = run.work / BUNDLE
    bundle.mkdir(parents=True)
    (bundle / "manifest.json").write_text("{}")
    (bundle / ".incomplete").touch()
    result = run("build", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    assert len(run.runs("make")) == 1


def test_build_keeps_one_release_only(run: Run) -> None:
    older = run.work / BUNDLE.replace("Release99", "Release98")
    (older / "pathways").mkdir(parents=True)
    zipped = run.work / BUNDLE.replace("Release99", "Release98.zip")
    zipped.write_bytes(b"zip")
    current = run.work / BUNDLE / "csv_files"
    current.mkdir(parents=True)
    (current / "pathways.csv").write_text("kept")
    result = run("build", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    assert not older.exists()
    assert not zipped.exists()
    assert (current / "pathways.csv").read_text() == "kept"


def test_a_failed_make_fails_the_build(run: Run) -> None:
    assert run("build", "99", STUB_RUN="3", **SECRETS).returncode == 3


@pytest.mark.parametrize("action", ["check", "publish"])
def test_check_and_publish_report_to_the_run_folder(run: Run, action: str) -> None:
    result = run(action, "99")
    assert result.returncode == 0, result.stderr
    (call,) = run.runs(action)
    assert call.endswith(
        f"release_bundle {action} {BUNDLE} "
        "--report /app/embeddings/check-Release99.json"
    )
    assert f"-v {run.work}:/app/embeddings " in call


@pytest.mark.parametrize("action", ["check", "publish"])
def test_a_failed_check_or_publish_fails_the_stage(run: Run, action: str) -> None:
    assert run(action, "99", STUB_RUN="1").returncode == 1


ACCEPTANCE = {
    "ACCEPT_DROP": "reactions",
    "ACCEPT_DROP_REASON": "a reason with spaces; and $(punctuation)",
    "STARTED_BY": "Started by user release-runner",
}


@pytest.mark.parametrize("action", ["preflight", "check", "publish"])
def test_an_accepted_drop_reaches_the_module_by_name(run: Run, action: str) -> None:
    """Every call of the module, `absent` too, so the preflight can refuse one."""
    result = run(action, "99", **ACCEPTANCE)
    assert result.returncode == 0, result.stderr
    (call,) = run.runs("absent" if action == "preflight" else action)
    for name in ("ACCEPT_DROP", "ACCEPT_DROP_REASON", "STARTED_BY", "BUILD_USER_ID"):
        assert f"-e {name} " in call
    calls = "\n".join(run.calls())
    for value in ACCEPTANCE.values():
        assert value not in calls, "free text is passed by name, not as arguments"
