"""deploy/release/embeddings.sh, the release step's host side (spec 016, T009, T026).

Run for real, with a stub `docker` first on PATH that records each call and
plays the images' parts: `absent` answers as the test says, per bundle; the
git image answers `ls-remote` with a fixed commit and "fetches" a guide into
the mounted folder; and `make` leaves a finished bundle there. Nothing is
pulled, fetched, built or uploaded.
"""

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash") or "bash"
GIT = shutil.which("git") or "git"
SCRIPT = ROOT / "deploy/release/embeddings.sh"
MODEL = "openai/text-embedding-3-large"
BUNDLE = f"{MODEL}/reactome/Release99"
GUIDE_BUNDLE = f"{MODEL}/userguide/Release99"
MAIN = "1111111111111111111111111111111111111111"
CHOSEN = "2222222222222222222222222222222222222222"
SECRETS = {
    "NEO4J_USERNAME": "reader-name-for-test",
    "NEO4J_PASSWORD": "neo4j-password-for-test",
    "OPENAI_API_KEY": "openai-key-for-test",
}

STUB = r"""#!/usr/bin/env bash
# A stand-in for docker: one line per call (a script's lines joined), then the
# image's part.
all="$*"
printf '%s\n' "${all//$'\n'/ }" >> "$STUB_LOG"
[ "$1" = pull ] && exit "${STUB_PULL:-0}"
# The server's chatbot, for install: containers c1 and c2 mount one folder and
# run one image unless the test says otherwise; db, its database, mounts none.
case $1 in
ps)
    printf '%s\n' ${STUB_PS-c1 c2 db}
    exit 0
    ;;
inspect)
    for arg in "$@"; do id=$arg; done
    case " $* " in
    *Mounts*)
        case $id in
        db) ;;
        c2) echo "${STUB_DIR2:-$STUB_DIR}" ;;
        *) echo "$STUB_DIR" ;;
        esac
        ;;
    *"{{.Image}}"*)
        if [ "$id" = c2 ]; then echo "${STUB_IMAGE2:-chatbot:running}"; else echo chatbot:running; fi
        ;;
    esac
    exit 0
    ;;
exec)
    [ -n "${STUB_EXEC_SLEEP-}" ] && sleep "$STUB_EXEC_SLEEP"
    exit "${STUB_STATUS:-0}"
    ;;
restart | stop | start) exit 0 ;;
esac
[ "$1" = run ] || exit 0
# The chatbot's image: its script really runs, in sh, with the image's folders
# at the test's and the fake embeddings_manager of $STUB_APP.
if [ "${all/ chatbot:running -c /}" != "$all" ]; then
    chat="" at="" release_run=""
    for arg in "$@"; do
        case $arg in
        *:/chat) chat=${arg%:/chat} ;;
        *:/app/embeddings) at=${arg%:/app/embeddings} ;;
        *:/release-run:ro) release_run=${arg%:/release-run:ro} ;;
        esac
    done
    while [ "$1" != -c ]; do shift; done
    # /chat first: the test's folder is itself named chat.
    script=${2//\/chat/"$chat"}
    script=${script//\/app\/embeddings/"$at"}
    script=${script//\/release-run/"$release_run"}
    shift 3
    export FAKE_EMB=$at
    cd "$STUB_APP" && exec sh -c "$script" sh "$@"
fi
mount=""
for arg in "$@"; do
    case $arg in
    *:/app/embeddings) mount=${arg%:/app/embeddings} ;;
    *:/work) mount=${arg%:/work} ;;
    esac
done
case " $* " in
*" ls-remote "*)
    [ -n "${STUB_MAIN-x}" ] && printf '%s\trefs/heads/main\n' "${STUB_MAIN-$MAIN}"
    exit "${STUB_GIT:-0}"
    ;;
*" sparse-checkout "*)
    [ "${STUB_GIT:-0}" = 0 ] || exit "$STUB_GIT"
    mkdir -p "$mount/guide/userguide"
    echo '---' > "$mount/guide/userguide.mdx"
    exit 0
    ;;
*" absent "*"/reactome/"*) exit "${STUB_ABSENT_REACTOME:-${STUB_ABSENT:-0}}" ;;
*" absent "*"/userguide/"*) exit "${STUB_ABSENT_USERGUIDE:-${STUB_ABSENT:-0}}" ;;
*" fetch-previous "*)
    [ -n "${STUB_FETCH_FAIL-}" ] && exit 1
    for arg in "$@"; do bundle=$arg; done
    [ -n "${STUB_NO_PREVIOUS-}" ] && case $bundle in */"$STUB_NO_PREVIOUS"/*) exit 0 ;; esac
    mkdir -p "$mount/previous/${bundle%Release*}Release98"
    exit 0
    ;;
*"retrieval_baseline capture "*|*"retrieval_baseline compare "*)
    out="" dir="" json="" summary="" previous=""
    for arg in "$@"; do
        case $previous in
        --out) out=$arg ;;
        --embeddings-dir) dir=$arg ;;
        --json) json=$arg ;;
        --summary) summary=$arg ;;
        esac
        previous=$arg
    done
    case "$dir" in */previous/*) [ -n "${STUB_CAPTURE_FAIL-}" ] && exit 1 ;; esac
    [ -n "$out" ] && echo '{}' > "$mount/${out#/app/embeddings/}"
    [ -n "$json" ] && echo '{}' > "$mount/${json#/app/embeddings/}"
    [ -n "$summary" ] && echo "summary of $json" > "$mount/${summary#/app/embeddings/}"
    case " $* " in *"retrieval_baseline compare "*) exit "${STUB_COMPARE:-0}" ;; esac
    exit 0
    ;;
*" make "*)
    bundle=""
    previous=""
    for arg in "$@"; do
        [ "$previous" = make ] && bundle=$arg
        previous=$arg
    done
    mkdir -p "$mount/$bundle"
    commit=""
    case " $* " in *" --website-commit "*) commit=${*##* --website-commit } ;; esac
    echo "{\"commit\": \"${commit%% *}\"}" > "$mount/$bundle/manifest.json"
    rm -f "$mount/$bundle/.incomplete"
    ;;
esac
exit "${STUB_RUN:-0}"
"""


#: embeddings_manager as the install uses it: `current` one id per line (the
#: real file joins them with ":"; only which bundle each kind names matters
#: here), `pull` copies the "published" manifest unless told to fail.
FAKE_MANAGER = r"""#!/bin/sh
set -e
current=$FAKE_EMB/current
use() {
    kind=$(echo "$1" | cut -d/ -f3)
    { grep -v "^[^/]*/[^/]*/$kind/" "$current" || true; echo "$1"; } > "$current.new"
    mv "$current.new" "$current"
}
case $1 in
which) cat "$current" ;;
use)
    case " ${FAKE_FAIL_USE-} " in *" $2 "*) echo "use failed" >&2; exit 1 ;; esac
    use "$2"
    ;;
pull)
    case " ${FAKE_FAIL_INSTALL-} " in *" $2 "*) echo "download failed" >&2; exit 1 ;; esac
    mkdir -p "$FAKE_EMB/$2"
    cp "$FAKE_PUBLISHED/$2/manifest.json" "$FAKE_EMB/$2/manifest.json"
    echo installed > "$FAKE_EMB/$2/store"
    ;;
esac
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
        # The server chatbot's embeddings folder, for install.
        self.chat = tmp_path / "chat"
        self.chat.mkdir()
        # The chatbot image's app folder, with a fake embeddings_manager, and
        # what is "published": a manifest per bundle id.
        self.app = tmp_path / "app"
        (self.app / "bin").mkdir(parents=True)
        manager = self.app / "bin" / "embeddings_manager"
        manager.write_text(FAKE_MANAGER)
        manager.chmod(manager.stat().st_mode | stat.S_IEXEC)
        self.published = tmp_path / "published"

    def environment(self, env: dict[str, str]) -> dict[str, str]:
        return {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(self.bin.parent),
            "STUB_LOG": str(self.log),
            "MAIN": MAIN,
            "WORK": str(self.work),
            "IMAGE": "chatbot:test",
            "GIT_IMAGE": "git:test",
            "MIN_FREE_GB": "0",
            "MIN_INSTALL_FREE_GB": "0",
            "STUB_DIR": str(self.chat),
            "STUB_APP": str(self.app),
            "FAKE_PUBLISHED": str(self.published),
            **env,
        }

    def __call__(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603 - the script under test, no shell
            [BASH, str(SCRIPT), *args],
            env=self.environment(env),
            capture_output=True,
            text=True,
            check=False,
        )

    def start(self, *args: str, **env: str) -> subprocess.Popen[str]:
        """The script started, not waited for."""
        return subprocess.Popen(  # noqa: S603 - the script under test, no shell
            [BASH, str(SCRIPT), *args],
            env=self.environment(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def runs(self, word: str) -> list[str]:
        return [c for c in self.calls() if c.startswith("run ") and f" {word} " in c]

    def state(self, name: str) -> str:
        return (self.work / "state" / name).read_text()

    def planned(self, *kinds: str, commit: str = MAIN) -> None:
        """What a preflight would have left: the bundles to build, the commit."""
        state = self.work / "state"
        state.mkdir(parents=True, exist_ok=True)
        (state / "build").write_text("".join(f"{kind}\n" for kind in kinds))
        (state / "website-commit").write_text(commit + "\n")


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path)


def finished(run: Run, bundle: str, commit: str = "") -> Path:
    directory = run.work / bundle
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(f'{{"commit": "{commit}"}}')
    return directory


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
    run.planned("reactome")
    result = run("check", "99", IMAGE="")
    assert result.returncode == 0, result.stderr
    image = f"public.ecr.aws/reactome/reactome-chatbot:{commit[:7]}"
    assert f" {image} " in run.calls()[0]


# --- preflight ---------------------------------------------------------------


def test_preflight_pulls_checks_disk_then_asks_s3_for_both(run: Run) -> None:
    result = run("preflight", "99")
    assert result.returncode == 0, result.stderr
    assert run.calls()[0] == "pull --quiet chatbot:test"
    reactome, userguide = run.runs("absent")
    assert reactome.endswith(f"release_bundle absent {BUNDLE}")
    assert userguide.endswith(f"release_bundle absent {GUIDE_BUNDLE}")
    assert "--net=host" in reactome
    assert stat.S_IMODE(run.work.stat().st_mode) == 0o777
    assert run.state("build") == "reactome\nuserguide\n"


def test_preflight_stops_without_the_image(run: Run) -> None:
    result = run("preflight", "99", STUB_PULL="1")
    assert result.returncode != 0
    assert "No image chatbot:test" in result.stderr
    assert run.runs("absent") == []


def test_preflight_stops_on_too_little_disk(run: Run) -> None:
    result = run("preflight", "99", MIN_FREE_GB="999999")
    assert result.returncode != 0
    assert "the build needs 999999 GB" in result.stderr
    assert "both bundles" in result.stderr
    assert run.runs("absent") == []


def test_the_disk_needed_counts_both_bundles_and_the_previous_ones() -> None:
    """FR-017: the default grew from the Reactome bundle's 12 GB."""
    text = SCRIPT.read_text()
    assert "MIN_FREE_GB=${MIN_FREE_GB:-18}" in text


@pytest.mark.parametrize("kind", ["REACTOME", "USERGUIDE"])
def test_preflight_stops_when_s3_will_not_say(run: Run, kind: str) -> None:
    assert run("preflight", "99", **{f"STUB_ABSENT_{kind}": "2"}).returncode == 2
    assert not (run.work / "state" / "build").exists()


def test_preflight_stops_when_both_are_published(run: Run) -> None:
    result = run("preflight", "99", STUB_ABSENT="1")
    assert result.returncode == 1
    assert "Both bundles of release 99 are published" in result.stderr
    assert "person's decision" in result.stderr


@pytest.mark.parametrize(
    ("published", "left"), [("REACTOME", "userguide\n"), ("USERGUIDE", "reactome\n")]
)
def test_a_published_bundle_is_left_and_the_other_built(
    run: Run, published: str, left: str
) -> None:
    result = run("preflight", "99", **{f"STUB_ABSENT_{published}": "1"})
    assert result.returncode == 0, result.stderr
    assert "published already: left as it is" in result.stdout
    assert run.state("build") == left


def test_preflight_resolves_the_websites_main_once(run: Run) -> None:
    result = run("preflight", "99")
    assert result.returncode == 0, result.stderr
    (ls_remote,) = run.runs("ls-remote")
    assert " git:test " in ls_remote
    assert "https://github.com/reactome/WebsiteAngular.git refs/heads/main" in (
        ls_remote
    )
    assert run.state("website-commit") == MAIN + "\n"
    assert MAIN in result.stdout


def test_preflight_takes_the_stated_commit(run: Run) -> None:
    result = run("preflight", "99", WEBSITE_COMMIT=CHOSEN)
    assert result.returncode == 0, result.stderr
    assert run.runs("ls-remote") == []
    assert run.state("website-commit") == CHOSEN + "\n"


@pytest.mark.parametrize("commit", ["main", CHOSEN[:12], "ABCDEF" * 6 + "ABCD"])
def test_preflight_refuses_a_commit_that_is_not_one(run: Run, commit: str) -> None:
    result = run("preflight", "99", WEBSITE_COMMIT=commit)
    assert result.returncode != 0
    assert "full 40-character commit" in result.stderr


def test_preflight_refuses_when_main_cannot_be_read(run: Run) -> None:
    result = run("preflight", "99", STUB_MAIN="", STUB_GIT="128")
    assert result.returncode != 0
    assert "Cannot read the main branch" in result.stderr


def test_no_commit_is_needed_when_the_guide_is_published(run: Run) -> None:
    result = run("preflight", "99", STUB_ABSENT_USERGUIDE="1")
    assert result.returncode == 0, result.stderr
    assert run.runs("ls-remote") == []


# --- build -------------------------------------------------------------------


def test_build_passes_secrets_by_name_only(run: Run) -> None:
    run.planned("reactome", "userguide")
    result = run("build", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    reactome, userguide = run.runs("make")
    assert reactome.endswith(f"./bin/embeddings_manager make {BUNDLE}")
    for name, value in SECRETS.items():
        assert f"-e {name} " in reactome
        assert value not in "\n".join(run.calls())
    assert "-e NEO4J_URI " in reactome
    assert "-e OPENAI_API_KEY " in userguide
    assert "NEO4J" not in userguide, "the guide needs no graph"


def test_build_fetches_the_guide_at_the_commit_in_the_git_image(run: Run) -> None:
    run.planned("userguide", commit=CHOSEN)
    result = run("build", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    (fetch,) = run.runs("sparse-checkout")
    assert " git:test " in fetch
    assert f"-v {run.work}:/work " in fetch
    assert fetch.endswith(
        "https://github.com/reactome/WebsiteAngular.git "
        f"{CHOSEN} projects/website-angular/content/documentation"
    )
    (make,) = run.runs("make")
    assert make.endswith(
        f"make {GUIDE_BUNDLE} --guide-dir /app/embeddings/guide "
        f"--website-commit {CHOSEN}"
    )
    calls = run.calls()
    assert calls.index(fetch) < calls.index(make)
    assert not (run.work / "guide").exists(), "the copy goes once embedded"


def test_a_failed_fetch_fails_the_build_before_make(run: Run) -> None:
    run.planned("userguide")
    assert run("build", "99", STUB_GIT="128", **SECRETS).returncode == 128
    assert run.runs("make") == []


def test_build_builds_only_what_preflight_found_unpublished(run: Run) -> None:
    run.planned("userguide")
    result = run("build", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    (make,) = run.runs("make")
    assert GUIDE_BUNDLE in make


def test_build_needs_the_preflight(run: Run) -> None:
    result = run("build", "99", **SECRETS)
    assert result.returncode != 0
    assert "run the preflight first" in result.stderr
    assert run.calls() == []


def test_build_refuses_without_its_secrets(run: Run) -> None:
    run.planned("reactome")
    secrets = dict(SECRETS, OPENAI_API_KEY="")
    result = run("build", "99", **secrets)
    assert result.returncode != 0
    assert "OPENAI_API_KEY is not set" in result.stderr
    assert run.runs("make") == []


def test_build_reuses_finished_bundles(run: Run) -> None:
    run.planned("reactome", "userguide")
    finished(run, BUNDLE)
    finished(run, GUIDE_BUNDLE, commit=MAIN)
    result = run("build", "99")  # no secrets: they are not needed
    assert result.returncode == 0, result.stderr
    assert "reused, not rebuilt" in result.stdout
    assert run.runs("make") == []
    assert run.runs("sparse-checkout") == []


def test_a_guide_built_at_another_commit_is_rebuilt(run: Run) -> None:
    run.planned("userguide", commit=CHOSEN)
    finished(run, GUIDE_BUNDLE, commit=MAIN)
    result = run("build", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    assert len(run.runs("make")) == 1


def test_build_rebuilds_an_unfinished_bundle(run: Run) -> None:
    run.planned("reactome")
    (finished(run, BUNDLE) / ".incomplete").touch()
    result = run("build", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    assert len(run.runs("make")) == 1


def test_build_keeps_one_release_only(run: Run) -> None:
    run.planned("reactome")
    older = run.work / BUNDLE.replace("Release99", "Release98")
    (older / "pathways").mkdir(parents=True)
    older_guide = run.work / GUIDE_BUNDLE.replace("Release99", "Release98")
    older_guide.mkdir(parents=True)
    zipped = run.work / BUNDLE.replace("Release99", "Release98.zip")
    zipped.write_bytes(b"zip")
    current = run.work / BUNDLE / "csv_files"
    current.mkdir(parents=True)
    (current / "pathways.csv").write_text("kept")
    guide = finished(run, GUIDE_BUNDLE)
    result = run("build", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    assert not older.exists()
    assert not older_guide.exists()
    assert not zipped.exists()
    assert (current / "pathways.csv").read_text() == "kept"
    assert guide.exists(), "this release's User Guide bundle is kept"


def test_a_failed_make_fails_the_build(run: Run) -> None:
    run.planned("reactome")
    assert run("build", "99", STUB_RUN="3", **SECRETS).returncode == 3


# --- check and publish -------------------------------------------------------


@pytest.mark.parametrize("action", ["check", "publish"])
def test_check_and_publish_report_each_bundle(run: Run, action: str) -> None:
    run.planned("reactome", "userguide")
    result = run(action, "99")
    assert result.returncode == 0, result.stderr
    reactome, userguide = run.runs(action)
    assert reactome.endswith(
        f"release_bundle {action} {BUNDLE} "
        "--report /app/embeddings/check-Release99.json"
    )
    assert userguide.endswith(
        f"release_bundle {action} {GUIDE_BUNDLE} "
        "--report /app/embeddings/check-userguide-Release99.json"
    )
    assert f"-v {run.work}:/app/embeddings " in reactome


@pytest.mark.parametrize("action", ["check", "publish"])
def test_only_what_was_built_is_checked_and_published(run: Run, action: str) -> None:
    run.planned("userguide")
    assert run(action, "99").returncode == 0
    (call,) = run.runs(action)
    assert GUIDE_BUNDLE in call


@pytest.mark.parametrize("action", ["check", "publish"])
def test_a_failure_fails_the_stage_after_both_are_tried(run: Run, action: str) -> None:
    run.planned("reactome", "userguide")
    assert run(action, "99", STUB_RUN="1").returncode == 1
    assert len(run.runs(action)) == 2


ACCEPTANCE = {
    "ACCEPT_DROP": "reactions",
    "ACCEPT_DROP_REASON": "a reason with spaces; and $(punctuation)",
    "STARTED_BY": "Started by user release-runner",
}


@pytest.mark.parametrize("action", ["preflight", "check", "publish"])
def test_an_accepted_drop_reaches_the_module_by_name(run: Run, action: str) -> None:
    """Every call of the module, `absent` too, so the preflight can refuse one."""
    run.planned("reactome")
    result = run(action, "99", **ACCEPTANCE)
    assert result.returncode == 0, result.stderr
    call = run.runs("absent" if action == "preflight" else action)[0]
    for name in ("ACCEPT_DROP", "ACCEPT_DROP_REASON", "STARTED_BY", "BUILD_USER_ID"):
        assert f"-e {name} " in call
    calls = "\n".join(run.calls())
    for value in ACCEPTANCE.values():
        assert value not in calls, "free text is passed by name, not as arguments"


# --- compare (T027) -----------------------------------------------------------


def compares(run: Run) -> list[str]:
    return [c for c in run.calls() if "retrieval_baseline" in c]


def test_compare_captures_both_and_compares_each_bundle(run: Run) -> None:
    run.planned("reactome", "userguide")
    result = run("compare", "99", **SECRETS)
    assert result.returncode == 0, result.stderr
    fetches = run.runs("fetch-previous")
    assert [f.rsplit(" ", 1)[1] for f in fetches] == [BUNDLE, GUIDE_BUNDLE]
    calls = compares(run)
    assert len(calls) == 6
    previous = f"/app/embeddings/previous/{MODEL}/reactome/Release98"
    assert f"capture --embeddings-dir {previous} " in calls[0]
    assert calls[0].endswith(
        "--out /app/embeddings/compare-reactome-Release99-previous.json"
    )
    assert f"capture --embeddings-dir /app/embeddings/{BUNDLE} " in calls[1]
    assert calls[2].endswith(
        "compare /app/embeddings/compare-reactome-Release99-previous.json "
        "/app/embeddings/compare-reactome-Release99-new.json "
        "--json /app/embeddings/compare-reactome-Release99.json "
        "--summary /app/embeddings/compare-reactome-Release99.txt "
        "--unstable-above 0.5"
    )
    for call in calls:
        assert "-e OPENAI_API_KEY " in call
        assert SECRETS["OPENAI_API_KEY"] not in call
    summary = (run.work / "compare-Release99.txt").read_text()
    assert "reactome:" in summary
    assert "userguide:" in summary
    assert not (run.work / "previous").exists(), "the previous bundles go"


def test_compare_notes_a_missing_previous_bundle_and_goes_on(run: Run) -> None:
    run.planned("reactome", "userguide")
    result = run("compare", "99", STUB_NO_PREVIOUS="userguide", **SECRETS)
    assert result.returncode == 0, result.stderr
    assert len(compares(run)) == 3, "the Reactome bundle is still compared"
    summary = (run.work / "compare-Release99.txt").read_text()
    assert "userguide: no Release98 bundle published to compare with." in summary


def test_large_changes_exit_3_after_every_bundle(run: Run) -> None:
    run.planned("reactome", "userguide")
    result = run("compare", "99", STUB_COMPARE="3", UNSTABLE_ABOVE="0.25", **SECRETS)
    assert result.returncode == 3
    assert len(compares(run)) == 6
    assert "--unstable-above 0.25" in compares(run)[2]
    assert "marked unstable, not failed" in result.stderr


@pytest.mark.parametrize("failure", ["STUB_FETCH_FAIL", "STUB_CAPTURE_FAIL"])
def test_a_previous_bundle_that_cannot_be_used_is_unstable(
    run: Run, failure: str
) -> None:
    run.planned("userguide")
    result = run("compare", "99", **{failure: "1"}, **SECRETS)
    assert result.returncode == 3
    assert "not compared" in (run.work / "compare-Release99.txt").read_text()


def test_a_failing_comparison_fails_the_stage(run: Run) -> None:
    run.planned("reactome")
    assert run("compare", "99", STUB_COMPARE="1", **SECRETS).returncode == 1


def test_compare_needs_the_key(run: Run) -> None:
    run.planned("reactome")
    result = run("compare", "99")
    assert result.returncode == 1
    assert "OPENAI_API_KEY is not set" in result.stderr
    assert run.calls() == []


def test_compare_only_what_was_built(run: Run) -> None:
    run.planned("userguide")
    assert run("compare", "99", **SECRETS).returncode == 0
    (fetch,) = run.runs("fetch-previous")
    assert fetch.endswith(GUIDE_BUNDLE)


# --- install (FR-018) ----------------------------------------------------------

OLD = f"{MODEL}/reactome/Release98"
OLD_GUIDE = f"{MODEL}/userguide/Release98"


def installs(run: Run) -> list[str]:
    return [c for c in run.calls() if c.startswith("run ") and " chatbot:running " in c]


def server(run: Run, *installed: tuple[str, str]) -> None:
    """The chatbot's folder serving release 98, with these bundles in it too
    (id, manifest); and both release 99 bundles published."""
    for bundle, manifest in ((OLD, "{}"), (OLD_GUIDE, "{}"), *installed):
        (run.chat / bundle).mkdir(parents=True)
        (run.chat / bundle / "manifest.json").write_text(manifest)
    (run.chat / "current").write_text(f"{OLD}\n{OLD_GUIDE}\n")
    for bundle in (BUNDLE, GUIDE_BUNDLE):
        (run.published / bundle).mkdir(parents=True)
        (run.published / bundle / "manifest.json").write_text(f'{{"id": "{bundle}"}}')


def built(run: Run, bundle: str, manifest: str, *, planned: bool = True) -> None:
    """This run's folder holding a finished bundle, and the preflight's plan
    naming its kind (unless `planned` is false: one an earlier run left)."""
    (run.work / bundle).mkdir(parents=True, exist_ok=True)
    (run.work / bundle / "manifest.json").write_text(manifest)
    if planned:
        state = run.work / "state"
        state.mkdir(exist_ok=True)
        with (state / "build").open("a") as plan:
            plan.write(bundle.split("/")[2] + "\n")


def lifecycle(run: Run) -> list[str]:
    """The chatbot's stops, starts and restarts, in order."""
    return [c for c in run.calls() if c.startswith(("stop ", "start ", "restart "))]


def current(run: Run) -> list[str]:
    return (run.chat / "current").read_text().split()


def test_install_puts_both_bundles_into_the_running_chatbot(run: Run) -> None:
    server(run)
    result = run("install", "99")
    assert result.returncode == 0, result.stderr
    assert sorted(current(run)) == [BUNDLE, GUIDE_BUNDLE]
    assert (run.chat / BUNDLE / "store").exists(), "fetched"
    assert not list(run.chat.rglob("*.before-install")), "nothing left behind"
    assert not list(run.chat.rglob(".installing"))
    (fetch,) = (c for c in installs(run) if "embeddings_manager pull" in c)
    # The chatbot's own image and folder, as root, with the host's network;
    # fetched into a staging folder while the chatbot runs.
    assert fetch.startswith("run --rm --net=host --user 0:0 -e BUILT_IDS ")
    assert f" -v {run.chat}:/chat " in fetch
    assert f" -v {run.chat}/.release-staging:/app/embeddings " in fetch
    assert f" -v {run.work}:/release-run:ro " in fetch
    assert fetch.endswith(f" {BUNDLE} {GUIDE_BUNDLE}")
    assert "chown" in fetch, "what root writes goes back to the folder's owner"
    assert not (run.chat / ".release-staging").exists()
    calls = run.calls()
    order = [c.split()[0] for c in calls if c.split()[0] in ("stop", "start", "exec")]
    assert order == ["stop", "start", "exec", "exec"], "fetched before the stop"
    assert lifecycle(run) == ["stop c1 c2", "start c1 c2"], "not the database"
    first_stop = calls.index("stop c1 c2")
    assert any("embeddings_manager pull" in c for c in calls[:first_stop])
    asked = [c for c in calls if c.startswith("exec ")]
    assert [c.split()[1] for c in asked] == ["c1", "c2"]
    assert all(c.endswith(" 99 300") for c in asked)
    assert run.runs("absent") == [], "nothing of the build's image or folder"


def test_a_bundle_already_here_is_used_not_fetched(run: Run) -> None:
    server(run, (BUNDLE, '{"id": "here"}'))
    assert run("install", "99").returncode == 0
    assert BUNDLE in current(run)
    assert not (run.chat / BUNDLE / "store").exists(), "not fetched"
    assert (run.chat / BUNDLE / "manifest.json").read_text() == '{"id": "here"}'


def test_the_same_bundle_this_run_built_is_used_not_fetched(run: Run) -> None:
    server(run, (GUIDE_BUNDLE, '{"commit": "a"}'))
    built(run, GUIDE_BUNDLE, '{"commit": "a"}')
    assert run("install", "99").returncode == 0
    assert not (run.chat / GUIDE_BUNDLE / "store").exists()


def test_a_bundle_published_again_replaces_the_copy_here(run: Run) -> None:
    """The copy here was installed before the bundle was published again."""
    server(run, (GUIDE_BUNDLE, '{"commit": "old"}'))
    (run.chat / "current").write_text(f"{OLD}\n{GUIDE_BUNDLE}\n")
    new = f'{{"id": "{GUIDE_BUNDLE}"}}'
    built(run, GUIDE_BUNDLE, new)
    result = run("install", "99")
    assert result.returncode == 0, result.stderr
    assert "not the one this run built" in result.stdout
    assert (run.chat / GUIDE_BUNDLE / "manifest.json").read_text() == new
    assert (run.chat / GUIDE_BUNDLE / "store").exists()
    assert not (run.chat / f"{GUIDE_BUNDLE}.before-install").exists()


def test_a_replaced_bundle_is_put_back_when_the_chatbot_fails(run: Run) -> None:
    server(run, (GUIDE_BUNDLE, '{"commit": "old"}'))
    (run.chat / "current").write_text(f"{OLD}\n{GUIDE_BUNDLE}\n")
    built(run, GUIDE_BUNDLE, f'{{"id": "{GUIDE_BUNDLE}"}}')
    result = run("install", "99", STUB_STATUS="1", STATUS_TIMEOUT="7")
    assert result.returncode == 1
    assert "Putting back" in result.stderr
    assert (
        run.chat / GUIDE_BUNDLE / "manifest.json"
    ).read_text() == '{"commit": "old"}'
    assert current(run) == [OLD, GUIDE_BUNDLE]
    assert not list(run.chat.rglob("*.before-install"))
    assert lifecycle(run) == ["stop c1 c2", "start c1 c2", "restart c1 c2"]
    (asked,) = (c for c in run.calls() if c.startswith("exec "))
    assert asked.endswith(" 99 7"), "the first that fails stops the asking"


def test_a_fetched_bundle_other_than_the_built_one_fails(run: Run) -> None:
    server(run)
    built(run, BUNDLE, '{"id": "what this run built"}')
    result = run("install", "99")
    assert result.returncode == 1
    assert "fetched is not the one this run built" in result.stderr
    assert current(run) == [OLD, OLD_GUIDE]


def test_a_failed_install_puts_back_and_restarts_nothing(run: Run) -> None:
    """One bundle installed and the other not must not be left in `current`."""
    server(run)
    assert run("install", "99", FAKE_FAIL_INSTALL=GUIDE_BUNDLE).returncode == 1
    assert current(run) == [OLD, OLD_GUIDE]
    assert not (run.chat / "current.before-install").exists()
    assert not (run.chat / ".release-staging").exists()
    assert lifecycle(run) == [], "a failed fetch is before the chatbot is stopped"
    assert not any(c.startswith("exec ") for c in run.calls())


def test_what_an_earlier_run_left_is_not_taken_for_built(run: Run) -> None:
    """A bundle in the run's folder that the preflight did not plan, or did not
    finish, says nothing of what is published."""
    server(run, (BUNDLE, '{"id": "here"}'))
    built(run, BUNDLE, '{"id": "an earlier run"}', planned=False)
    built(run, GUIDE_BUNDLE, '{"id": "unfinished"}')
    (run.work / GUIDE_BUNDLE / ".incomplete").write_text("")
    result = run("install", "99")
    assert result.returncode == 0, result.stderr
    assert (run.chat / BUNDLE / "manifest.json").read_text() == '{"id": "here"}'


def test_the_user_guide_published_again(run: Run) -> None:
    """The rerun: Reactome kept as published, the User Guide replaced."""
    reactome = f'{{"id": "{BUNDLE}"}}'
    server(run, (BUNDLE, reactome), (GUIDE_BUNDLE, '{"commit": "old"}'))
    (run.chat / "current").write_text(f"{BUNDLE}\n{GUIDE_BUNDLE}\n")
    built(run, BUNDLE, reactome, planned=False)
    built(run, GUIDE_BUNDLE, f'{{"id": "{GUIDE_BUNDLE}"}}')
    result = run("install", "99")
    assert result.returncode == 0, result.stderr
    assert f"{BUNDLE}: the copy here is kept." in result.stdout
    assert not (run.chat / BUNDLE / "store").exists()
    assert (run.chat / GUIDE_BUNDLE / "store").exists()
    assert sorted(current(run)) == [BUNDLE, GUIDE_BUNDLE]
    assert not list(run.chat.rglob("*.before-install"))


def test_a_failed_swap_puts_the_replaced_copy_back(run: Run) -> None:
    server(run, (GUIDE_BUNDLE, '{"commit": "old"}'))
    (run.chat / "current").write_text(f"{OLD}\n{GUIDE_BUNDLE}\n")
    built(run, GUIDE_BUNDLE, f'{{"id": "{GUIDE_BUNDLE}"}}')
    result = run("install", "99", FAKE_FAIL_USE=GUIDE_BUNDLE)
    assert result.returncode == 1
    assert (
        run.chat / GUIDE_BUNDLE / "manifest.json"
    ).read_text() == '{"commit": "old"}'
    assert current(run) == [OLD, GUIDE_BUNDLE]
    assert not list(run.chat.rglob("*.before-install"))
    assert lifecycle(run) == ["stop c1 c2", "restart c1 c2"]


def test_a_part_unpacked_bundle_is_fetched_again(run: Run) -> None:
    server(run, (BUNDLE, '{"id": "part"}'))
    (run.chat / BUNDLE / ".installing").write_text("")
    (run.chat / BUNDLE / "leftover").write_text("x")
    assert run("install", "99").returncode == 0
    assert sorted(p.name for p in (run.chat / BUNDLE).iterdir()) == [
        "manifest.json",
        "store",
    ]


@pytest.mark.parametrize("left", ["current.before-install", f"{BUNDLE}.before-install"])
def test_what_an_earlier_install_left_stops_this_one(run: Run, left: str) -> None:
    server(run)
    (run.chat / left).mkdir(parents=True)
    result = run("install", "99")
    assert result.returncode == 1
    assert "Left in the embeddings folder by an earlier install" in result.stderr
    assert (run.chat / left).exists(), "a person's to put back"
    assert current(run) == [OLD, OLD_GUIDE]
    assert not any(c.startswith("restart ") for c in run.calls())


@pytest.mark.parametrize(
    ("env", "said"),
    [
        ({"STUB_PS": "db"}, "No chatbot of Compose project reactome_chatbot"),
        ({"STUB_PS": ""}, "No chatbot of Compose project reactome_chatbot"),
        ({"STUB_DIR2": "/other/embeddings"}, "two embeddings folders"),
        ({"STUB_IMAGE2": "chatbot:other"}, "two images"),
    ],
    ids=["no chatbot", "nothing running", "two folders", "two images"],
)
def test_install_is_unstable_without_one_chatbot(
    run: Run, env: dict[str, str], said: str
) -> None:
    result = run("install", "99", **env)
    assert result.returncode == 3
    assert said in result.stderr
    assert "Install by hand" in result.stderr
    assert installs(run) == []
    assert not any(c.startswith("restart ") for c in run.calls())


def test_install_takes_another_project(run: Run) -> None:
    server(run)
    assert run("install", "99", CHATBOT_PROJECT="chat2").returncode == 0
    (ps,) = (c for c in run.calls() if c.startswith("ps "))
    assert ps == (
        "ps -q --filter label=com.docker.compose.project=chat2"
        " --filter label=com.docker.compose.oneoff=False"
    ), "not a one-off container of `docker compose run`"


def test_an_aborted_install_puts_back_and_restarts(run: Run) -> None:
    """Jenkins stops a run with TERM: here, while the status is being asked."""
    server(run)
    process = run.start("install", "99", STUB_EXEC_SLEEP="3")
    deadline = time.monotonic() + 20
    while not any(c.startswith("exec ") for c in run.calls()):
        assert time.monotonic() < deadline, "the status was never asked"
        time.sleep(0.1)
    process.terminate()
    assert process.wait(timeout=20) == 1
    assert current(run) == [OLD, OLD_GUIDE]
    assert lifecycle(run) == ["stop c1 c2", "start c1 c2", "restart c1 c2"]


def test_install_needs_free_space_in_the_chatbots_folder(run: Run) -> None:
    server(run)
    result = run("install", "99", MIN_INSTALL_FREE_GB="999999")
    assert result.returncode == 3
    assert "installing a bundle needs 999999 GB" in result.stderr
    assert installs(run) == []


def test_a_chatbot_without_the_status_endpoint_keeps_the_bundles_unstable(
    run: Run,
) -> None:
    """An image older than the endpoint (#347) is up but cannot say what it serves."""
    server(run)
    result = run("install", "99", STUB_STATUS="4")
    assert result.returncode == 3
    assert "no status endpoint" in result.stderr
    assert sorted(current(run)) == [BUNDLE, GUIDE_BUNDLE]
    assert not (run.chat / "current.before-install").exists()
    assert lifecycle(run) == ["stop c1 c2", "start c1 c2"]
