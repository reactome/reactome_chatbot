#!/usr/bin/env bash
# The embeddings release step's host side (spec 016,
# specs/016-embeddings-release-step/contracts/jenkins-job.md).
#
#   deploy/release/embeddings.sh <preflight|build|check|compare|publish|install> <release>
#
# The Jenkinsfile runs one action per stage. Each run builds two bundles: the
# Reactome bundle, from the release's graph, and the User Guide bundle, from
# the guide's source files in the website's repository (Story 5). Every
# program runs in a container image (FR-016): the chatbot's own image for the
# commit this script is checked out at, so the bundles are built and checked by
# the code that will read them, and a git image to fetch the guide. The host
# needs Docker, git and the shell's standard utilities, nothing else.
#
#   preflight  the image can be pulled; enough disk for both bundles; which
#              bundles are not yet published (each published one is left
#              alone; both published stops the run); the website commit
#   build      for each bundle to build: `embeddings_manager make`, or reuse
#              this release's finished bundle; the guide fetched at the
#              website commit first
#   check      the checks of research R7, reported to $WORK/check-*.json
#   compare    what the chatbot's retrievers return from each new bundle against
#              the previous release's published one (research R12), to
#              $WORK/compare-*; exits 3 when the results changed more than
#              UNSTABLE_ABOVE, for the Jenkinsfile to mark the run unstable
#   publish    the same checks, then one conditional upload each, with the
#              server's role
#   install    the release's published bundles into the chatbot running on this
#              server, with that chatbot's own image; the chatbot restarted and
#              its status endpoint asked that it serves them; put back as it was
#              if it does not. Exits 3 when there is no one chatbot to install
#              into, or its image is too old to say what it serves, for the
#              Jenkinsfile to mark the run unstable
#
# What preflight decides is written under $WORK/state/, and read by the later
# stages: which bundles to build, and the website commit, resolved once.
#
# Secrets (NEO4J_USERNAME, NEO4J_PASSWORD, OPENAI_API_KEY) reach the container by
# name, never as arguments, which every process on the host can read. So do an
# accepted drop (ACCEPT_DROP, ACCEPT_DROP_REASON) and who started the run
# (STARTED_BY), which are free text.
set -euo pipefail

usage() {
    echo "usage: $0 <preflight|build|check|compare|publish|install> <release>" >&2
    exit 64
}
[ $# -eq 2 ] || usage
ACTION=$1
RELEASE=$2
[[ $RELEASE =~ ^[1-9][0-9]*$ ]] || {
    echo "The release must be a number, not '$RELEASE'." >&2
    exit 64
}

REPO=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${WORK:-$PWD/embeddings-run}
# Absolute, and spelt one way, for `docker -v` and for the comparison in build.
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd -P)
STATE=$WORK/state
MODEL=${MODEL:-openai/text-embedding-3-large}
export NEO4J_URI=${NEO4J_URI:-bolt://localhost:7687}
# Free space the run needs, in GB (research R9, FR-017): the chatbot image
# (1.5), the Reactome bundle (3.4 for Release 95) and its archive (1.3), the
# User Guide bundle and its archive (under 0.1 each), the previous release's
# bundles fetched for the comparison (3.4, and 1.3 for the archive while it is
# unpacked), and room for the stores to grow while being written.
MIN_FREE_GB=${MIN_FREE_GB:-18}
if [ -z "${IMAGE:-}" ]; then
    # Seven characters cut from the full hash, as CI tags the image. Not
    # `rev-parse --short`, which lengthens an ambiguous hash.
    commit=$(git -C "$REPO" rev-parse HEAD)
    IMAGE=public.ecr.aws/reactome/reactome-chatbot:${commit:0:7}
fi
# The guide's source: the website's public repository, and the folder holding
# userguide.mdx and userguide/ (research R11). Fetched with a pinned git image.
GIT_IMAGE=${GIT_IMAGE:-alpine/git:v2.54.0}
WEBSITE_REPO=${WEBSITE_REPO:-https://github.com/reactome/WebsiteAngular.git}
GUIDE_FOLDER=projects/website-angular/content/documentation

# The share of question-collection results that may change before the
# comparison marks the run unstable (research R12). Not a gate: a person reads it.
UNSTABLE_ABOVE=${UNSTABLE_ABOVE:-0.5}

# The chatbot install finds: the running containers of this Compose project
# that mount an embeddings folder at /app/embeddings. How long, in seconds,
# each restarted container has to answer its status endpoint with the release.
CHATBOT_PROJECT=${CHATBOT_PROJECT:-reactome_chatbot}
STATUS_TIMEOUT=${STATUS_TIMEOUT:-300}
# Free space install needs in the chatbot's embeddings folder, in GB: a
# Reactome bundle's archive while it is unpacked (1.3) and the bundle (3.4).
MIN_INSTALL_FREE_GB=${MIN_INSTALL_FREE_GB:-6}

KINDS="reactome userguide"
bundle_of() { echo "$MODEL/$1/Release$RELEASE"; }
# The Reactome report keeps the name it had before the User Guide joined it.
report_of() {
    if [ "$1" = reactome ]; then
        echo "check-Release$RELEASE.json"
    else
        echo "check-$1-Release$RELEASE.json"
    fi
}

refuse() {
    echo "$*" >&2
    exit 1
}

# Run a command in the image, with the run's folder as its embeddings/ and the
# host's network: Neo4j on the server, and the server's role for S3.
#   run_image [-e NAME]... -- command...
# The image runs as its own user, so the folder is open to all and the
# container writes with umask 0000: Jenkins can always delete what it wrote.
run_image() {
    local env=()
    while [ "$1" != -- ]; do
        env+=("$1" "$2")
        shift 2
    done
    shift
    docker run --rm --net=host \
        -e AWS_REGION -e AWS_DEFAULT_REGION "${env[@]}" \
        -v "$WORK:/app/embeddings" \
        --entrypoint sh "$IMAGE" -c 'umask 0000 && exec "$@"' sh "$@"
}

# A drop a person accepted (ACCEPT_DROP, ACCEPT_DROP_REASON) and who started
# the run (STARTED_BY, or BUILD_USER_ID) go to the module by name, for every
# command: `absent` in the preflight refuses an acceptance without a reason
# before anything is built (research R13).
module() {
    run_image -e ACCEPT_DROP -e ACCEPT_DROP_REASON -e STARTED_BY -e BUILD_USER_ID -- \
        python -m data_generation.reactome.release_bundle "$@"
}

# Git in its own image, with the run's folder as /work.
run_git() {
    docker run --rm -v "$WORK:/work" -w /work --entrypoint sh "$GIT_IMAGE" \
        -c 'umask 0000 && exec "$@"' sh "$@"
}

prepare_work() {
    chmod 0777 "$WORK"
}

# The bundles preflight found unpublished, one kind per line.
to_build() {
    [ -f "$STATE/build" ] || refuse "No $STATE/build: run the preflight first."
    cat "$STATE/build"
}

website_commit() {
    [ -s "$STATE/website-commit" ] ||
        refuse "No website commit in $STATE: run the preflight first."
    cat "$STATE/website-commit"
}

# The website commit the guide is read at: WEBSITE_COMMIT, a full hash, or the
# website's main at this moment, resolved once and recorded for the build.
resolve_website_commit() {
    local commit=${WEBSITE_COMMIT:-}
    if [ -z "$commit" ]; then
        commit=$(run_git git ls-remote "$WEBSITE_REPO" refs/heads/main |
            awk 'NR == 1 { print $1 }') || commit=""
        [ -n "$commit" ] || refuse "Cannot read the main branch of $WEBSITE_REPO."
        echo "The User Guide is read at the website's main, $commit."
    fi
    # Spelt out: a range like a-f can match capitals in some locales.
    [[ $commit =~ ^[0123456789abcdef]{40}$ ]] ||
        refuse "WEBSITE_COMMIT must be a full 40-character commit, not '$commit'."
    echo "$commit" >"$STATE/website-commit"
}

preflight() {
    prepare_work
    if ! docker pull --quiet "$IMAGE"; then
        echo "No image $IMAGE. The step runs the image of its own commit: is the" \
            "commit on main, and did CI push its image?" >&2
        exit 1
    fi
    # The run's own folder counts as free: a build reuses or removes what it holds.
    local free_kb held_kb need_kb
    free_kb=$(df -Pk "$WORK" | awk 'NR == 2 { print $4 }')
    held_kb=$(du -sk "$WORK" | awk '{ print $1 }')
    need_kb=$((MIN_FREE_GB * 1024 * 1024))
    if [ $((free_kb + held_kb)) -lt "$need_kb" ]; then
        echo "$((free_kb / 1024 / 1024)) GB free where $WORK is, and the build needs" \
            "$MIN_FREE_GB GB: both bundles, their archives and the previous" \
            "release's bundles for the comparison (spec 016, research R9)." >&2
        exit 1
    fi

    mkdir -p "$STATE"
    chmod 0777 "$STATE"
    local kind status unpublished=""
    for kind in $KINDS; do
        status=0
        module absent "$(bundle_of "$kind")" || status=$?
        case $status in
        0) unpublished="$unpublished$kind"$'\n' ;;
        1) echo "$(bundle_of "$kind") is published already: left as it is." ;;
        *) exit "$status" ;;
        esac
    done
    if [ -z "$unpublished" ]; then
        refuse "Both bundles of release $RELEASE are published. Replacing one is a" \
            "person's decision: delete it first, then run the step again."
    fi
    printf '%s' "$unpublished" >"$STATE/build"
    if grep -qx userguide "$STATE/build"; then
        resolve_website_commit
    fi
}

# The guide's pages at the website commit, into $WORK/guide: userguide.mdx and
# userguide/, as the loader reads them. A shallow, sparse fetch of that one
# commit, which is checked to be the one checked out.
fetch_guide() {
    local commit=$1
    rm -rf "${WORK:?}/guide" "${WORK:?}/guide-src"
    run_git sh -c '
        set -eu
        git init -q guide-src
        cd guide-src
        git remote add origin "$1"
        git sparse-checkout set --no-cone "/$3/userguide.mdx" "/$3/userguide/"
        git fetch -q --depth 1 --filter=blob:none origin "$2"
        git checkout -q FETCH_HEAD
        [ "$(git rev-parse HEAD)" = "$2" ]
        mkdir /work/guide
        cp -R "$3/userguide.mdx" "$3/userguide" /work/guide/
        cd /work
        rm -rf guide-src
    ' sh "$WEBSITE_REPO" "$commit" "$GUIDE_FOLDER"
    [ -f "$WORK/guide/userguide.mdx" ] ||
        refuse "The guide was not found in $WEBSITE_REPO at $commit, under $GUIDE_FOLDER."
}

finished() {
    [ -f "$WORK/$1/manifest.json" ] && [ ! -e "$WORK/$1/.incomplete" ]
}

build_reactome() {
    local bundle
    bundle=$(bundle_of reactome)
    if finished "$bundle"; then
        echo "$bundle is already built in $WORK: reused, not rebuilt."
        return
    fi
    local name
    for name in NEO4J_USERNAME NEO4J_PASSWORD OPENAI_API_KEY; do
        if [ -z "${!name:-}" ]; then
            echo "$name is not set: the build needs it from its Jenkins credential." >&2
            exit 1
        fi
    done
    export NEO4J_USERNAME NEO4J_PASSWORD OPENAI_API_KEY
    run_image -e NEO4J_URI -e NEO4J_USERNAME -e NEO4J_PASSWORD -e OPENAI_API_KEY -- \
        ./bin/embeddings_manager make "$bundle"
}

build_userguide() {
    local bundle commit
    bundle=$(bundle_of userguide)
    commit=$(website_commit)
    # Reused only when built from the same commit: another commit is another guide.
    if finished "$bundle" && grep -q "\"commit\": \"$commit\"" "$WORK/$bundle/manifest.json"; then
        echo "$bundle is already built in $WORK at $commit: reused, not rebuilt."
        return
    fi
    if [ -z "${OPENAI_API_KEY:-}" ]; then
        echo "OPENAI_API_KEY is not set: the build needs it from its Jenkins credential." >&2
        exit 1
    fi
    export OPENAI_API_KEY
    fetch_guide "$commit"
    run_image -e OPENAI_API_KEY -- \
        ./bin/embeddings_manager make "$bundle" \
        --guide-dir /app/embeddings/guide --website-commit "$commit"
    rm -rf "${WORK:?}/guide"
}

build() {
    prepare_work
    local kinds keep=()
    kinds=$(to_build)
    # One release's bundles at most: earlier releases' bundles and archives go.
    local kind
    for kind in $KINDS; do
        keep+=(! -path "$WORK/$(bundle_of "$kind")")
    done
    find "${WORK:?}" -mindepth 4 -maxdepth 4 -type d "${keep[@]}" -exec rm -rf {} +
    find "${WORK:?}" -mindepth 4 -maxdepth 4 -type f -name '*.zip' -delete

    for kind in $kinds; do
        "build_$kind"
    done
}

# check or publish, for each bundle to build; every bundle is checked before
# the stage fails, so one report does not hide the other.
each() {
    local action=$1 kinds kind failed=0
    kinds=$(to_build)
    for kind in $kinds; do
        module "$action" "$(bundle_of "$kind")" \
            --report "/app/embeddings/$(report_of "$kind")" || failed=$?
    done
    return "$failed"
}

# The previous release's bundle of each kind built, fetched anonymously into
# $WORK/previous, captured and compared with the new one by
# bin/retrieval_baseline in the image; both captures, the comparison and a
# summary are written to $WORK for the archive. The previous bundles are
# removed afterwards. Exits 3 when any comparison is over UNSTABLE_ABOVE.
compare() {
    prepare_work
    if [ -z "${OPENAI_API_KEY:-}" ]; then
        echo "OPENAI_API_KEY is not set: the comparison embeds its questions with it." >&2
        exit 1
    fi
    export OPENAI_API_KEY
    local kinds kind bundle previous base status unstable=0
    kinds=$(to_build)
    local summary=$WORK/compare-Release$RELEASE.txt
    : >"$summary"
    for kind in $kinds; do
        bundle=$(bundle_of "$kind")
        previous=previous/$MODEL/$kind/Release$((RELEASE - 1))
        base=compare-$kind-Release$RELEASE
        rm -rf "${WORK:?}/previous"
        # The previous bundle is the comparison's, not the release's: one that
        # cannot be fetched or read is reported and marks the run unstable, and
        # the new bundles are still published.
        if ! module fetch-previous "$bundle"; then
            echo "$kind: the Release$((RELEASE - 1)) bundle could not be fetched; not" \
                "compared." | tee -a "$summary"
            unstable=1
            continue
        fi
        if [ ! -d "$WORK/$previous" ]; then
            echo "$kind: no Release$((RELEASE - 1)) bundle published to compare with." |
                tee -a "$summary"
            continue
        fi
        if ! run_image -e OPENAI_API_KEY -- ./bin/retrieval_baseline capture \
            --embeddings-dir "/app/embeddings/$previous" \
            --out "/app/embeddings/$base-previous.json"; then
            echo "$kind: the Release$((RELEASE - 1)) bundle could not be searched; not" \
                "compared." | tee -a "$summary"
            unstable=1
            continue
        fi
        run_image -e OPENAI_API_KEY -- ./bin/retrieval_baseline capture \
            --embeddings-dir "/app/embeddings/$bundle" \
            --out "/app/embeddings/$base-new.json"
        status=0
        run_image -e OPENAI_API_KEY -- ./bin/retrieval_baseline compare \
            "/app/embeddings/$base-previous.json" "/app/embeddings/$base-new.json" \
            --json "/app/embeddings/$base.json" --summary "/app/embeddings/$base.txt" \
            --unstable-above "$UNSTABLE_ABOVE" >/dev/null || status=$?
        case $status in
        0) ;;
        3) unstable=1 ;;
        *) exit "$status" ;;
        esac
        { echo "$kind:"; cat "$WORK/$base.txt"; } | tee -a "$summary"
    done
    rm -rf "${WORK:?}/previous"
    if [ "$unstable" = 1 ]; then
        echo "More than $UNSTABLE_ABOVE of the results changed, or a previous bundle" \
            "could not be compared: for a person to read ($summary). The run is" \
            "marked unstable, not failed." >&2
        exit 3
    fi
}

# The chatbot on this server, into $CHATBOTS (container ids), $CHATBOT_DIR (the
# embeddings folder they mount) and $CHATBOT_IMAGE (the image they run). Exits 3
# when there is none, or more than one folder or image: which chatbot the
# bundles go to is then a person's decision.
find_chatbot() {
    local ids id dir image
    CHATBOTS="" CHATBOT_DIR="" CHATBOT_IMAGE=""
    # Not one-off containers (`docker compose run`): nothing serves in them.
    ids=$(docker ps -q --filter "label=com.docker.compose.project=$CHATBOT_PROJECT" \
        --filter label=com.docker.compose.oneoff=False)
    for id in $ids; do
        dir=$(docker inspect -f \
            '{{range .Mounts}}{{if eq .Destination "/app/embeddings"}}{{.Source}}{{end}}{{end}}' \
            "$id")
        [ -n "$dir" ] || continue
        # The image itself, not its tag, which may have moved since it started.
        image=$(docker inspect -f '{{.Image}}' "$id")
        if [ -n "$CHATBOT_DIR" ] && [ "$dir" != "$CHATBOT_DIR" ]; then
            echo "The chatbot's containers mount two embeddings folders, $CHATBOT_DIR" \
                "and $dir: not installed. Install by hand (deploy/rebuilding-embeddings.md)." >&2
            exit 3
        fi
        if [ -n "$CHATBOT_IMAGE" ] && [ "$image" != "$CHATBOT_IMAGE" ]; then
            echo "The chatbot's containers run two images, $CHATBOT_IMAGE and $image:" \
                "not installed. Install by hand (deploy/rebuilding-embeddings.md)." >&2
            exit 3
        fi
        CHATBOTS="$CHATBOTS $id" CHATBOT_DIR=$dir CHATBOT_IMAGE=$image
    done
    if [ -z "$CHATBOTS" ]; then
        echo "No chatbot of Compose project $CHATBOT_PROJECT is running here: the" \
            "bundles are published, not installed. Install by hand" \
            "(deploy/rebuilding-embeddings.md)." >&2
        exit 3
    fi
}

# A shell script run as root in the chatbot's own image, with the chatbot's
# embeddings folder at /chat and, at /app/embeddings (where embeddings_manager
# works), the folder given (default: the chatbot's own); the run's folder
# read-only at /release-run; and BUILT_IDS. What root writes is then given to
# the chatbot folder's owner, so the folder stays the server's, not the job's.
#   in_chatbot [-a folder] script [args]...
in_chatbot() {
    local at=$CHATBOT_DIR
    if [ "$1" = -a ]; then
        at=$2
        shift 2
    fi
    local script=$1
    shift
    docker run --rm --net=host --user 0:0 -e BUILT_IDS \
        -v "$CHATBOT_DIR:/chat" -v "$at:/app/embeddings" \
        -v "$WORK:/release-run:ro" \
        --entrypoint sh "$CHATBOT_IMAGE" -c "owner=\$(stat -c %u:%g /chat)
trap 'find /chat /app/embeddings -user 0 -exec chown \"\$owner\" {} +' EXIT
set -e
$script" sh "$@"
}

# Each chatbot container answers GET <CHAINLIT_URI>/api/status with both
# bundles of the release, the Reactome one holding documents, within
# STATUS_TIMEOUT seconds of its restart. Asked from inside the container, with
# its own Python: the host has no client, and the port is the container's.
# Returns 1 if one does not, and 4 if one answers with a page and not the
# status (an image older than the endpoint, #347): it is up, and what it
# serves cannot be asked.
serves_release() {
    local id status worst=0
    for id in $CHATBOTS; do
        status=0
        docker exec "$id" python -c '
import json, os, sys, time, urllib.error, urllib.request
release, deadline = int(sys.argv[1]), time.time() + float(sys.argv[2])
uri = os.environ.get("CHAINLIT_URI") or "/chat"
url, last = f"http://127.0.0.1:8000{uri}/api/status", "no answer"
while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=30) as answer:
            kind, body = answer.headers.get_content_type(), answer.read()
        if kind != "application/json":
            print(f"{uri}: up, with no status endpoint (an image older than #347)")
            sys.exit(4)
        served = json.loads(body)["embeddings"]
        wanted = {k: served.get(k, {}) for k in ("reactome", "userguide")}
        if all(b.get("release") == release and b.get("documents") for b in wanted.values()):
            print(f"{uri}: serves release {release}: {json.dumps(wanted)}")
            sys.exit(0)
        last = json.dumps(served)
    except urllib.error.HTTPError as error:
        said = error.read()[:500].decode("utf-8", "replace")
        last = f"{error.code}: {said}"
    except Exception as error:
        last = str(error)
    time.sleep(5)
print(f"{uri}: does not serve release {release}: {last}", file=sys.stderr)
sys.exit(1)
' "$RELEASE" "$STATUS_TIMEOUT" || status=$?
        case $status in
        0) ;;
        4) worst=4 ;;
        *) return 1 ;;
        esac
    done
    return "$worst"
}

# Puts back the bundles the chatbot used before, if they were noted, and any
# bundle the install replaced, and restarts the chatbot if it was stopped.
# For any failure after the swap began, and for an aborted run: never stops
# at its own failure.
put_back() {
    trap - INT TERM
    echo "Putting back the bundles the chatbot used before." >&2
    # shellcheck disable=SC2086 # one argument per bundle
    in_chatbot '
for id; do
    dir=/chat/$id
    if [ -d "$dir.before-install" ]; then
        rm -rf "$dir"
        mv "$dir.before-install" "$dir"
    fi
done
if [ -f /chat/current.before-install ]; then
    mv /chat/current.before-install /chat/current
fi
./bin/embeddings_manager which' $INSTALL_IDS ||
        echo "Could not put back embeddings/current: see the log above." >&2
    if [ "$STOPPED" = 1 ]; then
        # shellcheck disable=SC2086 # one argument per container
        docker restart $CHATBOTS ||
            echo "Could not restart the chatbot: it needs a person now." >&2
    fi
}

# The release's bundles into the chatbot running here (FR-018): installed from
# the public location, as a person would, with the chatbot's own image, so
# what it serves is what was published.
#
# 1. Staged, while the chatbot runs: a bundle already whole in its folder is
#    kept, unless this run built and finished one of that name whose manifest
#    differs (a bundle published again); any other is fetched into
#    .release-staging, and checked to be the one this run built, if it built it.
# 2. The chatbot stopped; the bundles in use noted; a replaced copy set aside
#    as <bundle>.before-install; the staged ones moved in; `current` written.
#    Nothing the running chatbot has open is moved while it runs.
# 3. Started, and asked that it serves them. If the install fails, the chatbot
#    does not serve them, or the run is aborted, all is put back and the
#    chatbot restarted; once it serves them, what was set aside is removed.
install_on_server() {
    find_chatbot
    echo "The chatbot:$CHATBOTS, image $CHATBOT_IMAGE, embeddings in $CHATBOT_DIR."
    local free_kb
    free_kb=$(df -Pk "$CHATBOT_DIR" | awk 'NR == 2 { print $4 }')
    if [ "$free_kb" -lt $((MIN_INSTALL_FREE_GB * 1024 * 1024)) ]; then
        echo "$((free_kb / 1024 / 1024)) GB free in $CHATBOT_DIR, and installing a" \
            "bundle needs $MIN_INSTALL_FREE_GB GB: not installed. Retire an old bundle" \
            "and install by hand (deploy/rebuilding-embeddings.md)." >&2
        exit 3
    fi
    local kind bundle
    INSTALL_IDS="" BUILT_IDS=""
    for kind in $KINDS; do
        INSTALL_IDS="$INSTALL_IDS $(bundle_of "$kind")"
    done
    # What this run built and finished: the kinds the preflight chose, not
    # whatever an earlier run left in the folder.
    if [ -f "$STATE/build" ]; then
        while read -r kind; do
            bundle=$(bundle_of "$kind")
            if finished "$bundle"; then
                BUILT_IDS="$BUILT_IDS $bundle"
            fi
        done <"$STATE/build"
    fi
    export BUILT_IDS

    # 1. Staged. What a killed run left stops it: which bundles are right is
    # then a person's.
    # shellcheck disable=SC2086 # one argument per bundle
    in_chatbot '
left=""
[ -e /chat/current.before-install ] && left="current.before-install"
for id; do
    [ -e "/chat/$id.before-install" ] && left="$left $id.before-install"
done
if [ -n "$left" ]; then
    echo "Left in the embeddings folder by an earlier install: $left. Put back or" \
        "remove by hand, then run the install again." >&2
    exit 1
fi
if [ ! -f /chat/current ]; then
    echo "No embeddings/current in the embeddings folder: install by hand." >&2
    exit 1
fi
rm -rf /chat/.release-staging
mkdir /chat/.release-staging' $INSTALL_IDS
    # shellcheck disable=SC2086 # one argument per bundle
    in_chatbot -a "$CHATBOT_DIR/.release-staging" '
for id; do
    here=/chat/$id
    case " $BUILT_IDS " in
    *" $id "*) built=/release-run/$id/manifest.json ;;
    *) built="" ;;
    esac
    if [ -f "$here/manifest.json" ] && [ ! -e "$here/.installing" ]; then
        if [ -z "$built" ] || cmp -s "$built" "$here/manifest.json"; then
            echo "$id: the copy here is kept."
            continue
        fi
        echo "$id: the copy here is not the one this run built: fetched again."
    fi
    ./bin/embeddings_manager pull "$id"
    if [ -n "$built" ] && ! cmp -s "$built" "/app/embeddings/$id/manifest.json"; then
        echo "$id fetched is not the one this run built." >&2
        exit 1
    fi
done' $INSTALL_IDS || {
        in_chatbot 'rm -rf /chat/.release-staging'
        exit 1
    }

    # 2. Swapped, with the chatbot stopped.
    STOPPED=1
    trap 'put_back; exit 1' INT TERM
    # shellcheck disable=SC2086 # one argument per container
    docker stop $CHATBOTS
    # shellcheck disable=SC2086 # one argument per bundle
    if ! in_chatbot '
cp -p /chat/current /chat/current.before-install
echo "In use before:"
./bin/embeddings_manager which
for id; do
    dir=/chat/$id
    staged=/chat/.release-staging/$id
    if [ -d "$staged" ]; then
        if [ -e "$dir" ]; then
            mv "$dir" "$dir.before-install"
        fi
        mkdir -p "$(dirname "$dir")"
        mv "$staged" "$dir"
    fi
    ./bin/embeddings_manager use "$id"
done
rm -rf /chat/.release-staging' $INSTALL_IDS; then
        put_back
        exit 1
    fi

    # 3. Started, and asked.
    # shellcheck disable=SC2086 # one argument per container
    docker start $CHATBOTS
    local status=0
    serves_release || status=$?
    if [ "$status" = 1 ]; then
        echo "The chatbot does not serve release $RELEASE's bundles." >&2
        put_back
        exit 1
    fi
    trap - INT TERM
    # shellcheck disable=SC2086 # one argument per bundle
    in_chatbot '
rm -f /chat/current.before-install
for id; do
    rm -rf "/chat/$id.before-install"
done' $INSTALL_IDS
    if [ "$status" = 4 ]; then
        echo "Release $RELEASE's bundles are installed and the chatbot is up, but its" \
            "image has no status endpoint to say what it serves: check an answer," \
            "and move the server to an image with GET <CHAINLIT_URI>/api/status." >&2
        exit 3
    fi
}

case $ACTION in
preflight) preflight ;;
build) build ;;
check) each check ;;
compare) compare ;;
publish) each publish ;;
install) install_on_server ;;
*) usage ;;
esac
