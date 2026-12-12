#!/usr/bin/env bash
# The embeddings release step's host side (spec 016,
# specs/016-embeddings-release-step/contracts/jenkins-job.md).
#
#   deploy/release/embeddings.sh <preflight|build|check|publish> <release>
#
# The Jenkinsfile runs one action per stage. Each runs the chatbot's own image
# for the commit this script is checked out at, so the bundle is built and
# checked by the code that will read it. The host needs Docker and nothing else.
#
#   preflight  the image can be pulled; enough disk; the bundle is not published
#   build      `embeddings_manager make`, or reuse this release's finished bundle
#   check      the checks of research R7, reported to $WORK/check-Release<N>.json
#   publish    the same checks, then one conditional upload with the server's role
#
# Secrets (NEO4J_USERNAME, NEO4J_PASSWORD, OPENAI_API_KEY) reach the container by
# name, never as arguments, which every process on the host can read. So do an
# accepted drop (ACCEPT_DROP, ACCEPT_DROP_REASON) and who started the run
# (STARTED_BY), which are free text.
set -euo pipefail

usage() {
    echo "usage: $0 <preflight|build|check|publish> <release>" >&2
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
MODEL=${MODEL:-openai/text-embedding-3-large}
export NEO4J_URI=${NEO4J_URI:-bolt://localhost:7687}
MIN_FREE_GB=${MIN_FREE_GB:-12}
if [ -z "${IMAGE:-}" ]; then
    # Seven characters cut from the full hash, as CI tags the image. Not
    # `rev-parse --short`, which lengthens an ambiguous hash.
    commit=$(git -C "$REPO" rev-parse HEAD)
    IMAGE=public.ecr.aws/reactome/reactome-chatbot:${commit:0:7}
fi
BUNDLE=$MODEL/reactome/Release$RELEASE
REPORT=check-Release$RELEASE.json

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

prepare_work() {
    chmod 0777 "$WORK"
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
            "$MIN_FREE_GB GB (spec 016, research R9)." >&2
        exit 1
    fi
    module absent "$BUNDLE"
}

build() {
    prepare_work
    # One release's bundle at most: earlier releases' bundles and archives go.
    find "${WORK:?}" -mindepth 4 -maxdepth 4 -type d ! -path "$WORK/$BUNDLE" \
        -exec rm -rf {} +
    find "${WORK:?}" -mindepth 4 -maxdepth 4 -type f -name '*.zip' -delete

    if [ -f "$WORK/$BUNDLE/manifest.json" ] && [ ! -e "$WORK/$BUNDLE/.incomplete" ]; then
        echo "$BUNDLE is already built in $WORK: reused, not rebuilt."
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
        ./bin/embeddings_manager make "$BUNDLE"
}

case $ACTION in
preflight) preflight ;;
build) build ;;
check) module check "$BUNDLE" --report "/app/embeddings/$REPORT" ;;
publish) module publish "$BUNDLE" --report "/app/embeddings/$REPORT" ;;
*) usage ;;
esac
