# Contract: the embeddings release step

The Jenkins job and the scripts it runs. `tests/deploy/test_jenkinsfile.py` reads this
file: every credential id the Jenkinsfile names must be in the table below, and the
stages must run in the order listed.

## The job

A pipeline job in the release's folder (`Releases/<N>/...`), loading `Jenkinsfile`
from main. The release number comes from the folder, through the release's shared
library (`utils.getReleaseVersion()`), as for the other release steps, never from a
parameter. Who started the run (`STARTED_BY`) is read from the build's causes.

## Parameters

Each is a string, empty by default, read by `deploy/release/embeddings.sh` from the
environment by name. A value lasts one run: nothing stores it for the next.

| name | meaning |
|---|---|
| `ACCEPT_DROP` | collections whose drop against the previous release a person has looked at and accepts, comma-separated, or `all` (research R13) |
| `ACCEPT_DROP_REASON` | why; required with `ACCEPT_DROP`, and recorded in the check report with `STARTED_BY` |
| `WEBSITE_COMMIT` | the full website commit the User Guide is read at; empty: the website's main at the preflight, resolved once and recorded in the bundle's manifest (FR-013) |

## Credentials

| id | kind | used for |
|---|---|---|
| `neo4jUsernamePassword` | username and password | the release server's graph; the id the other release steps use |
| `openai-embeddings-api-key` | secret text | the embedding calls, in `Build` and `Compare`; holds the OpenAI key and nothing else; new, to be created by the owner |

No AWS credential: S3 is written with the release server's own role (research R5).
Not the chatbot's `.env` file: reading it would give the job, and every Jenkins
user, the chatbot's other secrets (research R4).

## Stages, in order

| stage | runs | stops the run when |
|---|---|---|
| `Check graph step` | `utils.checkUpstreamBuildsSucceeded("GenerateGraphDatabase")`; sets `RELEASE` | the graph step has not succeeded |
| `Preflight` | `deploy/release/embeddings.sh preflight "$RELEASE"` | the image cannot be pulled; too little disk; both bundles already published, or the role cannot tell for either; an acceptance without a reason; a `WEBSITE_COMMIT` that is not a full commit, or the website's main cannot be read |
| `Build` | `deploy/release/embeddings.sh build "$RELEASE"` | the build fails, including a graph of another release, or the guide cannot be fetched or read |
| `Check` | `deploy/release/embeddings.sh check "$RELEASE"` | any check of research R7 fails, for either bundle |
| `Compare` | `deploy/release/embeddings.sh compare "$RELEASE"`, with `openai-embeddings-api-key`; exit 3 marks the run **unstable** and the run goes on (research R12) | the comparison fails otherwise: the new bundle cannot be searched, or the script errs |
| `Publish` | `deploy/release/embeddings.sh publish "$RELEASE"` | the check fails again, the key is taken, the write is refused, or the bundle is not then readable anonymously |
| `Install` | `deploy/release/embeddings.sh install "$RELEASE"`: both of the release's bundles into the chatbot running on the server, with its own image: fetched into a staging folder while the chatbot runs (a copy already there is kept, unless its manifest differs from a bundle this run built and finished), then swapped in with the chatbot stopped, a replaced copy set aside; the chatbot started and its status endpoint asked that it serves them; exit 3, no one chatbot to install into, too little free space in its folder, or one whose image has no status endpoint (installed, and up, but what it serves cannot be asked), marks the run **unstable** (FR-018) | an earlier install left `*.before-install` in the folder; the install fails, a fetched bundle is not the one this run built, the restarted chatbot does not serve the release within `STATUS_TIMEOUT`, or the run is aborted: its previous `embeddings/current`, and any bundle the install set aside, are put back, and a restarted chatbot restarted again |

Each run builds, checks and publishes the bundles the preflight found unpublished:
`<model>/reactome/Release<N>` and `<model>/userguide/Release<N>`. A published one is
left as it is; never replaced. The preflight records its decisions in
`embeddings-run/state/` (`build`, the kinds to build; `website-commit`).

Archived, always: `embeddings-run/*.json` (the check reports, `check-Release<N>.json`
for Reactome and `check-userguide-Release<N>.json`; the comparison's captures and
results, `compare-<kind>-Release<N>-previous.json`, `-new.json` and `.json`),
`embeddings-run/*.txt` (the comparison's summaries, `compare-Release<N>.txt` for the
run) and `embeddings-run/**/manifest.json`. Nothing else of the bundles.

## The host script

`deploy/release/embeddings.sh <preflight|build|check|compare|publish|install> <release>`

| variable | default | meaning |
|---|---|---|
| `WORK` | `$PWD/embeddings-run` | the run's folder, mounted as the image's `embeddings/` |
| `IMAGE` | the chatbot image for the checked-out commit's first 7 characters | the image that builds and checks |
| `MODEL` | `openai/text-embedding-3-large` | the embedding model |
| `NEO4J_URI` | `bolt://localhost:7687` | the graph, as seen from the host's network |
| `MIN_FREE_GB` | `18` | free space `preflight` requires in `WORK`: both bundles, their archives, the previous release's bundles for the comparison, and the image (FR-017, research R9) |
| `GIT_IMAGE` | `alpine/git:v2.54.0` | the image that resolves the website's main and fetches the guide |
| `WEBSITE_REPO` | the website's public repository on GitHub | where the guide is fetched from |
| `WEBSITE_COMMIT` | the job's parameter; empty: the website's main, resolved by `preflight` | the commit the guide is read at |
| `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `OPENAI_API_KEY` | from the credentials | `build`, and `compare` for the key; passed by name, never as arguments |
| `UNSTABLE_ABOVE` | `0.5` | the share of question-collection results that may change before `compare` exits 3 |
| `ACCEPT_DROP`, `ACCEPT_DROP_REASON` | the job's parameters | an accepted drop; passed to every call of the module by name |
| `STARTED_BY` (or `BUILD_USER_ID`) | the build's causes | who started the run, recorded with an accepted drop |
| `CHATBOT_PROJECT` | `reactome_chatbot` | the Compose project of the chatbot `install` installs into: its running containers, not one-off ones, that mount an embeddings folder at `/app/embeddings`, compared by image id; they must mount one folder and run one image, or `install` exits 3 |
| `MIN_INSTALL_FREE_GB` | `6` | free space `install` requires in the chatbot's embeddings folder: a Reactome bundle and its archive while it is unpacked |
| `STATUS_TIMEOUT` | `300` | seconds each restarted chatbot container has to answer `GET <CHAINLIT_URI>/api/status` with both bundles of the release |

Exit status 0 on success; anything else fails the stage.

## The module in the image

`python -m data_generation.reactome.release_bundle <command> <embedding-id> [--report PATH]`

| command | does |
|---|---|
| `absent` | exits 0 if no object is at the bundle's key, 1 if one is, 2 if S3 will not say |
| `check` | the checks of research R7; writes the report; exits 1 on any failure; a drop named in `--accept-drop` (default `$ACCEPT_DROP`), with `--accept-drop-reason`, passes and is recorded |
| any, with an acceptance that has no reason, or names a collection the bundle lacks | exits 2 before asking S3 or opening anything |
| `publish` | `check`, then a conditional upload, then an anonymous read-back of its size |
| `fetch-previous` | unpacks the previous release's published bundle of the same kind into `previous/` anonymously, by ranged reads; says so and writes nothing when there is none |
