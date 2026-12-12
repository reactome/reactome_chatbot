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

## Credentials

| id | kind | used for |
|---|---|---|
| `neo4jUsernamePassword` | username and password | the release server's graph; the id the other release steps use |

No AWS credential: S3 is written with the release server's own role (research R5).
No OpenAI credential: the key is the `OPENAI_API_KEY` line of the release server's
chatbot `.env` file, whose path Jenkins sets on the job or its folder as the
environment variable `CHATBOT_ENV_FILE`, never written in this repository (research
R4). The script reads that one line; the file is never mounted or passed whole to a
container.

## Stages, in order

| stage | runs | stops the run when |
|---|---|---|
| `Check graph step` | `utils.checkUpstreamBuildsSucceeded("GenerateGraphDatabase")`; sets `RELEASE` | the graph step has not succeeded |
| `Preflight` | `deploy/release/embeddings.sh preflight "$RELEASE"` | the OpenAI key cannot be read from `CHATBOT_ENV_FILE`; the image cannot be pulled; too little disk; the bundle is already published, or the role cannot tell |
| `Build` | `deploy/release/embeddings.sh build "$RELEASE"` | the build fails, including a graph of another release |
| `Check` | `deploy/release/embeddings.sh check "$RELEASE"` | any check of research R7 fails |
| `Publish` | `deploy/release/embeddings.sh publish "$RELEASE"` | the check fails again, the key is taken, the write is refused, or the bundle is not then readable anonymously |

Archived, always: `embeddings-run/*.json` (the check report) and
`embeddings-run/**/manifest.json`. Nothing else of the bundle.

## The host script

`deploy/release/embeddings.sh <preflight|build|check|publish> <release>`

| variable | default | meaning |
|---|---|---|
| `WORK` | `$PWD/embeddings-run` | the run's folder, mounted as the image's `embeddings/` |
| `IMAGE` | the chatbot image for the checked-out commit's first 7 characters | the image that builds and checks |
| `MODEL` | `openai/text-embedding-3-large` | the embedding model |
| `NEO4J_URI` | `bolt://localhost:7687` | the graph, as seen from the host's network |
| `MIN_FREE_GB` | `12` | free space `preflight` requires in `WORK` |
| `NEO4J_USERNAME`, `NEO4J_PASSWORD` | from the credential | `build` only; passed by name, never as arguments |
| `CHATBOT_ENV_FILE` | set by Jenkins on the job or folder | the server's chatbot `.env`; its `OPENAI_API_KEY` line only is read, by `preflight` (which refuses when the variable is unset, the file missing or unreadable, or the line absent or empty) and `build`, and passed to the container by name |
| `ACCEPT_DROP`, `ACCEPT_DROP_REASON` | the job's parameters | an accepted drop; passed to every call of the module by name |
| `STARTED_BY` (or `BUILD_USER_ID`) | the build's causes | who started the run, recorded with an accepted drop |

Exit status 0 on success; anything else fails the stage.

## The module in the image

`python -m data_generation.reactome.release_bundle <command> <embedding-id> [--report PATH]`

| command | does |
|---|---|
| `absent` | exits 0 if no object is at the bundle's key, 1 if one is, 2 if S3 will not say |
| `check` | the checks of research R7; writes the report; exits 1 on any failure; a drop named in `--accept-drop` (default `$ACCEPT_DROP`), with `--accept-drop-reason`, passes and is recorded |
| any, with an acceptance that has no reason, or names a collection the bundle lacks | exits 2 before asking S3 or opening anything |
| `publish` | `check`, then a conditional upload, then an anonymous read-back of its size |
