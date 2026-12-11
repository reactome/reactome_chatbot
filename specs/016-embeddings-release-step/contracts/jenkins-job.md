# Contract: the embeddings release step

The Jenkins job and the scripts it runs. `tests/deploy/test_jenkinsfile.py` reads this
file: every credential id the Jenkinsfile names must be in the table below, and the
stages must run in the order listed.

## The job

A pipeline job in the release's folder (`Releases/<N>/...`), loading `Jenkinsfile`
from main. It takes **no parameters**: the release number comes from the folder,
through the release's shared library (`utils.getReleaseVersion()`), as for the other
release steps.

## Credentials

| id | kind | used for |
|---|---|---|
| `neo4jUsernamePassword` | username and password | the release server's graph; the id the other release steps use |
| `openai-embeddings-api-key` | secret text | the embedding calls; new, to be created by the owner |

No AWS credential: S3 is written with the release server's own role (research R5).

## Stages, in order

| stage | runs | stops the run when |
|---|---|---|
| `Check graph step` | `utils.checkUpstreamBuildsSucceeded("GenerateGraphDatabase")`; sets `RELEASE` | the graph step has not succeeded |
| `Preflight` | `deploy/release/embeddings.sh preflight "$RELEASE"` | the image cannot be pulled; too little disk; the bundle is already published, or the role cannot tell |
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
| `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `OPENAI_API_KEY` | from the credentials | `build` only; passed by name, never as arguments |

Exit status 0 on success; anything else fails the stage.

## The module in the image

`python -m data_generation.reactome.release_bundle <command> <embedding-id> [--report PATH]`

| command | does |
|---|---|
| `absent` | exits 0 if no object is at the bundle's key, 1 if one is, 2 if S3 will not say |
| `check` | the checks of research R7; writes the report; exits 1 on any failure |
| `publish` | `check`, then a conditional upload, then an anonymous read-back of its size |
