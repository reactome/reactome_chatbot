# Rebuilding the embeddings bundle

For a new Reactome release. Since spec 016 the bundle is built by the release
itself: a step of the release builds it from the release's graph, checks it, and
publishes it to S3, from where dev, production and anyone else install it. This
document covers that step, what the release server must provide for it, and how a
server moves to the new bundle. The manual sequence is kept at the end, for a
one-off build.

## The release step

`Jenkinsfile`, at the repository root, run by the release's Jenkins as one of the
release's steps, after the graph database step. The release number comes from the
job's folder, as for the other release steps. Its only parameters are a person's
acceptance of a checked drop (below), empty by default. Its stages, each one run of
`deploy/release/embeddings.sh`:

| stage | what it does | stops the run when |
|---|---|---|
| Check graph step | the graph database step succeeded for this release | it has not |
| Preflight | reads the OpenAI key from the server's chatbot `.env`; pulls the chatbot image for this commit; checks the disk; asks S3 whether the bundle is published | no key; no image; too little disk; already published, or S3 will not say |
| Build | `embeddings_manager make`, in the image, from the server's graph | the build fails, or the graph is of another release |
| Check | opens the bundle with the chatbot's own reader and checks it | a check fails (below) |
| Publish | checks again, then uploads once, then reads it back anonymously | anything fails; a published bundle is never replaced |

Each run archives the check report (`check-Release<N>.json`) and the bundle's
`manifest.json`. The bundle itself stays in the job's workspace, so a rerun after
a failed publish reuses it instead of paying for the embeddings again; a build of
the next release removes it.

### The checks

`python -m data_generation.reactome.release_bundle check`, run in the image:

- the chromadb doing the reading is below 1.0, as the chatbot's is (see the note on
  chromadb below);
- the manifest is there, the build finished, and its release and model are the
  bundle's;
- the collections are exactly `pathways`, `reactions` and `entities`;
- each store opens, is not empty, and holds the documents its manifest says;
- each keyword index loads, from a CSV unchanged since the build, with the same
  count;
- no collection has fewer than 95% of the documents the previous release's bundle
  had. The previous manifest is read from inside the published archive by a few
  small ranged reads. A previous bundle without a manifest (Release 95 and older),
  or none at all, is noted in the report and not compared.

The retrieval comparison is not part of the step: it needs both bundles installed
and the OpenAI key. It is done at the switch, below.

### What the release server must provide

- **Docker**, and the chatbot image for the Jenkinsfile's commit: CI publishes one
  for every commit of main.
- **The graph**, reachable from the host's network at `bolt://localhost:7687`
  (`NEO4J_URI` overrides it), with the Jenkins credential `neo4jUsernamePassword`,
  the one the other release steps use.
- **The OpenAI key**, from the release server's existing chatbot `.env` file. Its
  path is set in Jenkins, on the job or its folder, as the environment variable
  `CHATBOT_ENV_FILE`; it is never written in this repository. The script reads only
  that file's `OPENAI_API_KEY` line (a dotenv line; the last one wins), never echoes
  it, and passes it to the container by name; the file itself, which holds other
  secrets, is never mounted or handed to a container. The Jenkins user must be able
  to read it. The preflight stops when the variable is unset, the file is missing or
  unreadable, or the line is absent or empty.
- **S3 write access through the server's own role**: no AWS key is held by Jenkins.
  The role needs, on the embeddings prefix, `s3:PutObject` and `s3:GetObject`, and
  `s3:ListBucket` for that prefix. Without `ListBucket`, S3 answers a missing key
  with 403, and the preflight stops because it cannot tell "not published" from
  "not allowed".
- **Disk**: `MIN_FREE_GB` (12 by default) free where the job's workspace is, for the
  image (1.5 GB), the bundle (3.4 GB for Release 95), its archive (1.3 GB) and room
  for the stores to grow while being written.

Replacing a published bundle is a person's decision, made by deleting it from S3
first; the step has no option to overwrite.

### Accepting a drop

A collection with fewer than 95% of the previous release's documents fails the
check. When a person has looked at the drop and judged it right, they run the step
again with `ACCEPT_DROP` naming the collections (comma-separated, or `all`) and
`ACCEPT_DROP_REASON` saying why. The finished bundle is reused, so nothing is paid
for twice. The check then passes those collections, and its report records the
counts, the reason and who started the run (`accepted_drop`, and a note per
collection). An acceptance without a reason, or naming a collection the bundle does
not have, stops the run at the preflight. It covers that run only: nothing is stored
for the next.

## Moving a server to the new bundle

A server runs the chatbot from a pinned image with its `embeddings/` folder mounted
at `/app/embeddings` (`deploy/beta/README.md`). `embeddings/current` names the
bundles in use, and `install` writes it. With `IMAGE` the image the server runs,
`ENV_FILE` the environment file the chatbot runs with (`retrieval_baseline` needs
its `OPENAI_API_KEY`) and `N` the new release:

```bash
mkdir -m 777 -p baseline       # the image's user writes the captures here
run() {
    docker run --rm --env-file "$ENV_FILE" \
        -v "$PWD/embeddings:/app/embeddings" -v "$PWD/baseline:/baseline" \
        "$IMAGE" "$@"
}

run ./bin/embeddings_manager which          # note the bundle in use, for rollback
run ./bin/retrieval_baseline capture --out /baseline/before.json
run ./bin/embeddings_manager install openai/text-embedding-3-large/reactome/ReleaseN
run ./bin/retrieval_baseline capture --out /baseline/after.json
run ./bin/retrieval_baseline compare /baseline/before.json /baseline/after.json
```

Then restart the chatbot so it loads the new bundle, and run the answer sweep.
Expect the comparison to differ a good deal (that is the point), and read what
changed: constitution Article II. The website learns the bundle's release from the
answer endpoint and drops answers it cached against another release.

Both bundles are on disk until the old one is removed: budget the new bundle's size
again before installing.

**Rollback**: `run ./bin/embeddings_manager use <the old id>` and restart. Nothing
is downloaded. Remove the old bundle (`embeddings_manager rm <id>`) only once the
release is settled.

## A one-off build by hand

For a build outside the release, the step's script runs anywhere with Docker:

```bash
NEO4J_USERNAME=... NEO4J_PASSWORD=... OPENAI_API_KEY=... \
    deploy/release/embeddings.sh build 98
deploy/release/embeddings.sh check 98
```

Or with the repository's own environment, which is what the script runs in the
image:

```bash
NEO4J_URI=bolt://<host>:7687 NEO4J_USERNAME=<user> NEO4J_PASSWORD=<password> \
    ./bin/embeddings_manager make openai/text-embedding-3-large/reactome/Release98
PYTHONPATH=src python -m data_generation.reactome.release_bundle check \
    openai/text-embedding-3-large/reactome/Release98
```

`make` reads the Neo4j connection from `NEO4J_URI`, `NEO4J_USERNAME` and
`NEO4J_PASSWORD` (or `--neo4j-uri`, `--neo4j-username`, `--neo4j-password`), and the
key from `OPENAI_API_KEY`. `./bin/embeddings_manager push` still uploads a bundle,
but without the checks and without refusing to replace one: publish with the step.

## A note on chromadb

The bundle is written and read through `langchain_chroma`. Both sit on chromadb,
which is pinned below 1.0 (see `pyproject.toml`): chromadb 1.x migrates a bundle's
sqlite in place on first open, which needs write access the container does not
have, and leaves a bundle only 1.x can read. The release step's check refuses to
open a bundle with chromadb 1.x for the same reason.
