# Rebuilding the embeddings bundles

For a new Reactome release. Since spec 016 the bundles are built by the release
itself: a step of the release builds two bundles, the Reactome bundle from the
release's graph and the User Guide bundle from the guide's source files in the
website's repository, checks them, compares what the chatbot retrieves from them
with the previous release's, and publishes them to S3, from where dev, production
and anyone else install them. This document covers that step, what the release
server must provide for it, and how a server moves to the new bundles. The manual
sequence is kept at the end, for a one-off build.

## The release step

`Jenkinsfile`, at the repository root, run by the release's Jenkins as one of the
release's steps, after the graph database step. The release number comes from the
job's folder, as for the other release steps. Its parameters, all empty by default:

| parameter | meaning |
|---|---|
| `ACCEPT_DROP`, `ACCEPT_DROP_REASON` | a person's acceptance of a checked drop (below) |
| `WEBSITE_COMMIT` | the full website commit to read the User Guide at; empty: the website's `main` at the preflight, recorded in the bundle's manifest |

Its stages, each one run of `deploy/release/embeddings.sh`:

| stage | what it does | stops the run when |
|---|---|---|
| Check graph step | the graph database step succeeded for this release | it has not |
| Preflight | pulls the chatbot image for this commit; checks the disk; asks S3 whether each bundle is published; resolves the website commit | no image; too little disk; both bundles already published, or S3 will not say; a bad acceptance or `WEBSITE_COMMIT` |
| Build | `embeddings_manager make` in the image: the Reactome bundle from the server's graph; the User Guide bundle from the guide, fetched at the website commit by a git image | a build fails, the graph is of another release, or the guide cannot be fetched or read |
| Check | opens each bundle with the chatbot's own reader and checks it | a check fails (below) |
| Compare | captures what the retrievers return from each new bundle and from the previous release's, and compares them (below) | the new bundle cannot be searched; large changes only mark the run **unstable** |
| Publish | checks again, then uploads each bundle once, then reads it back anonymously | anything fails; a published bundle is never replaced |

A published bundle is left as it is and the other is still built, so a run for a
release whose Reactome bundle is out but whose User Guide bundle is not builds only
the User Guide; both published stops the run at the preflight.

Each run archives the check reports (`check-Release<N>.json` for Reactome,
`check-userguide-Release<N>.json`), the comparison (`compare-*.json`, and the
summaries `compare-*.txt`) and the bundles' `manifest.json`. The bundles stay in the
job's workspace, so a rerun after a failed publish reuses them instead of paying for
the embeddings again (the User Guide bundle only if built at the same website
commit); a build of the next release removes them.

Every program the step runs, runs in a container image: Python and the AWS client in
the chatbot's image, git in `alpine/git`. On the host the Jenkinsfile and the script
call only `docker`, `git` and the shell's standard utilities
(`tests/deploy/test_no_host_tools.py` holds them to it).

### The User Guide bundle

Built every run from the guide's MDX source in the website's public repository,
`projects/website-angular/content/documentation/`: `userguide.mdx`, the guide's
index page, and every page under `userguide/`. A shallow, sparse fetch of that one
commit, in the git image, copies them to the workspace; `make` then splits each page
at its headings into sections, each a document beginning with its address on the
site (`/documentation/userguide/<page>#<anchor>`, the anchor made as the website
makes it), the page title and the heading, so an answer can link to the section. The
manifest names the website commit and the pages. It is not read from the site, which
serves the guide as an application shell.

Its check: the manifest is a User Guide manifest of the bundle's release and model,
names a full website commit, lists the one collection `sections`, and the store
holds the documents it says; then the same comparison with the previous release's
count as the Reactome bundle (the Release 95 User Guide bundle has no manifest, so
that is noted, not compared).

### The checks

`python -m data_generation.reactome.release_bundle check`, run in the image, for the
Reactome bundle:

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

### Reading the comparison

The Compare stage fetches the previous release's published bundle of each kind
anonymously, runs `bin/retrieval_baseline capture` against it and against the new
bundle for a fixed set of questions (`tests/golden/questions.txt` for Reactome,
`tests/golden/userguide_questions.txt` for the guide), and `compare`. It costs a few
hundred short query embeddings: cents.

Start with `compare-Release<N>.txt` on the run's page: one block per bundle, with how
many retriever results changed and, per collection and retriever, how many came back
with different documents and how many only reordered. `compare-<kind>-Release<N>.json`
lists every change, per question, collection and retriever: what was returned before
and after, and what was lost and gained. Both captures are archived beside it.

There is no right answer, only a difference. A new release adds and revises
pathways, so changes are expected; what to look for is a question whose good results
were lost, or a collection where almost everything changed. More than half of the
results changed (`UNSTABLE_ABOVE`, 0.5) marks the run **unstable**, as does a previous
bundle that could not be fetched or searched; the bundles are still published, and
the unstable mark asks a person to read the comparison before dev and production
move. No previous bundle (the User Guide's before Release 99, say) is noted and not
compared. Captures from different bundle layouts are not compared either: the
summary says so.

### What the release server must provide

- **Docker**, and the chatbot image for the Jenkinsfile's commit: CI publishes one
  for every commit of main.
- **The graph**, reachable from the host's network at `bolt://localhost:7687`
  (`NEO4J_URI` overrides it), with the Jenkins credential `neo4jUsernamePassword`,
  the one the other release steps use.
- **The OpenAI key**, as the Jenkins secret-text credential
  `openai-embeddings-api-key`, holding that key and nothing else, for the Build and
  Compare stages. Not the chatbot's
  `.env` file: the Jenkins user would need to read all of it, and every Jenkins user
  would then reach the chatbot's other secrets.
- **S3 write access through the server's own role**: no AWS key is held by Jenkins.
  The role needs, on the embeddings prefix, `s3:PutObject` and `s3:GetObject`, and
  `s3:ListBucket` for that prefix (an `s3:prefix` condition limiting it to the
  embeddings prefix is enough). Without `ListBucket`, S3 answers a missing key
  with 403, and the preflight stops because it cannot tell "not published" from
  "not allowed".
- **GitHub**, reachable from a container, to read the website's public repository.
- **Disk**: `MIN_FREE_GB` (18 by default) free where the job's workspace is, for the
  image (1.5 GB), the Reactome bundle (3.4 GB for Release 95) and its archive
  (1.3 GB), the User Guide bundle and its archive (under 0.1 GB each), the previous
  release's bundles fetched for the comparison, and room for the stores to grow
  while being written.

Replacing a published bundle is a person's decision, made by deleting it from S3
first; the step has no option to overwrite.

### Accepting a drop

A collection with fewer than 95% of the previous release's documents fails the
check. When a person has looked at the drop and judged it right, they run the step
again (Build with Parameters) with `ACCEPT_DROP` naming the collections
(comma-separated, or `all`; the Reactome bundle's are `pathways`, `reactions` and
`entities`, the User Guide's `sections`) and `ACCEPT_DROP_REASON` saying why. The
finished bundles are reused, so nothing is paid for twice. The check then passes those collections, and its report records the
counts, the reason and who started the run (`accepted_drop`, and a note per
collection). An acceptance without a reason, or naming a collection the bundle does
not have, stops the run at the preflight. It covers that run only: nothing is stored
for the next.

## The release server's own chatbot

The step's last stage, `Install`, puts both of the release's published bundles into
the chatbot running on the server the step runs on (FR-018). It finds the chatbot
as the running containers of Compose project `reactome_chatbot` (`CHATBOT_PROJECT`)
that mount an embeddings folder at `/app/embeddings`, and uses their folder and their
image, so the bundles are installed as the image that will read them installs them.
One-off containers (`docker compose run`) are not counted. With free space checked
in the folder first (`MIN_INSTALL_FREE_GB`, 6), it works in that image, as root, in
three steps:

1. **Staged, while the chatbot runs.** A bundle already whole in the folder is kept,
   unless this run built and finished a bundle of that name whose manifest differs
   (a bundle published again, below). Any other is fetched from the public location
   into `.release-staging` in the folder, and checked to be the one this run built,
   if it built it.
2. **Swapped, with the chatbot stopped.** The bundles in use are noted; a copy being
   replaced is set aside as `<bundle>.before-install`; the staged bundles are moved
   in, and `embeddings/current` names them. Nothing the running chatbot has open is
   moved while it runs.
3. **Started, and asked.** Each container is asked for
   `GET <CHAINLIT_URI>/api/status` until both bundles report release N with documents
   (`STATUS_TIMEOUT`, 300 seconds); then what was set aside is removed.

What root wrote is given back to the folder's owner. The containers are the
chatbot's, not its database.

If the fetch fails, nothing is stopped and nothing changes. If the swap fails, a
container does not answer as above, or the run is aborted, the stage puts back
`embeddings/current` and any bundle it set aside, restarts the chatbot, and fails. A
`current.before-install` or `<bundle>.before-install` left by a run that was killed
outright stops the next install until a person puts it back or removes it. If there
is no chatbot running, or the containers mount two folders or run two images,
nothing is installed and the run is marked unstable: install by hand, as below. So
too with too little free space. Running the job again does not retry the install:
its preflight stops when both bundles are published.

A chatbot image older than the status endpoint (#347) answers it with the chat's
page: the bundles stay installed, the chatbot is up, and the run is marked unstable,
for a person to check an answer and move the server to a newer image.

The chat is down for the restart, about a minute. The old bundles stay in the
folder; retire one by hand once the new one is settled.

### Publishing a bundle again

A published bundle is never replaced by the step. When one must be (the User Guide
changed after the release's run, say), it is a person's decision, in three steps:
delete the bundle's object from the embeddings location with the release server's
role; run the job again, with `WEBSITE_COMMIT` for the guide; the preflight finds
that bundle unpublished and the other published, so the run builds, checks,
publishes and installs that one only. For the Reactome bundle, also remove
`embeddings-run/<model>/reactome/Release<N>` from the job's workspace first: a
finished bundle there is reused, not rebuilt. The release server's chatbot gets the
new bundle from the Install stage, as above. Dev and production install it by hand,
after moving their copy aside: `install` unpacks over a folder already there,
leaving the old bundle's files among the new, and under a chatbot that has them
open.

## Moving a server to the new bundles

The retrieval comparison was made by the release step, days before the switch: read
it there (above). The switch only installs the bundles and confirms the chatbot
serves them.

A server runs the chatbot from a pinned image with its `embeddings/` folder mounted
at `/app/embeddings` (`deploy/beta/README.md`). `embeddings/current` names the
bundles in use, and `install` writes it, one entry per kind. With `IMAGE` the image
the server runs and `N` the new release:

```bash
run() {
    docker run --rm -v "$PWD/embeddings:/app/embeddings" "$IMAGE" "$@"
}

run ./bin/embeddings_manager which          # note the bundles in use, for rollback
run ./bin/embeddings_manager install openai/text-embedding-3-large/reactome/ReleaseN
run ./bin/embeddings_manager install openai/text-embedding-3-large/userguide/ReleaseN
run ./bin/embeddings_manager which          # both name ReleaseN
```

Then restart the chatbot so it loads the new bundles, and run the answer sweep. The
website learns the bundle's release from the answer endpoint and drops answers it
cached against another release.

To confirm what the restarted chatbot serves, ask its status endpoint,
`GET <CHAINLIT_URI>/api/status` (`/chat/guest/api/status` on the guest app). It is
public, needs no human check or token, and calls no model:

```json
{"embeddings": {"reactome": {"release": 99, "documents": 123456},
                "userguide": {"release": 99, "documents": 789}}}
```

One entry per bundle the process loaded at startup: `release` from the bundle's
name, `documents` counted from its stores on disk. A bundle that cannot be read
has `error` (`missing`, `no store` or `unreadable`) in place of `documents`. The
answer is 200 when the `reactome` bundle is installed and holds documents, and 503
otherwise. Counts are cached for a minute.

Both bundles are on disk until the old one is removed: budget the new bundle's size
again before installing.

**Rollback**: `run ./bin/embeddings_manager use <the old id>` for each bundle, and
restart. Nothing is downloaded. Remove the old bundle (`embeddings_manager rm <id>`) only once the
release is settled.

## A one-off build by hand

For a build outside the release, the step's script runs anywhere with Docker:

```bash
deploy/release/embeddings.sh preflight 98   # asks S3, so it needs read access
NEO4J_USERNAME=... NEO4J_PASSWORD=... OPENAI_API_KEY=... \
    deploy/release/embeddings.sh build 98
deploy/release/embeddings.sh check 98
OPENAI_API_KEY=... deploy/release/embeddings.sh compare 98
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
key from `OPENAI_API_KEY`. The User Guide bundle needs no graph, only the guide's
pages and the commit they came from:

```bash
./bin/embeddings_manager make openai/text-embedding-3-large/userguide/Release98 \
    --guide-dir <a folder holding userguide.mdx and userguide/> \
    --website-commit <the full website commit>
```
 `./bin/embeddings_manager push` still uploads a bundle,
but without the checks and without refusing to replace one: publish with the step.

## A note on chromadb

The bundle is written and read through `langchain_chroma`. Both sit on chromadb,
which is pinned below 1.0 (see `pyproject.toml`): chromadb 1.x migrates a bundle's
sqlite in place on first open, which needs write access the container does not
have, and leaves a bundle only 1.x can read. The release step's check refuses to
open a bundle with chromadb 1.x for the same reason.
