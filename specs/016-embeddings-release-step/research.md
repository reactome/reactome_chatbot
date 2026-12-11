# Research: the embeddings bundle as a release step

Each decision below says what was chosen, why, and what else was weighed.

## R1. Follow the release's own Jenkinsfile conventions, kept thin

**Decision**: a `Jenkinsfile` at the repository root, as the other release-step
repositories have (`sbml-exporter`, `diagram-converter`, `search-indexer`). It uses
the release's shared library (`release-jenkins-utils`, loaded by the release Jenkins
as `org.reactome.release.jenkins.utilities.Utilities`) for exactly two things: the
release number, `utils.getReleaseVersion()`, which reads it from the job's
`Releases/<N>/` folder, and `utils.checkUpstreamBuildsSucceeded(...)`, which refuses
to run before the step it depends on. Everything else follows the thin style: one
repository script per shell step, credentials by id, archiving, no mail.

**Why**: the release runs its steps as jobs inside a per-release folder, and a step
learns its release from that folder, not from a parameter. A `RELEASE` parameter
would be one more thing to type and to get wrong, and would disagree with every other
step. The thin style keeps the logic in scripts that this repository's tests run;
Groovy in a Jenkinsfile cannot be tested here.

**Rejected**: a parameterised job (`RELEASE` string), as WebsiteAngular's release
pipeline has: right for a pipeline started by hand from main, wrong for a job that
lives in the release's folder. Inline `docker run` and `aws s3 cp` in the
Jenkinsfile, as `sbml-exporter` does: untestable and hard to read.

## R2. The upstream step is the graph database step

**Decision**: `utils.checkUpstreamBuildsSucceeded("GenerateGraphDatabase")`, the
same check `diagram-converter` makes. The bundle is built from the graph, so it can
start as soon as the graph exists; it does not depend on any file-generation step.

The graph's own release is checked as well, for free: the builder refuses a bundle
named `ReleaseN` whose CSVs came from a graph reporting another release
(`bundle_generator.check_release`), before anything is embedded.

## R3. Build with the chatbot's image for the same commit

**Decision**: the scripts run the bundle code inside
`reactome-chatbot:<first 7 characters of the checked-out commit>`, the image CI
publishes for every commit of main. The host needs Docker and nothing else.

**Why**: the bundle is then written by exactly the code, and the exact chromadb, that
the chatbot will read it with (constitution V). The release server needs no Python
toolchain, which the other release steps do not need either: they run their own
images. Seven characters, cut from the full hash, not `git rev-parse --short`, which
lengthens a hash when it is ambiguous and would then name an image that does not
exist.

**Consequence**: the Jenkinsfile's commit must be on main and its image pushed before
the step runs. The step checks the image can be pulled before doing anything else.

The image runs as its own unprivileged user, who cannot write into a Jenkins
workspace owned by another user. The script makes the run's folder writable by all
and the container writes with `umask 0000`, so Jenkins can always delete what the
container wrote, even after an aborted run. The folder is the step's own scratch;
nothing in it is secret (the manifest, CSVs and stores are what is published).

## R4. Neo4j and the OpenAI key

**Decision**: the graph is the release server's own Neo4j, reached as
`bolt://localhost:7687` from a container on the host's network (`--net=host`), with
the credential the other release steps use for it, `neo4jUsernamePassword`. The
OpenAI key is a new secret-text credential, `openai-embeddings-api-key` (an [owner]
task to create). Both reach the container as environment variables, never as
arguments: `embeddings_manager make` gains environment defaults for its Neo4j user
and password, the names `bundle_generator` already reads, and the OpenAI client reads
`OPENAI_API_KEY` itself.

**Why**: arguments are visible to every process on the host in `ps`. `NEO4J_URI` can
be overridden in the script's environment for a server whose graph is elsewhere.

## R5. S3 writes: the server's role, not a Jenkins credential

**Decision (user, 2026-12-11)**: the write uses the release server's instance role
through boto3's default credential chain, as `embeddings_manager push` already does.
Jenkins holds no AWS key for it. The container runs on the host's network, so it
reaches the instance metadata service as the host does (an IMDSv2 hop limit of 1 is
enough).

What the role needs, for the server's owner to check: on the embeddings prefix,
`s3:PutObject`; `s3:GetObject`; and `s3:ListBucket` on the bucket for that prefix.
Without `ListBucket`, S3 answers a missing key with 403 rather than 404, and the step
cannot tell "not published" from "not allowed" — so it stops (R6).

## R6. Refusing to overwrite

**Decision**: two guards. Before building, a `HEAD` on the bundle's key with the
role: 200 stops the run (already published), 404 lets it continue, and anything else
stops it ("cannot tell"). At the upload, a conditional write (`If-None-Match: *`),
so S3 itself refuses if an object appeared meanwhile.

**Why**: the first guard saves the embedding cost of a run that could never publish;
the second is the only one that is atomic. There is no force option: replacing a
published bundle is rare and a person's decision, made by deleting the object first,
and a bundle others may already have installed must not change under the same name.

**Consequence**: the archive goes up as one `PutObject`, since boto3's managed
(multipart) upload does not pass `If-None-Match`. One `PutObject` carries up to
5 GB; the Release 95 archive is 1.3 GB. A larger archive fails with a message, and
the remedy then is a multipart upload whose completion carries the condition, which
S3 also supports.

## R7. The checks before publishing

**Decision**: `python -m data_generation.reactome.release_bundle check <id>` in the
image, and `publish` runs the same check first. It:

1. refuses a chromadb of 1.0 or later: 1.x migrates a bundle's sqlite in place when
   it opens it, so opening would change the bundle being checked, and the result
   would be readable only by 1.x (`deploy/rebuilding-embeddings.md`);
2. reads the manifest with the chatbot's reader (`read_manifest`, which refuses an
   unfinished build), and requires its release and model to be the bundle's;
3. requires the manifest's collections to be exactly the collections defined
   (`COLLECTIONS`), and loads them with the chatbot's `collection_layouts`;
4. opens each store with the chatbot's settings (`chroma_settings()`, no embedding
   function, so nothing calls OpenAI) and requires its count to equal the manifest's,
   and more than zero;
5. loads each keyword index with the chatbot's `load_keyword_documents`, which
   refuses a CSV changed since the build, and requires the same count;
6. compares each collection's count with the previous release's manifest, read from
   inside the published archive with ranged requests (a few kilobytes, not the
   archive), anonymously. Fewer than 95% of the previous count fails the check. No
   previous bundle, or one without a manifest (the layout before spec 015, such as
   Release 95), is reported and passes.

The report is written to the run's folder and archived.

**Rejected as the gate**: `bin/retrieval_baseline compare`. It needs both bundles
installed (several gigabytes more on the release server), calls OpenAI for every
question, and its output is a difference for a person to read, not a pass or fail.
It belongs at the switch, on dev, where both bundles are installed anyway
(constitution II; task in Phase 5).

## R8. Rerunning a step

**Decision**: the run's folder is kept between runs. A bundle for this release with a
manifest and no unfinished marker is reused, not rebuilt; an unfinished one is built
again, reusing its CSVs (the builder already does, and checks their release). Bundles
of other releases are removed from the folder at the start of a build.

**Why**: embedding the whole graph costs money; a push that fails for a permission
must not cost it again.

## R9. Disk

**Decision**: the step stops before building when the run's folder has less than
`MIN_FREE_GB` free (default 12): the image (1.5 GB), the bundle (3.4 GB for
Release 95), its archive (1.3 GB) and room for the stores' sqlite to grow while being
written. The archive is deleted after the upload, whether it succeeded or not. The
first run's sizes are archived in the check report, so the figure can be revised.

## R10. How dev and production pick the bundle up

From `deploy/beta/README.md`: the chatbot runs from a pinned image with the host's
`embeddings/` folder mounted at `/app/embeddings`; `embeddings/current` names the
bundles in use, and `embeddings_manager install` (pull + use) writes it. So the switch
on a server is: `install` the new bundle (both bundles on disk for a while), capture a
retrieval baseline before and after and compare (constitution II), restart the
chatbot, run the answer sweep, and keep the old bundle until the release is settled.
Rollback is `embeddings_manager use <old id>` and a restart: no download. These are
server tasks ([server]); this repository documents them.

The answer endpoint tells its caller which release the bundle is
(`EmbeddingEnvironment.get_release`, read at start-up), and the caller drops answers
cached against another release, so the restart that switches the bundle is what
invalidates them.
