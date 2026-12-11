# Implementation Plan: The embeddings bundle as a release step

**Branch**: `spec016/embeddings-release-step` | **Date**: 2026-12-11 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/016-embeddings-release-step/spec.md`

## Summary

A root `Jenkinsfile`, run by the release's Jenkins inside the release's folder, builds
the Reactome embeddings bundle for that release with the chatbot's own image, checks
it with the chatbot's own reader, and publishes it once to the public embeddings
prefix on S3 with the release server's role. The Jenkinsfile only orders the stages;
one host script (`deploy/release/embeddings.sh`) runs the image, and one Python
module inside it (`data_generation.reactome.release_bundle`) does the checks and the
upload. Decisions are in [research.md](research.md); the job's interface is
[contracts/jenkins-job.md](contracts/jenkins-job.md).

## Technical Context

**Language/Version**: Python 3.12 (the image's), Bash for the host script, declarative
Jenkins pipeline.

**Primary Dependencies**: what the image already has: chromadb <1.0, langchain_chroma,
boto3. Docker on the release server. The release's shared library
(`release-jenkins-utils`) for the release number and the upstream check.

**Storage**: the run's folder in the Jenkins workspace; S3 (the prefix
`bin/embeddings_manager` already uses).

**Testing**: pytest, in the existing suite. The Jenkinsfile by a structure test; the
host script with a stub `docker` on `PATH`; the Python module with small bundles
built from fake embeddings and a stubbed S3 client. No test calls OpenAI, Neo4j or S3.

**Target Platform**: the release server (Linux, Docker, Jenkins).

**Project Type**: release tooling inside an existing service repository.

**Performance Goals**: none beyond the build itself; the checks open the bundle once.

**Constraints**: no paid call or S3 write in any test; nothing internal (hosts, paths,
roles, accounts) in the repository; refuse rather than replace a published bundle.

**Scale/Scope**: one bundle per release, of the order of 1–2 GB archived.

## Constitution Check

- **I. Verify the path a user takes**: the check opens the bundle with the reader the
  chatbot uses (`read_manifest`, `collection_layouts`, `chroma_settings`,
  `load_keyword_documents`), not a parallel reader. The step is verified end to end
  on the release server by an [owner] task, the first real run.
- **II. Measure retrieval changes**: a new bundle changes what reaches the model. The
  step's gate is a count comparison; the retrieval comparison is a switch task on
  dev, where both bundles are installed (research R7).
- **III. Characterization tests**: unchanged behaviour of `embeddings_manager` (push,
  pull, constants) is kept; the move of its S3 constants is a move.
- **IV. Fail loudly**: every unknown (a 403 on the existence check, a chromadb that
  would migrate, a previous bundle that cannot be read) stops or is reported, never
  guessed.
- **V. Derive from the source of truth**: the S3 bucket and prefix move to one place
  both `embeddings_manager` and the step import; the collections come from
  `COLLECTIONS`, the release from the release folder and the graph.
- **VII. Parked is not dead**: Plant Reactome, UniProt and Alliance bundles are left
  as they are; only the Reactome bundle is built.

Passes; no violations to justify.

## Project Structure

### Documentation (this feature)

```text
specs/016-embeddings-release-step/
├── spec.md
├── plan.md
├── research.md
├── contracts/jenkins-job.md
├── checklists/requirements.md
└── tasks.md
```

### Source Code (repository root)

```text
Jenkinsfile                                   # the release step: stages only
deploy/release/embeddings.sh                  # host side: image, disk, docker run
deploy/rebuilding-embeddings.md               # the step, and the switch on a server
bin/embeddings_manager                        # S3 constants imported; Neo4j env defaults
src/util/embedding_environment.py             # S3_BUCKET, S3_PREFIX, moved here
src/data_generation/reactome/release_bundle.py  # absent / check / publish, in the image
tests/deploy/test_jenkinsfile.py              # the Jenkinsfile's structure
tests/deploy/test_embeddings_sh.py            # the host script, docker stubbed
tests/data_generation/test_release_bundle.py  # checks and publish, S3 stubbed
```

**Structure Decision**: the Jenkinsfile at the root, where the release looks for a
step's pipeline; the host script under `deploy/release/`, beside the other deployment
material; the Python in `data_generation.reactome`, next to the builder whose bundle
it checks, run with `python -m` as `bundle_generator` already is.
