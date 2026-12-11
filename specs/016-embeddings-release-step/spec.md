# Feature Specification: The embeddings bundle as a release step

**Feature Branch**: `spec016/embeddings-release-step`

**Created**: 2026-12-11

**Status**: Built in the repository (#333, #334, #335). Not yet run: the `[owner]`
and `[server]` tasks in `tasks.md` (the OpenAI credential, the role's S3 permissions,
the Jenkins job, the first run, the switch on dev and production) are open.

**Input**: Decision, 2026-12-11: "there should be a Jenkinsfile inside the
reactome_chatbot repo that we would run as a step in the release to do this." The
embeddings go to S3 so they can be pulled onto dev, production and anywhere else.
Settled the same day: the step runs on the release server's Jenkins, as one of the
release's steps, and it writes to S3 with that server's own AWS role, not with an
access key held by Jenkins.

## Context

React-to-Me answers from an embeddings bundle: a directory of Chroma stores, their
CSVs and a manifest, built from one release's graph database by
`./bin/embeddings_manager make` and shared through S3 by `push` and `pull`. Nobody
builds it as part of the release. Beta still serves the Release 95 bundle while the
website is on 98, because rebuilding meant a person finding the disk, a Neo4j
connection and S3 write access by hand (`deploy/rebuilding-embeddings.md` lists the
three gaps). Every release the chatbot falls one further behind.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - The release builds the bundle (Priority: P1)

The person running a release runs the embeddings step after the graph database step,
as they run the other steps. The step builds the bundle for that release from that
release's graph and leaves it, checked, in the step's workspace.

**Why this priority**: without a built bundle nothing else in this spec has anything
to publish.

**Independent Test**: run the step's build and check against a stubbed builder and
graph; the bundle the stub writes is found, checked and reported, and a bundle named
for one release but built from another is refused.

**Acceptance Scenarios**:

1. **Given** the graph database step for release N succeeded, **When** the embeddings
   step runs, **Then** it builds `openai/text-embedding-3-large/reactome/ReleaseN` from
   the release server's graph and archives the bundle's manifest and a check report
   on the run's page.
2. **Given** the graph step has not succeeded for release N, **When** the step runs,
   **Then** it stops before building anything.
3. **Given** the graph holds release M, not N, **When** the step builds, **Then** it
   fails before embedding anything (the builder already refuses a bundle named for one
   release and built from another).
4. **Given** an earlier run of the step for release N built and checked the bundle and
   then failed, **When** the step runs again, **Then** it reuses the finished bundle
   instead of paying for the embeddings a second time.

---

### User Story 2 - Nothing unfit is published (Priority: P1)

Before anything leaves the release server, the bundle is opened the way the chatbot
opens it and checked: every expected collection is there, none is empty, each store
holds the documents its manifest says, and the keyword index matches the vectors.

**Why this priority**: a bundle on S3 is what dev and production install. A broken
one would be pulled in good faith; the chatbot would then answer from it or refuse to
start.

**Independent Test**: build small bundles in a test (fake embeddings, no network) and
break each in one way; each is refused with a message naming what is wrong.

**Acceptance Scenarios**:

1. **Given** a bundle missing a collection, with an empty one, with a store whose
   count differs from its manifest, with a CSV changed since the build, with an
   unfinished-build marker, or with a manifest for another release or model, **When**
   it is checked, **Then** the check fails and says which.
2. **Given** the reader the chatbot uses is a version that would rewrite a bundle on
   opening it, **When** the check runs, **Then** it refuses before opening anything.
3. **Given** the previous release's bundle on S3 has a manifest, **When** a
   collection of the new bundle holds markedly fewer documents than the same
   collection there, **Then** the check fails and names the collection and both
   counts. A previous bundle without a manifest (older layout), or none at all, is
   reported and does not fail the check.

---

### User Story 3 - The bundle is published once (Priority: P1)

The checked bundle is uploaded to the public embeddings location, where `pull` and
`install` already look, and nothing already there is replaced.

**Why this priority**: this is what lets dev, production and anyone else install the
new release's bundle with the command they already use.

**Independent Test**: publish against a stubbed object store; an absent key is
written once and read back; a present key is refused before anything is built or
uploaded and again at the upload itself.

**Acceptance Scenarios**:

1. **Given** no bundle for release N on S3, **When** the step publishes, **Then** the
   bundle is uploaded under the same key `push` uses, and is then readable without
   credentials, at the size uploaded.
2. **Given** a bundle for release N already on S3, **When** the step starts, **Then**
   it stops before building, and says that replacing a published bundle is a person's
   decision, made by removing it first.
3. **Given** a bundle for release N appears on S3 while the step is building,
   **When** the step uploads, **Then** the upload is refused rather than replacing it.
4. **Given** the server's role cannot tell whether the key exists, or cannot write
   it, **When** the step runs, **Then** it fails and says so, rather than guessing.

---

### User Story 4 - Dev and production move to the new bundle (Priority: P2)

At the release switch, dev and then production install the new release's bundle from
S3, register it, restart the chatbot and check the answers, with the previous bundle
kept for a rollback.

**Why this priority**: the step's value is only realised when a server serves the
bundle, but this happens on servers, outside this repository; here it is recorded as
documented steps and tasks for the servers.

**Independent Test**: the documented steps, followed on dev, end with `which`
naming release N and the answer sweep passing.

**Acceptance Scenarios**:

1. **Given** the bundle for release N is on S3, **When** the documented switch is
   followed on a server, **Then** `./bin/embeddings_manager which` names release N
   and the chatbot answers.
2. **Given** the new bundle answers worse, **When** the documented rollback is
   followed, **Then** the previous bundle is served again without a download.

---

### Edge Cases

- Too little disk for the bundle, its archive and the image: the step stops before
  building, with the free and needed space in its message.
- A rerun after a failed push: the finished bundle is reused (Story 1, scenario 4).
- A rerun after a build that failed halfway: the unfinished bundle is rebuilt; the
  CSVs, once written whole, are reused, since they record the release they came from.
- Bundles of earlier releases left in the step's workspace are removed, so the
  workspace holds one release's bundle at most.
- The archive is larger than one upload can carry: the step fails and says so (see
  research R7).
- The job is aborted mid-build: the next run treats the bundle as unfinished.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The repository MUST contain a Jenkinsfile that runs as a step of the
  Reactome release: it takes the release number from the release's own job folder,
  as the other release steps do, and checks that the graph database step succeeded.
- **FR-002**: The Jenkinsfile MUST be thin: parameters, credentials by id, stages,
  and archiving only. Every check and every request is a script in this repository,
  which a stage runs on one line. It sends no mail and names no host, address,
  account, role or server path.
- **FR-003**: The step MUST build the bundle with the chatbot's own image, from the
  same commit as the scripts it runs, so the bundle is written by the code that will
  read it.
- **FR-004**: The step MUST read the graph through a connection given by Jenkins
  credentials, and the embedding key MUST be a Jenkins credential named by its id.
  Neither is written into a command line visible to other processes.
- **FR-005**: Before building, the step MUST refuse when a bundle for the release is
  already published, when it cannot tell whether one is, and when the disk has less
  free space than the build needs.
- **FR-006**: Before publishing, the step MUST check the bundle as in Story 2, and
  publishing MUST check it again itself, so an unchecked bundle cannot be published
  by running the publish step alone.
- **FR-007**: Publishing MUST write the bundle only if no object is at its key,
  enforced by the object store at the write, and MUST confirm afterwards that the
  bundle is readable without credentials.
- **FR-008**: The step MUST write to S3 with the release server's own AWS role,
  through the standard credential chain; Jenkins holds no AWS key for it.
- **FR-009**: Each run MUST archive the bundle's manifest and the check report, and
  nothing of the bundle's bulk.
- **FR-010**: The Jenkinsfile's structure MUST be held by a test in this repository's
  suite, and the scripts by tests that stub the builder, the graph and the object
  store: no test calls a paid service or writes to S3.
- **FR-011**: `deploy/rebuilding-embeddings.md` MUST describe the release step and
  the switch on a server (Story 4), replacing the manual sequence as the normal path.

### Key Entities

- **Bundle**: `<model>/reactome/Release<N>`, a directory of Chroma stores, their CSVs
  and `manifest.json` (spec 015). Its S3 key is that id under the public embeddings
  prefix, as one zip archive.
- **Check report**: what the check found, per collection: documents in the manifest,
  in the store and in the keyword index, and the previous release's count if known.
- **Step workspace**: the run's own folder on the release server, holding at most one
  release's bundle.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: From the graph step's success to a published, checked bundle takes one
  person pressing one button, with no other manual step.
- **SC-002**: A bundle for every release from the first run onwards is installable
  with `./bin/embeddings_manager install` on any machine, without credentials.
- **SC-003**: No published bundle is ever replaced by the step: a second run for the
  same release publishes nothing.
- **SC-004**: Each of the broken bundles in Story 2 is refused in the suite, and each
  check is seen failing before it is trusted.

## Clarifications

### Session 2026-12-11

- Q: Where does the build run? → A: On the release server's Jenkins, as one of the
  release's steps (user).
- Q: How does the step get S3 write access? → A: Through the release server's AWS
  role, the server's ambient credentials; no access key in Jenkins. Whether the role
  allows the write is a task for the server's owner (user).

### Open questions for the user

These are recorded with the assumption the work proceeds on; none blocks it.

1. **How large a drop fails the check?** Assumed: a collection with fewer than 95%
   of the previous release's documents fails. Reactome grows between releases, so a
   real drop is rare and worth a person's look; the threshold is one constant.
2. **Is the retrieval comparison a gate in the step, or at the switch?** Assumed: at
   the switch, on dev (Story 4). `bin/retrieval_baseline` needs both bundles installed
   and the OpenAI key, and its result is a difference for a person to read, not a
   pass or fail. The step's own gate is the cheaper count comparison (Story 2,
   scenario 3).
3. **Should the step also rebuild the user guide bundle?** Assumed: no. It is built
   from the user guide, not the graph, changes on its own schedule, and is at
   Release95 on beta. Only the Reactome bundle is built here.

## Assumptions

- The release server runs Docker and Jenkins with the release's shared library, and
  its graph database is reachable on the server itself, as for the other release
  steps that read the graph.
- The chatbot image for each commit of main is published by CI (`docker-push`), so
  the image for the Jenkinsfile's commit exists once that commit is on main.
- The embedding model stays `openai/text-embedding-3-large`, the model every
  published Reactome bundle uses.
- Bundle size: the Release 95 bundle is 1.3 GB as an archive and 3.4 GB on disk.
  The three-collection bundle is assumed to be of the same order until the first run
  measures it.
