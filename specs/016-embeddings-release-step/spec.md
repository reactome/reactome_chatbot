# Feature Specification: The embeddings bundle as a release step

**Feature Branch**: `spec016/embeddings-release-step`

**Created**: 2026-12-11

**Status**: Built in the repository (#333, #334, #335; the amendment in #337 to #344). Not yet run: the `[owner]`
and `[server]` tasks in `tasks.md` (the OpenAI credential, the role's S3 permissions,
the Jenkins job, the first run, the switch on dev and production) are open.
Amended 2026-12-12 (Stories 5 and 6, FR-012 to FR-017): the step also builds the User
Guide bundle, compares answer quality itself, and lets a person accept a checked drop.
Amended 2026-12-16 (FR-018): after publishing, the step installs the bundles into the
chatbot running on the server it runs on, and confirms that chatbot serves them.

**Input**: Decision, 2026-12-11: "there should be a Jenkinsfile inside the
reactome_chatbot repo that we would run as a step in the release to do this." The
embeddings go to S3 so they can be pulled onto dev, production and anywhere else.
Settled the same day: the step runs on the release server's Jenkins, as one of the
release's steps, and it writes to S3 with that server's own AWS role, not with an
access key held by Jenkins.

Amended 2026-12-12 by the user: the size check stays, but a person who has looked at
a drop can accept it; the answer-quality comparison and the size check belong in this
step, well before the website moves to dev or production, and not in the website's
release; and the step builds the User Guide's embeddings too, every run. Every tool
the step runs, runs in a container image; the Jenkinsfile and its script are glue.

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
4. **Given** a drop the check refused, and a person who has looked at it and judged
   it right, **When** the step is run again with the drop accepted and a reason given,
   **Then** the check passes that collection, and the report and the run's page
   record the counts, the reason and who started the run. Accepting a drop without a
   reason is refused, and an accepted drop covers only the release and collections it
   names.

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

At the release switch, dev and then production install the new release's bundles
from S3, register them, restart the chatbot and check that it answers, with the
previous bundles kept for a rollback. Answer quality was already compared by the step
(Story 6), so the switch only confirms the chatbot serves the new bundles.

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

### User Story 5 - The User Guide bundle comes from the guide on the site (Priority: P1)

Every run also builds the User Guide bundle for the release, from the User Guide's
own source files in the website's repository, checks it as the Reactome bundle is
checked, and publishes it beside it.

**Why this priority**: the User Guide bundle in use was built in September 2026 from
ten pages of the old site, before the guide was rewritten, so the chatbot answers
questions about the site from a guide that no longer matches it. The new site serves
the guide as an application shell, so scraping its pages yields almost nothing.

**Independent Test**: build the User Guide bundle in a test from a small folder of
guide source files with fake embeddings; every page and section becomes documents
with its title and address, and the bundle passes the check. A page missing, a guide
folder empty, or a source commit not recorded each fail with a message.

**Acceptance Scenarios**:

1. **Given** the website repository at a stated commit, **When** the step builds,
   **Then** `openai/text-embedding-3-large/userguide/ReleaseN` is built from the guide's
   source files at that commit, and its manifest names the commit.
2. **Given** a guide page split into sections by its headings, **When** it is loaded,
   **Then** each section is a document carrying the page title, the section heading and
   the page's address on the site, so an answer can link to it.
3. **Given** the User Guide bundle for release N is already published, **When** the
   step runs, **Then** only what is not yet published is built and published; neither
   bundle is ever replaced.

---

### User Story 6 - Answer quality is compared before anything is published (Priority: P1)

After both bundles pass their checks, the step compares what the chatbot's retrievers
return from the new bundles with what they return from the previous release's
published bundles, for a fixed set of questions, and archives the comparison for a
person to read, before publishing.

**Why this priority**: the comparison is the only measure of whether answers got
better or worse. Run in the step, it is read days before the website moves; run at the
switch, as first planned, a bad bundle is found only once a server serves it.

**Independent Test**: with stubbed retrievers, two bundles that return the same
documents give a comparison saying so; two that differ give one listing, per question
and collection, what was gained and lost. No paid service is called in the suite.

**Acceptance Scenarios**:

1. **Given** both new bundles checked, and the previous release's bundles on S3,
   **When** the step compares, **Then** it fetches the previous bundles without
   credentials, captures each retriever's results for both, and archives the
   comparison as JSON and as a short summary on the run's page.
2. **Given** no previous bundle for a collection, **When** the step compares, **Then**
   the comparison says so and the step goes on.
3. **Given** a comparison showing large changes, **When** the step finishes, **Then**
   the run is marked unstable for a person to read, not failed: the comparison has no
   right answer, only a difference. The size check stays the step's gate.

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
  credentials, and the embedding key MUST be a Jenkins secret-text credential named
  by its id, holding that key only: never a file of the chatbot's that holds other
  secrets. Neither is written into a command line visible to other processes.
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
- **FR-012**: A person MUST be able to accept a refused drop by running the step with
  the drop accepted and a reason; the reason, the counts and who started the run MUST
  be in the report and on the run's page. Without a reason, accepting is refused.
- **FR-013**: The step MUST build the User Guide bundle every run, from the guide's
  source files in the website's repository at a commit the run states (by default the
  repository's main at the time of the run), and record that commit in the bundle's
  manifest. It MUST NOT read the guide from a web page.
- **FR-014**: The User Guide bundle MUST be checked (FR-006) and published (FR-007)
  as the Reactome bundle is: never replacing a published one.
- **FR-015**: Before publishing, the step MUST compare the new bundles' retrieval
  results with the previous release's published bundles and archive the comparison.
  Large changes mark the run unstable; they do not fail it.
- **FR-016**: Every program the step runs (Python, the AWS client, any language
  runtime or service client) MUST run in a container image. The Jenkinsfile and
  `deploy/release/embeddings.sh` are glue: they call `docker`, `git` and the shell's
  standard utilities only. A test refuses `python`, `pip`, `aws`, `node`, `java` or
  `R` called on the host.
- **FR-017**: The disk check MUST count both bundles, their archives and the previous
  bundles fetched for the comparison.
- **FR-018**: After publishing, the step MUST install both of the release's bundles
  into the chatbot running on its own server, as `embeddings_manager install` does,
  with that chatbot's image; restart it; and confirm from its status endpoint that it
  serves them. If it does not, the step MUST put back the bundles it used before,
  restart it again and fail. No one chatbot running there (none, or containers
  mounting two folders or running two images) marks the run unstable; nothing is
  installed.

### Key Entities

- **Bundle**: `<model>/reactome/Release<N>`, a directory of Chroma stores, their CSVs
  and `manifest.json` (spec 015). Its S3 key is that id under the public embeddings
  prefix, as one zip archive.
- **Check report**: what the check found, per collection: documents in the manifest,
  in the store and in the keyword index, and the previous release's count if known.
- **Step workspace**: the run's own folder on the release server, holding at most one
  release's bundle of each kind, and the previous bundles while they are compared.
- **User Guide bundle**: `<model>/userguide/Release<N>`, built from the guide's source
  files; its manifest names the website commit they came from.
- **Comparison**: per question and collection, the documents each retriever returned
  from the previous bundle and the new one, and what was gained and lost.
- **Accepted drop**: the release, the collections, the reason and who started the
  run, recorded in the report.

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

### Session 2026-12-12

- Q: How large a drop fails the check? → A: Below 95% of the previous release's
  documents, as assumed; a person who has checked a drop can accept it (Story 2,
  scenario 4; FR-012) (user).
- Q: Is the retrieval comparison a gate in the step, or at the switch? → A: In this
  step, before publishing, well before the website moves; a report for a person, not
  a gate (Story 6; FR-015) (user).
- Q: Should the step also rebuild the User Guide bundle? → A: Yes, every run (Story 5;
  FR-013). Its source is the guide's files in the website's repository, since the new
  site serves the guide as an application shell (user; source settled from the
  release server's answers).
- Q: Where do the tools run? → A: In container images; the Jenkinsfile and its script
  are glue (FR-016) (user).
- Q: Could the step take the OpenAI key from the release server's chatbot `.env`
  instead of a credential? → A: No: the Jenkins user would need to read the whole
  file, exposing the chatbot's other secrets to every Jenkins user. The key stays the
  secret-text credential `openai-embeddings-api-key`, holding only the key (FR-004,
  research R4) (owner; the `.env` route, briefly built in #337, was undone).

### Session 2026-12-16

- Q: Should the step install the new bundles into the release server's chatbot, so a
  release's chat serves them without a person's switch? → A: Yes (FR-018). Release
  99's bundles were published, and the release server's chat served older ones until
  they were installed by hand on 16 Dec (user). Dev and production still move by
  hand (Story 4).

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
