# Tasks: The embeddings bundle as a release step

**Input**: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md),
[contracts/jenkins-job.md](contracts/jenkins-job.md)

**Tests**: requested (FR-010). Each new check is seen failing before it is trusted:
the code it guards is broken on purpose, the test fails, the code is restored.

The pull request that completes a task ticks it here and adds its number.

Labels: **[owner]** needs the owner of the release Jenkins or the AWS account;
**[server]** is done on a server, not in this repository.

## Phase 1: Setup

- [x] T001 The spec, plan, research, contract and these tasks (`specs/016-embeddings-release-step/`) (#333)

## Phase 2: Foundational

- [x] T002 Move `S3_BUCKET` and `S3_PREFIX` from `bin/embeddings_manager` to
  `src/util/embedding_environment.py`, imported back by `embeddings_manager`
  (constitution V); a test pins the values, so the move changes nothing (#334)
- [x] T003 `embeddings_manager make`: `--neo4j-username` and `--neo4j-password`
  default to `NEO4J_USERNAME` and `NEO4J_PASSWORD`, the names `bundle_generator`
  already reads, so a password need not be an argument (research R4) (#334)

## Phase 3: User Story 2 - Nothing unfit is published (P1)

- [x] T004 [US2] `src/data_generation/reactome/release_bundle.py`, `check`: the six
  checks of research R7 and the report (#334)
- [x] T005 [US2] `tests/data_generation/test_release_bundle.py`: a good bundle built
  from fake embeddings passes; each broken one (a collection missing, empty, a count
  off, a CSV changed, unfinished, another release or model, chromadb 1.x, a drop
  against the previous manifest) fails with its reason; the previous manifest is read
  from a zip through ranged reads (#334)

## Phase 4: User Story 3 - The bundle is published once (P1)

- [x] T006 [US3] `release_bundle absent` and `publish`: existence by `HEAD` (200, 404,
  anything else), the archive as `push` makes it, a conditional `PutObject`, the
  anonymous read-back, the archive removed afterwards (research R6) (#334)
- [x] T007 [US3] Tests with a stubbed S3 client: absent/present/forbidden; publish
  refuses an unchecked bundle, a taken key (`PreconditionFailed`), an archive over
  5 GB, and a bundle not readable anonymously; the archive opens with `pull`'s layout (#334)

## Phase 5: User Story 1 - The release builds the bundle (P1)

- [x] T008 [US1] `deploy/release/embeddings.sh`: `preflight` (image, disk, `absent`),
  `build` (other releases' bundles removed, a finished bundle reused, `make` with
  secrets passed by name), `check`, `publish` (#335)
- [x] T009 [US1] `tests/deploy/test_embeddings_sh.py`: a stub `docker` on `PATH`
  records each call; secrets never appear in arguments; the image tag is the commit's
  first 7 characters; too little disk, a published bundle and a 403 stop `preflight`;
  a finished bundle is reused; an unfinished one is rebuilt (#335)
- [x] T010 [US1] `Jenkinsfile`: the contract's stages, credentials and archive (#335)
- [x] T011 [US1] `tests/deploy/test_jenkinsfile.py`: thin (each shell step one
  repository script), credential ids from the contract, stages in the contract's
  order, no host, address or absolute path, no mail, no failure let through (#335)
- [x] T012 [US1] `deploy/rebuilding-embeddings.md`: the release step as the normal
  path, what the server must provide, and the manual sequence kept for a one-off (#335)

## Phase 6: User Story 4 - Dev and production move to the new bundle (P2)

- [x] T013 [US4] The switch and rollback on a server, written in
  `deploy/rebuilding-embeddings.md` (research R10) (#335)
- [ ] T014 [server] Dev: install release N's bundles, restart, answer sweep; keep the
  old bundles for rollback (the retrieval comparison is the step's now, T027)
- [ ] T015 [server] Production: the same after dev is accepted
- [ ] T016 [server] Retire an old bundle from a server once the new one is settled

## Phase 7: Owner and server set-up

- [ ] T017 [owner] Create the `openai-embeddings-api-key` secret-text credential in
  the release Jenkins, holding the OpenAI key only (not the chatbot's `.env`)
- [ ] T018 [owner] Confirm the release server's role allows, on the embeddings
  prefix, `s3:PutObject` and `s3:GetObject`, and `s3:ListBucket` for that prefix
  (research R5); without `ListBucket` the preflight stops on a 403. A `ListBucket`
  limited by an `s3:prefix` condition to the embeddings prefix is enough: measured
  12 Dec, a missing key inside the prefix then reads 404 (research R6)
- [ ] T019 [owner] Create the pipeline job in the release's folder, loading
  `Jenkinsfile` from main, after the graph database step
- [ ] T020 [server] Confirm the release server has the free disk of research R9
  where the job's workspace is, and that containers on the host network reach
  Neo4j and the instance metadata service
- [ ] T021 [owner] The first real run; record the bundle's sizes and the time taken
  in research R9, and revise `MIN_FREE_GB` if needed

## Phase 8: Amendment of 2026-12-12 (Stories 5 and 6, FR-012 to FR-017)

- [x] T022 The amended spec, research R11–R13 and these tasks (#336)
- [x] T023 [US2] Accepting a drop: `release_bundle check` and `publish` take the
  accepted collections and a reason (research R13); the report records the counts,
  the reason and the run's starter; no reason, or a collection not in the bundle, is
  refused; `Jenkinsfile` parameters `ACCEPT_DROP` and `ACCEPT_DROP_REASON` passed to
  `deploy/release/embeddings.sh` by name; tests in `tests/data_generation/test_release_bundle.py`
  and `tests/deploy/` (#337)
- [x] T031 ~~The OpenAI key from the release server's chatbot `.env`~~ (#337),
  undone the same day by the owner's decision (FR-004, research R4): the key stays
  the `openai-embeddings-api-key` credential, and the Jenkinsfile test refuses a
  `.env` named in it (#339)
- [x] T024 [US5] `src/data_generation/userguide/mdx_loader.py`: front matter title,
  sections at headings of levels 2 to 4 (the guide uses all three: the ReactomeGSA
  page only level 4, the ORCID tutorial level 3 under one level 2), each with the page
  title, heading and site address, its anchor made as the website's `addAnchorIds.ts`
  makes it; components reduced to text, images to alt text; every page the guide's
  index links to must be there (research R11); tests from a small fixture folder of
  MDX pages (#338)
- [x] T025 [US5] `embeddings_manager make` for `userguide/Release<N>` from a guide
  folder and a website commit, recorded in the manifest; `release_bundle check`
  extended to the User Guide bundle's collection; tests with fake embeddings (#340)
- [x] T026 [US5] `deploy/release/embeddings.sh`: fetch the guide at `WEBSITE_COMMIT`
  (default: the website's main, resolved once and recorded) in a container; build,
  check and publish both bundles, each only if not yet published; the disk check
  counts both (FR-017); `Jenkinsfile` parameter `WEBSITE_COMMIT`; tests (#341)
- [x] T027 [US6] The comparison: `embeddings.sh compare` fetches the previous
  bundles anonymously, runs `bin/retrieval_baseline capture` for previous and new and
  `compare`, writes the summary; a `Compare` stage between `Check` and `Publish` that
  marks the run unstable over the threshold; archived; tests with stubbed retrievers
  and S3 (research R12) (#342)
- [x] T028 FR-016: a test in `tests/deploy/` refusing `python`, `pip`, `aws`, `node`,
  `java` or `R` called on the host by `Jenkinsfile` or `deploy/release/embeddings.sh`,
  seen failing on a planted call; also refuses any host command not docker, git or a standard
  utility (#343)
- [x] T029 `deploy/rebuilding-embeddings.md`: both bundles, accepting a drop, reading
  the comparison, the switch without its own comparison (#344)
- [x] T032 [US4] `GET <CHAINLIT_URI>/api/status` (`src/api/status.py`): each
  installed bundle's release and document count, read locally with no model call,
  an `error` per unreadable bundle, 503 without a usable `reactome` bundle; public,
  for the website's release checks to confirm the chat serves release N; tests in
  `tests/api/test_status_endpoint.py` and the captcha gate probe; documented in
  `deploy/rebuilding-embeddings.md` (#347)
- [x] T030 [owner] Publish `reactome/Release98` to S3 by the step's first run, or by
  hand from the release server's copy, so release 99's comparison has a previous bundle.
  Done by hand on 2026-12-16, after the first run: the release server's served copy
  (`openai/text-embedding-3-large`, schema 2), pushed in the `9e4bdda` image with the
  server's role; then `embeddings.sh compare 99` against the run's built bundle: 78/120
  results changed (65%), over `UNSTABLE_ABOVE`; 50 of them only reordered, the other 28
  sharing 92% of their documents on average. No `userguide/Release98` exists, so the
  User Guide was not compared (#348)

## Phase 9: Amendment of 2026-12-16 (FR-018)

- [x] T033 The `Install` stage: `deploy/release/embeddings.sh install` puts both of
  the release's published bundles into the chatbot running on the step's server,
  with its image and folder, restarts it and asks its status endpoint that it serves
  them; puts `embeddings/current` back and fails if not; unstable with no one
  chatbot; contract, spec, `deploy/rebuilding-embeddings.md`; tests in
  `tests/deploy/` (#349)
- [ ] T034 Install: a bundle published again replaces the copy already in the
  chatbot's folder (its manifest differs from one the run built and finished): the
  published one fetched into a staging folder while the chatbot runs and checked to
  be the built one, then swapped in with the chatbot stopped, the copy set aside and
  put back if the chatbot fails; what a killed run left stops the next install; the
  install's container scripts run for real in `tests/deploy/`, with a fake
  `embeddings_manager`; "Publishing a bundle again" in
  `deploy/rebuilding-embeddings.md`

## Dependencies

T002 and T003 before T004–T009. T004 before T006 (publish runs the check). T008 before
T010 (the Jenkinsfile runs the script). T017–T020 before T021. T021 before T014.
T023–T029 after T022; T024 before T025 before T026; T026 before T027. T030 before
release 99's first real run (T021).
