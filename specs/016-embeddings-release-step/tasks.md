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
- [ ] T014 [server] Dev: install release N's bundle, capture `retrieval_baseline`
  before and after, compare, restart, answer sweep; keep the old bundle for rollback
- [ ] T015 [server] Production: the same after dev is accepted
- [ ] T016 [server] Retire an old bundle from a server once the new one is settled

## Phase 7: Owner and server set-up

- [ ] T017 [owner] Create the `openai-embeddings-api-key` secret-text credential in
  the release Jenkins
- [ ] T018 [owner] Confirm the release server's role allows, on the embeddings
  prefix, `s3:PutObject` and `s3:GetObject`, and `s3:ListBucket` for that prefix
  (research R5); without `ListBucket` the preflight stops on a 403
- [ ] T019 [owner] Create the pipeline job in the release's folder, loading
  `Jenkinsfile` from main, after the graph database step
- [ ] T020 [server] Confirm the release server has the free disk of research R9
  where the job's workspace is, and that containers on the host network reach
  Neo4j and the instance metadata service
- [ ] T021 [owner] The first real run; record the bundle's sizes and the time taken
  in research R9, and revise `MIN_FREE_GB` if needed

## Dependencies

T002 and T003 before T004–T009. T004 before T006 (publish runs the check). T008 before
T010 (the Jenkinsfile runs the script). T017–T020 before T021. T021 before T014.
