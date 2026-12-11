"""The release step's Jenkinsfile, read for what must hold of it (spec 016, T011).

A pipeline cannot run in this repository's CI, and Jenkins' linter needs a Jenkins
server, so this reads the file's structure:

- thin: every shell step runs deploy/release/embeddings.sh, on one line, and the
  only Groovy is the shared library's two calls, the credentials and the archive;
- the credential ids are the contract's, and the stages run in its order;
- no host, address, account or absolute path is written in it, and no mail is sent;
- nothing lets a failing step pass;
- what is archived is the report and the manifest, never the bundle.

The rules are checked against the real file, and each against a broken copy, so a
rule that cannot fail is noticed.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
JENKINSFILE = ROOT / "Jenkinsfile"
CONTRACT = ROOT / "specs/016-embeddings-release-step/contracts/jenkins-job.md"

STEP = re.compile(
    r"""^'deploy/release/embeddings\.sh (preflight|build|check|publish) "\$RELEASE"'$"""
)
#: The shared library's calls, the only Groovy a stage may hold.
LIBRARY_CALLS = (
    "utils.checkUpstreamBuildsSucceeded('GenerateGraphDatabase')",
    "env.RELEASE = utils.getReleaseVersion()",
)


def code_of(text: str) -> str:
    """The file without its comments: comments say what they like."""
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("//")
    )


def stages(code: str) -> list[tuple[str, str]]:
    """Each stage's name and body, in the file's order."""
    found = []
    for match in re.finditer(r"^\s*stage\('([^']+)'\)\s*\{", code, re.M):
        depth, end = 1, match.end()
        while end < len(code) and depth:
            depth += {"{": 1, "}": -1}.get(code[end], 0)
            end += 1
        found.append((match.group(1), code[match.end() : end - 1]))
    return found


def contract_credentials(contract: str) -> set[str]:
    section = contract.split("## Credentials", 1)[1].split("\n## ", 1)[0]
    return set(re.findall(r"^\| `([^`]+)` \|", section, re.M))


def contract_stages(contract: str) -> list[str]:
    section = contract.split("## Stages, in order", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"^\| `([^`]+)` \|", section, re.M)


def problems(text: str, contract: str) -> list[str]:
    """What is wrong with a Jenkinsfile, in words; none when it is right."""
    out: list[str] = []
    code = code_of(text)

    if re.search(r"\bparameters\s*\{", code):
        out.append("parameters: the release number comes from the job's folder")

    # Credentials: by literal id, each one the contract lists.
    listed = contract_credentials(contract)
    for found in re.findall(r"credentialsId:\s*(\S+?)[,)\s]", code):
        if not re.fullmatch(r"'[^']+'", found):
            out.append(f"a credential id that is not a literal: {found}")
        elif found.strip("'") not in listed:
            out.append(f"credential {found} is not in the contract")

    # Stages: the contract's, in its order.
    names = [name for name, _ in stages(code)]
    wanted = contract_stages(contract)
    if names != wanted:
        out.append(f"stages {names}, not the contract's {wanted}")

    # Thin: every shell step the script, on one line, single-quoted.
    steps = re.findall(r"^\s*sh\s+(.*)$", code, re.M)
    if not steps:
        out.append("no shell step")
    for step in steps:
        if not STEP.match(step.strip()):
            out.append(f"a shell step that is not one run of the script: {step}")
    if re.search(r"\b(sh|bat|powershell)\s*\(", code) or "'''" in code or '"""' in code:
        out.append("a shell step in another form than one quoted line")
    if not (ROOT / "deploy/release/embeddings.sh").is_file():
        out.append("deploy/release/embeddings.sh does not exist")

    # The only Groovy: the shared library's two calls, in the first stage.
    for name, body in stages(code):
        for block in re.findall(r"\bscript\s*\{(.*?)\n\s*\}", body, re.S):
            lines = [line.strip() for line in block.strip().splitlines()]
            if name != "Check graph step" or tuple(lines) != LIBRARY_CALLS:
                out.append(f"logic in the Jenkinsfile, in stage {name}: {lines}")
    for word in ("for (", "while (", ".each", "readFile", "writeFile", "httpRequest"):
        if word in code:
            out.append(f"logic in the Jenkinsfile: {word}")

    # No mail: a run's result is on its Jenkins page.
    if re.search(r"\b(mail|emailext|sendEmail\w*)\b", code):
        out.append("mail sent")

    # Nothing lets a failing step pass.
    for form, pattern in (
        ("catchError", r"\bcatchError\b"),
        ("warnError", r"\bwarnError\b"),
        ("try", r"\btry\s*\{"),
        ("unstable", r"\bunstable\s*\("),
        ("returnStatus", r"\breturnStatus\b"),
        ("|| true", r"\|\|\s*true"),
        ("currentBuild", r"\bcurrentBuild\b"),
        ("propagate: false", r"\bpropagate:\s*false"),
    ):
        if re.search(pattern, code):
            out.append(f"a failure let through: {form}")

    # Nothing of a server's.
    for literal in re.findall(r"'([^'\n]*)'|\"([^\"\n]*)\"", code):
        value = literal[0] or literal[1]
        if re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b", value):
            out.append(f"an address: {value}")
        if re.search(
            r"\b[a-z0-9-]+(\.[a-z0-9-]+)*\."
            r"(org|com|net|io|uk|de|eu|dev|app|cloud|edu|ac|aws|internal|local)\b",
            value,
            re.I,
        ):
            out.append(f"a host: {value}")
        if re.search(r"s3://|arn:aws|\b[a-z_][a-z0-9_-]*@[a-z0-9.-]+", value, re.I):
            out.append(f"a place: {value}")
        if re.search(r"(^|[\s\"'=])/[a-z]", value):
            out.append(f"an absolute path: {value}")

    # The archive: the report and the manifest, never the bundle's bulk.
    archived = re.findall(r"archiveArtifacts\s+artifacts:\s*'([^']*)'", code)
    if archived != ["embeddings-run/*.json, embeddings-run/**/manifest.json"]:
        out.append(f"archives {archived}, not the report and the manifest")
    return out


@pytest.fixture(scope="module")
def jenkinsfile() -> str:
    return JENKINSFILE.read_text()


@pytest.fixture(scope="module")
def contract() -> str:
    return CONTRACT.read_text()


def test_the_jenkinsfile_holds_to_its_rules(jenkinsfile: str, contract: str) -> None:
    assert problems(jenkinsfile, contract) == []


def test_the_contract_is_read(contract: str) -> None:
    """A parser that finds nothing would make every comparison pass."""
    assert contract_credentials(contract) == {
        "neo4jUsernamePassword",
        "openai-embeddings-api-key",
    }
    assert contract_stages(contract) == [
        "Check graph step",
        "Preflight",
        "Build",
        "Check",
        "Publish",
    ]


def test_each_action_of_the_script_runs(jenkinsfile: str) -> None:
    actions = re.findall(r"embeddings\.sh (\w+) ", code_of(jenkinsfile))
    assert actions == ["preflight", "build", "check", "publish"]


def test_the_secrets_are_only_where_they_are_used(jenkinsfile: str) -> None:
    code = code_of(jenkinsfile)
    for name, body in stages(code):
        assert ("credentialsId" in body) == (name == "Build"), name


#: (what, text replaced, its replacement, words the rule's problem contains)
BROKEN = [
    ("a parameter", "pipeline {", "pipeline {\n  parameters { }", "parameters"),
    (
        "an unlisted credential",
        "'openai-embeddings-api-key'",
        "'some-other-key'",
        "not in the contract",
    ),
    (
        "a credential by variable",
        "'neo4jUsernamePassword'",
        "NEO4J_ID",
        "not a literal",
    ),
    ("stages renamed", "stage('Check') {", "stage('Checks') {", "stages"),
    (
        "stages reordered",
        "stage('Preflight')",
        "stage('Build')",
        "stages",
    ),
    (
        "inline shell",
        "sh 'deploy/release/embeddings.sh check \"$RELEASE\"'",
        "sh 'docker run --rm image check'",
        "not one run of the script",
    ),
    (
        "a second command",
        "sh 'deploy/release/embeddings.sh check \"$RELEASE\"'",
        "sh 'deploy/release/embeddings.sh check \"$RELEASE\" && rm -rf x'",
        "not one run of the script",
    ),
    (
        "a multi-line shell step",
        "sh 'deploy/release/embeddings.sh check \"$RELEASE\"'",
        'sh """deploy/release/embeddings.sh check "$RELEASE""""',
        "another form",
    ),
    (
        "Groovy logic",
        "env.RELEASE = utils.getReleaseVersion()",
        "env.RELEASE = utils.getReleaseVersion()\n          def x = 1",
        "logic in the Jenkinsfile",
    ),
    (
        "a file read",
        "disableConcurrentBuilds()",
        "disableConcurrentBuilds()\n    readFile",
        "logic in the Jenkinsfile",
    ),
    (
        "mail",
        "always {",
        "always {\n      mail to: 'team', subject: 'x', body: 'y'",
        "mail sent",
    ),
    (
        "a failure let through",
        "disableConcurrentBuilds()",
        "disableConcurrentBuilds()\n    catchError",
        "catchError",
    ),
    ("a host", "'GenerateGraphDatabase'", "'graph.example.org'", "a host"),
    ("an address", "'GenerateGraphDatabase'", "'10.0.0.1'", "an address"),
    ("a bucket", "'GenerateGraphDatabase'", "'s3://bucket/x'", "a place"),
    (
        "an absolute path",
        "'GenerateGraphDatabase'",
        "'/srv/graph'",
        "an absolute path",
    ),
    (
        "the bundle archived",
        "embeddings-run/**/manifest.json",
        "embeddings-run/**",
        "archives",
    ),
]


@pytest.mark.parametrize(
    ("what", "old", "new", "expected"), BROKEN, ids=[b[0] for b in BROKEN]
)
def test_each_rule_catches_a_broken_copy(
    jenkinsfile: str, contract: str, what: str, old: str, new: str, expected: str
) -> None:
    assert old in jenkinsfile, f"the mutation for {what} no longer applies"
    found = problems(jenkinsfile.replace(old, new, 1), contract)
    assert any(expected in problem for problem in found), (what, found)
