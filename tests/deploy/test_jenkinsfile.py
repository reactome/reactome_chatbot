"""The release step's Jenkinsfile, read for what must hold of it (spec 016, T011).

A pipeline cannot run in this repository's CI, and Jenkins' linter needs a Jenkins
server, so this reads the file's structure:

- thin: every shell step runs deploy/release/embeddings.sh, on one line, and the
  only Groovy is the shared library's two calls, who started the run, the
  credentials and the archive;
- the credential ids and parameters are the contract's, every parameter a string
  empty by default, and the stages run in the contract's order;
- no host, address, account or absolute path is written in it, and no mail is sent;
- nothing lets a failing step pass, but for one exact block in each of the Compare
  and Install stages: the script's exit 3 marks the run unstable, any other failure
  fails it;
- what is archived is the reports, the comparison and the manifests, never the
  bundles.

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
    r"""^'deploy/release/embeddings\.sh (preflight|build|check|compare|publish|install) """
    r""""\$RELEASE"'$"""
)

#: The one piece of logic the Compare stage (research R12) and the Install stage
#: may hold: exit 3 marks the run unstable, any other failure fails it. Matched
#: whole, then read as the plain step it wraps, so every other rule still applies
#: to it.
UNSTABLE_ON_3 = {"Compare": "compare", "Install": "install"}


def unstable_script(action: str) -> re.Pattern[str]:
    return re.compile(
        r"script\s*\{\s*"
        rf"def status = sh\(script: 'deploy/release/embeddings\.sh {action} "
        r"\"\$RELEASE\"', returnStatus: true\)\s*"
        r"if \(status == 3\) \{\s*unstable\('[^'\n]*'\)\s*"
        r"\} else if \(status != 0\) \{\s*"
        rf'error\("deploy/release/embeddings\.sh {action} exited \$\{{status\}}\."\)\s*'
        r"\}\s*\}"
    )


def plain_step(action: str) -> str:
    return f"""sh 'deploy/release/embeddings.sh {action} "$RELEASE"'"""


#: The shared library's calls and who started the run: the only Groovy a stage
#: may hold.
LIBRARY_CALLS = (
    "utils.checkUpstreamBuildsSucceeded('GenerateGraphDatabase')",
    "env.RELEASE = utils.getReleaseVersion()",
    "env.STARTED_BY = currentBuild.getBuildCauses()*.shortDescription.join('; ')",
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


def contract_parameters(contract: str) -> list[str]:
    section = contract.split("## Parameters", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"^\| `([^`]+)` \|", section, re.M)


def parameters_of(code: str) -> list[tuple[str, str, str]]:
    """Each parameter's kind, name and default, in the file's order."""
    match = re.search(r"\bparameters\s*\{(.*?)\n\s*\}", code, re.S)
    if match is None:
        return []
    return re.findall(
        r"^\s*(\w+)\(name:\s*'([^']*)',\s*defaultValue:\s*'([^']*)'",
        match.group(1),
        re.M,
    )


def contract_stages(contract: str) -> list[str]:
    section = contract.split("## Stages, in order", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"^\| `([^`]+)` \|", section, re.M)


def problems(text: str, contract: str) -> list[str]:
    """What is wrong with a Jenkinsfile, in words; none when it is right."""
    out: list[str] = []
    code = code_of(text)
    for stage, action in UNSTABLE_ON_3.items():
        body = dict(stages(code)).get(stage, "")
        wrapper = unstable_script(action)
        if wrapper.search(body):
            code = code.replace(body, wrapper.sub(plain_step(action), body, count=1), 1)

    # Parameters: the contract's, each a string, empty unless a person sets it.
    found_parameters = parameters_of(code)
    names_given = [name for _, name, _ in found_parameters]
    if names_given != contract_parameters(contract):
        out.append(f"parameters {names_given}, not the contract's")
    for kind, name, default in found_parameters:
        if kind != "string" or default != "":
            out.append(f"parameter {name}: a {kind} defaulting to {default!r}")
    if re.search(r"\bRELEASE\b", " ".join(names_given)):
        out.append("parameters: the release number comes from the job's folder")

    # Credentials: by literal id, each one the contract lists.
    listed = contract_credentials(contract)
    for found in re.findall(r"credentialsId:\s*(\S+?)[,)\s]", code):
        if not re.fullmatch(r"'[^']+'", found):
            out.append(f"a credential id that is not a literal: {found}")
        elif found.strip("'") not in listed:
            out.append(f"credential {found} is not in the contract")
    used = {
        found.strip("'") for found in re.findall(r"credentialsId:\s*('[^']+')", code)
    }
    for unused in sorted(listed - used):
        out.append(f"credential {unused} is in the contract and not used")

    # The OpenAI key is a credential holding only it (research R4): never a file
    # of the chatbot's, which would hand the job its other secrets too.
    if re.search(r"\.env\b|env-file|CHATBOT_ENV", code, re.I):
        out.append("a .env file named: the OpenAI key is a credential")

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
        ("currentBuild.result", r"\bcurrentBuild\.(result|currentResult)\b"),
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
    if archived != [
        "embeddings-run/*.json, embeddings-run/*.txt, embeddings-run/**/manifest.json"
    ]:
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
    assert contract_parameters(contract) == [
        "ACCEPT_DROP",
        "ACCEPT_DROP_REASON",
        "WEBSITE_COMMIT",
    ]
    assert contract_stages(contract) == [
        "Check graph step",
        "Preflight",
        "Build",
        "Check",
        "Compare",
        "Publish",
        "Install",
    ]


def test_each_action_of_the_script_runs(jenkinsfile: str) -> None:
    actions = re.findall(r"embeddings\.sh (\w+) \"\$RELEASE\"", code_of(jenkinsfile))
    assert actions == ["preflight", "build", "check", "compare", "publish", "install"]


def test_the_secrets_are_only_where_they_are_used(jenkinsfile: str) -> None:
    code = code_of(jenkinsfile)
    for name, body in stages(code):
        assert ("credentialsId" in body) == (name in ("Build", "Compare")), name


INSTALL_STATUS = (
    "def status = sh(script: 'deploy/release/embeddings.sh install \"$RELEASE\"', "
    "returnStatus: true)\n          "
)

#: (what, text replaced, its replacement, words the rule's problem contains)
BROKEN = [
    (
        "an unlisted parameter",
        "string(name: 'ACCEPT_DROP_REASON'",
        "string(name: 'RELEASE_NUMBER', defaultValue: '', description: 'x')\n"
        "    string(name: 'ACCEPT_DROP_REASON'",
        "parameters",
    ),
    (
        "the release as a parameter",
        "string(name: 'ACCEPT_DROP_REASON'",
        "string(name: 'RELEASE', defaultValue: '', description: 'x')\n"
        "    string(name: 'ACCEPT_DROP_REASON'",
        "the job's folder",
    ),
    (
        "a parameter with a default",
        "string(name: 'ACCEPT_DROP', defaultValue: ''",
        "string(name: 'ACCEPT_DROP', defaultValue: 'all'",
        "defaulting to 'all'",
    ),
    (
        "a parameter of another kind",
        "string(name: 'ACCEPT_DROP', defaultValue: ''",
        "booleanParam(name: 'ACCEPT_DROP', defaultValue: ''",
        "a booleanParam",
    ),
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
    (
        "the chatbot's .env",
        "disableConcurrentBuilds()",
        "disableConcurrentBuilds()\n    environment { CHATBOT_ENV_FILE = 'chatbot.env' }",
        "a .env file named",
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
    (
        "a result overwritten",
        "disableConcurrentBuilds()",
        "disableConcurrentBuilds()\n    currentBuild.result = 'SUCCESS'",
        "currentBuild.result",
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
        "every comparison failure unstable",
        "if (status == 3) {",
        "if (status != 0) {",
        "a failure let through",
    ),
    (
        "a comparison failure let through",
        "} else if (status != 0) {",
        "} else if (status == 99) {",
        "a failure let through",
    ),
    (
        "every install failure unstable",
        INSTALL_STATUS + "if (status == 3) {",
        INSTALL_STATUS + "if (status != 0) {",
        "a failure let through",
    ),
    (
        "unstable elsewhere",
        "sh 'deploy/release/embeddings.sh check \"$RELEASE\"'",
        "unstable('x')",
        "a failure let through",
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


def test_a_contract_credential_the_file_does_not_use_is_caught(
    jenkinsfile: str, contract: str
) -> None:
    dropped = jenkinsfile.replace(
        "'openai-embeddings-api-key'", "'neo4jUsernamePassword'"
    )
    assert any(
        "openai-embeddings-api-key is in the contract and not used" in problem
        for problem in problems(dropped, contract)
    )
