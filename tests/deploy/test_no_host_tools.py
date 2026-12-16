"""FR-016: every program the release step runs, runs in a container image (T028).

The Jenkinsfile and deploy/release/embeddings.sh are glue: on the host they
call `docker`, `git` and the shell's standard utilities, nothing else. So
Python, pip, the AWS client, Node, Java or R called on the host is refused,
and so is any command not on the short list below: a new tool belongs in an
image, or, if it is a standard utility, on this list with a reason.

The script is read as the shell reads it, enough to find the words in command
position: quoted strings are taken out first (a single-quoted script is what a
container runs, `sh -c '...'`, and a double-quoted one is an argument), and the
rest is split at the shell's command separators. Arguments to `docker run`,
`python -m ...` among them, are arguments, not commands. Each rule is also
checked against a copy with a planted call, so a reader that finds nothing is
noticed.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/release/embeddings.sh"
JENKINSFILE = ROOT / "Jenkinsfile"

#: Never on the host (FR-016).
FORBIDDEN = {
    "python",
    "python3",
    "pip",
    "pip3",
    "poetry",
    "aws",
    "node",
    "npm",
    "npx",
    "java",
    "R",
    "Rscript",
}

#: What the host may run: Docker, git, the shell's own words and builtins, and
#: POSIX utilities.
ALLOWED = {
    "docker",
    "git",
    # the shell's words and builtins
    "if",
    "then",
    "else",
    "elif",
    "fi",
    "for",
    "in",
    "do",
    "done",
    "while",
    "until",
    "case",
    "esac",
    "set",
    "echo",
    "printf",
    "exit",
    "return",
    "continue",
    "break",
    "local",
    "export",
    "shift",
    "read",
    "trap",
    "cd",
    "test",
    "[",
    "[[",
    "true",
    "false",
    ":",
    "!",
    # POSIX utilities
    "awk",
    "cat",
    "chmod",
    "df",
    "dirname",
    "du",
    "find",
    "grep",
    "mkdir",
    "pwd",
    "rm",
    "tee",
}

#: Parameter expansions, arithmetic, redirections to a descriptor and regex
#: counts: never commands, though they hold separators.
EXPANSIONS = re.compile(r"\$\{[^}]*\}|\$\(\([^)]*\)\)|\d*>&\d+|&>|\{\d+(,\d*)?\}|\{\}")
#: Words after which the next word is the command: `if python ...` runs python.
LEADING = {
    "if",
    "then",
    "else",
    "elif",
    "do",
    "while",
    "until",
    "!",
    "exec",
    "command",
    "time",
}
SEPARATORS = re.compile(r";;|&&|\|\||[;|&\n(){}]|\$\(|`")


def without_quotes(text: str) -> str:
    """The script with its comments and quoted strings blanked out.

    `$(...)` inside double quotes is a command on the host, so it is kept,
    wrapped in separators of its own.
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            out.append(" ")
            i += 2
        elif c == "'":
            end = text.index("'", i + 1)
            out.append(" '' ")
            i = end + 1
        elif c == '"':
            j, depth, kept = i + 1, 0, []
            while depth or text[j] != '"':
                if text[j] == "\\":
                    j += 2
                    continue
                if text.startswith("$((", j):
                    j = text.index("))", j) + 2
                    continue
                if text.startswith("$(", j):
                    depth += 1
                    kept.append("\n")
                    j += 2
                    continue
                if depth and text[j] == ")":
                    depth -= 1
                    kept.append("\n")
                elif depth:
                    kept.append(text[j])
                j += 1
            out.append(' "" ' + "".join(kept))
            i = j + 1
        elif c == "#" and (i == 0 or text[i - 1] in " \t\n;"):
            end = text.find("\n", i)
            i = len(text) if end < 0 else end
        else:
            out.append(c)
            i += 1
    return "".join(out)


def commands(script: str) -> set[str]:
    """Every word the shell would run as a command."""
    found: set[str] = set()
    for part in SEPARATORS.split(EXPANSIONS.sub(' "" ', without_quotes(script))):
        words = part.split()
        while words and words[0] in LEADING:
            found.add(words.pop(0))
        # Assignments before a command (`NAME=value cmd`) are not the command.
        while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\+?=.*)?", words[0]):
            if "=" not in words[0]:
                break
            words.pop(0)
        if not words:
            continue
        word = words[0]
        # A case pattern (`preflight)`) has had its `)` taken as a separator,
        # and `--` ends run_image's options: neither runs anything.
        if word in ("--", "''", '""') or word.startswith(("-", "$", '"')):
            continue
        found.add(word)
    return found


def functions(script: str) -> set[str]:
    return set(re.findall(r"^\s*([a-z_][a-z0-9_]*)\(\)\s*\{", script, re.M))


def case_patterns(script: str) -> set[str]:
    return set(re.findall(r"^\s*([^\s()]+)\)\s", script, re.M))


def host_problems(script: str) -> list[str]:
    allowed = ALLOWED | functions(script) | case_patterns(script)
    out = []
    for word in sorted(commands(script)):
        name = word.rsplit("/", 1)[-1]
        if name in FORBIDDEN:
            out.append(f"{word} called on the host: run it in an image (FR-016)")
        elif name not in allowed and not name.startswith("build_"):
            out.append(f"{word}: not docker, git or a standard utility")
    return out


def jenkinsfile_problems(text: str) -> list[str]:
    out = []
    for step in re.findall(r"\bsh[\s(]+(?:script:\s*)?'([^']*)'", text):
        for word in re.findall(r"[A-Za-z0-9_./-]+", step):
            if word.rsplit("/", 1)[-1] in FORBIDDEN:
                out.append(f"{word} in a shell step: run it in an image (FR-016)")
    if re.search(r"\b(bat|powershell|pwsh)\s*[('\"]", text):
        out.append("a shell step of another kind")
    return out


def test_the_script_calls_only_docker_git_and_utilities() -> None:
    assert host_problems(SCRIPT.read_text()) == []


def test_the_jenkinsfile_runs_no_tool_on_the_host() -> None:
    assert jenkinsfile_problems(JENKINSFILE.read_text()) == []


def test_the_reader_finds_the_scripts_commands() -> None:
    """A reader that found nothing would pass every script."""
    found = commands(SCRIPT.read_text())
    assert {"docker", "git", "find", "awk", "mkdir", "run_image", "module"} <= found
    assert "python" not in found, "an argument of docker run is not a command"
    assert "sh" not in found, "a container's `sh -c` is an argument of docker run"


PLANTED = [
    ("python on its own line", "prepare_work() {", "prepare_work() {\n    python -c 1"),
    (
        "python3 after &&",
        "prepare_work() {",
        "prepare_work() {\n    true && python3 -V",
    ),
    (
        "pip in a pipeline",
        "prepare_work() {",
        "prepare_work() {\n    echo x | pip install y",
    ),
    ("aws in $(...)", "prepare_work() {", "prepare_work() {\n    x=$(aws s3 ls)"),
    (
        "aws in $(...) in quotes",
        "prepare_work() {",
        'prepare_work() {\n    echo "found $(aws s3 ls) here"',
    ),
    (
        "node after an assignment",
        "prepare_work() {",
        "prepare_work() {\n    A=1 node x.js",
    ),
    (
        "java after if",
        "prepare_work() {",
        "prepare_work() {\n    if java -version; then :; fi",
    ),
    ("R by path", "prepare_work() {", "prepare_work() {\n    /usr/bin/R -e 1"),
    ("an unknown tool", "prepare_work() {", "prepare_work() {\n    curl -s x"),
]


@pytest.mark.parametrize(("what", "old", "new"), PLANTED, ids=[p[0] for p in PLANTED])
def test_a_planted_host_call_is_refused(what: str, old: str, new: str) -> None:
    script = SCRIPT.read_text()
    assert old in script, f"the plant for {what} no longer applies"
    assert host_problems(script.replace(old, new, 1)), what


def test_a_tool_in_a_container_script_is_not_a_host_call() -> None:
    script = SCRIPT.read_text().replace(
        "prepare_work() {",
        "prepare_work() {\n    docker run --rm img sh -c 'python -V && aws s3 ls'",
        1,
    )
    assert host_problems(script) == []


@pytest.mark.parametrize(
    "tool", ["python3 -m x", "aws s3 cp a b", "node x.js", "pip install x"]
)
def test_a_planted_tool_in_the_jenkinsfile_is_refused(tool: str) -> None:
    text = JENKINSFILE.read_text()
    old = "sh 'deploy/release/embeddings.sh preflight \"$RELEASE\"'"
    assert old in text
    assert jenkinsfile_problems(text.replace(old, f"sh '{tool}'", 1))
