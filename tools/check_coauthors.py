"""Reject AI coding agent co-authors, including those brought in by a merge."""

import re
import subprocess
import sys


# Match complete identities. A human contributor may share a first name with
# an agent or work at the company that makes it.
AGENT_NAMES = {
    "ai", "aider", "amazon q", "amazon q developer", "amp", "amp code", "ampcode",
    "anthropic claude", "antigravity", "augment code", "auggie", "chatgpt", "claude",
    "claude code", "cline", "coderabbit", "codex", "copilot", "copilot swe agent",
    "cursor", "cursor agent", "cursoragent",
    "devin", "devin ai", "devin ai integration", "factory droid", "gemini", "gemini cli",
    "gemini code assist", "github copilot", "google antigravity", "google jules",
    "google gemini", "google labs jules", "jules", "kimi code", "kiro", "llm", "mistral vibe",
    "openai chatgpt", "openai codex", "opencode", "openhands",
    "qwen code", "replit agent", "roo code", "roocode", "sourcegraph cody", "t3 code",
    "t3code", "windsurf", "windsurf cascade",
}
AGENT_EMAILS = {
    "noreply@anthropic.com", "claude@anthropic.com", "codex@openai.com", "noreply@openai.com",
    "copilot@github.com", "cursoragent@cursor.com", "noreply@cursor.com",
    "devin@cognition.ai", "devin@devin.ai", "jules@google.com", "amp@ampcode.com",
}
AGENT_ROLE = re.compile(
    r"\b(?:(?:ai|llm) (?:coding |code |programming |software )?(?:agent|assistant|copilot)"
    r"|coding (?:agent|assistant))\b"
)
MODEL = re.compile(
    r"(?:anthropic )?claude (?:code|opus|sonnet|haiku|\d+)\b"
    r"|(?:openai )?(?:gpt \d|codex \d)|(?:google )?gemini \d"
)


def agent_identity(value: str) -> bool:
    label = re.sub(r"[\s._-]+", " ", value.removesuffix("[bot]")).strip()
    if value.endswith("[bot]") and label.endswith(" agent"):
        return True
    base = re.sub(r" (?:cli|agent|assistant|chat)$", "", label)
    return label in AGENT_NAMES or base in AGENT_NAMES or bool(AGENT_ROLE.search(label) or MODEL.match(label))


def is_ai_coauthor(trailer: str) -> bool:
    name, _, address = trailer.casefold().partition("<")
    email = address.partition(">")[0].strip()
    if email in AGENT_EMAILS or agent_identity(name.strip().strip('"')):
        return True

    # GitHub noreply addresses can carry a numeric account ID before the login.
    login, _, domain = email.partition("@")
    if domain == "users.noreply.github.com":
        login = re.sub(r"^\d+\+", "", login)
        return agent_identity(login)
    return False


def main() -> int:
    # Ask Git to parse trailers so ordinary mentions in the message are ignored.
    fmt = "%H%x00%(trailers:key=Co-authored-by,valueonly,unfold,separator=%x00)"
    log = subprocess.check_output(["git", "log", f"--format={fmt}", "HEAD"])
    failed = False
    for line in log.decode(errors="replace").split("\n"):
        commit, *trailers = line.split("\0")
        if any(is_ai_coauthor(value) for value in trailers):
            print(f"{commit}: remove AI coding agent Co-authored-by trailers and keep human credits.", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
