"""Reject Claude co-author trailers, including those brought in by a merge."""

import re
import subprocess
import sys


def is_claude(trailer: str) -> bool:
    name, _, address = trailer.casefold().partition("<")
    email = address.rstrip(">").strip()
    return (
        email in {"noreply@anthropic.com", "claude@anthropic.com"}
        or re.fullmatch(r"(?:\d+\+)?claude(?:\[bot\])?@users\.noreply\.github\.com", email) is not None
        or re.fullmatch(r"claude(?:\[bot\]|\s+(?:code|opus|sonnet|haiku|\d+)\b.*)?", name.strip()) is not None
    )


def main() -> int:
    # Ask Git to parse trailers so ordinary mentions in the message are ignored.
    fmt = "%H%x00%(trailers:key=Co-authored-by,valueonly,unfold,separator=%x00)"
    log = subprocess.check_output(["git", "log", f"--format={fmt}", "HEAD"])
    failed = False
    for line in log.decode(errors="replace").split("\n"):
        commit, *trailers = line.split("\0")
        if any(is_claude(value) for value in trailers):
            print(f"{commit}: remove the Claude Co-authored-by trailer and retain all human credits.", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
