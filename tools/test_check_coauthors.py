"""Exercise the co-author check against real Git history."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CoauthorTests(unittest.TestCase):
    def test_only_flag_agent_trailers_even_in_earlier_commits(self):
        script = Path(__file__).resolve().with_name("check_coauthors.py")
        with tempfile.TemporaryDirectory() as repo:
            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Tester", "-c", "user.email=test@example.org",
                     "-c", "commit.gpgsign=false", *args], cwd=repo, text=True
                ).strip()

            def check():
                return subprocess.run([sys.executable, script], cwd=repo, capture_output=True, text=True)

            git("init", "-q")
            human = "Co-authored-by: Claude Shannon <human@example.org>"
            git("commit", "--allow-empty", "-m", "Mention Claude Code in prose", "-m", human)
            passed = check()
            self.assertEqual(passed.returncode, 0, passed.stderr)

            for credit in ("Claude Opus 5.6 <noreply@anthropic.com>", "Claude Code <bot@example.org>",
                           "Agent <123+claude@users.noreply.github.com>"):
                git("commit", "--allow-empty", "-m", "Change", "-m", f"{human}\ncO-aUTHORED-bY: {credit}")
            git("commit", "--allow-empty", "-m", "Unrelated tip")
            failed = check()
            self.assertEqual(failed.returncode, 1)
            self.assertEqual([line.split(":")[0] for line in failed.stderr.splitlines()],
                             git("rev-list", "HEAD~4..HEAD~1").splitlines())
