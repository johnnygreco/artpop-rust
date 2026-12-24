"""Exercise the co-author check against real Git history."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_coauthors import is_ai_coauthor


class CoauthorTests(unittest.TestCase):
    def test_agent_identities(self):
        for credit in (
            "Claude Opus 5.6 <agent@example.org>",
            "Claude[bot] <bot@example.org>",
            "CoPilot <agent@example.org>",
            "OpenAI Codex CLI <agent@example.org>",
            "GPT-5.3-Codex <agent@example.org>",
            "Cursor Agent <agent@example.org>",
            "Gemini Code Assist <agent@example.org>",
            "Devin AI <agent@example.org>",
            "T3 Code <agent@example.org>",
            "Autocomplete <cursoragent@cursor.com>",
            "Assistant <CODEX@openai.com>",
            "Assistant <123+copilot-swe-agent[bot]@users.noreply.github.com>",
            "Assistant <gemini-code-assist[bot]@users.noreply.github.com>",
            "Assistant <987+claude[bot]@users.noreply.github.com>",
            "New Tool (AI Coding Assistant) <tool@example.org>",
            "future-coding-agent[bot] <tool@example.org>",
            "Tool <987+unlisted-agent[bot]@users.noreply.github.com>",
            "Tool <123+new-llm-agent[bot]@users.noreply.github.com>",
        ):
            with self.subTest(credit=credit):
                self.assertTrue(is_ai_coauthor(credit))

    def test_human_credits_and_unrelated_automation(self):
        for credit in (
            "Claude Shannon <claude@example.org>",
            "Jules Verne <123+jules-verne@users.noreply.github.com>",
            "Devin Smith <devin@openai.com>",
            "Alex Example <alex@anthropic.com>",
            "Ai Tanaka <ai@example.org>",
            "Alex Smith (AI Engineer) <alex@example.org>",
            "Contributor <123+copilot-fan@users.noreply.github.com>",
            "dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
        ):
            with self.subTest(credit=credit):
                self.assertFalse(is_ai_coauthor(credit))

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
            git("commit", "--allow-empty", "-m", "Discuss Claude Code and Codex", "-m", human)
            passed = check()
            self.assertEqual(passed.returncode, 0, passed.stderr)

            for credit in ("Claude Opus 5.6 <noreply@anthropic.com>", "GitHub Copilot <bot@example.org>",
                           "Agent <123+claude@users.noreply.github.com>", "New AI\n Coding Agent <bot@example.org>"):
                git("commit", "--allow-empty", "-m", "Change", "-m", f"{human}\ncO-aUTHORED-bY: {credit}")
            git("commit", "--allow-empty", "-m", "Unrelated tip")
            failed = check()
            self.assertEqual(failed.returncode, 1)
            self.assertEqual([line.split(":")[0] for line in failed.stderr.splitlines()],
                             git("rev-list", "HEAD~5..HEAD~1").splitlines())
            self.assertIn("keep human credits", failed.stderr)
