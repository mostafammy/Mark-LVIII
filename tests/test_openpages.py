"""Unit tests for core.openpages browser URL extraction."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core.openpages as openpages


def _completed(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["osascript"], returncode=returncode, stdout=stdout, stderr=""
    )


class OpenPagesDarwinTests(unittest.TestCase):
    def test_darwin_open_addresses_reads_safari_url(self) -> None:
        responses = [
            _completed("Safari\n"),
            _completed("https://developer.apple.com/documentation\n"),
        ]

        with patch("core.openpages.sys.platform", "darwin"), \
             patch("subprocess.run", side_effect=responses) as run_mock:
            urls = openpages.open_addresses(may_copy=True)

        self.assertEqual(urls, ["https://developer.apple.com/documentation"])
        self.assertEqual(run_mock.call_count, 2)
        first_cmd = run_mock.call_args_list[0].args[0]
        second_cmd = run_mock.call_args_list[1].args[0]
        self.assertEqual(first_cmd[0:2], ["osascript", "-e"])
        self.assertIn("System Events", first_cmd[2])
        self.assertIn("frontmost is true", first_cmd[2])
        self.assertEqual(second_cmd[0:2], ["osascript", "-e"])
        self.assertIn('tell application "Safari"', second_cmd[2])
        self.assertIn("URL of front document", second_cmd[2])
        self.assertEqual(run_mock.call_args_list[1].kwargs.get("timeout"), 2.0)

    def test_darwin_open_addresses_reads_chromium_browsers(self) -> None:
        browsers = (
            "Google Chrome",
            "Arc",
            "Brave Browser",
            "Microsoft Edge",
            "Chromium",
            "Vivaldi",
            "Opera",
        )
        for browser in browsers:
            with self.subTest(browser=browser):
                responses = [
                    _completed(f"{browser}\n"),
                    _completed("https://example.com/page?q=1\n"),
                ]
                with patch("core.openpages.sys.platform", "darwin"), \
                     patch("subprocess.run", side_effect=responses) as run_mock:
                    urls = openpages.open_addresses(budget_s=1.25, may_copy=True)

                self.assertEqual(urls, ["https://example.com/page?q=1"])
                self.assertEqual(run_mock.call_count, 2)
                second_cmd = run_mock.call_args_list[1].args[0]
                self.assertIn(f'tell application "{browser}"', second_cmd[2])
                self.assertIn("URL of active tab of front window", second_cmd[2])
                self.assertEqual(run_mock.call_args_list[1].kwargs.get("timeout"), 1.25)

    def test_darwin_open_addresses_returns_empty_for_non_browser(self) -> None:
        with patch("core.openpages.sys.platform", "darwin"), \
             patch("subprocess.run", return_value=_completed("Terminal\n")) as run_mock:
            urls = openpages.open_addresses(may_copy=True)

        self.assertEqual(urls, [])
        run_mock.assert_called_once()

    def test_darwin_open_addresses_respects_may_copy_false(self) -> None:
        with patch("core.openpages.sys.platform", "darwin"), \
             patch("subprocess.run") as run_mock:
            urls = openpages.open_addresses(may_copy=False)

        self.assertEqual(urls, [])
        run_mock.assert_not_called()

    def test_darwin_filters_invalid_or_internal_urls(self) -> None:
        for raw_url in ("chrome://settings", "about:blank", "file:///etc/passwd", "missing value", ""):
            with self.subTest(raw_url=raw_url):
                responses = [
                    _completed("Google Chrome\n"),
                    _completed(f"{raw_url}\n"),
                ]
                with patch("core.openpages.sys.platform", "darwin"), \
                     patch("subprocess.run", side_effect=responses):
                    urls = openpages.open_addresses(may_copy=True)
                self.assertEqual(urls, [])

    def test_darwin_copy_front_address_and_error_handling(self) -> None:
        responses = [
            _completed("Arc\n"),
            _completed("https://openai.com\n"),
        ]
        with patch("core.openpages.sys.platform", "darwin"), \
             patch("subprocess.run", side_effect=responses):
            self.assertEqual(openpages.copy_front_address(), "https://openai.com")

        with patch("core.openpages.sys.platform", "darwin"), \
             patch(
                 "core.openpages.subprocess.run",
                 side_effect=subprocess.TimeoutExpired(cmd="osascript", timeout=2.0),
             ):
            self.assertEqual(openpages.open_addresses(may_copy=True), [])

        with patch("core.openpages.sys.platform", "darwin"), \
             patch("subprocess.run", return_value=_completed("", returncode=1)):
            self.assertEqual(openpages.copy_front_address(), "")

    def test_darwin_does_not_interpolate_untrusted_app_name(self) -> None:
        malicious_name = 'Safari" to do shell script "whoami'
        with patch("core.openpages.sys.platform", "darwin"), \
             patch("subprocess.run", return_value=_completed(malicious_name)) as run_mock:
            urls = openpages.open_addresses(may_copy=True)

        self.assertEqual(urls, [])
        run_mock.assert_called_once()

    def test_linux_returns_empty_without_subprocess(self) -> None:
        with patch("core.openpages.sys.platform", "linux"), \
             patch("subprocess.run") as run_mock:
            self.assertEqual(openpages.open_addresses(may_copy=True), [])
            self.assertEqual(openpages.copy_front_address(), "")
        run_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
