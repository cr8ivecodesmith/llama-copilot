import importlib
import io
import os
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

llama_copilot = importlib.import_module("llama_copilot")


class CLILifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.workspace = Path(self._tmpdir.name) / "workspace"
        os.environ[llama_copilot.ENV_HOME] = str(self.workspace)
        self.fake_server = Path(self._tmpdir.name) / "fake_server.py"
        self._write_fake_server(self.fake_server)
        os.environ[llama_copilot.ENV_BINARY] = str(self.fake_server)
        self.addCleanup(self._clear_env)
        self.addCleanup(self._cleanup_process)

    def _write_fake_server(self, path: Path) -> None:
        content = """#!/usr/bin/env python3
import argparse
import signal
import time

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--host")
parser.add_argument("--port")
parser.add_argument("--fim-qwen-1.5b-default", action="store_true")
parser.add_argument("--fim-qwen-7b-default", action="store_true")
parser.add_argument("--fim-qwen-30b-default", action="store_true")
parser.parse_known_args()

stop = False


def _handle(signum, _frame):
    global stop
    stop = True


signal.signal(signal.SIGTERM, _handle)
signal.signal(signal.SIGINT, _handle)

while not stop:
    time.sleep(0.1)
"""
        path.write_text(content, encoding="utf-8")
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IEXEC)

    def _clear_env(self) -> None:
        os.environ.pop(llama_copilot.ENV_HOME, None)
        os.environ.pop(llama_copilot.ENV_BINARY, None)

    def _cleanup_process(self) -> None:
        llama_copilot.main(["stop"])

    def test_start_status_stop_daemon(self) -> None:
        with redirect_stdout(io.StringIO()):
            code = llama_copilot.main(["start", "-d"])
        self.assertEqual(code, 0)

        pid_file = self.workspace / "run" / llama_copilot.PID_FILE_NAME
        self.assertTrue(
            pid_file.exists(),
            msg="PID file should exist after daemon start",
        )

        with redirect_stdout(io.StringIO()) as buffer:
            status_code = llama_copilot.main(["status"])
        self.assertEqual(status_code, 0)
        self.assertIn("running", buffer.getvalue())

        with redirect_stdout(io.StringIO()):
            stop_code = llama_copilot.main(["stop"])
        self.assertEqual(stop_code, 0)
        self.assertFalse(
            pid_file.exists(),
            msg="PID file should be removed after stop",
        )

    def test_restart_replaces_process(self) -> None:
        with redirect_stdout(io.StringIO()):
            llama_copilot.main(["start", "-d"])

        pid_file = self.workspace / "run" / llama_copilot.PID_FILE_NAME
        first_pid = int(pid_file.read_text().strip())

        with redirect_stdout(io.StringIO()):
            llama_copilot.main(["restart", "-d"])

        second_pid = int(pid_file.read_text().strip())
        self.assertNotEqual(first_pid, second_pid)

    def test_config_defaults_created(self) -> None:
        config_path = self.workspace / "config.toml"
        self.assertFalse(config_path.exists())
        with redirect_stdout(io.StringIO()):
            llama_copilot.main(["status"])
        self.assertTrue(config_path.exists())
        contents = config_path.read_text(encoding="utf-8")
        self.assertIn('model = "fim-qwen-1.5b-default"', contents)


if __name__ == "__main__":
    unittest.main()
