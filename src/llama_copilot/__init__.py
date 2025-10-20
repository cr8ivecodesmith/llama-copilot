"""llama-copilot CLI wrapper for managing a llama-server FIM instance."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python <3.11 not supported
    tomllib = None  # type: ignore[assignment]


DEFAULT_MODEL = "fim-qwen-1.5b-default"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8012
DEFAULT_BINARY = "llama-server"
PID_FILE_NAME = "llama-copilot.pid"
ENV_HOME = "LLAMA_COPILOT_HOME"
ENV_BINARY = "LLAMA_COPILOT_BINARY"
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
MODEL_CHOICES: Iterable[str] = (
    "fim-qwen-1.5b-default",
    "fim-qwen-7b-default",
    "fim-qwen-30b-default",
)

DEFAULT_CONFIG_TEXT = """# llama-copilot configuration
[server]
model = "fim-qwen-1.5b-default"
host = "127.0.0.1"
port = 8012
binary = "llama-server"

[logging]
level = "info"
"""

PROCESS_REGISTRY: Dict[int, subprocess.Popen[bytes]] = {}


@dataclass(frozen=True)
class Workspace:
    """Represents the on-disk layout used by the wrapper."""

    root: Path

    @property
    def config_file(self) -> Path:
        return self.root / "config.toml"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def run_dir(self) -> Path:
        return self.root / "run"

    @property
    def server_log(self) -> Path:
        return self.logs_dir / "server.log"

    @property
    def wrapper_log(self) -> Path:
        return self.logs_dir / "wrapper.log"

    @property
    def pid_file(self) -> Path:
        return self.run_dir / PID_FILE_NAME


def determine_workspace_root() -> Workspace:
    """Resolve and ensure the workspace location."""
    env_override = os.environ.get(ENV_HOME)
    if env_override:
        root = Path(env_override).expanduser()
    else:
        root = Path.home() / ".llama-copilot"
    return Workspace(root=root)


def ensure_workspace_dirs(workspace: Workspace) -> None:
    """Create the workspace directories with user-only permissions."""
    for path in (workspace.root, workspace.logs_dir, workspace.run_dir):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)


def ensure_default_config(workspace: Workspace) -> None:
    """Write the default configuration file if it is missing."""
    if workspace.config_file.exists():
        return
    ensure_workspace_dirs(workspace)
    workspace.config_file.write_text(DEFAULT_CONFIG_TEXT, encoding="utf-8")


def read_config(workspace: Workspace) -> Dict[str, Dict[str, object]]:
    """Load the TOML configuration, falling back to defaults."""
    ensure_default_config(workspace)
    if tomllib is None:
        raise RuntimeError(
            "Python 3.11 or newer is required to read TOML configuration"
        )
    with workspace.config_file.open("rb") as handle:
        data = tomllib.load(handle)
    return _merge_with_defaults(data)


def _merge_with_defaults(
    data: Dict[str, Dict[str, object]],
) -> Dict[str, Dict[str, object]]:
    defaults = {
        "server": {
            "model": DEFAULT_MODEL,
            "host": DEFAULT_HOST,
            "port": DEFAULT_PORT,
            "binary": DEFAULT_BINARY,
        },
        "logging": {"level": "info"},
    }
    merged: Dict[str, Dict[str, object]] = {}
    for key, section in defaults.items():
        user_section = data.get(key, {}) if isinstance(data, dict) else {}
        merged[key] = {**section, **user_section}
    return merged


def setup_logging(workspace: Workspace, level_name: str) -> logging.Logger:
    """Configure the logger that records wrapper activity."""
    ensure_workspace_dirs(workspace)
    logger = logging.getLogger("llama_copilot")
    logger.setLevel(_translate_level(level_name))
    while logger.handlers:
        handler = logger.handlers.pop()
        try:
            handler.close()
        except Exception:
            pass
    handler = logging.FileHandler(workspace.wrapper_log, encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(handler)
    return logger


def _translate_level(level_name: str) -> int:
    mapping = {
        "critical": logging.CRITICAL,
        "error": logging.ERROR,
        "warning": logging.WARNING,
        "info": logging.INFO,
        "debug": logging.DEBUG,
    }
    lowered = level_name.lower()
    return mapping.get(lowered, logging.INFO)


def start_command(args: argparse.Namespace) -> int:
    workspace = determine_workspace_root()
    ensure_workspace_dirs(workspace)
    config = read_config(workspace)
    logger = setup_logging(
        workspace, str(config["logging"].get("level", "info"))
    )

    overrides = {
        "model": args.model,
        "host": args.host,
        "port": args.port,
        "binary": args.binary,
    }
    command = build_command(config, overrides)

    if is_server_running(workspace):
        print("llama-copilot is already running.")
        logger.info("Start skipped: existing PID %s", _read_pid(workspace))
        return 0

    try:
        process = launch_process(workspace, command)
    except FileNotFoundError as exc:
        print(f"Unable to start: {exc}")
        logger.error("Failed to start process: %s", exc)
        return 1

    _write_pid(workspace, process.pid)
    PROCESS_REGISTRY[process.pid] = process
    logger.info("Started process %s with command %s", process.pid, command)

    if args.daemonize:
        print(f"Started llama-copilot (PID {process.pid}) in background.")
        return 0

    try:
        return _wait_foreground(process, workspace, logger)
    finally:
        _remove_pid(workspace)


def build_command(
    config: Dict[str, Dict[str, object]],
    overrides: Dict[str, Optional[object]],
) -> list[str]:
    """Compose the llama-server command from config and CLI overrides."""
    server = config.get("server", {})
    model = str(overrides.get("model") or server.get("model") or DEFAULT_MODEL)
    if model not in MODEL_CHOICES:
        raise ValueError(f"Unsupported model '{model}'")

    host = str(overrides.get("host") or server.get("host") or DEFAULT_HOST)
    port = int(overrides.get("port") or server.get("port") or DEFAULT_PORT)
    binary = str(
        overrides.get("binary")
        or os.environ.get(ENV_BINARY)
        or server.get("binary")
        or DEFAULT_BINARY
    )

    command = [binary, f"--{model}", "--host", host, "--port", str(port)]
    return command


def launch_process(
    workspace: Workspace, command: list[str]
) -> subprocess.Popen[bytes]:
    """Spawn the llama-server process and point output to the server log."""
    ensure_workspace_dirs(workspace)
    server_log = workspace.server_log.open("ab")
    try:
        process = subprocess.Popen(  # type: ignore[return-value]
            command,
            stdout=server_log,
            stderr=subprocess.STDOUT,
            cwd=str(workspace.root),
            start_new_session=True,
        )
    finally:
        server_log.close()
    return process


def _wait_foreground(
    process: subprocess.Popen[bytes],
    workspace: Workspace,
    logger: logging.Logger,
) -> int:
    """Wait for the managed process when running in the foreground."""

    def forward_signal(signum: int, _frame: object) -> None:
        if process.poll() is None:
            logger.info(
                "Forwarding signal %s to process %s", signum, process.pid
            )
            process.send_signal(signum)

    signal.signal(signal.SIGTERM, forward_signal)
    signal.signal(signal.SIGINT, forward_signal)
    code = process.wait()
    logger.info("Process %s exited with code %s", process.pid, code)
    _reap_registered_process(process.pid)
    return code


def status_command(_args: argparse.Namespace) -> int:
    workspace = determine_workspace_root()
    ensure_default_config(workspace)
    if not workspace.pid_file.exists():
        print("llama-copilot is not running.")
        return 3
    pid = _read_pid(workspace)
    if pid is None:
        print("llama-copilot status unknown (corrupted PID file).")
        return 4
    if _pid_active(pid):
        print(f"llama-copilot is running (PID {pid}).")
        return 0
    _remove_pid(workspace)
    print("llama-copilot is not running (removed stale PID file).")
    return 3


def stop_command(_args: argparse.Namespace) -> int:
    workspace = determine_workspace_root()
    pid = _read_pid(workspace)
    config = read_config(workspace)
    logger = setup_logging(
        workspace, str(config["logging"].get("level", "info"))
    )
    if pid is None:
        print("llama-copilot is not running.")
        return 0
    if not _pid_active(pid):
        _remove_pid(workspace)
        print("llama-copilot is not running (removed stale PID file).")
        return 0

    logger.info("Stopping process %s", pid)
    _terminate_process_tree(pid, signal.SIGTERM)
    if not _wait_for_exit(pid, timeout=10.0):
        logger.warning("Graceful stop timed out; sending SIGKILL to %s", pid)
        _terminate_process_tree(pid, signal.SIGKILL)
        if not _wait_for_exit(pid, timeout=5.0):
            logger.error("Failed to stop process %s", pid)
            print("Failed to stop llama-copilot cleanly.")
            return 1
    _reap_registered_process(pid)
    _remove_pid(workspace)
    print("Stopped llama-copilot.")
    logger.info("Stopped process %s", pid)
    return 0


def restart_command(args: argparse.Namespace) -> int:
    stop_result = stop_command(args)
    if stop_result not in (0, 3):
        return stop_result
    return start_command(args)


def launch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llama-copilot")
    subparsers = parser.add_subparsers(dest="command", required=True)

    start_parser = subparsers.add_parser(
        "start", help="Start the llama-server process"
    )
    start_parser.add_argument(
        "-d",
        "--daemonize",
        action="store_true",
        help="Run the server in the background",
    )
    start_parser.add_argument(
        "--model",
        choices=list(MODEL_CHOICES),
        help="Override model for this run",
    )
    start_parser.add_argument(
        "--host",
        help="Override host binding for this run",
    )
    start_parser.add_argument(
        "--port",
        type=int,
        help="Override port binding for this run",
    )
    start_parser.add_argument(
        "--binary",
        help="Override llama-server binary for this run",
    )
    start_parser.set_defaults(func=start_command)

    status_parser = subparsers.add_parser("status", help="Check process status")
    status_parser.set_defaults(func=status_command)

    stop_parser = subparsers.add_parser("stop", help="Stop the running process")
    stop_parser.set_defaults(func=stop_command)

    restart_parser = subparsers.add_parser(
        "restart", help="Restart the process"
    )
    restart_parser.add_argument(
        "-d",
        "--daemonize",
        action="store_true",
        help="Run the server in the background after restart",
    )
    restart_parser.add_argument("--model", choices=list(MODEL_CHOICES))
    restart_parser.add_argument("--host")
    restart_parser.add_argument("--port", type=int)
    restart_parser.add_argument("--binary")
    restart_parser.set_defaults(func=restart_command)

    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = launch_parser()
    parsed = parser.parse_args(list(argv) if argv is not None else None)
    handler = getattr(parsed, "func", None)
    if handler is None:
        parser.print_help()
        return 2
    try:
        return handler(parsed)
    except ValueError as exc:
        print(str(exc))
        return 2
    except KeyboardInterrupt:
        print("Interrupted.")
        return 130


def is_server_running(workspace: Workspace) -> bool:
    pid = _read_pid(workspace)
    if pid is None:
        _remove_pid(workspace)
        return False
    if _pid_active(pid):
        return True
    _remove_pid(workspace)
    return False


def _read_pid(workspace: Workspace) -> Optional[int]:
    try:
        raw = workspace.pid_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _write_pid(workspace: Workspace, pid: int) -> None:
    workspace.pid_file.write_text(f"{pid}\n", encoding="utf-8")


def _remove_pid(workspace: Workspace) -> None:
    try:
        workspace.pid_file.unlink()
    except FileNotFoundError:
        pass


def _pid_active(pid: int) -> bool:
    if hasattr(os, "waitpid"):
        try:
            finished_pid, _ = os.waitpid(pid, os.WNOHANG)
            if finished_pid == pid:
                return False
        except ChildProcessError:
            pass
        except OSError:
            pass
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _reap_registered_process(pid: int) -> None:
    process = PROCESS_REGISTRY.pop(pid, None)
    if process is None:
        return
    try:
        process.wait(timeout=0.0)
    except Exception:
        try:
            process.wait(timeout=1.0)
        except Exception:
            pass


def _terminate_process_tree(pid: int, sig: signal.Signals) -> None:
    """Send signal to managed process while respecting its session."""
    if hasattr(os, "killpg") and hasattr(os, "getpgid"):
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = None
        if pgid:
            try:
                os.killpg(pgid, sig)
                return
            except ProcessLookupError:
                return
            except PermissionError:
                pass
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return


def _wait_for_exit(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_active(pid):
            return True
        time.sleep(0.1)
    return not _pid_active(pid)


if __name__ == "__main__":
    sys.exit(main())
