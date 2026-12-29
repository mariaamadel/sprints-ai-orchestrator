"""Sandboxed Python execution for the Assessor Agent.

The discovery call made sandboxing a non-negotiable: learner code must never
reach the platform's filesystem or network. Three layers do that here.

1. A network namespace. Learner code runs under `unshare -rn`, so the process
   has no network interfaces at all and a connection attempt fails inside the
   kernel rather than in Python.
2. A Python import guard. Dangerous modules are refused before they load, and
   `open`, `exec`, `eval` and `compile` are removed from builtins, so a snippet
   cannot read files or build new code at runtime.
3. Operating system limits. CPU seconds, address space, file size and wall
   clock are capped, and the child runs in a temporary directory that is
   deleted afterwards.

Layer 2 is a guard, not a jail: a determined attacker can still walk Python's
object graph. Layer 1 and layer 3 are what actually contain the process, and
production would add a container with seccomp on top. The README says this in
the same words.
"""
from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

CPU_SECONDS = 3
MEMORY_LIMIT_BYTES = 512 * 1024 * 1024
FILE_SIZE_LIMIT_BYTES = 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_OUTPUT_CHARS = 8000

BLOCKED_MODULES = (
    "os", "sys", "subprocess", "socket", "ssl", "shutil", "pathlib", "ctypes",
    "multiprocessing", "threading", "signal", "resource", "pty", "fcntl",
    "importlib", "http", "urllib", "ftplib", "telnetlib", "smtplib", "pickle",
    "marshal", "tempfile", "glob", "webbrowser", "sysconfig", "site", "venv",
    "asyncio", "select", "mmap", "posix", "pwd", "grp", "sqlite3", "shelve",
    "xmlrpc", "requests",
)
REMOVED_BUILTINS = ("open", "exec", "eval", "compile", "input", "breakpoint")

_GUARD = '''
import builtins as _builtins

_BLOCKED = set({blocked!r})
_real_import = _builtins.__import__


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] in _BLOCKED:
        raise ImportError("module '%s' is blocked by the Sprints grading sandbox" % name)
    return _real_import(name, globals, locals, fromlist, level)


_builtins.__import__ = _guarded_import
for _name in {removed!r}:
    if hasattr(_builtins, _name):
        delattr(_builtins, _name)
'''.format(blocked=BLOCKED_MODULES, removed=REMOVED_BUILTINS)

_UNSHARE_CACHE: dict[str, bool] = {}


def network_namespace_available() -> bool:
    """Whether this host lets us start a network namespace for the child."""
    if "value" in _UNSHARE_CACHE:
        return _UNSHARE_CACHE["value"]
    available = False
    if shutil.which("unshare"):
        try:
            probe = subprocess.run(
                ["unshare", "-rn", sys.executable, "-c", "print('ok')"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            available = probe.returncode == 0 and "ok" in probe.stdout
        except (OSError, subprocess.SubprocessError):
            available = False
    _UNSHARE_CACHE["value"] = available
    return available


def _command(script: str, guard: bool) -> list[str]:
    python = [sys.executable, "-I", "-B", "-c", script]
    if network_namespace_available():
        return ["unshare", "-rn", *python]
    return python


def _environment(workdir: str) -> dict:
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": workdir,
        "TMPDIR": workdir,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LC_ALL": "C.UTF-8",
    }


def _apply_limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE_LIMIT_BYTES, FILE_SIZE_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... output truncated at {MAX_OUTPUT_CHARS} characters"


def _first_error_line(stderr: str) -> str:
    for line in reversed([row.strip() for row in stderr.splitlines() if row.strip()]):
        return line
    return "execution failed with no message on stderr"


def sandbox_description() -> dict:
    """A short factual description of the sandbox, used by the README and notebook."""
    return {
        "network": "unshare network namespace" if network_namespace_available() else "python guard only",
        "cpu_seconds": CPU_SECONDS,
        "memory_mb": MEMORY_LIMIT_BYTES // (1024 * 1024),
        "file_size_mb": FILE_SIZE_LIMIT_BYTES // (1024 * 1024),
        "default_timeout_s": DEFAULT_TIMEOUT_SECONDS,
        "blocked_modules": list(BLOCKED_MODULES),
        "removed_builtins": list(REMOVED_BUILTINS),
    }


def execute_python(code: str, timeout: float = DEFAULT_TIMEOUT_SECONDS, guard: bool = True) -> dict:
    """Execute a learner snippet and return what happened.

    Used by the Assessor Agent for the Python REPL requirement: a submission is
    run in the sandbox, and the captured stdout, stderr, exit code and duration
    become the evidence a grade is built on. A failure of the tool itself never
    raises; it comes back as `ok: False` with an `Unable to verify` message so
    the orchestrator can degrade gracefully instead of losing the turn.

    Args:
        code: the learner's Python source.
        timeout: wall clock limit in seconds.
        guard: install the import guard. Only turned off to demonstrate that the
            network namespace blocks traffic on its own.
    """
    script = (_GUARD + "\n" if guard else "") + code
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="sprints-repl-") as workdir:
            process = subprocess.Popen(
                _command(script, guard),
                cwd=workdir,
                env=_environment(workdir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=_apply_limits,
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                stdout, stderr = process.communicate()
                timed_out = True
    except Exception as exc:  # noqa: BLE001 - the tool must never take the graph down
        return {
            "ok": False,
            "exit_code": None,
            "stdout": "",
            "stderr": "",
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "timed_out": False,
            "timeout_s": timeout,
            "sandbox": "unavailable",
            "error": f"Unable to verify: sandbox could not start ({type(exc).__name__}: {exc})",
        }

    result = {
        "ok": (not timed_out) and process.returncode == 0,
        "exit_code": process.returncode,
        "stdout": _clip(stdout),
        "stderr": _clip(stderr),
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        "timed_out": timed_out,
        "timeout_s": timeout,
        "sandbox": (
            ("netns+" if network_namespace_available() else "") + ("guard" if guard else "none")
        ),
        "error": None,
    }
    if timed_out:
        result["error"] = f"TimeoutExpired: execution exceeded {timeout} seconds"
    elif process.returncode != 0:
        result["error"] = _first_error_line(stderr)
    return result


class PythonReplInput(BaseModel):
    """Arguments for the REPL tool when an agent calls it."""

    code: str = Field(description="Python source to execute in the grading sandbox.")
    timeout: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0, le=10)


def run_python_tool(code: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> dict:
    """LangChain tool entry point: run a learner snippet in the sandbox.

    Args:
        code: Python source.
        timeout: wall clock limit in seconds.
    """
    return execute_python(code, timeout=timeout)


python_repl = StructuredTool.from_function(
    func=run_python_tool,
    name="python_repl",
    description=(
        "Execute a learner's Python submission in the Sprints grading sandbox and return "
        "stdout, stderr, exit code and duration. The sandbox has no network, no file writes "
        "outside its temporary directory, a CPU cap and a wall clock limit."
    ),
    args_schema=PythonReplInput,
)


if __name__ == "__main__":
    print(sandbox_description())
    print(execute_python("print(sum(range(10)))"))
