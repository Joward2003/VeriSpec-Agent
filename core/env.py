"""Isolated execution environment abstraction (Local, PEP-578 Process Sandbox, and Docker Container)."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class SandboxSecurityError(ValueError):
    """Raised when an operation attempts to escape the isolated run workspace."""


class ContainerRuntimeUnavailableError(RuntimeError):
    """Raised when ContainerSandboxEnv is requested without a reachable Docker daemon."""


def is_docker_daemon_available(timeout_seconds: int = 3) -> bool:
    """Return True only when both the docker CLI and a reachable Docker daemon exist."""
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


class EnvironmentBackend(ABC):
    """Abstract runtime environment isolating per-run files, snapshots, and script execution."""

    backend_kind: str = "abstract"

    @property
    @abstractmethod
    def run_id(self) -> str:
        """Unique identifier for this isolated run."""

    @property
    @abstractmethod
    def workspace_root(self) -> Path:
        """Root directory for this run's isolated workspace."""

    @abstractmethod
    def resolve_path(self, relative_path: str) -> Path:
        """Resolve a relative path safely inside the run workspace."""

    @abstractmethod
    def write_text(self, relative_path: str, content: str) -> Path:
        """Write UTF-8 text inside the isolated workspace."""

    @abstractmethod
    def read_text(self, relative_path: str) -> str:
        """Read UTF-8 text from the isolated workspace."""

    @abstractmethod
    def run_isolated_python(
        self, script_rel_path: str, timeout_seconds: int = 15
    ) -> subprocess.CompletedProcess[str]:
        """Execute a workspace-relative Python script inside this backend's isolation boundary."""


class LocalIsolatedEnv(EnvironmentBackend):
    """Lightweight P0-P1 per-run directory sandbox under data/runs/{run_id}/."""

    backend_kind: str = "local"
    STANDARD_SUBDIRS = ("snapshots", "plaintext", "worksheets", "exports", "db", "tmp")

    def __init__(self, run_id: str, runs_root: Path | str = "data/runs") -> None:
        if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            raise SandboxSecurityError(f"Invalid run_id for isolation: {run_id!r}")
        self._run_id = run_id
        self._root = (Path(runs_root).resolve() / run_id).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        for sub in self.STANDARD_SUBDIRS:
            (self._root / sub).mkdir(parents=True, exist_ok=True)

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def workspace_root(self) -> Path:
        return self._root

    def resolve_path(self, relative_path: str) -> Path:
        candidate = (self._root / relative_path).resolve()
        if candidate != self._root and self._root not in candidate.parents:
            raise SandboxSecurityError(
                f"Path traversal blocked: {relative_path!r} escapes {self._root}"
            )
        return candidate

    def write_text(self, relative_path: str, content: str) -> Path:
        target = self.resolve_path(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def read_text(self, relative_path: str) -> str:
        target = self.resolve_path(relative_path)
        return target.read_text(encoding="utf-8")

    def save_snapshot_pair(
        self, evidence_id: str, clean_html: str, plain_text: str
    ) -> Dict[str, str]:
        """Persist sanitized HTML + plain-text stream and return relative paths & SHA-256."""
        html_rel = f"snapshots/{evidence_id}.html"
        txt_rel = f"plaintext/{evidence_id}.txt"
        self.write_text(html_rel, clean_html)
        self.write_text(txt_rel, plain_text)
        sha256 = hashlib.sha256(plain_text.encode("utf-8")).hexdigest()
        return {
            "snapshot_html_path": html_rel,
            "plain_text_path": txt_rel,
            "sha256": sha256,
        }

    def run_isolated_python(
        self, script_rel_path: str, timeout_seconds: int = 15
    ) -> subprocess.CompletedProcess[str]:
        script_path = self.resolve_path(script_rel_path)
        safe_env = {
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "PYTHONNOUSERSITE": "1",
            "SPECAUDIT_RUN_DIR": str(self._root),
            "TMPDIR": str(self._root / "tmp"),
        }
        return subprocess.run(
            [sys.executable, "-I", str(script_path)],
            cwd=str(self._root),
            env=safe_env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )


_PEP578_BOOTSTRAP = """\
import os, pathlib, runpy, sys

ws_root = pathlib.Path(os.environ["SPECAUDIT_RUN_DIR"]).resolve()
allowed_read_roots = tuple({
    ws_root,
    pathlib.Path(sys.prefix).resolve(),
    pathlib.Path(sys.base_prefix).resolve(),
    pathlib.Path(sys.exec_prefix).resolve(),
    pathlib.Path(sys.base_exec_prefix).resolve(),
})
target_script = str((ws_root / os.environ["SPECAUDIT_TARGET_SCRIPT"]).resolve())

def _is_under(p: pathlib.Path, roots: tuple) -> bool:
    for r in roots:
        if p == r or r in p.parents:
            return True
    return False

def _audit_guard(event: str, args: tuple) -> None:
    if event.startswith("socket."):
        raise PermissionError(f"ProcessSandboxEnv blocked network event: {event}")
    if event in ("os.system", "os.fork", "os.posix_spawn", "os.posix_spawnp", "subprocess.Popen"):
        raise PermissionError(f"ProcessSandboxEnv blocked process spawn: {event}")
    if event == "open":
        path_arg, mode, flags = args[0], args[1], args[2]
        if isinstance(path_arg, int):
            return
        p = pathlib.Path(os.fsdecode(path_arg))
        if not p.is_absolute():
            p = (pathlib.Path.cwd() / p).resolve()
        else:
            p = p.resolve()
        writing = bool(mode and any(m in mode for m in ("w", "a", "x", "+"))) or bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        )
        if writing:
            if not _is_under(p, (ws_root,)):
                raise PermissionError(f"ProcessSandboxEnv blocked write outside workspace: {p}")
        else:
            if not _is_under(p, allowed_read_roots):
                raise PermissionError(f"ProcessSandboxEnv blocked host path read: {p}")
    elif event in ("os.listdir", "os.scandir"):
        raw = args[0]
        if raw is not None and not isinstance(raw, int):
            p = pathlib.Path(os.fsdecode(raw))
            p = p.resolve() if p.is_absolute() else (pathlib.Path.cwd() / p).resolve()
            if not _is_under(p, allowed_read_roots):
                raise PermissionError(f"ProcessSandboxEnv blocked dir scan {event} outside allowed roots: {p}")
    elif event in ("os.remove", "os.unlink", "os.rmdir", "os.mkdir", "os.rename"):
        raw = args[0]
        if raw is not None and not isinstance(raw, int):
            p = pathlib.Path(os.fsdecode(raw))
            p = p.resolve() if p.is_absolute() else (pathlib.Path.cwd() / p).resolve()
            if not _is_under(p, (ws_root,)):
                raise PermissionError(f"ProcessSandboxEnv blocked fs op {event} outside workspace: {p}")

sys.addaudithook(_audit_guard)
runpy.run_path(target_script, run_name="__main__")
"""


class ProcessSandboxEnv(LocalIsolatedEnv):
    """OS subprocess sandbox using Python's unremovable PEP-578 sys.addaudithook.

    Blocks all network sockets, child process spawning, writes outside ``workspace_root``,
    and reads of any host directory outside ``(workspace_root, Python stdlib prefix)``
    (including blocking access to the host repository and sibling run workspaces).
    """

    backend_kind: str = "sandbox"

    def run_isolated_python(
        self, script_rel_path: str, timeout_seconds: int = 15
    ) -> subprocess.CompletedProcess[str]:
        resolved = self.resolve_path(script_rel_path)
        rel_inside = resolved.relative_to(self.workspace_root).as_posix()
        safe_env = {
            "PATH": "/usr/bin:/bin",
            "PYTHONNOUSERSITE": "1",
            "SPECAUDIT_RUN_DIR": str(self.workspace_root),
            "SPECAUDIT_TARGET_SCRIPT": rel_inside,
            "TMPDIR": str(self.workspace_root / "tmp"),
        }
        return subprocess.run(
            [sys.executable, "-I", "-c", _PEP578_BOOTSTRAP],
            cwd=str(self.workspace_root),
            env=safe_env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )


class ContainerSandboxEnv(LocalIsolatedEnv):
    """Docker container-backed isolated execution environment (P2a production runtime).

    Mounts ONLY ``workspace_root`` as ``/workspace`` inside a network-disabled, read-only-root
    container so collection sanitization and parsing execute completely detached from host paths.
    """

    backend_kind: str = "container"

    def __init__(
        self,
        run_id: str,
        runs_root: Path | str = "data/runs",
        image: str = "python:3.12-slim",
        network_mode: str = "none",
        container_runner: Optional[
            Callable[[List[str], int], subprocess.CompletedProcess[str]]
        ] = None,
    ) -> None:
        super().__init__(run_id=run_id, runs_root=runs_root)
        self.image = image
        self.network_mode = network_mode
        self._container_runner = container_runner

    def container_run_args(self, script_rel_path: str) -> List[str]:
        """Build hardened container invocation args; validates path stays in workspace."""
        resolved = self.resolve_path(script_rel_path)
        rel_inside = resolved.relative_to(self.workspace_root).as_posix()
        return [
            "docker",
            "run",
            "--rm",
            "--network",
            self.network_mode,
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid",
            "-e",
            "SPECAUDIT_RUN_DIR=/workspace",
            "-v",
            f"{self.workspace_root}:/workspace:rw",
            "-w",
            "/workspace",
            self.image,
            "python3",
            f"/workspace/{rel_inside}",
        ]

    def run_python_in_container(
        self, script_rel_path: str, timeout_seconds: int = 15
    ) -> subprocess.CompletedProcess[str]:
        """Execute a workspace-relative Python script inside the configured container."""
        args = self.container_run_args(script_rel_path)
        if self._container_runner is not None:
            return self._container_runner(args, timeout_seconds)
        if not is_docker_daemon_available():
            raise ContainerRuntimeUnavailableError(
                "Docker daemon is not reachable; ContainerSandboxEnv refuses to fall back to host execution."
            )
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )

    def run_isolated_python(
        self, script_rel_path: str, timeout_seconds: int = 15
    ) -> subprocess.CompletedProcess[str]:
        return self.run_python_in_container(script_rel_path, timeout_seconds=timeout_seconds)


def create_env_backend(
    run_id: str,
    runs_root: Path | str = "data/runs",
    env_backend: Optional[str] = None,
    **kwargs: Any,
) -> LocalIsolatedEnv:
    """Factory selecting LocalIsolatedEnv ('local'), ProcessSandboxEnv ('sandbox'),
    or ContainerSandboxEnv ('container')."""
    kind = (env_backend or os.getenv("SPECAUDIT_ENV_BACKEND") or "local").strip().lower()
    if kind == "local":
        return LocalIsolatedEnv(run_id=run_id, runs_root=runs_root)
    if kind == "sandbox":
        return ProcessSandboxEnv(run_id=run_id, runs_root=runs_root)
    if kind == "container":
        return ContainerSandboxEnv(run_id=run_id, runs_root=runs_root, **kwargs)
    raise ValueError(f"Unsupported env_backend: {kind!r} (expected 'local', 'sandbox', or 'container')")
