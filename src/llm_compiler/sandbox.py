"""Sandbox execution via Anthropic srt (sandbox-runtime).

Three roles:
1. SYNTHESIZE: coding agent runs generator.py
2. OPTIMIZE: target agent's tools (code_executor) run here
3. EVALUATE: metric scripts run here

Falls back to simple subprocess if srt is not available.
"""

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ExecutionResult:
    stdout: str
    stderr: str
    exit_code: int


@dataclass
class SandboxConfig:
    """Per-phase sandbox configuration."""
    allow_write: list[str] = field(default_factory=list)
    allow_read: list[str] = field(default_factory=list)
    allowed_network: list[str] = field(default_factory=list)
    timeout: int = 30


# Default configs per compilation phase
PHASE_CONFIGS = {
    "parse": SandboxConfig(allow_read=["*"], timeout=10),
    "synthesize": SandboxConfig(
        allow_read=["*"],
        allow_write=["dataset/", "/tmp/"],
        allowed_network=["api.anthropic.com", "generativelanguage.googleapis.com", "aiplatform.googleapis.com"],
        timeout=120,
    ),
    "optimize_tools": SandboxConfig(
        allow_read=["*"],
        allow_write=["/tmp/", "out/"],
        allowed_network=["api.anthropic.com", "generativelanguage.googleapis.com", "aiplatform.googleapis.com"],
        timeout=60,
    ),
    "metrics": SandboxConfig(
        allow_read=["dataset/"],
        timeout=30,
    ),
    "generate": SandboxConfig(
        allow_write=["artifact/"],
        timeout=30,
    ),
}


class SandboxExecutor:
    """Execute code safely. Uses srt if available, falls back to subprocess."""

    def __init__(self, work_dir: str, phase: str = "synthesize"):
        self.work_dir = work_dir
        self.phase = phase
        self.config = PHASE_CONFIGS.get(phase, SandboxConfig())
        self._srt_path = self._find_srt()

    def _find_srt(self) -> str | None:
        """Find the srt binary."""
        # Check local node_modules first
        local_srt = os.path.join(self.work_dir, "node_modules", ".bin", "srt")
        if os.path.exists(local_srt):
            return local_srt
        # Check project root's node_modules
        project_root = Path(__file__).parent.parent.parent
        project_srt = project_root / "node_modules" / ".bin" / "srt"
        if project_srt.exists():
            return str(project_srt)
        # Check global
        srt_path = shutil.which("srt")
        return srt_path

    @property
    def available(self) -> bool:
        return True  # Always available (subprocess fallback)

    @property
    def has_srt(self) -> bool:
        return self._srt_path is not None

    def set_phase(self, phase: str):
        """Update sandbox config for a new compilation phase."""
        self.phase = phase
        self.config = PHASE_CONFIGS.get(phase, SandboxConfig())

    def execute(self, code: str, timeout: int | None = None, language: str = "python") -> ExecutionResult:
        """Execute code in the sandbox."""
        timeout = timeout or self.config.timeout

        if language == "python":
            return self._execute_python(code, timeout)
        elif language == "bash":
            return self._execute_bash(code, timeout)
        else:
            return ExecutionResult("", f"Unsupported language: {language}", 1)

    def _execute_python(self, code: str, timeout: int) -> ExecutionResult:
        """Execute Python code."""
        # Write code to temp file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", dir=self.work_dir, delete=False) as f:
            f.write(code)
            script_path = f.name

        try:
            if self._srt_path and self.phase != "generate":
                return self._run_with_srt(f"python3 {script_path}", timeout)
            else:
                return self._run_subprocess(["python3", script_path], timeout)
        finally:
            try:
                os.unlink(script_path)
            except OSError:
                pass

    def _execute_bash(self, code: str, timeout: int) -> ExecutionResult:
        """Execute bash code."""
        if self._srt_path and self.phase != "generate":
            return self._run_with_srt(code, timeout)
        else:
            return self._run_subprocess(["bash", "-c", code], timeout)

    def _run_with_srt(self, command: str, timeout: int) -> ExecutionResult:
        """Run command inside srt sandbox."""
        try:
            result = subprocess.run(
                [self._srt_path, "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.work_dir,
            )
            return ExecutionResult(
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.returncode,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult("", f"Execution timed out after {timeout}s", 124)
        except Exception as e:
            return ExecutionResult("", f"srt execution failed: {e}", 1)

    def _run_subprocess(self, cmd: list[str], timeout: int) -> ExecutionResult:
        """Fallback: run command as subprocess with timeout."""
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.work_dir,
            )
            return ExecutionResult(
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.returncode,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult("", f"Execution timed out after {timeout}s", 124)
        except Exception as e:
            return ExecutionResult("", f"Subprocess failed: {e}", 1)

    def execute_file(self, file_path: str, timeout: int | None = None) -> ExecutionResult:
        """Execute a file directly."""
        timeout = timeout or self.config.timeout
        if file_path.endswith(".py"):
            if self._srt_path:
                return self._run_with_srt(f"python3 {file_path}", timeout)
            return self._run_subprocess(["python3", file_path], timeout)
        else:
            if self._srt_path:
                return self._run_with_srt(f"bash {file_path}", timeout)
            return self._run_subprocess(["bash", file_path], timeout)
