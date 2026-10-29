from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

EngineType = Literal["intel-cpu", "intel-gpu", "nvidia-gpu", "auto"]
ConcreteEngine = Literal["intel-cpu", "intel-gpu", "nvidia-gpu"]

VALID_ENGINES: tuple[str, ...] = ("intel-cpu", "intel-gpu", "nvidia-gpu", "auto")

EXPECTED_SMOLLM3_FILENAME = "SmolLM3-3B-Q4_K_M.gguf"
EXPECTED_SMOLLM3_SIZE = 1915306528
EXPECTED_SMOLLM3_SHA256 = "4de907d2d388a5508fb7cb443a06effe14cce3518b0a78d3bdd9e74d9edce989"

NON_REASONING_SERVER_FLAGS: tuple[str, ...] = (
    "--reasoning",
    "off",
    "--reasoning-budget",
    "0",
    "--reasoning-format",
    "deepseek",
)


@dataclass
class LocalServerConfig:
    """Configuration for the supervised local SmolLM3 llama-server."""

    engine: EngineType = "auto"
    host: str = "127.0.0.1"
    port: int = 8366
    context_size: int = 4096
    parallel_slots: int = 1
    threads: Optional[int] = None
    gpu_layers: int = 999
    startup_timeout_s: float = 35.0
    shutdown_timeout_s: float = 8.0
    nice_increment: int = 5
    allow_cpu_fallback: bool = True
    verify_sha256: bool = False
    model_path: Optional[Path] = None
    runtimes_dir: Optional[Path] = None
    state_dir: Optional[Path] = None


@dataclass
class EngineDiscoveryResult:
    """Result of probing local hardware and bundled runtimes."""

    requested_engine: EngineType
    selected_engine: ConcreteEngine
    available_engines: list[ConcreteEngine] = field(default_factory=list)
    intel_gpu_available: bool = False
    nvidia_gpu_available: bool = False
    fallback_reason: Optional[str] = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _find_repo_or_snap_root() -> Path:
    snap_env = os.environ.get("SNAP")
    if snap_env:
        snap_path = Path(snap_env)
        if (snap_path / "runtimes").is_dir() or (snap_path / "models").is_dir():
            return snap_path
    here = Path(__file__).resolve()
    # hal9000_inside/llm/local_server.py -> repo root is parents[2]
    repo_root = here.parents[2]
    if (repo_root / "runtimes").exists() or (repo_root / "snap_root" / "runtimes").exists():
        return repo_root
    return Path.cwd()


def resolve_runtimes_root(explicit: Optional[Path] = None) -> Path:
    if explicit and explicit.is_dir():
        return explicit.resolve()
    env_dir = os.environ.get("HAL_RUNTIMES_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir).resolve()
    root = _find_repo_or_snap_root()
    for candidate in (
        root / "runtimes",
        root / "snap_root" / "runtimes",
        Path("/snap/smollm3/current/components"),
    ):
        if candidate.is_dir():
            return candidate.resolve()
    return (root / "runtimes").resolve()


def resolve_model_path(explicit: Optional[Path] = None) -> Path:
    if explicit and explicit.is_file():
        return explicit.resolve()
    env_model = os.environ.get("HAL_SMOLLM3_MODEL_PATH")
    if env_model and Path(env_model).is_file():
        return Path(env_model).resolve()
    root = _find_repo_or_snap_root()
    for candidate in (
        root / "models" / "smollm3-3b" / EXPECTED_SMOLLM3_FILENAME,
        root / "snap_root" / "models" / "smollm3-3b" / EXPECTED_SMOLLM3_FILENAME,
        Path("/home/cgegout/projects/smollm3/model-weights/smollm3-3b-q4-k-m-gguf")
        / EXPECTED_SMOLLM3_FILENAME,
        Path("/snap/smollm3/current/components/model-smollm3-3b-q4-k-m-gguf")
        / EXPECTED_SMOLLM3_FILENAME,
    ):
        if candidate.is_file():
            return candidate.resolve()
    return (root / "models" / "smollm3-3b" / EXPECTED_SMOLLM3_FILENAME).resolve()


def runtime_dir_for_engine(runtimes_root: Path, engine: ConcreteEngine) -> Path:
    mapping: dict[ConcreteEngine, str] = {
        "intel-cpu": "llamacpp",
        "intel-gpu": "llamacpp-vulkan",
        "nvidia-gpu": "llamacpp-cuda",
    }
    return runtimes_root / mapping[engine]


def detect_intel_gpu_hardware() -> tuple[bool, str]:
    """Detect whether an Intel GPU with a usable DRM render node exists."""
    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return False, "/sys/class/drm not present"
    render_nodes = sorted( Path("/dev/dri").glob("renderD*") ) if Path("/dev/dri").is_dir() else []
    if not render_nodes:
        return False, "No /dev/dri/renderD* device nodes found"
    for card_vendor in sorted(drm_root.glob("renderD*/device/vendor")):
        try:
            vendor_hex = card_vendor.read_text(encoding="utf-8").strip().lower()
            if vendor_hex == "0x8086":
                return True, f"Intel DRM render node detected ({card_vendor.parent.parent.name})"
        except OSError:
            continue
    return False, "No Intel (0x8086) DRM render node found"


def detect_nvidia_gpu_hardware() -> tuple[bool, str]:
    """Detect whether an NVIDIA GPU and driver device node exist."""
    drm_root = Path("/sys/class/drm")
    has_pci_nvidia = False
    if drm_root.is_dir():
        for vendor_file in sorted(drm_root.glob("card*/device/vendor")):
            try:
                if vendor_file.read_text(encoding="utf-8").strip().lower() == "0x10de":
                    has_pci_nvidia = True
                    break
            except OSError:
                continue
    if Path("/dev/nvidiactl").exists() or Path("/proc/driver/nvidia/version").exists():
        return True, "NVIDIA device nodes and driver detected"
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "-L"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and "GPU " in proc.stdout:
                return True, proc.stdout.strip().splitlines()[0]
        except Exception:
            pass
    if has_pci_nvidia:
        return True, "NVIDIA PCI DRM device (0x10de) detected"
    return False, "No NVIDIA GPU detected"


def discover_engine(
    requested: EngineType = "auto",
    runtimes_root: Optional[Path] = None,
    allow_cpu_fallback: bool = True,
) -> EngineDiscoveryResult:
    """Resolve the requested engine against bundled binaries and host hardware."""
    if requested not in VALID_ENGINES:
        raise ValueError(
            f"Unsupported local engine '{requested}'. Valid engines: {', '.join(VALID_ENGINES)}"
        )

    root = resolve_runtimes_root(runtimes_root)
    intel_hw, intel_reason = detect_intel_gpu_hardware()
    nvidia_hw, nvidia_reason = detect_nvidia_gpu_hardware()

    cpu_bin = runtime_dir_for_engine(root, "intel-cpu") / "bin" / "llama-server"
    vk_bin = runtime_dir_for_engine(root, "intel-gpu") / "bin" / "llama-server"
    cuda_bin = runtime_dir_for_engine(root, "nvidia-gpu") / "bin" / "llama-server"

    available: list[ConcreteEngine] = []
    if cpu_bin.is_file():
        available.append("intel-cpu")
    if vk_bin.is_file() and intel_hw:
        available.append("intel-gpu")
    if cuda_bin.is_file() and nvidia_hw:
        available.append("nvidia-gpu")

    diagnostics = {
        "runtimes_root": str(root),
        "intel_cpu_binary": str(cpu_bin),
        "intel_gpu_binary": str(vk_bin),
        "nvidia_gpu_binary": str(cuda_bin),
        "intel_gpu_hw": intel_reason,
        "nvidia_gpu_hw": nvidia_reason,
    }

    if requested == "intel-cpu":
        if "intel-cpu" not in available:
            raise RuntimeError(f"Bundled intel-cpu llama-server binary missing at {cpu_bin}")
        return EngineDiscoveryResult(
            requested_engine=requested,
            selected_engine="intel-cpu",
            available_engines=available,
            intel_gpu_available=intel_hw,
            nvidia_gpu_available=nvidia_hw,
            diagnostics=diagnostics,
        )

    if requested == "intel-gpu":
        if "intel-gpu" in available:
            return EngineDiscoveryResult(
                requested_engine=requested,
                selected_engine="intel-gpu",
                available_engines=available,
                intel_gpu_available=intel_hw,
                nvidia_gpu_available=nvidia_hw,
                diagnostics=diagnostics,
            )
        reason = f"intel-gpu requested but unavailable ({intel_reason}; binary_exists={vk_bin.is_file()})"
        if allow_cpu_fallback and "intel-cpu" in available:
            logger.warning("%s; falling back to intel-cpu", reason)
            return EngineDiscoveryResult(
                requested_engine=requested,
                selected_engine="intel-cpu",
                available_engines=available,
                intel_gpu_available=intel_hw,
                nvidia_gpu_available=nvidia_hw,
                fallback_reason=reason,
                diagnostics=diagnostics,
            )
        raise RuntimeError(reason)

    if requested == "nvidia-gpu":
        if "nvidia-gpu" in available:
            return EngineDiscoveryResult(
                requested_engine=requested,
                selected_engine="nvidia-gpu",
                available_engines=available,
                intel_gpu_available=intel_hw,
                nvidia_gpu_available=nvidia_hw,
                diagnostics=diagnostics,
            )
        reason = f"nvidia-gpu requested but unavailable ({nvidia_reason}; binary_exists={cuda_bin.is_file()})"
        if allow_cpu_fallback and "intel-cpu" in available:
            logger.warning("%s; falling back to intel-cpu", reason)
            return EngineDiscoveryResult(
                requested_engine=requested,
                selected_engine="intel-cpu",
                available_engines=available,
                intel_gpu_available=intel_hw,
                nvidia_gpu_available=nvidia_hw,
                fallback_reason=reason,
                diagnostics=diagnostics,
            )
        raise RuntimeError(reason)

    # requested == "auto": prefer intel-gpu -> intel-cpu -> nvidia-gpu
    # (Prioritizes Intel GPU/CPU so NVIDIA dGPU is not spun up unnecessarily unless needed)
    if "intel-gpu" in available:
        selected: ConcreteEngine = "intel-gpu"
    elif "intel-cpu" in available:
        selected = "intel-cpu"
    elif "nvidia-gpu" in available:
        selected = "nvidia-gpu"
    else:
        raise RuntimeError(f"No bundled llama-server engines available in {root}")

    return EngineDiscoveryResult(
        requested_engine="auto",
        selected_engine=selected,
        available_engines=available,
        intel_gpu_available=intel_hw,
        nvidia_gpu_available=nvidia_hw,
        diagnostics=diagnostics,
    )


def build_engine_environment(
    engine: ConcreteEngine,
    runtimes_root: Path,
    base_env: Optional[dict[str, str]] = None,
) -> dict[str, str]:
    """Build strictly isolated environment variables for the selected engine.

    Guarantees that `intel-cpu` and `intel-gpu` never touch NVIDIA/CUDA devices.
    """
    env = dict(base_env if base_env is not None else os.environ)
    rt_dir = runtime_dir_for_engine(runtimes_root, engine)
    lib_dirs = [
        str(rt_dir / "lib"),
        str(rt_dir / "usr" / "lib" / "x86_64-linux-gnu"),
        str(rt_dir / "usr" / "lib" / "x86_64-linux-gnu" / "blas"),
        str(rt_dir / "usr" / "lib" / "x86_64-linux-gnu" / "lapack"),
    ]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([d for d in lib_dirs if Path(d).is_dir()] + ([existing_ld] if existing_ld else []))

    if engine in ("intel-cpu", "intel-gpu"):
        # Hard isolation against NVIDIA activation when an Intel engine is selected
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["NVIDIA_VISIBLE_DEVICES"] = "void"
        env["GGML_CUDA_DISABLE"] = "1"

    if engine == "intel-gpu":
        icd_dir = rt_dir / "usr" / "share" / "vulkan" / "icd.d"
        icd_files = [
            str(icd_dir / "intel_icd.json"),
            str(icd_dir / "intel_hasvk_icd.json"),
        ]
        valid_icds = [p for p in icd_files if Path(p).is_file()]
        if valid_icds:
            icd_joined = ":".join(valid_icds)
            env["VK_ICD_FILENAMES"] = icd_joined
            env["VK_DRIVER_FILES"] = icd_joined
        env["GGML_VK_VISIBLE_DEVICES"] = "0"
    elif engine == "intel-cpu":
        env.pop("VK_ICD_FILENAMES", None)
        env.pop("VK_DRIVER_FILES", None)

    return env


def verify_model_file(model_path: Path, verify_sha256: bool = False) -> dict[str, Any]:
    """Verify that the bundled SmolLM3 GGUF exists, has valid GGUF magic and expected size."""
    if not model_path.is_file():
        raise FileNotFoundError(f"SmolLM3 GGUF model file not found at {model_path}")
    stat = model_path.stat()
    with model_path.open("rb") as fh:
        magic = fh.read(4)
    if magic != b"GGUF":
        raise ValueError(f"Invalid GGUF magic header in {model_path}: {magic!r}")
    if stat.st_size != EXPECTED_SMOLLM3_SIZE:
        logger.warning(
            "Model size %d differs from reference %d for %s",
            stat.st_size,
            EXPECTED_SMOLLM3_SIZE,
            model_path,
        )
    digest = None
    if verify_sha256:
        h = hashlib.sha256()
        with model_path.open("rb") as fh:
            while chunk := fh.read(8 * 1024 * 1024):
                h.update(chunk)
        digest = h.hexdigest()
        if digest != EXPECTED_SMOLLM3_SHA256:
            raise ValueError(
                f"Model SHA-256 mismatch for {model_path}: got {digest}, expected {EXPECTED_SMOLLM3_SHA256}"
            )
    return {
        "path": str(model_path),
        "size_bytes": stat.st_size,
        "sha256": digest,
        "valid_gguf": True,
    }


def _is_port_listening(host: str, port: int, timeout: float = 0.3) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class LocalServerManager:
    """Single-owner supervisor for the bundled SmolLM3 llama-server process."""

    def __init__(self, config: Optional[LocalServerConfig] = None) -> None:
        self.config = config or LocalServerConfig()
        self.runtimes_root = resolve_runtimes_root(self.config.runtimes_dir)
        self.model_path = resolve_model_path(self.config.model_path)
        self.state_dir = (
            Path(self.config.state_dir).expanduser().resolve()
            if self.config.state_dir
            else Path.home() / ".config" / "hal9000-inside" / "run"
        )
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._process: Optional[subprocess.Popen[str]] = None
        self._active_engine: Optional[ConcreteEngine] = None
        self._discovery: Optional[EngineDiscoveryResult] = None
        self._log_path: Path = self.state_dir / f"llama-server-{self.config.port}.log"
        self._pid_path: Path = self.state_dir / f"llama-server-{self.config.port}.pid"
        self._log_handle: Optional[Any] = None
        self._verified_props: dict[str, Any] = {}

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}"

    @property
    def v1_base_url(self) -> str:
        return f"{self.base_url}/v1"

    @property
    def active_engine(self) -> Optional[ConcreteEngine]:
        return self._active_engine

    @property
    def pid(self) -> Optional[int]:
        return self._process.pid if self._process and self._process.poll() is None else None

    def _compute_threads(self) -> int:
        if self.config.threads and self.config.threads > 0:
            return self.config.threads
        cpu_count = os.cpu_count() or 4
        # Leave at least 2 threads headroom for Parakeet STT / Piper TTS audio pipeline
        return max(2, min(8, cpu_count - 2))

    def _cleanup_stale_pidfile(self) -> None:
        if not self._pid_path.is_file():
            return
        try:
            data = json.loads(self._pid_path.read_text(encoding="utf-8"))
            old_pid = int(data.get("pid", 0))
            if old_pid > 0:
                cmdline_file = Path(f"/proc/{old_pid}/cmdline")
                if cmdline_file.is_file():
                    cmdline = cmdline_file.read_text(encoding="utf-8", errors="ignore")
                    if "llama-server" in cmdline:
                        logger.info("Terminating stale managed llama-server PID %d on port %d", old_pid, self.config.port)
                        os.kill(old_pid, 15)
                        for _ in range(20):
                            if not cmdline_file.is_file():
                                break
                            time.sleep(0.1)
                        if cmdline_file.is_file():
                            os.kill(old_pid, 9)
        except Exception as exc:
            logger.debug("Ignoring stale pidfile cleanup error: %s", exc)
        finally:
            try:
                self._pid_path.unlink(missing_ok=True)
            except OSError:
                pass

    def build_command(self, engine: ConcreteEngine) -> list[str]:
        rt_dir = runtime_dir_for_engine(self.runtimes_root, engine)
        binary = rt_dir / "bin" / "llama-server"
        if not binary.is_file():
            raise FileNotFoundError(f"llama-server binary not found for engine {engine}: {binary}")

        threads = self._compute_threads()
        ngl = 0 if engine == "intel-cpu" else self.config.gpu_layers

        cmd = [
            str(binary),
            "-m",
            str(self.model_path),
            "--host",
            self.config.host,
            "--port",
            str(self.config.port),
            "-c",
            str(self.config.context_size),
            "-np",
            str(self.config.parallel_slots),
            "-t",
            str(threads),
            "-ngl",
            str(ngl),
            "--no-webui",
            *NON_REASONING_SERVER_FLAGS,
        ]
        if engine != "intel-cpu":
            cmd.extend(["--main-gpu", "0"])
        return cmd

    def start(self) -> dict[str, Any]:
        """Start the supervised llama-server, verify readiness and chat template, with CPU fallback if enabled."""
        if self.is_healthy():
            return self.status()

        verify_model_file(self.model_path, verify_sha256=self.config.verify_sha256)
        self._cleanup_stale_pidfile()

        # Check for port conflicts with foreign processes
        if _is_port_listening(self.config.host, self.config.port):
            old_port = self.config.port
            self.config.port = _pick_free_port(self.config.host)
            self._log_path = self.state_dir / f"llama-server-{self.config.port}.log"
            self._pid_path = self.state_dir / f"llama-server-{self.config.port}.pid"
            logger.warning(
                "Port %d already in use by another process; reassigned local llama-server to port %d",
                old_port,
                self.config.port,
            )

        discovery = discover_engine(
            requested=self.config.engine,
            runtimes_root=self.runtimes_root,
            allow_cpu_fallback=self.config.allow_cpu_fallback,
        )
        self._discovery = discovery

        candidates: list[ConcreteEngine] = [discovery.selected_engine]
        if (
            self.config.allow_cpu_fallback
            and discovery.selected_engine != "intel-cpu"
            and "intel-cpu" in discovery.available_engines
        ):
            candidates.append("intel-cpu")

        last_error: Optional[Exception] = None
        for idx, engine in enumerate(candidates):
            try:
                self._launch_and_verify(engine)
                if idx > 0:
                    discovery.fallback_reason = (
                        f"Primary engine {candidates[0]} failed startup ({last_error}); fell back to {engine}"
                    )
                return self.status()
            except Exception as exc:
                last_error = exc
                logger.warning("Engine %s failed to start: %s", engine, exc)
                self.stop()

        raise RuntimeError(
            f"Failed to start local SmolLM3 llama-server (requested={self.config.engine}): {last_error}"
        )

    def _launch_and_verify(self, engine: ConcreteEngine) -> None:
        cmd = self.build_command(engine)
        env = build_engine_environment(engine, self.runtimes_root)
        nice_inc = max(0, int(self.config.nice_increment))

        def _preexec() -> None:
            if nice_inc > 0:
                try:
                    os.nice(nice_inc)
                except OSError:
                    pass

        self._log_handle = self._log_path.open("w", encoding="utf-8")
        logger.info("Starting local SmolLM3 server (%s) on %s", engine, self.base_url)
        self._process = subprocess.Popen(
            cmd,
            env=env,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=_preexec if os.name == "posix" else None,
        )
        self._active_engine = engine
        self._pid_path.write_text(
            json.dumps(
                {
                    "pid": self._process.pid,
                    "port": self.config.port,
                    "engine": engine,
                    "model": str(self.model_path),
                    "started_at": time.time(),
                }
            ),
            encoding="utf-8",
        )

        deadline = time.monotonic() + self.config.startup_timeout_s
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                log_tail = self.read_log_tail(40)
                raise RuntimeError(
                    f"llama-server ({engine}) exited prematurely with code {self._process.returncode}.\n{log_tail}"
                )
            if self.is_healthy():
                self._verify_server_contract()
                return
            time.sleep(0.25)

        log_tail = self.read_log_tail(40)
        raise TimeoutError(
            f"llama-server ({engine}) did not become healthy within {self.config.startup_timeout_s}s.\n{log_tail}"
        )

    def _verify_server_contract(self) -> None:
        """Verify model availability and chat template compatibility via /props and /v1/models."""
        props = self._http_get_json("/props", timeout=5.0)
        chat_template = str(props.get("chat_template", ""))
        if "enable_thinking" not in chat_template and "/no_think" not in chat_template:
            raise RuntimeError(
                "Loaded GGUF model chat_template does not support SmolLM3 non-reasoning (/no_think / enable_thinking)"
            )
        models_resp = self._http_get_json("/v1/models", timeout=5.0)
        if not models_resp.get("data"):
            raise RuntimeError("llama-server /v1/models returned empty model list")
        self._verified_props = {
            "default_generation_settings": props.get("default_generation_settings", {}),
            "total_slots": props.get("total_slots", 1),
            "model_path": props.get("model_path", str(self.model_path)),
            "chat_template_verified": True,
        }

    def is_healthy(self) -> bool:
        if self._process is None or self._process.poll() is not None:
            return False
        try:
            resp = self._http_get_json("/health", timeout=1.5)
            return resp.get("status") == "ok"
        except Exception:
            return False

    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        """Tokenize text using the active llama-server /tokenize endpoint."""
        if not text:
            return []
        if self.is_healthy():
            try:
                payload = {"content": text, "add_special": add_special}
                resp = self._http_post_json("/tokenize", payload, timeout=3.0)
                tokens = resp.get("tokens")
                if isinstance(tokens, list):
                    return [int(t) for t in tokens]
            except Exception as exc:
                logger.debug("Fallback tokenizer used because /tokenize failed: %s", exc)
        # Deterministic conservative fallback when server is offline (approx 1 token per 3.5 chars / word piece)
        words = text.split()
        approx_count = max(len(words), (len(text) + 3) // 4)
        return list(range(approx_count))

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text, add_special=False))

    def read_log_tail(self, lines: int = 30) -> str:
        if not self._log_path.is_file():
            return ""
        try:
            content = self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(content[-lines:])
        except OSError:
            return ""

    def status(self) -> dict[str, Any]:
        return {
            "running": self.is_healthy(),
            "pid": self.pid,
            "requested_engine": self.config.engine,
            "active_engine": self._active_engine,
            "fallback_reason": self._discovery.fallback_reason if self._discovery else None,
            "base_url": self.base_url,
            "v1_base_url": self.v1_base_url,
            "model_path": str(self.model_path),
            "context_size": self.config.context_size,
            "parallel_slots": self.config.parallel_slots,
            "verified_props": self._verified_props,
            "log_path": str(self._log_path),
        }

    def stop(self) -> None:
        proc = self._process
        self._process = None
        self._active_engine = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=self.config.shutdown_timeout_s)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except Exception as exc:
                logger.debug("Error stopping llama-server: %s", exc)
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None
        try:
            self._pid_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _http_get_json(self, path: str, timeout: float = 3.0) -> dict[str, Any]:
        req = Request(f"{self.base_url}{path}", method="GET")
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _http_post_json(self, path: str, payload: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def __enter__(self) -> "LocalServerManager":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
