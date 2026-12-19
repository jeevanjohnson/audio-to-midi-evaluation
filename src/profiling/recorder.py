"""Measure time, memory and CPU / GPU use while a block of code runs.

Usage:
    with ResourceRecorder() as recorder:
        run_system()
    usage = recorder.usage
"""

import platform
import threading
import time
from dataclasses import dataclass
from types import TracebackType

import psutil

SAMPLE_INTERVAL_S: float = 0.1
BYTES_PER_MB: int = 1024 * 1024


@dataclass(frozen=True)
class ResourceUsage:
    wall_seconds: float
    peak_ram_mb: float
    mean_cpu_percent: float
    peak_gpu_memory_mb: float | None
    mean_gpu_percent: float | None
    torch_peak_reserved_mb: float | None


class GpuReader:
    """Reads NVML for GPU 0. Every method returns None when there is no NVIDIA GPU."""

    def __init__(self) -> None:
        self.handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self.pynvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.handle = None

    def memory_mb(self) -> float | None:
        if self.handle is None:
            return None
        return self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / BYTES_PER_MB

    def utilization_percent(self) -> float | None:
        if self.handle is None:
            return None
        return float(self.pynvml.nvmlDeviceGetUtilizationRates(self.handle).gpu)

    def name(self) -> str | None:
        if self.handle is None:
            return None
        return self.pynvml.nvmlDeviceGetName(self.handle)


def process_tree_ram_mb(process: psutil.Process) -> float:
    total = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return total / BYTES_PER_MB


def machine_description() -> dict[str, str | int | float | None]:
    gpu = GpuReader()
    try:
        import torch

        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    return {
        "gpu": gpu.name(),
        "cpu_count": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / BYTES_PER_MB / 1024, 1),
        "os": platform.platform(),
        "torch": torch_version,
    }


def torch_cuda_ready() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and torch.cuda.is_initialized()


def reset_torch_peak() -> None:
    if torch_cuda_ready():
        import torch

        torch.cuda.reset_peak_memory_stats()


def torch_peak_reserved_mb() -> float | None:
    if not torch_cuda_ready():
        return None
    import torch

    return torch.cuda.max_memory_reserved() / BYTES_PER_MB


class ResourceRecorder:
    """GPU memory is measured against gpu_baseline_mb when given.

    Pass the device memory read before this process loaded any model, so
    the model weights count toward the system's usage.
    """

    def __init__(self, gpu_baseline_mb: float | None = None) -> None:
        self.process = psutil.Process()
        self.gpu = GpuReader()
        self.stop_event = threading.Event()
        self.ram_samples: list[float] = []
        self.cpu_samples: list[float] = []
        self.gpu_memory_samples: list[float] = []
        self.gpu_use_samples: list[float] = []
        self.idle_gpu_memory_mb: float | None = gpu_baseline_mb
        self.started_at = 0.0
        self.usage: ResourceUsage | None = None
        self.thread = threading.Thread(target=self.sample_until_stopped, daemon=True)

    def take_sample(self) -> None:
        self.ram_samples.append(process_tree_ram_mb(self.process))
        self.cpu_samples.append(psutil.cpu_percent(interval=None))
        gpu_memory = self.gpu.memory_mb()
        gpu_use = self.gpu.utilization_percent()
        if gpu_memory is not None and gpu_use is not None:
            self.gpu_memory_samples.append(gpu_memory)
            self.gpu_use_samples.append(gpu_use)

    def sample_until_stopped(self) -> None:
        while not self.stop_event.wait(SAMPLE_INTERVAL_S):
            self.take_sample()

    def __enter__(self) -> "ResourceRecorder":
        if self.idle_gpu_memory_mb is None:
            self.idle_gpu_memory_mb = self.gpu.memory_mb()
        reset_torch_peak()
        psutil.cpu_percent(interval=None)
        self.started_at = time.perf_counter()
        self.thread.start()
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        wall_seconds = time.perf_counter() - self.started_at
        self.stop_event.set()
        self.thread.join()
        self.take_sample()
        self.usage = self.summarize(wall_seconds)

    def summarize(self, wall_seconds: float) -> ResourceUsage:
        peak_gpu = None
        mean_gpu = None
        if self.gpu_memory_samples and self.idle_gpu_memory_mb is not None:
            peak_gpu = max(self.gpu_memory_samples) - self.idle_gpu_memory_mb
            mean_gpu = sum(self.gpu_use_samples) / len(self.gpu_use_samples)
        return ResourceUsage(
            wall_seconds=wall_seconds,
            peak_ram_mb=max(self.ram_samples),
            mean_cpu_percent=sum(self.cpu_samples) / len(self.cpu_samples),
            peak_gpu_memory_mb=peak_gpu,
            mean_gpu_percent=mean_gpu,
            torch_peak_reserved_mb=torch_peak_reserved_mb(),
        )
