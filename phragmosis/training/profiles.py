"""Training resource profiles and the safety rules that apply to all of them.

A profile decides how much of the machine a training session may use:
CPU threads for self-play and the CPU trainer, the share of available memory
the training data may occupy, and the GPU batch size. Utilisation is only
raised where it helps: self-play scales with every core, while the CPU
trainer is not given more threads than its data can keep busy.
"""
from __future__ import annotations

from dataclasses import dataclass

from .hardware import HardwareInfo


@dataclass(frozen=True)
class Profile:
    key: str
    title: str
    cpu_fraction: float  # share of logical cores
    memory_fraction: float  # share of *available* memory for training data
    gpu_batch: int  # batch size on a GPU
    description: str


PROFILES: dict[str, Profile] = {
    "balanced": Profile(
        "balanced", "Balanced", 0.5, 0.25, 16384,
        "Uses about half of the CPU cores and a quarter of the free memory. The computer stays responsive.",
    ),
    "performance": Profile(
        "performance", "Performance", 0.75, 0.45, 32768,
        "Uses about three quarters of the CPU cores and up to 45% of the free memory.",
    ),
    "maximum": Profile(
        "maximum", "Maximum Training", 0.95, 0.65, 65536,
        "Targets about 95% CPU/GPU load where it speeds up training; up to 65% of the free memory. "
        "Use when the computer is otherwise idle.",
    ),
}


@dataclass(frozen=True)
class SafetyLimits:
    cpu_temp_pause_c: float = 90.0  # pause work above this temperature ...
    cpu_temp_resume_c: float = 80.0  # ... and resume below this one
    gpu_temp_pause_c: float = 87.0
    gpu_temp_resume_c: float = 77.0
    min_available_memory_mb: int = 1024  # pause when free memory drops below this
    min_available_memory_percent: float = 7.5
    critical_seconds: float = 120.0  # stop gracefully if a pause condition persists this long


@dataclass(frozen=True)
class ResourcePlan:
    profile: Profile
    datagen_threads: int
    trainer_threads: int
    memory_budget_mb: int
    trainer_backend: str  # "torch" or "cpp"
    torch_device: str
    torch_backend: str
    gpu_batch: int

    def describe(self) -> list[str]:
        lines = [
            f"Profile: {self.profile.title}",
            f"Self-play threads: {self.datagen_threads}",
            f"Trainer: {'PyTorch on ' + self.torch_backend.upper() + ' GPU' if self.trainer_backend == 'torch' else 'built-in C++ trainer'}"
            f" ({self.trainer_threads} CPU threads)",
            f"Memory budget for training data: {self.memory_budget_mb} MB",
        ]
        if self.trainer_backend == "torch" and self.torch_device != "cpu":
            lines.append(f"GPU batch size: {self.gpu_batch}")
        return lines


def plan(hw: HardwareInfo, profile_key: str, prefer_gpu: bool = True) -> ResourcePlan:
    prof = PROFILES[profile_key]
    logical = max(1, hw.logical_cores)
    threads = max(1, int(logical * prof.cpu_fraction + 1e-9))
    if prof.key == "maximum":
        threads = max(1, min(logical, round(logical * prof.cpu_fraction)))
    memory_budget = max(256, int(hw.memory_available_mb * prof.memory_fraction))
    gpu = prefer_gpu and hw.torch_device != "cpu"
    return ResourcePlan(
        profile=prof,
        datagen_threads=threads,
        trainer_threads=threads,
        memory_budget_mb=memory_budget,
        trainer_backend="torch" if gpu else "cpp",
        torch_device=hw.torch_device if gpu else "cpu",
        torch_backend=hw.torch_backend if gpu else "cpu",
        gpu_batch=prof.gpu_batch,
    )
