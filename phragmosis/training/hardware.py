"""Hardware detection and resource monitoring.

Every number reported here is measured; values that the platform does not
expose (for example CPU temperature inside many virtual machines) are
reported as None and shown as "n/a" - they are never estimated or invented.
"""
from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import psutil

log = logging.getLogger(__name__)


@dataclass
class GpuInfo:
    index: int
    name: str
    vendor: str  # nvidia, amd, apple, unknown
    backend: str  # cuda, rocm, mps, none
    memory_total_mb: Optional[int] = None
    usable_by_torch: bool = False


@dataclass
class HardwareInfo:
    cpu_model: str
    physical_cores: Optional[int]
    logical_cores: int
    memory_total_mb: int
    memory_available_mb: int
    gpus: list[GpuInfo] = field(default_factory=list)
    torch_version: Optional[str] = None
    torch_device: str = "cpu"  # the torch device string the PyTorch trainer would use
    torch_backend: str = "cpu"  # cuda (NVIDIA), rocm (AMD, also addressed as "cuda" by torch), mps, cpu
    os: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gpus"] = [asdict(g) for g in self.gpus]
        return d


def _cpu_model() -> str:
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
            if out.stdout.strip():
                return out.stdout.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown CPU"


def _nvidia_smi(query: str) -> list[list[str]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5
        )
        if out.returncode != 0:
            return []
        return [[c.strip() for c in line.split(",")] for line in out.stdout.strip().splitlines() if line.strip()]
    except Exception:
        return []


def _rocm_smi_json(args: list[str]) -> dict:
    exe = shutil.which("rocm-smi")
    if not exe:
        return {}
    try:
        import json

        out = subprocess.run([exe, *args, "--json"], capture_output=True, text=True, timeout=5)
        return json.loads(out.stdout) if out.returncode == 0 and out.stdout.strip() else {}
    except Exception:
        return {}


def detect(probe_torch: bool = True) -> HardwareInfo:
    vm = psutil.virtual_memory()
    info = HardwareInfo(
        cpu_model=_cpu_model(),
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        memory_total_mb=vm.total >> 20,
        memory_available_mb=vm.available >> 20,
        os=f"{platform.system()} {platform.release()}",
    )
    # GPUs visible to vendor tools
    for i, row in enumerate(_nvidia_smi("name,memory.total")):
        try:
            info.gpus.append(GpuInfo(i, row[0], "nvidia", "cuda", int(float(row[1]))))
        except (IndexError, ValueError):
            pass
    rocm = _rocm_smi_json(["--showproductname", "--showmeminfo", "vram"])
    for i, (card, vals) in enumerate(sorted(rocm.items())):
        if not card.startswith("card"):
            continue
        name = vals.get("Card series") or vals.get("Card model") or card
        total = vals.get("VRAM Total Memory (B)")
        info.gpus.append(GpuInfo(i, str(name), "amd", "rocm", int(total) >> 20 if total else None))

    if probe_torch:
        try:
            import torch

            info.torch_version = torch.__version__
            if torch.cuda.is_available():
                backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
                vendor = "amd" if backend == "rocm" else "nvidia"
                for i in range(torch.cuda.device_count()):
                    name = torch.cuda.get_device_name(i)
                    mem = torch.cuda.get_device_properties(i).total_memory >> 20
                    match = next((g for g in info.gpus if g.vendor == vendor and g.index == i), None)
                    if match:
                        match.usable_by_torch = True
                    else:
                        info.gpus.append(GpuInfo(i, name, vendor, backend, mem, True))
                info.torch_device = "cuda:0"  # ROCm builds of PyTorch also use the "cuda" device type
                info.torch_backend = backend
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                info.gpus.append(GpuInfo(0, "Apple GPU", "apple", "mps", None, True))
                info.torch_device = "mps"
                info.torch_backend = "mps"
        except Exception as exc:  # torch missing or broken: CPU training still works
            log.info("PyTorch not usable: %s", exc)
    return info


@dataclass
class ResourceSample:
    ts: float
    cpu_percent: float  # whole system, 0..100
    process_cpu_percent: Optional[float]  # monitored process tree, can exceed 100 on multi-core
    memory_used_percent: float
    memory_available_mb: int
    process_rss_mb: Optional[int]
    cpu_temp_c: Optional[float]
    gpu_util_percent: Optional[float] = None
    gpu_mem_used_mb: Optional[int] = None
    gpu_temp_c: Optional[float] = None


def cpu_temperature() -> Optional[float]:
    if not hasattr(psutil, "sensors_temperatures"):
        return None
    try:
        temps = psutil.sensors_temperatures()
    except Exception:
        return None
    best = None
    for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz"):
        for entry in temps.get(key, []):
            if entry.current and entry.current > 0:
                best = max(best or 0.0, float(entry.current))
        if best is not None:
            return best
    return None


class Monitor:
    """Samples system and process-tree resource usage."""

    def __init__(self):
        self._procs: dict[int, psutil.Process] = {}
        psutil.cpu_percent(None)

    def _tree(self, pid: Optional[int]) -> list[psutil.Process]:
        if not pid:
            return []
        try:
            root = psutil.Process(pid)
            procs = [root] + root.children(recursive=True)
        except psutil.Error:
            return []
        out = []
        for p in procs:
            cached = self._procs.get(p.pid)
            if cached is None:
                cached = p
                try:
                    cached.cpu_percent(None)  # prime the counter
                except psutil.Error:
                    continue
                self._procs[p.pid] = cached
            out.append(cached)
        return out

    def sample(self, pid: Optional[int] = None) -> ResourceSample:
        vm = psutil.virtual_memory()
        procs = self._tree(pid)
        pcpu, rss = None, None
        if procs:
            pcpu, rss = 0.0, 0
            for p in procs:
                try:
                    pcpu += p.cpu_percent(None)
                    rss += p.memory_info().rss
                except psutil.Error:
                    pass
            rss >>= 20
        s = ResourceSample(
            ts=time.time(),
            cpu_percent=psutil.cpu_percent(None),
            process_cpu_percent=pcpu,
            memory_used_percent=vm.percent,
            memory_available_mb=vm.available >> 20,
            process_rss_mb=rss,
            cpu_temp_c=cpu_temperature(),
        )
        rows = _nvidia_smi("utilization.gpu,memory.used,temperature.gpu")
        if rows:
            try:
                s.gpu_util_percent = float(rows[0][0])
                s.gpu_mem_used_mb = int(float(rows[0][1]))
                s.gpu_temp_c = float(rows[0][2])
            except (IndexError, ValueError):
                pass
        else:
            rocm = _rocm_smi_json(["--showuse", "--showtemp", "--showmemuse"])
            for card, vals in sorted(rocm.items()):
                if not card.startswith("card"):
                    continue
                for k, v in vals.items():
                    try:
                        if k.startswith("GPU use"):
                            s.gpu_util_percent = float(v)
                        elif "Temperature" in k and "edge" in k.lower():
                            s.gpu_temp_c = float(v)
                    except (TypeError, ValueError):
                        pass
                break
        return s
