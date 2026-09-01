#!/usr/bin/env python3
"""
Pick the best GPU(s) for Ollama on a shared Exxact server.

When some GPUs are occupied by other jobs, selects the device(s) with the
most free VRAM and returns Ollama ``num_gpu`` settings for hybrid offload.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class GpuInfo:
    index: int
    memory_free_mib: int
    memory_total_mib: int


def query_gpus() -> List[GpuInfo]:
    """Query GPU free memory via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []

    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append(GpuInfo(int(parts[0]), int(parts[1]), int(parts[2])))
    return gpus


def select_ollama_gpu_config(
    min_vram_mib_for_full: int = 70000,
    min_vram_mib_for_partial: int = 4000,
) -> Tuple[str, int, str]:
    """
    Choose CUDA_VISIBLE_DEVICES and Ollama num_gpu for llama4:16x17b (~67 GB).

    Returns
    -------
    cuda_visible_devices : str
        Comma-separated GPU indices (empty = let Ollama decide / CPU).
    num_gpu : int
        Layers on GPU (-1 = max, 0 = CPU only).
    mode : str
        ``full``, ``partial``, or ``cpu``.
    """
    gpus = query_gpus()
    if not gpus:
        return "", 0, "cpu"

    # Sort by free memory descending
    ranked = sorted(gpus, key=lambda g: g.memory_free_mib, reverse=True)
    best = ranked[0]

    # Enough VRAM on one GPU for full offload
    if best.memory_free_mib >= min_vram_mib_for_full:
        return str(best.index), -1, "full"

    # Combine GPUs with meaningful free memory (> 4 GB each)
    usable = [g for g in ranked if g.memory_free_mib >= min_vram_mib_for_partial]
    if usable:
        total_free = sum(g.memory_free_mib for g in usable)
        devices = ",".join(str(g.index) for g in sorted(usable, key=lambda g: g.index))
        if total_free >= min_vram_mib_for_full:
            return devices, -1, "full"
        # Partial offload: ~1 layer per 500 MB free (rough heuristic for 67B MoE)
        num_layers = max(1, min(40, total_free // 500))
        return devices, num_layers, "partial"

    # All GPUs saturated — CPU inference
    return "", 0, "cpu"


def print_gpu_status() -> None:
    """Print GPU table and recommended Ollama config."""
    gpus = query_gpus()
    cuda_dev, num_gpu, mode = select_ollama_gpu_config()
    print("GPU status:")
    for g in gpus:
        print(f"  GPU {g.index}: {g.memory_free_mib} MiB free / {g.memory_total_mib} MiB")
    print(f"Recommended: CUDA_VISIBLE_DEVICES={cuda_dev or '(none)'} num_gpu={num_gpu} mode={mode}")


if __name__ == "__main__":
    print_gpu_status()
