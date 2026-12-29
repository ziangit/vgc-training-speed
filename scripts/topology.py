"""Read-only local CPU placement and GPU proximity. No host identifiers."""

from pathlib import Path
import os
import json
import subprocess
import shutil


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def snapshot():
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    groups = {}
    for c in cpus:
        root = Path(f"/sys/devices/system/cpu/cpu{c}")
        package = read(root / "topology/physical_package_id")
        smt = read(root / "topology/thread_siblings_list")
        caches = [
            p for p in (root / "cache").glob("index*") if read(p / "level") == "3"
        ]
        group = read(caches[0] / "shared_cpu_list") if caches else None
        key = f"socket={package} L3={group}"
        groups.setdefault(key, {}).setdefault(smt or f"unknown-{c}", []).append(c)
    root = Path("/sys/fs/cgroup")
    fields = [
        "cpu.max",
        "memory.max",
        "memory.current",
        "cpuset.cpus.effective",
        "cpu/cpu.cfs_period_us",
        "cpu/cpu.cfs_quota_us",
        "memory/memory.limit_in_bytes",
    ]
    out = dict(
        allowed_threads=len(cpus) if cpus else None,
        groups=groups,
        cgroup_mount_root={key: read(root / key) for key in fields},
        cuda_visible_devices_set="CUDA_VISIBLE_DEVICES" in os.environ,
        gpu_inventory=None,
    )
    if shutil.which("nvidia-smi"):
        try:
            cmd = [
                "nvidia-smi",
                "--query-gpu=index,name,pci.bus_id,power.limit,memory.total",
                "--format=csv,noheader,nounits",
            ]
            lines = subprocess.check_output(
                cmd, timeout=10, text=True, stderr=subprocess.DEVNULL
            )
            gpu = []
            for line in lines.splitlines():
                idx, model, bus, watts, memory = [v.strip() for v in line.split(",")]
                node = read(
                    Path("/sys/bus/pci/devices") / bus.lower()[-12:] / "numa_node"
                )
                gpu.append(
                    dict(index=idx, model=model, watts=watts, mib=memory, numa=node)
                )
            out["gpu_inventory"] = gpu
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return out


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2))
