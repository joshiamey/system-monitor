#!/usr/bin/env python3
"""
GPU / VRAM / CPU / RAM dashboard for watching LLM workloads.

Serves a single-page HTML5 dashboard (index.html) and a JSON API with
1-second samples. NVIDIA GPU stats come from nvidia-smi; CPU/RAM from
psutil. Only dependency: psutil.

Usage:
    python3 server.py            # then open http://127.0.0.1:8765
"""
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

HOST = "127.0.0.1"
PORT = 8765
SAMPLE_INTERVAL = 1.0   # seconds between samples
HISTORY_SECONDS = 300   # keep ~5 minutes of samples
INDEX = Path(__file__).with_name("index.html")
MODELS_DIR = Path("/home/ameya/LMStudio/models")

GPU_QUERY = [
    "nvidia-smi",
    "--query-gpu=name,utilization.gpu,utilization.memory,"
    "memory.used,memory.total,temperature.gpu,"
    "power.draw,power.limit,clocks.current.graphics,"
    "pcie.link.gen.current,pcie.link.width.current",
    "--format=csv,noheader,nounits",
]
APPS_QUERY = [
    "nvidia-smi",
    "--query-compute-apps=pid,process_name,used_memory",
    "--format=csv,noheader,nounits",
]

def _num(value):
    value = value.strip()
    if not value or value.startswith("[N/A]"):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def gpu_stats():
    """Return a dict of NVIDIA GPU stats, or None if unavailable."""
    try:
        out = subprocess.run(
            GPU_QUERY,
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode != 0:
            return None
        line = out.stdout.strip().splitlines()[0]
        fields = [f.strip() for f in line.split(",")]
        # name may contain commas -> take the last 10 fields as numbers
        name = ", ".join(fields[:-10])
        (util, mem_util, mem_used, mem_total, temp, power, power_limit,
         clock, pcie_gen, pcie_width) = (_num(f) for f in fields[-10:])
        return {
            "name": name,
            "util": util,
            "mem_util": mem_util,
            "mem_used": mem_used,   # MiB
            "mem_total": mem_total,  # MiB
            "temp": temp,            # °C
            "power": power,          # W
            "power_limit": power_limit,  # W
            "clock": clock,          # MHz
            "pcie_gen": pcie_gen,
            "pcie_width": pcie_width,
        }
    except Exception:
        return None


def cpu_model_name():
    """Model name from /proc/cpuinfo, e.g. 'Intel(R) Core(TM) Ultra 9 285H'."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


CPU_NAME = cpu_model_name()
CPU_THREADS = psutil.cpu_count(logical=True) or 0


def cpu_temp():
    """Hottest coretemp sensor in °C, or None."""
    try:
        for h in Path("/sys/class/hwmon").iterdir():
            try:
                if (h / "name").read_text().strip() != "coretemp":
                    continue
                vals = []
                for f in h.glob("temp*_input"):
                    try:
                        vals.append(int(f.read_text()) / 1000.0)
                    except (OSError, ValueError):
                        pass
                return max(vals) if vals else None
            except OSError:
                continue
    except OSError:
        pass
    return None


def proc_stats():
    """Top process by CPU and by memory (name + usage)."""
    top_cpu_name, top_cpu = None, 0.0
    top_mem_name, top_mem = None, 0
    for p in psutil.process_iter(["name"]):
        try:
            cpu = p.cpu_percent(interval=None)
            rss = p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if cpu > top_cpu:
            top_cpu, top_cpu_name = cpu, p.info["name"]
        if rss > top_mem:
            top_mem, top_mem_name = rss, p.info["name"]
    return {
        "cpu_name": top_cpu_name,
        "cpu_pct": top_cpu,
        "mem_name": top_mem_name,
        "mem_bytes": top_mem,
    }


def models_disk():
    """Free/total bytes of the models drive (fallback: root filesystem)."""
    try:
        du = shutil.disk_usage(MODELS_DIR if MODELS_DIR.exists() else "/")
        return {"total": du.total, "free": du.free}
    except OSError:
        return None


def compute_apps():
    """Processes currently using the GPU (pid, name, VRAM in MiB)."""
    try:
        out = subprocess.run(
            APPS_QUERY,
            capture_output=True, text=True, timeout=5,
        )
        apps = []
        for line in out.stdout.strip().splitlines():
            if not line:
                continue
            parts = line.split(", ", 2)
            if len(parts) < 3:
                continue
            apps.append({
                "pid": int(parts[0]),
                "name": parts[1],
                "mem": _num(parts[2]),
            })
        return apps
    except Exception:
        return []


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.history = deque(maxlen=HISTORY_SECONDS)
        self.current = None
        self.energy_wh = 0.0            # GPU energy integrated since start
        self._last_t = time.time()
        self._last_disk = psutil.disk_io_counters()
        self._last_net = psutil.net_io_counters()
        psutil.cpu_percent(percpu=True)  # prime the counters
        for p in psutil.process_iter():  # prime per-process CPU counters
            try:
                p.cpu_percent(interval=None)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    def sample(self):
        now = time.time()
        dt = max(now - self._last_t, 1e-6)
        self._last_t = now

        cores = psutil.cpu_percent(percpu=True)
        cpu = sum(cores) / len(cores)
        mem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        gpu = gpu_stats()

        if gpu and gpu["power"]:
            self.energy_wh += gpu["power"] * dt / 3600.0

        disk = psutil.disk_io_counters()
        net = psutil.net_io_counters()
        disk_r = disk_w = net_in = net_out = None
        if disk and self._last_disk:
            disk_r = max(0.0, disk.read_bytes - self._last_disk.read_bytes) / dt
            disk_w = max(0.0, disk.write_bytes - self._last_disk.write_bytes) / dt
        if net and self._last_net:
            net_in = max(0.0, net.bytes_recv - self._last_net.bytes_recv) / dt
            net_out = max(0.0, net.bytes_sent - self._last_net.bytes_sent) / dt
        self._last_disk = disk or self._last_disk
        self._last_net = net or self._last_net

        s = {
            "t": now,
            "cpu": cpu,
            "cores": cores,
            "load1": os.getloadavg()[0],
            "cpu_name": CPU_NAME,
            "cpu_threads": CPU_THREADS,
            "cpu_temp": cpu_temp(),
            "ram": mem.percent,
            "ram_used": mem.used,
            "ram_total": mem.total,
            "ram_avail": mem.available,
            "swap": swap.percent,
            "swap_used": swap.used,
            "swap_total": swap.total,
            "gpu": gpu,
            "energy_wh": self.energy_wh,
            "top": proc_stats(),
            "disk": models_disk(),
            "io": {"read": disk_r, "write": disk_w},
            "net": {"in": net_in, "out": net_out},
            "apps": compute_apps() if gpu else [],
        }
        if gpu and gpu["mem_total"]:
            s["vram"] = gpu["mem_used"] / gpu["mem_total"] * 100.0
        else:
            s["vram"] = None
        return s

    def run(self):
        while True:
            s = self.sample()
            with self.lock:
                self.history.append(s)
                self.current = s
            time.sleep(SAMPLE_INTERVAL)

    def snapshot(self):
        with self.lock:
            hist = [
                {
                    "t": s["t"],
                    "cpu": s["cpu"],
                    "gpu": s["gpu"]["util"] if s["gpu"] else None,
                    "ram": s["ram"],
                    "vram": s["vram"],
                    "temp": s["gpu"]["temp"] if s["gpu"] else None,
                    "power": s["gpu"]["power"] if s["gpu"] else None,
                    "disk_r": s["io"]["read"],
                    "disk_w": s["io"]["write"],
                    "net_in": s["net"]["in"],
                    "net_out": s["net"]["out"],
                }
                for s in self.history
            ]
            return {"current": self.current, "history": hist}


stats = Stats()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console quiet
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/stats":
            body = json.dumps(stats.snapshot()).encode()
            self._send(200, body, "application/json")
        else:
            self._send(404, b"not found", "text/plain")


class V6Server(ThreadingHTTPServer):
    """ThreadingHTTPServer that can bind an IPv6 address."""
    address_family = socket.AF_INET6


def main():
    threading.Thread(target=stats.run, daemon=True).start()

    # Bind both loopback stacks: browsers often resolve "localhost" to ::1
    # first, and an IPv4-only listener then looks unreachable.
    servers = [ThreadingHTTPServer((HOST, PORT), Handler)]
    try:
        servers.append(V6Server(("::1", PORT), Handler))
    except OSError:
        pass  # no IPv6 on this machine — IPv4 loopback only

    for srv in servers:
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    addrs = ", ".join(f"http://{srv.server_address[0]}:{PORT}" for srv in servers)
    print(f"Dashboard running at {addrs}  (Ctrl+C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()