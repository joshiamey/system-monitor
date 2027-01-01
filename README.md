# system-monitor

Vibecoded GPU/VRAM/CPU/RAM dashboard for watching LLM workloads.

A tiny self-contained web dashboard (Python stdlib + psutil, single HTML file)
that samples every second and shows:

- NVIDIA GPU: utilization, VRAM, temperature, power draw, clocks, PCIe link
- CPU: overall + per-core load, temperature, model name
- RAM / swap, disk I/O, network I/O
- Top processes by CPU and memory, plus processes using the GPU
- Energy used (Wh) since start, models drive free space
- 5-minute history graph served from `/api/stats`

## Quick start

    ./run.sh

Then open <http://127.0.0.1:8765>

Requires an NVIDIA GPU with `nvidia-smi` for GPU stats (everything else works
without it). Only Python dependency: `psutil`.