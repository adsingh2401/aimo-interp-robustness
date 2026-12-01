"""Run the whole data-generation pipeline across GPUs, longest job first.

    python datagen/scheduler.py --gpus 0 1 3 4 --limit 200          # main run
    python datagen/scheduler.py --gpus 0 1 4 --limit 20 --tag smoke  # smoke test

Each GPU worker takes the next job whose dependencies are done. Every job script is itself
resumable, and finished jobs leave a marker in logs/<tag>/done/, so rerunning the scheduler after
a crash or reboot continues where it stopped. Labels are computed at the end (CPU).

A worker holds logs/gpu<N>.lock while it runs a job, so several schedulers (or a manual job run
under `flock logs/gpu<N>.lock ...`) never start on the same GPU.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = [  # (model, effort, relative sampling cost, max problems) -- most expensive first
    # DeepSeek, Qwen and Skywork hit the 24k first-pass cap on ~3/4 of traces; extend.py continues
    # those to 64k, so they label fewer problems.
    ("openai/gpt-oss-120b", "high", 35, 200),
    ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "default", 34, 100),
    ("allenai/Olmo-3-7B-Think", "default", 34, 200),
    ("Qwen/Qwen3.5-4B", "default", 32, 100),
    ("Skywork/Skywork-OR1-Math-7B", "default", 32, 100),
    ("openai/gpt-oss-120b", "medium", 26, 200),
    ("openai/gpt-oss-120b", "low", 7, 200),
]


@dataclass
class Job:
    name: str
    cmd: list[str]
    cost: float
    deps: list[str] = field(default_factory=list)


def build_jobs(limit: int) -> list[Job]:
    py = sys.executable
    jobs = [Job("perturb", [py, "datagen/perturb.py", "--limit", str(limit)], 4)]
    for model, effort, cost, max_problems in CONFIGS:
        tag = f"{model.split('/')[-1]}@{effort}"
        lim = str(min(limit, max_problems))
        base = ["--model", model, "--effort", effort, "--limit", lim]
        jobs.append(Job(f"sample:{tag}", [py, "datagen/sample.py", *base], cost, ["perturb"]))
        jobs.append(Job(f"extend:{tag}", [py, "datagen/extend.py", *base], cost / 2, [f"sample:{tag}"]))
        jobs.append(Job(f"testtime:{tag}", [py, "datagen/testtime_features.py", *base], 2.5))
        jobs.append(Job(f"hidden:{tag}", [py, "datagen/extract_features.py", *base], 0.5))
    return sorted(jobs, key=lambda j: -j.cost)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--only", nargs="*", default=None, help="job-name prefixes to run, e.g. sample testtime")
    args = ap.parse_args()

    logdir = ROOT / "logs" / args.tag
    (logdir / "done").mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args.limit)
    if args.only:
        jobs = [j for j in jobs if any(j.name.startswith(p) for p in args.only)]
    marker = lambda name: logdir / "done" / name.replace("/", "_")
    lock = threading.Lock()
    claimed: set[str] = {j.name for j in jobs if marker(j.name).exists()}
    failed: set[str] = set()

    def next_job() -> Job | None | str:
        with lock:
            pending = [j for j in jobs if j.name not in claimed]
            if not pending:
                return None
            for j in pending:
                if any(d in failed for d in j.deps):
                    claimed.add(j.name)
                    failed.add(j.name)
                    continue
                if all(marker(d).exists() or d not in {x.name for x in jobs} for d in j.deps):
                    claimed.add(j.name)
                    return j
            return "wait"

    def wait_until_free(gpu: str) -> None:
        # A finished vLLM job can hold memory for a while after exit, and other jobs or users may
        # be on the GPU; starting then fails at engine init. Wait for the GPU to be empty first.
        warned = False
        while True:
            out = subprocess.run(
                ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            ).stdout.strip()
            if out.isdigit() and int(out) < 2048:
                return
            if not warned:
                print(f"[gpu {gpu}] busy ({out} MiB used); waiting", flush=True)
                warned = True
            time.sleep(60)

    def worker(gpu: str) -> None:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        with (ROOT / "logs" / f"gpu{gpu}.lock").open("a") as lock_file:
            while True:
                fcntl.flock(lock_file, fcntl.LOCK_EX)
                try:
                    if not run_one(gpu, env):
                        break
                finally:
                    fcntl.flock(lock_file, fcntl.LOCK_UN)

    def run_one(gpu: str, env: dict) -> bool:
        """Run the next job on this GPU; False once no jobs are left."""
        while True:
            wait_until_free(gpu)
            if (job := next_job()) is None:
                return False
            if job != "wait":
                break
            time.sleep(30)
        log = logdir / f"{job.name.replace('/', '_')}.log"
        t0 = time.time()
        print(f"[gpu {gpu}] start {job.name}", flush=True)
        with log.open("a") as f:
            rc = subprocess.call(job.cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        took = (time.time() - t0) / 3600
        if rc == 0:
            marker(job.name).write_text(f"{took:.2f}h\n")
            print(f"[gpu {gpu}] done  {job.name} in {took:.2f}h", flush=True)
        else:
            with lock:
                failed.add(job.name)
            print(f"[gpu {gpu}] FAIL  {job.name} rc={rc} after {took:.2f}h (see {log})", flush=True)
        return True

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    subprocess.call([sys.executable, "datagen/label.py"], cwd=ROOT)
    print(f"finished; failed jobs: {sorted(failed) or 'none'}")


if __name__ == "__main__":
    main()
