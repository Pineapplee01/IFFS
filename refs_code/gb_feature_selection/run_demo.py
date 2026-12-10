"""One-command offline pipeline. Run with the same Python used to install dependencies."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
FS = (ROOT / "gbfs").is_dir()


def main():
    parser = argparse.ArgumentParser(description="Generate offline data, run all baselines, evaluate, and build an offline HTML report.")
    parser.add_argument("--workspace", type=Path, help="New or empty output directory (default: outputs/<unique-id>)")
    parser.add_argument("--device", default="cpu", help="SSL only: cpu, cuda or cuda:N")
    parser.add_argument("--prepared-data", type=Path, help="An existing prepared bundle; skips sample generation")
    parser.add_argument("--evaluate", action="store_true", help="For external/prepared data: evaluate frozen models after fitting (default: train only)")
    parser.add_argument("--config", type=Path, help="JSON config; default: configs/demo.json")
    parser.add_argument("--fsnid-dir", type=Path, help="FS only: external FSNID artifacts with matching data and training-row provenance")
    args = parser.parse_args()
    if args.fsnid_dir and not FS: parser.error("--fsnid-dir is only valid for feature selection")
    if args.prepared_data and not (args.prepared_data / "manifest.json").is_file(): parser.error("missing prepared manifest.json")
    dest = (args.workspace or (ROOT / "outputs" / (dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]))).resolve()
    if dest.is_dir() and any(dest.iterdir()):
        parser.error("Output directory is not empty. Use a NEW directory; existing experiments are never overwritten.")
    if FS and args.device != "cpu":
        parser.error("The feature-selection demo uses CPU; --device is for the semi-supervised project.")
    dest.mkdir(parents=True, exist_ok=True)
    dat, jobs, cfg = dest / "data", dest / "results", ROOT / "configs" / "demo.json"
    dat = args.prepared_data.resolve() if args.prepared_data else dat
    cfg = args.config.resolve() if args.config else cfg
    do_eval = not args.prepared_data or args.evaluate
    commands = [] if args.prepared_data else [("generate", ["data_io.py", "demo", "--out", dat])]
    if FS:
        commands += [
            ("fit", ["-m", "gbfs", "fit", "--data", dat, "--out", jobs, "--config", cfg] + (["--fsnid-dir", args.fsnid_dir.resolve()] if args.fsnid_dir else [])),
            ("evaluate", ["-m", "gbfs", "evaluate", "--data", dat, "--run", jobs])]
    else:
        work = dest / "masked"
        commands += [
            ("mask", ["-m", "gbssl", "prepare", "--data", dat, "--config", cfg, "--out", work]),
            ("train", ["-m", "gbssl", "train", "--work", work, "--out", jobs, "--device", args.device]),
            ("evaluate", ["-m", "gbssl", "evaluate", "--work", work, "--runs", jobs])]
    if do_eval:
        note = [] if args.prepared_data else ["--demo"]
        commands.append(("report", ["scripts/report.py", "--results", jobs, "--out", dest / "report.html", *note]))
    else:
        commands = [entry for entry in commands if entry[0] != "evaluate"]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(key, "1")
    steps = []
    manifest = dest / "pipeline.json"
    def record():
        manifest.write_text(json.dumps({"kind":"prepared_data" if args.prepared_data else "synthetic_offline_demo", "project":"gbfs" if FS else "gbssl","python":sys.version, "stages":steps}, ensure_ascii=False,indent=2), encoding="utf-8")
    for name, raw in commands:
        command = [sys.executable, *(str(s) for s in raw)]
        print(f"\n[{len(steps)+1}/{len(commands)}] {name}",flush=True)
        tic = time.perf_counter()
        with (dest / f"{name}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in process.stdout:
                print(line,end="",flush=True)
                log.write(line)
            rc=process.wait()
        steps.append({"stage":name,"argv":command[1:],"exit_code":rc,"seconds":round(time.perf_counter()-tic,3)})
        record()
        if rc:
            raise SystemExit(f"Stage '{name}' failed with code {rc}. Log: {dest / (name+'.log')}")
    if not do_eval:
        print(f"Fitted models: {jobs}. Test evaluation not performed.")
        return
    print(f"\nOffline report: {dest / 'report.html'}\nExperiment outputs: {jobs}\nStage timings: {manifest}")


if __name__ == "__main__":
    main()
