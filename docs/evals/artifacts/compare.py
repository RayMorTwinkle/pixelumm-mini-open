"""Pair offline baseline and current probes in temporary source trees."""
import argparse
import difflib
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODULES = ("__init__", "attention", "config", "flow", "generate", "model", "patchify",
           "rope3d", "sequence", "train")
FILES = [f"pixelmini/{name}.py" for name in MODULES]


def write_tree(root, contents):
    for name, data in contents.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def read_tree(root):
    return {name: (root / name).read_bytes() for name in FILES}


def fingerprints(tree):
    return {name: hashlib.sha256(data).hexdigest() for name, data in tree.items()}


def make_patch(current, previous):
    diff = []
    for name in FILES:
        diff.extend(difflib.unified_diff(current[name].decode().splitlines(True),
                                         previous[name].decode().splitlines(True),
                                         fromfile=f"a/{name}", tofile=f"b/{name}"))
    return "".join(diff).encode()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def describe(samples):
    median = statistics.median(samples)
    return {"windows": len(samples), "median": median, "min": min(samples), "max": max(samples),
            "median_abs_deviation": statistics.median(abs(s - median) for s in samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Destination for this run")
    parser.add_argument("--baseline-ref", help="Read snapshot files from this local Git ref")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    script = HERE / "probe.py"
    current = read_tree(ROOT)
    order = ["baseline", "refactor", "refactor", "baseline"]
    results = {stage: [] for stage in set(order)}
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        write_tree(tmp / "refactor", current)
        if args.baseline_ref:
            git = ["git", "-C", str(ROOT)]
            original = subprocess.check_output([*git, "rev-parse", "--verify", args.baseline_ref + "^{commit}"],
                                               text=True).strip()
            baseline = {f: subprocess.check_output([*git, "show", f"{original}:{f}"]) for f in FILES}
            write_tree(tmp / "baseline", baseline)
        else:
            fixture = json.loads((HERE / "source_manifest.json").read_text())
            original = fixture["baseline_commit"]
            write_tree(tmp / "baseline", current)
            subprocess.run(["git", "apply", "--no-index", str(HERE / "baseline.patch")],
                           cwd=tmp / "baseline", check=True)
            baseline = read_tree(tmp / "baseline")
            if fingerprints(baseline) != fixture["baseline_sha256"]:
                raise SystemExit("Reconstructed source differs from the recorded baseline.")
        for index, label in enumerate(order):
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "VECLIB_MAXIMUM_THREADS": "1"}
            command = [sys.executable, "-I", str(script), "--source", str(tmp / label),
                       "--checkpoint", str(tmp / "original-toy-checkpoint.pt")]
            if index == 0:
                command.append("--record-checkpoint")
            raw = subprocess.check_output(command, cwd=tmp, env=env, text=True)
            results[label].append(json.loads(raw))
    patch = make_patch(current, baseline)
    manifest = {"baseline_commit": original, "baseline_sha256": fingerprints(baseline),
                "refactor_sha256": fingerprints(current),
                "probe_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "reverse_patch_sha256": hashlib.sha256(patch).hexdigest()}
    summary = {"schedule": order}
    for label in ("baseline", "refactor"):
        runs = results[label]
        # Deterministic outputs must agree across independent processes.
        for field in ("geometry", "routing", "flow", "environment"):
            if runs[0][field] != runs[1][field]:
                raise RuntimeError(f"Non-repeatable {label} {field}: inspect each run.")
        rate = [x for run in runs for x in run["throughput"]["tokens_per_second"]]
        latency = [x for run in runs for x in run["guided_sampling"]["milliseconds_per_image"]]
        summary[label] = {k: runs[0][k] for k in ("environment", "geometry", "flow", "routing")}
        summary[label]["forward_tokens_per_second"] = describe(rate)
        summary[label]["cfg_milliseconds_per_image"] = describe(latency)
        dump(out / f"{label}.json", {"label": label, "probe_runs": runs})
    dump(out / "comparison.json", summary)
    dump(out / "source_manifest.json", manifest)
    (out / "baseline.patch").write_bytes(patch)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
