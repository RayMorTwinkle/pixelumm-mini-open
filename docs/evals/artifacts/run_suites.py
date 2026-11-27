"""Run the historical and current pytest suites offline, in isolated source trees."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import pytest
import torch
import transformers

from compare import FILES, ROOT, dump, fingerprints, read_tree, write_tree

PIN = "c1899de289a04d12100db370d81485cdf75e47ca"
TOKENIZER = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
HISTORICAL = ["tests/__init__.py", "tests/test_core.py", "tests/test_flow_batch_weights.py"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default="backup1126")
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    token_files = {name: (args.tokenizer_dir / name).read_bytes() for name in TOKENIZER}
    if fingerprints(token_files) != TOKENIZER:
        raise SystemExit("The tokenizer differs from the pinned public files.")
    git = ["git", "-C", str(ROOT)]
    commit = subprocess.check_output([*git, "rev-parse", "--verify", args.baseline_ref + "^{commit}"],
                                     text=True).strip()
    backup = {name: subprocess.check_output([*git, "show", f"{commit}:{name}"]) for name in FILES + HISTORICAL}
    current = read_tree(ROOT)
    current["pixelmini/toy.py"] = (ROOT / "pixelmini/toy.py").read_bytes()
    tests = {str(f.relative_to(ROOT)): f.read_bytes() for f in sorted((ROOT / "tests").glob("*.py"))}
    env_options = {key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                        "VECLIB_MAXIMUM_THREADS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
                                        "HF_HUB_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "PYTHONDONTWRITEBYTECODE")}
    env_options.update(TOKENIZERS_PARALLELISM="false", PYTHONHASHSEED="0")
    command = ["-m", "pytest", "tests", "-q", "--tb=line", "-p", "no:cacheprovider"]
    results = {}
    suites = {"baseline-tests": backup,
              "refactor-historical-tests": {**backup, **current},
              "refactor-tests": {**current, **tests}}
    with tempfile.TemporaryDirectory() as temp:
        for name, files in suites.items():
            tree = Path(temp) / name
            write_tree(tree, files)
            write_tree(tree / "Qwen/Qwen3-0.6B", token_files)
            env = {**os.environ, **env_options, "HF_HOME": str(tree / "empty-hf-home")}
            run = subprocess.run([sys.executable, *command], cwd=tree, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (out / (name + ".log")).write_bytes(run.stdout)
            results[name] = {"exit_code": run.returncode, "files_sha256": fingerprints(files)}
    dump(out / "test-environment.json", {
        "baseline_commit": commit, "python": platform.python_version(), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "pytest": pytest.__version__, "env": env_options,
        "command": ["python", *command], "tokenizer_repo": "Qwen/Qwen3-0.6B",
        "tokenizer_revision": PIN, "tokenizer_sha256": TOKENIZER, "suites": results,
    })
    for name, result in results.items():
        print(f"{name} exit={result['exit_code']}")
    if any(r["exit_code"] for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
