#!/usr/bin/env python3
"""Prepare isolated CPU environments. Keep checkouts intact and hash all runtime edits.

Run with a Python that already provides the shared numeric stack in m2-requirements.txt.
No pip installs into the base interpreter, no editing upstream git working trees.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as meta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL"):
    os.environ[variable] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
os.environ.update(GIT_LFS_SKIP_SMUDGE="1", PYTHONDONTWRITEBYTECODE="1",
                  PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
                  PYTHONNOUSERSITE="1", GIT_TERMINAL_PROMPT="0")
ROOT = Path(os.getenv("M2_ROOT", Path(__file__).resolve().parents[1])).resolve()
ENV, REPOS = ROOT / ".venv/m2", ROOT / "repos/m2"
PYSITE = f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
SOURCES = {
    "spamosaic": ("JinmiaoChenLab/SpaMosaic", "cc1336755de8d1ddd1337b3cd67c9d41a61c2cb4", "spamosaic"),
    "glue": ("JinmiaoChenLab/SpatialGlue", "7c976d811d27ace51ce47ae0ad94a068a7d222fa", "SpatialGlue"),
    "glue3": ("JinmiaoChenLab/SpatialGlue_3M", "10d2f41f56902c80f5d038e9f75e123929f2db3b", "SpatialGlue_3M"),
    "miso": ("kpcoleman/miso", "1252c6f4b280a0fd303c2a3e131e68b379acb3a6", "miso"),
    "scatter": ("rusty1s/pytorch_scatter", "140d3ad677aae615767412873b90982cbf97d35d", "torch_scatter"),
}
SHARED = """anndata==0.12.7 array-api-compat==1.16.0 natsort==8.4.0 legacy-api-wrap==1.5
zarr==3.1.5 donfig==0.8.1.post1 google-crc32c==1.9.1 numcodecs==0.18.0 seaborn==0.13.2"""
EXTRAS = {
    "spamosaic": "torch-geometric==2.8.1 xxhash==4.1.0 pybind11==3.1.0 setuptools==79.0.1 wheel==0.48.0",
    "glue": "", "glue3": "", "miso": "",
    "mefisto": "mofapy2==0.7.5",
    "scvi": """scvi-tools==1.5.3 lightning==2.6.6 lightning-utilities==0.15.3 torchmetrics==1.9.0
    ml-collections==1.1.0 mudata==0.3.3 session-info2==0.4.2 pyro-ppl==1.9.3 pyro-api==0.1.2
    opt-einsum==3.4.0 xarray==2026.12.0 absl-py==2.5.1 docrep==0.3.2""",
}
BASE = """numpy pandas scipy narwhals scikit-learn threadpoolctl joblib torch six python-dateutil fsspec
sympy mpmath filelock networkx jinja2 markupsafe h5py matplotlib cycler kiwisolver pillow contourpy
fonttools pyparsing packaging pyyaml rich markdown-it-py mdurl pygments typing-extensions
setuptools wheel psutil requests certifi urllib3 idna charset-normalizer tqdm aiohttp attrs
aiohappyeyeballs aiosignal frozenlist propcache multidict yarl gudhi persim ripser hopcroftkarp
zstandard platformdirs typing-inspection tzdata tomli wrapt regex click cloudpickle anyio distro
cffi pycparser""".split()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def command(*args, cwd=None):
    return subprocess.check_output(list(map(str, args)), text=True, cwd=cwd).strip()


def prepare_repo(key):
    remote, rev, package = SOURCES[key]
    target = REPOS / remote.split("/")[-1]
    if not target.exists():
        target.mkdir(parents=True)
        command("git", "init", "--quiet", cwd=target)
        command("git", "remote", "add", "origin", f"https://github.com/{remote}.git", cwd=target)
        command("git", "config", "remote.origin.promisor", "true", cwd=target)
        command("git", "config", "remote.origin.partialclonefilter", "blob:none", cwd=target)
        command("git", "fetch", "--depth=1", "--filter=blob:none", "origin", rev, cwd=target)
        command("git", "config", "core.sparseCheckout", "true", cwd=target)
        patterns = ["/*.md", "/LICENSE*", "/setup.py", "/pyproject.toml", "/requirements.txt"]
        if key == "scatter":
            patterns.extend(["/torch_scatter/scatter.py", "/torch_scatter/utils.py"])
        else:
            patterns.extend([f"/{package}/*.py", f"/{package}/architectures/*.py",
                             f"/{package}/configs/*.yaml"])
        (target / ".git/info/sparse-checkout").write_text("\n".join(patterns) + "\n")
        command("git", "checkout", "--detach", rev, cwd=target)
    if (command("git", "rev-parse", "HEAD", cwd=target) != rev
            or command("git", "status", "--porcelain", "--untracked-files=all", cwd=target)):
        raise RuntimeError(f"Unexpected or modified source checkout at {target}")
    return target / package


def prepare_base():
    # Explicit allowlist. In particular, no global site-packages directory or .pth is exposed.
    base = ENV / "base"
    base.mkdir(parents=True, exist_ok=True)
    for name in BASE:
        try:
            d = meta.distribution(name)
        except meta.PackageNotFoundError:
            continue
        for f in {x.parts[0] for x in d.files or []}:
            if f.startswith(".") or f.endswith(".pth") or f == "__pycache__":
                continue
            src = d.locate_file(f)
            path = base / f
            if src.exists() and not path.exists():
                path.symlink_to(src)
    for name in EXTRAS:
        d = ENV / name
        if not (d / "bin/python").exists():
            venv.EnvBuilder(with_pip=False, symlinks=True).create(d)
        (d / PYSITE / "m2_runtime.pth").write_text(f"{base}\n{ENV / 'shared'}\n")


def pip(packages, env=None):
    if not packages:
        return
    cmd = [sys.executable, "-m", "pip"]
    if env:
        cmd += ["--python", str(ENV / env / "bin/python")]
    cmd += ["install", "--no-compile", "--no-deps", "--no-build-isolation"]
    if not env:
        cmd += ["--target", str(ENV / "shared")]
    subprocess.run(cmd + packages.split(), check=True)


def runtime_source(key, file, source):
    """Only adjust optional imports, CPU thread policy and compatibility APIs."""
    if key == "spamosaic":
        if file in ("__init__.py", "architectures/__init__.py"):
            source = "\n".join(line for line in source.splitlines()
                               if not line.endswith((".gat", ".hgt", ".hg_lgcn", ".preprocessing")))
        if file == "architectures/wlgcn.py":
            # scatter_add is implemented in pure PyTorch in the official scatter.py.
            source = source.replace("from torch_scatter import scatter_add",
                                    "from m2_scatter.scatter import scatter_add")
        if file == "build_graph.py":
            source = source.replace(".obs[batch_key][0]", ".obs[batch_key].iloc[0]")
        if file == "MNN.py":
            source = source.replace("import hnswlib\n", "")  # MNN explicitly uses Annoy
        source = source.replace("a.build(n_trees)", "a.build(n_trees, n_jobs=1)")
    if key in ("spamosaic", "miso", "glue", "glue3"):
        source = source.replace("import scanpy as sc", "import anndata as sc")
        source = source.replace("from scanpy.external.tl import phenograph", "")
    if key == "scvi" and file == "__init__.py":
        source = source.replace("from . import data, model, external, utils, criticism",
                                "from . import data, model, utils")
    return source


def install_sources():
    audit = {}
    for key in SOURCES:
        original = prepare_repo(key)
        if key == "scatter":
            target = ENV / "spamosaic" / PYSITE / "m2_scatter"
        else:
            target = ENV / key / PYSITE / original.name
        for src in sorted(original.rglob("*")):
            if not src.is_file() or src.suffix not in (".py", ".yaml"):
                continue
            rel = src.relative_to(original).as_posix()
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw = src.read_bytes()
            modified = runtime_source(key, rel, raw.decode()).encode()
            dest.write_bytes(modified)
            audit[f"{key}/{rel}"] = [sha(raw), sha(modified)]
    mod = ENV / "scvi" / PYSITE / "scvi/__init__.py"
    original = mod.with_suffix(".py.orig")
    if not original.exists():
        shutil.copyfile(mod, original)
    mod.write_text(runtime_source("scvi", "__init__.py", original.read_text()))
    audit["scvi/__init__.py"] = [sha(original.read_bytes()), sha(mod.read_bytes())]
    (ENV / "source_receipt.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-only", action="store_true")
    args = parser.parse_args()
    if not args.sources_only:
        (ENV / "shared").mkdir(parents=True, exist_ok=True)
        pip(SHARED)
        prepare_base()
        for key, deps in EXTRAS.items():
            pip(deps, key)
        # The default fast-math build on this Apple Silicon host returned a single
        # neighbor for k=10. Compile upstream Annoy using its own flag interface.
        os.environ["ANNOY_COMPILER_ARGS"] = "-O1,-std=c++14,-DANNOYLIB_MULTITHREADED_BUILD,-fno-strict-aliasing,-fno-fast-math,-fwrapv"
        pip("--force-reinstall --no-binary=annoy annoy==1.17.3", "spamosaic")
    install_sources()
