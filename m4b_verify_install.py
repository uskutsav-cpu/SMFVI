#!/usr/bin/env python3
"""Build offline, install in a clean external venv and record executable evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTSIDE = Path("/tmp")
for variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "MAX_JOBS",
):
    os.environ[variable] = "1"

# This code runs via -I -c in /tmp. It never imports a checkout or a helper script.
CHECK = """
import json, os, sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
import smfvi_gf as gf
import smfvi_ft
import anndata as ad
import numpy as np
from scipy import sparse

root, saved = Path(sys.argv[1]), Path(sys.argv[2])
assert Path.cwd() == Path('/tmp').resolve() and sys.prefix != sys.base_prefix
assert 'PYTHONPATH' not in os.environ
assert not any(Path(p).resolve().is_relative_to(root) for p in sys.path)
assert not Path(sys.prefix).resolve().is_relative_to(root)
for module in (gf, smfvi_ft, ad, np, sparse):
    assert Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert gf.__version__ == version('smfvi-gf') == '1.0.0'
assert gf.SMFVI_GF is smfvi_ft.SMFVI_GF

def quickstart(x):
    data = ad.AnnData(x)
    data.obsm['spatial'] = np.random.default_rng(11).uniform(0, 100, (len(data), 2))
    data.obs['batch'] = np.arange(len(data)) % 4
    gf.fit_anndata(data, batch_key='batch', epochs=2)
    for key in ('X_smfvi_gf', 'X_smfvi_gf_bio'):
        assert data.obsm[key].shape == (len(data), 16) and np.isfinite(data.obsm[key]).all()
    layer = data.layers['smfvi_gf_reconstructed']
    assert layer.shape == x.shape and np.isfinite(layer).all()
    assert data.uns['smfvi_gf']['c2nl_max_abs_error'] < 1e-5
    return data

x = np.random.default_rng(8).poisson(.3, (128, 40)).astype(np.float32)
results = {}
for kind, matrix in [('csr', sparse.csr_matrix(x)), ('dense_float32', x),
                     ('csc', sparse.csc_matrix(x))]:
    data = quickstart(matrix)
    meta = data.uns['smfvi_gf']
    assert meta['c2nl_rows'] == len(x) and meta['max_abs_technical_effect'] > 0
    assert meta['delta_id']['obs_pred_drift_rmse'] <= meta['delta_id']['eps_budget']
    assert meta['training']['rff_hsic_steps'] > 0
    if kind == 'csr':
        reference = data.obsm['X_smfvi_gf'].copy()
    np.testing.assert_allclose(data.obsm['X_smfvi_gf'], reference, rtol=1e-5, atol=1e-6)
    results[kind] = dict(passed=True, finite=True, reconstructed=True,
                         c2nl_max_abs_error=meta['c2nl_max_abs_error'], shape=list(reference.shape))
data.write_h5ad(saved)
assert gf.audit_gauge_identifiability(ad.read_h5ad(saved))['source'] == 'stored'
table = ad.AnnData(x.copy(), obsm={'spatial':data.obsm['spatial']})
obj = SimpleNamespace(tables={'table':table})
assert gf.fit_spatialdata(obj, epochs=2) is table
assert table.uns['smfvi_gf']['c2nl_max_abs_error'] < 1e-5
assert np.isfinite(table.obsm['X_smfvi_gf']).all()
deps = {k:version(k) for k in ('torch','numpy','scipy','scikit-learn','anndata')}
print(json.dumps(dict(passed=True, version=gf.__version__, python=sys.version.split()[0],
                      cwd='/tmp', isolated_venv=True, pythonpath_unset=True, outside_repo=True,
                      imports_from_venv=True, dependencies=deps, anndata=results,
                      spatialdata_duck=True, h5ad_roundtrip=True)))
"""

OFFICIAL = """
import json
from importlib.metadata import version
import smfvi_gf as gf
from spatialdata import SpatialData
from anndata import AnnData
import numpy as np
rng = np.random.default_rng(9)
table = AnnData(rng.poisson(.2, (96, 24)).astype('f'))
table.obsm['spatial'] = rng.random((len(table), 2))
table.obs['batch'] = np.arange(len(table)) % 3
sdata = SpatialData(tables={'table':table})
out = gf.fit_spatialdata(sdata, batch_key='batch', epochs=2)
assert out is sdata.tables['table'] and np.isfinite(out.obsm['X_smfvi_gf']).all()
err = out.uns['smfvi_gf']['c2nl_max_abs_error']
assert err < 1e-5
print(json.dumps(dict(version=version('spatialdata'), passed=True, c2nl_max_abs_error=err)))
"""


def run(*cmd, cwd=OUTSIDE, capture=False, **overrides):
    env = dict(
        os.environ,
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "PIP_TARGET",
        "PIP_PREFIX",
        "PIP_USER",
    ):
        env.pop(key, None)
    env.update(overrides)
    result = subprocess.run(
        [str(c) for c in cmd],
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    if capture:
        return json.loads(result.stdout)


def verify(args):
    dist = ROOT / "dist"
    generated = [dist, ROOT / "build", ROOT / "src/smfvi_gf.egg-info"]
    if any(p.exists() for p in generated):
        raise FileExistsError(
            "Build from a clean tree to avoid overwriting existing artifacts"
        )
    try:
        run(
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            ".",
            "-w",
            dist,
            cwd=ROOT,
            PIP_NO_INDEX="1",
            SOURCE_DATE_EPOCH="1767225600",
        )
        (wheel,) = dist.glob("smfvi_gf-*.whl")
        with zipfile.ZipFile(wheel) as z:
            assert (
                z.read("smfvi_gf-1.0.0.dist-info/licenses/LICENSE")
                == (ROOT / "LICENSE").read_bytes()
            )
            assert b"License-Expression: MIT" in z.read(
                "smfvi_gf-1.0.0.dist-info/METADATA"
            )
            for name in (
                "smfvi_fast_ops",
                "m5/__init__",
                "m5/design",
                "m5/panels",
                "m5/certificate",
                "model_smfvi_gf",
                "c1",
                "gauge_theory",
                "sparse_diffusion",
                "transferability",
            ):
                path = f"smfvi_ft/{name}.py"
                assert z.read(path) == (ROOT / "src" / path).read_bytes()
        with tempfile.TemporaryDirectory(
            prefix="smfvi-m4b-install-", dir=OUTSIDE
        ) as temp:
            home = Path(temp)
            run(sys.executable, "-I", "-m", "venv", home)
            py, cli = home / "bin/python", home / "bin/smfvi-gf"
            install = [py, "-I", "-m", "pip", "install", "--no-compile"]
            if args.wheelhouse:
                install.extend(
                    ["--no-index", "--find-links", args.wheelhouse.resolve()]
                )
            run(*install, wheel)
            run(py, "-I", "-m", "pip", "check")
            saved = home / "quickstart.h5ad"
            receipt = run(py, "-I", "-Werror", "-c", CHECK, ROOT, saved, capture=True)
            info = run(cli, "info", capture=True)
            assert (
                info["version"] == "1.0.0"
                and info["torch_threads"] == info["torch_interop_threads"] == 1
            )
            assert set(info["thread_config"].values()) == {"1"}
            audit = run(cli, "audit", saved, capture=True)
            assert audit["source"] == "stored" and audit["c2nl_max_abs_error"] < 1e-5
            smoke = run(cli, "benchmark", capture=True)
            assert [item["c2nl_rows"] for item in smoke] == [128, 512]
            receipt.update(
                wheel=wheel.name,
                sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
                bundled_engine_matches=True,
                pip_check=True,
                cli={
                    "info_exit_code": 0,
                    "info": info,
                    "audit_exit_code": 0,
                    "benchmark_exit_code": 0,
                },
            )
            # Execute every tutorial cell in a new process outside the checkout,
            # using only the installed wheel and its primary dependencies.
            examples = {}
            for notebook in sorted((ROOT / "tutorials").glob("*.ipynb")):
                cells = json.loads(notebook.read_text())["cells"]
                program = "\n\n".join(
                    "".join(c["source"]) for c in cells if c["cell_type"] == "code"
                )
                run(py, "-I", "-Werror", "-c", program)
                examples[notebook.name] = hashlib.sha256(
                    notebook.read_bytes()
                ).hexdigest()
            assert len(examples) >= 2
            receipt["tutorials_executed"] = examples
            receipt["license"] = "MIT"
            if args.spatialdata:
                run(*install, f"{wheel}[spatialdata]")
                run(py, "-I", "-m", "pip", "check")
                receipt["spatialdata_official"] = run(
                    py, "-I", "-c", OFFICIAL, capture=True
                )
        if args.export_dir:
            args.export_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(wheel, args.export_dir / wheel.name)
    finally:
        for path in generated:
            if path.exists():
                shutil.rmtree(path)
    assert not home.exists() and not any(p.exists() for p in generated)
    receipt["temporary_venv_and_build_removed"] = True
    dest = args.receipt
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(dest.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spatialdata",
        action="store_true",
        help="Also install and verify the official extra",
    )
    parser.add_argument(
        "--wheelhouse", type=Path, help="Install entirely from a local wheel directory"
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=ROOT / "results/release_install_verification.json",
    )
    parser.add_argument(
        "--export-dir", type=Path, help="Keep a copy of the tested wheel"
    )
    verify(parser.parse_args())
