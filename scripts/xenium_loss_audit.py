"""Post hoc loss decomposition. Does not change the gate, its decision or model settings."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import release_real_gate as gate


def trace_fit(path):
    from smfvi_gf import _engine

    optimizer = _engine.torch.optim.AdamW
    original = optimizer.step
    trace = []

    def observe(self, *args, **kwargs):
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not _engine.train.__code__:
            frame = frame.f_back
        if frame is None:
            raise RuntimeError("Unexpected optimizer caller")
        batch = frame.f_locals
        n = len(batch["ix"])
        epoch = len(batch["trace"])
        if epoch == len(trace):
            trace.append(
                {
                    "epoch": epoch + 1,
                    "n": 0,
                    "mse": 0.0,
                    "weighted_kl": 0.0,
                    "alignment": 0.0,
                    "objective": 0.0,
                    "peak_batch": 0.0,
                }
            )
        summary = trace[epoch]
        summary["n"] += n
        loss = float(batch["loss"].detach())
        kl = float(0.005 * batch["kl"].detach())
        alignment = float(batch["alignment"].detach())
        mse = float(
            _engine.F.mse_loss(
                batch["prediction"].detach(), batch["target"].rows(batch["ix"])
            )
        )
        for key, value in (
            ("mse", mse),
            ("weighted_kl", kl),
            ("alignment", alignment),
            ("objective", loss),
        ):
            summary[key] += n * value
        summary["peak_batch"] = max(summary["peak_batch"], loss)
        del frame, batch
        return original(self, *args, **kwargs)

    optimizer.step = observe
    try:
        data = original_gate(path)
    finally:
        optimizer.step = original
    for r in trace:
        for key in ("mse", "weighted_kl", "alignment", "objective"):
            r[key] /= r["n"]
    data["epoch_means"] = trace
    return data


original_gate = gate.xenium


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    parser.add_argument(
        "--out", type=Path, default=gate.ROOT / "results/xenium_loss_audit.json"
    )
    args = parser.parse_args()
    if args.worker:
        gate.xenium = trace_fit
        gate.execute("xenium", args.atlas, args.worker)
        return
    if args.out.exists():
        parser.error("Use a new output file")
    with tempfile.TemporaryDirectory(prefix="smfvi-loss-") as tmp:
        folder = Path(tmp)
        result = gate.supervise(
            [
                sys.executable,
                "-B",
                "-Werror",
                Path(__file__).resolve(),
                "--atlas",
                args.atlas,
                "--worker",
                folder,
            ],
            gate.GF,
            folder,
        )
        result["script_sha256"] = gate.sha(Path(__file__))
        if result["status"] == "completed":
            ref = json.loads((gate.ROOT / "results/real_gate/xenium.json").read_text())[
                "fit"
            ]
            result["matches"] = {
                k: ref[k] == result["fit"][k]
                for k in (
                    "embedding_sha256",
                    "input_sha256",
                    "training",
                    "hyperparams",
                    "c2nl_max_abs_error",
                )
            }
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(result["status"], result.get("matches", result.get("reason")))
        if result["status"] != "completed" or not all(result["matches"].values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
