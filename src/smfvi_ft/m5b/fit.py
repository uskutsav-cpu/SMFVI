"""M5b preflight, four registered estimators and independent poisoned refits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .. import smfvi_fast_ops as ops
from ..m5.panels import Visible, digest
from ..model_smfvi_gf import SMFVI_GF, MultiScaleCrossPanelBridge

COARSE = "Coarse_Only_Nyquist_Baseline"
RIDGE = "Panel_Ridge"
ORIGINAL = "Original_SMFVI"
GF = "SMFVI_GF_SuperRes"
MODELS = (COARSE, RIDGE, ORIGINAL, GF)
EPOCHS = 60


def preflight(x: Visible):
    """Frozen M5 check on raw allowed counts, before any parameter is fitted."""
    return dict(allowed_sha256=x.fingerprint(), overlap=list(x.panel.overlap),
                certificate=ops.m5_certificate(x))


def _state(model):
    return digest(*(v.detach().numpy() for v in model.state_dict().values()))


def _original(model, signals, sample):
    # The original Phase 4 field has its own Fourier encoder and unanchored
    # decoder. It receives exactly the same focal, walk and exposure views.
    return model(signals.spatial[:, :2], signals.focal, signals.walked,
                 torch.cat([signals.exposure, signals.spatial[:, -1:]], 1), sample=sample)


def _fit_neural(method, pair, seed, epochs):
    from phase4_real_multiomics_benchmark import OriginalSMFVIPaired

    torch.manual_seed(seed)
    dim, out = pair.source.focal.shape[1], pair.labels.shape[1]
    if method == GF:
        model = SMFVI_GF.registered_superres(dim - 1, out)
        model.initialize_readouts(pair)
    else:
        model = OriginalSMFVIPaired(dim, 2, out)

    def apply(inputs, sample):
        if method == GF:
            return model(inputs, sample=sample)
        return _original(model, inputs, sample)

    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.003)
    model.train()
    for _ in range(epochs):
        pred = apply(pair.source, True)
        loss = F.mse_loss(pred["mean"], pair.labels) + .01 * pred["kl"]
        if method == GF:
            loss = loss + .25 * F.mse_loss(pred["b_coarse"], pair.macro_labels)
            loss = loss + .25 * F.mse_loss(pred["h_fine"], pair.labels - pair.macro_labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
        opt.step()
    model.eval()
    audit = {}
    with torch.inference_mode():
        pred = apply(pair.target, False)
        if method == GF:
            tech = pred["tau_c2nl"]
            opposite = model.tau_c2nl(pred["z_bio"], -pair.target.exposure, pred["w_c1"])
            anchor = float((tech + opposite).abs().max())
            if anchor != 0.:
                raise ArithmeticError("Pointwise reference mean is nonzero")
            audit = dict(anchor_max_abs_sum=anchor, c1_mean=float(pred["w_c1"].mean()),
                         c1_active=float((pred["w_c1"] > 0).float().mean()),
                         nuisance_rms=float(tech.square().mean().sqrt()),
                         detail_rms=float(pred["h_fine"].square().mean().sqrt()))
        return pred["mean"].numpy().copy(), _state(model), audit


@dataclass(frozen=True)
class Predictions:
    values: dict[str, np.ndarray]
    receipts: dict
    inverse: np.ndarray


def fit(x: Visible, seed: int, *, epochs=EPOCHS):
    """Only the explicitly allowed measurement object can enter the predictors."""
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("Positive number of epochs required")
    inverse, design_sha256 = ops.m5_linear_readout(x)
    pair = MultiScaleCrossPanelBridge.prepare(
        coords_coarse_um=x.a_xy, coords_fine_um=x.b_xy,
        sigma_coarse_um=x.a_pitch, sigma_fine_um=x.b_pitch,
        x_coarse_ov=x.a_x, x_coarse_unmeas=x.a_y, x_fine_ov=x.b_x, seed=seed)
    labels = pair.labels[:len(x.a_xy)].numpy()
    values = {COARSE: ops.interpolate(x.a_xy, x.b_xy, x.a_pitch, labels),
              RIDGE: ops.panel_ridge(x.a_x, x.b_x, labels)}
    parameters, audit = {}, {}
    for method in (ORIGINAL, GF):
        values[method], parameters[method], info = _fit_neural(method, pair, seed, epochs)
        audit.update(info)
    if any(v.shape != (len(x.b_xy), len(x.panel.hidden)) or v.dtype != np.float32
           or not np.isfinite(v).all() for v in values.values()):
        raise ArithmeticError("Invalid registered predictions")
    for v in values.values():
        v.setflags(write=False)
    return Predictions(values, dict(
        audit, graph_a=pair.source.graph_sha256, graph_b=pair.target.graph_sha256,
        parameters=parameters, predictions={k: digest(v) for k, v in values.items()},
        epochs=epochs, allowed_sha256=x.fingerprint(), design_sha256=design_sha256,
        inverse_sha256=digest(inverse)), inverse)


def checked_fit(case, width, check, *, epochs=EPOCHS):
    """Replay every step from a second raw matrix. Return only frozen predictions."""
    x = case.release(width)
    if x.fingerprint() != check["allowed_sha256"] or list(x.panel.overlap) != check["overlap"]:
        raise ValueError("Visible data changed after preflight")
    poisoned = case.poison(width).release(width)
    if preflight(poisoned) != check:
        raise AssertionError("Held-out counts affected the release or M5 certificate")
    clean = fit(x, case.seed, epochs=epochs)
    replay = fit(poisoned, case.seed, epochs=epochs)
    diff = max(float(np.max(np.abs(clean.values[k] - replay.values[k]))) for k in MODELS)
    diff = max(diff, float(np.max(np.abs(clean.inverse - replay.inverse))))
    if clean.receipts["design_sha256"] != check["certificate"]["design_sha256"]:
        raise AssertionError("Diagnostic inverse differs from the certified design")
    if diff != 0. or clean.receipts != replay.receipts:
        raise AssertionError("Poisoning changed preprocessing, graphs, weights or predictions")
    return x, clean, dict(clean.receipts, max_abs_diff=diff,
                          replay_inverse_sha256=replay.receipts["inverse_sha256"],
                          replay_predictions=replay.receipts["predictions"],
                          replay_parameters=replay.receipts["parameters"])
