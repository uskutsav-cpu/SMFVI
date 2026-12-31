"""Official missing-view methods. No locally defined neural network or GP."""
from __future__ import annotations

import numpy as np
import torch
from .embedding import expression_pcs, parameters
from .protocol import require, standardize


def fit_mosaic(x, p, seed):
    from anndata import AnnData
    from spamosaic.framework import SpaMosaic

    state = {}
    rna = expression_pcs(x, state)
    groups = ([np.flatnonzero(x.batch == j) for j in np.unique(x.batch)] if x.joint
              else [np.arange(x.n), np.arange(x.n, x.n + x.q)])
    require(np.array_equal(np.concatenate(groups), np.arange(x.n + x.q)), "batch order")
    # RNA is entirely absent from the query batch, including its graphs and pairs.
    batches = {"rna": []}
    for j in range(len(x.views)):
        batches[f"view{j}"] = []
    for b, rows in enumerate(groups):
        for m, key in enumerate(batches):
            if m == 0 and not x.joint and b == 1:
                batches[key].append(None)
                continue
            feat = (rna if m == 0 else x.views[m - 1])[rows]
            y = x.target[rows] if m == 0 else feat
            a = AnnData(X=y.copy())
            a.obs_names = [f"s{i}" for i in rows]
            a.obs["batch"] = f"b{b}"
            a.obsm["spatial"] = x.mm[rows].copy()
            a.obsm["feat"] = feat.copy()
            a.layers["log"] = y.copy()
            batches[key].append(a)
    model = SpaMosaic(modBatch_dict=batches, input_key="feat", batch_key="batch",
                      intra_knns=p["neighbors"], inter_knn_base=p["neighbors"],
                      radius_cutoff=2000, seed=seed, num_workers=1, device="cpu")
    if not x.joint:
        require(model.mod_batch_split["rna"] == [x.n, 0], "unexpected query RNA graph")
    # Avoid dropping the tail of a single mini-batch when a cohort is small.
    threshold = 2 * p["mini_batch"] - 1
    model.train(net=p["architecture"], lr=p["lr"], n_epochs=p["epochs"],
                use_mini_thr=threshold, mini_batch_size=p["mini_batch"],
                T=p["temperature"], loss_type="adapted", w_rec_g=0.)
    with torch.no_grad():
        embedded = model.infer_emb(batches)
    for key, net in model.mod_model.items():
        state.update(parameters(net, f"{key}."))
    if x.joint:
        return None, np.vstack([a.obsm["merged_emb"] for a in embedded]), state
    imp = model.impute(batches, layer_key="log", imp_knn=p["neighbors"])
    return imp["rna"][1], embedded[1].obsm["merged_emb"], state


def fit_mefisto(x, p, seed):
    from mofapy2.run.entry_point import entry_point

    # Missing query values are represented by NaN as prescribed by MOFA.
    y, mu, sd = standardize(x.target, x.n)
    y = np.vstack([y, np.full((x.q, y.shape[1]), np.nan, np.float32)])
    views = [y] + [standardize(v, x.n)[0] for v in x.views]
    coords = x.mm.astype(np.float64)
    # Multi-section integration has no histological registration. Make one
    # disjoint-coordinate atlas; keep relative distances within each section.
    if x.joint:
        coords[:, 0] += 10. * x.batch
    ent = entry_point()
    ent.set_data_options(scale_views=False, center_groups=False, use_float32=False)
    ent.set_data_matrix([[v.astype(np.float64)] for v in views],
                        likelihoods=["gaussian"] * len(views))
    ent.set_covariates(coords, covariates_names=["x_mm", "y_mm"])
    ent.set_model_options(factors=p["factors"], spikeslab_weights=False, ard_weights=True)
    ent.set_train_options(iter=p["iterations"], seed=seed, quiet=True, gpu_mode=False,
                          nostop=True, freqELBO=p["iterations"], startELBO=p["iterations"])
    ent.set_smooth_options(sparseGP=True, frac_inducing=p["inducing_fraction"],
                           start_opt=p["start_opt"], n_grid=p["grid"],
                           opt_freq=p["opt_freq"], model_groups=False, scale_cov=False)
    ent.build()
    ent.run()
    nodes = ent.model.nodes
    z = nodes["Z"].getExpectations()["E"]
    gp = nodes["Sigma"].getParameters()
    state = {"rna_mu": mu, "rna_sd": sd, "Z_train": z[:x.n], "U": nodes["U"].getExpectations()["E"],
             "inducing": np.asarray(ent.smooth_opts["idx_inducing"]), "scale": gp["scale"],
             "lengthscale": gp["l"], "mm": coords}
    for j, weights in enumerate(nodes["W"].getExpectations()):
        state[f"W{j}"] = weights["E"]
    if x.joint:
        return None, z, state
    mask = nodes["Y"].getNodes()[0].getMask()
    require(mask[x.n:].all() and not mask[:x.n].any(), "GP did not mask the RNA query")
    ent.impute(uncertainty=True, mask_outliers=False)
    prediction = ent.imputed_data["mean"][0][x.n:] * sd + mu
    return prediction, z[x.n:], state
