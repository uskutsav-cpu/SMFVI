"""Restore official networks for inference without fitting or opening score targets.

Uses CPU model states and the original masked Inputs. The sample-based expression
readouts from scvi-tools are stored directly. Their replay checks posterior latent
means rather than comparing two different Monte Carlo draws.
"""
from __future__ import annotations

if __name__ == "__main__":
    from .worker import thread_receipt  # applies process-wide limits before imports

import contextlib
import gc
import json
from itertools import combinations
import sys
import numpy as np
import torch

from .audit import readout_error
from .cache import load, torch_state
from .embedding import expression_pcs, query_glue
from .protocol import Inputs, counts_with_remainder, digest, require


def restore(module, a, prefix="model."):
    module.load_state_dict(torch_state(a, prefix), strict=True)
    module.eval()
    return module


def mosaic(x, a, p, seed):
    from anndata import AnnData
    from spamosaic.framework import SpaMosaic
    features = [expression_pcs(x, {})] + list(x.views)
    keys = ["rna"] + [f"view{i}" for i in range(len(x.views))]
    batches = {k: [] for k in keys}
    rows = ([np.flatnonzero(x.batch == j) for j in np.unique(x.batch)] if x.joint
            else [np.arange(x.n), np.arange(x.n, x.n + x.q)])
    for j, ix in enumerate(rows):
        for k, f in zip(keys, features, strict=True):
            if k == "rna" and not x.joint and j == 1:
                batches[k].append(None)
                continue
            y = x.target[ix] if k == "rna" else f[ix]
            v = AnnData(X=y.copy())
            v.obs_names = [f"s{i}" for i in ix]
            v.obs["batch"] = f"b{j}"
            v.obsm["spatial"] = x.mm[ix].copy()
            v.obsm["feat"] = f[ix].copy()
            v.layers["log"] = y.copy()
            batches[k].append(v)
    net = SpaMosaic(modBatch_dict=batches, input_key="feat", batch_key="batch",
                    intra_knns=p["neighbors"], inter_knn_base=p["neighbors"],
                    radius_cutoff=2000, seed=seed, num_workers=1, device="cpu")
    net.mod_model = net.prepare_net(p["architecture"])
    for k in keys:
        restore(net.mod_model[k], a, k + ".")
    with torch.no_grad():
        embedded = net.infer_emb(batches)
    if x.joint:
        return np.vstack([v.obsm["merged_emb"] for v in embedded]), None
    pred = net.impute(batches, layer_key="log", imp_knn=p["neighbors"])["rna"][1]
    return embedded[1].obsm["merged_emb"], pred


def glue(x, a, p, seed):
    if len(x.views) == 2:
        from SpatialGlue_3M.model import Encoder_overall
        from SpatialGlue_3M import preprocess as pp
    else:
        from SpatialGlue.model import Encoder_overall
        from SpatialGlue import preprocess as pp
    dims = [v for dim in a["state/input_dims"] for v in (int(dim), p["dim"])]
    net = restore(Encoder_overall(*dims), a)
    with torch.inference_mode():
        if not x.joint:
            query = [query_glue(pp, net, j, view[x.n:], x.mm[x.n:], p["spatial_neighbors"])
                     for j, view in enumerate(x.views, start=2)]
            return np.hstack(query), None
        from anndata import AnnData
        from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue
        mm = x.mm.astype(np.float64)
        mm[:, 0] += x.batch * 100.
        views = []
        for features in [expression_pcs(x, {})] + list(x.views):
            v = AnnData(X=features.copy())
            v.obsm["spatial"], v.obsm["feat"] = mm.copy(), features.copy()
            views.append(v)
        graphs = pp.construct_neighbor_graph(*views, n_neighbors=p["spatial_neighbors"])
        tr = Train_SpatialGlue(graphs, device=torch.device("cpu"), random_seed=seed,
                               dim_output=p["dim"], epochs=p["epochs"], learning_rate=p["lr"])
        out = net(tr.features_omics1, tr.features_omics2, tr.adj_spatial_omics1,
                  tr.adj_feature_omics1, tr.adj_spatial_omics2, tr.adj_feature_omics2)
        z = torch.nn.functional.normalize(out["emb_latent_combined"], p=2, dim=1, eps=1e-12)
        return z.numpy(), None


def miso(x, a, p, seed):
    from miso.nets import MLP
    from sklearn.preprocessing import StandardScaler
    torch.manual_seed(seed)
    features = [expression_pcs(x, {})] + list(x.views)
    nets = [restore(MLP(input_shape=f.shape[1], output_shape=32), a, f"mlp{i}.")
            for i, f in enumerate(features)]
    with torch.inference_mode():
        z = []
        for i, (net, f) in enumerate(zip(nets, features, strict=True)):
            if not x.joint and i == 0:
                continue
            scaler = StandardScaler().fit(f[:x.n])
            q = f if x.joint else f[x.n:]
            z.append(net.get_embeddings(torch.as_tensor(scaler.transform(q), dtype=torch.float32)))
        if x.joint:
            # Upstream uses the same seeded torch generator to initialize the
            # MLPs and project pairwise products. Its full-batch optimizer does
            # not consume random numbers, so network restoration can replay both.
            pairs = []
            for left, right in combinations(z, 2):
                product = (left[:, :, None] * right[:, None, :]).flatten(1)
                pairs.append(product @ torch.pca_lowrank(product, q=32)[2])
            parts = [StandardScaler().fit_transform(v.numpy()) for v in z + pairs]
            return np.hstack(parts), None
        return np.hstack([v.numpy() for v in z]), None


def scvi_model(x, a, p, seed, method):
    from scvi.model import TOTALVI, MULTIVI, SCVI
    from .variational import adata_for, configure
    configure(seed)
    c = counts_with_remainder(x)
    opts = dict(n_latent=p["latent"], n_hidden=p["hidden"])
    if method == "MultiVI":
        from anndata import AnnData
        from mudata import MuData
        from scipy.sparse import csr_matrix
        u = AnnData(np.vstack([c, np.zeros((x.q, c.shape[1]), np.float32)]))
        v = AnnData(csr_matrix(np.hstack(x.raw) > 0, dtype=np.float32))
        u.var_names = [f"g{i}" for i in range(u.n_vars)]
        v.var_names = [f"h{i}" for i in range(v.n_vars)]
        mudata = MuData({"rna": u, "atac": v})
        MULTIVI.setup_mudata(mudata, modalities={"rna_layer": "rna", "atac_layer": "atac"})
        m = MULTIVI(mudata, n_genes=u.n_vars, n_regions=v.n_vars, **opts)
    elif method == "totalVI":
        data = adata_for(x, slice(0, x.n), c)
        data.obsm["protein"] = x.raw[0][:x.n].astype(np.float32)
        TOTALVI.setup_anndata(data, protein_expression_obsm_key="protein", batch_key="section")
        m = TOTALVI(data, empirical_protein_background_prior=False, override_missing_proteins=True, **opts)
    else:
        require(method == "scVI", "unknown distribution")
        if x.joint:
            residual = c[:, -1] - x.raw[0].sum(1)
            c = np.column_stack([x.counts, x.raw[0], residual])
        data = adata_for(x, slice(0, x.n), c)
        SCVI.setup_anndata(data, batch_key="section")
        m = SCVI(data, gene_likelihood="nb", **opts)
    restore(m.module, a)
    m.is_trained_ = True
    if x.joint:
        return m.get_latent_representation(), None
    if method == "totalVI":
        q = adata_for(x, slice(x.n, None), np.zeros((x.q, c.shape[1]), np.float32))
        q.obsm["protein"] = x.raw[0][x.n:].astype(np.float32)
        return m.get_latent_representation(adata=q), None
    if method == "MultiVI":
        return m.get_latent_representation(indices=np.arange(x.n, x.n + x.q), modality="joint"), None
    idx, weight = a["state/idw_idx"], a["state/idw_weight"]
    z = np.empty((x.q, p["latent"]), np.float32)
    for k in np.unique(x.batch):
        part = np.flatnonzero(x.batch[x.n:] == k)
        support, remap = np.unique(idx[part], return_inverse=True)
        enc = m.get_latent_representation(indices=support)
        z[part] = np.einsum("ij,ijk->ik", weight[part], enc[remap.reshape(idx[part].shape)])
    return z, None


def check(x, name, seed):
    m, a = load(x.name, x.fold, name, seed)
    require(digest(x.pack()) == m["input_sha256"], "original inputs required")
    p = m["parameters"]
    if name in ("totalVI", "MultiVI", "scVI"):
        z, prediction = scvi_model(x, a, p, seed, name)
    else:
        if name == "SpaMosaic":
            from .neighbors import check_neighbors
            require(m.get("annoy_probe_sha256") == check_neighbors(), "Annoy probe changed")
        apply = {"MISO": miso, "SpatialGlue": glue, "SpatialGlue_3M": glue, "SpaMosaic": mosaic}[name]
        z, prediction = apply(x, a, p, seed)
    target = a["latent"]
    require(z.shape == target.shape, "replayed latent dimensions")
    err = float(np.max(np.abs(z - target)))
    require(err < 2e-5, f"replayed latent mismatch {err}")
    pe = readout_error(name, a)
    if prediction is not None:
        pe = float(np.max(np.abs(prediction - a["prediction"])))
        require(pe < 2e-5, f"replayed prediction mismatch {pe}")
    return dict(model=name, dataset=x.name, fold=x.fold, seed=seed, latent_columns=z.shape[1],
                n_rows=len(z), latent_max_error=err, prediction_max_error=pe,
                payload_sha256=m["payload_sha256"])


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    for line in sys.stdin:
        req = json.loads(line)
        with contextlib.redirect_stdout(sys.stderr), threadpool_limits(limits=1):
            thread_receipt()
            with np.load(req["input"], allow_pickle=False) as bundle:
                inputs = Inputs.unpack(bundle)
            rows = [check(inputs, req["model"], seed) for seed in req["seeds"]]
            del inputs
            thread_receipt()
            gc.collect()
        print(json.dumps(rows), flush=True)
