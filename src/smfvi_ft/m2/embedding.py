"""The two integration-only methods. Prediction is explicitly a separate linear probe."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .protocol import RIDGE_ALPHA, projection, require, standardize


def parameters(module, prefix=""):
    return {prefix + k: v.detach().cpu().numpy().copy() for k, v in module.state_dict().items()}


def expression_pcs(x, state):
    y, mu, sd = standardize(x.target, x.n)
    r, v = projection(y, x.n)
    state.update(rna_mu=mu, rna_sd=sd, rna_projection=v)
    return r


def probe(x, za, zb, state):
    """Identical fixed readout in the two methods, with training rows only."""
    scaler = StandardScaler().fit(za)
    reg = Ridge(alpha=RIDGE_ALPHA, solver="svd").fit(scaler.transform(za), x.target)
    state.update(probe_weight=reg.coef_, probe_intercept=reg.intercept_,
                 probe_mean=scaler.mean_, probe_scale=scaler.scale_, probe_alpha=RIDGE_ALPHA)
    return reg.predict(scaler.transform(zb)), zb, state


def fit_miso(x, p, seed):
    from miso.model import Miso

    state = {}
    features = [expression_pcs(x, state)] + [v[:x.n] for v in x.views]
    # All views are already <=24D, so MISO performs no additional PCA (>128D branch).
    model = Miso(features, sparse=p["sparse"], neighbors=p["neighbors"], device="cpu")
    model.train()  # Upstream's complete 1,000 epochs per modality and interaction SVD.
    for j, net in enumerate(model.mlps):
        state.update(parameters(net, f"mlp{j}."))
    if x.joint:
        return None, model.emb, state

    # The product with RNA is not observable at query sites. Apply just the fitted
    # modality-specific MLPs, with exactly MISO's training-only input scaling.
    tr, va = [], []
    with torch.inference_mode():
        for j, view in enumerate(x.views, start=1):
            scale = StandardScaler().fit(view[:x.n])
            require(np.allclose(scale.transform(view[:x.n]), model.pcs[j].numpy(),
                                rtol=1e-5, atol=2e-6), "inconsistent MISO scaling")
            state[f"input_mu{j}"], state[f"input_sd{j}"] = scale.mean_, scale.scale_
            tr.append(model.mlps[j].get_embeddings(model.pcs[j]).numpy())
            query = torch.as_tensor(scale.transform(view[x.n:]), dtype=torch.float32)
            va.append(model.mlps[j].get_embeddings(query).numpy())
    return probe(x, np.hstack(tr), np.hstack(va), state)


def query_glue(pp, model, j, view, mm, k):
    """Apply the official observed-view encoder to the query-only graph.

    No RNA nodes, synthetic RNA placeholders or train-query spatial edges are
    constructed. The graph recipe matches upstream's symmetric binary normalization.
    """
    coord = pp.construct_graph_by_coordinate(mm, n_neighbors=k)
    adj_s = pp.transform_adjacent_matrix(coord)
    adj_f = pp.kneighbors_graph(view, 20, mode="connectivity", metric="correlation",
                               include_self=False)
    def normalized(a):
        return pp.preprocess_graph(a.maximum(a.T))
    net = getattr(model, f"encoder_omics{j}")
    attn = getattr(model, f"atten_omics{j}")
    t = torch.tensor(view, dtype=torch.float32)
    z, _ = attn(net(t, normalized(adj_s)), net(t, normalized(adj_f)))
    return torch.nn.functional.normalize(z, p=2, dim=1, eps=1e-12).numpy()


def fit_glue(x, p, seed):
    import anndata as ad
    if len(x.views) == 2:
        from SpatialGlue_3M import preprocess as pp
        from SpatialGlue_3M.SpatialGlue_pyG import Train_SpatialGlue
    else:
        from SpatialGlue import preprocess as pp
        from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue

    state = {}
    features = [expression_pcs(x, state)] + [v[:x.n] for v in x.views]
    mm = x.mm[:x.n].astype(np.float64)
    # Unregistered tissue sections must have separate spatial neighborhoods.
    mm[:, 0] += x.batch[:x.n] * 100.
    views = []
    for z in features:
        a = ad.AnnData(X=z.copy())
        a.obsm["spatial"] = mm.copy()
        a.obsm["feat"] = z.copy()
        views.append(a)
    graphs = pp.construct_neighbor_graph(*views, n_neighbors=p["spatial_neighbors"])
    for a in views:
        edges = a.uns["adj_spatial"]
        require((x.batch[edges.x.values] == x.batch[edges.y.values]).all(),
                "cross-section spatial edge")
    trainer = Train_SpatialGlue(graphs, device=torch.device("cpu"), random_seed=seed,
                                dim_output=p["dim"], epochs=p["epochs"], learning_rate=p["lr"])
    # The 2M upstream constructor overrides epochs for SPOTS. Use the fixed budget.
    trainer.epochs = p["epochs"]
    out = trainer.train()
    state.update(parameters(trainer.model, "model."))
    state["input_dims"] = np.array([v.shape[1] for v in features])
    if x.joint:
        return None, out["SpatialGlue"], state
    with torch.inference_mode():
        train, query = [], []
        for j, view in enumerate(x.views, start=2):
            train.append(out[f"emb_latent_omics{j}"])
            query.append(query_glue(pp, trainer.model, j, view[x.n:], x.mm[x.n:],
                                    p["spatial_neighbors"]))
    return probe(x, np.hstack(train), np.hstack(query), state)
