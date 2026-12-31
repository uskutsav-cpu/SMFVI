"""Public scvi-tools interfaces. Report the two non-native observation protocols explicitly."""
from __future__ import annotations

import logging
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

from .embedding import parameters
from .protocol import counts_with_remainder, require


def configure(seed):
    import scvi
    scvi.settings.num_threads = 1
    scvi.settings.dl_num_workers = 0
    scvi.settings.seed = seed
    scvi.settings.verbosity = logging.ERROR
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)


def training(p, n):
    batch_size = p["batch_size"]
    if n % batch_size == 1:
        batch_size -= 1
    return dict(max_epochs=p["epochs"], train_size=1.0, early_stopping=False,
                accelerator="cpu", devices=1, batch_size=batch_size,
                enable_progress_bar=False, enable_checkpointing=False,
                enable_model_summary=False, logger=False, num_sanity_val_steps=0,
                datasplitter_kwargs={"num_workers": 0})


def adata_for(x, sampled, counts):
    from anndata import AnnData
    a = AnnData(X=np.asarray(counts, np.float32, order="C"))
    a.obs["section"] = x.batch[sampled].astype(str)
    a.obs_names = [f"cell{i}" for i in np.r_[x.train, x.query][sampled]]
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    return a


def fit_totalvi(x, p, seed):
    """Fitted on real paired training rows. No RNA measurement in the query.

    TOTALVI handles missing *protein* natively. Its zero-RNA query here is a
    documented stress test, not an assertion of native RNA-missing support.
    """
    from scvi.model import TOTALVI

    configure(seed)
    c = counts_with_remainder(x)
    a = adata_for(x, slice(0, x.n), c)
    a.obsm["protein"] = x.raw[0][:x.n].astype(np.float32)
    TOTALVI.setup_anndata(a, protein_expression_obsm_key="protein", batch_key="section")
    model = TOTALVI(a, n_latent=p["latent"], n_hidden=p["hidden"],
                    empirical_protein_background_prior=False, override_missing_proteins=True)
    model.train(**training(p, x.n), n_epochs_kl_warmup=30, reduce_lr_on_plateau=False,
                adversarial_classifier=False)
    state = parameters(model.module, "model.")
    if x.joint:
        return None, model.get_latent_representation(), state
    b = adata_for(x, slice(x.n, None), np.zeros((x.q, c.shape[1]), np.float32))
    b.obsm["protein"] = x.raw[0][x.n:].astype(np.float32)
    require(not b.X.any(), "RNA present at inference")
    z = model.get_latent_representation(adata=b)
    rna, _ = model.get_normalized_expression(adata=b, n_samples=p["samples"],
                                              library_size=1e4, return_numpy=True,
                                              return_mean=True, batch_size=128)
    return np.log1p(rna[:, :-1]), z, state


def fit_multivi(x, p, seed):
    from anndata import AnnData
    from mudata import MuData
    from scvi.model import MULTIVI

    configure(seed)
    c = counts_with_remainder(x)
    c = np.vstack([c, np.zeros((x.q, c.shape[1]), np.float32)])
    # Histone presence in each of two disjoint bin namespaces is the observed
    # epigenomic input to the official Bernoulli accessibility likelihood.
    peaks = csr_matrix(np.hstack(x.raw) > 0, dtype=np.float32)
    require(not c[x.n:].any() and np.all(peaks.getnnz(axis=1) > 0), "invalid Mux masks")
    a = AnnData(c)
    b = AnnData(peaks)
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    b.var_names = [f"h{i}" for i in range(b.n_vars)]
    mdata = MuData({"rna": a, "atac": b})
    MULTIVI.setup_mudata(mdata, modalities={"rna_layer": "rna", "atac_layer": "atac"})
    model = MULTIVI(mdata, n_genes=a.n_vars, n_regions=b.n_vars,
                    n_hidden=p["hidden"], n_latent=p["latent"])
    model.train(**training(p, len(c)), lr=1e-3, adversarial_mixing=False, n_epochs_kl_warmup=30)
    ids = np.arange(x.n, len(c))
    z = model.get_latent_representation(indices=ids, modality="joint")
    # One draw per call avoids a version-dependent loss of the sample dimension.
    draws = [model.get_normalized_expression(indices=ids, use_z_mean=False, n_samples=1,
                                              return_numpy=True) for _ in range(p["samples"])]
    rna = np.mean(draws, axis=0)
    require(rna.shape == (x.q, c.shape[1]), "wrong MultiVI sample axis")
    return np.log1p(1e4 * rna[:, :-1]), z, parameters(model.module, "model.")


def fit_scvi(x, p, seed):
    """Pooled section-aware scVI, then within-section support interpolation.

    The count encoder never sees a spatial query. scVI does not directly map
    coordinates to expression. Both prediction and latent interpolation use
    the fixed Phase 4 eight-neighbor inverse-squared-distance rule.
    """
    from scvi.model import SCVI

    configure(seed)
    c = counts_with_remainder(x)
    if x.joint:
        # Restore both disjoint gene panels of the fully observed serial sections.
        residual = c[:, -1] - x.raw[0].sum(1)
        require((residual >= 0).all(), "inconsistent joint library")
        c = np.column_stack([x.counts, x.raw[0], residual])
    a = adata_for(x, slice(0, x.n), c)
    SCVI.setup_anndata(a, batch_key="section")
    model = SCVI(a, n_latent=p["latent"], n_hidden=p["hidden"], gene_likelihood="nb")
    model.train(**training(p, x.n), plan_kwargs={"n_epochs_kl_warmup": 20})
    state = parameters(model.module, "model.")
    if x.joint:
        return None, model.get_latent_representation(), state
    out = np.empty((x.q, x.counts.shape[1]), np.float32)
    z = np.empty((x.q, p["latent"]), np.float32)
    all_ix = np.empty((x.q, 8), dtype=np.int32)
    all_w = np.empty_like(all_ix, dtype=np.float32)
    for k in np.unique(x.batch):
        tr = np.flatnonzero(x.batch[:x.n] == k)
        q = np.flatnonzero(x.batch[x.n:] == k)
        require(len(tr) >= 8 and len(q) > 0, "insufficient support")
        s = x.library[tr]
        median = float(np.median(s[s > 0]))
        d, ix = cKDTree(x.mm[tr]).query(x.mm[x.n + q], k=8)
        w = 1 / np.maximum(d, 1e-6) ** 2
        w /= w.sum(1, keepdims=True)
        all_ix[q], all_w[q] = tr[ix], w
        # Decode only support cells needed for interpolation. Bound peak memory
        # independently of the number of sections and posterior samples.
        support, remap = np.unique(tr[ix], return_inverse=True)
        remap = remap.reshape(ix.shape)
        post = []
        for start in range(0, len(support), 128):
            sub = support[start:start + 128]
            normalized = model.get_normalized_expression(indices=sub, library_size=median,
                                                          n_samples=p["samples"], return_mean=True,
                                                          return_numpy=True)
            post.append(np.log1p(normalized[:, :-1]))
        out[q] = np.einsum("ij,ijk->ik", w, np.vstack(post)[remap])
        z[q] = np.einsum("ij,ijk->ik", w, model.get_latent_representation(indices=support)[remap])
    state.update(idw_idx=all_ix, idw_weight=all_w)
    return out, z, state
