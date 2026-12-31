"""Single-threaded, fully observed spatial integration with SMFVI-GF."""

from ._runtime import single_thread

single_thread()

from smfvi_ft import SMFVI_GF, __version__
from smfvi_ft.transferability import (
    transferability_certificate as compute_transfer_certificate,
)

from .anndata_api import (
    audit_gauge_identifiability,
    fit_anndata,
    fit_spatialdata,
    sparse_coupled_diffusion,
)

__all__ = [
    "SMFVI_GF",
    "__version__",
    "audit_gauge_identifiability",
    "compute_transfer_certificate",
    "fit_anndata",
    "fit_spatialdata",
    "sparse_coupled_diffusion",
]
