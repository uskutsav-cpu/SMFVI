"""Model-agnostic three-tier identifiability, certification, and stability audit API."""

from smfvi_gf._runtime import single_thread

single_thread()

from smfvi_ft import __version__

from .api import (
    C2NLProjectionReport,
    GaugeAuditReport,
    GraphStabilityReport,
    ResolutionCertificateReport,
    audit_gauge_perturbation,
    audit_graph_stability,
    certify_linear_resolution,
    project_c2nl_readout,
)

__all__ = [
    "__version__",
    "C2NLProjectionReport",
    "GaugeAuditReport",
    "GraphStabilityReport",
    "ResolutionCertificateReport",
    "project_c2nl_readout",
    "audit_gauge_perturbation",
    "certify_linear_resolution",
    "audit_graph_stability",
]
