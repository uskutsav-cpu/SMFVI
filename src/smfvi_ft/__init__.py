"""SMFVI × Feature Topology: Gauge-Fixed, Scale-Resolved Multi-Omics Neural Fields."""

__version__ = "1.0.0"
__all__ = ["SMFVI_GF", "SMFVI_GF_C1_Guardrailed", "SMFVIGF_Paired"]


def __getattr__(name):
    # Keep model-free M2 adapter workers independent of the local neural field.
    if name in __all__:
        from .model_smfvi_gf import SMFVIGF_Paired
        return SMFVIGF_Paired
    raise AttributeError(name)
