"""Ink Layer - Neural network from scratch.

NumPy-only manual multilayer neural classifier with backprop and gradient check.
No deep learning libraries. Trains on real MNIST / sklearn digits.
Exports: catalog(), analyze() (via predict), and custom_routes(app) for FastAPI.
"""

from . import build, catalog, predict
from .predict import analyze


# Expose catalog() as a callable at package level
def catalog_func():
    """Return catalog dict as specified in the engineering contract."""
    from .catalog import catalog as cat
    return cat()


__all__ = ["analyze", "build", "catalog", "predict"]

# Make catalog() callable from engine package level
catalog = catalog_func  # noqa: F811