"""Ink Layer - Neural network from scratch.

NumPy-only manual multilayer neural classifier with backprop and gradient check.
No deep learning libraries. Trains on real MNIST / sklearn digits.
Exports: catalog(), analyze(params), and custom_routes(app) for FastAPI.
"""

from . import analyze, build, catalog, predict

__all__ = ["analyze", "build", "catalog", "predict"]