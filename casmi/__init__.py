"""CASMI 2026: rank candidate structures for molecules measured by tandem mass spectrometry.

Layers (dependencies point inwards only; ``tests/test_architecture.py`` enforces it):

- ``casmi.domain``: entities and pure rules (spectra, adducts, peak maths, candidates, scoring,
  folds). Depends on the standard library and numpy only.
- ``casmi.application``: use cases and the ports (Protocols) they need from the outside world.
  Depends on ``domain``.
- ``casmi.adapters``: implementations of the ports (RDKit, parquet, CSV, search indexes).
  Depends on ``application`` and ``domain``.
- ``casmi.interfaces``: entry points (CLI, Kaggle notebook) that wire adapters into use cases.
"""
