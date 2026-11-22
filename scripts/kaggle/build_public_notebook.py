"""Convert the public notebook's source (percent format, ``# %%`` cells) into a Kaggle ``.ipynb``.

The source ``notebooks/public/casmi_public.py`` stays a plain script, so it runs and lints like any other; this
writes the notebook Kaggle shows, with its kernel metadata, into the staged public build:

    .venv/bin/python scripts/kaggle/build_public_notebook.py KAGGLE_USER [OUT_DIR]

Cells: ``# %% [markdown]`` lines lose their leading ``# ``; ``# %%`` starts a code cell. No outputs are stored.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "notebooks" / "public" / "casmi_public.py"
TITLE = "🧪 CASMI26 | Why Your CV Lies + CPU-Only Pipeline"  # Kaggle allows 5-50 characters
SLUG = "casmi26-why-your-cv-lies-cpu-only-pipeline"  # Kaggle's slug of TITLE


def cells(text: str) -> list[dict]:
    """The notebook cells of a percent-format script, in order, with trailing blank lines dropped."""
    out: list[dict] = []
    kind, lines = None, []

    def flush() -> None:
        while lines and not lines[-1].strip():
            lines.pop()
        if kind is not None and lines:
            source = [line + "\n" for line in lines]
            source[-1] = source[-1].rstrip("\n")
            cell = {"cell_type": kind, "metadata": {}, "source": source}
            if kind == "code":
                cell |= {"execution_count": None, "outputs": []}
            out.append(cell)

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        elif kind == "markdown":
            lines.append(line[2:] if line.startswith("# ") else line.lstrip("#"))
        elif kind == "code":
            lines.append(line)
    flush()
    return out


def notebook(text: str) -> dict:
    """An nbformat 4.5 notebook for Python 3 holding ``text``'s cells."""
    nb_cells = cells(text)
    for i, cell in enumerate(nb_cells):
        cell["id"] = f"cell-{i:02d}"
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main(user: str, out_dir: str = "build/kaggle-public/notebook") -> None:
    """Write ``casmi_public.ipynb`` and ``kernel-metadata.json`` (public: owner approval 2026-11-22)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "casmi_public.ipynb").write_text(json.dumps(notebook(SOURCE.read_text()), indent=1) + "\n")
    meta = {
        "id": f"{user}/{SLUG}",
        "title": TITLE,
        "code_file": "casmi_public.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,  # owner approved making it public, 2026-11-22
        "enable_gpu": False,
        "enable_internet": False,
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "dataset_sources": [f"{user}/casmi-public-code", f"{user}/casmi-public-extra", f"{user}/casmi-public-models"],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(out / "casmi_public.ipynb")


if __name__ == "__main__":
    main(*sys.argv[1:])
