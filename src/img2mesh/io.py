import json
from pathlib import Path

import meshio
import numpy as np

from img2mesh.mesh.base import MeshResult

FORMATS = ("msh", "vtk", "json")


def write_mesh(result: MeshResult, path: str | Path, fmt: str | None = None) -> Path:
    path = Path(path)
    if fmt is None:
        fmt = path.suffix.lstrip(".").lower() or "msh"
    if fmt not in FORMATS:
        raise ValueError(f"unknown format '{fmt}'. Choose from: {', '.join(FORMATS)}")
    if fmt == "json":
        _write_json(result, path)
    else:
        if fmt == "msh":
            fmt = "gmsh"
        cells = [meshio.CellBlock(cell_type=t, data=np.asarray(c)) for t, c in result.cells.items()]
        point_data = {}
        cell_data = {}
        mesh = meshio.Mesh(points=result.points, cells=cells)
        if result.cell_labels is not None:
            total = sum(len(c) for c in result.cells.values())
            cell_data = {"material": [result.cell_labels.reshape(-1).tolist() + [0] * (total - len(result.cell_labels))]}
        meshio.write(path, mesh, file_format=fmt)
    if result.markers is not None and len(result.markers):
        marker_path = path.with_suffix(".markers.vtk")
        meshio.write(
            marker_path,
            meshio.Mesh(points=np.column_stack([result.markers, np.zeros(len(result.markers))]), cells=[]),
            file_format="vtk",
        )
    return path


def _write_json(result: MeshResult, path: Path) -> None:
    payload = {
        "points": result.points.tolist(),
        "cells": {t: np.asarray(c).tolist() for t, c in result.cells.items()},
        "cell_labels": None if result.cell_labels is None else result.cell_labels.tolist(),
        "markers": None if result.markers is None else result.markers.tolist(),
        "meta": result.meta,
    }
    path.write_text(json.dumps(payload))
