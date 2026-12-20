"""Minimal ASCII .vtu writer (one cell type per file) for ParaView."""
from __future__ import annotations

import re

import numpy as np

VTK_TRIANGLE = 5
VTK_TETRA = 10


def safe_name(s):
    return re.sub(r"[^0-9A-Za-z_]", "_", str(s))


def _array(fh, data, name=None, vtk_type=None):
    data = np.asarray(data)
    if vtk_type is None:
        vtk_type = ("UInt8" if data.dtype == np.uint8 else
                    "Int64" if data.dtype.kind in "iub" else "Float64")
    comps = data.shape[1] if data.ndim == 2 else 1
    nm = f' Name="{name}"' if name else ""
    fh.write(f'<DataArray type="{vtk_type}"{nm} NumberOfComponents="{comps}" format="ascii">\n')
    np.savetxt(fh, data.reshape(len(data), -1), fmt="%.10g" if vtk_type == "Float64" else "%d")
    fh.write("</DataArray>\n")


def write_vtu(path, X, cell_types, cells, point_data=None, cell_data=None):
    X = np.asarray(X, dtype=float)
    cells = np.asarray(cells, dtype=np.int64)
    m, k = cells.shape
    with open(path, "w") as fh:
        fh.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" '
                 'byte_order="LittleEndian" header_type="UInt64">\n<UnstructuredGrid>\n'
                 f'<Piece NumberOfPoints="{len(X)}" NumberOfCells="{m}">\n<Points>\n')
        _array(fh, X)
        fh.write("</Points>\n<Cells>\n")
        _array(fh, cells.reshape(-1), "connectivity")
        _array(fh, k * np.arange(1, m + 1), "offsets")
        _array(fh, np.asarray(cell_types, dtype=np.uint8), "types")
        fh.write("</Cells>\n")
        for tag, data in (("PointData", point_data), ("CellData", cell_data)):
            fh.write(f"<{tag}>\n")
            for name, arr in (data or {}).items():
                _array(fh, arr, name)
            fh.write(f"</{tag}>\n")
        fh.write("</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")
