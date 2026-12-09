"""Minimal mesh readers/writers (OBJ, PLY ascii/binary-LE) - no dependencies.

MeshLab exports OBJ and PLY; both are read here.  Polygons with more than 3
vertices are fan-triangulated.  Unreferenced vertices are removed.
"""
from __future__ import annotations

import os

import numpy as np


def compact(V, F):
    """Drop unreferenced vertices, remap faces."""
    F = np.asarray(F, dtype=np.int64)
    used = np.unique(F)
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return np.asarray(V)[used], remap[F]


def write_obj(path, V, F):
    with open(path, "w") as fh:
        for x in V:
            fh.write("v %.12g %.12g %.12g\n" % tuple(x))
        for f in F:
            fh.write("f " + " ".join(str(int(i) + 1) for i in f) + "\n")


def read_obj(path):
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(t) for t in line.split()[1:4]])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(V) + i)
                for k in range(1, len(idx) - 1):
                    F.append([idx[0], idx[k], idx[k + 1]])
    return np.array(V, dtype=float), np.array(F, dtype=np.int64)


_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2",
              "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
              "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
              "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def write_ply(path, V, F, binary=True):
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    head = ["ply", "format binary_little_endian 1.0" if binary else "format ascii 1.0",
            f"element vertex {len(V)}", "property double x", "property double y",
            "property double z", f"element face {len(F)}",
            "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode())
        if binary:
            fh.write(V.astype("<f8").tobytes())
            rec = np.empty(len(F), dtype=[("n", "u1"), ("i", "<i4", (3,))])
            rec["n"] = 3
            rec["i"] = F
            fh.write(rec.tobytes())
        else:
            for x in V:
                fh.write(("%.12g %.12g %.12g\n" % tuple(x)).encode())
            for f in F:
                fh.write(("3 %d %d %d\n" % tuple(f)).encode())


def read_ply(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    end = raw.index(b"end_header")
    nl = raw.index(b"\n", end) + 1
    header = raw[:nl].decode("ascii", "replace").splitlines()
    body = raw[nl:]
    fmt = [h for h in header if h.startswith("format")][0].split()[1]
    elements = []
    for h in header:
        t = h.split()
        if not t:
            continue
        if t[0] == "element":
            elements.append([t[1], int(t[2]), []])
        elif t[0] == "property":
            elements[-1][2].append(t[1:])
    if fmt == "ascii":
        lines = body.decode().splitlines()
        pos = 0
        V = F = None
        for name, count, props in elements:
            chunk = lines[pos:pos + count]
            pos += count
            if name == "vertex":
                names = [p[-1] for p in props]
                data = np.array([[float(t) for t in ln.split()[:len(props)]] for ln in chunk])
                V = data[:, [names.index("x"), names.index("y"), names.index("z")]]
            elif name == "face":
                F = []
                for ln in chunk:
                    t = [int(x) for x in ln.split()]
                    idx = t[1:1 + t[0]]
                    for k in range(1, len(idx) - 1):
                        F.append([idx[0], idx[k], idx[k + 1]])
                F = np.array(F, dtype=np.int64)
        return V, F
    if fmt != "binary_little_endian":
        raise ValueError(f"unsupported PLY format {fmt}")
    off = 0
    V = F = None
    for name, count, props in elements:
        if name == "vertex":
            dt = np.dtype([(p[-1], "<" + _PLY_TYPES[p[0]]) for p in props])
            arr = np.frombuffer(body, dtype=dt, count=count, offset=off)
            off += dt.itemsize * count
            V = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(float)
        elif name == "face":
            lp = [p for p in props if p[0] == "list"][0]
            ct, it = "<" + _PLY_TYPES[lp[1]], "<" + _PLY_TYPES[lp[2]]
            extra = [p for p in props if p[0] != "list"]
            if not extra:
                try:      # fast path: all triangles
                    dt = np.dtype([("n", ct), ("i", it, (3,))])
                    arr = np.frombuffer(body, dtype=dt, count=count, offset=off)
                    if (arr["n"] == 3).all():
                        off += dt.itemsize * count
                        F = arr["i"].astype(np.int64)
                        continue
                except ValueError:
                    pass
            Fl = []
            cs, isz = np.dtype(ct).itemsize, np.dtype(it).itemsize
            for _ in range(count):
                n = int(np.frombuffer(body, dtype=ct, count=1, offset=off)[0])
                off += cs
                idx = np.frombuffer(body, dtype=it, count=n, offset=off).astype(np.int64)
                off += isz * n
                for p in extra:
                    off += np.dtype("<" + _PLY_TYPES[p[0]]).itemsize
                for k in range(1, n - 1):
                    Fl.append([idx[0], idx[k], idx[k + 1]])
            F = np.array(Fl, dtype=np.int64)
        else:  # skip unknown element: only fixed-size supported
            sz = sum(np.dtype("<" + _PLY_TYPES[p[0]]).itemsize for p in props)
            off += sz * count
    return V, F


def read_mesh(path):
    """Read a triangle mesh: OBJ, PLY (any other format via meshio if installed)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".obj":
        V, F = read_obj(path)
    elif ext == ".ply":
        V, F = read_ply(path)
    else:
        try:
            import meshio
        except ImportError as e:
            raise ValueError(f"unsupported mesh format {ext!r} (use OBJ or PLY, "
                             "or install meshio)") from e
        m = meshio.read(path)
        V = m.points[:, :3]
        F = np.vstack([c.data[:, :3] for c in m.cells if c.type == "triangle"])
    return compact(V, F)
