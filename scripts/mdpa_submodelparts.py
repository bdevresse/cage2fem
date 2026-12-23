#!/usr/bin/env python3
"""
mdpa_submodelparts.py - add SubModelParts (boundary / load sets) to a Kratos .mdpa file.

The original .mdpa is never modified. A copy is written with the new
`Begin SubModelPart ... End SubModelPart` blocks (and, if needed, new
`Begin Conditions` blocks) appended at the end, which Kratos accepts in any order.

Usage
-----
    python mdpa_submodelparts.py model.mdpa --info                  # what is in the file?
    python mdpa_submodelparts.py --example-config > smp.json        # template to edit
    python mdpa_submodelparts.py model.mdpa -c smp.json             # -> model_smp.mdpa
    python mdpa_submodelparts.py model.mdpa -c smp.json -o out.mdpa --dry-run

As a library
------------
    from mdpa_submodelparts import Mdpa
    m = Mdpa.read("model.mdpa")
    m.add_submodelpart("DISPLACEMENT_Fixed", select={"plane": {"axis": "x", "value": "min"}})
    m.add_submodelpart("SurfaceLoad3D_Pressure", entities="conditions",
                       condition="SurfaceLoadCondition3D3N",
                       select={"plane": {"axis": "z", "value": "max"}})
    m.write("model_smp.mdpa")

Config file (JSON)
------------------
    {
      "tolerance": 1e-6,                       # optional, absolute; default 1e-6 * bbox diagonal
      "geometry_overrides": {"MyShell3D4N": "quadrilateral"},   # optional, see below
      "submodelparts": [
        {"name": "...",
         "entities": "nodes" | "conditions" | "elements",      # default "nodes"
         "condition": "SurfaceLoadCondition3D3N",              # required for "conditions"
         "properties_id": 0,                                   # for newly created conditions
         "create_missing": true,                               # create conditions that don't exist yet
         "select": { ... selector ... }}
      ]
    }
    (keys starting with "_" are ignored, use them for comments)

Selectors (several keys in one object are AND-ed; they all pick *nodes*)
    {"plane":  {"axis": "x"|"y"|"z", "value": 0.0 | "min" | "max", "tolerance": t}}
    {"plane":  {"point": [x,y,z], "normal": [nx,ny,nz], "tolerance": t}}
    {"box":    {"min": [x,y,z], "max": [x,y,z], "tolerance": t}}        # null = unbounded
    {"sphere": {"center": [x,y,z], "radius": r, "tolerance": t}}
    {"cylinder": {"point": [x,y,z], "axis": [ax,ay,az], "radius": r,
                  "on_surface": false, "axial_range": [lo, hi], "tolerance": t}}
    {"node_ids": [1, 2, 3]}
    {"submodelpart": "Name"}          # nodes of an existing SubModelPart or one defined earlier
    {"any": [sel, sel, ...]}  (union)   {"all": [sel, ...]} (intersection)   {"not": sel}

What goes into the SubModelPart
    nodes       every selected node.
    elements    elements whose nodes are all selected.
    conditions  conditions of type `condition` whose nodes are all selected. Existing ones are
                reused; missing ones are generated from the mesh:
                  1 node  (PointLoad...3D1N)   one per selected node
                  2 nodes (LineLoad...)        free edges of 2D/shell meshes, or edges on the
                                               outer skin of 3D solids
                  3/4 nodes (SurfaceLoad...)   free (outer) faces of 3D solids; outward-oriented
                Only linear (1/2/3/4-node) conditions can be generated.
    The SubModelPart also lists the nodes of its conditions/elements.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

AXES = {"x": 0, "y": 1, "z": 2}
_SUFFIX = re.compile(r"(\d)D(\d+)N$")  # e.g. SmallDisplacementElement3D4N -> (3, 4)
_SHELL_LIKE = re.compile(r"shell|membrane", re.I)
_NAME_OK = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Corner-node ring of every facet of each supported (linear) cell:
# faces for 3D cells, edges for 2D cells, end points for lines.
TOPOLOGIES = {
    "point":         {"dim": 0, "facets": []},
    "line":          {"dim": 1, "facets": [(0,), (1,)]},
    "triangle":      {"dim": 2, "facets": [(0, 1), (1, 2), (2, 0)]},
    "quadrilateral": {"dim": 2, "facets": [(0, 1), (1, 2), (2, 3), (3, 0)]},
    "tetrahedron":   {"dim": 3, "facets": [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]},
    "pyramid":       {"dim": 3, "facets": [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]},
    "prism":         {"dim": 3, "facets": [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]},
    "hexahedron":    {"dim": 3, "facets": [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
                                           (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]},
}

EXAMPLE_CONFIG = {
    "_comment": "Edit names/values to your model. Run with --info to see the bounding box.",
    "submodelparts": [
        {"name": "DISPLACEMENT_Fixed", "entities": "nodes",
         "select": {"plane": {"axis": "x", "value": "min"}}},
        {"name": "DISPLACEMENT_Symmetry_Y", "entities": "nodes",
         "select": {"all": [{"plane": {"axis": "y", "value": 0.0}},
                            {"not": {"submodelpart": "DISPLACEMENT_Fixed"}}]}},
        {"name": "SurfaceLoad3D_Pressure", "entities": "conditions",
         "condition": "SurfaceLoadCondition3D3N",
         "select": {"plane": {"axis": "x", "value": "max"}}},
        {"name": "PointLoad3D_Tip", "entities": "conditions",
         "condition": "PointLoadCondition3D1N",
         "select": {"sphere": {"center": [10.0, 0.0, 1.0], "radius": 0.01}}},
        {"name": "LineLoad3D_Edge", "entities": "conditions",
         "condition": "LineLoadCondition3D2N",
         "select": {"box": {"min": [None, 0.0, 1.0], "max": [None, 0.0, 1.0]}}},
    ],
}


class MdpaError(Exception):
    pass


# --------------------------------------------------------------------------- small helpers
def _vec3(v, name="vector"):
    v = [float(x) for x in v]
    if len(v) == 2:
        v.append(0.0)
    if len(v) != 3:
        raise MdpaError(f"{name} must have 2 or 3 components, got {v}")
    return v


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    if n == 0.0:
        raise MdpaError("zero-length direction vector")
    return [x / n for x in v]


def _bounds(v):
    if v is None:
        return [None, None, None]
    v = list(v) + [None] * (3 - len(v))
    return [None if x is None else float(x) for x in v[:3]]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def guess_topology(ename, overrides):
    """Map a Kratos element name (e.g. SmallDisplacementElement3D4N) to a geometry name."""
    if ename in overrides:
        if overrides[ename] not in TOPOLOGIES:
            raise MdpaError(f"geometry_overrides['{ename}']: unknown geometry "
                            f"'{overrides[ename]}', use one of {sorted(TOPOLOGIES)}")
        return overrides[ename]
    m = _SUFFIX.search(ename)
    if not m:
        return None
    sd, n = int(m.group(1)), int(m.group(2))
    if n == 1:
        return "point"
    if n == 2:
        return "line"
    if n == 3:
        return "triangle"
    if n == 4:  # 3D4N is a tetrahedron unless the name says shell/membrane
        return "quadrilateral" if sd == 2 or _SHELL_LIKE.search(ename) else "tetrahedron"
    if sd == 3:
        return {5: "pyramid", 6: "prism", 8: "hexahedron"}.get(n)
    return None


def _is_planar_2d(ename):
    m = _SUFFIX.search(ename)
    return bool(m) and m.group(1) == "2"


# --------------------------------------------------------------------------- data model
@dataclass
class SubModelPart:
    name: str
    nodes: list = field(default_factory=list)
    elements: list = field(default_factory=list)
    conditions: list = field(default_factory=list)
    new: bool = False
    created: int = 0  # conditions newly generated for this SubModelPart


class Mdpa:
    def __init__(self, geometry_overrides=None, tolerance=None):
        self.path = None
        self.nodes = {}            # id -> (x, y, z)
        self.elements = {}         # type name -> [(id, properties_id, connectivity)]
        self.conditions = {}       # type name -> [(id, properties_id, connectivity)]
        self.submodelparts = {}    # full (dotted) name -> SubModelPart
        self.node_sets = {}        # name -> set of node ids, for the "submodelpart" selector
        self.new_conditions = {}   # type name -> [(id, properties_id, connectivity)]
        self.geometry_overrides = dict(geometry_overrides or {})
        self.tolerance = tolerance
        self._cond_index = {}      # type name -> {sorted connectivity: (id, connectivity)}
        self._next_cond_id = 1
        self._warned = set()

    # ------------------------------------------------------------------ reading
    @classmethod
    def read(cls, path, **kwargs):
        m = cls(**kwargs)
        m.path = Path(path)
        m._parse()
        return m

    def _parse(self):
        blocks, smp_path, max_cid = [], [], 0
        with open(self.path, "r", errors="replace") as fh:
            for lineno, raw in enumerate(fh, 1):
                line = raw.split("//", 1)[0].strip()
                if not line:
                    continue
                tok = line.split()
                if tok[0] == "Begin":
                    kind = tok[1] if len(tok) > 1 else ""
                    name = tok[2] if len(tok) > 2 else ""
                    blocks.append((kind, name))
                    if kind == "SubModelPart":
                        smp_path.append(name)
                        full = ".".join(smp_path)
                        self.submodelparts[full] = SubModelPart(full)
                    continue
                if tok[0] == "End":
                    kind = tok[1] if len(tok) > 1 else ""
                    if not blocks or blocks[-1][0] != kind:
                        raise MdpaError(f"{self.path}:{lineno}: unexpected '{line}'")
                    if kind == "SubModelPart":
                        smp_path.pop()
                    blocks.pop()
                    continue
                if not blocks:
                    continue
                kind, name = blocks[-1]
                try:
                    if kind == "Nodes":
                        z = float(tok[3]) if len(tok) > 3 else 0.0
                        self.nodes[int(tok[0])] = (float(tok[1]), float(tok[2]), z)
                    elif kind == "Elements":
                        self.elements.setdefault(name, []).append(
                            (int(tok[0]), int(tok[1]), tuple(int(t) for t in tok[2:])))
                    elif kind == "Conditions":
                        cid = int(tok[0])
                        max_cid = max(max_cid, cid)
                        self.conditions.setdefault(name, []).append(
                            (cid, int(tok[1]), tuple(int(t) for t in tok[2:])))
                    elif kind == "SubModelPartNodes":
                        self.submodelparts[".".join(smp_path)].nodes.extend(int(t) for t in tok)
                    elif kind == "SubModelPartElements":
                        self.submodelparts[".".join(smp_path)].elements.extend(int(t) for t in tok)
                    elif kind == "SubModelPartConditions":
                        self.submodelparts[".".join(smp_path)].conditions.extend(int(t) for t in tok)
                except (ValueError, IndexError) as exc:
                    raise MdpaError(f"{self.path}:{lineno}: cannot parse '{line}' in "
                                    f"'Begin {kind}' block ({exc})") from None
        if blocks:
            raise MdpaError(f"{self.path}: block 'Begin {blocks[-1][0]}' is never closed")
        if not self.nodes:
            raise MdpaError(f"{self.path}: no 'Begin Nodes' block found - is this an mdpa file?")
        self._next_cond_id = max_cid + 1
        for full, smp in self.submodelparts.items():
            self.node_sets[full] = set(smp.nodes)
        coords = list(self.nodes.values())
        self.bbox_min = [min(c[i] for c in coords) for i in range(3)]
        self.bbox_max = [max(c[i] for c in coords) for i in range(3)]
        if self.tolerance is None:
            diag = math.dist(self.bbox_min, self.bbox_max)
            self.tolerance = 1e-6 * diag if diag > 0 else 1e-12

    # ------------------------------------------------------------------ node selection
    def select_nodes(self, spec):
        if isinstance(spec, list):
            out = set()
            for s in spec:
                out |= self.select_nodes(s)
            return out
        if not isinstance(spec, dict):
            raise MdpaError(f"a selector must be an object, got {spec!r}")
        handlers = {
            "plane": self._sel_plane, "box": self._sel_box, "sphere": self._sel_sphere,
            "cylinder": self._sel_cylinder, "node_ids": self._sel_ids,
            "submodelpart": self._sel_smp, "any": self._sel_any, "all": self._sel_all,
            "not": self._sel_not,
        }
        result = None
        for key, val in spec.items():
            if key.startswith("_"):
                continue
            if key not in handlers:
                raise MdpaError(f"unknown selector '{key}', use one of {sorted(handlers)}")
            try:
                found = handlers[key](val)
            except KeyError as exc:
                raise MdpaError(f"selector '{key}': missing entry {exc}") from None
            result = found if result is None else result & found
        if result is None:
            raise MdpaError("empty selector")
        return result

    def _tol(self, d):
        return float(d.get("tolerance", self.tolerance))

    def _sel_plane(self, p):
        tol = self._tol(p)
        if "axis" in p:
            ax = AXES.get(str(p["axis"]).lower())
            if ax is None:
                raise MdpaError(f"plane axis must be x, y or z, got {p['axis']!r}")
            v = p["value"]
            if isinstance(v, str):
                if v.lower() not in ("min", "max"):
                    raise MdpaError(f"plane value must be a number, 'min' or 'max', got {v!r}")
                v = (self.bbox_min if v.lower() == "min" else self.bbox_max)[ax]
            v = float(v)
            return {n for n, c in self.nodes.items() if abs(c[ax] - v) <= tol}
        point, normal = _vec3(p["point"], "point"), _unit(_vec3(p["normal"], "normal"))
        return {n for n, c in self.nodes.items() if abs(_dot(_sub(c, point), normal)) <= tol}

    def _sel_box(self, b):
        tol = self._tol(b)
        lo, hi = _bounds(b.get("min")), _bounds(b.get("max"))
        out = set()
        for n, c in self.nodes.items():
            if all((lo[i] is None or c[i] >= lo[i] - tol) and (hi[i] is None or c[i] <= hi[i] + tol)
                   for i in range(3)):
                out.add(n)
        return out

    def _sel_sphere(self, s):
        r = float(s["radius"]) + self._tol(s)
        c0 = _vec3(s["center"], "center")
        return {n for n, c in self.nodes.items() if math.dist(c, c0) <= r}

    def _sel_cylinder(self, s):
        tol, r = self._tol(s), float(s["radius"])
        p0, ax = _vec3(s["point"], "point"), _unit(_vec3(s["axis"], "axis"))
        rng = s.get("axial_range")
        out = set()
        for n, c in self.nodes.items():
            v = _sub(c, p0)
            t = _dot(v, ax)
            if rng is not None and not (rng[0] - tol <= t <= rng[1] + tol):
                continue
            d = math.sqrt(max(0.0, _dot(v, v) - t * t))
            if (abs(d - r) <= tol) if s.get("on_surface", False) else (d <= r + tol):
                out.add(n)
        return out

    def _sel_ids(self, ids):
        ids = {int(i) for i in ids}
        missing = ids - self.nodes.keys()
        if missing:
            raise MdpaError(f"node_ids not in the mesh: {sorted(missing)[:10]}")
        return ids

    def _sel_smp(self, name):
        if name not in self.node_sets:
            raise MdpaError(f"no SubModelPart named '{name}' (known: {sorted(self.node_sets)})")
        return set(self.node_sets[name])

    def _sel_any(self, lst):
        return set().union(*(self.select_nodes(s) for s in lst)) if lst else set()

    def _sel_all(self, lst):
        if not lst:
            raise MdpaError("'all' needs at least one selector")
        sets = [self.select_nodes(s) for s in lst]
        return set.intersection(*sets)

    def _sel_not(self, sel):
        return set(self.nodes) - self.select_nodes(sel)

    # ------------------------------------------------------------------ condition generation
    @staticmethod
    def _condition_shape(cname):
        """(topological dimension, number of nodes) of a linear condition from its name."""
        m = _SUFFIX.search(cname)
        if not m:
            raise MdpaError(f"cannot infer the geometry of condition '{cname}' "
                            "(its name must end like '3D3N')")
        sd, n = int(m.group(1)), int(m.group(2))
        if n == 1:
            return 0, 1
        if n == 2:
            return 1, 2
        if n in (3, 4) and sd == 3:
            return 2, n
        raise MdpaError(f"condition '{cname}': only linear point/line/triangle/quad conditions "
                        "can be generated; use an existing-conditions mdpa or add it by hand")

    def _topology(self, ename):
        t = guess_topology(ename, self.geometry_overrides)
        if t is None and ename not in self._warned:
            self._warned.add(ename)
            print(f"warning: element type '{ename}' not recognised, ignored when generating "
                  "conditions (add it under 'geometry_overrides' if it matters)", file=sys.stderr)
        return t

    def _free_facets(self, node_set, blocks, min_in_set):
        """Facets of the cells in `blocks` that belong to exactly one cell, restricted to
        facets with at least `min_in_set` nodes in node_set (neighbours share those nodes, so
        the count of cells per facet stays exact). -> {sorted key: (ring, parent conn, planar)}"""
        counts, first = Counter(), {}
        for ename, topo, block in blocks:
            planar = _is_planar_2d(ename)
            for _, _, conn in block:
                for local in TOPOLOGIES[topo]["facets"]:
                    ring = tuple(conn[i] for i in local)
                    if sum(1 for n in ring if n in node_set) < min_in_set:
                        continue
                    key = tuple(sorted(ring))
                    counts[key] += 1
                    first.setdefault(key, (ring, conn, planar))
        return {k: first[k] for k, c in counts.items() if c == 1}

    def _orient(self, ring, conn, planar):
        """Outward orientation: 3D faces get an outward normal (right-hand rule on the ring);
        edges of planar 2D cells run counter-clockwise around the cell (outward normal on the right)."""
        pts = [self.nodes[n] for n in ring]
        if len(ring) >= 3:
            normal = _cross(_sub(pts[1], pts[0]), _sub(pts[2], pts[0]))
            fc = [sum(p[i] for p in pts) / len(pts) for i in range(3)]
            cc = [sum(self.nodes[n][i] for n in conn) / len(conn) for i in range(3)]
            if _dot(normal, _sub(fc, cc)) < 0:
                return (ring[0],) + ring[:0:-1]
        elif len(ring) == 2 and planar:
            c = [self.nodes[n] for n in conn]
            area2 = sum(c[i][0] * c[(i + 1) % len(c)][1] - c[(i + 1) % len(c)][0] * c[i][1]
                        for i in range(len(c)))
            if area2 < 0:
                return ring[::-1]
        return ring

    def _collect_entities(self, cname, node_set):
        cdim, cn = self._condition_shape(cname)
        found = {}
        if cdim == 0:
            return {(n,): (n,) for n in sorted(node_set)}
        by_dim = {}
        for ename, block in self.elements.items():
            topo = self._topology(ename)
            if topo is not None:
                by_dim.setdefault(TOPOLOGIES[topo]["dim"], []).append((ename, topo, block))
        for D, blocks in sorted(by_dim.items()):
            if D == cdim:  # e.g. surface load on shell elements, line load on trusses/beams
                for _, _, block in blocks:
                    for _, _, conn in block:
                        if len(conn) == cn and all(n in node_set for n in conn):
                            found.setdefault(tuple(sorted(conn)), conn)
            elif D == cdim + 1:  # free faces of solids / free edges of 2D and shell meshes
                free = self._free_facets(node_set, blocks, min_in_set=cn)
                for key, (ring, conn, planar) in free.items():
                    if len(ring) == cn and all(n in node_set for n in ring):
                        found.setdefault(key, self._orient(ring, conn, planar))
            elif D == cdim + 2:  # edges on the outer skin of 3D solids
                free = self._free_facets(node_set, blocks, min_in_set=cn)
                for ring, _, _ in free.values():
                    for i in range(len(ring)):
                        a, b = ring[i], ring[(i + 1) % len(ring)]
                        if a in node_set and b in node_set:
                            found.setdefault(tuple(sorted((a, b))), (a, b))
        return found

    def _index_for(self, cname):
        if cname not in self._cond_index:
            self._cond_index[cname] = {tuple(sorted(conn)): (cid, conn)
                                       for cid, _, conn in self.conditions.get(cname, [])}
        return self._cond_index[cname]

    def _conditions_for(self, cname, node_set, properties_id, create_missing):
        index = self._index_for(cname)
        out = [(cid, conn) for cid, conn in index.values() if all(n in node_set for n in conn)]
        created = 0
        if create_missing:
            for key, ring in sorted(self._collect_entities(cname, node_set).items()):
                if key in index:
                    continue
                cid = self._next_cond_id
                self._next_cond_id += 1
                self.new_conditions.setdefault(cname, []).append((cid, properties_id, ring))
                index[key] = (cid, ring)
                out.append((cid, ring))
                created += 1
        return out, created

    # ------------------------------------------------------------------ public API
    def add_submodelpart(self, name, select, entities="nodes", condition=None,
                         properties_id=0, create_missing=True):
        if not _NAME_OK.match(name or ""):
            raise MdpaError(f"invalid SubModelPart name {name!r}: use letters, digits and '_' "
                            "(no spaces or dots), starting with a letter or '_'")
        if name in self.submodelparts:
            raise MdpaError(f"a SubModelPart named '{name}' already exists in this file/config")
        node_set = self.select_nodes(select)
        if not node_set:
            raise MdpaError(f"'{name}': the selection matched no nodes. Check coordinates and "
                            f"tolerance (currently {self.tolerance:g}); --info shows the bounding box.")
        smp = SubModelPart(name, new=True)
        if entities == "nodes":
            smp.nodes = sorted(node_set)
        elif entities == "elements":
            ids, nodes = [], set()
            for block in self.elements.values():
                for eid, _, conn in block:
                    if all(n in node_set for n in conn):
                        ids.append(eid)
                        nodes.update(conn)
            smp.elements, smp.nodes = sorted(ids), sorted(nodes)
        elif entities == "conditions":
            if not condition:
                raise MdpaError(f"'{name}': entities 'conditions' needs a 'condition' type, "
                                "e.g. \"SurfaceLoadCondition3D3N\"")
            conds, smp.created = self._conditions_for(condition, node_set, int(properties_id),
                                                     create_missing)
            smp.conditions = sorted(cid for cid, _ in conds)
            smp.nodes = sorted({n for _, conn in conds for n in conn})
        else:
            raise MdpaError(f"'{name}': entities must be nodes, conditions or elements, "
                            f"got {entities!r}")
        if not (smp.nodes or smp.elements or smp.conditions) or \
                (entities in ("conditions", "elements") and not (smp.conditions or smp.elements)):
            raise MdpaError(f"'{name}': no {entities} found inside the selected nodes"
                            + (f" (no {condition} faces/edges lie fully on the selection - "
                               "check the selector and that the mesh has such boundary entities)"
                               if entities == "conditions" else ""))
        self.submodelparts[name] = smp
        self.node_sets[name] = set(smp.nodes)
        return smp

    def appended_text(self):
        out = ["\n// ---- added by mdpa_submodelparts.py ----\n"]
        for cname, recs in self.new_conditions.items():
            out.append(f"\nBegin Conditions {cname}\n")
            out.extend(f"    {cid} {pid} {' '.join(map(str, conn))}\n" for cid, pid, conn in recs)
            out.append("End Conditions\n")
        for smp in (s for s in self.submodelparts.values() if s.new):
            out.append(f"\nBegin SubModelPart {smp.name}\n")
            for block, ids in (("SubModelPartNodes", smp.nodes),
                               ("SubModelPartElements", smp.elements),
                               ("SubModelPartConditions", smp.conditions)):
                if ids:
                    out.append(f"    Begin {block}\n")
                    out.extend(f"        {i}\n" for i in ids)
                    out.append(f"    End {block}\n")
            out.append("End SubModelPart\n")
        return "".join(out)

    def write(self, out_path):
        src, dst = self.path.resolve(), Path(out_path).resolve()
        if src == dst:
            raise MdpaError("output file must differ from the input file")
        shutil.copyfile(src, dst)
        with open(src, "rb") as fh:
            fh.seek(0, 2)
            needs_newline = False
            if fh.tell() > 0:
                fh.seek(-1, 2)
                needs_newline = fh.read(1) not in (b"\n", b"\r")
        with open(dst, "a", newline="\n") as fh:
            if needs_newline:
                fh.write("\n")
            fh.write(self.appended_text())
        return dst

    def verify(self, out_path):
        """Re-read the written file and check every new SubModelPart came back intact."""
        again = Mdpa.read(out_path)
        for smp in (s for s in self.submodelparts.values() if s.new):
            got = again.submodelparts.get(smp.name)
            if got is None:
                raise MdpaError(f"verification failed: '{smp.name}' missing from {out_path}")
            if (sorted(got.nodes), sorted(got.elements), sorted(got.conditions)) != \
                    (smp.nodes, smp.elements, smp.conditions):
                raise MdpaError(f"verification failed: contents of '{smp.name}' differ")
        known = {cid for recs in again.conditions.values() for cid, _, _ in recs}
        for smp in (s for s in again.submodelparts.values() if s.conditions):
            bad = set(smp.conditions) - known
            if bad:
                raise MdpaError(f"verification failed: '{smp.name}' refers to unknown "
                                f"condition ids {sorted(bad)[:5]}")
        return True


# --------------------------------------------------------------------------- CLI
def print_info(m):
    print(f"File: {m.path}")
    print(f"Nodes: {len(m.nodes)}")
    print("Bounding box:")
    for name, i in AXES.items():
        print(f"  {name}: {m.bbox_min[i]:.6g} .. {m.bbox_max[i]:.6g}")
    print(f"Default tolerance: {m.tolerance:.3g}")
    for title, blocks in (("Elements", m.elements), ("Conditions", m.conditions)):
        print(f"{title}:" + ("" if blocks else " none"))
        for name, recs in blocks.items():
            extra = ""
            if title == "Elements":
                topo = guess_topology(name, m.geometry_overrides)
                extra = f"  [{topo or 'unrecognised geometry'}]"
            print(f"  {name}: {len(recs)}{extra}")
    print("Existing SubModelParts:" + ("" if m.submodelparts else " none"))
    for name, s in m.submodelparts.items():
        print(f"  {name}: {len(s.nodes)} nodes, {len(s.elements)} elements, "
              f"{len(s.conditions)} conditions")
    print("Nodes on the bounding-box planes (within the default tolerance):")
    for name, i in AXES.items():
        lo = sum(1 for c in m.nodes.values() if abs(c[i] - m.bbox_min[i]) <= m.tolerance)
        hi = sum(1 for c in m.nodes.values() if abs(c[i] - m.bbox_max[i]) <= m.tolerance)
        print(f"  {name}=min: {lo}   {name}=max: {hi}")


def apply_config(m, cfg):
    allowed = {"name", "entities", "condition", "properties_id", "create_missing", "select"}
    specs = cfg.get("submodelparts")
    if not isinstance(specs, list) or not specs:
        raise MdpaError("config needs a non-empty 'submodelparts' list")
    results = []
    for i, spec in enumerate(specs, 1):
        spec = {k: v for k, v in spec.items() if not k.startswith("_")}
        unknown = set(spec) - allowed
        if unknown:
            raise MdpaError(f"submodelparts[{i}]: unknown keys {sorted(unknown)}")
        if "name" not in spec or "select" not in spec:
            raise MdpaError(f"submodelparts[{i}]: 'name' and 'select' are required")
        smp = m.add_submodelpart(spec["name"], spec["select"],
                                 entities=spec.get("entities", "nodes"),
                                 condition=spec.get("condition"),
                                 properties_id=spec.get("properties_id", 0),
                                 create_missing=spec.get("create_missing", True))
        results.append((smp, spec.get("condition")))
    return results


def print_summary(results):
    print("SubModelParts to add:")
    for smp, cond in results:
        parts = [f"{len(smp.nodes)} nodes"]
        if smp.elements:
            parts.append(f"{len(smp.elements)} elements")
        if smp.conditions:
            note = f", {smp.created} newly created" if smp.created else ", all pre-existing"
            parts.append(f"{len(smp.conditions)} x {cond}{note}")
        print(f"  {smp.name}: " + ", ".join(parts))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Add SubModelParts to a Kratos .mdpa file.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("mdpa", nargs="?", help="input .mdpa file")
    ap.add_argument("-c", "--config", help="JSON file describing the SubModelParts to add")
    ap.add_argument("-o", "--output", help="output file (default: <input>_smp.mdpa)")
    ap.add_argument("--info", action="store_true", help="summarise the mdpa and exit")
    ap.add_argument("--dry-run", action="store_true", help="do everything except write the file")
    ap.add_argument("--no-verify", action="store_true", help="skip re-reading the output")
    ap.add_argument("--example-config", action="store_true", help="print an example config and exit")
    args = ap.parse_args(argv)

    if args.example_config:
        print(json.dumps(EXAMPLE_CONFIG, indent=2))
        return 0
    if not args.mdpa:
        ap.error("an input .mdpa file is required")
    try:
        cfg = {}
        if args.config:
            with open(args.config) as fh:
                cfg = json.load(fh)
        m = Mdpa.read(args.mdpa, geometry_overrides=cfg.get("geometry_overrides"),
                      tolerance=cfg.get("tolerance"))
        if args.info or not args.config:
            print_info(m)
            if not args.config:
                return 0
            print()
        results = apply_config(m, cfg)
        print_summary(results)
        if args.dry_run:
            print("Dry run: nothing written.")
            return 0
        src = Path(args.mdpa)
        out = Path(args.output) if args.output else src.with_name(src.stem + "_smp" + src.suffix)
        m.write(out)
        if not args.no_verify:
            m.verify(out)
        print(f"Wrote {out}" + ("" if args.no_verify else " (re-read and verified)"))
        return 0
    except (MdpaError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Nothing was written.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
