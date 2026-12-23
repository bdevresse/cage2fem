#!/usr/bin/env python3
"""Write the built-in test cages as JSON (for tests / to import into Blender)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from subdivfe import shapes  # noqa: E402

CAGES = {
    "plate": lambda: shapes.plate(6, 4, 3.0, 2.0),
    "hypar": lambda: shapes.hypar(8, 8, 4.0, 4.0, 0.6),
    "vault": lambda: shapes.barrel_vault(8, 6, 2.0, 0.9, 6.0),
    "dome_cube_sphere": lambda: shapes.cube_sphere(3, 2.0),
    "torus": lambda: shapes.torus(12, 8),
    "l_plate": lambda: shapes.l_plate(3),
    "holed_plate": lambda: shapes.holed_plate(5),
    "ico": lambda: shapes.icosahedron(1.5),
    "disk5": lambda: shapes.ngon_disk(5),
}

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "examples", "05_python_cages", "cages")
    os.makedirs(out, exist_ok=True)
    for name, make in CAGES.items():
        c = make()
        c.name = name
        c.save(os.path.join(out, name + ".json"))
        print(f"{name}: {c.nv} vertices, {c.nf} faces -> {out}/{name}.json")
