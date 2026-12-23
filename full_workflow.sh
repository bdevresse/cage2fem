#!/usr/bin/env bash
######################################################################################
# The workflow step by step, for a shell model. mesh_from_blender.py does all of this in
# one command (and also solids and named FIX_/LOAD_/BOUND_ objects); use this script to
# see or change the single steps, e.g. another mesher.
#
#   1. export the cage (control polygon) from the Blender file -> cage.json, cage.mdpa
#   2. compare the limit surface with Blender's (should print MATCH)
#   3. build the FE mesh on the limit surface -> model.mdpa, P.npz, report.json
#   4. add the SubModelParts by coordinates (JSON configs) to both mdpa files
#
# Run from the repository folder:   bash full_workflow.sh
# Make your own copy first if you change it:   cp full_workflow.sh my_workflow.sh
######################################################################################
set -euo pipefail

########### SETTINGS ###########
# Blender executable (or set the environment variable BLENDER)
BLENDER="${BLENDER:-blender}"
# Blender file in blender/, without .blend; its control polygon object must be called "Cage"
BLENDER_FILE="t_joint"
# SubModelPart configs for the FE mesh and the control polygon (format: scripts/mdpa_submodelparts.py)
CONFIG_FEM="examples/03_t_joint_config/submodelparts_fem.json"
CONFIG_CAGE="examples/03_t_joint_config/submodelparts_cage.json"
# output folder (or set the environment variable OUT)
OUT="${OUT:-models/${BLENDER_FILE}_workflow}"
################################

mkdir -p "$OUT"
CAGE_JSON="$OUT/cage.json"

echo "== 1. Exporting the cage from blender/${BLENDER_FILE}.blend"
"$BLENDER" -b "blender/${BLENDER_FILE}.blend" -P blender/export_cage.py -- --object Cage --out "$CAGE_JSON"

echo "== 2. Comparing the limit surface with Blender's"
"$BLENDER" -b -P blender/limit_reference.py -- "$CAGE_JSON" --level 3 --out "$OUT/blender_limit.json"
python scripts/check_against_blender.py "$CAGE_JSON" "$OUT/blender_limit.json"

echo "== 3. Building the FE mesh"
# choose one of the meshing modes (see README.md, "The workflow step by step"):
# A - uniform refinement of the cage, no remesher
# python scripts/build_fe_model.py "$CAGE_JSON" "$OUT/fe" --mode uniform --level 3
# B - remeshing with pymeshlab; --h-ratio is the FE edge length relative to the mean cage edge,
#     so changing the cage also changes the FE mesh size. The mesh must be fine enough for the
#     selections of the configs, e.g. a load band must be wider than an element
python scripts/build_fe_model.py "$CAGE_JSON" "$OUT/fe" --mode remesh --h-ratio 0.1
# B by hand - write the dense limit surface, remesh it yourself, then read it back
# python scripts/build_fe_model.py "$CAGE_JSON" "$OUT/fe" --mode export-dense
# python scripts/build_fe_model.py "$CAGE_JSON" "$OUT/fe" --mode from-mesh --mesh remeshed.obj
echo "Mesh quality: $OUT/fe/report.json"

echo "== 4. Adding the SubModelParts"
python scripts/mdpa_submodelparts.py "$OUT/fe/model.mdpa" -c "$CONFIG_FEM" -o "$OUT/${BLENDER_FILE}_shell.mdpa"
python scripts/mdpa_submodelparts.py "$OUT/cage.mdpa" -c "$CONFIG_CAGE" -o "$OUT/${BLENDER_FILE}_cage.mdpa"

echo "Files:"
echo "  $OUT/${BLENDER_FILE}_shell.mdpa"
echo "  $OUT/${BLENDER_FILE}_cage.mdpa"
