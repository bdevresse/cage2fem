######################################################################################
# this shell script performs the full workflow:
#
# 1. reads the blender file for the cage (control polygon) --> "Cage" should be the name of the blender object that describes the control polygon
# 2. validation of the cage by comparing limit to a reference limit surface
# 3. build the fe-mesh --> choose a meshing option below!
# 4. build mdpa from fe-mesh --> standard here is triangular shell elements ("ShellThinElement3D3N")
# 5. create SubModelParts for boundary and loading conditions and node fixations (on control or/and fem model)
#
######################################################################################

########### SETTINGS ###########
# First change the directory of the blender executable to your local blender installation!
alias blender_exec='/Applications/Blender.app/Contents/MacOS/Blender'
# put blender file in "subdiv_fe/blender" --> note: set BLENDER_FILE variable without file format extension

####################################################################
# PROVIDE BLENDER FILE NAME LOCATED IN THE FOLDER subdiv_fe/blender/
# export BLENDER_FILE="t_joint"
export BLENDER_FILE="bici_frame"


# BE CAREFUL WITH THE --h-ratio SETTING SINCE IT COMPUTES A MESH 
# SIZE RELATIVE TO THE MEAN EDGE LENGTH OF THE CONTROL POLYGON
# ! CHANGING THE CONTROL POLYGON ALSO CHANGES THE TARGET FE DISCRETIZATION !

####################################################################


export FEM_MODEL_OUT_FOLDER="out/${BLENDER_FILE}_output"
mkdir $FEM_MODEL_OUT_FOLDER
mkdir "examples/kratos_setup/${BLENDER_FILE}_model"
export PY_SMB_KRATOS_FILE="examples/kratos_setup/${BLENDER_FILE}_model/${BLENDER_FILE}_mdpa_setup.py"

### 1. ### blender file
export OUT_FILE="blender/${BLENDER_FILE}_cage.json"
blender_exec -b "blender/${BLENDER_FILE}.blend" -P blender/export_cage.py -- --object Cage --out $OUT_FILE

### 2. ### validation
blender_exec -b -P blender/limit_reference.py -- $OUT_FILE --level 3 --out blender/bl.json
python scripts/check_against_blender.py $OUT_FILE blender/bl.json
# the output should say "MATCH"
export MDPA_CAGE_FILE_ORIGIN="blender/${BLENDER_FILE}_cage.mdpa"
export MDPA_CAGE_FILE_DEST="examples/kratos_setup/${BLENDER_FILE}_model/${BLENDER_FILE}_cage.mdpa"
echo "Copying the cage model to examples/kratos directory."
cp $MDPA_CAGE_FILE_ORIGIN $MDPA_CAGE_FILE_DEST

### 3. ### build FE mesh
# TODO meshing option should be available in the settings above
# A
# python scripts/build_fe_model.py $OUT_FILE "out/${BLENDER_FILE}_output" --mode uniform --level 3
# B - pymeshlab -- h_ratio is the ratio for mean edge length of cage
python scripts/build_fe_model.py $OUT_FILE "out/${BLENDER_FILE}_output" --mode remesh  --h-ratio 0.5
# B - "by hand"
# python scripts/build_fe_model.py $OUT_FILE "out/${BLENDER_FILE}_output" --mode export-dense
# remeshing
# python scripts/build_fe_model.py $OUT_FILE "out/${BLENDER_FILE}_output" --mode from-mesh --mesh remeshed.obj

echo "\nFor mesh quality check out 'subdiv_fe/${FEM_MODEL_OUT_FOLDER}/report.json'\n"

### 4. ### mdpa for Kratos
echo "Generating mdpa for Kratos."
export MDPA_MODEL_FILE="examples/kratos_setup/${BLENDER_FILE}_model/${BLENDER_FILE}_model.mdpa"
cp ${FEM_MODEL_OUT_FOLDER}/model.mdpa $MDPA_MODEL_FILE

### 5. ### make SubModelParts
# See "kratos_setup/mdpa_submodelparts.py" for hints to create Kratos SubModelParts
echo "Executing python file 'subdiv_fe/${PY_SMB_KRATOS_FILE}'"
python $PY_SMB_KRATOS_FILE
