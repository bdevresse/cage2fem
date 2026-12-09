#!/usr/bin/env python3

from examples.kratos_setup.mdpa_submodelparts import Mdpa

import os

here = os.path.dirname(os.path.realpath(__file__))

### READ FEM MODEL ###
mdpa_t_joint = Mdpa.read(f"{here}/t_joint_model.mdpa")

mdpa_t_joint.add_submodelpart("DISPLACEMENT_Fixed_Left", select={"box": {"min": [-4.1,None,None], "max": [-3.6,None,None], "tolerance": 1e-3}})
mdpa_t_joint.add_submodelpart("DISPLACEMENT_Fixed_Right", select={"box": {"min": [3.6,None,None], "max": [4.1,None,None], "tolerance": 1e-3}})
mdpa_t_joint.add_submodelpart("SurfaceLoad3D_Pressure", entities="conditions", properties_id=1, condition="SurfaceLoadCondition3D3N", select={"box": {"min": [None,None,3.4], "max": [None,None,3.8], "tolerance": 1e-3}})

mdpa_t_joint.write(f"{here}/t_joint_fem_smp.mdpa")

### READ CAGE MODEL ###
mdpa_t_joint = Mdpa.read(f"{here}/t_joint_cage.mdpa")

mdpa_t_joint.add_submodelpart("DISPLACEMENT_Fixed_Left", select={"box": {"min": [-4.1,None,None], "max": [-3.6,None,None], "tolerance": 1e-3}})
mdpa_t_joint.add_submodelpart("DISPLACEMENT_Fixed_Right", select={"box": {"min": [3.6,None,None], "max": [4.1,None,None], "tolerance": 1e-3}})
mdpa_t_joint.add_submodelpart("SurfaceLoad3D_Pressure", select={"box": {"min": [None,None,3.4], "max": [None,None,4.1], "tolerance": 1e-3}})

mdpa_t_joint.write(f"{here}/t_joint_cage_smp.mdpa")
