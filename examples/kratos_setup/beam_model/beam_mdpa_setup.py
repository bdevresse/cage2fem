#!/usr/bin/env python3

from mdpa_submodelparts import Mdpa

mdpa_beam = Mdpa.read("beam_model.mdpa")
import pdb
pdb.set_trace()
mdpa_beam.add_submodelpart("DISPLACEMENT_Fixed", select={"box": {"min": [None,-6.0,None], "max": [None,-5.1,None], "tolerance": 1e-3}})
mdpa_beam.add_submodelpart("SurfaceLoad3D_Pressure", entities="conditions", properties_id=1, condition="SurfaceLoadCondition3D3N", select={"box": {"min": [None,-5.0,None], "max": [None,6.0,None], "tolerance": 1e-3}})
mdpa_beam.write("beam_model_smp.mdpa")