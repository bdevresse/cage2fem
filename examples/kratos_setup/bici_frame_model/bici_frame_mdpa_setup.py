#!/usr/bin/env python3

from examples.kratos_setup.mdpa_submodelparts import Mdpa

import os

here = os.path.dirname(os.path.realpath(__file__))

### READ FEM MODEL ###
mdpa_bici = Mdpa.read(f"{here}/bici_frame_more_freedom_open_steering_tube_model.mdpa")


mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_REAR_WHEEL", select={"cylinder": {"point": [0.0,-37.219,2.47], "axis": [-1.0,0.0,0.0], "radius": 0.5,"on_surface": False, "axial_range": [-10, 10], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_AXLE_LEFT", select={"cylinder": {"point": [0.0,-21.909,2.2555], "axis": [-1.0,0.0,0.0], "radius": 0.7,"on_surface": False, "axial_range": [-10, 0], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_AXLE_RIGHT", select={"cylinder": {"point": [0.0,-21.909,2.2555], "axis": [-1.0,0.0,0.0], "radius": 0.7,"on_surface": False, "axial_range": [0, 10], "tolerance": 1e-3}})
# mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_AXLE_LEFT", select={"box": {"min": [-2.0,-23.1,1.158], "max": [-1.25,-20.793,3.353], "tolerance": 1e-3}})
# mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_AXLE_RIGHT", select={"box": {"min": [1.25,-23.1,1.158], "max": [2.0,-20.81,3.353], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_STEERING_TUBE_TOP", select={"cylinder": {"point": [0.0,-5.35015,18.6235], "axis": [0.0,-1.2941,4.829], "radius": 0.9,"on_surface": False, "axial_range": [-0.5, 0.5], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_STEERING_TUBE_BOTTOM", select={"cylinder": {"point": [0.0,-4.0561,13.794], "axis": [0.0,-1.2941,4.829], "radius": 0.9,"on_surface": False, "axial_range": [-0.5, 0.5], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_SEATPOST", select={"cylinder": {"point": [0.0,-25.5005,18.365], "axis": [0.0,-0.593,2.18], "radius": 0.9,"on_surface": False, "axial_range": [-1.0, 1.0], "tolerance": 1e-3}})

# mdpa_bici.add_submodelpart("SurfaceLoad3D_Pressure", entities="conditions", properties_id=1, condition="SurfaceLoadCondition3D3N", select={"box": {"min": [None,None,3.4], "max": [None,None,3.8], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("SURFACELOAD_AXLE_LEFT", entities="conditions", properties_id=1, condition="SurfaceLoadCondition3D3N", select={"cylinder": {"point": [0.0,-21.909,2.2555], "axis": [-1.0,0.0,0.0], "radius": 0.7,"on_surface": False, "axial_range": [-10, 0], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("SURFACELOAD_AXLE_RIGHT", entities="conditions", properties_id=1, condition="SurfaceLoadCondition3D3N", select={"cylinder": {"point": [0.0,-21.909,2.2555], "axis": [-1.0,0.0,0.0], "radius": 0.7,"on_surface": False, "axial_range": [0, 10], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("SURFACELOAD_STEERING_TUBE_TOP", entities="conditions", properties_id=1, condition="SurfaceLoadCondition3D3N", select={"cylinder": {"point": [0.0,-5.35015,18.6235], "axis": [0.0,-1.2941,4.829], "radius": 0.9,"on_surface": False, "axial_range": [-0.5, 0.5], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("SURFACELOAD_SEATPOST", entities="conditions", properties_id=1, condition="SurfaceLoadCondition3D3N", select={"cylinder": {"point": [0.0,-25.5005,18.365], "axis": [0.0,-0.593,2.18], "radius": 0.9,"on_surface": False, "axial_range": [-1.0, 1.0], "tolerance": 1e-3}})

mdpa_bici.write(f"{here}/bici_frame_more_freedom_open_steering_tube_model_smp.mdpa")

### READ CAGE MODEL ###
mdpa_bici = Mdpa.read(f"{here}/bici_frame_more_freedom_open_steering_tube_cage.mdpa")

mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_REAR_WHEEL", select={"cylinder": {"point": [0.0,-37.219,2.47], "axis": [-1.0,0.0,0.0], "radius": 0.5,"on_surface": False, "axial_range": [-10, 10], "tolerance": 1e-3}})

mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_AXLE_LEFT", select={"cylinder": {"point": [0.0,-21.909,2.2555], "axis": [-1.0,0.0,0.0], "radius": 0.7,"on_surface": False, "axial_range": [-10, 0], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_AXLE_RIGHT", select={"cylinder": {"point": [0.0,-21.909,2.2555], "axis": [-1.0,0.0,0.0], "radius": 0.7,"on_surface": False, "axial_range": [0, 10], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_STEERING_TUBE_TOP", select={"cylinder": {"point": [0.0,-5.35015,18.6235], "axis": [0.0,-1.2941,4.829], "radius": 1.5,"on_surface": False, "axial_range": [-0.5, 0.5], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_STEERING_TUBE_BOTTOM", select={"cylinder": {"point": [0.0,-4.0561,13.794], "axis": [0.0,-1.2941,4.829], "radius": 1.5,"on_surface": False, "axial_range": [-0.5, 0.5], "tolerance": 1e-3}})
mdpa_bici.add_submodelpart("DISPLACEMENT_FIXED_SEATPOST", select={"cylinder": {"point": [0.0,-25.5005,18.365], "axis": [0.0,-0.593,2.18], "radius": 1.5,"on_surface": False, "axial_range": [-1.0, 1.0], "tolerance": 1e-3}})

mdpa_bici.write(f"{here}/bici_frame_more_freedom_open_steering_tube_cage_smp.mdpa")
