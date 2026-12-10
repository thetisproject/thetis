"""
Tidal inlet with waves
======================

Morphodynamics of the idealised tidal inlet of Warner et al. (2008), https://doi.org/10.1016/j.cageo.2008.02.012:
a 15 km x 14 km basin with a barrier cut by a 2 km wide inlet, forced by a semi-diurnal tide at the open (north)
boundary and by stationary waves from the north computed with linear wave theory (``wave_fields.py``):

Usage:
    mpirun -n <num_procs> python inlet.py

    If the mesh file is not present, run (requires gmsh):
        python generate_mesh.py
        -> export in 4.1 .msh format to handle physical groups (default save format)
    If wave frocing is not present, or a different wave forcing is desired,
        the WW3 model can be set-up and run using v6.07.1 version:
            [https://github.com/NOAA-EMC/WW3/releases/tag/6.07.1]
        see README.md for details on how to set up and run the wave model.



author: Seimur Shirinov
date: June 2025
"""

from thetis import *
import gc
import os
from bathymetry_utils import generate_bathymetry
from wave_fields import generate_wave_fields, TidalWaveFields

# Mesh & Bathymetry
# ---------------------
mesh2d = Mesh('./inlet.msh')
P1_2d = get_functionspace(mesh2d, 'CG', 1)
bathymetry_2d = generate_bathymetry(mesh2d, P1_2d)


# WAVES
# ---------------------
# waves at the open boundary: significant height [m], period [s], direction they come from [deg from north]
wave_height, wave_period, wave_direction = 1.0, 8.6, 0.0
# False: computed once from the still-water depth (default); True: they follow the tide and the bed (TidalWaveFields)
tide_aware_waves = False


# TIMING
# ---------------------
timestep = 20.
t_end = 50*3600.
t_export = 600.
if os.getenv('THETIS_REGRESSION_TEST') is not None:
    t_end = t_export = 5*timestep


# SOLVER OPTONS
# ---------------------
solver_obj = solver2d.FlowSolver2d(mesh2d, bathymetry_2d)
options = solver_obj.options
options.output_directory = 'outputs'
options.simulation_export_time = t_export
options.simulation_end_time = t_end
options.timestep = timestep
options.swe_timestepper_type = 'CrankNicolson'  # stable
# options.swe_timestepper_type = 'BackwardEuler' # 'ForwardEuler' # -> unstable # BackwardEuler - stable
# options.swe_timestepper_type = 'SSPRK33'
# options.swe_timestepper_type = 'DIRK22'
options.element_family = 'dg-dg'  # the stable element family for this test case
# options.element_family = 'rt-dg' # worked too
options.check_volume_conservation_2d = True
options.fields_to_export = ['uv_2d', 'elev_2d', 'bathymetry_2d', 'sediment_2d']
options.horizontal_viscosity = Constant(0.003)

# Chose (uncomment) only one of the following friction formulations:
# ---------------------------------------------
# # Manning drag coeff:
# manning_2d = Function(P1_2d, name="Manning coefficient")
# manning_2d.assign(5.0e-03)
# options.manning_drag_coefficient = manning_2d

# # Linear drag coeff:
# options.linear_drag_coefficient = Constant(0.003)
# options.nikuradse_bed_roughness = Constant(ksp)

# Quadratic drag coefficient:
quadratic_drag = Function(P1_2d, name="Quadratic drag coefficient")
quadratic_drag.assign(3.5e-03)
options.quadratic_drag_coefficient = quadratic_drag


# SEDIMENT OPTIONS
# ---------------------
sed = options.sediment_model_options
sed.wave_period = Constant(wave_period)
sed.bedload_formula = 'van-rijn-2007'
sed.solve_suspended_sediment = True
sed.use_bedload = True
sed.solve_exner = True
sed.use_angle_correction = False
sed.use_slope_mag_correction = False
sed.use_secondary_current = False
sed.use_advective_velocity_correction = True
sed.average_sediment_size = Constant(1e-4)
sed.bed_reference_height = Constant(0.03)
sed.morphological_viscosity = Constant(1e-6)
sed.morphological_acceleration_factor = Constant(1)
sed.horizontal_diffusivity = Constant(0.003)


# TIDES
# ---------------------
# elevation A sin(2 pi (t + phase)/period) at the open boundary
tidal_amplitude, tidal_period, tidal_phase = 1.03, 43200., 10800.
tidal_elev = Function(get_functionspace(mesh2d, 'R', 0), name='tidal_elev')

if tide_aware_waves:
    solver_obj.create_fields()
    waves = TidalWaveFields(mesh2d, bathymetry_2d, elevation=solver_obj.fields.elev_2d, boundary_elevation=tidal_elev,
                            hs=wave_height, period=wave_period, direction=wave_direction)
    orbital_velocity, radiation_stress = waves.orbital_velocity, waves.radiation_stress
else:
    orbital_velocity, radiation_stress = generate_wave_fields(
        mesh2d, bathymetry_2d, hs=wave_height, period=wave_period, direction=wave_direction)
options.wave_radiation_stress = radiation_stress
sed.wave_orbital_velocity = orbital_velocity
open_boundary, coastline = 2, 3
solver_obj.bnd_functions['shallow_water'] = {
    open_boundary: {'flux': Constant(0.0), 'elev': tidal_elev},
    coastline: {'un': Constant(0.0)},
}
n_calls = [0]


def update_forcings(t):
    # free the PETSc objects of the sediment model's per-step projections!?
    n_calls[0] += 1
    if n_calls[0] % 30 == 0:
        gc.collect()
        PETSc.garbage_cleanup(mesh2d.comm)
    tidal_elev.assign(tidal_amplitude*numpy.sin(2*numpy.pi*(t + tidal_phase)/tidal_period))
    if tide_aware_waves:
        waves.update()


update_forcings(0.0)
# start from rest at a uniform level equal to the tidal amplitude (with a small velocity)
elev_init = Function(P1_2d).assign(tidal_amplitude)
solver_obj.assign_initial_conditions(elev=elev_init, uv=Constant((1e-5, 0.0)))
if tide_aware_waves:
    waves.update()
solver_obj.iterate(update_forcings=update_forcings)
