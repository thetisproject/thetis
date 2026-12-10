"""
bathymetry_utils.py
=======================
Replicates the bathymetry for the tidal inlet (10.1016/j.cageo.2008.02.012)
and interpolates onto the Firedrake mesh

Domain geometry: 15x14 km

Depth profile:
   y = [0,      y_shelf]   ->  h = h_shelf  (flat)
   y = [y_shelf, y_ocean]  ->  h = linear   (slope)
   y > y_ocean             ->  h = h_ocean  (max depth)

Usage:
    pass Mesh and a FunctionSpace to generate_bathymetry()
"""
import numpy as np


def _depth_profile(y_coords, h_shelf=4.0, h_ocean=15.0, y_shelf=6800.0, y_ocean=14000.0):
    """
    Return water depth [m] at each point in y_coords using the piecewise
    linear profile of the tidal inlet domain

    :arg y_coords: cross-shore coordinates [m]
    :kwarg h_shelf: depth of the lagoon and inner shelf [m]
    :kwarg h_ocean: depth at the open boundary [m]
    :kwarg y_shelf: y where the slope begins [m]
    :kwarg y_ocean: y of the open boundary [m]
    """
    y = np.asarray(y_coords, dtype=float)
    depth = h_shelf + (h_ocean - h_shelf)*(y - y_shelf)/(y_ocean - y_shelf)
    return np.clip(depth, h_shelf, h_ocean)


def generate_bathymetry(mesh2d, P1_2d, name='Bathymetry', **kwargs):
    """
    Tidal inlet bathymetry as a P1 :class:`Function`

    :arg mesh2d: the mesh
    :arg P1_2d: CG1 function space on mesh2d
    :kwarg name: name of the Function
    :kwarg kwargs: parameters of the depth profile, see :func:`_depth_profile`
    """
    from firedrake import Function, SpatialCoordinate, VectorFunctionSpace

    xy = Function(VectorFunctionSpace(mesh2d, 'CG', 1)).interpolate(SpatialCoordinate(mesh2d))
    bathymetry_2d = Function(P1_2d, name=name)
    bathymetry_2d.dat.data[:] = _depth_profile(xy.dat.data_ro[:, 1], **kwargs)
    return bathymetry_2d
