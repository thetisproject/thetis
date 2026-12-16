"""
Analytical wave forcing of the tidal inlet example: maps of the fields passed to the model with the settings of
inlet.py (Hs = 1.0 m, waves from the north) - (a) significant wave height, (b) near-bed
orbital velocity amplitude, (c) magnitude of the radiation stress tensor (options.wave_radiation_stress),
and (d) wave force per element with the direction

Reads inlet.msh and the example's bathymetry_utils.py and wave_fields.py; no model run is needed.

Usage:
    python plot_wave_fields.py [-o wave_fields.png]
"""
import argparse
import os
import sys

import numpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm

parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
parser.add_argument('-o', '--output', default='wave_fields.png')
args = parser.parse_args()
sys.argv = sys.argv[:1]

from thetis import *
from bathymetry_utils import generate_bathymetry
from wave_fields import generate_wave_fields, _wave_parameters_on_mesh

wave_height, wave_period, wave_direction = 1.0, 8.6, 0.0

mesh2d = Mesh(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inlet.msh'))
P1_2d = get_functionspace(mesh2d, 'CG', 1)
bathymetry_2d = generate_bathymetry(mesh2d, P1_2d)
orbital_velocity, radiation_stress = generate_wave_fields(mesh2d, bathymetry_2d, hs=wave_height,
                                                          period=wave_period, direction=wave_direction)
hs = _wave_parameters_on_mesh(mesh2d, bathymetry_2d, hs=wave_height, period=wave_period,
                              direction=wave_direction)['hs']
xy = Function(VectorFunctionSpace(mesh2d, 'CG', 1)).interpolate(SpatialCoordinate(mesh2d)).dat.data_ro
tri = mtri.Triangulation(xy[:, 0]/1e3, xy[:, 1]/1e3, P1_2d.cell_node_map().values)
s = radiation_stress.dat.data_ro
P0v_2d = VectorFunctionSpace(mesh2d, 'DG', 0)
rho0 = float(physical_constants['rho0'])
h_c = Function(get_functionspace(mesh2d, 'DG', 0)).interpolate(bathymetry_2d).dat.data_ro
force = -Function(P0v_2d).interpolate(div(radiation_stress)).dat.data_ro/(rho0*h_c[:, None])
force_mag = numpy.hypot(force[:, 0], force[:, 1])
fields = [
    (hs, r'significant wave height $H_s$ (m)', 'Significant wave height'),
    (orbital_velocity.dat.data_ro, r'near-bed orbital velocity $u_w$ (m s$^{-1}$)', 'Near-bed orbital velocity'),
    (numpy.sqrt(numpy.sum(s**2, axis=(1, 2))),
     r'$|\mathbf{S}| = (S_{xx}^2 + 2 S_{xy}^2 + S_{yy}^2)^{1/2}$ (N m$^{-1}$)', 'Radiation stress magnitude'),
]

plt.rcParams.update({'font.size': 10, 'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10})
fig, axs = plt.subplots(2, 2, figsize=(10.0, 9.0), constrained_layout=True)
norm = LogNorm(vmin=max(numpy.percentile(force_mag[force_mag > 0], 5), force_mag.max()*1e-4), vmax=force_mag.max())
for ax, letter, title in zip(axs.ravel(), 'abcd', [f[2] for f in fields] + ['Wave force']):
    if letter == 'd':
        pc = ax.tripcolor(tri, facecolors=numpy.maximum(force_mag, 0.5*norm.vmin), norm=norm, cmap='viridis',
                          rasterized=True)
        fig.colorbar(pc, ax=ax, shrink=0.85, extend='both',
                     label=r'wave force $|\nabla\cdot\mathbf{S}|/(\rho_0 h)$ (m s$^{-2}$)')
        gx, gy = numpy.meshgrid(numpy.linspace(tri.x.min(), tri.x.max(), 15)[1:-1],
                                numpy.linspace(tri.y.min(), tri.y.max(), 15)[1:-1])
        el = tri.get_trifinder()(gx, gy)
        ok = el >= 0
        ok[ok] = force_mag[el[ok]] >= norm.vmin
        el = el[ok]
        ax.quiver(gx[ok], gy[ok], force[el, 0]/force_mag[el], force[el, 1]/force_mag[el], color='w', edgecolor='k',
                  linewidth=0.4, scale=21, width=0.006, headwidth=3.5, headlength=4, pivot='middle')
    else:
        values, label = fields['abc'.index(letter)][:2]
        pc = ax.tripcolor(tri, values, shading='gouraud', cmap='viridis', vmin=0, rasterized=True)
        fig.colorbar(pc, ax=ax, shrink=0.85, label=label)
    ax.set_aspect('equal')
    ax.set_xlim(tri.x.min(), tri.x.max())
    ax.set_ylim(tri.y.min(), tri.y.max())
    ax.set_facecolor('0.55')
    ax.set_xlabel('x (km)')
    ax.set_ylabel('y (km)')
    ax.set_title(title, fontsize=11)
    ax.text(0.0, 1.01, f'({letter})', transform=ax.transAxes, ha='left', va='bottom', fontsize=12)
fig.savefig(args.output, dpi=200)
print(os.path.abspath(args.output))
