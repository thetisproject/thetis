"""
Tidal inlet: (a) bed change at the end of the run and (b) phase-integrated suspended sediment concentration 
- the difference of the normalised (z-score) flood and ebb mean concentrations, with
the ratio F_net/F_gross of the sediment flux through the inlet - postive meaning lagoon accumulates sediments.

Reads the outputs of inlet.py (bathymetry2d, Elevation2d, Velocity2d, Sediment2d), serial or parallel.

Usage:
    python plot_inlet.py [outputs] [--export-time 600] [-o inlet_bed_change_ssc.png]
"""
import argparse
import os
import xml.etree.ElementTree as ET

import numpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.collections import LineCollection
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader, vtkXMLPUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy

parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
parser.add_argument('outputs', nargs='?', default='outputs', help='output directory of inlet.py')
parser.add_argument('--export-time', type=float, default=600., help='export interval of the run (s)')
parser.add_argument('-o', '--output', default='inlet_bed_change_ssc.png')
args = parser.parse_args()

plt.rcParams.update({'font.size': 10, 'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
                     'legend.fontsize': 9.5, 'savefig.dpi': 200})


def read_vtu(path):
    reader = vtkXMLPUnstructuredGridReader() if path.endswith('.pvtu') else vtkXMLUnstructuredGridReader()
    reader.SetFileName(path)
    reader.Update()
    grid = reader.GetOutput()
    xy = vtk_to_numpy(grid.GetPoints().GetData())[:, :2]
    cells = vtk_to_numpy(grid.GetCells().GetConnectivityArray()).reshape(-1, 3)
    return xy, cells, vtk_to_numpy(grid.GetPointData().GetArray(0))


def exports(field):
    pvd = os.path.join(args.outputs, field, field + '.pvd')
    return [os.path.join(args.outputs, field, d.get('file')) for d in ET.parse(pvd).getroot().iter('DataSet')]


def nodal(path, component=None):
    xy, _, a = read_vtu(path)
    if component is not None:
        a = a[:, component]
    _, i = tree.query(xy)
    return numpy.bincount(i, a, n_vertices)/numpy.bincount(i, minlength=n_vertices)


xy, cells, _ = read_vtu(exports('bathymetry2d')[0])
vertices, inverse = numpy.unique(numpy.round(xy, 3), axis=0, return_inverse=True)
triangles = numpy.unique(numpy.sort(inverse.ravel()[cells], axis=1), axis=0)
n_vertices = len(vertices)
tree = cKDTree(vertices)
triang = mtri.Triangulation(vertices[:, 0], vertices[:, 1], triangles)

files = {f: exports(f) for f in ('bathymetry2d', 'Elevation2d', 'Velocity2d', 'Sediment2d')}
n_exports = len(files['Sediment2d'])
t_end = (n_exports - 1)*args.export_time/3600.
bath = [nodal(f) for f in files['bathymetry2d']]
dz = bath[0] - bath[-1]

elev = [nodal(f) for f in files['Elevation2d']]
deta = numpy.gradient(uniform_filter1d(numpy.array([e.mean() for e in elev]), size=3, mode='nearest'))
xs = numpy.linspace(6500., 8500., 250)
section = (xs, numpy.full_like(xs, 6600.))
c_flood, c_ebb, flux = numpy.zeros(n_vertices), numpy.zeros(n_vertices), []
for k in range(n_exports):
    if deta[k] == 0:
        continue
    c = nodal(files['Sediment2d'][k])
    if deta[k] > 0:
        c_flood += c/numpy.sum(deta > 0)
    else:
        c_ebb += c/numpy.sum(deta < 0)
    v = nodal(files['Velocity2d'][k], component=1)
    q = -c*v*numpy.maximum(bath[k] + elev[k], 1e-6)
    q_section = numpy.ma.filled(mtri.LinearTriInterpolator(triang, q)(*section).astype(float), numpy.nan)
    missing = numpy.isnan(q_section)
    q_section[missing] = q[tree.query(numpy.column_stack(section)[missing])[1]]
    flux.append(numpy.trapezoid(q_section, xs))
flux = numpy.array(flux)
net_gross = flux.sum()/numpy.abs(flux).sum()
phi = (c_flood - c_flood.mean())/c_flood.std() - (c_ebb - c_ebb.mean())/c_ebb.std()

edges = numpy.sort(numpy.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
edges, count = numpy.unique(edges, axis=0, return_counts=True)
boundary = edges[count == 1]


def white_mid_cmap(n):
    colors = plt.get_cmap('RdBu_r')(numpy.linspace(0., 1., n))
    colors[n//2] = [1., 1., 1., 1.]
    return ListedColormap(colors)


def textbox(ax, s, y=0.97, va='top', linespacing=1.3):
    ax.text(0.03, y, s, transform=ax.transAxes, ha='left', va=va, fontsize=10, zorder=20, linespacing=linespacing,
            bbox=dict(facecolor='white', edgecolor='0.6', alpha=0.88, boxstyle='round,pad=0.3'))


def class_map(ax, values, lim, n, label, ticks):
    levels = numpy.linspace(-lim, lim, n + 1)
    im = ax.tricontourf(triang, numpy.clip(values, -lim*0.999, lim*0.999), levels=levels, cmap=white_mid_cmap(n),
                        norm=BoundaryNorm(levels, n))
    ax.add_collection(LineCollection(numpy.stack([vertices[boundary[:, 0]], vertices[boundary[:, 1]]], 1),
                                     colors='0.1', linewidths=0.8, zorder=11))
    ax.set_xlim(3500, 11500)
    ax.set_ylim(2600, 10800)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator([4000, 6000, 8000, 10000]))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f'{v/1000:.0f}'))
    ax.grid(True, ls='-', alpha=0.35)
    ax.set_aspect('equal')
    ax.set_xlabel('x (km)')
    cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.86, ticks=ticks)
    cb.set_label(label)
    return cb


fig, axs = plt.subplots(1, 2, figsize=(12.4, 5.9), constrained_layout=True)
lim = float(numpy.ceil(numpy.percentile(numpy.abs(dz), 99.0)*5)/5)
cb = class_map(axs[0], numpy.where(numpy.abs(dz) < 0.01, 0., dz), lim, 27,
               r'bed change $\Delta\zeta$ (m), + deposition', numpy.linspace(-lim, lim, 5))
cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'))
textbox(axs[0], f't = {t_end:.0f} h, waves ON')
class_map(axs[1], phi, 8., 21, r'phase-integrated SSC $C_s^{\phi}$ ($\sigma_C$)', numpy.arange(-8, 9, 2))
textbox(axs[1], r'$F_{net}/F_{gross}$' + f' = {net_gross:+.2f}')
textbox(axs[1], r'$C_s^{\phi} = \mathcal{N}(\overline{C}_{flood}) - \mathcal{N}(\overline{C}_{ebb})$' '\n'
        r'$\mathcal{N}(C) = (C - \langle C \rangle)\,/\,\sigma_C$' '\n'
        r'$F = -\int_{x_1}^{x_2} C\,v\,(h + \eta)\,dx$' '\n'
        r'$F_{net}/F_{gross} = \sum F\,/\sum |F|$', y=0.03, va='bottom', linespacing=1.8)
axs[0].set_ylabel('y (km)')
axs[0].set_title('Bed change', fontsize=12)
axs[1].set_title('Phase-integrated suspended sediment concentration', fontsize=12)
for ax, letter in zip(axs, 'ab'):
    ax.text(-0.02, 1.015, f'({letter})', transform=ax.transAxes, ha='right', va='bottom', fontsize=12)
fig.savefig(args.output)
print(os.path.abspath(args.output))
