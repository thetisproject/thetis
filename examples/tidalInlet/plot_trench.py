"""
Migrating trench: bed profile after 15 h with the van Rijn (2007) and the Meyer-Peter & Mueller (1948) bedload
formulae, against the flume data of the trench example (examples/sediment_trench_2d, Clare et al., 2021,
https://doi.org/10.1016/j.cageo.2020.104658).

Note: requires pre-run of the trench example in two configurations

Reads the outputs of two runs of examples/sediment_trench_2d/trench_example.py (bathymetry2d), one with
options.sediment_model_options.bedload_formula = 'van-rijn-2007' and one with the default formula, and the
experimental profile examples/sediment_trench_2d/experimental_data.csv.

Usage:
    python plot_trench.py <outputs_vanrijn> <outputs_mpm> [-o trench_bed_profile.png]
"""
import argparse
import os
import xml.etree.ElementTree as ET

import numpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader, vtkXMLPUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy

here = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
parser.add_argument('vanrijn', help='output directory of the van Rijn (2007) run')
parser.add_argument('mpm', help='output directory of the Meyer-Peter & Mueller (1948) run')
parser.add_argument('--data', default=os.path.join(here, '..', 'sediment_trench_2d', 'experimental_data.csv'))
parser.add_argument('-o', '--output', default='trench_bed_profile.png')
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


def exports(outputdir, field):
    pvd = os.path.join(outputdir, field, field + '.pvd')
    return [os.path.join(outputdir, field, d.get('file')) for d in ET.parse(pvd).getroot().iter('DataSet')]


def bed_level(path, x, y):
    xy, cells, bath = read_vtu(path)
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], cells)
    return -mtri.LinearTriInterpolator(tri, bath)(x, numpy.full_like(x, y)).data


data = numpy.genfromtxt(args.data, delimiter=',')
runs = [('van Rijn (2007)', args.vanrijn, '#0072B2'), ('Meyer-Peter & Müller (1948)', args.mpm, '#E69F00')]
files = exports(args.vanrijn, 'bathymetry2d')
x_nodes = numpy.unique(read_vtu(files[0])[0][:, 0])
x_profile = numpy.linspace(0, 15.8, 80)

fig, ax = plt.subplots(1, 1, figsize=(7.6, 4.4), constrained_layout=True)
ax.plot(x_nodes, bed_level(files[0], x_nodes, 0.55), color='#999999', lw=1.2, ls='--', label='initial bed')
ax.scatter(data[:, 0], data[:, 1], c='#000000', s=18, zorder=4, label='experiment, 15 h')
for label, outputdir, color in runs:
    final = exports(outputdir, 'bathymetry2d')[-1]
    error = bed_level(final, data[:, 0], 0.55) - data[:, 1]
    rmse, bias = 1e3*numpy.sqrt(numpy.mean(error**2)), 1e3*numpy.mean(error)
    ax.plot(x_profile, bed_level(final, x_profile, 0.55), color=color, lw=1.8,
            label=f'{label}: RMSE {rmse:.2f} mm, bias {bias:+.2f} mm')
ax.set_xlabel('x (m)')
ax.set_ylabel('bed level (m)')
ax.legend(loc='lower left', framealpha=0.9)
ax.grid(alpha=0.3)
ax.set_xlim(0, 15.8)
ax.set_ylim(-0.22, 0.03)
fig.savefig(args.output)
print(os.path.abspath(args.output))
