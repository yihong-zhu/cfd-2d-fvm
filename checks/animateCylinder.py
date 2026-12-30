"""
Animation of the vortex street behind a circular cylinder (cases/cylinder.cpp, D = 1, Re = 150, Mach 0.2, O-grid of
cylinderMesh.py): vorticity omega D / U over one shedding period (snapshots every 0.25 time units, St ~ 0.18).
Vorticity is computed per triangle from the linear interpolant of (u, v) and averaged to the nodes weighted by
triangle area, so it is a post-processing quantity, not something the solver uses.

Both outputs show the first shedding period of the recording: 109 snapshots = 27.25 time units against a measured
period of 27.26 (cl zero crossings), so the last frame flows into the first and the clip loops without a jump.
Output: cylinder.mp4 (cylinder_gpu.mp4 for the GPU run), 109 frames at 30 fps (3.6 s), for a looping video on a website;
and cylinder.gif for the README (every second frame: 55 frames at 10 fps), rendered straight to
PNG at 1505 x 602 px (~2x the display width of a README column, for high-DPI screens), 256-colour palette. Made from PNGs rather
than from the mp4, whose yuv420p format stores colour at half resolution and blurs the red/blue colour map.

Run from checks/ (python animateCylinder.py [cpu|gpu], default cpu) after cases/cylinder has written
../output/cylinder/cylinder_mesh.bin and ../output/cylinder/<cpu|gpu>/cylinder_NNNN.sol,
with ffmpeg on the path: ml system ffmpeg/5.0 (ffmpeg/7.1 on Sherlock has no H.264 encoder). Run inside a Slurm job:
the GIF frames go to the job's local scratch, $L_SCRATCH_JOB.
"""
import glob
import os
import subprocess

import numpy as np
import matplotlib.tri as mtri
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation, FFMpegWriter
from mpl_toolkits.axes_grid1 import make_axes_locatable

from helper import read_mesh, read_solution, run_dir, figure_name
from plotStyle import _set_publication_style
_set_publication_style()

uinf = 0.2
window = (-2.0, 20.0, -4.0, 4.0)       # x0, x1, y0, y1 in D
omega_max = 3.0                        # colour limit of omega D / U (the wall layer goes beyond it)
n_period = 109                         # snapshots in one shedding period: T = 27.26 / 0.25 per snapshot = 109.04

xy, tri = read_mesh('../output/cylinder/cylinder_mesh.bin')
files = sorted(glob.glob(run_dir('cylinder') + 'cylinder_[0-9][0-9][0-9][0-9].sol'))

# per-triangle gradient operator of the linear interpolant: grad f = (f1 - f0) * g1 + (f2 - f0) * g2
p0, p1, p2 = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
e1, e2 = p1 - p0, p2 - p0
det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
g1 = np.column_stack([e2[:, 1], -e2[:, 0]]) / det[:, None]
g2 = np.column_stack([-e1[:, 1], e1[:, 0]]) / det[:, None]
area = 0.5 * np.abs(det)
node_area = np.bincount(tri.ravel(), weights=np.repeat(area, 3), minlength=len(xy))


def vorticity(V):
    """
    Nodal vorticity omega = dv/dx - du/dy, from the per-triangle gradients averaged to the nodes by area.

    Inputs:
        V (np.ndarray): (nNode, 4) primitive variables (rho, u, v, p).

    Outputs:
        np.ndarray: (nNode,) vorticity.
    """
    u, v = V[:, 1], V[:, 2]
    dv = (v[tri[:, 1]] - v[tri[:, 0]])[:, None] * g1 + (v[tri[:, 2]] - v[tri[:, 0]])[:, None] * g2
    du = (u[tri[:, 1]] - u[tri[:, 0]])[:, None] * g1 + (u[tri[:, 2]] - u[tri[:, 0]])[:, None] * g2
    omega_tri = dv[:, 0] - du[:, 1]
    return np.bincount(tri.ravel(), weights=np.repeat(omega_tri * area, 3), minlength=len(xy)) / node_area


# only draw the triangles near the window (the O-grid reaches r = 40)
centroid = (p0 + p1 + p2) / 3
inside = ((centroid[:, 0] > window[0] - 1) & (centroid[:, 0] < window[1] + 1) &
          (centroid[:, 1] > window[2] - 1) & (centroid[:, 1] < window[3] + 1))
triangulation = mtri.Triangulation(xy[:, 0], xy[:, 1], tri[inside])

fig, ax = plt.subplots(figsize=(7.0, 2.8))
# explicit margins: animation writers ignore savefig.bbox = 'tight'
fig.subplots_adjust(left=0.08, right=0.90, bottom=0.17, top=0.88)
t, V = read_solution(files[0])
image = ax.tripcolor(triangulation, vorticity(V) / uinf, shading='gouraud', cmap='bwr',
                     vmin=-omega_max, vmax=omega_max)
ax.add_patch(Circle((0.0, 0.0), 0.5, facecolor='0.6', edgecolor='k', linewidth=0.5, zorder=3))
colorbar = fig.colorbar(image, cax=make_axes_locatable(ax).append_axes('right', size='1.5%', pad=0.08))
colorbar.set_ticks([-omega_max, 0, omega_max])
colorbar.set_label(r'$\omega D / U$')
ax.set_xlim(window[0], window[1])
ax.set_ylim(window[2], window[3])
ax.set_aspect('equal')
ax.set_xlabel(r'$x / D$')
ax.set_ylabel(r'$y / D$')
title = ax.set_title('')


def update(i):
    """
    Draw snapshot i.

    Inputs:
        i (int): snapshot index into files.

    Outputs:
        list: the updated artists.
    """
    t, V = read_solution(files[i])
    image.set_array(vorticity(V) / uinf)
    title.set_text(rf'Cylinder, $Re = 150$, $M = 0.2$, $tU/D = {t * uinf:.1f}$')
    return [image, title]


fps = 30
animation = FuncAnimation(fig, update, frames=n_period, blit=False)
# yuv420p is the pixel format browsers expect and needs even pixel dimensions (7.0 x 2.8 in at dpi 300 = 2100 x 840)
writer = FFMpegWriter(fps=fps, codec='libx264',
                      extra_args=['-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart'])
animation.save(figure_name('cylinder.mp4'), writer=writer, dpi=300)

# README GIF: the same period, every second frame (all 109 would be ~17 MB),
# drawn straight to PNG. savefig.bbox = 'standard' keeps every frame the same size (the style's 'tight' crops each
# frame to its contents, and bbox_inches=None falls back to it).
plt.rcParams['savefig.bbox'] = 'standard'
frame_dir = os.environ['L_SCRATCH_JOB'] + '/cylinder_gif_frames'
os.makedirs(frame_dir, exist_ok=True)
for k, i in enumerate(range(0, n_period, 2)):
    update(i)
    fig.savefig(f'{frame_dir}/frame_{k:04d}.png', dpi=215)
# palettegen + paletteuse: one 256-colour palette for the whole clip, fitted to the frames' actual colours
gif_filter = "split[a][b];[a]palettegen=max_colors=256[p];[b][p]paletteuse=dither=bayer:bayer_scale=5"
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', '10', '-i', f'{frame_dir}/frame_%04d.png',
                '-vf', gif_filter, '-loop', '0', 'cylinder.gif'], check=True)
