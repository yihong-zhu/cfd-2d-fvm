"""
Force history of the cylinder vortex shedding case (cases/cylinder.cpp, D = 1, Re = 150, Mach 0.2): lift and drag
coefficients vs time tU/D, from the impulsive start with a small wake perturbation through the onset of shedding
to the saturated limit cycle. Both coefficients are the PRESSURE part only (the solver output integrates wall pressure,
no skin friction): the lift is almost all pressure, the total drag at Re 150 is ~1.3 (pressure ~1.0).
The Strouhal number is measured from the upward zero crossings of cl in the recording phase (last 3 periods);
reference St = -3.3265/Re + 0.1816 + 1.6e-4 Re = 0.1834 (Williamson 1988 fit for parallel laminar shedding, Re 49-178);
Roshko's (1954) St = 0.212 (1 - 21.2/Re) gives 0.182.

Figure plotCylinderForces.pdf (plotCylinderForces_gpu.pdf for the GPU run).

Data: ../output/cylinder/<cpu|gpu>/cylinder_forces.txt (t cl cd every 0.25 time units), written by cases/cylinder.
Usage, from checks/: python plotCylinderForces.py [cpu|gpu]   (default cpu)
"""
import numpy as np
from matplotlib import pyplot as plt

from helper import run_dir, figure_name
from plotStyle import _OKABE_ITO, _set_publication_style
_set_publication_style()

uinf = 0.2
D = 1.0
t_warmup = 10.0 * D / (0.18 * uinf)      # recording starts here, as in cases/cylinder.cpp

t, cl, cd = np.loadtxt(run_dir('cylinder') + 'cylinder_forces.txt').T
tau = t * uinf / D

# Strouhal number from the upward zero crossings of cl in the recording phase, linearly interpolated
rec = t > t_warmup
k = np.nonzero(rec[:-1] & (cl[:-1] < 0) & (cl[1:] >= 0))[0]
t_cross = t[k] - cl[k] * (t[k + 1] - t[k]) / (cl[k + 1] - cl[k])
St = D / (uinf * np.mean(np.diff(t_cross)))
cl_amp = 0.5 * (cl[rec].max() - cl[rec].min())
cd_mean = cd[rec].mean()
print(f"St = {St:.4f} (Williamson 1988 fit 0.1834), cl amplitude = {cl_amp:.3f}, mean cd (pressure) = {cd_mean:.3f}")

fig, axes = plt.subplots(2, 1, figsize=(5.0, 3.5), sharex=True)
axes[0].plot(tau, cl, '-', color=_OKABE_ITO[0], linewidth=1.0)
axes[1].plot(tau, cd, '-', color=_OKABE_ITO[1], linewidth=1.0)
for ax in axes:
    ax.axvline(t_warmup * uinf / D, color='0.5', ls='--', linewidth=0.8)
axes[0].set_ylabel(r'Lift $C_l$')
axes[1].set_ylabel(r'Pressure Drag $C_{d,p}$')
axes[1].set_xlabel(r'Time $tU/D$')
axes[1].set_xlim(0, tau[-1])
# the impulsive start gives cd ~ 13 in the first steps; clip it so the shedding oscillation is visible
axes[1].set_ylim(0.7, 1.3)
axes[1].text(t_warmup * uinf / D + 0.5, 1.22, 'recorded', color='0.4', fontsize=8, ha='left')
axes[0].text(0.02, 0.93, rf'$St = {St:.3f}$, $\hat C_l = {cl_amp:.2f}$', transform=axes[0].transAxes,
             fontsize=9, va='top')
fig.align_ylabels(axes)
fig.savefig(figure_name('plotCylinderForces.pdf'))
