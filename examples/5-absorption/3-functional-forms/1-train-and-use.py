"""
Train a FAX cross-section model and use it to compute absorption

FAX models a gas absorption cross-section as a small closed-form function of
pressure and temperature at every frequency of a fixed grid.  This example
trains such a model for H2O against line-by-line absorption and then uses
the trained model as an absorption species.

The training itself is *abs_fax_dataTrain*.  It samples the part of the (p, T)
plane the atmosphere occupies, computes line-by-line reference cross-sections,
and fits the model coefficients per frequency.

Finally, the trained model is compared to a direct line-by-line calculation of
the absorption.

See :doc:`concept.absorption.fax` for the model equations.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pyarts3 as pyarts

# Set up the line-by-line data for H2O on a broad band
ws = pyarts.Workspace()
ws.abs_speciesSet(species=["H2O-161"])

pyarts.data.download()
ws.ReadCatalogData()
ws.abs_bandsSetCutoff(option="ByLine", value=750e9)

"""
The frequency grid is given in wavenumber (Kayser, i.e. cm :math:`^{-1}`) and
converted to frequency in Hz using the speed of light.
"""
kayser = np.linspace(10.0, 2500.0, 20)
f_grid = pyarts.arts.convert.kaycm2freq(kayser)
ws.freq_grid = f_grid

"""
The reference is computed by looping over all lines of the species, so it pays
to keep only the lines that matter for the band of interest.  This also keeps
this example quick.
"""
ws.abs_bands.keep_frequencies(fmin=f_grid[0] - 100e9, fmax=f_grid[-1] + 100e9)

"""
Train the model.

The trained models are stored in *abs_fax_data*.  Here the default model, a
shifted reciprocal Laurent pressure form times a rational temperature form,
is used.  The reference state is 1e4 Pa and 240 K.
"""
ws.abs_fax_dataInit()
t_train = time.perf_counter()
ws.abs_fax_dataTrain(species="H2O")
t_train = time.perf_counter() - t_train

"""
Write the trained models to a directory and read them back into a new
workspace.

*abs_fax_dataSaveSplit* writes one ``<SPECIES>-FAX.xml`` file per species,
and *abs_fax_dataReadSpeciesSplitCatalog* reads them back for the plain species
in *abs_species*.  The species tag is just ``H2O``; the ``-FAX`` suffix only
belongs to the file name.  Like the lookup table, FAX data is selected by
``lbl_method="FAX"`` in *spectral_propmat_agendaAuto*.
"""
ws.abs_fax_dataSaveSplit(dir="fax")

ws2 = pyarts.Workspace()
ws2.abs_speciesSet(species=["H2O"])
ws2.abs_fax_dataReadSpeciesSplitCatalog(basename="fax/")

atm = pyarts.arts.AtmPoint()
atm.pressure = 2e4
atm.temperature = 230.0
atm["H2O"] = 1e-6
atm["N2"] = 0.7808
atm["O2"] = 0.2095

"""
The trained model is a map of species to *FaxRecord*.  It can be evaluated
directly for cross-sections, or through *spectral_propmatAddFax* for
absorption.

*spectral_propmatAddFax* fills *spectral_propmat* with the FAX propagation
matrix, whose ``K`` block is the absorption.
"""
rec = ws2.abs_fax_data["H2O"]
xsec = np.asarray(rec.xsec(atm.pressure, atm.temperature, 1e-6))

ws2.freq_grid = f_grid
ws2.atm_point = atm
ws2.ray_point = pyarts.arts.PropagationPathPoint()
ws2.spectral_propmatInit()
t_fax = time.perf_counter()
ws2.spectral_propmatAddFax()
t_fax = time.perf_counter() - t_fax
propmat = np.asarray(ws2.spectral_propmat.K)[:, 0]

nd = atm.number_density("H2O")

assert np.allclose(propmat, xsec * nd, rtol=1e-12, atol=0.0)

"""
Compute the line-by-line absorption for the same atmosphere.

The workspace ``ws`` still holds the H2O line data that was used to train
the model, so it is used here as the reference.  *spectral_propmatAddLines*
fills *spectral_propmat* with the line-by-line propagation matrix, whose
``K`` block is the absorption.  The ray point only matters for effects
that depend on the line of sight, so an empty one is sufficient.
"""

ws.atm_point = atm
ws.ray_point = pyarts.arts.PropagationPathPoint()
ws.spectral_propmatInit()
t_lbl = time.perf_counter()
ws.spectral_propmatAddLines()
t_lbl = time.perf_counter() - t_lbl
lbl = np.asarray(ws.spectral_propmat.K)[:, 0]

"""
Print the FAX and line-by-line values, and their differences, next to
each other.
"""
diff = propmat - lbl
rel = diff / lbl

print(
    "Frequency [THz]   FAX xsec [m^2]   "
    "FAX abs [1/m]   LBL abs [1/m]   "
    "Abs. diff. [1/m]   Rel. diff. [-]"
)
for f, x, a, l, d, r in zip(
    f_grid[::2], xsec[::2], propmat[::2], lbl[::2], diff[::2], rel[::2]
):
    print(
        f"{f / 1e12:15.3f}   {x:14.6e}   {a:13.6e}   {l:13.6e}   {d:16.6e}   {r:14.3e}"
    )

"""
Print how long the expensive steps took.
"""
print()
print("Timing:")
print(f"  Training (abs_fax_dataTrain)   {t_train:8.3f} s")
print(f"  spectral_propmatAddFax         {t_fax:8.3f} s")
print(f"  spectral_propmatAddLines       {t_lbl:8.3f} s")
print()

"""
Compare the trained model against the line-by-line reference.

A FAX model is a fit, so the two curves agree only to within the accuracy
of the training.  The lower panel shows the relative deviation directly.
"""
fig, (ax, ax_res) = plt.subplots(
    2, 1, sharex=True, height_ratios=[2, 1], layout="constrained"
)

ax.semilogy(f_grid / 1e12, lbl, "k-", label="Line-by-line")
ax.semilogy(f_grid / 1e12, propmat, "C0--", label="FAX")
ax.set_ylabel("Absorption [1/m]")
ax.set_title("H$_2$O absorption at 2e4 Pa and 230 K")
ax.legend()

ax_res.plot(f_grid / 1e12, rel, "C0-")
ax_res.axhline(0.0, color="k", lw=0.8)
ax_res.set_xlabel("Frequency [THz]")
ax_res.set_ylabel("FAX / LBL $-$ 1")

if "ARTS_HEADLESS" not in os.environ:
    plt.show()
