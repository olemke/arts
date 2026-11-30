"""
Train a FAX cross-section model and use it to compute absorption

FAX models a gas absorption cross-section as a small closed-form function of
pressure and temperature at every frequency of a fixed grid.  This example
trains such a model for ozone against line-by-line absorption and then uses the
trained model as an absorption species.

The training itself is *abs_fax_dataTrain*.  It samples the part of the (p, T)
plane the atmosphere occupies, computes line-by-line reference cross-sections,
and fits the model coefficients per frequency.

See :doc:`concept.absorption.fax` for the model equations.
"""

import tempfile
from pathlib import Path

import numpy as np
import pyarts3 as pyarts

# Set up the line-by-line data for ozone on a narrow band
ws = pyarts.Workspace()
ws.abs_speciesSet(species=["O3"])

pyarts.data.download()
ws.ReadCatalogData()

f_grid = np.linspace(3.0e12, 3.1e12, 11)
ws.freq_grid = f_grid

"""
The reference is computed by looping over all lines of the species, so it pays
to keep only the lines that matter for the band of interest.  This also keeps
this example quick.
"""
ws.abs_bands.keep_frequencies(fmin=f_grid[0] - 100e9, fmax=f_grid[-1] + 100e9)

with tempfile.TemporaryDirectory() as tmp:
    """
    Train the model.

    The trained models are written to ``<basename>/fax/<SPECIES>-FAX.xml``,
    which is the same layout as the rest of the absorption catalogue.  Here the
    default model, a shifted reciprocal Laurent pressure form times a rational
    temperature form, is used.  The reference state is 1e4 Pa and 240 K.
    """
    ws.abs_fax_dataTrain(
        species="O3",
        n_samples=200,
        max_iter=2,
        basename=str(Path(tmp)) + "/",
    )

    """
    Read the trained model back as a FAX species.

    The ``-FAX`` suffix tells ARTS to read the FAX coefficients instead of
    lines.  This is also what *spectral_propmat_agendaAuto* uses to include
    *spectral_propmatAddFax* in the absorption calculation.
    """
    ws2 = pyarts.Workspace()
    ws2.abs_speciesSet(species=["O3-FAX"])
    ws2.ReadCatalogData(basename=str(Path(tmp)) + "/")

    atm = pyarts.arts.AtmPoint()
    atm.pressure = 2e4
    atm.temperature = 230.0
    atm["O3"] = 1e-6
    atm["N2"] = 0.7808
    atm["O2"] = 0.2095

    """
    The trained model is a map of species to *FaxRecord*.  It can be evaluated
    directly for cross-sections, or through *spectral_propmatAddFax* for
    absorption.
    """
    rec = ws2.abs_fax_data["O3"]
    xsec = np.asarray(rec.xsec(atm.pressure, atm.temperature, 1e-6))

    propmat = np.asarray(
        ws2.abs_fax_data.spectral_propmat(f=f_grid, atm=atm, spec="O3")
    )[:, 0]
    nd = atm.number_density("O3")

    print("Frequency [THz]   Cross-section [m^2]   Absorption [1/m]")
    for f, x, a in zip(f_grid[::2], xsec[::2], propmat[::2]):
        print(f"{f / 1e12:12.3f}   {x:18.6e}   {a:14.6e}")

    assert np.allclose(propmat, xsec * nd, rtol=1e-12, atol=0.0)
