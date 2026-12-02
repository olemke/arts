"""FAX functional-form cross-sections: evaluation, XML round-trip and WSM use."""

import tempfile
from pathlib import Path

import numpy as np
import pyarts3 as pyarts

FORM = pyarts.arts.FaxForm
COMB = pyarts.arts.FaxCombination
TVAR = pyarts.arts.FaxTemperatureVariable


def evaluate_form(form, x, coeffs):
    """Independent NumPy implementation of the forms."""
    if form == FORM.Polynomial:
        return coeffs[0] + coeffs[1] * x
    if form == FORM.ShiftedReciprocalLaurent:
        w = np.maximum(x + coeffs[1], 1e-30) / (1.0 + coeffs[1])
        q = coeffs[0] / w + (1.0 - coeffs[0]) * w
        return coeffs[2] * x + (1.0 - coeffs[2]) / q
    if form == FORM.Rational:
        num = coeffs[0] + x * (coeffs[1] + x * coeffs[2])
        den = 1.0 + x * (coeffs[3] + x * coeffs[4])
        return num / den
    return np.zeros_like(x)


def reference_xsec(rec, pressure, temperature, vmr):
    if rec.combination == COMB.Log:
        x_p = np.log((pressure / rec.ref_pressure) * (1.0 + vmr * rec.self_scaling))
        x_t = temperature - rec.ref_temperature
        if rec.temperature_variable == TVAR.T_ratio:
            x_t = temperature / rec.ref_temperature
        if np.all(np.isfinite(rec.x_p_range)):
            x_p = np.clip(x_p, *rec.x_p_range)
        if np.all(np.isfinite(rec.x_t_range)):
            x_t = np.clip(x_t, *rec.x_t_range)
        p_scale = evaluate_form(rec.pressure_form, x_p, rec.pressure_coefficients)
        t_scale = evaluate_form(rec.temperature_form, x_t, rec.temperature_coefficients)
        xsec = rec.xsec0 * np.exp(p_scale + t_scale)
    else:
        x_p = (
            (pressure / rec.ref_pressure)
            * (1.0 + vmr * rec.self_scaling)
            / (1.0 + rec.ref_vmr * rec.self_scaling)
        )
        x_t = temperature - rec.ref_temperature
        if rec.temperature_variable == TVAR.T_ratio:
            x_t = temperature / rec.ref_temperature
        if np.all(np.isfinite(rec.x_p_range)):
            x_p = np.clip(x_p, *rec.x_p_range)
        if np.all(np.isfinite(rec.x_t_range)):
            x_t = np.clip(x_t, *rec.x_t_range)
        p_scale = np.maximum(
            evaluate_form(rec.pressure_form, x_p, rec.pressure_coefficients), 0.0
        )
        t_scale = np.maximum(
            evaluate_form(rec.temperature_form, x_t, rec.temperature_coefficients), 0.0
        )
        xsec = rec.xsec0 * p_scale * t_scale

    return np.clip(np.nan_to_num(xsec, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0e10)


def make_record(rng, combination):
    nfreq = 17
    rec = pyarts.arts.FaxRecord()
    rec.pressure_form = FORM.ShiftedReciprocalLaurent
    rec.temperature_form = FORM.Rational
    rec.combination = combination
    rec.temperature_variable = TVAR.dT
    rec.ref_pressure = 1.0e4
    rec.ref_temperature = 240.0
    rec.ref_vmr = 1e-9
    rec.self_scaling = 4.078
    rec.f_grid = np.linspace(1e11, 9e11, nfreq)
    rec.xsec0 = np.exp(rng.uniform(-40.0, -32.0, nfreq))
    rec.pressure_coefficients = rng.uniform(0.0, 1.0, (3, nfreq))
    rec.pressure_coefficients[2] = rng.uniform(0.0, 0.3, nfreq)
    coeffs = np.zeros((5, nfreq))
    coeffs[0] = 1.0
    coeffs[1] = rng.uniform(-2e-3, 2e-3, nfreq)
    coeffs[2] = rng.uniform(-1e-6, 1e-6, nfreq)
    coeffs[3] = rng.uniform(-1e-4, 1e-4, nfreq)
    coeffs[4] = rng.uniform(-1e-7, 1e-7, nfreq)
    rec.temperature_coefficients = coeffs
    rec.x_p_range = pyarts.arts.Vector2([0.0, 11.0])
    rec.x_t_range = pyarts.arts.Vector2([-120.0, 120.0])
    rec.set_coefficient_names()
    return rec


def test_evaluation_matches_numpy():
    rng = np.random.default_rng(7)
    n = 23
    pressure = np.exp(rng.uniform(np.log(0.2), np.log(1.05e5), n))
    temperature = rng.uniform(120.0, 360.0, n)
    vmr = rng.uniform(1e-6, 1e-2, n)

    for combination in (COMB.Product, COMB.Log):
        rec = make_record(rng, combination)
        expected = np.array(
            [reference_xsec(rec, pressure[i], temperature[i], vmr[i]) for i in range(n)]
        )
        got = np.array(
            [rec.xsec(pressure[i], temperature[i], vmr[i]) for i in range(n)]
        )
        assert got.shape == expected.shape
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0.0)


def test_xml_round_trip_and_catalog():
    rng = np.random.default_rng(11)
    records = {
        "H2O": make_record(rng, COMB.Product),
        "O3": make_record(rng, COMB.Log),
    }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "fax").mkdir()

        ws = pyarts.Workspace()
        for species, rec in records.items():
            ws.abs_fax_data[species] = rec
        ws.abs_fax_dataSaveSplit(dir=str(root / "fax"))

        assert sorted(p.name for p in (root / "fax").iterdir()) == [
            "H2O-FAX.xml",
            "O3-FAX.xml",
        ]

        ws2 = pyarts.Workspace()
        ws2.abs_speciesSet(species=["H2O", "O3"])
        ws2.abs_fax_dataReadSpeciesSplitCatalog(basename=str(root) + "/fax/")

        assert sorted(ws2.abs_fax_data.keys()) == ["H2O", "O3"]
        for species, rec in records.items():
            read = ws2.abs_fax_data[species]
            pressure = np.array([100.0, 1e4, 5e4])
            temperature = np.array([180.0, 240.0, 300.0])
            np.testing.assert_array_equal(read.xsec0, rec.xsec0)
            for p, t in zip(pressure, temperature):
                np.testing.assert_allclose(
                    read.xsec(p, t, 1e-3), rec.xsec(p, t, 1e-3), rtol=0.0, atol=0.0
                )


def test_spectral_propmat():
    rng = np.random.default_rng(13)
    rec = make_record(rng, COMB.Product)

    ws = pyarts.Workspace()
    ws.abs_fax_data["H2O"] = rec

    f = np.asarray(rec.f_grid)
    atm = pyarts.arts.AtmPoint()
    atm.pressure = 2e4
    atm.temperature = 250.0
    atm["H2O"] = 1e-3
    atm["N2"] = 0.78

    propmat = ws.abs_fax_data.spectral_propmat(f=f, atm=atm, spec="H2O")
    nd = atm.number_density("H2O")
    np.testing.assert_allclose(
        np.asarray(propmat)[:, 0],
        reference_xsec(rec, atm.pressure, atm.temperature, 1e-3) * nd,
        rtol=1e-12,
        atol=0.0,
    )


if __name__ == "__main__":
    test_evaluation_matches_numpy()
    test_xml_round_trip_and_catalog()
    test_spectral_propmat()


# Keep only the lines that matter for the narrow test bands, in both the
# training and the reference workspace
LINE_MARGIN = 1.0e11


def _trim_lines(ws):
    ws.abs_bands.keep_frequencies(
        fmin=float(np.asarray(ws.freq_grid)[0]) - LINE_MARGIN,
        fmax=float(np.asarray(ws.freq_grid)[-1]) + LINE_MARGIN,
    )


def _lbl_xsec(atm, f):
    """Line-by-line cross-sections through the lookup-table machinery."""
    above = pyarts.arts.AtmPoint(atm)
    above.pressure = atm.pressure * 1.2

    ws = pyarts.Workspace()
    ws.abs_speciesSet(species=["H2O-161"])
    ws.ReadCatalogData()
    ws.freq_grid = f
    _trim_lines(ws)
    ws.abs_lookup_dataInit()
    ws.abs_lookup_dataPrecomputeAll(
        atm_profile=[above, atm],
        freq_grid=pyarts.arts.AscendingGrid(f),
        temperature_perturbation=pyarts.arts.AscendingGrid(),
        water_perturbation=pyarts.arts.AscendingGrid(),
    )
    out = ws.abs_lookup_data.spectral_propmat(
        f=f, atm=atm, spec="H2O", p_interp_order=1, f_interp_order=1
    )
    return np.asarray(out)[:, 0] / atm.number_density("H2O")


def test_train_against_lines():
    f = np.linspace(3.0e12, 3.1e12, 5)

    ws = pyarts.Workspace()
    ws.abs_speciesSet(species=["H2O-161"])
    ws.ReadCatalogData()
    ws.freq_grid = f
    _trim_lines(ws)
    ws.abs_fax_dataInit()

    with tempfile.TemporaryDirectory() as tmp:
        ws.abs_fax_dataTrain(
            species="H2O",
            n_samples=120,
            max_iter=2,
            random_seed=5,
        )

        ws.spectral_propmat_agendaAuto(use_abs_fax_data=1)
        agenda_methods = [method.name for method in ws.spectral_propmat_agenda.methods]
        assert "spectral_propmatAddFax" in agenda_methods
        assert "spectral_propmatAddLines" not in agenda_methods

        ws.abs_fax_dataSaveSplit(dir=str(Path(tmp) / "fax"))
        assert (Path(tmp) / "fax" / "H2O-FAX.xml").exists()

        ws2 = pyarts.Workspace()
        ws2.abs_speciesSet(species=["H2O-161"])
        ws2.abs_fax_dataReadSpeciesSplitCatalog(basename=tmp + "/fax/")
        rec = ws2.abs_fax_data["H2O"]

    # The model reproduces the reference state exactly
    np.testing.assert_allclose(
        rec.xsec(1e4, 240.0, 1e-9), np.asarray(rec.xsec0), rtol=1e-12, atol=0.0
    )

    atm = pyarts.arts.AtmPoint()
    atm.temperature = 230.0
    atm["H2O"] = 1e-6
    atm["N2"] = 0.7808
    atm["O2"] = 0.2095

    for pressure in (2.0e4, 5.0e4):
        atm.pressure = pressure
        ref = _lbl_xsec(atm, f)
        got = np.asarray(rec.xsec(atm.pressure, atm.temperature, 1e-6))

        assert np.all(np.isfinite(got)) and np.all(got >= 0.0)
        rel = np.abs(got - ref) / np.maximum(ref, 1e-300)
        assert np.median(rel) < 0.2, (pressure, np.median(rel))
        assert rel.max() < 1.0, (pressure, rel.max())


def test_train_log_combination():
    f = np.linspace(3.0e12, 3.1e12, 2)

    ws = pyarts.Workspace()
    ws.abs_speciesSet(species=["H2O-161"])
    ws.ReadCatalogData()
    ws.freq_grid = f
    _trim_lines(ws)
    ws.abs_fax_dataInit()
    ws.abs_fax_dataTrain(
        species="H2O",
        combination="Log",
        n_samples=120,
        max_iter=2,
        random_seed=3,
    )

    rec = ws.abs_fax_data["H2O"]

    atm = pyarts.arts.AtmPoint()
    atm.temperature = 230.0
    atm["H2O"] = 1e-6
    atm["N2"] = 0.7808
    atm["O2"] = 0.2095

    # The log combination is additive in log space, so its accuracy is lower
    for pressure in (2.0e4, 5.0e4):
        atm.pressure = pressure
        ref = _lbl_xsec(atm, f)
        got = np.asarray(rec.xsec(pressure, atm.temperature, 1e-6))

        assert np.all(np.isfinite(got)) and np.all(got >= 0.0)
        rel = np.abs(got - ref) / np.maximum(ref, 1e-300)
        assert np.median(rel) < 0.4, (pressure, np.median(rel))
        assert rel.max() < 1.0, (pressure, rel.max())


if __name__ == "__main__":
    test_evaluation_matches_numpy()
    test_xml_round_trip_and_catalog()
    test_spectral_propmat()
    test_train_against_lines()
    test_train_log_combination()
