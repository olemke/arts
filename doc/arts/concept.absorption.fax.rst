FAX Absorption
##############

FAX (functional forms for absorption cross-sections) models a gas absorption
cross-section as a small closed-form function of pressure and temperature at
every frequency of a fixed frequency grid.  The model replaces the line-by-line
calculation of scalar gas absorption with a handful of coefficients per
frequency.

The cross-section is

.. math::

    \sigma(f, p, T, x) = \sigma_0(f) \, F_p(x_p) \, F_T(x_T),

where :math:`\sigma_0(f)` is the cross-section at a reference state,
:math:`p_0`, :math:`T_0` and volume mixing ratio :math:`x_0`, and the two
factors are functions of a pressure and a temperature abscissa.  The
cross-section is in m :math:`^2` per molecule.

The Abscissae
*************

The pressure abscissa accounts for pressure broadening, including the effect of
self-broadening of the species itself through a scaling :math:`s`,

.. math::

    x_p = \frac{p}{p_0} \frac{1 + x s}{1 + x_0 s},

and the temperature abscissa is either the temperature difference or the
temperature ratio to the reference state,

.. math::

    x_T = T - T_0 \quad \text{or} \quad x_T = \frac{T}{T_0}.

See *FaxTemperatureVariable* for the choice.  Both abscissae are held at the
boundary of the range they were fitted on rather than extrapolated, because the
forms carry no information outside that range and a rational in particular
grows fast there.

The Forms
*********

Each factor is a *FaxForm*:

*Polynomial*
    :math:`c_0 + c_1 x`.

*ShiftedReciprocalLaurent*
    :math:`\ell x + (1 - \ell) / Q(w)` with
    :math:`w = (x + \delta)/(1 + \delta)` and
    :math:`Q(w) = c_0/w + (1 - c_0) w`.  Every coefficient lies in
    :math:`[0, 1]`, which makes the form positive and pole-free.  It is equal to
    1 at :math:`x = 1` for any coefficients.

*Rational*
    :math:`(a_0 + a_1 x + a_2 x^2) / (1 + b_1 x + b_2 x^2)`.  The denominator is
    required to stay away from zero over the fitted range; a fit with a pole is
    refitted with bounded coefficients.

*Null*
    Identically zero with no coefficients.

The Combination
***************

The two factors are combined in one of two ways, see *FaxCombination*:

*Product*
    :math:`\sigma = \sigma_0 \, F_p \, F_T`, with each factor clipped to be
    non-negative.  This is the combination of the "nolog" models, and the one
    used by the trained gas optics shipped with the Python FAX package.  It
    costs no transcendental function per spectral point.

*Log*
    :math:`\sigma = \sigma_0 \exp(F_p + F_T)`.  The model is additive in the
    logarithm of the cross-section, which makes the fit linear in each factor
    when the other is held fixed.

The Data
********

A *FaxRecord* holds all coefficients of one species: its frequency grid, the
reference cross-sections, the pressure and temperature coefficients (one column
per frequency), the reference state and the fitted abscissa ranges.

FAX data is stored as one XML file per species, ``fax/<SPECIES>-FAX.xml``, and
is read by *ReadCatalogData* from the catalog's ``fax/`` sub-directory, exactly
like cross-section fits are read from ``xsec/``.  A species using FAX data is
tagged with the ``-FAX`` suffix, e.g. ``H2O-FAX``.  See *SpeciesTag*.

Training
********

*abs_fax_dataTrain* samples the part of the (p, T) plane the atmosphere
occupies, computes line-by-line reference cross-sections there, and fits the
coefficients per frequency.  The fit alternates between the two factors and
then refines them jointly, so that a factor that runs through zero or that puts
a pole in range can be rejected.  Frequencies whose cross-section cannot carry
optical depth anywhere in a column are set to zero rather than fitted.

The reference is built per species tag group, so plain tags contribute the line
absorption of their isotopologue, predefined tags contribute their predefined
model, and CIA tags contribute the binary absorption of their pair.  A by-line
cutoff is applied to the line absorption.

The trained model can be written straight into a catalog with the ``basename``
argument, or with *abs_fax_dataSaveSplit*.

Using the Model
***************

Once the data is on the workspace in *abs_fax_data*, *spectral_propmatAddFax*
adds the absorption to the propagation matrix.  It is included automatically by
*spectral_propmat_agendaAuto* when FAX species are tagged or FAX data is
present::

    ws.abs_speciesSet(species=["H2O-FAX", "CO2-FAX"])
    ws.ReadCatalogData()
    ws.spectral_propmat_agendaAuto()

The model is analytic in pressure and temperature, so only its frequency grid
is interpolated: the cross-sections are evaluated on the record's own grid and
linearly interpolated onto *freq_grid*, with zero outside the trained band.

.. note::
    A trained model is only valid inside the (p, T) region it was trained on.
    Outside it the boundary value is held, which is a reasonable but not a
    physical extrapolation.
