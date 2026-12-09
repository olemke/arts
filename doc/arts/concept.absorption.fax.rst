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

The scaling :math:`s` is the median of
:math:`\gamma_{\mathrm{self}} / \gamma_{\mathrm{air}} - 1` over the species'
catalogue lines, using their ``G0`` coefficients at the catalogue reference
temperature.  Only lines centred within the trained frequency grid extended by
their band's line cutoff are used; species whose lines carry no self-broadening
width use :math:`s = 0`.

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

The Product
***********

The two factors are multiplied,

.. math::

    \sigma = \sigma_0 \, F_p \, F_T,

with each factor clipped to be non-negative.  This is the "nolog" model, and
the one used by the trained gas optics shipped with the Python FAX package.  It
costs no transcendental function per spectral point.

The Data
********

A *FaxRecord* holds all coefficients of one species: its frequency grid, the
reference cross-sections, the pressure and temperature coefficients (one column
per frequency), the reference state and the fitted abscissa ranges.

FAX data is stored as one XML file per species, ``fax/<SPECIES>-FAX.xml``, and
is read by *abs_fax_dataReadSpeciesSplitCatalog* for the plain species in
*abs_species*.  The ``-FAX`` suffix is only part of the file name; the species
tag itself is the ordinary plain tag, e.g. ``H2O``.  Like lookup-table data,
FAX data is not read by *ReadCatalogData*.

Training
********

*abs_fax_dataTrain* samples the part of the (p, T) plane the atmosphere
occupies, computes line-by-line reference cross-sections there, and fits the
coefficients per frequency.  Initialize *abs_fax_data* with *abs_fax_dataInit*
before calling it.  The fit alternates between the two factors and
then refines them jointly, so that a factor that runs through zero or that puts
a pole in range can be rejected.  Frequencies whose cross-section cannot carry
optical depth anywhere in a column are set to zero rather than fitted.

The reference is built from the species' line-by-line tags only, i.e. plain
tags without the ``-CIA`` or ``-XFIT`` suffix and not a predefined model.
The line absorption uses the cutoff of the bands.  The self-broadening scaling
is derived from the same catalogue lines unless a non-negative
``self_scaling`` is given.

The trained model can be written into a catalog with *abs_fax_dataSaveSplit*.

Using the Model
***************

Once the data is on the workspace in *abs_fax_data*, *spectral_propmatAddFax*
adds the absorption to the propagation matrix.  Like the lookup table, FAX is
selected with ``lbl_method="FAX"`` on *spectral_propmat_agendaAuto*, which
then uses FAX instead of *spectral_propmatAddLines*::

    ws.abs_speciesSet(species=["H2O", "CO2"])
    ws.abs_fax_dataReadSpeciesSplitCatalog(basename="fax/")
    ws.spectral_propmat_agendaAuto(lbl_method="FAX")

All absorbing species must have a FAX record when ``lbl_method="FAX"`` is
set, because no line-by-line absorption is added for them.

The model is analytic in pressure and temperature, so only its frequency grid
is interpolated: the cross-sections are evaluated on the record's own grid and
linearly interpolated onto *freq_grid*, with zero outside the trained band.

.. note::
    A trained model is only valid inside the (p, T) region it was trained on.
    Outside it the boundary value is held, which is a reasonable but not a
    physical extrapolation.
