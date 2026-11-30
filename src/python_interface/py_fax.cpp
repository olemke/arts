#include <auto_wsm.h>
#include <fax.h>
#include <nanobind/stl/bind_map.h>
#include <python_interface.h>

#include "hpy_arts.h"

namespace Python {
void py_fax(py::module_& m) try {
  py::class_<FaxRecord> fr(m, "FaxRecord");
  generic_interface(fr);

  fr.def_rw("pressure_form",
            &FaxRecord::pressure_form,
            "The functional form of the pressure abscissa\n\n.. :class:`~pyarts3.arts.FaxForm`")
      .def_rw("temperature_form",
              &FaxRecord::temperature_form,
              "The functional form of the temperature abscissa\n\n.. :class:`~pyarts3.arts.FaxForm`")
      .def_rw("combination",
              &FaxRecord::combination,
              "How the two factors are combined\n\n.. :class:`~pyarts3.arts.FaxCombination`")
      .def_rw("temperature_variable",
              &FaxRecord::temperature_variable,
              "The temperature abscissa\n\n.. :class:`~pyarts3.arts.FaxTemperatureVariable`")
      .def_rw(
          "ref_pressure", &FaxRecord::ref_pressure, "The reference pressure [Pa]\n\n.. :class:`~pyarts3.arts.Numeric`")
      .def_rw("ref_temperature",
              &FaxRecord::ref_temperature,
              "The reference temperature [K]\n\n.. :class:`~pyarts3.arts.Numeric`")
      .def_rw("ref_vmr", &FaxRecord::ref_vmr, "The reference volume mixing ratio\n\n.. :class:`~pyarts3.arts.Numeric`")
      .def_rw("self_scaling",
              &FaxRecord::self_scaling,
              "The self-broadening scaling of the pressure abscissa\n\n.. :class:`~pyarts3.arts.Numeric`")
      .def_rw("f_grid", &FaxRecord::f_grid, "The frequency grid [Hz]\n\n.. :class:`~pyarts3.arts.AscendingGrid`")
      .def_rw("xsec0",
              &FaxRecord::xsec0,
              "The cross-section at the reference state [m^2 per molecule]\n\n.. :class:`~pyarts3.arts.Vector`")
      .def_rw("pressure_coefficients",
              &FaxRecord::pressure_coefficients,
              "The pressure form coefficients, [n_coefficients, n_frequencies]\n\n.. :class:`~pyarts3.arts.Matrix`")
      .def_rw("temperature_coefficients",
              &FaxRecord::temperature_coefficients,
              "The temperature form coefficients, [n_coefficients, n_frequencies]\n\n.. :class:`~pyarts3.arts.Matrix`")
      .def_rw("pressure_coefficient_names",
              &FaxRecord::pressure_coefficient_names,
              "The pressure coefficient names\n\n.. :class:`~pyarts3.arts.ArrayOfString`")
      .def_rw("temperature_coefficient_names",
              &FaxRecord::temperature_coefficient_names,
              "The temperature coefficient names\n\n.. :class:`~pyarts3.arts.ArrayOfString`")
      .def_rw("x_p_range",
              &FaxRecord::x_p_range,
              "The abscissa range the pressure form was fitted on\n\n.. :class:`~pyarts3.arts.Vector2`")
      .def_rw("x_t_range",
              &FaxRecord::x_t_range,
              "The abscissa range the temperature form was fitted on\n\n.. :class:`~pyarts3.arts.Vector2`")
      .def("set_coefficient_names", &FaxRecord::set_coefficient_names, "Fill the coefficient names from the forms")
      .def("pressure_abscissa",
           &FaxRecord::pressure_abscissa,
           "pressure"_a,
           "vmr"_a,
           R"--(The pressure abscissa

Parameters
----------
pressure : Numeric
    The pressure [Pa]
vmr : Numeric
    The volume mixing ratio

Returns
-------
x_p : Numeric
    The pressure abscissa
)--")
      .def("temperature_abscissa",
           &FaxRecord::temperature_abscissa,
           "temperature"_a,
           R"--(The temperature abscissa

Parameters
----------
temperature : Numeric
    The temperature [K]

Returns
-------
x_t : Numeric
    The temperature abscissa
)--")
      .def(
          "xsec",
          [](const FaxRecord& self, Numeric pressure, Numeric temperature, Numeric vmr) {
            return self.xsec(pressure, temperature, vmr);
          },
          "pressure"_a,
          "temperature"_a,
          "vmr"_a,
          R"--(The cross-sections at a pressure, temperature and volume mixing ratio

Parameters
----------
pressure : Numeric
    The pressure [Pa]
temperature : Numeric
    The temperature [K]
vmr : Numeric
    The volume mixing ratio

Returns
-------
xsec : Vector
    The cross-sections [m^2 per molecule] at the record's frequency grid
)--")
      .def(
          "xsec_from_x",
          [](const FaxRecord& self, Numeric x_p, Numeric x_t) { return self.xsec_from_x(x_p, x_t); },
          "x_p"_a,
          "x_t"_a,
          R"--(The cross-sections at pressure and temperature abscissae

Parameters
----------
x_p : Numeric
    The pressure abscissa
x_t : Numeric
    The temperature abscissa

Returns
-------
xsec : Vector
    The cross-sections [m^2 per molecule] at the record's frequency grid
)--");

  auto frs = py::bind_map<FaxRecords, py::rv_policy::reference_internal>(m, "FaxRecords");
  generic_interface(frs);

  frs.def(
      "spectral_propmat",
      [](const FaxRecords&    self,
         const AscendingGrid& f,
         const AtmPoint&      atm,
         const SpeciesEnum&   spec,
         const py::kwargs&) {
        SpectralPropmat spectral_propmat;
        spectral_propmat.init(f.size(), 0);
        JacobianTargets jac_targets{};

        spectral_propmatAddFax(spectral_propmat, spec, jac_targets, f, atm, self, -1.0, -1.0);

        return std::move(spectral_propmat.K);
      },
      "f"_a,
      "atm"_a,
      "spec"_a   = SpeciesEnum::Bath,
      "kwargs"_a = py::kwargs{},
      R"--(Computes the FAX cross-section absorption in 1/m

Parameters
----------
f : AscendingGrid
    Frequency grid [Hz]
atm : AtmPoint
    Atmospheric point
spec : SpeciesEnum, optional
    Species to use.  Defaults to all.

Returns
-------
spectral_propmat : PropmatVector
    Propagation matrix by frequency [1/m]

)--");
} catch (std::exception& e) {
  throw std::runtime_error(arts::format("DEV ERROR:\nCannot initialize fax\n{}", e.what()));
}
}  // namespace Python
