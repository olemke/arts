#include "fax.h"

#include <arts_omp.h>
#include <debug.h>
#include <jacobian.h>
#include <predefined_absorption_models.h>
#include <rtepack.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>

#include "fax_form.h"

namespace {
//! Molecules per square metre in a whole air column at 1013 hPa
constexpr Numeric AIR_COLUMN = 2.1e29;

//! The default reference VMR of a species whose reference is not collision-driven
constexpr Numeric REF_VMR = 1e-9;

//! Smallest cross-section a reference can hold
constexpr Numeric EPS = 1e-200;

//! Largest cross-section a model may return
constexpr Numeric MAX_XSEC = 1e10;

bool finite_range(const Vector2& x) { return std::isfinite(x[0]) and std::isfinite(x[1]); }
}  // namespace

Numeric FaxRecord::pressure_abscissa(Numeric pressure, Numeric vmr) const {
  switch (combination) {
    case FaxCombination::Log:
      // The trained log model does not remove the reference broadening
      return std::log((pressure / ref_pressure) * (1.0 + vmr * self_scaling));
    case FaxCombination::Product:
      return (pressure / ref_pressure) * (1.0 + vmr * self_scaling) / (1.0 + ref_vmr * self_scaling);
  }
  return NAN;
}

Numeric FaxRecord::temperature_abscissa(Numeric temperature) const {
  switch (temperature_variable) {
    case FaxTemperatureVariable::dT:      return temperature - ref_temperature;
    case FaxTemperatureVariable::T_ratio: return temperature / ref_temperature;
  }
  return NAN;
}

void FaxRecord::xsec_from_x(VectorView out, Numeric x_p, Numeric x_t) const {
  if (static_cast<Index>(out.size()) != static_cast<Index>(f_grid.size()))
    arts::user_error(R"(Bad cross-section output size
  Got:      {}
  Expected: {}
)",
                     out.size(),
                     f_grid.size());

  if (finite_range(x_p_range)) x_p = std::clamp(x_p, x_p_range[0], x_p_range[1]);
  if (finite_range(x_t_range)) x_t = std::clamp(x_t, x_t_range[0], x_t_range[1]);

  const Index nf = f_grid.size();
  Vector      p_scale(nf), t_scale(nf);
  fax::evaluate(pressure_form, p_scale, x_p, pressure_coefficients);
  fax::evaluate(temperature_form, t_scale, x_t, temperature_coefficients);

  for (Index i = 0; i < nf; i++) {
    Numeric x;

    switch (combination) {
      case FaxCombination::Log:     x = xsec0[i] * std::exp(p_scale[i] + t_scale[i]); break;
      case FaxCombination::Product: {
        const Numeric p = std::max(p_scale[i], 0.0);
        const Numeric t = std::max(t_scale[i], 0.0);
        x               = xsec0[i] * p * t;
        break;
      }
      default: x = NAN;
    }

    if (not std::isfinite(x)) x = 0.0;
    out[i] = std::clamp(x, 0.0, MAX_XSEC);
  }
}

void FaxRecord::xsec(VectorView out, Numeric pressure, Numeric temperature, Numeric vmr) const {
  xsec_from_x(out, pressure_abscissa(pressure, vmr), temperature_abscissa(temperature));
}

Vector FaxRecord::xsec(Numeric pressure, Numeric temperature, Numeric vmr) const {
  Vector out(f_grid.size());
  xsec(out, pressure, temperature, vmr);
  return out;
}

Vector FaxRecord::xsec_from_x(Numeric x_p, Numeric x_t) const {
  Vector out(f_grid.size());
  xsec_from_x(out, x_p, x_t);
  return out;
}

void FaxRecord::set_coefficient_names() {
  pressure_coefficient_names    = fax::coefficient_names(pressure_form);
  temperature_coefficient_names = fax::coefficient_names(temperature_form);
}

void FaxRecord::check() const {
  const Index nf = f_grid.size();

  if (nf < 1) arts::user_error("The FAX frequency grid is empty");

  if (static_cast<Index>(xsec0.size()) != nf)
    arts::user_error(R"(Bad FAX reference cross-section size
  Got:      {}
  Expected: {}
)",
                     xsec0.size(),
                     nf);

  if (pressure_coefficients.ncols() != nf or temperature_coefficients.ncols() != nf)
    arts::user_error(R"(Bad FAX coefficient dimensions
  Pressure coefficients:    [{} x {}]
  Temperature coefficients: [{} x {}]
  Expected columns:         {}
)",
                     pressure_coefficients.nrows(),
                     pressure_coefficients.ncols(),
                     temperature_coefficients.nrows(),
                     temperature_coefficients.ncols(),
                     nf);

  if (pressure_coefficients.nrows() != fax::n_coefficients(pressure_form))
    arts::user_error(R"(Bad FAX pressure coefficient count
  Form:     {}
  Got:      {}
  Expected: {}
)",
                     toString<0>(pressure_form),
                     pressure_coefficients.nrows(),
                     fax::n_coefficients(pressure_form));

  if (temperature_coefficients.nrows() != fax::n_coefficients(temperature_form))
    arts::user_error(R"(Bad FAX temperature coefficient count
  Form:     {}
  Got:      {}
  Expected: {}
)",
                     toString<0>(temperature_form),
                     temperature_coefficients.nrows(),
                     fax::n_coefficients(temperature_form));

  if (not pressure_coefficient_names.empty() and
      static_cast<Index>(pressure_coefficient_names.size()) != pressure_coefficients.nrows())
    arts::user_error("Bad number of FAX pressure coefficient names");

  if (not temperature_coefficient_names.empty() and
      static_cast<Index>(temperature_coefficient_names.size()) != temperature_coefficients.nrows())
    arts::user_error("Bad number of FAX temperature coefficient names");

  if (not(std::isfinite(ref_pressure) and ref_pressure > 0.0))
    arts::user_error("Bad FAX reference pressure: {}", ref_pressure);

  if (not(std::isfinite(ref_temperature) and ref_temperature > 0.0))
    arts::user_error("Bad FAX reference temperature: {}", ref_temperature);

  if (not(std::isfinite(ref_vmr) and ref_vmr >= 0.0))
    arts::user_error("Bad FAX reference volume mixing ratio: {}", ref_vmr);

  if (not std::isfinite(self_scaling)) arts::user_error("Bad FAX self-scaling: {}", self_scaling);

  if (finite_range(x_p_range) and x_p_range[1] < x_p_range[0])
    arts::user_error("Bad FAX pressure abscissa range: {:B,}", x_p_range);

  if (finite_range(x_t_range) and x_t_range[1] < x_t_range[0])
    arts::user_error("Bad FAX temperature abscissa range: {:B,}", x_t_range);

  for (Index i = 0; i < nf; i++) {
    if (not std::isfinite(xsec0[i])) arts::user_error("Bad FAX reference cross-section at index {}", i);
  }

  for (Index j = 0; j < nf; j++) {
    for (Index i = 0; i < pressure_coefficients.nrows(); i++) {
      if (not std::isfinite(pressure_coefficients[i, j]))
        arts::user_error("Bad FAX pressure coefficient at [{}, {}]", i, j);
    }
    for (Index i = 0; i < temperature_coefficients.nrows(); i++) {
      if (not std::isfinite(temperature_coefficients[i, j]))
        arts::user_error("Bad FAX temperature coefficient at [{}, {}]", i, j);
    }
  }
}

bool FaxRecord::equal(const FaxRecord& other) const {
  return pressure_form == other.pressure_form and temperature_form == other.temperature_form and
         combination == other.combination and temperature_variable == other.temperature_variable and
         ref_pressure == other.ref_pressure and ref_temperature == other.ref_temperature and
         ref_vmr == other.ref_vmr and self_scaling == other.self_scaling and f_grid == other.f_grid and
         xsec0 == other.xsec0 and pressure_coefficients == other.pressure_coefficients and
         temperature_coefficients == other.temperature_coefficients and
         pressure_coefficient_names == other.pressure_coefficient_names and
         temperature_coefficient_names == other.temperature_coefficient_names and x_p_range == other.x_p_range and
         x_t_range == other.x_t_range;
}

namespace fax {
Numeric default_vmr(const SpeciesEnum& species) {
  if (species == "N2"_spec) return 0.7808;
  if (species == "O2"_spec) return 0.2095;
  if (species == "CO2"_spec) return 4.2e-4;
  if (species == "H2O"_spec) return 1e-3;
  if (species == "CH4"_spec) return 1.9e-6;
  if (species == "N2O"_spec) return 3.3e-7;
  if (species == "CFC11"_spec) return 2.5e-10;
  if (species == "CFC12"_spec) return 5.0e-10;
  return 0.0;
}

Numeric reference_vmr(const SpeciesEnum& species) {
  if (species == "N2"_spec) return 0.7808;
  if (species == "O2"_spec) return 0.2095;
  return REF_VMR;
}

Numeric self_scaling(const SpeciesEnum& species) {
  if (species == "H2O"_spec) return 4.078;
  if (species == "CO2"_spec) return 0.282;
  if (species == "O3"_spec) return 0.247;
  if (species == "CH4"_spec) return 0.311;
  if (species == "N2O"_spec) return 0.254;
  if (species == "CO"_spec) return 0.067;
  if (species == "O2"_spec) return 0.004;
  if (species == "N2"_spec) return 0.006;
  return 0.0;
}

Numeric column_vmr(const SpeciesEnum& species) {
  if (species == "H2O"_spec) return 4.0e-2;
  if (species == "CO2"_spec) return 2.0e-3;
  if (species == "O3"_spec) return 1.0e-5;
  if (species == "N2O"_spec) return 5.0e-7;
  if (species == "CH4"_spec) return 4.0e-6;
  if (species == "O2"_spec) return 2.095e-1;
  if (species == "N2"_spec) return 7.808e-1;
  return REF_VMR;
}

Numeric xsec_relevance_floor(const SpeciesEnum& species, Numeric tau_min) {
  return tau_min / (column_vmr(species) * AIR_COLUMN);
}

void atmospheric_temperature_range(
    VectorView t_min, VectorView t_max, ConstVectorView pressure, ConstMatrixView envelope, Numeric pad) {
  const Index n = pressure.size();
  if (static_cast<Index>(t_min.size()) != n or static_cast<Index>(t_max.size()) != n)
    arts::user_error("Bad temperature range output size");
  if (envelope.ncols() < 3) arts::user_error("The temperature envelope must have three columns");
  if (envelope.nrows() < 1) arts::user_error("The temperature envelope is empty");

  for (Index i = 0; i < n; i++) {
    const Numeric lnp = std::log(pressure[i]);

    if (lnp <= std::log(envelope[0, 0])) {
      t_min[i] = envelope[0, 1] - pad;
      t_max[i] = envelope[0, 2] + pad;
      continue;
    }

    if (lnp >= std::log(envelope[envelope.nrows() - 1, 0])) {
      t_min[i] = envelope[envelope.nrows() - 1, 1] - pad;
      t_max[i] = envelope[envelope.nrows() - 1, 2] + pad;
      continue;
    }

    for (Index j = 1; j < envelope.nrows(); j++) {
      const Numeric x0 = std::log(envelope[j - 1, 0]);
      const Numeric x1 = std::log(envelope[j, 0]);
      if (lnp <= x1) {
        const Numeric f = (lnp - x0) / (x1 - x0);
        t_min[i]        = envelope[j - 1, 1] + f * (envelope[j, 1] - envelope[j - 1, 1]) - pad;
        t_max[i]        = envelope[j - 1, 2] + f * (envelope[j, 2] - envelope[j - 1, 2]) + pad;
        break;
      }
    }
  }
}

Matrix default_temperature_envelope() {
  Matrix out(9, 3);
  out[0, 0] = 0.01;
  out[0, 1] = 130.0;
  out[0, 2] = 360.0;
  out[1, 0] = 0.1;
  out[1, 1] = 120.0;
  out[1, 2] = 300.0;
  out[2, 0] = 1.0;
  out[2, 1] = 120.0;
  out[2, 2] = 260.0;
  out[3, 0] = 10.0;
  out[3, 1] = 160.0;
  out[3, 2] = 300.0;
  out[4, 0] = 100.0;
  out[4, 1] = 155.0;
  out[4, 2] = 325.0;
  out[5, 0] = 1.0e3;
  out[5, 1] = 130.0;
  out[5, 2] = 300.0;
  out[6, 0] = 1.0e4;
  out[6, 1] = 130.0;
  out[6, 2] = 270.0;
  out[7, 0] = 3.0e4;
  out[7, 1] = 140.0;
  out[7, 2] = 290.0;
  out[8, 0] = 1.0e5;
  out[8, 1] = 165.0;
  out[8, 2] = 360.0;
  return out;
}

std::vector<ReferenceTag> prepare_reference(const ArrayOfSpeciesTag&   abs_species,
                                            const SpeciesEnum&         species,
                                            const AbsorptionBands&     abs_bands,
                                            const PredefinedModelData& abs_predef_data,
                                            const CIARecords&          abs_cia_data,
                                            Numeric                    line_cutoff) {
  std::vector<ReferenceTag> tags;

  for (const auto& tag : abs_species) {
    if (tag.Spec() != species) continue;

    switch (tag.Type()) {
      case SpeciesTagType::Plain: {
        const SpeciesIsotope isot = tag.Isotopologue();
        const bool           all  = isot.is_joker();

        ReferenceTag out;
        out.type = ReferenceTag::Type::Lines;

        for (const auto& [key, band] : abs_bands) {
          if (all ? key.isot.spec == species : key.isot == isot) {
            AbsorptionBand copy = band;
            if (line_cutoff > 0.0) {
              copy.cutoff.type  = LineByLineCutoffType::ByLine;
              copy.cutoff.value = line_cutoff;
            }
            out.bands.emplace(key, std::move(copy));
          }
        }

        if (not out.bands.empty()) tags.push_back(std::move(out));
        break;
      }

      case SpeciesTagType::Predefined: {
        const auto isot = tag.Isotopologue();
        if (abs_predef_data.contains(isot)) {
          ReferenceTag out;
          out.type = ReferenceTag::Type::Predefined;
          out.isot = isot;
          tags.push_back(std::move(out));
        }
        break;
      }

      case SpeciesTagType::Cia: {
        const SpeciesEnumPair pair{species, tag.cia_2nd_species};
        if (abs_cia_data.contains(pair)) {
          ReferenceTag out;
          out.type = ReferenceTag::Type::Cia;
          out.pair = pair;
          tags.push_back(std::move(out));
        }
        break;
      }

      case SpeciesTagType::XsecFit:  // A FAX reference is not built from cross-section fits
      case SpeciesTagType::Fax:      break;
    }
  }

  return tags;
}

void reference_xsec(VectorView                       xsec,
                    const SpeciesEnum&               species,
                    const std::vector<ReferenceTag>& tags,
                    const AscendingGrid&             f_grid,
                    const LinemixingEcsData&         abs_ecs_data,
                    const PredefinedModelData&       abs_predef_data,
                    const CIARecords&                abs_cia_data,
                    const AtmPoint&                  atm_point) {
  const Index nf = f_grid.size();
  if (static_cast<Index>(xsec.size()) != nf) arts::user_error("Bad reference cross-section output size");

  Vector absorption(nf, 0.0);

  const JacobianTargets jac_targets{};
  const Vector2         los{180.0, 0.0};

  for (const auto& tag : tags) {
    switch (tag.type) {
      case ReferenceTag::Type::Lines: {
        PropmatVector pm(nf, Propmat{0.0});
        StokvecVector sv(nf, Stokvec{0.0});
        PropmatMatrix dpm(0, nf);
        StokvecMatrix dsv(0, nf);
        lbl::calculate(pm,
                       sv,
                       dpm,
                       dsv,
                       f_grid,
                       Range(0, nf),
                       jac_targets,
                       species,
                       tag.bands,
                       abs_ecs_data,
                       atm_point,
                       los,
                       true);

        for (Index i = 0; i < nf; i++) absorption[i] += pm[i].A();
        break;
      }

      case ReferenceTag::Type::Predefined: {
        const auto it = abs_predef_data.find(tag.isot);
        if (it == abs_predef_data.end()) break;

        PropmatVector pm(nf, Propmat{0.0});
        PropmatMatrix dpm(0, nf);
        Absorption::PredefinedModel::compute(pm, dpm, it->first, f_grid, atm_point, jac_targets, it->second);

        for (Index i = 0; i < nf; i++) absorption[i] += pm[i].A();
        break;
      }

      case ReferenceTag::Type::Cia: {
        const auto it = abs_cia_data.find(tag.pair);
        if (it == abs_cia_data.end()) break;

        Vector cia_xsec(nf);
        it->second.Extract(cia_xsec, f_grid, atm_point.temperature, 0.5, 0);

        // The tag is a unary cross-section, so the collision partner's density
        // remains as a factor
        const Numeric nd      = atm_point.number_density();
        const Numeric vmr_2nd = atm_point[tag.pair.spec2];
        for (Index i = 0; i < nf; i++) absorption[i] += cia_xsec[i] * nd * vmr_2nd;
        break;
      }
    }
  }

  const Numeric nd  = atm_point.number_density(species);
  const Numeric vmr = atm_point[species];
  const Numeric inv = nd > 0.0 ? 1.0 / nd : 0.0;

  for (Index i = 0; i < nf; i++) {
    Numeric x = absorption[i] * inv;

    if (not std::isfinite(x)) x = EPS;
    if (vmr == 0.0) x = 0.0;

    xsec[i] = std::clamp(x, EPS, MAX_XSEC);
  }
}
}  // namespace fax

void xml_io_stream<FaxRecord>::write(std::ostream& os, const FaxRecord& x, bofstream* pbofs, std::string_view name) {
  XMLTag tag(type_name, "name", name);
  tag.add_attribute("version", "1");
  tag.write_to_stream(os);

  xml_write_to_stream(os, String{toString<0>(x.pressure_form)}, pbofs, "pressure form");
  xml_write_to_stream(os, String{toString<0>(x.temperature_form)}, pbofs, "temperature form");
  xml_write_to_stream(os, String{toString<0>(x.combination)}, pbofs, "combination");
  xml_write_to_stream(os, String{toString<0>(x.temperature_variable)}, pbofs, "temperature variable");
  xml_write_to_stream(os, x.ref_pressure, pbofs, "reference pressure [Pa]");
  xml_write_to_stream(os, x.ref_temperature, pbofs, "reference temperature [K]");
  xml_write_to_stream(os, x.ref_vmr, pbofs, "reference VMR");
  xml_write_to_stream(os, x.self_scaling, pbofs, "self scaling");
  xml_write_to_stream(os, x.f_grid, pbofs, "frequency grid [Hz]");
  xml_write_to_stream(os, x.xsec0, pbofs, "xsec at reference [m^2]");
  xml_write_to_stream(os, x.pressure_coefficients, pbofs, "pressure coefficients");
  xml_write_to_stream(os, x.temperature_coefficients, pbofs, "temperature coefficients");
  xml_write_to_stream(os, x.pressure_coefficient_names, pbofs, "pressure coefficient names");
  xml_write_to_stream(os, x.temperature_coefficient_names, pbofs, "temperature coefficient names");
  xml_write_to_stream(os, x.x_p_range, pbofs, "pressure abscissa range");
  xml_write_to_stream(os, x.x_t_range, pbofs, "temperature abscissa range");

  tag.write_to_end_stream(os);
}

void xml_io_stream<FaxRecord>::read(std::istream& is, FaxRecord& x, bifstream* pbifs) {
  XMLTag tag;
  tag.read_from_stream(is);
  tag.check_name(type_name);

  String form;

  xml_read_from_stream(is, form, pbifs);
  x.pressure_form = to<FaxForm>(form);

  xml_read_from_stream(is, form, pbifs);
  x.temperature_form = to<FaxForm>(form);

  xml_read_from_stream(is, form, pbifs);
  x.combination = to<FaxCombination>(form);

  xml_read_from_stream(is, form, pbifs);
  x.temperature_variable = to<FaxTemperatureVariable>(form);

  xml_read_from_stream(is, x.ref_pressure, pbifs);
  xml_read_from_stream(is, x.ref_temperature, pbifs);
  xml_read_from_stream(is, x.ref_vmr, pbifs);
  xml_read_from_stream(is, x.self_scaling, pbifs);
  xml_read_from_stream(is, x.f_grid, pbifs);
  xml_read_from_stream(is, x.xsec0, pbifs);
  xml_read_from_stream(is, x.pressure_coefficients, pbifs);
  xml_read_from_stream(is, x.temperature_coefficients, pbifs);
  xml_read_from_stream(is, x.pressure_coefficient_names, pbifs);
  xml_read_from_stream(is, x.temperature_coefficient_names, pbifs);
  xml_read_from_stream(is, x.x_p_range, pbifs);
  xml_read_from_stream(is, x.x_t_range, pbifs);

  tag.read_from_stream(is);
  tag.check_end_name(type_name);

  x.check();
}
