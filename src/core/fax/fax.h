#pragma once

#include <atm.h>
#include <enumsFaxForm.h>
#include <enumsFaxTemperatureVariable.h>
#include <lbl.h>
#include <matpack.h>
#include <species.h>
#include <species_tags.h>
#include <xml.h>

#include <unordered_map>
#include <vector>

/** A single FAX cross-section model of one species.
 *
 * FAX models a gas absorption cross-section as a small closed-form function of
 * pressure and temperature at every frequency of a fixed grid.  One record
 * holds the coefficients of all frequencies of one species.  See
 * :doc:`concept.absorption.fax` for the equations.
 */
struct FaxRecord {
  //! The functional form of the pressure abscissa
  FaxForm pressure_form{FaxForm::ShiftedReciprocalLaurent};

  //! The functional form of the temperature abscissa
  FaxForm temperature_form{FaxForm::Rational};

  //! The temperature abscissa
  FaxTemperatureVariable temperature_variable{FaxTemperatureVariable::dT};

  //! The reference pressure [Pa]
  Numeric ref_pressure{1e4};

  //! The reference temperature [K]
  Numeric ref_temperature{240.0};

  //! The reference volume mixing ratio the model was trained at
  Numeric ref_vmr{1e-9};

  //! The self-broadening scaling of the pressure abscissa
  Numeric self_scaling{0.0};

  //! The frequency grid of the coefficients [Hz]
  AscendingGrid f_grid{};

  //! The cross-section at the reference state [m^2 per molecule]
  Vector xsec0{};

  //! The pressure form coefficients, dimensions: [n_pressure_coefficients, n_frequencies]
  Matrix pressure_coefficients{};

  //! The temperature form coefficients, dimensions: [n_temperature_coefficients, n_frequencies]
  Matrix temperature_coefficients{};

  //! The names of the pressure form coefficients
  ArrayOfString pressure_coefficient_names{};

  //! The names of the temperature form coefficients
  ArrayOfString temperature_coefficient_names{};

  //! The abscissa range the pressure form was fitted on
  Vector2 x_p_range{NAN, NAN};

  //! The abscissa range the temperature form was fitted on
  Vector2 x_t_range{NAN, NAN};

  //! The pressure abscissa at a pressure and volume mixing ratio
  [[nodiscard]] Numeric pressure_abscissa(Numeric pressure, Numeric vmr) const;

  //! The temperature abscissa at a temperature
  [[nodiscard]] Numeric temperature_abscissa(Numeric temperature) const;

  //! Cross-sections from abscissae, out must be as long as *f_grid*
  void xsec_from_x(VectorView out, Numeric x_p, Numeric x_t) const;

  //! Cross-sections at a pressure, temperature and volume mixing ratio
  void xsec(VectorView out, Numeric pressure, Numeric temperature, Numeric vmr) const;

  //! Cross-sections at a pressure, temperature and volume mixing ratio
  [[nodiscard]] Vector xsec(Numeric pressure, Numeric temperature, Numeric vmr) const;

  //! Cross-sections from abscissae, out must be as long as *f_grid*
  [[nodiscard]] Vector xsec_from_x(Numeric x_p, Numeric x_t) const;

  //! Whether the record is internally consistent
  void check() const;

  //! Whether two records hold the same model
  [[nodiscard]] bool equal(const FaxRecord& other) const;

  //! Fill the coefficient names from the forms
  void set_coefficient_names();
};

/** A map of species to their FAX cross-section model. */
using FaxRecords = std::unordered_map<SpeciesEnum, FaxRecord>;

namespace fax {
//! The number of coefficients of a form
[[nodiscard]] Index n_coefficients(FaxForm form);

//! The names of the coefficients of a form
[[nodiscard]] ArrayOfString coefficient_names(FaxForm form);

//! One contributor to a reference cross-section, prepared once per species
struct ReferenceTag {
  //! The line absorption of the tag
  AbsorptionBands bands{};
};

/*! Prepare the contributors of a species' reference cross-section.
 *
 * Only plain tags contribute, with the line absorption of their isotopologue.
 * The bands are collected here, once, rather than for every reference case.
 *
 * @param[in] abs_species The species tags
 * @param[in] species The species the cross-section is per molecule of
 * @param[in] abs_bands The line-by-line bands
 */
[[nodiscard]] std::vector<ReferenceTag> prepare_reference(const ArrayOfSpeciesTag& abs_species,
                                                          const SpeciesEnum&       species,
                                                          const AbsorptionBands&   abs_bands);

/*! Compute reference cross-sections at one atmospheric point.
 *
 * @param[out] xsec Cross-sections [m^2 per molecule], as long as *f_grid*
 * @param[in] species The species the cross-section is per molecule of
 * @param[in] tags The prepared contributors, see *prepare_reference*
 * @param[in] f_grid The frequency grid
 * @param[in] abs_ecs_data The error-corrected sudden data
 * @param[in] atm_point The atmospheric point
 */
void reference_xsec(VectorView                       xsec,
                    const SpeciesEnum&               species,
                    const std::vector<ReferenceTag>& tags,
                    const AscendingGrid&             f_grid,
                    const LinemixingEcsData&         abs_ecs_data,
                    const AtmPoint&                  atm_point);

//! Typical atmospheric volume mixing ratios of the background species of a reference atmosphere
[[nodiscard]] Numeric default_vmr(const SpeciesEnum& species);

//! The volume mixing ratio a species' FAX model is referenced at
[[nodiscard]] Numeric reference_vmr(const SpeciesEnum& species);

/*! The self-broadening excess of a species' pressure abscissa
 *
 * The median of ``gamma_self / gamma_air - 1`` over the species' catalogue
 * lines, using the G0 coefficients at the catalogue reference temperature.
 * Only lines centred within *freq_grid* extended by their band's line cutoff
 * are used.  Returns 0 when no line has both widths.
 *
 * @param[in] species The species
 * @param[in] abs_bands The catalogue bands
 * @param[in] freq_grid The frequency grid the model is trained on
 */
[[nodiscard]] Numeric self_broadening_excess(const SpeciesEnum&     species,
                                             const AbsorptionBands& abs_bands,
                                             const AscendingGrid&   freq_grid);

//! The representative maximum column-mean volume mixing ratio of a species
[[nodiscard]] Numeric column_vmr(const SpeciesEnum& species);

/*! The cross-section below which a species cannot reach a column optical depth.
 *
 * Reference values below this carry no optical depth but span many e-folds in
 * log space, so they are not worth fitting.
 *
 * @param[in] species The species
 * @param[in] tau_min The smallest column optical depth of interest
 */
[[nodiscard]] Numeric xsec_relevance_floor(const SpeciesEnum& species, Numeric tau_min = 1e-6);

//! The temperature range the atmosphere occupies at a pressure, in log-pressure interpolated knots
void atmospheric_temperature_range(
    VectorView t_min, VectorView t_max, ConstVectorView pressure, ConstMatrixView envelope, Numeric pad = 0.0);

//! The default temperature envelope of the training sampling
[[nodiscard]] Matrix default_temperature_envelope();
}  // namespace fax

template <> struct std::formatter<FaxRecord> {
  format_tags tags;

  [[nodiscard]] constexpr auto& inner_fmt() { return *this; }
  [[nodiscard]] constexpr auto& inner_fmt() const { return *this; }

  constexpr std::format_parse_context::iterator parse(std::format_parse_context& ctx) {
    return parse_format_tags(tags, ctx);
  }

  template <class FmtContext> FmtContext::iterator format(const FaxRecord& v, FmtContext& ctx) const {
    tags.format(ctx,
                "pressure form: "sv,
                toString<0>(v.pressure_form),
                "\ntemperature form: "sv,
                toString<0>(v.temperature_form),
                "\ntemperature variable: "sv,
                toString<0>(v.temperature_variable),
                "\nreference pressure: "sv,
                v.ref_pressure,
                " Pa\nreference temperature: "sv,
                v.ref_temperature,
                " K\nreference VMR: "sv,
                v.ref_vmr,
                "\nself scaling: "sv,
                v.self_scaling,
                "\nfrequency grid [Hz]: "sv,
                v.f_grid,
                "\nxsec at reference [m^2]: "sv,
                v.xsec0,
                "\npressure coefficients:\n"sv,
                v.pressure_coefficients,
                "\ntemperature coefficients:\n"sv,
                v.temperature_coefficients,
                "\npressure abscissa range: "sv,
                v.x_p_range,
                "\ntemperature abscissa range: "sv,
                v.x_t_range);
    return ctx.out();
  }
};

template <> struct xml_io_stream<FaxRecord> {
  static constexpr std::string_view type_name = "FaxRecord"sv;

  static void write(std::ostream& os, const FaxRecord& x, bofstream* pbofs = nullptr, std::string_view name = ""sv);

  static void read(std::istream& is, FaxRecord& x, bifstream* pbifs = nullptr);
};
