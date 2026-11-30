#include <debug.h>
#include <fax.h>
#include <fax_fit.h>
#include <jacobian.h>
#include <workspace.h>
#include <xml_io.h>

#include <algorithm>
#include <set>

namespace {
/*! Linearly interpolate a cross-section from the model's own grid onto another grid
 *
 * Points outside the model grid are zero, matching how cross-section data is
 * treated elsewhere.
 */
void interpolate_frequency(VectorView           out,
                           const AscendingGrid& f_model,
                           ConstVectorView      xsec,
                           const AscendingGrid& f_out) {
  out = 0.0;

  for (Index i = 0; i < static_cast<Index>(f_out.size()); i++) {
    const Numeric f = f_out[i];
    if (f < f_model.front() or f > f_model.back()) continue;

    const Index j =
        static_cast<Index>(std::distance(f_model.begin(), std::lower_bound(f_model.begin(), f_model.end(), f)));
    if (f_model[j] == f) {
      out[i] = xsec[j];
    } else if (j == 0) {
      out[i] = xsec[0];
    } else {
      const Numeric w = (f - f_model[j - 1]) / (f_model[j] - f_model[j - 1]);
      out[i]          = xsec[j - 1] + w * (xsec[j] - xsec[j - 1]);
    }
  }
}
}  // namespace

void abs_fax_dataInit(FaxRecords& abs_fax_data) try {
  ARTS_TIME_REPORT

  abs_fax_data.clear();
}
ARTS_METHOD_ERROR_CATCH

void abs_fax_dataReadSpeciesSplitCatalog(FaxRecords&              abs_fax_data,
                                         const ArrayOfSpeciesTag& abs_species,
                                         const String&            basename,
                                         const Index&             ignore_missing_) try {
  ARTS_TIME_REPORT

  abs_fax_data.clear();

  const bool ignore_missing = static_cast<bool>(ignore_missing_);

  std::set<SpeciesEnum> unique_species;
  for (const auto& sp : abs_species) {
    if (sp.Type() == SpeciesTagType::Fax) unique_species.insert(sp.Spec());
  }

  String tmpbasename = basename;
  if (basename.length() and basename.back() != '/') tmpbasename += '.';

  for (const auto& species : unique_species) {
    FaxRecord record;
    String    filename = arts::format("{}{}-FAX.xml", tmpbasename, species);

    if (not find_xml_file_existence(filename)) {
      if (ignore_missing) continue;
      arts::user_error("File {} not found", filename);
    }

    xml_read_from_file_base(filename, record);
    abs_fax_data[species] = std::move(record);
  }
}
ARTS_METHOD_ERROR_CATCH

void abs_fax_dataSaveSplit(const FaxRecords& abs_fax_data, const String& dir) try {
  ARTS_TIME_REPORT

  const auto path = std::filesystem::path(dir.c_str());
  if (not std::filesystem::exists(path)) std::filesystem::create_directories(path);

  for (const auto& [species, record] : abs_fax_data) {
    const auto filename = path / arts::format("{}-FAX.xml", species);
    xml_write_to_file(filename.string(), record, FileType::ascii, 0);
  }
}
ARTS_METHOD_ERROR_CATCH

void abs_fax_dataTrain(FaxRecords&                abs_fax_data,
                       const ArrayOfSpeciesTag&   abs_species,
                       const AscendingGrid&       freq_grid,
                       const AbsorptionBands&     abs_bands,
                       const LinemixingEcsData&   abs_ecs_data,
                       const PredefinedModelData& abs_predef_data,
                       const CIARecords&          abs_cia_data,
                       const SpeciesEnum&         species,
                       const Vector2&             pressure_range,
                       const Index&               n_samples,
                       const Numeric&             pressure_weight,
                       const Matrix&              temperature_envelope,
                       const Index&               random_seed,
                       const Numeric&             ref_pressure,
                       const Numeric&             ref_temperature,
                       const Numeric&             ref_vmr_,
                       const Numeric&             self_scaling_,
                       const Numeric&             xsec_floor_,
                       const String&              pressure_form,
                       const String&              temperature_form,
                       const String&              combination,
                       const String&              temperature_variable,
                       const Numeric&             line_cutoff,
                       const Index&               max_iter,
                       const Index&               frequency_chunk,
                       const Numeric&             memory_budget,
                       const String&              basename) try {
  ARTS_TIME_REPORT

  if (freq_grid.empty()) arts::user_error("The frequency grid is empty");

  fax::TrainingConfig config;
  config.pressure_form        = to<FaxForm>(pressure_form);
  config.temperature_form     = to<FaxForm>(temperature_form);
  config.combination          = to<FaxCombination>(combination);
  config.temperature_variable = to<FaxTemperatureVariable>(temperature_variable);
  config.ref_pressure         = ref_pressure;
  config.ref_temperature      = ref_temperature;
  config.ref_vmr              = ref_vmr_;
  config.self_scaling         = self_scaling_;
  config.xsec_floor           = xsec_floor_;
  config.pressure_range       = pressure_range;
  config.n_samples            = n_samples;
  config.pressure_weight      = pressure_weight;
  config.temperature_envelope =
      temperature_envelope.nrows() > 0 ? temperature_envelope : fax::default_temperature_envelope();
  config.random_seed     = random_seed;
  config.line_cutoff     = line_cutoff;
  config.max_iter        = max_iter;
  config.frequency_chunk = frequency_chunk;
  config.memory_budget   = memory_budget;

  if (config.temperature_envelope.ncols() < 3)
    arts::user_error("The temperature envelope must have three columns, (pressure, T_min, T_max)");

  std::set<SpeciesEnum> unique_species;
  if (species == SpeciesEnum::Bath) {
    for (const auto& tag : abs_species) {
      if (tag.Type() != SpeciesTagType::Fax and tag.Type() != SpeciesTagType::XsecFit)
        unique_species.insert(tag.Spec());
    }
  } else {
    unique_species.insert(species);
  }

  if (unique_species.empty()) arts::user_error("No species to train FAX models for");

  const fax::ReferenceInputs inputs{abs_species, abs_bands, abs_ecs_data, abs_predef_data, abs_cia_data};

  for (const auto& spec : unique_species) {
    if (fax::species_tags(abs_species, spec).empty())
      arts::user_error("No absorption tags to build a reference for species {}", spec);

    abs_fax_data[spec] = fax::fit_species(spec, freq_grid, inputs, config);
  }

  if (not basename.empty()) {
    String dir = basename;
    if (dir.back() != '/') dir += '/';
    dir += "fax/";
    abs_fax_dataSaveSplit(abs_fax_data, dir);
  }
}
ARTS_METHOD_ERROR_CATCH

void spectral_propmatAddFax(SpectralPropmat&       spectral_propmat_,
                            const SpeciesEnum&     select_species,
                            const JacobianTargets& jac_targets,
                            const AscendingGrid&   freq_grid,
                            const AtmPoint&        atm_point,
                            const FaxRecords&      abs_fax_data,
                            const Numeric&         force_p,
                            const Numeric&         force_t) try {
  ARTS_TIME_REPORT

  PropmatVector& spectral_propmat     = spectral_propmat_.K;
  PropmatMatrix& spectral_propmat_jac = spectral_propmat_.dK;

  const auto end = jac_targets.atm.end();
  const auto freq_jac =
      std::array{jac_targets.find(AtmKey::wind_u), jac_targets.find(AtmKey::wind_v), jac_targets.find(AtmKey::wind_w)};
  const auto    temp_jac    = jac_targets.find(AtmKey::t);
  const bool    do_freq_jac = stdr::any_of(freq_jac, [end](auto& x) { return x != end; });
  const bool    do_temp_jac = temp_jac != end;
  const Numeric df          = freq_jac[0] != end   ? freq_jac[0]->d
                              : freq_jac[1] != end ? freq_jac[1]->d
                              : freq_jac[2] != end ? freq_jac[2]->d
                                                   : 0.0;
  const Numeric dt          = do_temp_jac ? temp_jac->d : 0.0;

  AscendingGrid freq_grid_shifted = freq_grid;
  if (do_freq_jac) {
    Vector shifted     = freq_grid.vec();
    shifted           += df;
    freq_grid_shifted  = std::move(shifted);
  }

  const Numeric current_p = force_p < 0.0 ? atm_point.pressure : force_p;
  const Numeric current_t = force_t < 0.0 ? atm_point.temperature : force_t;

  for (const auto& [species, record] : abs_fax_data) {
    if (select_species != "AIR"_spec and select_species != SpeciesEnum::Bath and species != select_species) continue;

    const Numeric vmr = atm_point[species];
    const Numeric nd  = atm_point.number_density(species);

    const Vector xsec = record.xsec(current_p, current_t, vmr);

    Vector xsec_freq(freq_grid.size());
    interpolate_frequency(xsec_freq, record.f_grid, xsec, freq_grid);

    Vector xsec_freq_temperature;
    if (do_temp_jac) {
      const Vector xsec_dt = record.xsec(current_p, current_t + dt, vmr);
      xsec_freq_temperature.resize(freq_grid.size());
      interpolate_frequency(xsec_freq_temperature, record.f_grid, xsec_dt, freq_grid);
    }

    Vector xsec_freq_shifted;
    if (do_freq_jac) {
      const Vector xsec_df = record.xsec(current_p, current_t, vmr);
      xsec_freq_shifted.resize(freq_grid.size());
      interpolate_frequency(xsec_freq_shifted, record.f_grid, xsec_df, freq_grid_shifted);
    }

    for (Index f = 0; f < static_cast<Index>(freq_grid.size()); f++) {
      spectral_propmat[f].A() += xsec_freq[f] * nd;

      if (do_temp_jac) {
        const auto iq                    = temp_jac->target_pos;
        spectral_propmat_jac[iq, f].A() += (xsec_freq_temperature[f] - xsec_freq[f]) / dt * nd;
      }

      for (const auto& j : freq_jac) {
        if (j != end) {
          const auto iq                    = j->target_pos;
          spectral_propmat_jac[iq, f].A() += (xsec_freq_shifted[f] - xsec_freq[f]) * nd / df;
        }
      }
    }

    if (const auto j = jac_targets.find(species); j != end) {
      const auto iq = j->target_pos;

      // The cross-section itself depends on the volume mixing ratio through self-broadening
      const Numeric dv      = std::max(std::abs(vmr), 1e-12) * 1e-6;
      const Numeric dv_used = vmr + dv;
      const Vector  xsec_dv = record.xsec(current_p, current_t, dv_used);

      Vector xsec_freq_dv(freq_grid.size());
      interpolate_frequency(xsec_freq_dv, record.f_grid, xsec_dv, freq_grid);

      const Numeric nd_total = atm_point.number_density();
      const Numeric nd_dv    = nd_total * dv_used;

      for (Index f = 0; f < static_cast<Index>(freq_grid.size()); f++) {
        spectral_propmat_jac[iq, f].A() += (xsec_freq_dv[f] * nd_dv - xsec_freq[f] * nd) / dv;
      }
    }
  }
}
ARTS_METHOD_ERROR_CATCH
