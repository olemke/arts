#include "fax_fit.h"

#include <arts_omp.h>
#include <debug.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <utility>

#include "fax_form.h"

namespace fax {
namespace {
std::array<SpeciesEnum, 8> background_species() {
  return {"N2"_spec, "O2"_spec, "CO2"_spec, "H2O"_spec, "CH4"_spec, "N2O"_spec, "CFC11"_spec, "CFC12"_spec};
}

/*! The near-square (n_p, n_T) defaults of a total sample count */
std::pair<Index, Index> default_grid_shape(Index n_samples) {
  const Index n_p = std::max<Index>(2, static_cast<Index>(std::sqrt(static_cast<Numeric>(n_samples))));
  const Index n_T =
      std::max<Index>(2, static_cast<Index>(std::ceil(static_cast<Numeric>(n_samples) / static_cast<Numeric>(n_p))));
  return {n_p, n_T};
}

/*! Grid sizes maximizing the used samples under the sample budget */
std::pair<Index, Index> resolve_grid_shape_max(Index n_samples) {
  auto [best_p, best_T] = default_grid_shape(n_samples);

  if (best_p * best_T > n_samples) best_T = std::max<Index>(1, n_samples / best_p);

  Index       best_product = best_p * best_T;
  const Index root         = static_cast<Index>(std::sqrt(static_cast<Numeric>(n_samples)));

  for (Index p = std::max<Index>(1, root - 4); p < root + 5; p++) {
    const Index T = std::max<Index>(1, n_samples / p);
    if (p * T > best_product) {
      best_p       = p;
      best_T       = T;
      best_product = p * T;
    }
  }

  return {best_p, best_T};
}

bool close_to(const Numeric& a, const Numeric& b) {
  return std::abs(a - b) <= 1e-8 + 1e-5 * std::max(std::abs(a), std::abs(b));
}

/*! Fit the coefficients of one frequency chunk, writing into the record's columns */
void fit_chunk(FaxRecord&            rec,
               ConstMatrixView       reference,
               ConstVectorView       x_p,
               ConstVectorView       x_t,
               Index                 ibeg,
               Index                 i_ref,
               Numeric               xsec_floor,
               const TrainingConfig& config) {
  const Index n_cases = reference.nrows();
  const Index n_freq  = reference.ncols();

  const Index n_p = rec.pressure_coefficients.nrows();
  const Index n_t = rec.temperature_coefficients.nrows();

  // The log model is additive in the logarithm of the relative cross-section
  Matrix target(n_cases, n_freq);
  for (Index j = 0; j < n_freq; j++) {
    const Numeric xsec0 = rec.xsec0[ibeg + j];
    for (Index i = 0; i < n_cases; i++) {
      target[i, j] = reference[i, j] / xsec0;
      if (config.combination == FaxCombination::Log) target[i, j] = std::log(target[i, j]);
    }
  }

  Matrix weights(n_cases, n_freq, 0.0);
  if (config.combination == FaxCombination::Product) {
    for (Index j = 0; j < n_freq; j++) {
      const Numeric keep_above = xsec_floor / rec.xsec0[ibeg + j];
      for (Index i = 0; i < n_cases; i++) {
        if (target[i, j] > keep_above) {
          const Numeric w = 1.0 / target[i, j];
          weights[i, j]   = w * w;
        }
      }
    }
  } else {
    const Numeric log_floor = std::log(xsec_floor);
    for (Index j = 0; j < n_freq; j++) {
      const Numeric keep_above = log_floor - std::log(rec.xsec0[ibeg + j]);
      for (Index i = 0; i < n_cases; i++) {
        if (target[i, j] > keep_above) weights[i, j] = 1.0;
      }
    }
  }

  Matrix pressure_coeffs(n_p, n_freq, 0.0);
  Matrix temperature_coeffs(n_t, n_freq, 0.0);

  if (config.combination == FaxCombination::Product) {
    Matrix p_pred(n_cases, n_freq, 1.0);
    Vector prev_rss(n_freq, std::numeric_limits<Numeric>::infinity());

    for (Index iter = 0; iter < std::max<Index>(1, config.max_iter); iter++) {
      Matrix ratio(n_cases, n_freq), scaled_weights(n_cases, n_freq), t_pred(n_cases, n_freq);

      // Fit T given P
      for (Index j = 0; j < n_freq; j++) {
        for (Index i = 0; i < n_cases; i++) {
          ratio[i, j]          = target[i, j] / p_pred[i, j];
          scaled_weights[i, j] = p_pred[i, j] * p_pred[i, j] * weights[i, j];
        }
      }
      temperature_coeffs = fit(config.temperature_form, x_t, ratio, scaled_weights, x_t[i_ref]);
      evaluate(config.temperature_form, t_pred, x_t, temperature_coeffs);
      for (Index j = 0; j < n_freq; j++) {
        for (Index i = 0; i < n_cases; i++) t_pred[i, j] = std::max(t_pred[i, j], 1e-12);
      }

      // Fit P given T
      for (Index j = 0; j < n_freq; j++) {
        for (Index i = 0; i < n_cases; i++) {
          ratio[i, j]          = target[i, j] / t_pred[i, j];
          scaled_weights[i, j] = t_pred[i, j] * t_pred[i, j] * weights[i, j];
        }
      }
      pressure_coeffs = fit(config.pressure_form, x_p, ratio, scaled_weights, x_p[i_ref]);
      evaluate(config.pressure_form, p_pred, x_p, pressure_coeffs);
      for (Index j = 0; j < n_freq; j++) {
        for (Index i = 0; i < n_cases; i++) p_pred[i, j] = std::max(p_pred[i, j], 1e-12);
      }

      Vector rss(n_freq, 0.0);
      for (Index j = 0; j < n_freq; j++) {
        for (Index i = 0; i < n_cases; i++) {
          const Numeric d  = p_pred[i, j] * t_pred[i, j] - target[i, j];
          rss[j]          += weights[i, j] * d * d;
        }
      }

      bool converged = iter > 0;
      for (Index j = 0; j < n_freq; j++) {
        if (not(prev_rss[j] - rss[j] < 1e-10 * prev_rss[j])) converged = false;
      }
      prev_rss = rss;

      if (converged) break;
    }

    // The alternating fit leaves a bias because the two factors are not fitted jointly
    refine_joint(pressure_coeffs,
                 temperature_coeffs,
                 config.pressure_form,
                 config.temperature_form,
                 x_p,
                 x_t,
                 target,
                 weights,
                 i_ref);
  } else {
    Matrix residual(n_cases, n_freq), p_pred(n_cases, n_freq, 0.0), t_pred(n_cases, n_freq, 0.0);
    Vector prev_rss(n_freq, std::numeric_limits<Numeric>::infinity());

    for (Index iter = 0; iter < std::max<Index>(1, config.max_iter); iter++) {
      for (Index j = 0; j < n_freq; j++) {
        for (Index i = 0; i < n_cases; i++) residual[i, j] = target[i, j] - p_pred[i, j];
      }
      temperature_coeffs = fit(config.temperature_form, x_t, residual, weights);
      evaluate(config.temperature_form, t_pred, x_t, temperature_coeffs);

      for (Index j = 0; j < n_freq; j++) {
        for (Index i = 0; i < n_cases; i++) residual[i, j] = target[i, j] - t_pred[i, j];
      }
      pressure_coeffs = fit(config.pressure_form, x_p, residual, weights);
      evaluate(config.pressure_form, p_pred, x_p, pressure_coeffs);

      Vector rss(n_freq, 0.0);
      for (Index j = 0; j < n_freq; j++) {
        for (Index i = 0; i < n_cases; i++) {
          const Numeric d  = target[i, j] - p_pred[i, j] - t_pred[i, j];
          rss[j]          += weights[i, j] * d * d;
        }
      }

      bool converged = iter > 0;
      for (Index j = 0; j < n_freq; j++) {
        if (not(prev_rss[j] - rss[j] < 1e-10 * prev_rss[j])) converged = false;
      }
      prev_rss = rss;

      if (converged) break;
    }
  }

  // Frequencies that cannot carry optical depth are not worth fitting
  std::vector<char> dead(n_freq, 0);
  for (Index j = 0; j < n_freq; j++) {
    Numeric max_xsec = 0.0;
    for (Index i = 0; i < n_cases; i++) max_xsec = std::max(max_xsec, reference[i, j]);
    dead[j] = max_xsec < xsec_floor;
  }

  for (Index j = 0; j < n_freq; j++) {
    const Index ifreq = ibeg + j;
    for (Index i = 0; i < n_p; i++) rec.pressure_coefficients[i, ifreq] = pressure_coeffs[i, j];
    for (Index i = 0; i < n_t; i++) rec.temperature_coefficients[i, ifreq] = temperature_coeffs[i, j];

    if (dead[j]) {
      rec.xsec0[ifreq] = 0.0;
      for (Index i = 0; i < n_t; i++) rec.temperature_coefficients[i, ifreq] = 0.0;
    }
  }
}
}  // namespace

ArrayOfSpeciesTag species_tags(const ArrayOfSpeciesTag& abs_species, const SpeciesEnum& species) {
  ArrayOfSpeciesTag out;
  for (const auto& tag : abs_species) {
    if (tag.Spec() == species and tag.Type() != SpeciesTagType::Fax and tag.Type() != SpeciesTagType::XsecFit)
      out.push_back(tag);
  }
  return out;
}

ArrayOfAtmPoint sample_reference_atmospheres(const SpeciesEnum& species, const TrainingConfig& config) {
  const Numeric p_min = config.pressure_range[0];
  const Numeric p_max = config.pressure_range[1];

  if (not(std::isfinite(p_min) and std::isfinite(p_max) and p_min > 0.0 and p_max > p_min))
    arts::user_error("Bad sampling pressure range: {:B,}", config.pressure_range);

  if (config.n_samples < 1) arts::user_error("Need at least one sample, got {}", config.n_samples);

  const Numeric ref_vmr = config.ref_vmr >= 0.0 ? config.ref_vmr : reference_vmr(species);
  const auto [n_p, n_T] = resolve_grid_shape_max(config.n_samples);
  const Numeric k       = config.pressure_weight;

  // Pressure strata, in the space the strata are uniform in
  Vector edges(n_p + 1);
  for (Index i = 0; i <= n_p; i++) {
    const Numeric f = static_cast<Numeric>(i) / static_cast<Numeric>(n_p);
    if (k <= 0.0) {
      edges[i] = std::log(p_min) + f * (std::log(p_max) - std::log(p_min));
    } else {
      edges[i] = std::pow(p_min, k) + f * (std::pow(p_max, k) - std::pow(p_min, k));
    }
  }

  const auto to_pressure = [k](Numeric u) { return k <= 0.0 ? std::exp(u) : std::pow(u, 1.0 / k); };

  Vector frac_edges(n_T + 1);
  for (Index i = 0; i <= n_T; i++) frac_edges[i] = static_cast<Numeric>(i) / static_cast<Numeric>(n_T);

  std::mt19937_64                         rng(static_cast<std::mt19937_64::result_type>(config.random_seed));
  std::uniform_real_distribution<Numeric> uniform(0.0, 1.0);

  std::vector<Vector> drawn(n_T, Vector(n_p));
  std::vector<Vector> frac(n_p, Vector(n_T));

  for (Index it = 0; it < n_T; it++) {
    for (Index ip = 0; ip < n_p; ip++) { drawn[it][ip] = edges[ip] + uniform(rng) * (edges[ip + 1] - edges[ip]); }
  }

  for (Index ip = 0; ip < n_p; ip++) {
    for (Index it = 0; it < n_T; it++) {
      frac[ip][it] = frac_edges[it] + uniform(rng) * (frac_edges[it + 1] - frac_edges[it]);
    }
  }

  const Index n_cases = n_p * n_T;
  Vector      pressure(n_cases), temperature(n_cases);
  for (Index ip = 0; ip < n_p; ip++) {
    for (Index it = 0; it < n_T; it++) {
      const Index idx  = ip * n_T + it;
      pressure[idx]    = to_pressure(drawn[it][ip]);
      temperature[idx] = frac[ip][it];  // temporarily the within-stratum fraction
    }
  }

  Vector t_min(n_cases), t_max(n_cases);
  atmospheric_temperature_range(t_min, t_max, pressure, config.temperature_envelope);
  for (Index i = 0; i < n_cases; i++) { temperature[i] = t_min[i] + temperature[i] * (t_max[i] - t_min[i]); }

  // The reference state must be one of the cases
  bool has_reference = false;
  for (Index i = 0; i < n_cases; i++) {
    if (close_to(pressure[i], config.ref_pressure) and close_to(temperature[i], config.ref_temperature)) {
      has_reference = true;
      break;
    }
  }

  ArrayOfAtmPoint atm_profile;
  atm_profile.reserve(n_cases + (has_reference ? 0 : 1));

  const auto add_point = [&](Numeric p, Numeric t) {
    AtmPoint point;
    point.pressure    = p;
    point.temperature = t;
    for (const auto& spec : background_species()) {
      if (spec != species) point[spec] = default_vmr(spec);
    }
    point[species] = ref_vmr;
    atm_profile.push_back(std::move(point));
  };

  for (Index i = 0; i < n_cases; i++) add_point(pressure[i], temperature[i]);
  if (not has_reference) add_point(config.ref_pressure, config.ref_temperature);

  return atm_profile;
}

FaxRecord fit_species(const SpeciesEnum&     species,
                      const AscendingGrid&   freq_grid,
                      const ReferenceInputs& inputs,
                      const TrainingConfig&  config) {
  FaxRecord rec;
  rec.pressure_form        = config.pressure_form;
  rec.temperature_form     = config.temperature_form;
  rec.combination          = config.combination;
  rec.temperature_variable = config.temperature_variable;
  rec.ref_pressure         = config.ref_pressure;
  rec.ref_temperature      = config.ref_temperature;
  rec.ref_vmr              = config.ref_vmr >= 0.0 ? config.ref_vmr : reference_vmr(species);
  rec.self_scaling         = config.self_scaling >= 0.0 ? config.self_scaling : self_scaling(species);
  rec.f_grid               = freq_grid;
  rec.set_coefficient_names();

  const Numeric xsec_floor = config.xsec_floor > 0.0 ? config.xsec_floor : xsec_relevance_floor(species);

  const std::vector<ReferenceTag> prepared = prepare_reference(
      inputs.abs_species, species, inputs.abs_bands, inputs.abs_predef_data, inputs.abs_cia_data, config.line_cutoff);
  if (prepared.empty()) arts::user_error("No absorption tags for species {}", species);

  const ArrayOfAtmPoint atm_profile = sample_reference_atmospheres(species, config);
  const Index           n_cases     = atm_profile.size();

  Index i_ref = -1;
  for (Index i = 0; i < n_cases; i++) {
    if (atm_profile[i].pressure == rec.ref_pressure and atm_profile[i].temperature == rec.ref_temperature) {
      i_ref = i;
      break;
    }
  }
  if (i_ref < 0) arts::user_error("The reference state is missing from the sampled cases");

  const Index nf  = freq_grid.size();
  const Index n_p = n_coefficients(rec.pressure_form);
  const Index n_t = n_coefficients(rec.temperature_form);

  rec.xsec0                    = Vector(nf, 0.0);
  rec.pressure_coefficients    = Matrix(n_p, nf, 0.0);
  rec.temperature_coefficients = Matrix(n_t, nf, 0.0);

  Vector x_p(n_cases), x_t(n_cases);
  for (Index i = 0; i < n_cases; i++) {
    x_p[i] = rec.pressure_abscissa(atm_profile[i].pressure, atm_profile[i][species]);
    x_t[i] = rec.temperature_abscissa(atm_profile[i].temperature);
  }

  Index chunk = std::max<Index>(1, config.frequency_chunk);
  if (config.memory_budget > 0.0) {
    const Index by_memory = static_cast<Index>(config.memory_budget /
                                               (static_cast<Numeric>(std::max<Index>(1, n_cases)) * sizeof(Numeric)));
    chunk                 = std::min(chunk, std::max<Index>(1, by_memory));
  }
  chunk = std::min(chunk, nf);

  for (Index ibeg = 0; ibeg < nf; ibeg += chunk) {
    const Index nc = std::min(chunk, nf - ibeg);

    Vector fvec(nc);
    for (Index j = 0; j < nc; j++) fvec[j] = rec.f_grid[ibeg + j];
    const AscendingGrid f_chunk(std::move(fvec));

    Matrix      reference(n_cases, nc, 0.0);
    std::string error;

#pragma omp parallel for schedule(dynamic) if (not arts_omp_in_parallel() and n_cases > 1)
    for (Index i = 0; i < n_cases; i++) {
      try {
        Vector xsec(nc);
        reference_xsec(xsec,
                       species,
                       prepared,
                       f_chunk,
                       inputs.abs_ecs_data,
                       inputs.abs_predef_data,
                       inputs.abs_cia_data,
                       atm_profile[i]);
        for (Index j = 0; j < nc; j++) reference[i, j] = xsec[j];
      } catch (std::exception& e) {
#pragma omp critical
        if (error.empty()) error = e.what();
      }
    }

    if (not error.empty()) throw std::runtime_error(error);

    for (Index j = 0; j < nc; j++) rec.xsec0[ibeg + j] = reference[i_ref, j];

    fit_chunk(rec, reference, x_p, x_t, ibeg, i_ref, xsec_floor, config);
  }

  Numeric xp_min = std::numeric_limits<Numeric>::infinity();
  Numeric xp_max = -std::numeric_limits<Numeric>::infinity();
  Numeric xt_min = std::numeric_limits<Numeric>::infinity();
  Numeric xt_max = -std::numeric_limits<Numeric>::infinity();
  for (Index i = 0; i < n_cases; i++) {
    xp_min = std::min(xp_min, x_p[i]);
    xp_max = std::max(xp_max, x_p[i]);
    xt_min = std::min(xt_min, x_t[i]);
    xt_max = std::max(xt_max, x_t[i]);
  }

  // Self-broadening raises the effective pressure above anything in the reference
  const Numeric excess = column_vmr(species) * rec.self_scaling;
  if (rec.combination == FaxCombination::Product) {
    rec.x_p_range = Vector2{xp_min, xp_max * (1.0 + excess)};
  } else {
    rec.x_p_range = Vector2{xp_min, xp_max + std::log1p(excess)};
  }
  rec.x_t_range = Vector2{xt_min, xt_max};

  rec.check();
  return rec;
}
}  // namespace fax
