#pragma once

#include <atm.h>
#include <enumsFaxCombination.h>
#include <enumsFaxForm.h>
#include <enumsFaxTemperatureVariable.h>
#include <lbl.h>
#include <matpack.h>
#include <predef_data.h>
#include <species.h>
#include <species_tags.h>

#include "fax.h"

namespace fax {
/** How to train FAX cross-section models.
 *
 * The defaults are the "atmospheric_nolog" training configuration of the
 * Python FAX reference implementation: stratified sampling of the part of the
 * (p, T) plane the atmosphere occupies, a shifted reciprocal Laurent pressure
 * form, a rational temperature form, and a product combination.
 */
struct TrainingConfig {
  //! The functional form of the pressure abscissa
  FaxForm pressure_form{FaxForm::ShiftedReciprocalLaurent};

  //! The functional form of the temperature abscissa
  FaxForm temperature_form{FaxForm::Rational};

  //! How the two factors are combined
  FaxCombination combination{FaxCombination::Product};

  //! The temperature abscissa
  FaxTemperatureVariable temperature_variable{FaxTemperatureVariable::dT};

  //! The reference pressure [Pa]
  Numeric ref_pressure{1.0e4};

  //! The reference temperature [K]
  Numeric ref_temperature{240.0};

  //! The reference volume mixing ratio, < 0 means the per-species value
  Numeric ref_vmr{-1.0};

  //! The self-broadening scaling, < 0 means the per-species value
  Numeric self_scaling{-1.0};

  //! The reference cross-section below which a frequency is not fitted, < 0 means the relevance floor
  Numeric xsec_floor{-1.0};

  //! The sampled pressure range [Pa]
  Vector2 pressure_range{0.01, 1.1e5};

  //! The number of sampled (pressure, temperature) cases
  Index n_samples{2000};

  //! How pressure strata are spaced: 0 is uniform in log pressure, 1 is uniform in pressure
  Numeric pressure_weight{0.5};

  //! The temperature range at each pressure, as (pressure, T_min, T_max) knots
  Matrix temperature_envelope{};

  //! The seed of the sampling
  Index random_seed{42};

  //! Apply a by-line cutoff at this frequency [Hz], <= 0 disables
  Numeric line_cutoff{750e9};

  //! The number of alternating least-squares iterations
  Index max_iter{4};

  //! The number of frequencies fitted at a time, bounded by *memory_budget*
  Index frequency_chunk{2000};

  //! The working memory budget of one frequency chunk [B]
  Numeric memory_budget{1.0e9};
};

/** The absorption data a FAX reference is computed from. */
struct ReferenceInputs {
  const ArrayOfSpeciesTag&   abs_species;
  const AbsorptionBands&     abs_bands;
  const LinemixingEcsData&   abs_ecs_data;
  const PredefinedModelData& abs_predef_data;
  const CIARecords&          abs_cia_data;
};

/** The species tags in a group that build the reference of one species. */
[[nodiscard]] ArrayOfSpeciesTag species_tags(const ArrayOfSpeciesTag& abs_species, const SpeciesEnum& species);

/** Sample reference atmospheres for one species. */
[[nodiscard]] ArrayOfAtmPoint sample_reference_atmospheres(const SpeciesEnum& species, const TrainingConfig& config);

/** Fit a FAX model for one species. */
[[nodiscard]] FaxRecord fit_species(const SpeciesEnum&     species,
                                    const AscendingGrid&   freq_grid,
                                    const ReferenceInputs& inputs,
                                    const TrainingConfig&  config);
}  // namespace fax
