#include <fax.h>
#include <fax_fit.h>
#include <fax_form.h>
#include <xml_io.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok, const std::string& msg) {
  if (not ok) throw std::runtime_error(msg);
}

void close(Numeric got, Numeric expected, Numeric tol, const std::string& msg) {
  if (not(std::abs(got - expected) <= tol * std::max<Numeric>({1.0, std::abs(got), std::abs(expected)}))) {
    throw std::runtime_error(arts::format("{}: got {}, expected {}", msg, got, expected));
  }
}

void test_evaluation() {
  {
    // x = 3, c = [1.5, -0.25]
    Matrix c(2, 1);
    c[0, 0] = 1.5;
    c[1, 0] = -0.25;
    Vector out(1);
    fax::evaluate(FaxForm::Polynomial, out, 3.0, c);
    close(out[0], 0.75, 1e-14, "polynomial");
  }

  {
    // x = 3, c = [0.3, 2, 0.4]
    Matrix c(3, 1);
    c[0, 0] = 0.3;
    c[1, 0] = 2.0;
    c[2, 0] = 0.4;
    Vector out(1);
    fax::evaluate(FaxForm::ShiftedReciprocalLaurent, out, 3.0, c);
    close(out[0], 1.64554455, 1e-8, "shifted reciprocal Laurent");
  }

  {
    // x = 3, c = [1, 2, 3, 0.1, -0.2]
    Matrix c(5, 1);
    c[0, 0] = 1.0;
    c[1, 0] = 2.0;
    c[2, 0] = 3.0;
    c[3, 0] = 0.1;
    c[4, 0] = -0.2;
    Vector out(1);
    fax::evaluate(FaxForm::Rational, out, 3.0, c);
    close(out[0], -68.0, 1e-14, "rational");
  }

  {
    Matrix c(1, 1, 1.0);
    Vector out(1);
    fax::evaluate(FaxForm::Null, out, 3.0, c);
    close(out[0], 0.0, 1e-14, "null");
  }
}

void test_bounds() {
  Vector c(3, 0.5), lower(3), upper(3);
  fax::bounds(FaxForm::ShiftedReciprocalLaurent, c, lower, upper);
  for (Index i = 0; i < 3; i++) { check(lower[i] == 0.0 and upper[i] == 1.0, "shifted reciprocal Laurent bounds"); }

  Vector c5{1.0, -2.0, 3.0, -0.1, 0.2};
  Vector lb(5), ub(5);
  fax::bounds(FaxForm::Rational, c5, lb, ub);
  check(lb[0] == 0.0 and std::isinf(ub[0]), "rational positive bound");
  check(std::isinf(lb[1]) and ub[1] == 0.0, "rational negative bound");
}

void test_pole_free() {
  Vector x{-2.0, 0.0, 2.0};

  Matrix ok(5, 1, 0.0);
  ok[0, 0] = 1.0;
  ok[4, 0] = 1.0;  // 1 + x^2, no real root
  check(fax::is_pole_free(FaxForm::Rational, ok, x)[0], "pole-free rational");

  Matrix bad(5, 1, 0.0);
  bad[0, 0] = 1.0;
  bad[3, 0] = 2.0;
  bad[4, 0] = 1.0;  // (1 + x)^2, root at x = -1
  check(not fax::is_pole_free(FaxForm::Rational, bad, x)[0], "pole in rational");

  check(fax::is_pole_free(FaxForm::Polynomial, Matrix(2, 1, 1.0), x)[0], "polynomial is pole-free");
}

void test_fit_round_trip(
    FaxForm form, ConstVectorView x, const Matrix& coeffs, std::optional<Numeric> x_ref, Numeric tol) {
  const Index n_cases = x.size();
  const Index n_freq  = coeffs.ncols();

  Matrix y(n_cases, n_freq);
  fax::evaluate(form, y, x, coeffs);

  Matrix weights(n_cases, n_freq, 1.0);
  Matrix fitted = fax::fit(form, x, y, weights, x_ref);

  Matrix model(n_cases, n_freq);
  fax::evaluate(form, model, x, fitted);

  for (Index j = 0; j < n_freq; j++) {
    Numeric ymax = 0.0;
    for (Index i = 0; i < n_cases; i++) ymax = std::max(ymax, std::abs(y[i, j]));
    ymax = std::max(ymax, 1.0);

    for (Index i = 0; i < n_cases; i++) {
      if (std::abs(model[i, j] - y[i, j]) > tol * ymax) {
        throw std::runtime_error(arts::format(
            "{} fit at [{}, {}]: got {}, expected {} (max {})", toString<0>(form), i, j, model[i, j], y[i, j], ymax));
      }
    }
  }
}

void test_fits() {
  {
    Vector x(50);
    for (Index i = 0; i < 50; i++) x[i] = -100.0 + 200.0 * static_cast<Numeric>(i) / 49.0;

    Matrix c(2, 3);
    c[0, 0] = 0.3;
    c[1, 0] = 0.01;
    c[0, 1] = -0.5;
    c[1, 1] = 0.02;
    c[0, 2] = 1.0;
    c[1, 2] = 0.0;

    test_fit_round_trip(FaxForm::Polynomial, x, c, std::nullopt, 1e-10);
  }

  {
    Vector x(80);
    for (Index i = 0; i < 80; i++) x[i] = 1e-2 * std::pow(1e6, static_cast<Numeric>(i) / 79.0);

    Matrix c(3, 3);
    c[0, 0] = 0.3;
    c[1, 0] = 0.0;
    c[2, 0] = 0.2;
    c[0, 1] = 0.7;
    c[1, 1] = 1.0;
    c[2, 1] = 0.0;
    c[0, 2] = 0.1;
    c[1, 2] = 5.0;
    c[2, 2] = 0.8;

    test_fit_round_trip(FaxForm::ShiftedReciprocalLaurent, x, c, std::nullopt, 1e-3);
  }

  {
    // A temperature abscissa with both signs, anchored at the reference
    Vector x(60);
    for (Index i = 0; i < 60; i++) x[i] = -110.0 + 220.0 * static_cast<Numeric>(i) / 59.0;

    Matrix c(5, 2);
    c[0, 0] = 1.0;
    c[1, 0] = 1e-3;
    c[2, 0] = -2e-6;
    c[3, 0] = 1e-4;
    c[4, 0] = -1e-7;
    c[0, 1] = 1.0;
    c[1, 1] = -5e-4;
    c[2, 1] = 2e-6;
    c[3, 1] = -2e-4;
    c[4, 1] = 3e-7;

    test_fit_round_trip(FaxForm::Rational, x, c, Numeric{0.0}, 1e-3);
  }
}

FaxRecord make_record() {
  FaxRecord r;
  r.pressure_form        = FaxForm::ShiftedReciprocalLaurent;
  r.temperature_form     = FaxForm::Rational;
  r.temperature_variable = FaxTemperatureVariable::dT;
  r.ref_pressure         = 1e4;
  r.ref_temperature      = 240.0;
  r.ref_vmr              = 1e-9;
  r.self_scaling         = 4.078;
  r.f_grid               = AscendingGrid{1e11, 2e11, 3e11};
  r.xsec0                = Vector{1e-30, 2e-30, 3e-30};

  r.pressure_coefficients       = Matrix(3, 3, 0.0);
  r.pressure_coefficients[0, 0] = 0.2;
  r.pressure_coefficients[1, 0] = 0.1;
  r.pressure_coefficients[0, 1] = 0.3;
  r.pressure_coefficients[1, 1] = 0.2;
  r.pressure_coefficients[2, 1] = 0.1;
  r.pressure_coefficients[0, 2] = 0.4;
  r.pressure_coefficients[1, 2] = 0.3;
  r.pressure_coefficients[2, 2] = 0.2;

  r.temperature_coefficients = Matrix(5, 3, 0.0);
  for (Index j = 0; j < 3; j++) {
    const auto f                     = static_cast<Numeric>(j);
    r.temperature_coefficients[0, j] = 1.0 + 0.1 * f;
    r.temperature_coefficients[1, j] = 1e-3 * (f + 1.0);
    r.temperature_coefficients[3, j] = 1e-4 * (f + 1.0);
  }

  r.x_p_range = Vector2{0.0, 11.0};
  r.x_t_range = Vector2{-120.0, 120.0};
  r.set_coefficient_names();
  return r;
}

void set_g0(lbl::line& line, const SpeciesEnum& species, Numeric width) {
  line.ls.single_models[species].data[LineShapeModelVariable::G0] =
      lbl::temperature::data(LineShapeModelType::T0, Vector{width});
}

void test_self_broadening_excess() {
  const QuantumIdentifier key{"H2O-161"_isot};
  AbsorptionBands         bands;
  auto&                   band = bands[key];

  const Vector f0{1.0e11, 2.0e11, 3.0e11, 4.0e11, 5.0e11};
  const Vector ratio{2.0, 4.0, 8.0, 16.0, 32.0};
  for (Index i = 0; i < static_cast<Index>(f0.size()); i++) {
    lbl::line line;
    line.f0 = f0[i];
    set_g0(line, "H2O"_spec, ratio[i]);
    set_g0(line, "AIR"_spec, 1.0);
    band.lines.push_back(line);
  }

  close(fax::self_broadening_excess("H2O"_spec, bands, AscendingGrid{1.0e11, 5.0e11}),
        7.0,
        1e-14,
        "median self-broadening excess");

  band.cutoff = {LineByLineCutoffType::ByLine, 0.0};
  close(fax::self_broadening_excess("H2O"_spec, bands, AscendingGrid{1.0e11, 2.0e11}),
        2.0,
        1e-14,
        "self-broadening excess frequency window");

  band.cutoff = {LineByLineCutoffType::ByLine, 1.0e11};
  close(fax::self_broadening_excess("H2O"_spec, bands, AscendingGrid{1.0e11, 2.0e11}),
        3.0,
        1e-14,
        "self-broadening excess line cutoff");

  // A line without an AIR width carries no excess, so it is skipped
  AbsorptionBands no_air;
  lbl::line       line;
  line.f0 = 1.0e11;
  set_g0(line, "H2O"_spec, 2.0);
  no_air[key].lines.push_back(line);
  close(fax::self_broadening_excess("H2O"_spec, no_air, AscendingGrid{0.9e11, 1.1e11}),
        0.0,
        0.0,
        "self-broadening excess without AIR");

  // Bands of another species do not contribute
  lbl::line other_line;
  other_line.f0 = 1.0e11;
  set_g0(other_line, "H2O"_spec, 1.0e6);
  set_g0(other_line, "AIR"_spec, 1.0);
  bands[QuantumIdentifier{"CO2-626"_isot}].lines.push_back(other_line);
  close(fax::self_broadening_excess("H2O"_spec, bands, AscendingGrid{1.0e11, 2.0e11}),
        3.0,
        1e-14,
        "self-broadening excess ignores other species");
}

void test_sampling() {
  fax::TrainingConfig cfg;
  cfg.n_samples            = 200;
  cfg.temperature_envelope = fax::default_temperature_envelope();

  const auto atm = fax::sample_reference_atmospheres("O3"_spec, cfg);
  check(atm.size() >= 200, "sampled too few cases");

  bool has_reference = false;
  for (const auto& point : atm) {
    check(point.pressure >= cfg.pressure_range[0] and point.pressure <= cfg.pressure_range[1],
          "sampled pressure outside the range");
    check(point.temperature >= 120.0 and point.temperature <= 360.0, "sampled temperature outside the envelope");
    check(point["O3"_spec] == fax::reference_vmr("O3"_spec), "sampled the wrong volume mixing ratio");
    if (point.pressure == cfg.ref_pressure and point.temperature == cfg.ref_temperature) has_reference = true;
  }
  check(has_reference, "the reference state is missing from the samples");

  const auto again = fax::sample_reference_atmospheres("O3"_spec, cfg);
  check(again.size() == atm.size(), "sampling is not deterministic");
  for (Index i = 0; i < static_cast<Index>(atm.size()); i++) {
    check(again[i].pressure == atm[i].pressure and again[i].temperature == atm[i].temperature,
          "sampling is not deterministic");
  }
}

void test_xml_round_trip() {
  const FaxRecord original = make_record();
  original.check();

  const auto path = std::filesystem::temp_directory_path() / "arts-test-fax-record.xml";
  xml_write_to_file(path.string(), original, FileType::ascii, 0);

  FaxRecord read;
  xml_read_from_file_base(path.string(), read);
  std::filesystem::remove(path);

  check(read.equal(original), "XML round-trip changed the record");

  Vector a(3), b(3);
  original.xsec_from_x(a, 1.3, -10.0);
  read.xsec_from_x(b, 1.3, -10.0);
  for (Index i = 0; i < 3; i++) check(a[i] == b[i], "XML round-trip changed the evaluation");
}

void test_record_evaluation() {
  FaxRecord r = make_record();

  check(std::abs(r.pressure_abscissa(1e4, 1e-9) - 1.0) < 1e-12, "pressure abscissa at reference");
  check(r.temperature_abscissa(240.0) == 0.0, "temperature abscissa at reference");

  // Out-of-range abscissae hold the boundary value, they do not extrapolate
  Vector a(3), b(3);
  r.xsec_from_x(a, -1.0, 1e6);
  r.xsec_from_x(b, r.x_p_range[0], r.x_t_range[1]);
  for (Index i = 0; i < 3; i++) check(a[i] == b[i], "abscissa clipping");

  for (Numeric p : {0.1, 1.0, 100.0, 1e4, 1e5}) {
    for (Numeric t : {120.0, 240.0, 360.0}) {
      const Vector x = r.xsec(p, t, 1e-3);
      for (Index i = 0; i < static_cast<Index>(x.size()); i++) {
        check(std::isfinite(x[i]) and x[i] >= 0.0, "cross-section is not finite or negative");
      }
    }
  }
}
}  // namespace

int main() {
  try {
    test_evaluation();
    test_bounds();
    test_pole_free();
    test_fits();
    test_self_broadening_excess();
    test_sampling();
    test_xml_round_trip();
    test_record_evaluation();
    std::cout << "All FAX tests passed\n";
  } catch (std::exception& e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
