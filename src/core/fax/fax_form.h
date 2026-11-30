#pragma once

#include <enumsFaxForm.h>
#include <matpack.h>

#include <optional>
#include <vector>

namespace fax {
/** The number of coefficients of a functional form.
 *
 * @param[in] form The form
 */
[[nodiscard]] Index n_coefficients(FaxForm form);

/** The names of the coefficients of a functional form.
 *
 * @param[in] form The form
 */
[[nodiscard]] ArrayOfString coefficient_names(FaxForm form);

/** Evaluate a functional form at many abscissae for many frequencies.
 *
 * @param[in] form The form
 * @param[out] out The values, dimensions: [n_abscissae, n_frequencies]
 * @param[in] x The abscissae
 * @param[in] coeffs The coefficients, dimensions: [n_coefficients(form), n_frequencies]
 */
void evaluate(FaxForm form, MatrixView out, ConstVectorView x, ConstMatrixView coeffs);

/** Evaluate a functional form at one abscissa for many frequencies.
 *
 * @param[in] form The form
 * @param[out] out The values, as long as there are frequencies
 * @param[in] x The abscissa
 * @param[in] coeffs The coefficients, dimensions: [n_coefficients(form), n_frequencies]
 */
void evaluate(FaxForm form, VectorView out, Numeric x, ConstMatrixView coeffs);

/** Fit a functional form to data, independently at every frequency.
 *
 * The objective is the weighted sum of squared residuals, sum_i w_i (f(x_i) - y_i)^2.
 *
 * @param[in] form The form
 * @param[in] x The abscissae
 * @param[in] y The data, dimensions: [n_abscissae, n_frequencies]
 * @param[in] weights The objective weights, dimensions: [n_abscissae, n_frequencies]
 * @param[in] x_ref If set, the fit is constrained so that f(x_ref) = 1
 * @return The coefficients, dimensions: [n_coefficients(form), n_frequencies]
 */
[[nodiscard]] Matrix fit(FaxForm                form,
                         ConstVectorView        x,
                         ConstMatrixView        y,
                         ConstMatrixView        weights,
                         std::optional<Numeric> x_ref = std::nullopt);

/** The least-squares bounds for a refinement started from the given coefficients.
 *
 * @param[in] form The form
 * @param[in] coeffs The coefficients of one frequency
 * @param[out] lower The lower bounds
 * @param[out] upper The upper bounds
 */
void bounds(FaxForm form, ConstVectorView coeffs, VectorView lower, VectorView upper);

/** Scale coefficients so that the form evaluates to *factor* times its old value.
 *
 * @param[in] form The form
 * @param[in,out] coeffs The coefficients, dimensions: [n_coefficients(form), n_frequencies]
 * @param[in] factor The factors, one per frequency
 */
void rescale(FaxForm form, MatrixView coeffs, ConstVectorView factor);

/** Whether the form stays finite over the abscissae, per frequency.
 *
 * @param[in] form The form
 * @param[in] coeffs The coefficients, dimensions: [n_coefficients(form), n_frequencies]
 * @param[in] x The abscissae to check
 */
[[nodiscard]] std::vector<char> is_pole_free(FaxForm form, ConstMatrixView coeffs, ConstVectorView x);

/** Jointly refine a pressure and a temperature form of a product model per frequency.
 *
 * The objective is the relative error of the product of the two factors, so that
 * a factor that runs through zero or a pole anywhere in range can be rejected.
 *
 * @param[in,out] pressure_coeffs The pressure coefficients, dimensions: [n_p, n_frequencies]
 * @param[in,out] temperature_coeffs The temperature coefficients, dimensions: [n_t, n_frequencies]
 * @param[in] pressure_form The pressure form
 * @param[in] temperature_form The temperature form
 * @param[in] x_p The pressure abscissae, one per case
 * @param[in] x_t The temperature abscissae, one per case
 * @param[in] target The data to fit, dimensions: [n_cases, n_frequencies]
 * @param[in] weights The objective weights, dimensions: [n_cases, n_frequencies]
 * @param[in] i_ref The index of the reference case
 */
void refine_joint(MatrixView      pressure_coeffs,
                  MatrixView      temperature_coeffs,
                  FaxForm         pressure_form,
                  FaxForm         temperature_form,
                  ConstVectorView x_p,
                  ConstVectorView x_t,
                  ConstMatrixView target,
                  ConstMatrixView weights,
                  Index           i_ref);
}  // namespace fax
