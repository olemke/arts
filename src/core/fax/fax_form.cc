#include "fax_form.h"

#include <arts_omp.h>
#include <debug.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <unsupported/Eigen/NNLS>
#include <utility>
#include <vector>

namespace fax {
namespace {
//! Keeps a reweighting division finite
constexpr Numeric FIT_EPS = 1e-300;

//! The largest number of coefficients any supported form has
constexpr Index MAX_COEFFS = 5;

//! The number of coefficients that scale the value of a form when rescaled
Index n_scaled_coefficients(FaxForm form) {
  switch (form) {
    case FaxForm::Null:                     return 0;
    case FaxForm::Rational:                 return 3;
    case FaxForm::Polynomial:
    case FaxForm::ShiftedReciprocalLaurent: return n_coefficients(form);
  }
  return 0;
}

//! The denominator of the rational form
Numeric eval_den(const Numeric* c, Numeric x) {
  Numeric den = 1.0 + x * (c[3] + x * c[4]);
  if (std::abs(den) < 1e-12) den = std::copysign(1e-12, den);
  return den;
}

/*! One evaluation of a form
 *
 * @param[in] form The form
 * @param[in] x The abscissa
 * @param[in] c The coefficients, n_coefficients(form) long
 */
Numeric eval_one(FaxForm form, Numeric x, const Numeric* c) {
  switch (form) {
    case FaxForm::Polynomial:               return c[0] + c[1] * x;
    case FaxForm::ShiftedReciprocalLaurent: {
      const Numeric shift = c[1];
      const Numeric w     = std::max(x + shift, 1e-30) / (1.0 + shift);
      const Numeric q     = c[0] / w + (1.0 - c[0]) * w;
      return c[2] * x + (1.0 - c[2]) / q;
    }
    case FaxForm::Rational: return (c[0] + x * (c[1] + x * c[2])) / eval_den(c, x);
    case FaxForm::Null:     return 0.0;
  }
  return NAN;
}

/*! One evaluation of a form and its derivatives
 *
 * @param[in] form The form
 * @param[in] x The abscissa
 * @param[in] c The coefficients, n_coefficients(form) long
 * @param[out] df The derivatives, n_coefficients(form) long
 */
Numeric eval_one(FaxForm form, Numeric x, const Numeric* c, Numeric* df) {
  switch (form) {
    case FaxForm::Polynomial:
      df[0] = 1.0;
      df[1] = x;
      return c[0] + c[1] * x;
    case FaxForm::ShiftedReciprocalLaurent: {
      const Numeric shift = c[1];
      const Numeric w     = std::max(x + shift, 1e-30) / (1.0 + shift);
      const Numeric q     = c[0] / w + (1.0 - c[0]) * w;

      df[0] = (1.0 - c[2]) * (w - 1.0 / w) / (q * q);

      // dq/dshift = (-c0/w^2 + 1 - c0) dw/dshift, dw/dshift = (1 - x)/(1 + shift)^2
      const Numeric dq = (-c[0] / (w * w) + (1.0 - c[0])) * (1.0 - x) / ((1.0 + shift) * (1.0 + shift));
      df[1]            = -(1.0 - c[2]) * dq / (q * q);

      df[2] = x - 1.0 / q;
      return c[2] * x + (1.0 - c[2]) / q;
    }
    case FaxForm::Rational: {
      const Numeric x2  = x * x;
      const Numeric num = c[0] + x * c[1] + x2 * c[2];
      const Numeric den = eval_den(c, x);
      df[0]             = 1.0 / den;
      df[1]             = x / den;
      df[2]             = x2 / den;
      df[3]             = -num * x / (den * den);
      df[4]             = -num * x2 / (den * den);
      return num / den;
    }
    case FaxForm::Null: df[0] = 0.0; return 0.0;
  }
  for (Index i = 0; i < MAX_COEFFS; i++) df[i] = NAN;
  return NAN;
}

//! Weighted least squares, minimizing sum_i w_i (A p - b)_i^2
Eigen::VectorXd lsq(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, const Eigen::VectorXd& w) {
  const Eigen::VectorXd s  = w.cwiseMax(0.0).cwiseSqrt();
  const Eigen::MatrixXd As = A.array().colwise() * s.array();
  const Eigen::VectorXd bs = b.array() * s.array();
  return As.colPivHouseholderQr().solve(bs);
}

/*! A residual problem for the damped Gauss-Newton minimizer */
template <class Model> struct FormResidual {
  const Model&    model;
  Eigen::VectorXd operator()(const Eigen::VectorXd& p) const { return model.residual(p); }
  Eigen::MatrixXd jacobian(const Eigen::VectorXd& p) const { return model.jacobian(p); }
};

//! Reweighted residuals for an iteratively reweighted soft-L1 fit
template <class Model> struct SoftL1Residual {
  const Model&    model;
  Eigen::VectorXd weight;

  Eigen::VectorXd operator()(const Eigen::VectorXd& p) const {
    return Eigen::VectorXd{model(p).array() * weight.array()};
  }

  Eigen::MatrixXd jacobian(const Eigen::VectorXd& p) const {
    return Eigen::MatrixXd{model.jacobian(p).array().colwise() * weight.array()};
  }
};

/*! Minimize a residual in a box
 *
 * A damped Gauss-Newton method, projected onto the box, is enough for the small
 * per-frequency problems here.
 */
template <class Model> std::pair<Eigen::VectorXd, Numeric> bounded_lm(const Model&           model,
                                                                      Eigen::VectorXd        x,
                                                                      const Eigen::VectorXd& lower,
                                                                      const Eigen::VectorXd& upper,
                                                                      Index                  max_iter = 200,
                                                                      Numeric                xtol     = 1e-10) {
  Eigen::VectorXd r      = model(x);
  Numeric         cost   = r.squaredNorm();
  Numeric         lambda = 1e-3;

  for (Index it = 0; it < max_iter; it++) {
    const Eigen::MatrixXd J = model.jacobian(x);
    const Eigen::VectorXd g = J.transpose() * r;
    const Eigen::MatrixXd H = J.transpose() * J;
    const Eigen::VectorXd d = H.diagonal().cwiseAbs().cwiseMax(1e-30);

    bool            accepted = false;
    Eigen::VectorXd dx       = Eigen::VectorXd::Zero(x.size());
    for (Index k = 0; k < 25; k++) {
      Eigen::MatrixXd A  = H;
      A.diagonal()      += lambda * d;
      dx                 = A.ldlt().solve(-g);
      if (not dx.allFinite()) {
        lambda *= 10.0;
        continue;
      }

      const Eigen::VectorXd trial = (x + dx).cwiseMax(lower).cwiseMin(upper);
      Eigen::VectorXd       rt    = model(trial);
      const Numeric         ct    = rt.squaredNorm();
      if (ct < cost) {
        x        = trial;
        r        = rt;
        cost     = ct;
        lambda   = std::max(lambda / 3.0, 1e-12);
        accepted = true;
        break;
      }
      lambda *= 5.0;
    }

    if (not accepted) break;
    if (dx.norm() <= xtol * (x.norm() + xtol)) break;
  }

  return {x, cost};
}

/*! Bounded fit with an iteratively reweighted approximation of SciPy's soft-L1 loss */
template <class Model> std::pair<Eigen::VectorXd, Numeric> soft_l1_fit(const Model&           model,
                                                                       Eigen::VectorXd        start,
                                                                       const Eigen::VectorXd& lower,
                                                                       const Eigen::VectorXd& upper,
                                                                       Index                  n_outer  = 3,
                                                                       Index                  max_iter = 200) {
  auto [x, cost] = bounded_lm(model, start, lower, upper, max_iter);

  for (Index i = 1; i < n_outer; i++) {
    const Eigen::VectorXd r = model(x);
    SoftL1Residual<Model> weighted{model, (1.0 + r.array().square()).pow(-0.25)};
    auto [nx, ncost] = bounded_lm(weighted, x, lower, upper, max_iter);
    if (not(ncost < cost)) break;
    x    = nx;
    cost = ncost;
  }

  return {x, cost};
}

void clip_to_bounds(Eigen::VectorXd& x, const Eigen::VectorXd& lower, const Eigen::VectorXd& upper) {
  for (Eigen::Index i = 0; i < x.size(); i++) x[i] = std::clamp(x[i], lower[i], upper[i]);
}

//! The rational model in the scaled abscissa space used by the fit
struct RationalFit {
  Eigen::MatrixXd Vn;       //! [n_cases, n_a]
  Eigen::MatrixXd Vd;       //! [n_cases, n_b]
  Eigen::VectorXd y;        //! [n_cases]
  Eigen::VectorXd w;        //! [n_cases]
  Eigen::VectorXd vn_ref;   //! [n_a]
  Eigen::VectorXd vd_ref;   //! [n_b]
  Eigen::VectorXd b_scale;  //! [n_b]
  Numeric         regularization{1e-2};
  Index           n_a{3};
  Index           n_b{2};
  bool            anchored{false};

  [[nodiscard]] Index n_params() const { return n_a + n_b - (anchored ? 1 : 0); }

  [[nodiscard]] Eigen::VectorXd expand(const Eigen::VectorXd& p) const {
    Eigen::VectorXd out(n_a + n_b);
    if (not anchored) {
      out.head(n_a) = p.head(n_a);
      out.tail(n_b) = p.tail(n_b);
    } else {
      const Eigen::VectorXd a_rest = p.head(n_a - 1);
      const Eigen::VectorXd b      = p.tail(n_b);
      out[0]                       = (1.0 + vd_ref.dot(b) - vn_ref.tail(n_a - 1).dot(a_rest)) / vn_ref[0];
      out.segment(1, n_a - 1)      = a_rest;
      out.tail(n_b)                = b;
    }
    return out;
  }

  [[nodiscard]] Eigen::ArrayXd denominator(const Eigen::VectorXd& c) const {
    Eigen::ArrayXd den = (Vd * c.tail(n_b)).array() + 1.0;
    for (Eigen::Index i = 0; i < den.size(); i++) {
      if (std::abs(den[i]) < 1e-12) den[i] = std::copysign(1e-12, den[i]);
    }
    return den;
  }

  [[nodiscard]] Eigen::VectorXd residual(const Eigen::VectorXd& p) const {
    const Eigen::VectorXd c     = expand(p);
    const Eigen::ArrayXd  den   = denominator(c);
    const Eigen::ArrayXd  model = (Vn * c.head(n_a)).array() / den;

    Eigen::VectorXd r(y.size() + n_b);
    r.head(y.size()) = (model - y.array()) * w.array();
    r.tail(n_b)      = std::sqrt(regularization) * c.tail(n_b).array() * b_scale.array();
    return r;
  }

  [[nodiscard]] Eigen::MatrixXd jacobian(const Eigen::VectorXd& p) const {
    const Eigen::VectorXd c   = expand(p);
    const Eigen::ArrayXd  den = denominator(c);
    const Eigen::ArrayXd  f   = (Vn * c.head(n_a)).array() / den;

    Eigen::MatrixXd df(Vn.rows(), n_a + n_b);
    for (Index i = 0; i < n_a; i++) df.col(i) = Vn.col(i).array() / den;
    for (Index i = 0; i < n_b; i++) df.col(n_a + i) = -f * Vd.col(i).array() / den;

    Eigen::MatrixXd J(Vn.rows() + n_b, n_params());
    if (not anchored) {
      J.topRows(Vn.rows()) = df;
    } else {
      // a0 depends on the free parameters through the anchor f(x_ref) = 1
      Eigen::VectorXd d_a0_dp = Eigen::VectorXd::Zero(n_params());
      for (Index i = 0; i < n_a - 1; i++) d_a0_dp[i] = -vn_ref[i + 1] / vn_ref[0];
      for (Index i = 0; i < n_b; i++) d_a0_dp[n_a - 1 + i] = vd_ref[i] / vn_ref[0];

      Eigen::MatrixXd Jfit = df.col(0) * d_a0_dp.transpose();
      for (Index i = 0; i < n_a - 1; i++) Jfit.col(i) += df.col(i + 1);
      for (Index i = 0; i < n_b; i++) Jfit.col(n_a - 1 + i) += df.col(n_a + i);
      J.topRows(Vn.rows()) = Jfit;
    }

    J.topRows(Vn.rows()) = J.topRows(Vn.rows()).array().colwise() * w.array();
    J.bottomRows(n_b).setZero();
    for (Index i = 0; i < n_b; i++) { J(Vn.rows() + i, n_params() - n_b + i) = std::sqrt(regularization) * b_scale[i]; }
    return J;
  }
};

//! Residual of the shifted reciprocal Laurent form at one frequency
struct SRLFit {
  Eigen::VectorXd x;
  Eigen::VectorXd y;
  Eigen::VectorXd w;

  [[nodiscard]] Eigen::VectorXd residual(const Eigen::VectorXd& p) const {
    Eigen::VectorXd r(x.size());
    for (Eigen::Index i = 0; i < x.size(); i++) {
      r[i] = w[i] * (eval_one(FaxForm::ShiftedReciprocalLaurent, x[i], p.data()) - y[i]);
    }
    return r;
  }

  [[nodiscard]] Eigen::MatrixXd jacobian(const Eigen::VectorXd& p) const {
    Eigen::MatrixXd J(x.size(), 3);
    Numeric         df[MAX_COEFFS];
    for (Eigen::Index i = 0; i < x.size(); i++) {
      eval_one(FaxForm::ShiftedReciprocalLaurent, x[i], p.data(), df);
      for (Index j = 0; j < 3; j++) J(i, j) = w[i] * df[j];
    }
    return J;
  }
};

//! Joint product residual over both forms
struct JointFit {
  Eigen::VectorXd x_p;
  Eigen::VectorXd x_t;
  Eigen::VectorXd y;
  Eigen::VectorXd w;
  FaxForm         pressure_form{FaxForm::ShiftedReciprocalLaurent};
  FaxForm         temperature_form{FaxForm::Rational};
  Index           n_p{3};
  Index           n_t{5};
  Index           i_ref{0};

  [[nodiscard]] Index n_params() const { return n_p + n_t; }

  [[nodiscard]] Eigen::VectorXd residual(const Eigen::VectorXd& par) const {
    const Index     n = x_p.size();
    Eigen::VectorXd r(n);

    const Numeric p_ref  = eval_one(pressure_form, x_p[i_ref], par.data());
    const Numeric t_ref  = eval_one(temperature_form, x_t[i_ref], par.data() + n_p);
    const Numeric anchor = p_ref * t_ref;

    for (Index i = 0; i < n; i++) {
      const Numeric p = eval_one(pressure_form, x_p[i], par.data());
      const Numeric t = eval_one(temperature_form, x_t[i], par.data() + n_p);
      r[i]            = w[i] * (p * t / anchor / y[i] - 1.0);
    }
    return r;
  }

  [[nodiscard]] Eigen::MatrixXd jacobian(const Eigen::VectorXd& par) const {
    const Index     n = x_p.size();
    Eigen::MatrixXd J(n, n_params());
    Numeric         dp[MAX_COEFFS], dt[MAX_COEFFS];

    const Numeric p_ref = eval_one(pressure_form, x_p[i_ref], par.data(), dp);
    const Numeric t_ref = eval_one(temperature_form, x_t[i_ref], par.data() + n_p, dt);

    Eigen::VectorXd d_anchor = Eigen::VectorXd::Zero(n_params());
    for (Index j = 0; j < n_p; j++) d_anchor[j] = dp[j] * t_ref;
    for (Index j = 0; j < n_t; j++) d_anchor[n_p + j] = p_ref * dt[j];

    const Numeric anchor = p_ref * t_ref;

    for (Index i = 0; i < n; i++) {
      const Numeric p     = eval_one(pressure_form, x_p[i], par.data(), dp);
      const Numeric t     = eval_one(temperature_form, x_t[i], par.data() + n_p, dt);
      const Numeric model = p * t / anchor;

      for (Index j = 0; j < n_p; j++) {
        const Numeric d_model = (dp[j] * t) / anchor - model * d_anchor[j] / anchor;
        J(i, j)               = w[i] * d_model / y[i];
      }
      for (Index j = 0; j < n_t; j++) {
        const Numeric d_model = (p * dt[j]) / anchor - model * d_anchor[n_p + j] / anchor;
        J(i, n_p + j)         = w[i] * d_model / y[i];
      }
    }
    return J;
  }
};

//! The pole-free check used by the rational fit, over an interval
bool rational_is_pole_free(const Numeric* c, Numeric lo, Numeric hi) {
  Numeric best = std::min(eval_den(c, lo), eval_den(c, hi));

  if (c[4] != 0.0) {
    const Numeric x = -c[3] / (2.0 * c[4]);
    if (lo < x and x < hi) best = std::min(best, eval_den(c, x));
  }

  return best >= 0.1;
}
}  // namespace

Index n_coefficients(FaxForm form) {
  switch (form) {
    case FaxForm::Polynomial:               return 2;
    case FaxForm::ShiftedReciprocalLaurent: return 3;
    case FaxForm::Rational:                 return 5;
    case FaxForm::Null:                     return 1;
  }
  return 0;
}

ArrayOfString coefficient_names(FaxForm form) {
  switch (form) {
    case FaxForm::Polynomial:               return {"p0", "p1"};
    case FaxForm::ShiftedReciprocalLaurent: return {"c0", "shift", "lin"};
    case FaxForm::Rational:                 return {"rn0", "rn1", "rn2", "rd1", "rd2"};
    case FaxForm::Null:                     return {"_dummy"};
  }
  return {};
}

void evaluate(FaxForm form, MatrixView out, ConstVectorView x, ConstMatrixView coeffs) {
  const Index n_cases = x.size();
  const Index n_freq  = coeffs.ncols();

  if (out.nrows() != n_cases or out.ncols() != n_freq)
    arts::user_error(R"(Bad output shape for {:s} evaluation
  Got:      [{}, {}]
  Expected: [{}, {}]
)",
                     toString<0>(form),
                     out.nrows(),
                     out.ncols(),
                     n_cases,
                     n_freq);

  const Index n = n_coefficients(form);
  if (coeffs.nrows() != n)
    arts::user_error(R"(Bad coefficient count for {:s}
  Got:      {}
  Expected: {}
)",
                     toString<0>(form),
                     coeffs.nrows(),
                     n);

  std::vector<Numeric> c(n);
  for (Index ifreq = 0; ifreq < n_freq; ifreq++) {
    for (Index i = 0; i < n; i++) c[i] = coeffs[i, ifreq];
    for (Index i = 0; i < n_cases; i++) out[i, ifreq] = eval_one(form, x[i], c.data());
  }
}

void evaluate(FaxForm form, VectorView out, Numeric x, ConstMatrixView coeffs) {
  const Index n_freq = coeffs.ncols();
  if (static_cast<Index>(out.size()) != n_freq)
    arts::user_error(R"(Bad output size for {:s} evaluation
  Got:      {}
  Expected: {}
)",
                     toString<0>(form),
                     out.size(),
                     n_freq);

  const Index          n = n_coefficients(form);
  std::vector<Numeric> c(n);
  for (Index ifreq = 0; ifreq < n_freq; ifreq++) {
    for (Index i = 0; i < n; i++) c[i] = coeffs[i, ifreq];
    out[ifreq] = eval_one(form, x, c.data());
  }
}

Matrix fit(FaxForm form, ConstVectorView x, ConstMatrixView y, ConstMatrixView weights, std::optional<Numeric> x_ref) {
  const Index n_cases = x.size();
  const Index n_freq  = y.ncols();
  const Index n       = n_coefficients(form);

  if (y.nrows() != n_cases or weights.nrows() != n_cases or weights.ncols() != n_freq)
    arts::user_error("Bad fit dimensions");

  Matrix out(n, n_freq, 0.0);

  switch (form) {
    case FaxForm::Null: return out;

    case FaxForm::Polynomial: {
      Eigen::MatrixXd V(n_cases, 2);
      for (Index i = 0; i < n_cases; i++) {
        V(i, 0) = 1.0;
        V(i, 1) = x[i];
      }
#pragma omp parallel for schedule(dynamic) if (not arts_omp_in_parallel() and n_freq > 1)
      for (Index ifreq = 0; ifreq < n_freq; ifreq++) {
        Eigen::VectorXd b(n_cases), w(n_cases);
        for (Index i = 0; i < n_cases; i++) {
          b[i] = y[i, ifreq];
          w[i] = weights[i, ifreq];
        }
        const Eigen::VectorXd c = lsq(V, b, w);
        for (Index i = 0; i < 2; i++) out[i, ifreq] = c[i];
      }
      return out;
    }

    case FaxForm::ShiftedReciprocalLaurent: {
      // A frequency with no usable samples keeps P(x) = x
      for (Index ifreq = 0; ifreq < n_freq; ifreq++) out[2, ifreq] = 1.0;

      Numeric xmin = std::numeric_limits<Numeric>::infinity();
      for (Index i = 0; i < n_cases; i++) xmin = std::min(xmin, x[i]);
      xmin = std::max(xmin, 1e-30);

      constexpr Index      n_breaks = 10;
      std::vector<Numeric> shifts(n_breaks);
      for (Index i = 0; i < n_breaks; i++) {
        shifts[i] = xmin * std::pow(1.0 / xmin, static_cast<Numeric>(i) / (n_breaks - 1));
      }

      const Eigen::VectorXd lower = Eigen::VectorXd::Zero(3);
      const Eigen::VectorXd upper = Eigen::VectorXd::Ones(3);

#pragma omp parallel for schedule(dynamic) if (not arts_omp_in_parallel() and n_freq > 1)
      for (Index ifreq = 0; ifreq < n_freq; ifreq++) {
        SRLFit model;
        model.x.resize(n_cases);
        model.y.resize(n_cases);
        model.w.resize(n_cases);

        Index n_used = 0;
        for (Index i = 0; i < n_cases; i++) {
          const Numeric yi     = y[i, ifreq];
          const bool    usable = std::isfinite(yi) and yi > 0.0;
          model.x[i]           = x[i];
          model.y[i]           = usable ? yi : 1.0;
          model.w[i]           = usable ? std::sqrt(std::max(weights[i, ifreq], 0.0)) : 0.0;
          if (model.w[i] > 0.0) n_used++;
        }
        if (n_used < 5) continue;

        struct Seed {
          Numeric         cost;
          Eigen::VectorXd start;
        };
        std::vector<Seed> seeds;
        seeds.reserve(n_breaks);

        const Eigen::VectorXd b = model.y.cwiseInverse();
        Eigen::MatrixXd       terms(n_cases, 2);
        Eigen::VectorXd       q = Eigen::VectorXd::Ones(n_cases);

        for (const Numeric shift : shifts) {
          for (Index i = 0; i < n_cases; i++) {
            const Numeric w = (model.x[i] + shift) / (1.0 + shift);
            terms(i, 0)     = 1.0 / w;
            terms(i, 1)     = w;
          }

          Eigen::VectorXd seed = Eigen::VectorXd::Zero(2);
          bool            ok   = false;
          for (Index r = 0; r < 3; r++) {
            Eigen::VectorXd row(n_cases);
            for (Index i = 0; i < n_cases; i++) { row[i] = model.w[i] / std::max(std::abs(q[i]), FIT_EPS); }

            const Eigen::MatrixXd A = terms.array().colwise() * row.array();
            const Eigen::VectorXd z = b.array() * row.array();

            Eigen::NNLS<Eigen::MatrixXd> nnls(A);
            seed = nnls.solve(z);
            ok   = nnls.info() == Eigen::Success;
            if (not ok) break;

            for (Index i = 0; i < n_cases; i++) { q[i] = terms(i, 0) * seed[0] + terms(i, 1) * seed[1]; }
          }
          if (not ok or not(seed.sum() > 0.0)) continue;

          Eigen::VectorXd start(3);
          start[0] = seed[0] / seed.sum();
          start[1] = shift;
          start[2] = 0.0;
          clip_to_bounds(start, lower, upper);

          seeds.push_back({model.residual(start).squaredNorm(), start});
        }

        std::sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) { return a.cost < b.cost; });

        Numeric         best_cost = std::numeric_limits<Numeric>::infinity();
        Eigen::VectorXd best      = Eigen::VectorXd::Zero(3);
        bool            have_best = false;

        for (Index s = 0; s < std::min<Index>(3, seeds.size()); s++) {
          FormResidual<SRLFit> resid{model};
          auto [par, cost] = bounded_lm(resid, seeds[s].start, lower, upper);
          if (cost < best_cost) {
            best_cost = cost;
            best      = par;
            have_best = true;
          }
        }

        if (have_best) {
          for (Index i = 0; i < 3; i++) out[i, ifreq] = best[i];
        }
      }
      return out;
    }

    case FaxForm::Rational: {
      constexpr Index n_a = 3;
      constexpr Index n_b = 2;

      const Numeric x_min    = *std::min_element(x.begin(), x.end());
      const Numeric x_max    = *std::max_element(x.begin(), x.end());
      const Numeric x_absmax = std::max({std::abs(x_min), std::abs(x_max), 1e-12});

      const Numeric margin = 0.05 * (x_max - x_min);
      Vector        x_check(512);
      for (Index i = 0; i < 512; i++) {
        x_check[i] = (x_min - margin + (x_max - x_min + 2.0 * margin) * static_cast<Numeric>(i) / 511.0) / x_absmax;
      }

      const bool    anchored = x_ref.has_value();
      const Numeric ref      = (anchored ? *x_ref : 0.0) / x_absmax;

      Eigen::VectorXd vn_ref(n_a), vd_ref(n_b);
      {
        Numeric xr = 1.0;
        for (Index i = 0; i < n_a; i++) {
          vn_ref[i]  = xr;
          xr        *= ref;
        }
        xr = ref;
        for (Index i = 0; i < n_b; i++) {
          vd_ref[i]  = xr;
          xr        *= ref;
        }
      }

      const Numeric b_bound = (1.0 - 0.1) / n_b;

#pragma omp parallel for schedule(dynamic) if (not arts_omp_in_parallel() and n_freq > 1)
      for (Index ifreq = 0; ifreq < n_freq; ifreq++) {
        RationalFit model;
        model.n_a            = n_a;
        model.n_b            = n_b;
        model.anchored       = anchored;
        model.regularization = 1e-2;
        model.b_scale        = Eigen::VectorXd::Ones(n_b);
        model.vn_ref         = vn_ref;
        model.vd_ref         = vd_ref;
        model.y.resize(n_cases);
        model.w.resize(n_cases);
        model.Vn.resize(n_cases, n_a);
        model.Vd.resize(n_cases, n_b);

        bool  all_finite = true;
        Index n_used     = 0;
        for (Index i = 0; i < n_cases; i++) {
          const Numeric yi = y[i, ifreq];
          all_finite       = all_finite and std::isfinite(yi);
          model.y[i]       = yi;
          model.w[i]       = std::sqrt(std::max(weights[i, ifreq], 0.0));
          if (model.w[i] > 0.0) n_used++;

          const Numeric xs = x[i] / x_absmax;
          Numeric       xp = 1.0;
          for (Index j = 0; j < n_a; j++) {
            model.Vn(i, j)  = xp;
            xp             *= xs;
          }
          xp = xs;
          for (Index j = 0; j < n_b; j++) {
            model.Vd(i, j)  = xp;
            xp             *= xs;
          }
        }

        const Index n_params = model.n_params();
        if (not all_finite or n_used < n_params + 1) continue;

        Eigen::VectorXd x0 = Eigen::VectorXd::Zero(n_params);
        {
          // Start from the linear fit of the used samples
          Numeric sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, cnt = 0.0;
          for (Index i = 0; i < n_cases; i++) {
            if (model.w[i] <= 0.0) continue;
            sx  += x[i];
            sy  += model.y[i];
            sxx += x[i] * x[i];
            sxy += x[i] * model.y[i];
            cnt += 1.0;
          }
          Numeric       slope = 0.0, intercept = sy / std::max(cnt, 1.0);
          const Numeric det = cnt * sxx - sx * sx;
          if (det != 0.0) {
            slope     = (cnt * sxy - sx * sy) / det;
            intercept = (sy - slope * sx) / cnt;
          }
          if (not anchored) {
            x0[0] = intercept;
            x0[1] = slope;
          } else if (n_a > 1) {
            x0[0] = slope;
          }
        }

        Eigen::VectorXd lower = Eigen::VectorXd::Constant(n_params, -std::numeric_limits<Numeric>::infinity());
        Eigen::VectorXd upper = Eigen::VectorXd::Constant(n_params, std::numeric_limits<Numeric>::infinity());

        FormResidual<RationalFit> resid{model};
        auto [par, cost] = soft_l1_fit(resid, x0, lower, upper, 3, 100);
        (void)cost;

        Eigen::VectorXd coef          = model.expand(par);
        Numeric         c[MAX_COEFFS] = {};
        for (Index i = 0; i < n_a + n_b; i++) c[i] = coef[i];

        const bool need_bounded = not rational_is_pole_free(c, x_check[0], x_check[511]);
        if (need_bounded) {
          // Bound each denominator term so their sum cannot pull below the floor
          Eigen::VectorXd lb = lower, ub = upper;
          for (Index i = 0; i < n_b; i++) {
            lb[n_params - n_b + i] = -b_bound;
            ub[n_params - n_b + i] = b_bound;
          }
          clip_to_bounds(x0, lb, ub);
          auto [par2, cost2] = soft_l1_fit(resid, x0, lb, ub, 3, 100);
          (void)cost2;
          coef = model.expand(par2);
          for (Index i = 0; i < n_a + n_b; i++) c[i] = coef[i];
        }

        // Unscale: the coefficient of x^k carries x_absmax^k
        Numeric scale = 1.0;
        for (Index i = 0; i < n_a; i++) {
          out[i, ifreq]  = c[i] / scale;
          scale         *= x_absmax;
        }
        scale = x_absmax;
        for (Index i = 0; i < n_b; i++) {
          out[n_a + i, ifreq]  = c[n_a + i] / scale;
          scale               *= x_absmax;
        }
      }
      return out;
    }
  }

  return out;
}

void bounds(FaxForm form, ConstVectorView coeffs, VectorView lower, VectorView upper) {
  const Index n = n_coefficients(form);
  if (static_cast<Index>(coeffs.size()) != n or static_cast<Index>(lower.size()) != n or
      static_cast<Index>(upper.size()) != n)
    arts::user_error("Bad bounds dimensions for {:s}", toString<0>(form));

  if (form == FaxForm::ShiftedReciprocalLaurent) {
    lower = 0.0;
    upper = 1.0;
    return;
  }

  for (Index i = 0; i < n; i++) {
    if (coeffs[i] >= 0.0) {
      lower[i] = 0.0;
      upper[i] = std::numeric_limits<Numeric>::infinity();
    } else {
      lower[i] = -std::numeric_limits<Numeric>::infinity();
      upper[i] = 0.0;
    }
  }
}

void rescale(FaxForm form, MatrixView coeffs, ConstVectorView factor) {
  const Index n = n_coefficients(form);
  if (static_cast<Index>(coeffs.nrows()) != n or static_cast<Index>(factor.size()) != coeffs.ncols())
    arts::user_error("Bad rescale dimensions for {:s}", toString<0>(form));

  const Index n_scale = n_scaled_coefficients(form);
  for (Index i = 0; i < n_scale; i++) {
    for (Index ifreq = 0; ifreq < coeffs.ncols(); ifreq++) coeffs[i, ifreq] *= factor[ifreq];
  }
}

std::vector<char> is_pole_free(FaxForm form, ConstMatrixView coeffs, ConstVectorView x) {
  const Index n = n_coefficients(form);
  if (coeffs.nrows() != n) arts::user_error("Bad coefficient count for {:s}", toString<0>(form));

  const Index       n_freq = coeffs.ncols();
  std::vector<char> out(n_freq, 1);

  if (form != FaxForm::Rational) return out;

  const Numeric lo = *std::min_element(x.begin(), x.end());
  const Numeric hi = *std::max_element(x.begin(), x.end());

  for (Index ifreq = 0; ifreq < n_freq; ifreq++) {
    Numeric c[MAX_COEFFS] = {};
    for (Index i = 0; i < n; i++) c[i] = coeffs[i, ifreq];
    out[ifreq] = rational_is_pole_free(c, lo, hi);
  }
  return out;
}

void refine_joint(MatrixView      pressure_coeffs,
                  MatrixView      temperature_coeffs,
                  FaxForm         pressure_form,
                  FaxForm         temperature_form,
                  ConstVectorView x_p,
                  ConstVectorView x_t,
                  ConstMatrixView target,
                  ConstMatrixView weights,
                  Index           i_ref) {
  const Index n_freq  = pressure_coeffs.ncols();
  const Index n_cases = x_p.size();
  const Index n_p     = n_coefficients(pressure_form);
  const Index n_t     = n_coefficients(temperature_form);

  if (static_cast<Index>(pressure_coeffs.nrows()) != n_p or static_cast<Index>(temperature_coeffs.nrows()) != n_t or
      static_cast<Index>(x_t.size()) != n_cases or static_cast<Index>(target.nrows()) != n_cases or
      target.ncols() != n_freq or static_cast<Index>(weights.nrows()) != n_cases or weights.ncols() != n_freq)
    arts::user_error("Bad joint refinement dimensions");

  Numeric p_min = std::numeric_limits<Numeric>::infinity();
  Numeric p_max = -std::numeric_limits<Numeric>::infinity();
  Numeric t_min = std::numeric_limits<Numeric>::infinity();
  Numeric t_max = -std::numeric_limits<Numeric>::infinity();
  for (Index i = 0; i < n_cases; i++) {
    p_min = std::min(p_min, x_p[i]);
    p_max = std::max(p_max, x_p[i]);
    t_min = std::min(t_min, x_t[i]);
    t_max = std::max(t_max, x_t[i]);
  }

  Vector p_grid(512), t_grid(512);
  {
    const Numeric p0 = std::max(p_min, 1e-30);
    if (p_max > p0) {
      for (Index i = 0; i < 512; i++) p_grid[i] = p0 * std::pow(p_max / p0, static_cast<Numeric>(i) / 511.0);
    } else {
      p_grid = p0;
    }
    for (Index i = 0; i < 512; i++) t_grid[i] = t_min + (t_max - t_min) * static_cast<Numeric>(i) / 511.0;
  }

  const Index n_scale_t = n_scaled_coefficients(temperature_form);

  for (Index ifreq = 0; ifreq < n_freq; ifreq++) {
    Eigen::VectorXd start(n_p + n_t), lower(n_p + n_t), upper(n_p + n_t);
    {
      Vector pcol(n_p), tcol(n_t), lb_p(n_p), ub_p(n_p), lb_t(n_t), ub_t(n_t);
      for (Index i = 0; i < n_p; i++) pcol[i] = pressure_coeffs[i, ifreq];
      for (Index i = 0; i < n_t; i++) tcol[i] = temperature_coeffs[i, ifreq];
      bounds(pressure_form, pcol, lb_p, ub_p);
      bounds(temperature_form, tcol, lb_t, ub_t);
      for (Index i = 0; i < n_p; i++) {
        start[i] = pcol[i];
        lower[i] = lb_p[i];
        upper[i] = ub_p[i];
      }
      for (Index i = 0; i < n_t; i++) {
        start[n_p + i] = tcol[i];
        lower[n_p + i] = lb_t[i];
        upper[n_p + i] = ub_t[i];
      }
    }

    JointFit model;
    model.x_p.resize(n_cases);
    model.x_t.resize(n_cases);
    model.y.resize(n_cases);
    model.w.resize(n_cases);
    model.pressure_form    = pressure_form;
    model.temperature_form = temperature_form;
    model.n_p              = n_p;
    model.n_t              = n_t;
    model.i_ref            = i_ref;

    Index n_used = 0;
    for (Index i = 0; i < n_cases; i++) {
      const bool used = weights[i, ifreq] > 0.0;
      model.x_p[i]    = x_p[i];
      model.x_t[i]    = x_t[i];
      model.y[i]      = used ? target[i, ifreq] : 1.0;
      model.w[i]      = used ? 1.0 : 0.0;
      if (used) n_used++;
    }

    if (n_used < n_p + 6) continue;

    clip_to_bounds(start, lower, upper);

    FormResidual<JointFit> resid{model};
    auto [par, cost] = soft_l1_fit(resid, start, lower, upper, 3, 200);
    (void)cost;

    Numeric pc[MAX_COEFFS] = {}, tc[MAX_COEFFS] = {};
    for (Index i = 0; i < n_p; i++) pc[i] = par[i];
    for (Index i = 0; i < n_t; i++) tc[i] = par[n_p + i];

    const Numeric p_ref = eval_one(pressure_form, x_p[i_ref], pc);
    const Numeric t_ref = eval_one(temperature_form, x_t[i_ref], tc);
    if (not(std::isfinite(p_ref) and std::isfinite(t_ref) and p_ref > 0.0 and t_ref > 0.0)) continue;

    bool ok = true;
    for (Index i = 0; i < 512 and ok; i++) {
      ok = ok and eval_one(pressure_form, p_grid[i], pc) > 0.0;
      ok = ok and eval_one(temperature_form, t_grid[i], tc) > 0.0;
    }
    if (not ok) continue;

    {
      Matrix pm(n_p, 1), tm(n_t, 1);
      for (Index i = 0; i < n_p; i++) pm[i, 0] = pc[i];
      for (Index i = 0; i < n_t; i++) tm[i, 0] = tc[i];
      if (not is_pole_free(pressure_form, pm, p_grid)[0]) continue;
      if (not is_pole_free(temperature_form, tm, t_grid)[0]) continue;
    }

    for (Index i = 0; i < n_p; i++) pressure_coeffs[i, ifreq] = pc[i];
    for (Index i = 0; i < n_t; i++) temperature_coeffs[i, ifreq] = tc[i];

    // Hold the temperature factor at the reference state so that the stored xsec0 is returned exactly
    for (Index i = 0; i < n_scale_t; i++) temperature_coeffs[i, ifreq] /= t_ref;
  }
}
}  // namespace fax
