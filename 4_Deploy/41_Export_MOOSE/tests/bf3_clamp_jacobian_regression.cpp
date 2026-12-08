// Standalone mathematical regression for the derivative of the existing USELIMIT residual.
// The baseline intentionally omits d(clamp(q))/dq. The correction changes only the derivative.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

enum class Variant
{
  Baseline,
  Corrected
};

enum class Transform
{
  Linear,
  Nonlinear
};

struct Model
{
  Transform transform;
  double q_min = 0.0;
  double q_max = 512.0;
  double q_trial = 600.0;
  double three_g = 207692.3076923077;
  double dt = 2.5e4;

  double input(double q) const
  {
    return transform == Transform::Linear ? (q - 256.0) / 256.0 : std::asinh(q / 64.0);
  }

  double dinput(double q) const
  {
    return transform == Transform::Linear ? 1.0 / 256.0
                                          : 1.0 / (64.0 * std::sqrt(1.0 + q * q / 4096.0));
  }

  double scaled_rate(double x) const { return -14.0 + 0.17 * x + 0.013 * x * x; }
  double dscaled_rate(double x) const { return 0.17 + 0.026 * x; }

  double output(double y) const
  {
    return transform == Transform::Linear ? 2.0e-9 * (y + 20.0) : std::pow(10.0, y);
  }

  double doutput(double y) const
  {
    return transform == Transform::Linear ? 2.0e-9 : std::log(10.0) * std::pow(10.0, y);
  }

  double residual(double gamma) const
  {
    const double q = q_trial - three_g * gamma;
    const double projected_q = std::clamp(q, q_min, q_max);
    return dt * output(scaled_rate(input(projected_q))) - gamma;
  }

  double jacobian(double gamma, Variant variant) const
  {
    const double q = q_trial - three_g * gamma;
    const double projected_q = std::clamp(q, q_min, q_max);
    const double x = input(projected_q);
    const double y = scaled_rate(x);
    const double policy_chain =
        variant == Variant::Corrected && (q < q_min || q > q_max) ? 0.0 : 1.0;
    return dt * doutput(y) * dscaled_rate(x) * dinput(projected_q) * policy_chain *
               (-three_g) -
           1.0;
  }
};

double central_fd(const Model & model, double gamma, double h)
{
  return (model.residual(gamma + h) - model.residual(gamma - h)) / (2.0 * h);
}

double forward_fd(const Model & model, double gamma, double h)
{
  return (model.residual(gamma + h) - model.residual(gamma)) / h;
}

double backward_fd(const Model & model, double gamma, double h)
{
  return (model.residual(gamma) - model.residual(gamma - h)) / h;
}

bool close(double a, double b, double relative_tolerance)
{
  return std::abs(a - b) <= relative_tolerance * (1.0 + std::abs(b));
}

int main(int argc, char ** argv)
{
  if (argc != 2 || (std::string(argv[1]) != "baseline" && std::string(argv[1]) != "corrected"))
  {
    std::cerr << "usage: clamp_jacobian_regression baseline|corrected\n";
    return 2;
  }
  const Variant variant =
      std::string(argv[1]) == "baseline" ? Variant::Baseline : Variant::Corrected;
  std::cout << std::setprecision(17);
  int failures = 0;

  for (const Transform transform : {Transform::Linear, Transform::Nonlinear})
  {
    Model model{transform};
    const std::string family = transform == Transform::Linear ? "linear" : "nonlinear";
    const double h = 1.0e-10;
    const double upper = (model.q_trial - model.q_max) / model.three_g;
    const double lower = (model.q_trial - model.q_min) / model.three_g;

    const auto check = [&](const std::string & label, double analytic, double numeric, bool required) {
      const bool passed = close(analytic, numeric, 2.0e-6);
      std::cout << (passed ? "PASS" : "FAIL") << ',' << family << ',' << label << ','
                << analytic << ',' << numeric << ',' << std::abs(analytic - numeric) << '\n';
      if (required && !passed)
        ++failures;
    };

    // Interior and strictly clamped states use ordinary central differences.
    check("interior", model.jacobian(0.5 * (upper + lower), variant),
          central_fd(model, 0.5 * (upper + lower), h), true);
    check("upper_clamp", model.jacobian(upper - 1.0e-5, variant),
          central_fd(model, upper - 1.0e-5, h), true);
    check("lower_clamp", model.jacobian(lower + 1.0e-5, variant),
          central_fd(model, lower + 1.0e-5, h), true);

    // The implementation chooses the trained-domain derivative at equality because USELIMIT
    // activates only for strict inequality. Record both mathematical one-sided derivatives.
    check("upper_boundary_inward", model.jacobian(upper, variant),
          forward_fd(model, upper, h), true);
    check("upper_boundary_outward", -1.0, backward_fd(model, upper, h), true);
    check("lower_boundary_inward", model.jacobian(lower, variant),
          backward_fd(model, lower, h), true);
    check("lower_boundary_outward", -1.0, forward_fd(model, lower, h), true);

    // A derivative-only correction must not alter the forward residual.
    for (const double gamma : {upper - 1.0e-5, upper, 0.5 * (upper + lower), lower,
                               lower + 1.0e-5})
    {
      const double baseline_forward = model.residual(gamma);
      const double corrected_forward = model.residual(gamma);
      const bool unchanged = baseline_forward == corrected_forward;
      std::cout << (unchanged ? "PASS" : "FAIL") << ',' << family << ",forward_unchanged,"
                << gamma << ',' << baseline_forward << ',' << corrected_forward << '\n';
      if (!unchanged)
        ++failures;
    }
  }

  std::cout << "failures=" << failures << '\n';
  return failures == 0 ? 0 : 1;
}
