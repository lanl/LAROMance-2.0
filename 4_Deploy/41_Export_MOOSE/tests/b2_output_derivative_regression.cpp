// Standalone regression for the inverse-output derivative argument used by the MOOSE export.
// Build with: c++ -std=c++17 -O2 -Wall -Wextra -Werror b2_output_derivative_regression.cpp -o b2_test
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

enum class Variant
{
  original,
  corrected
};

template <class F>
double
finiteDifference(const F & function, double x, double step = 1e-7)
{
  return (function(x + step) - function(x - step)) / (2.0 * step);
}

double
exp10Bounded(double y)
{
  if (std::abs(y) < 1e-8)
    return 0.0;
  constexpr double a = 2.0;
  constexpr double b = -1.0;
  constexpr double log_min = -9.0;
  constexpr double log_max = -3.0;
  constexpr double factor = 1e-10;
  return std::pow(10.0, (y - b) * (log_max - log_min) / a + log_min) - factor;
}

double
dExp10Bounded(double y)
{
  if (std::abs(y) < 1e-8)
    return 0.0;
  constexpr double a = 2.0;
  constexpr double b = -1.0;
  constexpr double log_min = -9.0;
  constexpr double log_max = -3.0;
  return std::pow(10.0, (log_max - log_min) * (y - b) / a + log_min) *
         std::log(10.0) * (log_max - log_min) / a;
}

double
dExp10BoundedUnsnapped(double y)
{
  constexpr double a = 2.0;
  constexpr double b = -1.0;
  constexpr double log_min = -9.0;
  constexpr double log_max = -3.0;
  return std::pow(10.0, (log_max - log_min) * (y - b) / a + log_min) *
         std::log(10.0) * (log_max - log_min) / a;
}

double
exp10(double y)
{
  return std::pow(10.0, y);
}

double
dExp10(double y)
{
  return std::pow(10.0, y) * std::log(10.0);
}

double
expSymLogBounded(double y)
{
  constexpr double z_min = -3.0;
  constexpr double z_max = 3.0;
  constexpr double z_bar = 0.2;
  constexpr double lower_bound = -1.0;
  constexpr double upper_bound = 1.0;
  const double x = (z_max - z_min) * y / (upper_bound - lower_bound) + z_bar;
  return x >= 0.0 ? std::pow(10.0, x) - 1.0 : -(std::pow(10.0, -x) - 1.0);
}

double
dExpSymLogBounded(double y)
{
  constexpr double z_min = -3.0;
  constexpr double z_max = 3.0;
  constexpr double z_bar = 0.2;
  constexpr double lower_bound = -1.0;
  constexpr double upper_bound = 1.0;
  const double x = (z_max - z_min) * y / (upper_bound - lower_bound) + z_bar;
  return std::pow(10.0, std::abs(x)) * std::log(10.0) * (z_max - z_min) /
         (upper_bound - lower_bound);
}

double
inverseMinMax(double y)
{
  return (y + 1.0) * 5e-6;
}

double
dInverseMinMax(double)
{
  return 5e-6;
}

template <class Inverse, class Derivative>
bool
check(const std::string & label,
      Variant variant,
      Inverse inverse,
      Derivative derivative,
      double scaled_output,
      double tolerance,
      double finite_difference_step = 1e-7)
{
  const double physical_output = inverse(scaled_output);
  const double derivative_argument =
      variant == Variant::original ? physical_output : scaled_output;
  const double analytic = derivative(derivative_argument);
  const double numeric = finiteDifference(inverse, scaled_output, finite_difference_step);
  const double error = std::abs(analytic - numeric);
  const bool passed = error <= tolerance * (1.0 + std::abs(numeric));
  std::cout << (passed ? "PASS " : "FAIL ") << label << " forward=" << physical_output
            << " analytic=" << analytic << " fd=" << numeric << " abs_error=" << error << '\n';
  return passed;
}

int
main(int argc, char ** argv)
{
  if (argc != 2 || (std::string(argv[1]) != "original" &&
                    std::string(argv[1]) != "corrected"))
  {
    std::cerr << "usage: b2_output_derivative_regression original|corrected\n";
    return 2;
  }

  const Variant variant =
      std::string(argv[1]) == "original" ? Variant::original : Variant::corrected;
  const auto bounded_derivative = [variant](double y) {
    return variant == Variant::original ? dExp10BoundedUnsnapped(y) : dExp10Bounded(y);
  };

  std::cout << std::setprecision(17);
  int failures = 0;
  failures += !check("EXP10BOUNDED", variant, exp10Bounded, bounded_derivative, -0.2, 2e-8);
  failures += !check("EXP10", variant, exp10, dExp10, -2.0, 2e-8);
  failures += !check(
      "EXPSYMLOGBOUNDED", variant, expSymLogBounded, dExpSymLogBounded, 0.15, 2e-7);
  failures +=
      !check("INVMINMAX linear control", variant, inverseMinMax, dInverseMinMax, 0.15, 1e-12);
  failures += !check(
      "EXP10BOUNDED zero snap", variant, exp10Bounded, bounded_derivative, 0.0, 1e-15, 1e-9);
  std::cout << "failures=" << failures << '\n';
  return failures == 0 ? 0 : 1;
}
