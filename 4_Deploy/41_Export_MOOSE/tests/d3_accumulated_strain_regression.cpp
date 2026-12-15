#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using Tensor = std::array<double, 3>;

double
equivalentMagnitude(const Tensor & value)
{
  return std::sqrt((2.0 / 3.0) *
                   (value[0] * value[0] + value[1] * value[1] + value[2] * value[2]));
}

Tensor
add(const Tensor & left, const Tensor & direction, const double increment)
{
  return {left[0] + increment * direction[0],
          left[1] + increment * direction[1],
          left[2] + increment * direction[2]};
}

struct Result
{
  double original_tensor_magnitude;
  double corrected_accumulated_scalar;
};

Result
run(const std::vector<std::pair<Tensor, double>> & increments)
{
  Tensor tensor{0.0, 0.0, 0.0};
  double accumulated = 0.0;
  for (const auto & item : increments)
  {
    assert(std::abs(equivalentMagnitude(item.first) - 1.0) < 1.0e-14);
    tensor = add(tensor, item.first, item.second);
    accumulated += item.second;
  }
  return {equivalentMagnitude(tensor), accumulated};
}

int
main()
{
  const Tensor axial{1.0, -0.5, -0.5};
  const Tensor reverse{-1.0, 0.5, 0.5};
  const double root_three_over_two = std::sqrt(3.0) / 2.0;
  const Tensor orthogonal{0.0, root_three_over_two, -root_three_over_two};

  const auto proportional = run({{axial, 0.01}, {axial, 0.01}});
  const auto nonproportional = run({{axial, 0.01}, {orthogonal, 0.01}});
  const auto reversal = run({{axial, 0.01}, {reverse, 0.01}});

  // The old implementation happens to work only for coaxial, same-direction increments.
  assert(std::abs(proportional.original_tensor_magnitude -
                  proportional.corrected_accumulated_scalar) < 1.0e-14);
  // These are expected fail-before counterexamples for tensor-magnitude history.
  assert(std::abs(nonproportional.original_tensor_magnitude - std::sqrt(2.0) * 0.01) < 1.0e-14);
  assert(std::abs(nonproportional.corrected_accumulated_scalar - 0.02) < 1.0e-14);
  assert(std::abs(reversal.original_tensor_magnitude) < 1.0e-14);
  assert(std::abs(reversal.corrected_accumulated_scalar - 0.02) < 1.0e-14);

  std::cout << std::setprecision(17)
            << "case,original_tensor_magnitude,corrected_accumulated_scalar,relative_underreport\n"
            << "proportional," << proportional.original_tensor_magnitude << ','
            << proportional.corrected_accumulated_scalar << ",0\n"
            << "orthogonal," << nonproportional.original_tensor_magnitude << ','
            << nonproportional.corrected_accumulated_scalar << ','
            << 1.0 - nonproportional.original_tensor_magnitude /
                           nonproportional.corrected_accumulated_scalar
            << "\n"
            << "reversal," << reversal.original_tensor_magnitude << ','
            << reversal.corrected_accumulated_scalar << ",1\n";
}
