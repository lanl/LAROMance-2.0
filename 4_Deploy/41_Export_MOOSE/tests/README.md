# MOOSE export regressions

`b2_output_derivative_regression.cpp` checks the chain-rule term used when a
surrogate output is transformed back to physical units.  If the physical output
is `H(y)`, the derivative must be evaluated as `H'(y)`, where `y` is the scaled
surrogate output.  Evaluating it as `H'(H(y))` is inconsistent with finite
differences of the forward transform.

The test also differentiates the existing `EXP10BOUNDED` zero-snap interval as
a constant and includes a linear transform as a control.  It does not require a
MOOSE build:

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror \
  b2_output_derivative_regression.cpp -o b2_output_derivative_regression

./b2_output_derivative_regression original  # expected to fail
./b2_output_derivative_regression corrected # expected to pass
```

The production implementation was separately verified against central finite
differences in a generated MOOSE material.  This repository-level test keeps the
mathematical regression small and independent of a particular generated model.
