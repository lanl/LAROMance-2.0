# BF3 USELIMIT clamp-Jacobian regression

BF3 corrects the derivative of the existing `USELIMIT` stress projection.  It
does not change the projection, forward residual, domain policy, or solver.
Outside the stress window the projected surrogate input is locally constant,
so the missing chain factor is zero; inside the window it is one.

This contribution is stacked on B2 commit
`a84845760c21746dac8eb8ecf3c3fc9baece9724`.  The BF3 patch uses B2's retained
scaled-output value when assembling the same Jacobian, so review BF3 as the
range from that B2 commit to this branch head.  B2 is a prerequisite for this
exact patch representation.

The standalone regression covers linear and nonlinear transforms, interior
states, strict upper and lower clamps, both one-sided boundary derivatives,
and bitwise preservation of the forward residual:

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror \
  bf3_clamp_jacobian_regression.cpp -o bf3_clamp_jacobian_regression

./bf3_clamp_jacobian_regression baseline   # expected to fail
./bf3_clamp_jacobian_regression corrected  # expected to pass
```

The production implementation was separately checked with compiled regular and
AD probes and finite differences.  This repository-level test remains small
and does not bundle research logs or generated outputs.
