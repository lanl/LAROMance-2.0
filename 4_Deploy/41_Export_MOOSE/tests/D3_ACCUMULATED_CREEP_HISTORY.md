# D3 accumulated equivalent creep-strain history regression

D3 supplies the surrogate with MOOSE's authoritative accumulated equivalent
creep strain plus the scalar increments from completed constitutive substeps.
It replaces the endpoint norm of the accumulated creep tensor, which loses
history under nonproportional loading and reversal.

The implementation has four lifecycle operations:

1. initialize the step-local scalar accumulator to zero;
2. reset it for every new material attempt;
3. read old accepted state plus completed-substep accumulation;
4. add an increment only after `computeStressFinalize()` accepts a substep.

This contribution is stacked on B2 commit
`a84845760c21746dac8eb8ecf3c3fc9baece9724` because that was the verified
handover base.  The D3 algorithm does not depend on BF3 and its exact logical
diff is the range from B2 to this branch head.

The standalone regression demonstrates proportional preservation and the
nonproportional/reversal failure of tensor-norm reconstruction:

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror \
  d3_accumulated_strain_regression.cpp -o d3_accumulated_strain_regression
./d3_accumulated_strain_regression
```

The same source implementation was separately verified through compiled
changing-direction histories, repeated evaluations, accepted internal
substeps, rejected-step rollback, explicit checkpoint restart, regular/AD
execution, and the official incremental finite-strain configuration.  Those
campaigns remain research evidence and are not copied into this contribution.

The model-specific `creep_strain` tensor has a separate finite-strain transport
defect.  That diagnostic/output issue is deliberately excluded from D3; D3
uses the objective accumulated scalar and requires no tensor-transport change.
