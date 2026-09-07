# Contributing

State the financial measure, units, numerical approximation and error model for
each new method. Match new numerical claims to independent analytic identities,
conservation/accounting checks or published reference values. Tests use the
standard-library `unittest` runner and run offline.

Every experiment must accept a seed, record its configuration and source hash,
and label simulated data. Never replace missing market data with synthetic data
without explicit output labels. Report discretization bias separately from
sampling uncertainty. Reproduce the quick study and inspect plots before
changing numerical defaults. Use named random streams for new experiments.

