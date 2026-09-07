"""Validated parameters for the risk-neutral Heston diffusion.

Units: time in years, variance in inverse years, rates continuously compounded.
No Feller restriction is imposed: the CIR variance remains nonnegative when
2*kappa*theta < xi**2, although its zero boundary is then attainable.
"""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class HestonParams:
    """Parameters of dV = kappa*(theta-V)*dt + xi*sqrt(V)*dW.

    ``rho`` is the correlation between the stock and variance Brownian motions;
    ``v0`` is the initial variance. ``xi=0`` is a supported deterministic limit.
    """

    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if self.kappa <= 0 or self.theta <= 0:
            raise ValueError("kappa and theta must be strictly positive")
        if self.xi < 0 or self.v0 < 0:
            raise ValueError("xi and v0 must be nonnegative")
        if abs(self.rho) > 1:
            raise ValueError("rho must lie in [-1, 1]")

    @property
    def feller_ratio(self):
        """2*kappa*theta / xi**2; infinity for deterministic variance."""
        return 2 * self.kappa * self.theta / self.xi**2 if self.xi else math.inf

    @property
    def satisfies_feller(self):
        return 2 * self.kappa * self.theta >= self.xi**2

    def to_dict(self):
        return asdict(self)

    def expected_variance(self, time):
        """E[V_t] conditional on V_0=v0."""
        if not math.isfinite(time) or time < 0:
            raise ValueError("time must be finite and nonnegative")
        return self.theta + (self.v0 - self.theta) * math.exp(-self.kappa * time)

    def integrated_variance(self, maturity):
        """E[integral_0^T V_t dt]; exact integrated variance when xi=0."""
        if not math.isfinite(maturity) or maturity < 0:
            raise ValueError("maturity must be finite and nonnegative")
        x = self.kappa * maturity
        relaxation = -math.expm1(-x) / self.kappa
        # This positive-term expression avoids cancellation when v0=0, T is tiny.
        if x < 1e-4:
            lag = maturity*x*(0.5+x*(-1/6+x*(1/24+x*(-1/120+x/720))))
        else:
            lag = maturity-relaxation
        return self.v0*relaxation + self.theta*lag
