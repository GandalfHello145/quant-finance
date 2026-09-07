"""End-to-end, offline numerical study with machine-readable results."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
from pathlib import Path

import numpy as np

from .calibration import CallQuote, calibrate_heston, synthetic_quotes
from .config import validate_config
from .estimators import (price_european_call_mc, price_european_call_control_variate,
                         price_european_call_sobol)
from .hedging import simulate_hedge
from .mlmc import price_european_call_mlmc
from .models import HestonParams
from .plotting import make_figures
from .pricing import heston_call, implied_volatility
from .provenance import (canonical_json, random_stream, source_fingerprint,
                         write_manifest)
from .simulation import simulate_heston


def _jsonable(value):
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _csv(output, name, rows):
    if not rows:
        return
    with (output / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _estimate_row(result, benchmark):
    return {"method": result.method, "estimate": result.estimate,
            "standard_error": result.standard_error,
            "ci_low": result.confidence_interval[0], "ci_high": result.confidence_interval[1],
            "error_vs_fourier": result.estimate-benchmark,
            "n_paths": result.n_paths, "n_independent": result.n_independent}


def run_study(config: dict, output: Path | None = None) -> Path:
    """Run a declared research protocol; refuse to mix with previous output."""
    validate_config(config)
    source_hash, source_files = source_fingerprint()
    run_id = hashlib.sha256((canonical_json(config)+source_hash).encode()).hexdigest()[:16]
    output = Path(output) if output is not None else Path("artifacts") / run_id
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory is not empty: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    (output / "configuration.json").write_text(canonical_json(config))
    rng = lambda name: random_stream(config["seed"], name)
    p = HestonParams(**config["params"])
    spot, strike, maturity, rate = (config[k] for k in ("spot", "strike", "maturity", "rate"))
    prefix = (spot, strike, maturity, rate, p)
    results = {"configuration": config, "run_id": run_id}

    print("1/7 Fourier benchmark and volatility surface", flush=True)
    reference = heston_call(*prefix, quadrature_order=512)
    refined = heston_call(*prefix, quadrature_order=1024)
    results["benchmark"] = {"fourier_price": reference, "refined_price": refined,
                            "quadrature_difference": abs(refined-reference),
                            "feller_ratio": 2*p.kappa*p.theta/(p.xi*p.xi) if p.xi else None}
    surface = []
    for t in (0.25, 0.5, 1.0, 2.0):
        for k in spot*np.array([.7, .8, .9, 1.0, 1.1, 1.2, 1.3]):
            price = heston_call(spot, float(k), t, rate, p, quadrature_order=512)
            surface.append({"strike": float(k), "maturity": t, "price": price,
                            "implied_volatility": implied_volatility(price, spot, float(k), t, rate)})
    results["surface"] = surface
    _csv(output, "volatility_surface.csv", surface)

    print("2/7 Monte Carlo, antithetic, pilot control and randomized Sobol", flush=True)
    n, steps = config["paths"], config["steps"]
    estimates = [
        price_european_call_mc(*prefix, n, steps, rng("pricing/plain")),
        price_european_call_mc(*prefix, n, steps, rng("pricing/antithetic"), antithetic=True),
        price_european_call_control_variate(*prefix, n, steps, rng("pricing/control"), pilot_paths=max(128,n//4)),
        price_european_call_sobol(*prefix, 2**config["sobol_power"], steps, rng("pricing/sobol"),
                                 n_scrambles=config["sobol_replicates"]),
    ]
    results["estimators"] = [_estimate_row(e, reference) for e in estimates]
    results["estimator_details"] = [_jsonable(e) for e in estimates]
    _csv(output, "estimators.csv", results["estimators"])

    print("3/7 Time-step convergence and coupled multilevel Monte Carlo", flush=True)
    convergence = []
    for grid in config["convergence_steps"]:
        e = price_european_call_mc(*prefix, n, grid, rng("convergence/"+str(grid)), antithetic=True)
        convergence.append({"steps": grid, **_estimate_row(e, reference)})
    results["convergence"] = convergence
    _csv(output, "time_convergence.csv", convergence)
    mlmc = price_european_call_mlmc(*prefix, config["mlmc_samples"], rng("mlmc"), base_steps=4)
    results["mlmc"] = _jsonable(mlmc)
    _csv(output, "mlmc_levels.csv", results["mlmc"]["levels"])

    print("4/7 Synthetic calibration and held-out maturities", flush=True)
    train = synthetic_quotes(p, spot=spot, strikes=tuple(spot*np.array([.8,.9,1.,1.1,1.2])),
                              maturities=(.25,.5,1.,2.), rate=rate)
    holdout = synthetic_quotes(p, spot=spot, strikes=tuple(spot*np.array([.85,.95,1.05,1.15])),
                                maturities=(.75,1.5), rate=rate)
    initial = HestonParams(1.0, .06, .35, -.4, .055)
    fitted = calibrate_heston(train, initial=initial, n_starts=config["calibration_starts"],
                              seed=config["seed"], max_nfev=config["calibration_max_nfev"],
                              holdout_quotes=holdout)
    calibration = _jsonable(fitted.to_dict())
    calibration["training_prices"] = [q.price for q in train]
    calibration["fitted_prices"] = _jsonable(fitted.fitted_prices)
    calibration["jacobian_singular_values"] = _jsonable(fitted.jacobian_singular_values)
    calibration["true_params"] = dataclasses.asdict(p)
    calibration["training_quote_count"] = len(train)
    calibration["holdout_quote_count"] = len(holdout)
    results["calibration"] = calibration
    _csv(output, "training_quotes.csv", [dataclasses.asdict(q) for q in train])
    _csv(output, "holdout_quotes.csv", [dataclasses.asdict(q) for q in holdout])
    _csv(output, "calibration_residuals.csv", [
        {"strike": q.strike, "maturity": q.maturity, "quote": q.price,
         "fit": float(fitted.fitted_prices[i]), "residual": float(fitted.residuals[i])}
        for i,q in enumerate(train)])

    print("5/7 Quote-perturbation sensitivity and volatility stress", flush=True)
    sensitivity = []
    noise_rng = rng("calibration/quote_noise")
    for replicate in range(3):
        noisy = []
        for q in train:
            # Add 2-cent noise, preserving each individual call's no-arbitrage bounds.
            # This does not enforce a jointly arbitrage-free quote surface.
            lower = max(0.0, q.spot-q.strike*np.exp(-q.rate*q.maturity))
            price = float(np.clip(q.price+noise_rng.normal(0,.02), lower+1e-8, q.spot-1e-8))
            noisy.append(dataclasses.replace(q, price=price))
        fit = calibrate_heston(noisy, initial=fitted.params, n_starts=1,
                                max_nfev=config["calibration_max_nfev"], holdout_quotes=holdout)
        sensitivity.append({"replicate": replicate, **dataclasses.asdict(fit.params),
                            "training_rmse": fit.rmse, "clean_holdout_rmse": fit.holdout_rmse,
                            "success": fit.success})
    results["quote_sensitivity"] = sensitivity
    _csv(output, "quote_sensitivity.csv", sensitivity)
    stress = []
    scenarios = {"base": p, "higher_vol_of_vol": dataclasses.replace(p,xi=max(.1,1.5*p.xi)),
                 "weak_leverage": dataclasses.replace(p,rho=-.2),
                 "high_initial_variance": dataclasses.replace(p,v0=2*p.v0)}
    for name, params in scenarios.items():
        for k in (spot*.8, spot, spot*1.2):
            stress.append({"scenario":name,"strike":k,"price":heston_call(spot,k,maturity,rate,params)})
    results["stress"] = stress
    _csv(output,"model_stress.csv",stress)

    print("6/7 Shared-path hedging with transaction costs", flush=True)
    paths = simulate_heston(spot,maturity,rate,p,config["hedge_paths"],config["hedge_steps"],
                             rng("hedging/paths"),return_paths=True)
    effective_variance = np.maximum(paths.variance_paths,0)
    fixed_vol = implied_volatility(reference,spot,strike,maturity,rate)
    hedge_rows, hedge_pnls, pnl_columns = [], {}, {}
    for strategy in ("bs","instantaneous_vol"):
        for cost in config["cost_rates"]:
            for frequency in config["hedge_frequencies"]:
                h = simulate_hedge(paths.spot_paths,effective_variance,strike=strike,
                                    maturity=maturity,rate=rate,initial_premium=reference,
                                    strategy=strategy,hedge_vol=fixed_vol,hedge_every=frequency,cost_rate=cost)
                hedge_rows.append(h.summary())
                key = f"{strategy}_cost{cost:g}_every{frequency}"
                pnl_columns[key] = h.pnl
                if frequency == config["hedge_frequencies"][0] and cost in (min(config["cost_rates"]),max(config["cost_rates"])):
                    hedge_pnls[f"{strategy}, {cost*10000:g} bps"] = h.pnl
    results["hedging"] = hedge_rows
    results["hedge_fixed_volatility"] = fixed_vol
    results["simulation_diagnostics"] = {
        "raw_variance_negative_fraction": float(np.mean(paths.variance_paths<0)),
        "discounted_stock_sample_mean": float(np.mean(paths.terminal_spot)*np.exp(-rate*maturity)),
        "discounted_stock_target": spot,
    }
    _csv(output,"hedging.csv",hedge_rows)
    with (output/"hedging_pnl.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(pnl_columns)
        writer.writerows(zip(*pnl_columns.values()))
    _csv(output,"sample_paths.csv",[
        {"path":j,"step":i,"time":i*maturity/config["hedge_steps"],
         "spot":float(paths.spot_paths[j,i]),"raw_variance":float(paths.variance_paths[j,i])}
        for j in range(min(8,config["hedge_paths"])) for i in range(config["hedge_steps"]+1)])

    print("7/7 Figures, report and artifact checksums", flush=True)
    make_figures(output/"figures",results,paths.spot_paths,effective_variance,hedge_pnls)
    (output/"results.json").write_text(canonical_json(_jsonable(results)))
    _write_report(output,results)
    write_manifest(output,config,source_hash,source_files)
    return output


def _write_report(output, r):
    benchmark=r["benchmark"]
    cal=r["calibration"]
    lines=["# Stochastic Volatility Research Lab — numerical study", "",
           "This is a reproducible synthetic model experiment. It does not establish empirical predictability or trading profitability.", "",
           "## Research question", "",
           "How do time discretization, sampling, quote perturbations and trading costs affect Heston call pricing and hedging?", "",
           "## Fourier reference and simulation", "",
           f"The Fourier call price is **{benchmark['fourier_price']:.8f}**. Doubling quadrature order changes it by {benchmark['quadrature_difference']:.3g}. This is a refinement check, not a rigorous quadrature error bound.", "",
           "| Estimator | Price | Standard error | 95% interval |", "|---|---:|---:|---:|"]
    for e in r["estimators"]:
        lines.append(f"| {e['method']} | {e['estimate']:.6f} | {e['standard_error']:.6f} | [{e['ci_low']:.6f}, {e['ci_high']:.6f}] |")
    lines += ["", "Intervals describe sampling uncertainty for the discretized scheme. Antithetic intervals use pair means; Sobol intervals use independent scramble means and a Student quantile. Path budgets differ and the control estimator uses additional pilot paths, so this table does not establish equal-cost efficiency.", "",
              "![Estimator comparison](figures/estimator_comparison.svg)", "",
              "![Time convergence](figures/time_convergence.svg)", "",
              f"Fixed-allocation MLMC estimates {r['mlmc']['estimate']:.6f} with sampling standard error {r['mlmc']['standard_error']:.6f} at {r['mlmc']['finest_steps']} finest steps. Its correction statistics are in `mlmc_levels.csv`. No total-error tolerance or convergence order is certified.", "",
              "## Calibration", "",
              f"Training uses {cal['training_quote_count']} synthetic quotes; {cal['holdout_quote_count']} quotes at distinct maturities are held out. Training RMSE is {cal.get('rmse',float('nan')):.6g}; holdout RMSE is {cal.get('holdout_rmse',float('nan')):.6g}. Optimizer success: {cal['success']}.", "",
              "The quote generator uses higher quadrature order than the fit, but both share the same Heston formula. Recovery is a software consistency check, not independent model validation. `quote_sensitivity.csv` repeats the fit after 2-cent Gaussian quote perturbations, clipped to individual call bounds. Three perturbations illustrate local sensitivity; they are not confidence intervals for parameters.", "",
              "![Calibration diagnostics](figures/calibration_diagnostics.svg)", "",
              "## Hedging", "",
              "Each strategy receives the same Heston premium and uses the same simulated paths. Cash accrues interest between trades. Fees apply to initial stock acquisition, rebalancing and terminal liquidation. Fixed-volatility Black–Scholes delta and instantaneous-volatility Black–Scholes delta remain incomplete hedges of stochastic variance risk.", "",
              "| Strategy | Fee (bps) | Steps between trades | Mean P&L | RMSE | 95% loss ES |", "|---|---:|---:|---:|---:|---:|"]
    for h in r["hedging"]:
        lines.append(f"| {h['strategy']} | {10000*h['cost_rate']:g} | {h['hedge_every']} | {h['mean']:.5f} | {h['rmse']:.5f} | {h['expected_shortfall']:.5f} |")
    lines += ["", "![Hedging risk](figures/hedging_risk.svg)", "",
              "## Surface and sample paths", "", "![Volatility surface](figures/volatility_surface.svg)", "",
              "![Heston paths](figures/heston_paths.svg)", "",
              "## Interpretation limits", "",
              "- All paths use the risk-neutral measure. Real-world hedging loss frequencies require a separately estimated physical measure.",
              "- Full truncation preserves nonnegative diffusion coefficients, while its raw auxiliary variance can be negative. The plotted effective variance is its positive part.",
              "- Finite-step bias remains in Monte Carlo and hedge experiments; narrower sampling intervals do not remove it.",
              "- Synthetic quotes generated by the fitted model do not test misspecification against real market data.",
              "- Volatility stress is sensitivity analysis, not a probability-weighted forecast.",
              "- This run does not claim an adaptive MLMC tolerance, superior trading performance, or a new scientific result.", "",
              "## Reproduction", "", "`configuration.json` contains every study setting. `manifest.json` contains source, configuration and artifact SHA-256 hashes plus runtime versions. The CSV files preserve surface values, convergence, calibration residuals, MLMC corrections and every hedging P&L observation.", "",
              "From the repository root, run `python -m svlab run --config <this-directory>/configuration.json --output <new-directory>` after installation. Verify with `svlab verify <this-directory>`. For derivations and primary research sources, see `docs/theory.md`, `docs/hedging.md` and `docs/references.md` in the repository.", ""]
    (output/"report.md").write_text("\n".join(lines))

