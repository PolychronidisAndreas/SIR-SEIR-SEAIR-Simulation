"""
Epidemic models: SIR, SEIR, and SEAIR.

All models are solved as systems of ODEs with scipy.integrate.odeint and
return a time series for each compartment as fractions of the total
population (N is normalized to 1 unless you pass population_size).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import odeint


@dataclass
class SIRParams:
    beta: float   # transmission rate
    gamma: float  # recovery rate
    N: float = 1.0


@dataclass
class SEIRParams:
    beta: float    # transmission rate
    sigma: float   # incubation rate (1 / incubation period)
    gamma: float   # recovery rate
    N: float = 1.0


@dataclass
class SEAIRParams:
    """SEIR extended with an Asymptomatic compartment."""
    beta_i: float   # transmission rate from symptomatic infectious
    beta_a: float   # transmission rate from asymptomatic infectious
    sigma: float    # incubation rate
    p: float        # proportion of exposed who become asymptomatic
    gamma_i: float  # recovery rate, symptomatic
    gamma_a: float  # recovery rate, asymptomatic
    N: float = 1.0


def _sir_deriv(y, t, params: SIRParams):
    S, I, R = y
    N = params.N
    dS = -params.beta * S * I / N
    dI = params.beta * S * I / N - params.gamma * I
    dR = params.gamma * I
    return [dS, dI, dR]


def _seir_deriv(y, t, params: SEIRParams):
    S, E, I, R = y
    N = params.N
    dS = -params.beta * S * I / N
    dE = params.beta * S * I / N - params.sigma * E
    dI = params.sigma * E - params.gamma * I
    dR = params.gamma * I
    return [dS, dE, dI, dR]


def _seair_deriv(y, t, params: SEAIRParams):
    S, E, A, I, R = y
    N = params.N
    force_of_infection = (params.beta_i * I + params.beta_a * A) * S / N
    dS = -force_of_infection
    dE = force_of_infection - params.sigma * E
    dA = params.p * params.sigma * E - params.gamma_a * A
    dI = (1 - params.p) * params.sigma * E - params.gamma_i * I
    dR = params.gamma_a * A + params.gamma_i * I
    return [dS, dE, dA, dI, dR]


def run_sir(params: SIRParams, days: int, i0: float = 1e-4, r0: float = 0.0):
    t = np.linspace(0, days, days + 1)
    s0 = params.N - i0 - r0
    y0 = [s0, i0, r0]
    result = odeint(_sir_deriv, y0, t, args=(params,))
    return t, {"S": result[:, 0], "I": result[:, 1], "R": result[:, 2]}


def run_seir(params: SEIRParams, days: int, e0: float = 0.0, i0: float = 1e-4, r0: float = 0.0):
    t = np.linspace(0, days, days + 1)
    s0 = params.N - e0 - i0 - r0
    y0 = [s0, e0, i0, r0]
    result = odeint(_seir_deriv, y0, t, args=(params,))
    return t, {"S": result[:, 0], "E": result[:, 1], "I": result[:, 2], "R": result[:, 3]}


def run_seair(
    params: SEAIRParams,
    days: int,
    e0: float = 0.0,
    a0: float = 0.0,
    i0: float = 1e-4,
    r0: float = 0.0,
):
    t = np.linspace(0, days, days + 1)
    s0 = params.N - e0 - a0 - i0 - r0
    y0 = [s0, e0, a0, i0, r0]
    result = odeint(_seair_deriv, y0, t, args=(params,))
    return t, {
        "S": result[:, 0],
        "E": result[:, 1],
        "A": result[:, 2],
        "I": result[:, 3],
        "R": result[:, 4],
    }


def basic_reproduction_number(beta: float, gamma: float) -> float:
    """R0 for the simple SIR case."""
    return beta / gamma


def peak_infected(compartments: dict) -> tuple[float, float]:
    """Returns (day_of_peak, peak_fraction_infected). Works for I or combined I+A."""
    infected = compartments.get("I")
    if "A" in compartments:
        infected = infected + compartments["A"]
    peak_idx = int(np.argmax(infected))
    return peak_idx, float(infected[peak_idx])
