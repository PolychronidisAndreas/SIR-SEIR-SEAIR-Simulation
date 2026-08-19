import numpy as np

from src.models import SEAIRParams, SEIRParams, SIRParams, run_seair, run_seir, run_sir


def test_sir_population_conserved():
    params = SIRParams(beta=0.4, gamma=0.1, N=1.0)
    t, comp = run_sir(params, days=100, i0=0.001)
    total = comp["S"] + comp["I"] + comp["R"]
    assert np.allclose(total, 1.0, atol=1e-6)


def test_sir_epidemic_dies_out_when_r0_below_one():
    params = SIRParams(beta=0.05, gamma=0.2, N=1.0)  # R0 = 0.25
    t, comp = run_sir(params, days=200, i0=0.01)
    assert comp["I"][-1] < comp["I"][0]


def test_seir_population_conserved():
    params = SEIRParams(beta=0.4, sigma=0.2, gamma=0.1, N=1.0)
    t, comp = run_seir(params, days=150, i0=0.001)
    total = comp["S"] + comp["E"] + comp["I"] + comp["R"]
    assert np.allclose(total, 1.0, atol=1e-6)


def test_seair_population_conserved():
    params = SEAIRParams(
        beta_i=0.4, beta_a=0.2, sigma=0.2, p=0.4, gamma_i=0.1, gamma_a=0.14, N=1.0
    )
    t, comp = run_seair(params, days=150, i0=0.001)
    total = comp["S"] + comp["E"] + comp["A"] + comp["I"] + comp["R"]
    assert np.allclose(total, 1.0, atol=1e-6)
