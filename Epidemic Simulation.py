"""
Interactive SIR/SEIR/SEAIR Epidemic Simulator.

Run with:
    streamlit run app.py
"""

import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models import (
    SEAIRParams,
    SEIRParams,
    SIRParams,
    basic_reproduction_number,
    peak_infected,
    run_seair,
    run_seir,
    run_sir,
)

st.set_page_config(page_title="Epidemic Simulator", layout="wide")

st.title("Interactive Epidemic Simulator")
st.caption(
    "SIR, SEIR, and SEAIR (with asymptomatic transmission) compartmental "
    "models — adjust parameters and watch the outbreak curves update live."
)

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

st.sidebar.header("Model")
model_choice = st.sidebar.radio(
    "Choose a model",
    ["SIR", "SEIR", "SEAIR (with asymptomatic cases)"],
)

st.sidebar.header("Population & time")
population = st.sidebar.number_input(
    "Population size", min_value=1_000, max_value=50_000_000, value=1_000_000, step=1_000
)
days = st.sidebar.slider("Days to simulate", min_value=30, max_value=730, value=180, step=10)
initial_infected = st.sidebar.number_input(
    "Initial infected", min_value=1, max_value=int(population), value=10
)

st.sidebar.header("Transmission & recovery")
beta = st.sidebar.slider("Transmission rate (β)", 0.05, 1.5, 0.35, 0.01)
gamma = st.sidebar.slider("Recovery rate (γ) = 1 / infectious period", 0.02, 1.0, 0.10, 0.01)

if model_choice != "SIR":
    incubation_days = st.sidebar.slider("Incubation period (days)", 1, 21, 5)
    sigma = 1 / incubation_days

if model_choice.startswith("SEAIR"):
    st.sidebar.header("Asymptomatic transmission")
    asymptomatic_fraction = st.sidebar.slider("Fraction of cases asymptomatic (p)", 0.0, 0.95, 0.4, 0.05)
    beta_a_ratio = st.sidebar.slider(
        "Asymptomatic transmissibility (relative to symptomatic)", 0.0, 1.5, 0.5, 0.05
    )
    asymptomatic_recovery_days = st.sidebar.slider("Asymptomatic recovery period (days)", 1, 30, 7)

# ---------------------------------------------------------------------------
# Run selected model
# ---------------------------------------------------------------------------

N = float(population)
i0_frac = initial_infected / N

if model_choice == "SIR":
    params = SIRParams(beta=beta, gamma=gamma, N=N)
    t, comp = run_sir(params, days=days, i0=i0_frac)
    r0 = basic_reproduction_number(beta, gamma)

elif model_choice == "SEIR":
    params = SEIRParams(beta=beta, sigma=sigma, gamma=gamma, N=N)
    t, comp = run_seir(params, days=days, i0=i0_frac)
    r0 = basic_reproduction_number(beta, gamma)

else:
    gamma_a = 1 / asymptomatic_recovery_days
    params = SEAIRParams(
        beta_i=beta,
        beta_a=beta * beta_a_ratio,
        sigma=sigma,
        p=asymptomatic_fraction,
        gamma_i=gamma,
        gamma_a=gamma_a,
        N=N,
    )
    t, comp = run_seair(params, days=days, i0=i0_frac)
    # Effective R0 blending symptomatic + asymptomatic transmission paths
    r0 = (1 - asymptomatic_fraction) * (beta / gamma) + asymptomatic_fraction * (
        (beta * beta_a_ratio) / gamma_a
    )

peak_day, peak_frac = peak_infected(comp)

# ---------------------------------------------------------------------------
# Headline metrics
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("R₀ (approx.)", f"{r0:.2f}")
col2.metric("Peak infected", f"{peak_frac * N:,.0f}", help="Symptomatic + asymptomatic, if applicable")
col3.metric("Peak day", f"Day {peak_day}")
final_recovered = comp["R"][-1] * N
col4.metric("Total ever infected (est.)", f"{final_recovered:,.0f}")

# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
fig = go.Figure()
label_map = {"S": "Susceptible", "E": "Exposed", "A": "Asymptomatic", "I": "Infectious", "R": "Recovered"}
color_map = {"S": "#4C78A8", "E": "#F58518", "A": "#B279A2", "I": "#E45756", "R": "#54A24B"}

for key, series in comp.items():
    fig.add_trace(
        go.Scatter(
            x=t,
            y=series * N,
            mode="lines",
            name=label_map[key],
            line=dict(color=color_map[key], width=2.5),
        )
    )

fig.update_layout(
    xaxis_title="Day",
    yaxis_title="People",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(t=40, b=40),
    height=520,
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Data export
# ---------------------------------------------------------------------------
df = pd.DataFrame({"day": t, **{label_map[k]: v * N for k, v in comp.items()}})
csv_buffer = io.StringIO()
df.to_csv(csv_buffer, index=False)

st.download_button(
    "Download simulation data (CSV)",
    data=csv_buffer.getvalue(),
    file_name=f"{model_choice.split()[0].lower()}_simulation.csv",
    mime="text/csv",
)

with st.expander("About this model"):
    st.markdown(
        """
        - **SIR**: the classic Susceptible → Infectious → Recovered model.
        - **SEIR**: adds an Exposed (incubating, non-infectious) compartment.
        - **SEAIR**: further splits infectious cases into symptomatic and
          asymptomatic branches, letting you explore how asymptomatic
          transmission changes outbreak dynamics — the same comparison used
          in the underlying SIR/neural-network extended-model analysis this
          simulator is based on.

        All models are solved numerically with `scipy.integrate.odeint`.
        R₀ shown is approximate and, for SEAIR, is a transmission-weighted
        blend of the symptomatic and asymptomatic reproduction numbers.
        """
    )
