# SIR-SEIR-SEAIR-Simulation
Here's an interactive Epidemic Simulator with SIR - SEIR - SEAIR models included.

## Models.py

In this file, I implemented the mathematical core of the simulator: **SIR, SEIR, and SEAIR** compartmental epidemic models as systems of ordinary differential equations, solved numerically with scipy.integrate.odeint. 

This modeling proccess exposes typed parameter containers **(SIRParams, SEIRParams, SEAIRParams), one run_*()** function per model that returns a full time series for each compartment, and two analysis helpers — **basic_reproduction_number()** and **peak_infected()** — for summarizing outbreak severity. 

This module has no UI dependencies and can be imported and used independently of the dashboard.

## Test_models.py

The unit tests validate the correctness of the epidemic models in **Models.py**. It checks two core invariants: 

1. that population is conserved across all compartments at every timestep (no people are created or lost by the ODE solver), 
2. If an outbreak dies out when R₀ < 1, consistent with epidemiological theory.

Run with pytest tests/.

## Application.py

The **Streamlit** dashboard that provides an interactive front end for the models. The final dashboard renders sidebar controls for model choice (SIR/SEIR/SEAIR) and all epidemiological parameters, runs the corresponding simulation from **Models.py** on every interaction, and displays results as a live Plotly chart alongside summary metrics (R₀, peak infected, peak day, total infected). It also supports exporting the simulated time series as CSV. 

**Launch with streamlit run app.py.**
