#!/usr/bin/env python

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# 1. Define the nonlinear system of differential equations
def euler_system(t, state, i1, i2, i3):
    w1, w2, w3 = state
    dw1dt = ((-1) * (i3 - i2) * w3 * w2) / i1
    dw2dt = ((-1) * (i1 - i3) * w1 * w3) / i2
    dw3dt = ((-1) * (i2 - i1) * w2 * w1) / i3
    return [dw1dt, dw2dt, dw3dt]


# 2. Set parameters, initial conditions, and time span
i1 = 1
i2 = 2
i3 = 3  # Nonlinear parameter
initial_conditions = [1.0, 0.0, 0.01]  # [x(0), y(0)]
t_span = (0, 100)  # Time interval of integration
t_eval = np.linspace(0, 100, 2500)  # Times to store the solution

# 3. Solve the system using SciPy's solve_ivp
solution = solve_ivp(
    fun=euler_system,
    t_span=t_span,
    y0=initial_conditions,
    args=(
        i1,
        i2,
        i3,
    ),
    t_eval=t_eval,
    method="RK45",  # Explicit Runge-Kutta method (default)
)

# 4. Plot the results
plt.figure(figsize=(16, 4))
plt.plot(solution.t, solution.y[0], label="w1")
plt.plot(solution.t, solution.y[1], label="w2", linestyle="--")
plt.plot(solution.t, solution.y[2], label="w3", linestyle=":")
plt.title("Numerical Solution of the Euler Equations")
plt.xlabel("Time t")
plt.ylabel("State values")
plt.legend()
plt.grid(True)
plt.show()
