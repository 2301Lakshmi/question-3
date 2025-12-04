# Marimo notebook: interactive demo of variable relationships
# Email: 22f1000912@ds.study.iitm.ac.in
# Author: Data Scientist, Research Institution

# Cell 1: Imports and synthetic dataset creation
# Data flow: This cell defines `df` (DataFrame) and `x` which downstream cells read.
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Create synthetic data: x in [0, 10], y = true_slope * x + noise
np.random.seed(42)
true_slope = 3.5
n = 120
x = np.linspace(0, 10, n)
noise = np.random.normal(scale=3.0, size=n)
y = true_slope * x + noise

df = pd.DataFrame({'x': x, 'y': y})

df.head()


# Cell 2: Create an interactive slider (marimo UI element)
# Data flow: `slider_slope` is a global UI element. When interacted with, any cell
# that reads `slider_slope.value` will rerun automatically.
import marimo as mo

# Slider controlling the slope used to generate a fitted line
slider_slope = mo.ui.slider(start=0.0, stop=6.0, value=2.0, step=0.1, label='Fitted slope')
# Display the slider element in this cell by leaving it as the last expression
slider_slope


# Cell 3: Compute fitted values and show an interactive plot
# Data flow: This cell reads `df` (defined in Cell 1) and `slider_slope` (Cell 2).
# When the slider changes, marimo will rerun this cell and update the plot and markdown.
fitted_slope = slider_slope.value

df['y_fit'] = fitted_slope * df['x']

# Plot observed vs fitted
plt.figure(figsize=(8, 4))
plt.scatter(df['x'], df['y'], alpha=0.6, label='Observed')
plt.plot(df['x'], df['y_fit'], label=f'Fitted line (slope={fitted_slope:.2f})')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()

# Dynamic markdown output based on widget state
# This markdown block will update whenever `slider_slope` changes.
mo.md(f"""
### Interactive fit summary
- Current slider value (fitted slope): **{fitted_slope:.2f}**
- True (hidden) slope used to create the synthetic data: **{true_slope:.2f}**
- Mean residual (observed - fitted): **{(df['y'] - df['y_fit']).mean():.2f}**

> Tip: Move the slider to see how the fitted slope changes the residuals and the plotted line.
""")


# Cell 4: Compute a simple metric that depends on the slider and the dataset
# Data flow: Reads `df` and `slider_slope`. This demonstrates a separate dependent cell
# that will also update reactively when the slider is moved.
from sklearn.metrics import r2_score, mean_squared_error

r2 = r2_score(df['y'], df['y_fit'])
mse = mean_squared_error(df['y'], df['y_fit'])

mo.md(f"""
**Model diagnostics**

- R² (with fitted slope {fitted_slope:.2f}): **{r2:.3f}**
- MSE (with fitted slope {fitted_slope:.2f}): **{mse:.3f}**

This cell is independent of the plotting cell but still depends on the same upstream
variables (`df`, `slider_slope`) so it will rerun whenever the slider changes.
""")


# End of notebook
# Notes on data flow:
# - Cell 1 defines the raw data (df, x, y). Downstream cells read `df`.
# - Cell 2 defines `slider_slope` which is a marimo UI element. Interacting with it
#   triggers reactive re-execution of any cells that read `slider_slope.value`.
# - Cell 3 and Cell 4 both read `df` and `slider_slope` and thus are reactive to
#   changes in either the dataset (if you edit Cell 1) or the slider (Cell 2).
#
# To run this notebook locally:
# 1. Install marimo: `pip install marimo`
# 2. Open it with marimo: `marimo edit marimo_notebook_analysis.py`
# 3. Run cells interactively in the marimo UI.
