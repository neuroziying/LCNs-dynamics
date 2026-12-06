import numpy as np
import matplotlib.pyplot as plt

# =========================
# 图设置
# =========================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.width": 0.8,
    "ytick.minor.width": 0.8,
    "legend.frameon": False,
})

# =========================
# Your data
# =========================
data = {
    '1': [28.53484,33.994287,46.581102,57.34508,39.1706],
    '2': [66.930405,74.39201,65.797368],
    '3': [19.126584,22.382122,28.196677,27.229598,26.635995],
    '4': [10.71951,7.651436,6.418401],
}

# =========================
# Scaling (to ×10^7 Pa)
# =========================
scale_factor = 1e7
data_scaled = {k:[v/scale_factor for v in vals] for k, vals in data.items()}

# Compute stats
means = [np.mean(v) for v in data_scaled.values()]
stds  = [np.std(v, ddof=1) for v in data_scaled.values()]
ses   = [s/np.sqrt(len(data_scaled[k])) for k, s in zip(data_scaled.keys(), stds)]

# =========================
# Plotting
# =========================
fig, ax = plt.subplots(figsize=(6,4))
x = np.arange(len(data_scaled))

# ----- Scatter with jitter -----
jitter_strength = 0.06
scatter_color = "#C76B60"   # your gentle red

for i, (k, vals) in enumerate(data_scaled.items()):
    xs = i + (np.random.rand(len(vals)) - 0.5) * 2 * jitter_strength
    ax.scatter(xs, vals, color=scatter_color, alpha=0.75, s=28)

# ----- Errorbar (mean ± SE) -----
ax.errorbar(
    x, means, yerr=ses,
    fmt='o-', color='black', ecolor='black',
    capsize=5, markersize=6, linewidth=1.8
)

# =========================
# Axes & Labels
# =========================
ax.set_xticks(x)
ax.set_xticklabels(data_scaled.keys())
ax.set_ylabel("Young's Modulus ($\\times 10^{7}$ Pa)")
ax.set_title("Young's Modulus vs DR1A Concentration")

# Subtle horizontal grid for readability
ax.grid(axis='y', linestyle='--', linewidth=0.6, alpha=0.5)

plt.tight_layout()
plt.show()
