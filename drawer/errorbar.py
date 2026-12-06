import numpy as np
import matplotlib.pyplot as plt

data = {
    '1': [28.53484,33.994287,46.581102,57.34508,39.1706],
    '2': [66.930405,74.39201,65.797368],
    '3': [19.126584,22.382122,28.196677,27.229598,26.635995],
    '4': [10.71951,7.651436,6.418401],
}

# 缩放数据，让纵轴单位是 ×10^7
data_scaled = {k:[v/10 for v in vals] for k, vals in data.items()}

means = [np.mean(v) for v in data_scaled.values()]
stds = [np.std(v, ddof=1) for v in data_scaled.values()]
ses = [s/np.sqrt(len(data_scaled[key])) for key, s in zip(data_scaled.keys(), stds)]

fig, ax = plt.subplots()
x = np.arange(len(data_scaled))

# 散点：显示每次测量
ax.scatter(np.repeat(x, [len(v) for v in data_scaled.values()]),
           np.concatenate(list(data_scaled.values())),
           color="#C76B60", alpha=0.7)

# 均值点线图 + 误差棒
ax.errorbar(x, means, yerr=ses, fmt='-o', color='black', capsize=5,
             markersize=6, linewidth=2, label="Mean ± SE")

# 美化
ax.set_xticks(x)
ax.set_xticklabels(data_scaled.keys())
ax.set_ylabel("Young's Modulus ($\\times 10^7$ Pa)")
ax.set_title("Young's Modulus vs DR1A Concentration")
ax.legend()
plt.show()
