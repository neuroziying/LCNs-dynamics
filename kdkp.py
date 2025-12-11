import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================

csv_path = r"E:/data & works/LCNs\sync/升温降温.csv"

# 升温区间（start, end）
heating_intervals = [
    (10.56, 11.98),
    (20.34, 21.70)
]

# 降温区间（start, end）
cooling_intervals = [
    (6.94, 7.98),
    (17.30, 18.98),
    (28.98, 29.92)
]

# 入射功率 Pin（升温阶段使用）
P_in = 6.0  


# ============================
# 读取 CSV
# ============================
df = pd.read_csv(csv_path)
t = df.iloc[:,0].values
T = df.iloc[:,1].values

# 计算时间步长
dt = np.mean(np.diff(t))


# ======================================================
# 工具：根据时间区间截取数组
# ======================================================
def extract_segment(t, T, t_start, t_end):
    mask = (t >= t_start) & (t <= t_end)
    return t[mask] - t_start, T[mask]


# ======================================================
# 1. 计算 kd（降温段）：Ṫ = -k_d * T → ln(T) = -k_d t + C
# ======================================================
kd_list = []
for (t0, t1) in cooling_intervals:
    tc, Tc = extract_segment(t, T, t0, t1)

    # 避免 log(0)
    Tc = Tc - np.min(Tc) + 1e-6

    # 线性拟合 ln(Tc)
    p = np.polyfit(tc, np.log(Tc), 1)
    kd = -p[0]
    kd_list.append(kd)

kd_mean = np.mean(kd_list)
kd_std = np.std(kd_list)

print("---------- Cooling (kd) ----------")
print("kd values =", kd_list)
print(f"kd_mean = {kd_mean:.6f},  kd_std = {kd_std:.6f}")


# ======================================================
# 2. 计算 kp（升温段）
#    模型: Ṫ = k_p*P_in - k_d*T
# ======================================================
kp_list = []
for (t0, t1) in heating_intervals:
    th, Th = extract_segment(t, T, t0, t1)

    dTdt = np.gradient(Th, th)

    # 离散点求 kp：kp = (dTdt + kd*T) / P
    kp_segment = (dTdt + kd_mean * Th) / P_in

    # 去掉开头/结尾的 noisy 点
    kp_segment = kp_segment[2:-2]

    kp_list.append(np.mean(kp_segment))

kp_mean = np.mean(kp_list)
kp_std = np.std(kp_list)

print("\n---------- Heating (kp) ----------")
print("kp values =", kp_list)
print(f"kp_mean = {kp_mean:.6f},  kp_std = {kp_std:.6f}")


# ======================================================
# 3. 使用 kd_mean & kp_mean 重建模型并画图
# ======================================================
T_sim = np.zeros_like(T)
T_sim[0] = T[0]

for i in range(1, len(t)):
    P = 0
    for (hs, he) in heating_intervals:
        if hs <= t[i-1] <= he:
            P = P_in
    T_sim[i] = T_sim[i-1] + (kp_mean*P - kd_mean*T_sim[i-1]) * dt


# ======================================================
# 4. 画图
# ======================================================
plt.figure(figsize=(10,5))
plt.plot(t, T, label="Measured T(t)", color="black", linewidth=1.5)
plt.plot(t, T_sim, label="Reconstructed Model", color="red", linestyle='--')

# 标记区间
for (s,e) in cooling_intervals:
    plt.axvspan(s, e, color='blue', alpha=0.08)
for (s,e) in heating_intervals:
    plt.axvspan(s, e, color='orange', alpha=0.08)

plt.xlabel("Time (s)")
plt.ylabel("Temperature")
plt.legend()
plt.tight_layout()
plt.show()
