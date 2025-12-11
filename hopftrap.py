import numpy as np
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

# ------------------ 参数（你给的） ------------------
E = 27318.7
b = 5e-3
h = 2e-6
L = 15e-3
rho = 1106.0
l = 10e-3
Leff = L
k_theta = E * (b*h**3/12.0) / Leff   # rotational stiffness k
c = 5e-9   #c的正负好像很影响图像的效果，得看看意义
k_m = 1e-7
k_p = 10.0
k_d = 50.0
k_w = 50.0
theta_0 = 0.03   # theta_s / theta_0
P_in = 5.0
# C 用于描述热初值，若无历史可以设0
C = 0.0

# ------------------ sigmoid P 与导数 ------------------
def P_of_theta(theta, P_in_val=P_in):
    return P_in_val * (1.0 - 1.0/(1.0 + np.exp(-k_w*(theta - theta_0))))

def dP_dtheta(theta, P_in_val=P_in):
    ex = np.exp(-k_w*(theta - theta_0))
    return P_in_val * (k_w * ex) / (1.0 + ex)**2

# ------------------ J(kappa)（你给的那式） ------------------
def J_of_kappa(kappa):
    # 避免 kappa=0 的除法问题
    if abs(kappa) < 1e-12:
        return 1e30
    r0 = (L - l) * 2.0 / np.pi
    phi = 0.5 * np.pi * r0
    term1 = l**3 / 3.0
    term2 = (L - l) / (kappa**2) * (1.0 - (np.sin(phi/2.0)/(phi/2.0))**2)
    term3 = (2.0*l*(np.sin(phi/2.0)**2) / (kappa**3 * phi))**2
    return rho * b * h * (term1 + term2 + term3)

# ------------------ 1) 解 theta*（稳态） ------------------
gain = (k_m * k_p) / (k_theta * k_d)
def eq_theta(theta):
    return theta - gain * P_of_theta(theta)

def solve_theta_star(theta_guess=theta_0):
    sol, info, ier, msg = fsolve(lambda th: eq_theta(th), theta_guess, full_output=True)
    if ier != 1:
        raise RuntimeError("theta* 求解失败: " + str(msg))
    return float(sol[0])

# ------------------ 2) 用你给的 J(κ*) 等式求 κ* ------------------
def compute_kappa_star_and_omega(theta_guess=theta_0):
    theta_star = solve_theta_star(theta_guess)
    Pp = dP_dtheta(theta_star)
    k = k_theta
    num = c * (k + c * k_d)
    den = k * k_d - k_m * k_p * Pp - (k + c * k_d) * k_d
    if abs(den) < 1e-16:
        raise RuntimeError("分母接近0, 无法解 kappa*（检查参数）")
    RHS = num / den  # target J(kappa*)
    # root solve J_of_kappa(kappa) - RHS = 0
    def F(kappa): return J_of_kappa(kappa) - RHS
    # try multiple initial guesses (kappa positive is curvature 1/r)
    guesses = [0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    kappa_star = None
    for g in guesses:
        try:
            sol = fsolve(F, g)
            kv = float(sol[0])
            if np.isfinite(kv) and abs(F(kv)) < 1e-6:
                kappa_star = kv
                break
        except Exception:
            pass
    if kappa_star is None:
        raise RuntimeError("未能找到 kappa*，尝试更多初猜或检查 J_of_kappa.")
    Jk = J_of_kappa(kappa_star)
    omega_star = np.sqrt((k + c * k_d) / Jk)
    return theta_star, kappa_star, omega_star

# ------------------ 3) RHS / ODE （常 kappa） ------------------
def rhs_const_kappa(t, x, kappa):
    theta, thdot, T = x
    Jk = J_of_kappa(kappa)
    thdd = (-k_theta * theta - c * thdot + k_m * T) / Jk
    Tdot = k_p * P_of_theta(theta) - k_d * T
    return [thdot, thdd, Tdot]

# ------------------ 4) RHS / ODE （kappa = kappa(t) 由 theta, t 决定） ------------------
def kappa_time_from_theta(theta, kappa0):
    # 你的给法： κ(t)=κ0 - (k_m k_p P)/(EI k_d) * (1 + C e^{-k_d t})
    # 注意： k_theta = EI/ell  so EI = k_theta * Leff (近似)
    EI = k_theta * Leff
    P = P_of_theta(theta)
    return kappa0 - (k_m * k_p * P) / (EI * k_d) * (1.0 + C * np.exp(-k_d * 0.0))  # if want t-dependence, handle separately

# 更直接：我们在 RHS 中把 kappa(t) 写为显式时间函数，用 t 和 theta(t) 估计
def rhs_time_varying_kappa(t, x, kappa0):
    theta, thdot, T = x
    # compute P(theta) and T-dependent factor
    P = P_of_theta(theta)
    EI = k_theta * Leff
    # include time-dep factor (1 + C e^{-k_d t})
    factor = (1.0 + C * np.exp(-k_d * t))
    kappa_t = kappa0 - (k_m * k_p * P) / (EI * k_d) * factor
    Jk = J_of_kappa(kappa_t)
    thdd = (-k_theta * theta - c * thdot + k_m * T) / Jk
    Tdot = k_p * P - k_d * T
    return [thdot, thdd, Tdot]

# ------------------ 5) 仿真辅助：simulate 与 提取频率/振幅 ------------------
from scipy.integrate import solve_ivp
def simulate_const_kappa(kappa, tspan=(0,1.0), dt=1e-4, x0=None):
    if x0 is None:
        theta_star = solve_theta_star()
        T_star = (k_p / k_d) * P_of_theta(theta_star)
        x0 = [theta_star + 1e-6, 0.0, T_star + 1e-6]
    t_eval = np.arange(tspan[0], tspan[1], dt)
    sol = solve_ivp(lambda t,y: rhs_const_kappa(t,y,kappa), tspan, x0, t_eval=t_eval, rtol=1e-8, atol=1e-10)
    return sol.t, sol.y

def simulate_time_varying(kappa0, tspan=(0,1.0), dt=1e-4, x0=None):
    if x0 is None:
        theta_star = solve_theta_star()
        T_star = (k_p / k_d) * P_of_theta(theta_star)
        x0 = [theta_star + 1e-6, 0.0, T_star + 1e-6]
    t_eval = np.arange(tspan[0], tspan[1], dt)
    sol = solve_ivp(lambda t,y: rhs_time_varying_kappa(t,y,kappa0), tspan, x0, t_eval=t_eval, rtol=1e-8, atol=1e-10)
    return sol.t, sol.y

def extract_amp_freq(t, y, discard=0.5):
    n = y.shape[1]
    s = y[0, int(n*discard):]
    t_s = t[int(n*discard):]
    peaks, _ = find_peaks(s)
    troughs, _ = find_peaks(-s)
    if len(peaks) >= 2:
        periods = np.diff(t_s[peaks])
        freq = 1.0 / np.mean(periods)
        amp = (np.max(s[peaks]) - np.min(s[troughs]))/2.0 if len(troughs)>0 else (np.max(s)-np.min(s))/2.0
        return amp, freq
    return 0.0, 0.0

# ------------------ 6) 使用示例 ------------------
if __name__ == "__main__":
    theta_star, kappa_star, omega_star = compute_kappa_star_and_omega()
    print("theta* =", theta_star)
    print("kappa* =", kappa_star)
    print("omega* (rad/s) =", omega_star, " f (Hz) =", omega_star/(2*np.pi))

    # 准静态：在 kappa* 上模拟（看纯振荡）
    t, y = simulate_const_kappa(kappa_star, tspan=(0,0.6), dt=5e-5)
    amp, freq = extract_amp_freq(t,y)
    print("const-kappa amp, freq:", amp, freq)

    # 完整耦合：kappa随时间（慢）变化的情况
    t2, y2 = simulate_time_varying(kappa0=kappa_star, tspan=(0,1.0), dt=5e-5)
    amp2, freq2 = extract_amp_freq(t2,y2)
    print("time-varying amp, freq (after transients):", amp2, freq2)

     # 完整耦合：kappa不同初值下变化的情况
    t3, y3 = simulate_time_varying(kappa0=10, tspan=(0,1.0), dt=5e-5)
    amp3, freq3 = extract_amp_freq(t3,y3)
    print("time-varying amp, freq (after transients):", amp3, freq3)

    # 画图参考
    plt.figure(); plt.plot(t, y[0,:],linewidth = 5); plt.title("const kappa theta(t)"); plt.show()
    plt.figure(); plt.plot(t2, y2[0,:],linewidth = 5); plt.title("time-varying kappa1 theta(t)"); plt.show()
    plt.figure(); plt.plot(t3, y3[0,:],linewidth = 5); plt.title("time-varying kappa2 theta(t)"); plt.show()
