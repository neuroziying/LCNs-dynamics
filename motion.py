import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import LineCollection
import os

E = 6.094e7
k_m = 6.1098e-10
k_p = 3.125            # k_p取值在2~11
k_w = 300              # k_w取值在50~1000
c = 3.047e-9
k = 1.841e-8
k_d = 0.8147           # k_d取值在0.5~10

rho = 1106
b = 4e-3
h = 20e-6
L = 10e-3
l = 5e-3
kappa_0 = 314
I = b*h**3/12

J_fixed = (1/3)*rho*b*h*L**3     # J的固定值
P_in = 6                # P的固定值
theta_0 = 0.1246        # θo(激光入射角) 的固定值 rad
T_0 = 7.2               # 最大温升固定值（30.2-23=7.2K)

theta0 = 0              # 薄膜初始转角   rad
theta_dot0 = 0          # 薄膜初始角速度   rad/s
T0 = 0                  # 薄膜初始温升（与室温(23)相同，温升是0K）

X_0 = [theta0,theta_dot0,T0]

def dPdt(theta_curr,theta0 = theta_0):                         # θ(t)时的功率导数方程
    dominator = 1 + np.exp(-k_w*(theta_curr-theta0))
    part1 = -(k_w*P_in)/dominator
    part2 = (k_w*P_in)/dominator**2
    dP_dt = part1+part2
    return dP_dt

def P_of_theta(theta_curr,theta0 = theta_0):
    dominator = 1 + np.exp(-k_w*(theta_curr-theta0))
    P = P_in*(1-1/dominator) 
    return P

def Kappa(t,theta,T):
    part1 = kappa_0
    part2 = -k_m*T/(E*I)
    return part1+part2


def J_motion(t,theta,T,Len=L,len = l):
    kappa = Kappa(t,theta,T)
    r0 = (Len-len)*2/np.pi
    phi = kappa * (np.pi * r0 / 2.0)
    part1 = len**3/3
    part2 = (Len-len)/kappa**2*(1-(np.sin(phi/2)/(phi/2))**2)
    part3 = (2*l*(np.sin(phi/2))**2/(kappa**3*phi))**2
    j = rho*b*h*(part1+part2+part3)
    return j


def ODEs(t,X,J = None):                                  # 动力学隐式方程 x' = Ax 
    theta,theta_dot,T = X 
    P = P_of_theta(theta)                                        
    if J is None:                                        # 如果没有提供常数转动惯量，则按照动力学方程去计算
        J = J_motion(t,theta,T)
    dtheta_dt = theta_dot
    dtheta_dot_dt = -k/J*theta-c/J*theta_dot+k_m/J*T
    dT_dt = k_p*P-k_d*T

    return np.array([dtheta_dt,dtheta_dot_dt,dT_dt])


from scipy.optimize import fsolve, root, brentq

def equation(theta_star):                                                     # 求解θ*的隐式方程
    dominator = 1 + np.exp(-k_w * (theta_star - theta_0))
    lhs = (k_m * k_p) / (k * k_d) * P_in * (1 - 1 / dominator)
    return lhs - theta_star  


def forward_Euler_method(X_0,t_0,t_max,h,J=None,Len=L,len = l):
    theta_0,theta_dot_0,T_0 = X_0 
    if J is None:                                                     # 如果没有提供常数转动惯量，则按照动力学方程去计算
        J_dy = J_motion(t_0,theta_0,T_0,Len=L,len = l)
    else:
        J_dy = np.copy(J)
    N = int((t_max-t_0)/h)
    X = np.zeros((N+1, 3))
    t = np.linspace(t_0,t_max, N+1)
    X[0] = np.array([theta_0,theta_dot_0,T_0])

    for n in range(N):
        X[n+1] = X[n] + h * ODEs(t[n],X[n],J_dy)
        theta,theta_dot,T = X[n+1] 
        if J is None:                                                     # 如果没有提供常数转动惯量，则按照动力学方程去计算
            J_dy = J_motion(t[n],theta,T,Len=L,len = l)
    solution = np.column_stack((t, X))   
    print(f"forward Euler done.")
    return np.array(solution)

def jacobian(t,X,J=None):
    theta,theta_dot,T = X 
    if J is None:                                                     # 如果没有提供常数转动惯量，则按照动力学方程去计算
        J = J_motion(t,theta,T)

    kappa = Kappa(t,theta,T)
    r0 = (L-l)*2/np.pi
    dJdT = rho*b*h*(L-l)*(k_m/(E*I))*(2/kappa**3 + np.sin(1/2*np.pi*r0*kappa)/((1/4*np.pi*r0)**3*kappa**4)-(2*np.cos(1/2*np.pi*r0*kappa)+2)/((1/4*np.pi*r0)**4*kappa**5))

    j = np.zeros((3, 3))
    
    j[0, 0] = 0 
    j[0, 1] = 1 
    j[0, 2] = 0
   
    j[1, 0] = -k/J  
    j[1, 1] = -c/J  
    j[1, 2] = -k_m*T/J**2*dJdT+k_m/J

    j[2, 0] = -(k_w*k_p*P_in*np.exp(-k_w*(theta-theta_0)))/(1+np.exp(-k_w*(theta-theta_0)))**2  
    j[2, 1] = 0  
    j[2, 2] = -k_d 
    
    return j

# def implicit_mid_point_method(X_0,t_0,t_max,h,M=500,error_range=1e-6,J=None):   #X_0,t_0,t_max,h,J=None
#     theta_0,theta_dot_0,T_0 = X_0 
#     N = int((t_max-t_0)/h)
#     X = np.zeros((N+1, 3))
#     J_list = np.zeros(N+1)
#     t = np.linspace(t_0,t_max, N+1)
#     X[0] = np.array([theta_0,theta_dot_0,T_0])
#     J_list[0] = np.array(J)
#     for n in range(N):
#         X_n = X[n]
#         X_guess = X_n + h*ODEs(t[n],X[n],J)  
#         for _ in range(M):
#             X_mid = 0.5 * (X_n + X_guess)
#             F = X_guess - X_n - h * ODEs(t[n],X_mid,J)
#             Jac = np.eye(3) - (h/2) * jacobian(t[n],X_mid,J)
#             delta = np.linalg.solve(Jac, -F)
#             X_guess = X_guess + delta
#             if np.max(np.abs(delta)) < error_range:
#                 break
#         X[n+1] = X_guess  
#         J_list[n+1] = J
#     solution = np.column_stack((t, X, J_list))   
#     print(f"implicit mid point done.")
#     return np.array(solution)

def implicit_mid_point_method(X_0,t_0,t_max,h,M=500,error_range=1e-6,J=None,Len=L,len = l):
    theta_0,theta_dot_0,T_0 = X_0 
    N = int((t_max-t_0)/h)
    X = np.zeros((N+1, 3))
    J_list = np.zeros(N+1)
    t = np.linspace(t_0,t_max, N+1)
    X[0] = np.array([theta_0,theta_dot_0,T_0])
    if J is None:
        J_list[0] = J_motion(t[0], X[0,0], X[0,2],Len=L,len = l)
    else:
        J_list[0] = J

    for n in range(N):
        X_n = X[n].copy()
        if J is None:
            J_curr = J_motion(t[n], X_n[0], X_n[2],Len=L,len = l)
        else:
            J_curr = J
        X_guess = X_n + h * ODEs(t[n], X_n, J_curr)
        for _ in range(M):
            X_mid = 0.5 * (X_n + X_guess)
            t_mid = t[n] + 0.5*h
            if J is None:
                J_mid_val = J_motion(t_mid, X_mid[0], X_mid[2],Len=L,len = l)
            else:
                J_mid_val = J  # constant

            F = X_guess - X_n - h * ODEs(t_mid, X_mid, J_mid_val)
            Jac = np.eye(3) - (h/2) * jacobian(t_mid, X_mid, J_mid_val)
            try:
                delta = np.linalg.solve(Jac, -F)
            except np.linalg.LinAlgError:
                delta, *_ = np.linalg.lstsq(Jac, -F, rcond=None)

            X_guess = X_guess + delta
            if np.max(np.abs(delta)) < error_range:
                break
        X[n+1] = X_guess
        if J is None:
            J_next = J_motion(t[n+1], X[n+1,0], X[n+1,2],Len=L,len = l)
        else:
            J_next = J
        J_list[n+1] = J_next

    solution = np.column_stack((t, X, J_list))   
    print(f"implicit mid point done.")
    return np.array(solution)


def plot_colored_line(x, y, t, ax, cmap='viridis', linewidth=2):
    assert len(x) == len(y) == len(t), f"数组长度不一致: x={len(x)}, y={len(y)}, t={len(t)}"
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    t_c = 0.5 * (t[:-1] + t[1:])
    
    lc = LineCollection(segments, cmap=cmap, linewidth=linewidth)
    lc.set_array(t_c)  # 使用线段中点的时间值
    ax.add_collection(lc)
    ax.set_xlim(np.min(x), np.max(x))
    ax.set_ylim(np.min(y), np.max(y))
    return lc


t_0 = 0
t_max = 10
h = 0.001
save_dir = "E:/data & works/LCNs/sync/figures"

# 先看看稳定角度是多少

initial_guess = theta_0  # 使用theta_0作为初始猜测
theta_solution = fsolve(equation, initial_guess)[0]
if theta_solution:
    print(f"theta_star = {theta_solution} by fsolve")

# 接着解J稳定的情况

solu_forward = forward_Euler_method(X_0,t_0,t_max,h,J=J_fixed)
t_forward = solu_forward[:,0]
y_forward = solu_forward[:,1:4]


plt.figure(figsize=(30, 8))

plt.subplot(1,3,1)
lc1 = plot_colored_line(y_forward[:,0],y_forward[:,1], t_forward, plt.gca(), 'viridis', 3)
plt.colorbar(lc1, label='Time t')
plt.xlim(-0.1,0.1)
plt.xlabel('theta')
plt.ylabel('omega')
plt.title('Forward Euler')
plt.axis('equal')
plt.grid(True, alpha=0.3)


plt.subplot(1,3,2)
plt.plot(t_forward, y_forward[:,0], label='theta(Forward Euler)',color = 'blue',linewidth = 3)
plt.axhline(theta0, linestyle='--',color = 'grey',  linewidth=2) 
plt.axhline(theta_0, linestyle='--', color = 'grey', linewidth=2)
plt.axhline(theta_solution, linestyle='--', color = 'black', linewidth=2)
plt.ylabel('theta(t)')
plt.legend()
plt.title('theta vs t')

plt.subplot(1,3,3)
plt.plot(t_forward, y_forward[:,2], label='T(Forward Euler)',color = 'blue',linewidth = 3)
plt.axhline(T0, linestyle='--', linewidth=2) 
plt.axhline(T_0, linestyle='--', linewidth=2) 
plt.ylabel('T(t)')
plt.legend()
plt.title('T vs t')

plt.tight_layout()

save_path = os.path.join(save_dir, "forward.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
#plt.show()



solu_mid = implicit_mid_point_method(X_0,t_0,t_max,h,M=500,error_range=1e-6,J=J_fixed)
t_mid= solu_mid[:,0]
y_mid = solu_mid[:,1:4]


plt.figure(figsize=(30, 8))
plt.subplot(1,3,1)
lc1 = plot_colored_line(y_mid[:,0], y_mid[:,1], t_mid, plt.gca(), 'viridis', 3)
plt.colorbar(lc1, label='Time t')
plt.xlim(-0.1,0.1)
plt.xlabel('theta')
plt.ylabel('omega')
plt.title('Forward Euler')
plt.axis('equal')
plt.grid(True, alpha=0.3)

plt.subplot(1,3,2)
plt.plot(t_mid, y_mid[:,0], label='theta(implicit mid point)',color = 'red',linewidth = 3)
plt.axhline(theta0, linestyle='--', color = 'grey', linewidth=2) 
plt.axhline(theta_0, linestyle='--', color = 'grey', linewidth=2)
plt.axhline(theta_solution, linestyle='--', color = 'black', linewidth=2)
plt.ylabel('theta(t)')
plt.legend()
plt.title('theta vs t')

plt.subplot(1,3,3)
plt.plot(t_mid,  y_mid[:,2], label='T(implicit mid point)',color = 'red',linewidth = 3)
plt.axhline(T0, linestyle='--', linewidth=2) 
plt.axhline(T_0, linestyle='--', linewidth=2) 
plt.ylabel('T(t)')
plt.legend()
plt.title('T vs t')

plt.tight_layout()

save_path = os.path.join(save_dir, "implicit midpoint.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
#plt.show()


plt.figure(figsize=(10, 8))
plt.plot(t_mid, y_mid[:,0], label='theta(fixed)',color = 'red',linewidth = 3)
plt.axhline(theta0, linestyle='--', linewidth=2) 
plt.axhline(theta_0, linestyle='--', linewidth=2)
plt.xlim(4,5)
plt.ylabel('theta(t)')
plt.legend()
plt.title('theta vs t')
plt.tight_layout()

save_path = os.path.join(save_dir, "theta(t) fixed.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
#plt.show()



# 再解J随时间变化的更复杂情况


solu_forward = forward_Euler_method(X_0, t_0, t_max, h, J=None,Len=L,len = l)
t_forward = solu_forward[:,0]
y_forward = solu_forward[:,1:4]


plt.figure(figsize=(30, 8))

plt.subplot(1,3,1)
lc1 = plot_colored_line(y_forward[:,0],y_forward[:,1], t_forward, plt.gca(), 'viridis', 3)
plt.colorbar(lc1, label='Time t')
plt.xlim(-0.1,0.1)
plt.xlabel('theta')
plt.ylabel('omega')
plt.title('Forward Euler')
plt.axis('equal')
plt.grid(True, alpha=0.3)


plt.subplot(1,3,2)
plt.plot(t_forward, y_forward[:,0], label='theta(Forward Euler)',color = 'blue',linewidth = 3)
plt.axhline(theta0, linestyle='--', linewidth=2) 
plt.axhline(theta_0, linestyle='--', linewidth=2)
plt.ylabel('theta(t)')
plt.legend()
plt.title('theta vs t')

plt.subplot(1,3,3)
plt.plot(t_forward, y_forward[:,2], label='T(Forward Euler)',color = 'blue',linewidth = 3)
plt.axhline(T0, linestyle='--', linewidth=2) 
plt.axhline(T_0, linestyle='--', linewidth=2) 
plt.ylabel('T(t)')
plt.legend()
plt.title('T vs t')

plt.tight_layout()

save_path = os.path.join(save_dir, "random J by  forward.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
#plt.show()


solu_mid = implicit_mid_point_method(X_0,t_0,t_max,h,M=500,error_range=1e-6,J=None)
t_mid= solu_mid[:,0]
y_mid = solu_mid[:,1:4]
J_mid = solu_mid[:,4]

plt.figure(figsize=(30, 8))
plt.subplot(1,3,1)
lc1 = plot_colored_line(y_mid[:,0], y_mid[:,1], t_mid, plt.gca(), 'viridis', 3)
plt.colorbar(lc1, label='Time t')
plt.xlim(-0.1,0.1)
plt.xlabel('theta')
plt.ylabel('omega')
plt.title('Forward Euler')
plt.axis('equal')
plt.grid(True, alpha=0.3)

plt.subplot(1,3,2)
plt.plot(t_mid, y_mid[:,0], label='theta(implicit mid point)',color = 'red',linewidth = 3)
plt.axhline(theta0, linestyle='--', linewidth=2) 
plt.axhline(theta_0, linestyle='--', linewidth=2)
plt.ylabel('theta(t)')
plt.legend()
plt.title('theta vs t')

plt.subplot(1,3,3)
plt.plot(t_mid,  y_mid[:,2], label='T(implicit mid point)',color = 'red',linewidth = 3)
plt.axhline(T0, linestyle='--', linewidth=2) 
plt.axhline(T_0, linestyle='--', linewidth=2)
plt.ylabel('T(t)')
plt.legend()
plt.title('T vs t')

plt.tight_layout()

save_path = os.path.join(save_dir, "random J by implicit midpoint.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
#plt.show()



plt.figure(figsize=(10, 8))
plt.plot(t_mid, J_mid, label='J(implicit mid point)',color = 'red',linewidth = 3)
plt.axhline(J_fixed, linestyle='--', linewidth=2)
plt.ylabel('J(t)')
plt.legend()
plt.title('J vs t')
plt.tight_layout()

save_path = os.path.join(save_dir, "J(t).png")
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
#plt.show()


plt.figure(figsize=(10, 8))
plt.plot(t_mid, y_mid[:,0], label='theta(implicit mid point)',color = 'red',linewidth = 3)
plt.axhline(theta0, linestyle='--', linewidth=2) 
plt.axhline(theta_0, linestyle='--', linewidth=2)
plt.xlim(4,5)
plt.ylabel('theta(t)')
plt.legend()
plt.title('theta vs t')
plt.tight_layout()

save_path = os.path.join(save_dir, "theta(t) implicit.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
#plt.show()







from scipy.signal import find_peaks
import numpy as np
import matplotlib.pyplot as plt

def extract_frequency(t, theta):
    peaks, _ = find_peaks(theta)
    if len(peaks) < 3:
        return np.nan
    periods = np.diff(t[peaks])
    return 1.0/np.mean(periods)


L_values = np.linspace(5e-3, 20e-3, 15)
l_values = np.linspace(2e-3, 10e-3, 8)

freq_dyn = np.zeros((len(L_values), len(l_values)))
freq_fix = np.zeros((len(L_values), len(l_values)))

for i, L in enumerate(L_values):
    for j, l in enumerate(l_values):
        print(f"\n>>> L = {L*1e3:.1f} mm, l = {l*1e3:.1f} mm")

        # ★ 固定 J：1/3 ρ b h L³
        J_fixed_val = (1/3)*rho*b*h*(L**3)

        # 固定 J
        sol_fix = forward_Euler_method(X_0,t_0,t_max,h, J=J_fixed_val)
        if i == 5 and j == 3:
            t_forward = sol_fix[:,0]
            y_forward = sol_fix[:,1:4]


            plt.figure(figsize=(30, 8))

            plt.plot(t_forward, y_forward[:,0], label='theta(Forward Euler)',color = 'blue',linewidth = 3)
            plt.axhline(theta0, linestyle='--', linewidth=2) 
            plt.axhline(theta_0, linestyle='--', linewidth=2)
            plt.ylabel('theta(t)')
            plt.legend()
            plt.title('theta vs t')

            plt.show()
        
        freq_fix[i, j] = extract_frequency(
            sol_fix[:, 0], sol_fix[:, 1]
        )

        # 动态 J (J=None → 自动随θ变化)
        sol_dyn = forward_Euler_method(X_0,t_0,t_max,h,J=None,Len=L,len = l)
        if i == 5 and j == 3:
            t_forward = sol_dyn[:,0]
            y_forward = sol_dyn[:,1:4]


            plt.figure(figsize=(30, 8))

            plt.plot(t_forward, y_forward[:,0], label='theta(Forward Euler)',color = 'blue',linewidth = 3)
            plt.axhline(theta0, linestyle='--', linewidth=2) 
            plt.axhline(theta_0, linestyle='--', linewidth=2)
            plt.ylabel('theta(t)')
            plt.legend()
            plt.title('theta vs t')

            plt.show()
            
        freq_dyn[i, j] = extract_frequency(
            sol_dyn[:, 0], sol_dyn[:, 1]
        )

        print(f"fixed = {freq_fix[i,j]:.3f}  | dyn = {freq_dyn[i,j]:.3f}")


# ------- 绘图 -------
extent = [l_values[0]*1e3, l_values[-1]*1e3,
          L_values[0]*1e3, L_values[-1]*1e3]

plt.figure(figsize=(14,5))

plt.subplot(1,3,1)
plt.title("Dynamic J Frequency")
plt.imshow(freq_dyn, origin="lower", extent=extent, aspect="auto")
plt.colorbar(label="Hz")
plt.xlabel("l (mm)")
plt.ylabel("L (mm)")

plt.subplot(1,3,2)
plt.title("Fixed J Frequency")
plt.imshow(freq_fix, origin="lower", extent=extent, aspect="auto")
plt.colorbar(label="Hz")
plt.xlabel("l (mm)")

err = np.abs(freq_fix - freq_dyn) / freq_dyn * 100
plt.subplot(1,3,3)
plt.title("Error % (Fixed vs Dynamic)")
plt.imshow(err, origin="lower", extent=extent, aspect="auto")
plt.colorbar(label="%")
plt.xlabel("l (mm)")

plt.tight_layout()
plt.show()















# def get_limit_cycle_amp(t, theta):
#     # 取后半段数据，避免过渡态影响
#     half = len(theta)//2
#     steady_theta = theta[half:]
#     return (np.max(steady_theta) - np.min(steady_theta)) / 2  # 振幅估计

# def param_scan(P_list, c_list):
#     amp_map = np.zeros((len(P_list), len(c_list)))

#     for i, P in enumerate(P_list):
#         global P_in
#         P_in = P
#         for j, c_val in enumerate(c_list):
#             global c
#             c = c_val

#             sol = implicit_mid_point_method(X_0, t_0, t_max, h, J=J_fixed)
#             theta = sol[:,1]
#             amp = get_limit_cycle_amp(sol[:,0], theta)
#             amp_map[i,j] = amp
#             print(f"P={P:.2f}, c={c_val:.2e} → Amp={amp:.4f}")

#     return amp_map

# P_list = np.linspace(2, 10, 15)  # 功率范围（你可调）
# c_list = np.logspace(-11, -8, 15) # 阻尼范围（指数扫描）

# amp_map = param_scan(P_list, c_list)

# plt.figure(figsize=(8,6))
# plt.imshow(amp_map, extent=[c_list.min(), c_list.max(), P_list.min(), P_list.max()],
#            aspect='auto', origin='lower')
# plt.colorbar(label="Amplitude (rad)")
# plt.xlabel("c")
# plt.ylabel("P_in")
# plt.title("Limit cycle map")
# plt.xscale("log")
# plt.show()

# def get_limit_cycle_amp(theta):
#     half = len(theta)//2
#     steady = theta[half:]
#     return (np.max(steady) - np.min(steady)) / 2

# def param_scan_kp_ratios(kp_kd_list, kp_kw_list):
#     amp_map = np.zeros((len(kp_kd_list), len(kp_kw_list)))

#     for i, r1 in enumerate(kp_kd_list):
#         global k_p, k_d, k_w
        
#         for j, r2 in enumerate(kp_kw_list):
#             # 利用比值重设参数
#             k_p = 1.0      # 固定一个标度（任意正数都行）
#             k_d = k_p / r1
#             k_w = k_p / r2

#             sol = implicit_mid_point_method(X_0, t_0, t_max, h, J=J_fixed)
#             theta = sol[:,1]
#             amp = get_limit_cycle_amp(theta)
#             amp_map[i,j] = amp

#             print(f"kp/kd={r1:.3f}, kp/kw={r2:.3f} => Amp={amp:.4f}")

#     return amp_map

# kp_kd_list = np.logspace(-2, 2, 20)  # 横跨4个数量级
# kp_kw_list = np.logspace(-2, 2, 20)

# amp_map = param_scan_kp_ratios(kp_kd_list, kp_kw_list)

# plt.figure(figsize=(8,6))
# plt.imshow(amp_map, extent=[
#     kp_kw_list.min(), kp_kw_list.max(),
#     kp_kd_list.min(), kp_kd_list.max()],
#     origin='lower', aspect='auto'
# )
# plt.colorbar(label="Amplitude (rad)")
# plt.xscale("log")
# plt.yscale("log")
# plt.xlabel("kp/kw ")
# plt.ylabel("kp/kd ")
# plt.title("Biparameter bifurcation diagram")
# plt.show()




# from scipy.fft import rfft, rfftfreq

# def get_frequency(theta, dt):
#     # 取后半段数据，避免初值影响
#     steady = theta[len(theta)//2:]
    
#     # FFT
#     yf = rfft(steady)
#     xf = rfftfreq(len(steady), dt)

#     # 去掉0频分量，寻找最大峰
#     idx = np.argmax(np.abs(yf[1:])) + 1
#     freq = xf[idx]
#     return freq

# def param_scan_freq(kp_kd_list, kp_kw_list):
#     freq_map = np.zeros((len(kp_kd_list), len(kp_kw_list)))

#     for i, r1 in enumerate(kp_kd_list):
#         global k_p, k_d, k_w
        
#         for j, r2 in enumerate(kp_kw_list):
#             k_p = 1.0   # 固定标度
#             k_d = k_p / r1
#             k_w = k_p / r2

#             sol = implicit_mid_point_method(
#                 X_0, t_0, t_max, h, J=J_fixed
#             )
#             theta = sol[:,1]
#             freq = get_frequency(theta, h)
#             freq_map[i,j] = freq

#             print(f"kp/kd={r1:.3f}, kp/kw={r2:.3f} => freq={freq:.4f} Hz")

#     return freq_map

# freq_map = param_scan_freq(
#     np.logspace(-2,2,20),
#     np.logspace(-3,1,20)
# )

# plt.figure(figsize=(8,6))
# plt.imshow(freq_map,
#     extent=[1e-3,1e1,1e-2,1e2],
#     origin='lower',
#     aspect='auto')
# plt.colorbar(label="频率 (Hz)")
# plt.xscale("log"); plt.yscale("log")
# plt.xlabel("kp/kw")
# plt.ylabel("kp/kd")
# plt.title("自激振动频率分布图")
# plt.show()


# from scipy.fft import rfft, rfftfreq

# def extract_oscillation_features(t, theta):
#     # 取后半段数据，排除过渡态
#     half_index = len(t)//2
#     t_s = t[half_index:]
#     theta_s = theta[half_index:]

#     # 振幅 = max-min
#     amplitude = np.max(theta_s) - np.min(theta_s)

#     # FFT提取主频
#     dt = t[1] - t[0]
#     yf = rfft(theta_s - np.mean(theta_s))
#     xf = rfftfreq(len(theta_s), dt)

#     freq = xf[np.argmax(np.abs(yf[1:])) + 1]

#     return amplitude, freq


# def scan_kp_km(kp_values, km_values, 
#                t_0=0, t_max=10, h=0.001, 
#                amp_th=1e-5, T_th=50):
    
#     amp_map = np.zeros((len(km_values), len(kp_values)))
#     freq_map = np.zeros((len(km_values), len(kp_values)))
#     status_map = np.zeros((len(km_values), len(kp_values)))  # 0 stable / 1 limit cycle / 2 diverged T

#     for i, km in enumerate(km_values):
#         for j, kp in enumerate(kp_values):
#             print(f"Running km={km:.2e}, kp={kp:.2f}")
#             globals()['k_m'] = km
#             globals()['k_p'] = kp

#             sol = implicit_mid_point_method(X_0, t_0, t_max, h, J=J_fixed)
#             t = sol[:,0]
#             theta = sol[:,1]
#             T = sol[:,3]

#             if np.max(T) > T_th:
#                 status_map[i,j] = 2
#                 continue

#             amp, freq = extract_oscillation_features(t, theta)
#             amp_map[i,j] = amp
#             freq_map[i,j] = freq

#             status_map[i,j] = 1 if amp > amp_th else 0

#     return amp_map, freq_map, status_map

# def plot_phase_maps(kp_values, km_values, amp_map, freq_map, status_map):

#     fig, axs = plt.subplots(1, 3, figsize=(18,5))
#     X, Y = np.meshgrid(kp_values, km_values)

#     # 振幅
#     im0 = axs[0].contourf(X, Y, amp_map, levels=30)
#     axs[0].set_title("Steady Amplitude")
#     fig.colorbar(im0, ax=axs[0])

#     # 主频
#     im1 = axs[1].contourf(X, Y, freq_map, levels=30)
#     axs[1].set_title("Main Frequency (Hz)")
#     fig.colorbar(im1, ax=axs[1])

#     # 状态分类
#     im2 = axs[2].imshow(status_map, 
#                         extent=[kp_values[0],kp_values[-1],km_values[0],km_values[-1]],
#                         origin='lower', aspect='auto')
#     axs[2].set_title("0 stable / 1 limit cycle / 2 diverged T")
#     fig.colorbar(im2, ax=axs[2])

#     for ax in axs:
#         ax.set_xlabel("kp")
#         ax.set_ylabel("km")
    
#     plt.tight_layout()
#     plt.show()

# kp_values = np.linspace(2, 11, 20)
# km_values = np.logspace(-11, -9, 20)

# amp_map, freq_map, status_map = scan_kp_km(kp_values, km_values)

# plot_phase_maps(kp_values, km_values, amp_map, freq_map, status_map)



'''

import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

# --------------------------
# parameters (use your numbers)
# --------------------------
E = 2.7e7       # Pa (as you requested)
k_m = 6.1098e-11
k_p = 31.56
k_w = 300.0
c = 3.047e-9
k = 1.841e-8
k_d = 8.147

rho = 1106.0
b = 4e-3
h = 20e-6
L = 10e-3
l = 5e-3
kappa_0 = 314.0
I_geom = b * h**3 / 12.0

P_in = 6.0
theta_0 = 1.246

# small epsilon for numeric derivatives
EPS_NUM = 1e-8

# --------------------------
# 1) P(theta) and its derivative
# --------------------------
def P_of_theta(theta, P_in_local=P_in):
    """Absorbed power as function of theta (W)."""
    z = np.exp(-k_w * (theta - theta_0))
    return P_in_local * (1.0 - 1.0/(1.0+z))

def dP_dtheta(theta, P_in_local=P_in):
    z = np.exp(-k_w * (theta - theta_0))
    denom = (1.0 + z)
    return P_in_local * (k_w * z) / (denom**2)

# --------------------------
# 2) kappa(theta,T)
#    your earlier form: kappa = kappa_0 - k_m * T / (E * I)
# --------------------------
def Kappa(theta, T, kappa0=kappa_0):
    return kappa0 - (k_m * T) / (E * I_geom)

# --------------------------
# 3) J(kappa)
#    phi = kappa * (pi * r0 / 2)
# --------------------------
r0 = 3e-3

def J_of_kappa(kappa, l_local=l):
    if abs(kappa) < 1e-12:
        return np.inf
    phi = kappa * (np.pi * r0 / 2.0)
    s = np.sin(phi/2.0)
    denom = (phi/2.0) if abs(phi/2.0) > 1e-12 else 1.0
    term1 = l_local**3 / 3.0
    term2 = (L - l_local) / (kappa**2) * (1.0 - (s/denom)**2)
    num3 = 2.0 * l_local * (s**2)
    term3 = (num3 / (kappa**3 * phi))**2
    return rho * b * h * (term1 + term2 + term3)

# --------------------------
# 4) numerical dJ/dT via chain rule:
#    dJ/dT = (dJ/dkappa) * (dkappa/dT)
#    use finite difference for dJ/dkappa to avoid algebra mistakes
# --------------------------
def dJdT_numeric(theta, T, delta=1e-6):
    kappa = Kappa(theta, T)
    dkappa_dT = -k_m / (E * I_geom)  # analytic
    # finite difference for dJ/dkappa
    dk = max(abs(kappa)*1e-6, delta)
    J_plus = J_of_kappa(kappa + dk)
    J_minus = J_of_kappa(kappa - dk)
    dJdk = (J_plus - J_minus) / (2.0 * dk)
    return dJdk * dkappa_dT

# --------------------------
# 5) Right-hand side F(t, X)
#    X = [theta, theta_dot, T]
# --------------------------
def F(t, X, use_J_dynamic=True):
    theta, theta_dot, T = X
    # compute kappa and J
    kappa = Kappa(theta, T)
    J = J_of_kappa(kappa) if use_J_dynamic else J_fixed  # J_fixed can be set externally
    # mechanical
    dtheta = theta_dot
    dtheta_dot = (-k * theta - c * theta_dot + k_m * T) / J
    # thermal
    dT = k_p * P_of_theta(theta) - k_d * T
    return np.array([dtheta, dtheta_dot, dT])

# --------------------------
# 6) Jacobian DF = dF/dX (3x3)
#    compute analytically where simple, and use dJ/dT numeric
# --------------------------
def DF(t, X, use_J_dynamic=True):
    theta, theta_dot, T = X
    kappa = Kappa(theta, T)
    J = J_of_kappa(kappa) if use_J_dynamic else J_fixed

    # dJ/dT via numeric-chain-rule
    dJdT = dJdT_numeric(theta, T)

    # allocate
    M = np.zeros((3,3))
    # d(dtheta)/dX
    M[0,0] = 0.0
    M[0,1] = 1.0
    M[0,2] = 0.0

    # d(dtheta_dot)/dtheta
    # d( (-k*theta - c*theta_dot + k_m*T) / J ) / dtheta
    # = ( -k*J - ( -k*theta - c*theta_dot + k_m*T ) * dJ/dtheta ) / J^2
    # but J depends on theta only via kappa and we neglected dJ/dtheta (small). For robustness we can neglect dJ/dtheta term or compute numeric
    # We'll include the main terms: partials assuming J depends mostly on T, so dJ/dtheta small -> neglect
    M[1,0] = -k / J

    # d(dtheta_dot)/d(theta_dot)
    M[1,1] = -c / J

    # d(dtheta_dot)/dT
    # = (k_m*J - ( -k*theta - c*theta_dot + k_m*T ) * dJ/dT) / J^2
    numer = k_m * J - (-k * theta - c * theta_dot + k_m * T) * dJdT
    M[1,2] = numer / (J**2)

    # thermal eq dT/dtheta, dT/d(theta_dot), dT/dT
    M[2,0] = k_p * dP_dtheta(theta)
    M[2,1] = 0.0
    M[2,2] = -k_d

    return M

# --------------------------
# 7) implicit midpoint step: solve R(X_np1) = X_np1 - X_n - h * F(t_mid, (X_n + X_np1)/2 ) = 0
#    Newton iteration: J_R = I - (h/2) * DF(t_mid, X_mid)
# --------------------------
def implicit_midpoint_integrator(X0, t0, t_end, h, max_newton_iter=50, tol=1e-9, use_J_dynamic=True):
    times = np.arange(t0, t_end + 1e-12, h)
    N = len(times)
    X_sol = np.zeros((N, 3))
    X_sol[0] = X0.copy()

    I3 = np.eye(3)
    for n in range(N-1):
        t_n = times[n]
        X_n = X_sol[n].copy()
        # initial guess: explicit Euler or predictor
        X_guess = X_n + h * F(t_n, X_n, use_J_dynamic=use_J_dynamic)
        # Newton loop for X_{n+1}
        for it in range(max_newton_iter):
            X_mid = 0.5 * (X_n + X_guess)
            t_mid = t_n + 0.5 * h
            R = X_guess - X_n - h * F(t_mid, X_mid, use_J_dynamic=use_J_dynamic)
            # Jacobian of R wrt X_guess:
            DF_mid = DF(t_mid, X_mid, use_J_dynamic=use_J_dynamic)
            J_R = I3 - (h/2.0) * DF_mid
            # solve linear system
            try:
                delta = np.linalg.solve(J_R, -R)
            except np.linalg.LinAlgError:
                # fallback: use least-squares
                delta, *_ = np.linalg.lstsq(J_R, -R, rcond=None)
            X_guess = X_guess + delta
            if np.max(np.abs(delta)) < tol:
                break
        else:
            # Newton didn't converge: warn and accept current guess or fallback
            print(f"Warning: Newton did not converge at step {n}, ||delta||={np.max(np.abs(delta)):.3e}")
        X_sol[n+1] = X_guess
    return times, X_sol

# --------------------------
# quick sanity test: run short integration
# --------------------------
if __name__ == "__main__":
    # choose fixed J flag for simpler test; set J_fixed to a reasonable value if you want
    global J_fixed
    J_fixed = 2.949e-10

    X0 = np.array([0.0, 0.0, 0.0])
    t, X = implicit_midpoint_integrator(X0, 0.0, 1.0, 1e-4, use_J_dynamic=False)
    print("done; final state:", X[-1])
'''