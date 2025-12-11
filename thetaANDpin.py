
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root

def implicit_equation(theta_star, params):
    k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    rhs = (k_m * k_p) / (k * k_d) * P_in * (1 - 1 / (1 + np.exp(-k_w * (theta_star - theta_0))))
    return theta_star - rhs

def solve_for_P_and_theta0(P_values, theta0_values, other_params):
    k_m, k_p, k, k_d, k_w = other_params
    solutions = np.zeros((len(P_values), len(theta0_values)))
    
    for i, p in enumerate(P_values):
        for j, theta0 in enumerate(theta0_values):
            params = [k_m, k_p, k, k_d, p, k_w, theta0]
            try:
                result = root(implicit_equation, 0.1, args=(params,))
                if result.success:
                    solutions[i, j] = result.x[0]
                else:
                    solutions[i, j] = np.nan
            except:
                solutions[i, j] = np.nan
    return solutions

# 参数设置
P_values = np.linspace(0, 10, 50)
theta0_values = np.linspace(0, 5, 50)  # 修正：linspace不是linespace

k_m = 6.1098e-11
k_p = 3.156
k_w = 1000
c = 3.047e-9
k = 1.841e-8
k_d = 0.8147

other_params = [k_m, k_p, k, k_d, k_w] 
solutions = solve_for_P_and_theta0(P_values, theta0_values, other_params)

# 创建网格
P_grid, theta0_grid = np.meshgrid(P_values, theta0_values, indexing='ij')

# 3D绘图
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# 绘制曲面
surf = ax.plot_surface(P_grid, theta0_grid, solutions, 
                      cmap='viridis', alpha=0.8, 
                      linewidth=0, antialiased=True)

ax.set_xlabel('Laser Power $P_{in}$')
ax.set_ylabel('Reference Angle $\\theta_0$')
ax.set_zlabel('Steady State $\\theta^*$')
ax.set_title('Steady State vs $P_{in}$ and $\\theta_0$')

# 添加颜色条
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 6))
plt.plot(P_values, solutions,'bo-', markersize=4)
plt.xlabel('Laser Power $P_{in}$')
plt.ylabel('Steady State $\\theta^*$')
plt.title('Bifurcation Diagram: $\\theta^*$ vs $P_{in}$')
plt.grid(True, alpha=0.3)
plt.show()

plt.figure(figsize=(8, 6))
plt.plot(theta0_values, solutions,'bo-', markersize=4)
plt.xlabel('Laser angles $P_{in}$')
plt.ylabel('Steady State $\\theta^*$')
plt.title('Bifurcation Diagram: $\\theta^*$ vs $theta_{in}$')
plt.grid(True, alpha=0.3)
plt.show()


import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root

def implicit_equation(theta_star, params):
    k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    rhs = (k_m * k_p) / (k * k_d) * P_in * (1 - 1 / (1 + np.exp(-k_w * (theta_star - theta_0))))
    return theta_star - rhs

def solve_for_P_and_theta0(P_values, theta0_values, other_params):
    k_m, k_p, k, k_d, k_w = other_params
    solutions = np.zeros((len(P_values), len(theta0_values)))
    
    for i, p in enumerate(P_values):
        for j, theta0 in enumerate(theta0_values):
            params = [k_m, k_p, k, k_d, p, k_w, theta0]
            try:
                result = root(implicit_equation, 0.1, args=(params,))
                if result.success:
                    solutions[i, j] = result.x[0]
                else:
                    solutions[i, j] = np.nan
            except:
                solutions[i, j] = np.nan
    return solutions

# 参数设置
P_values = np.linspace(0.1, 10, 100)  # 从0.1开始避免除零
theta0_values = np.linspace(0, 5, 100)

other_params = [k_m, k_p, k, k_d, k_w] 
solutions = solve_for_P_and_theta0(P_values, theta0_values, other_params)

# 热力图
plt.figure(figsize=(10, 8))
im = plt.imshow(solutions.T, extent=[P_values[0], P_values[-1], theta0_values[0], theta0_values[-1]], 
               origin='lower', aspect='auto', cmap='viridis')

plt.colorbar(im, label='Steady State $\\theta^*$')
plt.xlabel('Laser Power $P_{in}$')
plt.ylabel('Reference Angle $\\theta_0$')
plt.title('Steady State $\\theta^*$ vs $P_{in}$ and $\\theta_0$')
plt.tight_layout()
plt.show()


import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root

def implicit_equation(theta_star, params):
    k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    rhs = (k_m * k_p) / (k * k_d) * P_in * (1 - 1 / (1 + np.exp(-k_w * (theta_star - theta_0))))
    return theta_star - rhs


# ===========================================================
# 图1: θ* 随 P_in 的变化 (固定 theta0)
# ===========================================================
P_values = np.linspace(0.1, 10, 100)  # 避免0
theta0_fixed = 2.5  # 固定 theta0 值

solutions_vs_P = []
for p in P_values:
    params = [k_m, k_p, k, k_d, p, k_w, theta0_fixed]
    try:
        result = root(implicit_equation, 0.1, args=(params,))
        if result.success:
            solutions_vs_P.append(result.x[0])
        else:
            solutions_vs_P.append(np.nan)
    except:
        solutions_vs_P.append(np.nan)

solutions_vs_P = np.array(solutions_vs_P)

plt.figure(figsize=(8, 6))
plt.plot(P_values, solutions_vs_P, '-', markersize=4, linewidth=3)
plt.xlabel('Laser Power $P_{in}$')
plt.ylabel('Steady State $\\theta^*$')
plt.title(f'Bifurcation Diagram: $\\theta^*$ vs $P_{{in}}$ ($\\theta_0$ = {theta0_fixed})')
plt.grid(True, alpha=0.3)
plt.show()

# ===========================================================
# 图2: θ* 随 theta0 的变化 (固定 P_in)
# ===========================================================
theta0_values = np.linspace(0, 5, 1000)
P_fixed = 5.0  # 固定 P_in 值

solutions_vs_theta0 = []
for theta0 in theta0_values:
    params = [k_m, k_p, k, k_d, P_fixed, k_w, theta0]
    try:
        result = root(implicit_equation, 0.1, args=(params,))
        if result.success:
            solutions_vs_theta0.append(result.x[0])
        else:
            solutions_vs_theta0.append(np.nan)
    except:
        solutions_vs_theta0.append(np.nan)

solutions_vs_theta0 = np.array(solutions_vs_theta0)

plt.figure(figsize=(8, 6))
plt.plot(theta0_values, solutions_vs_theta0, '-', markersize=4, linewidth=3)
plt.xlabel('Reference Angle $\\theta_0$')
plt.ylabel('Steady State $\\theta^*$')
plt.title(f'Bifurcation Diagram: $\\theta^*$ vs $\\theta_0$ ($P_{{in}}$ = {P_fixed})')
plt.grid(True, alpha=0.3)
plt.show()

# 对比不同 theta0 下 θ* 随 P_in 的变化
theta0_list = [0, 0.01,0.02,0.05,0.1,0.25,0.5,1,1.5,2]
# 手动选择一组柔和颜色
soft_colors = [
    "#771e1e", "#ae4545", "#ce90c7", "#9a87eb", "#8097d3",
    "#83bfd9", "#aae4d2", "#c7ebcf", "#bae190", "#f1e191"
]

plt.figure(figsize=(10, 6))

for i, theta0 in enumerate(theta0_list):
    solutions = []
    for p in P_values:
        params = [k_m, k_p, k, k_d, p, k_w, theta0]
        try:
            result = root(implicit_equation, 0.1, args=(params,))
            if result.success:
                solutions.append(result.x[0])
            else:
                solutions.append(np.nan)
        except:
            solutions.append(np.nan)
    
    plt.plot(P_values, solutions, '-', color=soft_colors[i % len(soft_colors)], 
             markersize=4, linewidth=5, alpha=0.8, 
             label=f'$\\theta_0$ = {theta0}')

plt.xlabel('Laser Power $P_{in}$')
plt.ylabel('Steady State $\\theta^*$')
plt.title('Bifurcation Diagram: $\\theta^*$ vs $P_{in}$ for different $\\theta_0$')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 对比不同 P_in 下 θ* 随 theta0 的变化
plt.figure(figsize=(10, 6))

P_list = [2, 4, 6, 8, 10]
soft_colors = [
    "#771e1e", "#ae4545", "#ce90c7", "#9a87eb", "#8097d3",
    "#83bfd9", "#aae4d2", "#c7ebcf", "#bae190", "#f1e191"
]

for i, P_val in enumerate(P_list):
    solutions = []
    for theta0 in theta0_values:  # 修正：这里应该是 theta0，不是 p
        params = [k_m, k_p, k, k_d, P_val, k_w, theta0]  # 修正：使用 P_val 和 theta0
        try:
            result = root(implicit_equation, 0.1, args=(params,))
            if result.success:
                solutions.append(result.x[0])
            else:
                solutions.append(np.nan)
        except:
            solutions.append(np.nan)
    
    plt.plot(theta0_values, solutions, '-', color=soft_colors[i % len(soft_colors)], 
             linewidth=5, alpha=0.8,  # 移除了 markersize，因为现在只有线条
             label=f'$P_{{in}}$ = {P_val}')

plt.xlabel('Reference Angle $\\theta_0$')
plt.ylabel('Steady State $\\theta^*$')
plt.title('Bifurcation Diagram: $\\theta^*$ vs $\\theta_0$ for different $P_{in}$')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xlim(0,1)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root

def implicit_equation(theta_star, params):
    rou,b,h,l,L,k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    rhs = (k_m * k_p) / (k * k_d) * P_in * (1 - 1 / (1 + np.exp(-k_w * (theta_star - theta_0))))
    return theta_star - rhs

def J(kappa,params):
    rou,b,h,l,L,k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    r0 = (L - l)*2/np.pi
    phi = 1/2*np.pi*r0
    j = rou*b*h*(l**3/3+(L-l)/kappa**2*(1-(np.sin(phi/2)/(phi/2))**2)+(2*l*np.sin(phi/2)**2/(kappa**3*phi))**2)
    return j

def real(kappa,omega,theta_star,params):
    rou,b,h,l,L,k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    re = -(c/J(kappa)+k_d)*omega**2+k*k_d/J(kappa)-k_m*k_p/J(kappa)*(-k_w*P_in/(1+np.exp(-k_w*(theta_star-theta_0)))+k_w*P_in/(1+np.exp(-k_w*(theta_star-theta_0)))**2)
    return re


def imagine(kappa,omega,params):
    rou,b,h,l,L,k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    im = -omega**3+(k+c*k_d)*omega/J(kappa)
    return im


def Pdel(params,theta_star):
    rou,b,h,l,L,k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    p = -k_w*P_in/(1+np.exp(-k_w*(theta_star-theta_0)))+k_w*P_in/(1+np.exp(-k_w*(theta_star-theta_0)))**2
    return p


def omega_star(params,theta_star):
    rou,b,h,l,L,k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    o_star = np.sqrt((k+c*k_d)*(k*k_d-k_m*k_p*Pdel(params,theta_star)-(k+c*k_d)*k_d)/(c*(k+c*k_d)))
    return o_star

def Jstar(kappa,params,theta_star):
    rou,b,h,l,L,k_m, k_p, k, k_d, P_in, k_w, theta_0 = params
    jstar = c*(k+c*k_d)/(k*k_d-k_m*k_p*Pdel(params,theta_star)-(k+c*k_d)*k_d)
    return jstar


 
# 参数设置
rou = 1106   # kg/m**3
c = 1e-9      # N*m*s
k_d = 50      # s-1
k = 2.67e-7   # N*m/rad
k_m = 1e-7    # N*m/K
k_p = 10      # K/w*s
k_w = 50      # a.u.
b = 5e-3      # m
h = 20e-6     # m
l = 10e-3     # m 
L = 15e-3     # m 
P_in = 5      # w
theta_0 = 0    # rad

parameters = [rou,b,h,l,L,k_m, k_p, k, k_d, P_in, k_w, theta_0] 

theta_star = root(implicit_equation, 0.1, args=(parameters,))

from scipy.optimize import root

def kappa_equation(kappa, params, theta_star):
    
    #定义方程: J(kappa) - Jstar(kappa) = 0
    
    J_val = J(kappa, params)
    Jstar_val = Jstar(kappa, params, theta_star)
    return J_val - Jstar_val

# 求解 kappa_star
def find_kappa_star(params, theta_star, kappa_guess=10000.0):
    
    #寻找满足 J(kappa) = Jstar(kappa) 的 kappa_star
    
    try:
        result = root(kappa_equation, kappa_guess, args=(params, theta_star))
        if result.success:
            return result.x[0]
        else:
            print("求解失败，尝试其他初始值")
            return None
    except Exception as e:
        print(f"求解错误: {e}")
        return None

# 使用示例
kappa_initial_guess = 10.0  # 根据您的物理意义选择合适的初始值
kappa_star = find_kappa_star(parameters, theta_star.x[0], kappa_initial_guess)

if kappa_star is not None:
    print(f"找到 kappa_star = {kappa_star:.6f}")
    
    # 验证
    J_val = J(kappa_star, parameters)
    Jstar_val = Jstar(kappa_star, parameters, theta_star.x[0])
    print(f"验证: J(kappa_star) = {J_val:.6e}, Jstar(kappa_star) = {Jstar_val:.6e}")
    print(f"差值: {abs(J_val - Jstar_val):.2e}")
"""