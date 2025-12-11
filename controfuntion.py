import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import fsolve

# 定义参数
c = 3.047e-9   
k_d = 0.8147
k = 1.841e-8
k_m = 6.1098e-11
k_p = 3.156
k_w = 1000
# 定义等式函数
def equation(theta_rad, J_val, P_val):
    """
    定义方程: (c/J + k_d)(k + c*k_d) - [k*k_d - k_m*k_p*function] = 0
    theta_rad: 弧度值
    """
    left_side = (c/J_val + k_d) * (k + c*k_d)
    exp_term = np.exp(-k_w * theta_rad)
    denom1 = 1 + exp_term
    denom2 = denom1 ** 2
    right_side_part = (-k_w * P_val) / denom1 + (k_w * P_val) / denom2
    right_side = k * k_d - k_m * k_p * right_side_part  #
    return left_side - right_side

# 方法1: 直接计算曲面（使用度为单位）
def plot_direct_surface():
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    # 创建网格
    J = np.linspace(1e-10, 5e-10, 100)
    P_in = np.linspace(0, 6.0, 100)
    J_grid, P_in_grid = np.meshgrid(J, P_in)
    
    # 计算对应的theta值（度）
    theta_surface_deg = np.zeros_like(J_grid)
    
    print("正在计算曲面点...")
    for i in range(len(J)):
        for j in range(len(P_in)):
            J_val = J_grid[j, i]
            P_val = P_in_grid[j, i]
            
            # 定义求解函数（使用弧度）
            def func(theta_rad):
                return equation(theta_rad, J_val, P_val)
            
            # 在-15°到15°范围内搜索解（转换为弧度）
            theta_rad_range = np.radians(np.linspace(-15, 15, 50))
            func_values = [func(theta_rad) for theta_rad in theta_rad_range]
            
            # 找到符号变化的区间
            sign_changes = np.where(np.diff(np.sign(func_values)))[0]
            
            if len(sign_changes) > 0:
                # 使用第一个符号变化区间
                idx = sign_changes[0]
                theta1_rad, theta2_rad = theta_rad_range[idx], theta_rad_range[idx+1]
                f1, f2 = func_values[idx], func_values[idx+1]
                
                # 线性插值求根
                if f2 != f1:
                    theta_sol_rad = theta1_rad - f1 * (theta2_rad - theta1_rad) / (f2 - f1)
                    # 转换为度
                    theta_sol_deg = np.degrees(theta_sol_rad)
                    if -15 <= theta_sol_deg <= 15:
                        theta_surface_deg[j, i] = theta_sol_deg
                    else:
                        theta_surface_deg[j, i] = np.nan
                else:
                    theta_surface_deg[j, i] = np.nan
            else:
                theta_surface_deg[j, i] = np.nan
    
    # 绘制曲面
    surf = ax.plot_surface(J_grid, P_in_grid, theta_surface_deg, 
                          cmap='viridis', alpha=0.8, 
                          linewidth=0.5, antialiased=True,
                          rstride=2, cstride=2)
    
    ax.set_xlabel('J', fontsize=12, labelpad=10)
    ax.set_ylabel('P_in', fontsize=12, labelpad=10)
    ax.set_zlabel('θ - θ₀ (°)', fontsize=12, labelpad=10)
    ax.set_title('control area \n(θ range: -15° to 15°)', fontsize=14)
    
    # 设置z轴范围为-15到15度
    ax.set_zlim(-15, 15)
    
    # 添加颜色条
    cbar = plt.colorbar(surf, ax=ax, shrink=0.6, aspect=20)
    cbar.set_label('θ - θ₀ (°)', rotation=270, labelpad=15)
    
    ax.view_init(elev=25, azim=45)
    plt.tight_layout()
    plt.show()
    
    return theta_surface_deg

# 方法2: 探针位置可视化（±5°和0°）
def plot_probe_positions():
    fig = plt.figure(figsize=(15, 5))
    
    # 探针位置：±5°和0°
    probe_angles_deg = [-5, 0, 5]
    probe_angles_rad = np.radians(probe_angles_deg)
    
    for idx, (theta_deg, theta_rad) in enumerate(zip(probe_angles_deg, probe_angles_rad)):
        ax = fig.add_subplot(1, 3, idx+1, projection='3d')
        
        # 创建网格
        J = np.linspace(1e-10, 5e-10, 80)
        P_in = np.linspace(0, 6.0, 80)
        J_grid, P_in_grid = np.meshgrid(J, P_in)
        
        # 计算方程值
        F_values = np.zeros_like(J_grid)
        for i in range(len(J)):
            for j in range(len(P_in)):
                F_values[j, i] = equation(theta_rad, J_grid[j, i], P_in_grid[j, i])
        
        # 绘制曲面
        surf = ax.plot_surface(J_grid, P_in_grid, F_values, 
                              cmap='coolwarm', alpha=0.7,
                              linewidth=0, antialiased=True)
        
        # 绘制零平面
        zero_plane = np.zeros_like(J_grid)
        ax.plot_surface(J_grid, P_in_grid, zero_plane, 
                       color='gray', alpha=0.3)
        
        # 绘制等高线在零平面上（等式解）
        contour = ax.contour(J_grid, P_in_grid, F_values, 
                            levels=[0], colors='red', linewidths=3,
                            linestyles='solid')
        
        ax.set_xlabel('J')
        ax.set_ylabel('P_in')
        ax.set_zlabel('F(θ)')
        ax.set_title(f'control area when θ - θ₀ = {theta_deg}°\n(critical solution marked in red)', fontsize=12)
        ax.view_init(elev=30, azim=45)
    
    plt.tight_layout()
    plt.show()

# 方法3: 二维等高线图，显示探针位置
def plot_2d_contours_with_probes():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 探针位置
    probe_angles_deg = [-5, 0, 5]
    probe_angles_rad = np.radians(probe_angles_deg)
    
    # 创建网格
    J = np.linspace(1e-10, 5e-10, 100)
    P_in = np.linspace(0, 6.0, 100)
    J_grid, P_in_grid = np.meshgrid(J, P_in)
    
    for idx, (theta_deg, theta_rad) in enumerate(zip(probe_angles_deg, probe_angles_rad)):
        ax = axes[idx]
        
        # 计算方程值
        F_values = np.zeros_like(J_grid)
        for i in range(len(J)):
            for j in range(len(P_in)):
                F_values[j, i] = equation(theta_rad, J_grid[j, i], P_in_grid[j, i])
        
        # 绘制二维等高线
        contourf = ax.contourf(J_grid, P_in_grid, F_values, 
                              levels=50, cmap='RdBu_r', alpha=0.8)
        
        # 绘制零等高线（等式解）
        contour = ax.contour(J_grid, P_in_grid, F_values, 
                            levels=[0], colors='black', linewidths=3)
        
        # 添加等高线标签
        ax.clabel(contour, inline=True, fontsize=8, fmt='θ=%d°' % theta_deg)
        
        ax.set_xlabel('J')
        ax.set_ylabel('P_in')
        ax.set_title(f'control area when θ - θ₀ = {theta_deg}°\n (critical solution marked in black)')
        ax.grid(True, alpha=0.3)
        
        # 添加颜色条
        plt.colorbar(contourf, ax=ax, shrink=0.8, label='F(θ)')
    
    plt.suptitle('critical solution at different theta', fontsize=14)
    plt.tight_layout()
    plt.show()

# 运行可视化
print("绘制主曲面（-15° to 15°）...")
surface_data = plot_direct_surface()

print("绘制探针位置（±5°和0°）...")
plot_probe_positions()

print("绘制二维等高线图...")
plot_2d_contours_with_probes()

# 统计信息
print("\n曲面统计信息:")
if surface_data is not None:
    valid_points = np.sum(~np.isnan(surface_data))
    total_points = surface_data.size
    valid_ratio = valid_points / total_points * 100
    
    print(f"有效点数量: {valid_points}/{total_points} ({valid_ratio:.1f}%)")
    print(f"theta范围: [{np.nanmin(surface_data):.2f}°, {np.nanmax(surface_data):.2f}°]")
    
    # 检查探针位置附近的解是否存在
    for probe_deg in [-5, 0, 5]:
        mask_near_probe = (surface_data >= probe_deg - 1) & (surface_data <= probe_deg + 1)
        points_near_probe = np.sum(mask_near_probe)
        print(f"在{probe_deg}°±1°范围内的点数: {points_near_probe}")