'''
import numpy as np
import matplotlib.pyplot as plt

# 给定的常数
k_m = 6.1098e-11
k_p = 31.56
k_w = 300
c = 3.047e-9
k = 1.841e-8
k_d = 8.147

# 变量范围
P_in_range = np.linspace(0, 10, 100)  # 请修改为实际范围
J_range = np.linspace(1e-10, 5e-10, 100)    # 请修改为实际范围

# 创建网格
P_in, J = np.meshgrid(P_in_range, J_range)

# 计算表达式
denominator = c * k + c**2 * k_d + c * k_d**2*J
expression = (k_m * k_p * k_w * P_in * J) / denominator
# 绘图
plt.figure(figsize=(12, 9))

# 1. 用颜色映射显示expression的值
im = plt.contourf(P_in, J, expression, levels=100, cmap='viridis', alpha=0.9)
cbar = plt.colorbar(im)
cbar.set_label('Expression Value', fontsize=12)

# 2. 用黑线标出expression=4的边界（等高线）
contour = plt.contour(P_in, J, expression, levels=[4], colors='white', linewidths=3, linestyles='-')

# 在等高线上添加标签
plt.clabel(contour, inline=True, fontsize=12, colors = 'white',fmt='expression = 4')

# 标记满足条件的区域（可选：用半透明颜色填充）
# 如果你想要填充满足条件的区域，可以取消下面两行的注释
from matplotlib.patches import Patch
plt.contourf(P_in, J, expression > 4, levels=[0.5, 1], colors='red', alpha=0.3,hatches=['//'])

# 3. 添加网格和标签
plt.grid(True, alpha=0.3, linestyle='--')
plt.xlabel('P_in', fontsize=12)
plt.ylabel('J', fontsize=12)
plt.title('Parameter Region', fontsize=14, pad=20)

# 4. 添加图例说明
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='none', edgecolor='black', linewidth=3, label='expression = 4'),
    Patch(facecolor='yellow', edgecolor='black', alpha=0.2, label='expression > 4 (valid region)')
]
plt.legend(handles=legend_elements, loc='upper left', fontsize=10)

plt.tight_layout()
plt.show()

# 显示一些统计信息
print(f"Expression value range: [{expression.min():.4f}, {expression.max():.4f}]")
print(f"Area where expression > 4: {(expression > 4).sum() / expression.size * 100:.1f}% of total grid")

# 如果需要，可以找到边界点
if contour.allsegs[0]:
    boundary_points = contour.allsegs[0][0]
    print(f"\nFound {len(boundary_points)} points on expression=4 boundary")
'''
import numpy as np
import matplotlib.pyplot as plt

# 给定的常数
k_m = 6.1098e-10
k_p = 3.156
k_w = 300
c = 3.047e-9
k = 1.841e-8
k_d = 0.8147

# J的固定值
J_fixed = 2.949e-10

# 变量范围 - 调整为包含J_fixed的范围
P_in_range = np.linspace(0, 10, 200)  # P_in范围
J_range = np.linspace(1e-10, 5e-10, 200)  # 调整J范围以包含J_fixed

# 创建网格
P_in, J = np.meshgrid(P_in_range, J_range)

# 计算表达式
denominator = c * k + c**2 * k_d + c * k_d**2 * J
expression = (k_m * k_p * k_w * P_in * J) / denominator

# 计算在J_fixed这条线上，满足expression>4的最小P_in
P_test = np.linspace(0, 10, 1000)
J_test = J_fixed * np.ones_like(P_test)
exp_at_J_fixed = (k_m * k_p * k_w * P_test * J_test) / (c * k + c**2 * k_d + c * k_d**2 * J_test)

# 找到第一个满足expression>4的P_in
P_min_indices = np.where(exp_at_J_fixed > 4)[0]
if len(P_min_indices) > 0:
    P_min = P_test[P_min_indices[0]]
    print(f"在 J = {J_fixed:.3e} 时，满足 expression > 4 的最小 P_in = {P_min:.3f}")
else:
    P_min = None
    print(f"在 J = {J_fixed:.3e} 时，没有找到满足 expression > 4 的 P_in")

# 绘图
plt.figure(figsize=(14, 10))

# 1. 用颜色映射显示expression的值
im = plt.contourf(P_in, J, expression, levels=100, cmap='viridis', alpha=0.9)
cbar = plt.colorbar(im)
cbar.set_label('Expression Value', fontsize=12)

# 2. 用白线标出expression=4的边界（等高线）
contour = plt.contour(P_in, J, expression, levels=[4], colors='white', linewidths=3, linestyles='-')
plt.clabel(contour, inline=True, fontsize=12, colors='white', fmt='expression = 4')

# 3. 标出 J = 2.949 × 10^(-11) 这条关键水平线
plt.axhline(y=J_fixed, color="#B05959", linewidth=3, linestyle='--', 
           label=f'J = {J_fixed:.3e}')

# 4. 如果找到了P_min，画出条带形区域
if P_min is not None:
    # 创建条带形区域（从P_min到P_in最大值）
    P_max = P_in_range.max()
    
    # 使用fill_betweenx创建垂直条带 - 修正了hatch参数
    plt.fill_betweenx(J_range, P_min, 10, 
                      color="white", alpha=0.3,
                      hatch='//', edgecolor='black')
    
    # 标记P_min的垂直线
    plt.axvline(x=P_min, color="#809FF3", linewidth=2.5, linestyle=':')
    
    # 标记P=6的垂直线（根据你的要求）
    P_check = 6.0
    if P_check >= P_min and P_check <= P_max:
        plt.axvline(x=P_check, color="#B05959", linewidth=2.5, linestyle='-.')
        
        # 计算P=6时的expression值
        exp_at_P6 = (k_m * k_p * k_w * P_check * J_fixed) / (c * k + c**2 * k_d + c * k_d**2 * J_fixed)
        print(f"在 P_in = {P_check}, J = {J_fixed:.3e} 时，expression = {exp_at_P6:.6f}")
        print(f"是否满足 expression > 4? {'是' if exp_at_P6 > 4 else '否'}")

# 5. 添加网格和标签
plt.grid(True, alpha=0.3, linestyle='--')
plt.xlabel('P_in', fontsize=12)
plt.ylabel('J', fontsize=12)
plt.title('Parameter Region with Critical Line and Valid Range', fontsize=14, pad=20)

# 6. 设置y轴为科学计数法显示
plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

# 7. 添加图例
plt.legend(loc='upper left', fontsize=10, framealpha=0.9)

plt.tight_layout()
plt.show()

# 显示统计信息
print(f"\nExpression value range: [{expression.min():.6f}, {expression.max():.6f}]")
print(f"Area where expression > 4: {(expression > 4).sum() / expression.size * 100:.1f}% of total grid")

# 计算理论边界
if P_min is not None:
    print(f"\n理论分析:")
    print(f"表达式: (k_m*k_p*k_w*P*J) / (c*k + c²*k_d + c*k_d²*J) > 4")
    print(f"在固定 J = {J_fixed:.3e} 时，解不等式得到 P > {P_min:.6f}")
