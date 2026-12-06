import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

if __name__ == "__main__":
    output_folder = "C:/Users/Lenovo/Desktop/1986"
    excel_file = os.path.join(output_folder, "LF.xlsx")

    # 检查文件是否存在
    if not os.path.exists(excel_file):
        print(f"错误: 文件 {excel_file} 不存在")
    else:
        print(f"找到文件: {excel_file}")
        
        df = pd.read_excel(excel_file, header=None)
        
        # 检查数据列数
        if df.shape[1] < 2:
            print(f"文件 {os.path.basename(excel_file)} 列数不足")
        else:
            L = df.iloc[:, 0].values  # 第一列是L
            F = df.iloc[:, 1].values  # 第二列是F
            
            # 数据清洗：移除NaN值
            mask = ~(np.isnan(L) | np.isnan(F))
            L = L[mask]
            F = F[mask]
            L = L/np.max(L)
            L = 1/L
            F = F**2
            linecolors = ['#1f77b4','#2ca02c','#ff7f0e','#9467bd','#d62728']
            
            # 创建图形
            plt.figure(figsize=(10, 6))
            
            # 为每个数据点分配颜色
            for idx in range(len(L)):
                linecolor = linecolors[idx % len(linecolors)]
                plt.scatter(L[idx], F[idx], color=linecolor, alpha=0.7, s=100, 
                           label=f'film{idx+1}' if idx < 5 else "")
            
            plt.xlabel('Film Length (a.u.)', fontsize=12)
            plt.ylabel('Frequency (Hz)', fontsize=12)
            plt.title('L-F Relationship (N=5, c=2%)', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
            
            # 只显示前5个点的图例避免过于拥挤
            if len(L) > 0:
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            plt.tight_layout()
            output_path = os.path.join(output_folder, "LF_relationship_new.png")
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"关系图已保存到: {output_path}")
            print(f"共绘制了 {len(L)} 个数据点")
                