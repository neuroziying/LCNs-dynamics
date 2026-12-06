# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import glob
# import os

# # 设置中文字体
# plt.rcParams['font.sans-serif'] = ['SimHei']
# plt.rcParams['axes.unicode_minus'] = False

# def normalize_zscore(y):
#     return (y - np.mean(y)) / np.std(y)

# def plot_normalized_curves_with_fill(output_folder):
#     """
#     读取output文件夹中以4(3)开头的CSV文件,
#     归一化后绘制在同一张图上，并填充曲线下方区域
#     """
#     # 查找以4(3)开头的CSV文件
#     csv_files = glob.glob(os.path.join(output_folder, "4*.csv"))
    
#     if not csv_files:
#         print(f"在文件夹 {output_folder} 中没有找到以'4(3)'开头的CSV文件")
#         return
    
#     print(f"找到 {len(csv_files)} 个CSV文件:")
#     for file in csv_files:
#         print(f"  {os.path.basename(file)}")
    
#     # 创建图形
#     plt.figure(figsize=(40, 8))
    
#     # 定义颜色列表
#     colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
#     fillcolor = "#313131"
#     # 处理每个文件
#     for i, csv_file in enumerate(csv_files):
#         try:
#             # 读取数据（没有列名，第一列是t，第二列是y）
#             df = pd.read_csv(csv_file, header=None)
            
#             # 检查数据列数
#             if df.shape[1] < 2:
#                 print(f"文件 {os.path.basename(csv_file)} 列数不足，跳过")
#                 continue
            
#             t = df.iloc[:, 0].values  # 第一列是t
#             y = df.iloc[:, 1].values  # 第二列是y
            
            
#             # 归一化y值
#             y_normalized = normalize_zscore(y)
#             # 选择颜色
#             color = colors[i % len(colors)]
#             # 绘制曲线
#             label = os.path.basename(csv_file).replace('.csv', '')
#             plt.plot(t, y_normalized, color=color, linewidth=3, label=label)
            
#             # 填充曲线下方区域
#             plt.fill_between(t, 0, y_normalized, color=color, alpha=0.3)
            
#             print(f"已处理: {label}, 数据点: {len(t)}")
            
#         except Exception as e:
#             print(f"处理文件 {csv_file} 时出错: {e}")
#             continue
    
#     # 设置图形属性
    
#     plt.xlabel('time (s)', fontsize=12)
#     plt.ylabel('z-scored amplitude', fontsize=12)
#     plt.title('vibration', fontsize=14)
#     plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
    
#     # 保存图片
#     output_image = os.path.join(output_folder, "normalized_curves_comparison.png")
#     plt.savefig(output_image, dpi=300, bbox_inches='tight')
#     plt.show()
    
#     print(f"\n图形已保存为: {output_image}")

# # 使用示例
# if __name__ == "__main__":
#     output_folder = "C:/Users/Lenovo/Desktop/lcn4(3)/output"  # 替换为您的output文件夹路径
    
#     if not os.path.exists(output_folder):
#         print(f"错误: 文件夹 {output_folder} 不存在")
#     else:
#         plot_normalized_curves_with_fill(output_folder)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
from itertools import combinations

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def normalize_zscore(y):
    """Z-score标准化"""
    return (y - np.mean(y)) / np.std(y)

def plot_pairwise_comparisons(output_folder):
    """
    读取output文件夹中以4(3)开头的CSV文件，
    两两组合绘制比较图
    """
    # 查找以4(3)开头的CSV文件
    csv_files = glob.glob(os.path.join(output_folder, "4*.csv"))
    
    if not csv_files:
        print(f"在文件夹 {output_folder} 中没有找到以'4(3)'开头的CSV文件")
        return
    
    print(f"找到 {len(csv_files)} 个CSV文件:")
    for file in csv_files:
        print(f"  {os.path.basename(file)}")
    
    # 定义颜色列表
    linecolors = ['#1f77b4','#2ca02c','#ff7f0e','#9467bd','#d62728']
    
    # 获取所有两两组合
    file_pairs = list(combinations(csv_files, 2))
    
    print(f"\n生成 {len(file_pairs)} 个两两比较图")
    
    # 为每对文件创建图形
    for pair_idx, (file1, file2) in enumerate(file_pairs):
        plt.figure(figsize=(20, 8))
        
        # 处理每对文件
        for file_idx, csv_file in enumerate([file1, file2]):
            try:
                # 读取数据（没有列名，第一列是t，第二列是y）
                df = pd.read_csv(csv_file, header=None)
                
                # 检查数据列数
                if df.shape[1] < 2:
                    print(f"文件 {os.path.basename(csv_file)} 列数不足，跳过")
                    continue
                
                t = df.iloc[:, 0].values  # 第一列是t
                y = df.iloc[:, 1].values  # 第二列是y
                
                # 归一化y值（使用Z-score标准化）
                y_normalized = normalize_zscore(y)
                #y_normalized = y
                # 选择颜色
                linecolor = linecolors[file_idx % len(linecolors)]
                
                # 绘制曲线
                label = os.path.basename(csv_file).replace('.csv', '')
                plt.plot(t, y_normalized, color=linecolor, linewidth=2, label=label)
                
                # 填充曲线下方区域（从-2.5到曲线）
                plt.fill_between(t, -2.5, y_normalized, color=linecolor, alpha=0.3)
                
                print(f"  已处理: {label}, 数据点: {len(t)}")
                
            except Exception as e:
                print(f"处理文件 {csv_file} 时出错: {e}")
                continue
        
        # 设置图形属性
        plt.xlabel('时间 (t)', fontsize=12)
        plt.ylabel('归一化 Y 值 (Z-score)', fontsize=12)
        
        # 使用两个文件名作为标题
        file1_name = os.path.basename(file1).replace('.csv', '')
        file2_name = os.path.basename(file2).replace('.csv', '')
        plt.title(f'{file1_name} vs {file2_name}', fontsize=14)
        
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存图片
        output_image = os.path.join(output_folder, f"comparison_{file1_name}_vs_{file2_name}.png")
        plt.savefig(output_image, dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形，避免内存积累
        
        print(f"  已保存: {os.path.basename(output_image)}")
    
    print(f"\n所有两两比较图已完成，共 {len(file_pairs)} 张")

# 可选：创建一个汇总所有曲线的图
def plot_all_curves_together(output_folder):
    """同时绘制所有曲线在一张图上"""
    csv_files = glob.glob(os.path.join(output_folder, "4*.csv"))
    
    if not csv_files:
        return
    
    plt.figure(figsize=(40, 8))
    
    linecolors = ['#1f77b4',  '#2ca02c','#ff7f0e','#9467bd','#d62728']
    fillcolor = '#d4d6d7'
    
    for i, csv_file in enumerate(csv_files):
        try:
            df = pd.read_csv(csv_file, header=None)
            if df.shape[1] < 2:
                print("列数不足，跳过")
                continue
            
            t = df.iloc[:, 0].values
            y = df.iloc[:, 1].values
            y_normalized = normalize_zscore(y)
            
            linecolor = linecolors[i % len(linecolors)]
            label = os.path.basename(csv_file).replace('.csv', '')
            
            plt.plot(t, y_normalized, color=linecolor, linewidth=3, label=label)
            plt.fill_between(t, -2.5, y_normalized, color=linecolor, alpha=0.3)
            
        except Exception as e:
            continue
    
    plt.xlabel('时间 (t)', fontsize=12)
    plt.ylabel('归一化 Y 值 (Z-score)', fontsize=12)
    plt.title('所有曲线汇总', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_image = os.path.join(output_folder, "all_curves_summary.png")
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"汇总图已保存: {output_image}")

# 使用示例
if __name__ == "__main__":
    output_folder = "C:/Users/Lenovo/Desktop/11/results"
    
    if not os.path.exists(output_folder):
        print(f"错误: 文件夹 {output_folder} 不存在")
    else:
        # 绘制两两比较图
        plot_pairwise_comparisons(output_folder)
        
        # 可选：同时绘制汇总图
        plot_all_curves_together(output_folder)