import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy import fft
import glob, os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

def draw(peak_folder, output_folder="output"):
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)
    peak_files = sorted(glob.glob(os.path.join(peak_folder, "*.xlsx")))
    
    # 存储每个文件的时间数据
    all_time_data = []
    filenames = []
    
    for i, pf in enumerate(peak_files):
        print(f"处理文件 {i+1}/{len(peak_files)}:")
        print(f"峰值文件: {os.path.basename(pf)}")
        try:
            peak_df = pd.read_excel(pf)
        except Exception as e:
            print(f"读取文件失败,错误: {e}")
            continue

        if len(peak_df.columns) >= 2:
            time_col = peak_df.columns[0]  # 第一列作为时间列
            peak_col = peak_df.columns[1]  # 第二列作为峰值列
            print(f"使用时间列（第1列）: {time_col}")
            print(f"使用峰值列（第2列）: {peak_col}")
        else:
            print(f"在 {pf} 中列数不足，需要至少2列，实际列数: {len(peak_df.columns)}")
            continue
        
        time_peak = pd.to_numeric(peak_df[time_col], errors='coerce').dropna().values

        # 将帧数转换为时间（帧率16Hz）
        #time_peak = (time_peak - 370) / 142.6   # 帧数 ÷ 帧率 = 时间(秒)

        print(f"帧数范围: {peak_df[time_col].min()} ~ {peak_df[time_col].max()}")
        print(f"时间范围: {time_peak.min():.2f} ~ {time_peak.max():.2f} 秒")
        print(f"峰值数量: {len(time_peak)}")
        
        all_time_data.append(time_peak)
        filenames.append(os.path.basename(pf))
        print("-" * 50)

    if all_time_data:
        # 创建热图样式的图表
        plt.figure(figsize=(20,3))
        
        # 定义颜色序列
        colors = ["#4d6f87", "#508e50", "#BC9169", "#6d5a7f", "#8F4E4E", 
                 "#4E8F8F", "#8F8F4E", "#8F4E8F", "#4E4E8F", "#8F4E4E"]
        
        # 设置y轴位置（每个文件一行）
        y_positions = range(len(all_time_data))
        
        # 绘制每个文件的时间点
        for i, (time_data, filename) in enumerate(zip(all_time_data, filenames)):
            color = colors[i % len(colors)]
            y_pos = len(all_time_data) - i - 1  # 从顶部开始
            
            # 绘制时间点作为小矩形
            for t in time_data:
                plt.fill_between([t-0.01, t+0.01],
                                y_pos - 0.5, y_pos + 0.5,
                                color=color, alpha=0.8)
            # 添加文件名标签
            plt.text(-0.5, y_pos, f'film{i}', ha='right', va='center', fontsize=10)
        
        # 设置图表属性
        plt.xlabel('time(t)', fontsize=12)
        plt.ylabel('films', fontsize=12)
        plt.title('time of peaks (N=5,c=2%)', fontsize=14, fontweight='bold')
        
        # 设置y轴刻度和范围
        plt.yticks(range(len(all_time_data)), [f'{i+1}' for i in range(len(all_time_data))])
        
        # 添加网格
        plt.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        # 保存图表
        output_path = os.path.join(output_folder, "time_of_peakes_heatmap.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"振动时间热图已保存到: {output_path}")
        
        # 可选：创建另一种样式的图 - 时间条带图
        create_strip_plot(all_time_data, filenames, output_folder, colors)
        
    else:
        print("没有成功读取的数据")

def create_strip_plot(all_time_data, filenames, output_folder, colors):
    """创建另一种样式的时间条带图"""
    plt.figure(figsize=(20,3))
    
    # 绘制每个文件的时间条带
    for i, (time_data, filename) in enumerate(zip(all_time_data, filenames)):
        color = colors[i % len(colors)]
        y_pos = len(all_time_data) - i - 1
        
        # 绘制时间点作为散点
        plt.scatter(time_data, [y_pos] * len(time_data), 
                   color=color, s=100, alpha=0.7, label=f"film{i+1}")
    
    plt.xlabel('time(t)', fontsize=12)
    plt.ylabel('films', fontsize=12)
    plt.title('time of peaks (N=5,c=2%)', fontsize=14, fontweight='bold')
    plt.yticks(range(len(all_time_data)), [f'{i+1}' for i in range(len(all_time_data))])
    plt.ylim(-0.5, len(all_time_data) - 0.5)
    plt.grid(True, alpha=0.3, axis='x')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    output_path = os.path.join(output_folder, "vibrate_time_strip.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"振动时间条带图已保存到: {output_path}")

if __name__ == "__main__":
    peak_folder = "C:/Users/Lenovo/Desktop/1986/peaks"
    output_folder = "C:/Users/Lenovo/Desktop/1986/output"
    
    if not os.path.exists(peak_folder):
        print(f"ERROR: not exist: {peak_folder}")
    else:
        draw(peak_folder, output_folder)