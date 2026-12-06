import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
from itertools import combinations
from scipy import signal
from scipy.ndimage import gaussian_filter1d

# =========================================================
# 出版风格设置 (Arial/Helvetica, 矢量字体嵌入, 之前的中文字体设置已不需要,
# 因为下面所有图上的文字都改成了英文)
# =========================================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'axes.linewidth': 0.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})

def normalize_zscore(y):
    """Z-score标准化"""
    return (y - np.mean(y)) / np.std(y)

def short_label(filename):
    """图例只保留区分各条曲线的那一段,不显示完整文件名。
    比如 'auto-370-564-x' 按'-'分割后只取最后一段,显示成 'x'。
    如果文件名里没有'-',就原样返回整个文件名。"""
    parts = filename.split('-')
    return parts[-1] if len(parts) > 1 else filename

def smooth_data(y, method='lowpass', cutoff_freq=12, sampling_rate=100, sigma=1.0):
    """
    数据平滑处理
    方法：
    - 'lowpass': 巴特沃斯低通滤波
    - 'gaussian': 高斯平滑
    - 'savgol': 萨维茨基-戈雷滤波
    """
    if method == 'lowpass':
        # 巴特沃斯低通滤波
        nyquist = sampling_rate / 2
        normal_cutoff = cutoff_freq / nyquist
        b, a = signal.butter(4, normal_cutoff, btype='low', analog=False)
        y_smooth = signal.filtfilt(b, a, y)
        
    elif method == 'gaussian':
        # 高斯平滑
        y_smooth = gaussian_filter1d(y, sigma=sigma)
        
    elif method == 'savgol':
        # 萨维茨基-戈雷滤波
        window_length = min(11, len(y) // 10 * 2 + 1)  # 自适应窗口大小
        if window_length % 2 == 0:
            window_length += 1
        y_smooth = signal.savgol_filter(y, window_length, 3)
    
    else:
        y_smooth = y
    
    return y_smooth

def plot_all_filtered_together(output_folder):
    """将所有滤波后的数据画在一张图上（z-score后和原始值）"""
    csv_files = glob.glob(os.path.join(output_folder, "1018*.csv"))
    
    if not csv_files:
        return
    
    linecolors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#d62728', 
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    # 创建汇总图文件夹
    summary_folder = os.path.join(output_folder, "filtered_summary")
    os.makedirs(summary_folder, exist_ok=True)
    
    print(f"\n开始生成所有滤波数据的汇总图，保存到: {summary_folder}")
    
    # 创建两个图：z-score后和原始值 (原来 figsize=(20,10) 对发表来说太大了,
    # 缩到双栏宽度7.5in左右; 图例在图外侧, 所以宽度留得比单纯绘图区宽一点)
    fig1, ax1 = plt.subplots(1, 1, figsize=(7.5, 4))  # z-score后的图
    fig2, ax2 = plt.subplots(1, 1, figsize=(7.5, 4))  # 原始值的图
    
    all_data_info = []  # 存储所有文件的信息
    
    for i, csv_file in enumerate(csv_files):
        try:
            # 读取数据
            df = pd.read_csv(csv_file)
            
            if 'time_seconds' not in df.columns or 'smoothed_y' not in df.columns:
                continue
            
            # 筛选 time <= 3.76s 的数据
            mask = df['time_seconds'] <= 3.76
            df_filtered = df[mask]
            
            if len(df_filtered) == 0:
                continue
            
            t = df_filtered['time_seconds'].values
            y_original = df_filtered['smoothed_y'].values
            
            # 计算采样率
            if len(t) > 1:
                sampling_rate = 1.0 / np.mean(np.diff(t))
            else:
                sampling_rate = 100
            
            # 应用低通滤波到原始数据
            y_filtered_original = smooth_data(y_original, method='lowpass', 
                                            cutoff_freq=12, sampling_rate=sampling_rate)
            
            # 对滤波后的数据进行z-score标准化
            y_filtered_zscore = normalize_zscore(y_filtered_original)
            
            linecolor = linecolors[i % len(linecolors)]
            filename = os.path.basename(csv_file).replace('.csv', '')
            
            # 在图1（z-score后）上绘制
            ax1.plot(t, y_filtered_zscore, color=linecolor, linewidth=2.5, label=short_label(filename))
            ax1.fill_between(t, 0, y_filtered_zscore, 
                           color=linecolor, alpha=0.2)
            
            # 在图2（原始值）上绘制
            ax2.plot(t, y_filtered_original, color=linecolor, linewidth=2.5, label=short_label(filename))
            ax2.fill_between(t, 0, y_filtered_original, 
                           color=linecolor, alpha=0.2)
            
            # 保存文件信息
            all_data_info.append({
                'filename': filename,
                'color': linecolor,
                'data_points': len(t),
                'sampling_rate': sampling_rate,
                'original_min': np.min(y_filtered_original),
                'original_max': np.max(y_filtered_original),
                'original_mean': np.mean(y_filtered_original),
                'zscore_min': np.min(y_filtered_zscore),
                'zscore_max': np.max(y_filtered_zscore)
            })
            
            print(f"  已添加到汇总图: {filename}")
            
        except Exception as e:
            print(f"处理汇总图数据时出错 {csv_file}: {e}")
            continue
    
    # 设置图1（z-score后）的属性
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Y (Z-scored)')
    ax1.set_title('Filtered trajectories (Z-scored)', fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7)
    ax1.grid(True, alpha=0.3)
    
    # # 添加统计信息到图1
    # if all_data_info:
    #     stats_text = f'总文件数: {len(all_data_info)}\n'
    #     stats_text += f'时间范围: 0-3.76秒\n'
    #     stats_text += f'滤波方法: 9Hz低通滤波\n'
    #     stats_text += f'标准化: Z-score'
        
    #     ax1.annotate(stats_text, xy=(0.02, 0.98), xycoords='axes fraction',
    #                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.9),
    #                 verticalalignment='top', fontsize=11)
    
    # 设置图2（原始值）的属性
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Y (original)')
    ax2.set_title('Filtered trajectories (original units)', fontweight='bold')
    ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7)
    ax2.grid(True, alpha=0.3)
    
    # # 添加统计信息到图2
    # if all_data_info:
    #     original_min = min(info['original_min'] for info in all_data_info)
    #     original_max = max(info['original_max'] for info in all_data_info)
        
    #     stats_text = f'总文件数: {len(all_data_info)}\n'
    #     stats_text += f'时间范围: 0-3.76秒\n'
    #     stats_text += f'滤波方法: 9Hz低通滤波\n'
    #     stats_text += f'Y值范围: {original_min:.1f} - {original_max:.1f}'
        
    #     ax2.annotate(stats_text, xy=(0.02, 0.98), xycoords='axes fraction',
    #                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.9),
    #                 verticalalignment='top', fontsize=11)
    
    # 调整布局并保存
    fig1.tight_layout()
    fig2.tight_layout()
    
    # 保存图像 (PDF矢量 + PNG)
    output_image1 = os.path.join(summary_folder, "all_filtered_zscore_summary.png")
    output_image2 = os.path.join(summary_folder, "all_filtered_original_summary.png")
    
    fig1.savefig(output_image1, dpi=300, bbox_inches='tight')
    fig1.savefig(output_image1.replace('.png', '.pdf'), bbox_inches='tight')
    fig2.savefig(output_image2, dpi=300, bbox_inches='tight')
    fig2.savefig(output_image2.replace('.png', '.pdf'), bbox_inches='tight')
    
    plt.close(fig1)
    plt.close(fig2)
    
    print(f"  Z-score汇总图已保存: {os.path.basename(output_image1)}")
    print(f"  原始值汇总图已保存: {os.path.basename(output_image2)}")
    
    # 保存详细的数据统计信息
    if all_data_info:
        stats_df = pd.DataFrame(all_data_info)
        stats_output = os.path.join(summary_folder, "filtered_data_statistics.csv")
        stats_df.to_csv(stats_output, index=False, encoding='utf-8-sig')
        print(f"  数据统计信息已保存: {os.path.basename(stats_output)}")
    
    print(f"所有汇总图已保存到: {summary_folder}")

def save_filtered_data(output_folder, csv_files):
    """
    保存滤波后的数据到新的CSV文件
    """
    filtered_folder = os.path.join(output_folder, "filtered_data")
    os.makedirs(filtered_folder, exist_ok=True)
    
    print(f"\n开始保存滤波后数据到: {filtered_folder}")
    
    for csv_file in csv_files:
        try:
            # 读取数据
            df = pd.read_csv(csv_file)
            
            if 'time_seconds' not in df.columns or 'smoothed_y' not in df.columns:
                continue
            
            # 筛选 time <= 3.76s 的数据
            mask = df['time_seconds'] <= 3.76
            df_filtered = df[mask]
            
            if len(df_filtered) == 0:
                continue
            
            t = df_filtered['time_seconds'].values
            y = df_filtered['smoothed_y'].values
            
            # 计算采样率
            if len(t) > 1:
                sampling_rate = 1.0 / np.mean(np.diff(t))
            else:
                sampling_rate = 100
            
            # 归一化
            y_normalized = normalize_zscore(y)
            
            # 应用低通滤波
            y_smooth = smooth_data(y_normalized, method='lowpass', 
                                 cutoff_freq=12, sampling_rate=sampling_rate)
            
            # 创建新的DataFrame保存滤波后数据(滤波前的原始值/归一化值不再保存,
            # 只留时间和滤波后的结果)
            df_output = pd.DataFrame({
                'time_seconds': t,
                'filtered_y_9Hz': y_smooth
            })
            
            # 保存到新文件
            original_name = os.path.basename(csv_file).replace('.csv', '')
            output_filename = f"{original_name}_filtered_9Hz.csv"
            output_path = os.path.join(filtered_folder, output_filename)
            
            df_output.to_csv(output_path, index=False)
            print(f"  已保存滤波数据: {output_filename}")
            
        except Exception as e:
            print(f"保存滤波数据时出错 {csv_file}: {e}")
    
    print(f"所有滤波数据已保存到: {filtered_folder}")

def plot_single_filtered_curves(output_folder):
    """为每个文件单独创建滤波后的图像并保存"""
    csv_files = glob.glob(os.path.join(output_folder, "1018*.csv"))
    
    if not csv_files:
        return
    
    linecolors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#d62728']
    
    # 创建保存滤波图像的文件夹
    filtered_images_folder = os.path.join(output_folder, "filtered_images")
    os.makedirs(filtered_images_folder, exist_ok=True)
    
    print(f"\n开始生成单个文件滤波后图像，保存到: {filtered_images_folder}")
    
    for i, csv_file in enumerate(csv_files):
        try:
            # 读取数据
            df = pd.read_csv(csv_file)
            
            if 'time_seconds' not in df.columns or 'smoothed_y' not in df.columns:
                continue
            
            # 筛选 time <= 3.76s 的数据
            mask = df['time_seconds'] <= 3.76
            df_filtered = df[mask]
            
            if len(df_filtered) == 0:
                continue
            
            t = df_filtered['time_seconds'].values
            y = df_filtered['smoothed_y'].values
            
            # 计算采样率
            if len(t) > 1:
                sampling_rate = 1.0 / np.mean(np.diff(t))
            else:
                sampling_rate = 100
            
            # 归一化
            y_normalized = normalize_zscore(y)
            
            # 应用低通滤波
            y_smooth = smooth_data(y_normalized, method='lowpass', 
                                 cutoff_freq=12, sampling_rate=sampling_rate)
            
            linecolor = linecolors[i % len(linecolors)]
            filename = os.path.basename(csv_file).replace('.csv', '')
            
            # 创建滤波后的单独图像 (原来 figsize=(15,8) 太大,缩到单栏宽度左右)
            fig = plt.figure(figsize=(5, 3.5))
            
            # 绘制滤波后的曲线
            plt.plot(t, y_smooth, color=linecolor, linewidth=2, label='12 Hz low-pass filtered')
            plt.fill_between(t, np.min(y_smooth)-0.2, y_smooth, color=linecolor, alpha=0.4)
            
            # 设置图形属性
            plt.xlabel('Time (s)')
            plt.ylabel('Y (Z-score)')
            plt.title(f'{filename} (time ≤ 3.76 s)', fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # # 添加统计信息
            # stats_text = f'数据点: {len(t)}\n采样率: {sampling_rate:.1f} Hz\n最小值: {np.min(y_smooth):.3f}\n最大值: {np.max(y_smooth):.3f}'
            # plt.annotate(stats_text, xy=(0.02, 0.98), xycoords='axes fraction',
            #             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8),
            #             verticalalignment='top', fontsize=10)
            
            plt.tight_layout()
            
            # 保存滤波后的单独图像 (PDF矢量 + PNG)
            output_image = os.path.join(filtered_images_folder, f"filtered_only_{filename}.png")
            plt.savefig(output_image, dpi=300, bbox_inches='tight')
            plt.savefig(output_image.replace('.png', '.pdf'), bbox_inches='tight')
            plt.close()
            
            print(f"  已保存滤波后图像: {os.path.basename(output_image)}")
            
        except Exception as e:
            print(f"生成滤波后图像时出错 {csv_file}: {e}")
            continue
    
    print(f"所有滤波后图像已保存到: {filtered_images_folder}")

def plot_pairwise_comparisons(output_folder):
    """
    读取output文件夹中以1018开头的CSV文件，
    两两组合绘制比较图，只显示time<=3.76s的部分
    """
    # 查找以1018开头的CSV文件
    csv_files = glob.glob(os.path.join(output_folder, "auto*.csv"))
    
    if not csv_files:
        print(f"在文件夹 {output_folder} 中没有找到以'1018'开头的CSV文件")
        return
    
    print(f"找到 {len(csv_files)} 个CSV文件:")
    for file in csv_files:
        print(f"  {os.path.basename(file)}")
    
    # 先保存滤波后的数据
    save_filtered_data(output_folder, csv_files)
    
    # 生成单个文件滤波后的图像
    #plot_single_filtered_curves(output_folder)
    
    # 生成所有滤波数据的汇总图
    #plot_all_filtered_together(output_folder)
    
    # 定义颜色列表
    linecolors = ['#1f77b4','#d62728','#ff7f0e','#2ca02c','#9467bd']
    
    # 获取所有两两组合
    file_pairs = list(combinations(csv_files, 2))
    
    print(f"\n生成 {len(file_pairs)} 个两两比较图")
    
    # 为每对文件创建图形
    for pair_idx, (file1, file2) in enumerate(file_pairs):
        # 之前是2x1(原始数据 + 滤波后数据),现在滤波前的结果不需要再画/存了,
        # 只保留滤波后的单面板
        fig, ax2 = plt.subplots(1, 1, figsize=(6.0, 3.6))
        
        # 处理每对文件
        for file_idx, csv_file in enumerate([file1, file2]):
            try:
                # 读取数据（有表头）
                df = pd.read_csv(csv_file)
                
                # 检查必需的列是否存在
                if 'time_seconds' not in df.columns or 'smoothed_y' not in df.columns:
                    print(f"文件 {os.path.basename(csv_file)} 缺少必需的列，跳过")
                    continue
                
                # 筛选 time <= 3.76s 的数据
                mask = df['time_seconds'] <= 3.76
                df_filtered = df[mask]
                
                if len(df_filtered) == 0:
                    print(f"文件 {os.path.basename(csv_file)} 在 time<=3.76s 范围内无数据，跳过")
                    continue
                
                t = df_filtered['time_seconds'].values
                y = df_filtered['smoothed_y'].values
                
                # 计算采样率
                if len(t) > 1:
                    sampling_rate = 1.0 / np.mean(np.diff(t))
                else:
                    sampling_rate = 100  # 默认值
                
                # 归一化y值（使用Z-score标准化）, 仅作为滤波前置步骤,不单独画出来
                y_normalized = normalize_zscore(y)
                
                # 应用低通滤波（12Hz）
                y_smooth = smooth_data(y_normalized, method='lowpass', 
                                     cutoff_freq=12, sampling_rate=sampling_rate)
                
                # 选择颜色
                linecolor = linecolors[file_idx % len(linecolors)]
                label = os.path.basename(csv_file).replace('.csv', '')
                
                # 只画滤波后的数据,图例用短标签(比如 'auto-370-564-x' 只显示 'x')
                ax2.plot(t, y_smooth, color=linecolor, linewidth=1.5, 
                        label=f'{short_label(label)} ', alpha=0.9)
                ax2.fill_between(t, np.min(y_smooth)-0.2, y_smooth, 
                               color=linecolor, alpha=0.2)
                
                print(f"  已处理: {label}, 数据点: {len(t)}, 采样率: {sampling_rate:.1f}Hz")
                
            except Exception as e:
                print(f"处理文件 {csv_file} 时出错: {e}")
                continue
        
        # 设置图形属性（滤波后数据）
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Normalized Y (Z-score)')
        ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7)
        ax2.grid(True, alpha=0.3)
        
        # 用两个文件的短标签作为标题
        file1_name = os.path.basename(file1).replace('.csv', '')
        file2_name = os.path.basename(file2).replace('.csv', '')
        ax2.set_title(f'12 Hz low-pass (time ≤ 3.76 s)', fontweight='bold')
        
        plt.tight_layout()
        
        # 保存图片 (PDF矢量 + PNG)
        output_image = os.path.join(output_folder, f"comparison_{file1_name}_vs_{file2_name}.png")
        plt.savefig(output_image, dpi=300, bbox_inches='tight')
        plt.savefig(output_image.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()  # 关闭图形，避免内存积累
        
        print(f"  已保存: {os.path.basename(output_image)}")
    
    print(f"\n所有两两比较图已完成，共 {len(file_pairs)} 张")

# 使用示例
if __name__ == "__main__":
    output_folder = "C:/Users/Lenovo/Desktop/lcn4(3)/auto"
    
    if not os.path.exists(output_folder):
        print(f"错误: 文件夹 {output_folder} 不存在")
    else:
        # 绘制两两比较图（会自动保存滤波数据和图像）
        plot_pairwise_comparisons(output_folder)