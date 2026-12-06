import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import glob, os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

# 简谐函数
def sine_func(t, A, omega, phi, y0):
    return A * np.sin(omega*t + phi) + y0

# 处理单条轨迹
def process_single_multi(auto_csv, peak_excel, output_folder="output"):
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)
    
    try:
        df = pd.read_csv(auto_csv)
        # 使用 pd.read_excel() 读取 .xlsx 文件
        peak_df = pd.read_excel(peak_excel)
    except Exception as e:
        print(f"读取文件失败: {auto_csv} 或 {peak_excel}, 错误: {e}")
        return []
    
    results = []

    for col in ['cleaned_y', 'smoothed_y']:
        if col not in df.columns:
            print(f"列 {col} 不在文件 {auto_csv} 中，跳过")
            continue
        
        y_auto = df[col].values
        time_auto = df['time_seconds'].values

        # 人工峰值对应的列 - 按列索引指定
        if len(peak_df.columns) >= 2:
            time_col = peak_df.columns[0]  # 第一列作为时间列
            peak_col = peak_df.columns[1]  # 第二列作为峰值列
            print(f"使用时间列（第1列）: {time_col}")
            print(f"使用峰值列（第2列）: {peak_col}")
        else:
            print(f"在 {peak_excel} 中列数不足，需要至少2列，实际列数: {len(peak_df.columns)}")
            continue
        
        time_peak = peak_df[time_col].values
        # 在获取时间列数据后添加帧数到时间的转换
        time_peak = pd.to_numeric(peak_df[time_col], errors='coerce').dropna().values

        # 将帧数转换为时间（帧率16Hz）
        time_peak = (time_peak-833) / 142.6   # 帧数 ÷ 帧率 = 时间(秒)

        print(f"帧数范围: {peak_df[time_col].min()} ~ {peak_df[time_col].max()}")
        print(f"时间范围: {time_peak.min():.2f} ~ {time_peak.max():.2f} 秒")

        y_peak = peak_df[peak_col].values

        # 自动估算频率
        if len(time_peak) > 1:
            avg_period = np.mean(np.diff(time_peak))
            omega_guess = 2 * np.pi / avg_period
        else:
            omega_guess = 0.2

        # 初值
        A_guess = (np.max(y_peak)-np.min(y_peak))/2
        y0_guess = np.mean(y_peak)
        phi_guess = 0
        p0 = [A_guess, omega_guess, phi_guess, y0_guess]

        # sin 拟合
        try:
            params, _ = curve_fit(sine_func, time_peak, y_peak, p0=p0, maxfev=5000)
        except RuntimeError as e:
            print(f"拟合失败: {auto_csv} - {col}, 错误: {e}")
            continue
        except Exception as e:
            print(f"拟合异常: {auto_csv} - {col}, 错误: {e}")
            continue

        y_fit = sine_func(time_auto, *params)
        residuals = y_peak - sine_func(time_peak, *params)
        rms_error = np.sqrt(np.mean(residuals**2))

        # 绘图
        plt.figure(figsize=(12, 6))
        plt.plot(time_auto, y_auto, color='gray', alpha=0.7, label=f'{col} 自动轨迹', linewidth=1)
        plt.scatter(time_peak, y_peak, color='blue', s=60, label='人工峰值', zorder=5)
        plt.plot(time_auto, y_fit, color='red', linestyle='--', label='正弦拟合', linewidth=2)
        
        # 添加拟合参数文本
        param_text = f'A = {params[0]:.3f}\nω = {params[1]:.3f}\nφ = {params[2]:.3f}\ny0 = {params[3]:.3f}\nRMS = {rms_error:.3f}'
        plt.annotate(param_text, xy=(0.02, 0.98), xycoords='axes fraction', 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
                    verticalalignment='top', fontsize=10)
        
        plt.xlabel('时间 (秒)')
        plt.ylabel('Y 坐标')
        plt.title(f"{os.path.basename(auto_csv)} - {col}")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 保存图片
        output_filename = f"{os.path.basename(auto_csv).replace('.csv','')}_{col}.png"
        plt.savefig(os.path.join(output_folder, output_filename), dpi=300, bbox_inches='tight')
        plt.close()

        # 保存结果
        results.append({
            'file': os.path.basename(auto_csv),
            'column': col,
            'A': params[0],
            'omega': params[1],
            'phi': params[2],
            'y0': params[3],
            'RMS_error': rms_error,
            'period': 2 * np.pi / params[1] if params[1] != 0 else 0,
            'frequency': params[1] / (2 * np.pi) if params[1] != 0 else 0
        })

    return results

# 批量处理
def batch_process_multi(auto_folder, peak_folder, output_folder="output"):
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)
    
    auto_files = sorted(glob.glob(os.path.join(auto_folder, "*.csv")))
    # 修改：查找 .xlsx 文件而不是 .csv 文件
    peak_files = sorted(glob.glob(os.path.join(peak_folder, "*.xlsx")))
    
    if len(auto_files) != len(peak_files):
        print(f"警告: 自动轨迹文件数 ({len(auto_files)}) 与峰值文件数 ({len(peak_files)}) 不匹配")
        print(f"自动轨迹文件: {[os.path.basename(f) for f in auto_files]}")
        print(f"峰值文件: {[os.path.basename(f) for f in peak_files]}")

    results_all = []

    for i, (af, pf) in enumerate(zip(auto_files, peak_files)):
        print(f"处理文件 {i+1}/{len(auto_files)}:")
        print(f"  自动轨迹: {os.path.basename(af)}")
        print(f"  峰值文件: {os.path.basename(pf)}")
        results = process_single_multi(af, pf, output_folder)
        results_all.extend(results)
        print("-" * 50)

    if results_all:
        results_df = pd.DataFrame(results_all)
        results_csv_path = os.path.join(output_folder, "fit_results.csv")
        results_df.to_csv(results_csv_path, index=False, encoding='utf-8-sig')
        print(f"批量处理完成，结果已保存到 {results_csv_path}")
        
        # 打印统计信息
        print("\n拟合统计信息:")
        print(f"总拟合次数: {len(results_all)}")
        print(f"平均RMS误差: {results_df['RMS_error'].mean():.3f}")
        print(f"平均振幅: {results_df['A'].mean():.3f}")
        print(f"平均频率: {results_df['frequency'].mean():.3f} Hz")
    else:
        print("没有成功拟合的结果")

# 使用示例
if __name__ == "__main__":
    auto_folder = "C:/Users/Lenovo/Desktop/11/auto"
    peak_folder = "C:/Users/Lenovo/Desktop/11/peaks"
    output_folder = "C:/Users/Lenovo/Desktop/11/output"
    
    # 检查输入文件夹是否存在
    if not os.path.exists(auto_folder):
        print(f"错误: 自动轨迹文件夹不存在: {auto_folder}")
    elif not os.path.exists(peak_folder):
        print(f"错误: 峰值文件夹不存在: {peak_folder}")
    else:
        batch_process_multi(auto_folder, peak_folder, output_folder)