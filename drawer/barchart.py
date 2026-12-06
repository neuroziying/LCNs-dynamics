import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy import signal
import glob, os

# =========================================================
# 出版风格设置 (Arial/Helvetica, 矢量字体嵌入, PDF+PNG双格式)
# =========================================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.3,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.bbox': 'tight',
})

# 简谐函数
def sine_func(t, A, omega, phi, y0):
    return A * np.sin(omega*t + phi) + y0

# ---------------------------------------------------------
# 这个滤波函数最早是从你那份"效果完美"的滤波脚本里搬过来的低通滤波,
# 现在加了一个 'bandpass'(带通)选项,默认改用它: 你反馈前4个文件
# 因为基线漂移,FFT/拟合都被带偏到了很低的频率上。基线漂移本身就是
# 很慢的低频成分,单纯低通滤波只会滤掉比截止频率更高的噪声,完全不会
# 处理这种低频漂移;带通滤波在低频端再加一刀(high-pass),把基线漂移
# 也滤掉,只留下你说的5~12Hz这个振荡频段。
# ---------------------------------------------------------
def smooth_data(y, method='bandpass', low_cutoff=3, high_cutoff=15,
                 sampling_rate=100, sigma=1.0):
    """
    数据滤波处理
    方法：
    - 'bandpass': 巴特沃斯带通滤波(默认)。低端切掉基线漂移,高端切掉高频噪声,
      只留下 [low_cutoff, high_cutoff] 这段真正的振荡频率范围。
    - 'lowpass': 巴特沃斯低通滤波(只用 high_cutoff,不处理基线漂移)
    - 'gaussian': 高斯平滑
    - 'savgol': 萨维茨基-戈雷滤波
    """
    nyquist = sampling_rate / 2
    if method == 'bandpass':
        low = low_cutoff / nyquist
        high = high_cutoff / nyquist
        b, a = signal.butter(4, [low, high], btype='band', analog=False)
        y_smooth = signal.filtfilt(b, a, y)
    elif method == 'lowpass':
        normal_cutoff = high_cutoff / nyquist
        b, a = signal.butter(4, normal_cutoff, btype='low', analog=False)
        y_smooth = signal.filtfilt(b, a, y)
    elif method == 'gaussian':
        from scipy.ndimage import gaussian_filter1d
        y_smooth = gaussian_filter1d(y, sigma=sigma)
    elif method == 'savgol':
        window_length = min(11, len(y) // 10 * 2 + 1)
        if window_length % 2 == 0:
            window_length += 1
        y_smooth = signal.savgol_filter(y, window_length, 3)
    else:
        y_smooth = y
    return y_smooth

def estimate_frequency_fft(t, y, min_freq=3, max_freq=15):
    """用FFT在滤波后的信号上估计主频,给sin拟合一个靠谱的初始猜测。
    新增 min_freq/max_freq: 只在这个频段内找FFT主峰。之前不限频段时,
    如果信号里还残留一点基线漂移,漂移的能量在低频端往往比真实振荡
    还强,会让FFT主峰落在一个很低的频率上,把整个拟合带偏。限定到
    你说的预期振荡频段(默认3~15Hz,覆盖你说的5~12Hz并留了点余量)
    之后,就不会再被漂移干扰了。"""
    y_detrend = y - np.mean(y)
    dt = np.mean(np.diff(t))
    n = len(y_detrend)
    if n < 4:
        return (min_freq + max_freq) / 2
    yf = np.fft.rfft(y_detrend)
    xf = np.fft.rfftfreq(n, dt)
    band_mask = (xf >= min_freq) & (xf <= max_freq)
    if not np.any(band_mask):
        # 频段内一个点都没有(数据太短/采样率太低),退回全频段找主峰
        idx = np.argmax(np.abs(yf[1:])) + 1
        return xf[idx] if xf[idx] > 0 else (min_freq + max_freq) / 2
    band_idx = np.where(band_mask)[0]
    best_idx = band_idx[np.argmax(np.abs(yf[band_idx]))]
    freq = xf[best_idx]
    return freq if freq > 0 else (min_freq + max_freq) / 2

# 处理单条轨迹
def process_single_multi(auto_csv, peak_excel=None, output_folder="output",
                          low_cutoff=3, high_cutoff=15, filter_method='bandpass'):
    """
    peak_excel 现在是可选的: 如果提供,人工峰值只会作为参考点叠加画在图上,
    便于你目检滤波/拟合是否靠谱;但实际的sin拟合是直接对带通滤波后的
    连续轨迹做的(数据点多、信噪比高),不再依赖人工标点的数量和位置。

    low_cutoff/high_cutoff: 预期振荡频段(Hz),默认3~15,覆盖你说的
    5~12Hz并留了余量。低端这一刀就是用来去掉基线漂移的。
    """
    os.makedirs(output_folder, exist_ok=True)

    try:
        df = pd.read_csv(auto_csv)
    except Exception as e:
        print(f"读取文件失败: {auto_csv}, 错误: {e}")
        return []

    peak_df = None
    if peak_excel is not None:
        try:
            peak_df = pd.read_excel(peak_excel)
        except Exception as e:
            print(f"读取峰值文件失败: {peak_excel}, 错误: {e} (将不显示人工峰值参考点)")
            peak_df = None

    if 'time_seconds' not in df.columns:
        print(f"文件 {auto_csv} 缺少 time_seconds 列，跳过")
        return []

    time_auto = df['time_seconds'].values
    results = []

    for col in ['cleaned_y', 'smoothed_y']:
        if col not in df.columns:
            print(f"列 {col} 不在文件 {auto_csv} 中，跳过")
            continue

        y_auto = df[col].values

        # ---- 带通滤波(去掉基线漂移,只留振荡频段) ----
        if len(time_auto) > 1:
            sampling_rate = 1.0 / np.mean(np.diff(time_auto))
        else:
            sampling_rate = 100
        y_filtered = smooth_data(y_auto, method=filter_method,
                                  low_cutoff=low_cutoff, high_cutoff=high_cutoff,
                                  sampling_rate=sampling_rate)

        # ---- 用FFT在预期频段内给出初始频率猜测,然后对滤波后的连续轨迹做sin拟合 ----
        freq_fft_guess = estimate_frequency_fft(time_auto, y_filtered,
                                                  min_freq=low_cutoff, max_freq=high_cutoff)
        omega_guess = 2 * np.pi * freq_fft_guess
        A_guess = (np.max(y_filtered) - np.min(y_filtered)) / 2
        y0_guess = np.mean(y_filtered)
        phi_guess = 0
        p0 = [A_guess, omega_guess, phi_guess, y0_guess]

        try:
            params, pcov = curve_fit(sine_func, time_auto, y_filtered, p0=p0, maxfev=10000)
            param_errors = np.sqrt(np.diag(pcov))
            freq_error = param_errors[1] / (2 * np.pi)
        except RuntimeError as e:
            print(f"拟合失败: {auto_csv} - {col}, 错误: {e}")
            continue
        except Exception as e:
            print(f"拟合异常: {auto_csv} - {col}, 错误: {e}")
            continue

        y_fit = sine_func(time_auto, *params)
        residuals = y_filtered - y_fit
        rms_error = np.sqrt(np.mean(residuals**2))

        # ---- 画图 ----
        fig, ax = plt.subplots(figsize=(5.0, 3.2))
        ax.plot(time_auto, y_auto, color='#B0B0B0', alpha=0.55, linewidth=0.7,
                label='Raw trajectory')
        ax.plot(time_auto, y_filtered, color='#2E86AB', linewidth=1.3,
                label=f'{low_cutoff:g}\u2013{high_cutoff:g} Hz band-pass filtered')
        ax.plot(time_auto, y_fit, color='#A23B72', linestyle='--', linewidth=1.3,
                label='Sine fit')

        # 人工峰值仅作参考叠加,不参与拟合
        if peak_df is not None and len(peak_df.columns) >= 2:
            time_col = peak_df.columns[0]
            peak_col = peak_df.columns[1]
            raw_time = pd.to_numeric(peak_df[time_col], errors='coerce')
            valid = raw_time.notna()
            # 注意: 原脚本这里 time_peak 和 y_peak 取自不同长度的数组
            # (time_peak 做了 dropna 但 y_peak 没有同步过滤), 如果有缺失值
            # 两者会错位。这里用同一个布尔 mask 同步过滤,保证一一对应。
            time_peak = (raw_time[valid].values - 833) / 142.6
            y_peak = peak_df.loc[valid, peak_col].values
            ax.scatter(time_peak, y_peak, color='black', s=12, zorder=5,
                       alpha=0.75, label='Manual peaks (reference)')

        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Y position')
        ax.set_title(f"{os.path.basename(auto_csv)} – {col}", fontsize=9)
        ax.legend(fontsize=6.5, frameon=False, loc='best')
        ax.grid(True, alpha=0.25, linewidth=0.5)
        fig.tight_layout()

        base_name = f"{os.path.basename(auto_csv).replace('.csv','')}_{col}"
        fig.savefig(os.path.join(output_folder, f"{base_name}.pdf"))
        fig.savefig(os.path.join(output_folder, f"{base_name}.png"), dpi=300)
        plt.close(fig)

        results.append({
            'file': os.path.basename(auto_csv),
            'column': col,
            'A': params[0],
            'omega': params[1],
            'phi': params[2],
            'y0': params[3],
            'RMS_error': rms_error,
            'frequency_error': freq_error,
            'period': 2 * np.pi / params[1] if params[1] != 0 else 0,
            'frequency': params[1] / (2 * np.pi) if params[1] != 0 else 0
        })

    return results

# 创建频率对比图(柱状图)
def create_frequency_comparison_plot(results_all, output_folder):
    """创建频率对比柱状图：横轴样本序号，纵轴频率"""
    if not results_all:
        print("没有结果数据来创建频率对比图")
        return

    file_groups = {}
    for result in results_all:
        file_groups.setdefault(result['file'], []).append(result)

    files, fit_frequencies, freq_errors = [], [], []
    for filename, results in file_groups.items():
        files.append(filename)
        fit_frequencies.append(np.mean([r['frequency'] for r in results]))
        freq_errors.append(np.mean([r['frequency_error'] for r in results]))

    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    linecolors = ["#4d6f87", "#508e50", "#BC9169", "#6d5a7f", "#8F4E4E"]
    file_indices = list(range(1, len(files) + 1))

    for i, (freq, err) in enumerate(zip(fit_frequencies, freq_errors)):
        color = linecolors[i % len(linecolors)]
        ax.bar(i + 1, freq, yerr=err, capsize=4, alpha=0.75,
               color=color, edgecolor='black', linewidth=1,
               error_kw={'elinewidth': 1, 'ecolor': '#333333', 'capsize': 4})

    ax.set_xlabel('Sample index')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title('Mean oscillation frequency (±SE)')
    ax.set_xticks(file_indices)
    ax.grid(True, alpha=0.25, axis='y', linewidth=0.5)

    y_span = max(fit_frequencies) if fit_frequencies else 1
    for i, (freq, err) in enumerate(zip(fit_frequencies, freq_errors)):
        ax.text(i + 1, freq + err + 0.05 * y_span, f'{freq:.2f}±{err:.2f}',
                ha='center', va='bottom', fontsize=6)

    ax.set_ylim(0, max(fit_frequencies) + max(freq_errors) + 0.3 * y_span if fit_frequencies else 1)

    legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=linecolors[i % len(linecolors)],
                                      alpha=0.75, edgecolor='black',
                                      label=f'{i+1}: {files[i]}')
                        for i in range(len(files))]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=5.5, frameon=False)

    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, "frequency_comparison.pdf"))
    fig.savefig(os.path.join(output_folder, "frequency_comparison.png"), dpi=300)
    plt.close(fig)

    print(f"频率对比图已保存(PDF+PNG)到: {output_folder}")

# 批量处理
def batch_process_multi(auto_folder, peak_folder=None, output_folder="output",
                         low_cutoff=3, high_cutoff=15, filter_method='bandpass'):
    """peak_folder 现在是可选参数: 不提供或路径不存在时,直接跳过人工峰值
    参考叠加,只用带通滤波后的轨迹做拟合,不会报错中断。"""
    os.makedirs(output_folder, exist_ok=True)

    auto_files = sorted(glob.glob(os.path.join(auto_folder, "*.csv")))

    peak_files = []
    if peak_folder is not None and os.path.exists(peak_folder):
        peak_files = sorted(glob.glob(os.path.join(peak_folder, "*.xlsx")))
        if len(peak_files) != len(auto_files):
            print(f"提示: 自动轨迹文件数 ({len(auto_files)}) 与峰值文件数 ({len(peak_files)}) 不一致，"
                  f"峰值仅作图上参考叠加，按顺序配对，多出的部分不显示参考点。")

    results_all = []
    for i, af in enumerate(auto_files):
        pf = peak_files[i] if i < len(peak_files) else None
        print(f"处理文件 {i+1}/{len(auto_files)}: {os.path.basename(af)}"
              + (f"  (峰值参考: {os.path.basename(pf)})" if pf else "  (无人工峰值参考)"))
        results = process_single_multi(af, pf, output_folder,
                                        low_cutoff=low_cutoff, high_cutoff=high_cutoff,
                                        filter_method=filter_method)
        results_all.extend(results)
        print("-" * 50)

    if results_all:
        results_df = pd.DataFrame(results_all)
        results_csv_path = os.path.join(output_folder, "fit_results.csv")
        results_df.to_csv(results_csv_path, index=False, encoding='utf-8-sig')
        print(f"批量处理完成，结果已保存到 {results_csv_path}")

        create_frequency_comparison_plot(results_all, output_folder)

        print("\n拟合统计信息:")
        print(f"总拟合次数: {len(results_all)}")
        print(f"平均RMS误差: {results_df['RMS_error'].mean():.3f}")
        print(f"平均振幅: {results_df['A'].mean():.3f}")
        print(f"平均频率: {results_df['frequency'].mean():.3f} Hz")
        print(f"平均频率误差: {results_df['frequency_error'].mean():.3f} Hz")
    else:
        print("没有成功拟合的结果")

# 使用示例
if __name__ == "__main__":
    auto_folder = "C:/Users/Lenovo/Desktop/11/auto"
    peak_folder = "C:/Users/Lenovo/Desktop/11/peaks"   # 可选,没有也不会报错
    output_folder = "C:/Users/Lenovo/Desktop/11/output"
    low_cutoff = 3    # 带通滤波/FFT找主峰的下限(Hz),低于这个的基线漂移会被滤掉
    high_cutoff = 15  # 带通滤波/FFT找主峰的上限(Hz),覆盖你说的5~12Hz并留了余量

    if not os.path.exists(auto_folder):
        print(f"错误: 自动轨迹文件夹不存在: {auto_folder}")
    else:
        batch_process_multi(auto_folder, peak_folder, output_folder,
                             low_cutoff=low_cutoff, high_cutoff=high_cutoff)