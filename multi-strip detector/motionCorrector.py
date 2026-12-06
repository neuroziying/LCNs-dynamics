"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

filepath = "C:/Users/Lenovo/Desktop/codes/full_video_all_processing_stages.csv"
df = pd.read_csv(filepath)
t = df['time_seconds'].values
y = df['smoothed_y'].values

dy = np.diff(y)
dt = np.diff(t)
slope = dy/dt
t_slope = t[:-1] + dt/2  

cross = []
t_threshold = 0.05
t_p = 0


for i in range(1,len(slope)):
    if slope[i-1]<0 and slope[i]>0:
        if t_slope[i]-t_p > t_threshold:
            t_p = t_slope[i]
            cross.append(t_p)

y_corrected = y.copy()  
start_idx = 0
should_flip = False

for c in cross:
    cross_idx = np.argmin(np.abs(t-c))
    if should_flip:
        y_start = y[start_idx]
        y_corrected[start_idx:cross_idx] = 2*y_start - y[start_idx:cross_idx]
   
    should_flip = not should_flip
    start_idx = cross_idx

if should_flip and start_idx < len(y):
    y_start = y[start_idx]
    y_corrected[start_idx:] = 2 * y_start - y[start_idx:]


plt.figure(figsize=(12, 6))
plt.plot(t, y, 'b-', label='Original_signal', linewidth=1.5)
plt.plot(t, y_corrected, 'r-', label='corrected_signal', linewidth=1.5)
#for ct in cross:
#    plt.axvline(x=ct, color='green', linestyle='--', alpha=0.7)
plt.xlabel('t(s)')
plt.ylabel('dy(a.u.)')
plt.legend()
plt.title('real signal')
plt.show()

"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import interpolate
from scipy.signal import savgol_filter  # 添加这个导入

filepath = "C:/Users/Lenovo/Desktop/codes/full_video_all_processing_stages.csv"
df = pd.read_csv(filepath)
t_original = df['time_seconds'].values
y_original = df['smoothed_y'].values


interp_func = interpolate.interp1d(t_original, y_original, kind='cubic', fill_value="extrapolate")
upsample_factor = 5
t_highres = np.linspace(t_original[0], t_original[-1], len(t_original) * upsample_factor)
y_highres = interp_func(t_highres)


t = t_highres
y = y_highres

window_length = 21  # 滑动窗口大小，必须是奇数（建议11-31）
polyorder = 2    # 多项式阶数（建议2或3）
y_smooth = savgol_filter(y, window_length, polyorder)
y = y_smooth


dy = np.diff(y)
dt = np.diff(t)
slope = dy/dt
t_slope = t[:-1] + dt/2  

cross = []  # 存储有效的谷底点
peaks = []  # 存储峰值点
t_threshold = 0.03
height_threshold = 0.5 # 峰谷高度差阈值，根据您的数据调整

# 状态变量
last_peak_value = y[0]  # 上一个峰值
last_peak_time = t[0]
last_valley_value = y[0]  # 上一个谷值
last_valley_time = t[0]

for i in range(1, len(slope)):
    current_time = t_slope[i]
    current_y = y[np.argmin(np.abs(t - current_time))]
    
    # 检测峰值（斜率由正变负）
    if slope[i-1] > 0 and slope[i] < 0:
        last_peak_value = current_y
        last_peak_time = current_time
        peaks.append(current_time)
    
    # 检测谷底（斜率由负变正）
    elif slope[i-1] < 0 and slope[i] > 0:

        if current_time - last_valley_time > t_threshold  :
            next_peak_value = None
            next_peak_time = None

            for j in range(i+1, min(i+500, len(slope))):
                if slope[j-1] > 0 and slope[j] < 0:
                    next_peak_time = t_slope[j]
                    next_peak_value = y[np.argmin(np.abs(t - next_peak_time))]
                    break
            if next_peak_value is not None:
                dh1 = last_peak_value - current_y
                dh2 = next_peak_value - current_y
                if dh1 > height_threshold and dh2 > height_threshold:
                    cross.append(current_time)
                    last_valley_value = current_y
                    last_valley_time = current_time
             

y_corrected = y.copy()  
start_idx = 0
should_flip = False

for c in cross:
    cross_idx = np.argmin(np.abs(t-c))
    if should_flip:
        y_start = y[start_idx]
        y_corrected[start_idx:cross_idx] = 2*y_start - y[start_idx:cross_idx]
   
    should_flip = not should_flip
    start_idx = cross_idx

if should_flip and start_idx < len(y):
    y_start = y[start_idx]
    y_corrected[start_idx:] = 2 * y_start - y[start_idx:]

plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(t, y, 'b-', label='Original Signal', linewidth=1.5)
# 标记谷底
valley_indices = [np.argmin(np.abs(t - ct)) for ct in cross]
plt.plot(t[valley_indices], y[valley_indices], 'ro', markersize=6, label='Valid Valleys')
plt.ylabel('Displacement')
plt.legend()
plt.title('Signal with Peak-Valley Filtered Valleys')
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
plt.plot(t, y, 'b-', label='Original', linewidth=1, alpha=0.5)
plt.plot(t, y_corrected, 'r-', label='Corrected Signal', linewidth=1.5)
plt.xlabel('Time (s)')
plt.ylabel('Displacement (a.u.)')
plt.legend()
plt.title('Corrected Signal (Peak-Valley Height Filter)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

result_df = pd.DataFrame({
    'time_seconds': t,
    'smoothed_y_original': y,  # 插值后的原始数据
    'smoothed_y_corrected': y_corrected  # 校正后的数据
})

# 保存到新文件
output_path = "C:/Users/Lenovo/Desktop/codes/full_video_corrected.csv"
result_df.to_csv(output_path, index=False)
print(f"校正后的数据已保存到: {output_path}")