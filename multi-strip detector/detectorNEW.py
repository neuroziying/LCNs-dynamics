import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob
import os
from scipy.interpolate import interp1d

def two_stage_tracking_full_video(video_path, output_video_path=None, coarse_range=50, fine_range=10, batch_size=50):
    """两阶段跟踪：应用到整个视频（分批处理）"""
    capture = cv2.VideoCapture(video_path)
    
    # 获取视频属性
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"视频总帧数: {total_frames}, 时长: {total_frames/fps:.2f} 秒")
    print(f"分批处理: 每 {batch_size} 帧为一组")
    
    # 第一阶段：粗略处理，计算中位数位置
    print("第一阶段：粗略定位...")
    coarse_y_positions, batch_medians, batch_ranges = coarse_tracking_full(capture, coarse_range, batch_size)
    
    if coarse_y_positions is None or len(coarse_y_positions) == 0:
        print("粗略定位失败！")
        capture.release()
        return None
    
    # 计算粗略中位数位置
    valid_coarse = [y for y in coarse_y_positions if y is not None]
    if len(valid_coarse) == 0:
        print("无有效粗略定位数据！")
        capture.release()
        return None
    
    global_median_y = np.median(valid_coarse)
    mean_y = np.mean(valid_coarse)

    print(f"全局中位数位置: {global_median_y:.2f}")
    print(f"全局平均位置: {mean_y:.2f} (参考)")
    print(f"中位数 vs 平均值差异: {abs(global_median_y - mean_y):.2f} 像素")
    
    # 对批次中位数进行插值，得到每帧的中位数参考
    median_y_array = interpolate_batch_medians(batch_medians, batch_ranges, total_frames, batch_size)
    
    print(f"生成插值中位数数组: {len(median_y_array)} 帧")
    print(f"中位数范围: {np.min(median_y_array):.2f} - {np.max(median_y_array):.2f}")
    
    # 重置视频
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # 第二阶段：在插值中位数附近精细搜索整个视频
    print("第二阶段：精细搜索整个视频...")
    fine_y_positions = fine_tracking_full(capture, median_y_array, fine_range, output_video_path, total_frames, batch_size)
    
    capture.release()
    return fine_y_positions, median_y_array, fps, total_frames

def coarse_tracking_full(capture, search_range, batch_size=50):
    """粗略跟踪：整个视频（分批处理）"""
    y_positions = []
    frame_index = 0
    prev_y = None
    batch_y_values = []  # 当前批次的y值
    batch_medians = []   # 存储每个批次的中位数
    batch_ranges = []    # 存储每个批次的帧范围
    
    # 读取第一帧作为参考
    ret, prev_frame = capture.read()
    if not ret:
        return None, None, None
    
    if len(prev_frame.shape) == 3:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        prev_gray = prev_frame.astype(np.float32)
    
    while True:
        ret, curr_frame = capture.read()
        if not ret:
            # 处理最后一批不足batch_size的情况
            if batch_y_values:
                batch_median = np.median(batch_y_values)
                batch_start = frame_index - len(batch_y_values) + 1
                batch_end = frame_index
                print(f"批次 {frame_index//batch_size}: 帧 {batch_start}-{batch_end}, y_median = {batch_median:.2f}")
                batch_medians.append(batch_median)
                batch_ranges.append((batch_start, batch_end))
            break
        
        if len(curr_frame.shape) == 3:
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            curr_gray = curr_frame.astype(np.float32)
        
        # 计算帧间差分
        frame_diff = np.abs(curr_gray - prev_gray)
        diff_blur = cv2.GaussianBlur(frame_diff, (15, 15), 0)
        correlation_map = cv2.normalize(diff_blur, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        # 粗略搜索：使用较大的搜索范围
        if prev_y is None:
            # 第一帧：使用全局最大值
            y_position = np.argmax(np.mean(correlation_map, axis=1))
        else:
            # 在较大范围内搜索
            search_min = max(0, prev_y - search_range)
            search_max = min(correlation_map.shape[0], prev_y + search_range)
            search_region = correlation_map[search_min:search_max, :]
            
            if search_region.size > 0:
                local_max_val = np.max(search_region)
                if local_max_val > 0:
                    local_max_coords = np.where(search_region == local_max_val)
                    y_local = local_max_coords[0][0]
                    y_position = search_min + y_local
                else:
                    y_position = prev_y
            else:
                y_position = prev_y
        
        y_positions.append(y_position)
        batch_y_values.append(y_position)
        
        # 每batch_size帧输出一次中位数
        if len(batch_y_values) >= batch_size:
            batch_median = np.median(batch_y_values)
            batch_start = frame_index - batch_size + 1
            batch_end = frame_index + 1
            print(f"批次 {frame_index//batch_size}: 帧 {batch_start}-{batch_end}, y_median = {batch_median:.2f}")
            batch_medians.append(batch_median)
            batch_ranges.append((batch_start, batch_end))
            batch_y_values = []  # 清空当前批次
        
        prev_gray = curr_gray
        prev_y = y_position
        frame_index += 1
        
        if frame_index % 100 == 0:
            print(f"粗略处理: {frame_index} 帧")
    
    print(f"粗略处理完成! 共处理 {frame_index} 帧, 得到 {len(batch_medians)} 个批次中位数")
    return y_positions, batch_medians, batch_ranges

def interpolate_batch_medians(batch_medians, batch_ranges, total_frames, batch_size):
    """对批次中位数进行插值，得到每帧的中位数参考"""
    if not batch_medians:
        return np.full(total_frames, 0)  # 返回全0数组作为默认值
    
    # 为每个批次创建一个时间点（使用批次的中间帧）
    batch_time_points = []
    for start, end in batch_ranges:
        mid_point = (start + end) / 2
        batch_time_points.append(mid_point)
    
    # 添加起始点和结束点以确保覆盖整个视频
    if batch_time_points[0] > 0:
        batch_time_points.insert(0, 0)
        batch_medians.insert(0, batch_medians[0])
    
    if batch_time_points[-1] < total_frames - 1:
        batch_time_points.append(total_frames - 1)
        batch_medians.append(batch_medians[-1])
    
    # 使用线性插值
    interp_func = interp1d(batch_time_points, batch_medians, 
                          kind='linear', 
                          fill_value='extrapolate')
    
    # 为所有帧生成插值中位数
    all_frames = np.arange(total_frames)
    interpolated_medians = interp_func(all_frames)
    
    # 对插值结果进行平滑
    interpolated_medians = smooth_medians(interpolated_medians, window_size=11)
    
    return interpolated_medians

def smooth_medians(medians, window_size=5):
    """对中位数数组进行平滑处理"""
    if len(medians) <= window_size:
        return medians
    
    # 使用滑动窗口平均
    smoothed = np.convolve(medians, np.ones(window_size)/window_size, mode='same')
    
    # 处理边界效应
    half_window = window_size // 2
    for i in range(half_window):
        smoothed[i] = np.mean(medians[:i+half_window+1])
        smoothed[-(i+1)] = np.mean(medians[-(i+half_window+1):])
    
    return smoothed

def fine_tracking_full(capture, median_y_array, fine_range, output_video_path=None, total_frames=None, batch_size=50):
    """精细跟踪：整个视频（分批处理）- 使用插值中位数数组"""
    # 获取视频属性
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 设置输出视频
    out = None
    if output_video_path:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width * 2, height))
    
    # 读取第一帧
    ret, prev_frame = capture.read()
    if not ret:
        return None
    
    if len(prev_frame.shape) == 3:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        prev_gray = prev_frame.astype(np.float32)
    
    y_positions = []
    frame_index = 0
    batch_y_values = []  # 当前批次的y值
    
    print("开始精细跟踪整个视频...按 'q' 键退出")
    print(f"精细搜索范围: 使用插值中位数 ± {fine_range} 像素")
    print(f"分批处理: 每 {batch_size} 帧输出一次中位数")
    
    while True:
        ret, curr_frame = capture.read()
        if not ret:
            # 处理最后一批不足batch_size的情况
            if batch_y_values:
                batch_median = np.median(batch_y_values)
                print(f"[精细] 批次 {frame_index//batch_size}: 帧 {frame_index-len(batch_y_values)+1}-{frame_index}, y_median = {batch_median:.2f}")
            break
        
        # 获取当前帧对应的插值中位数
        if frame_index < len(median_y_array):
            current_median_y = median_y_array[frame_index]
        else:
            current_median_y = median_y_array[-1]  # 使用最后一个值
        
        if len(curr_frame.shape) == 3:
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            curr_gray = curr_frame.astype(np.float32)
        
        # 计算帧间差分
        frame_diff = np.abs(curr_gray - prev_gray)
        diff_blur = cv2.GaussianBlur(frame_diff, (15, 15), 0)
        correlation_map = cv2.normalize(diff_blur, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        # 精细搜索：在当前帧的插值中位数附近小范围搜索
        search_min = max(0, int(current_median_y) - fine_range)
        search_max = min(correlation_map.shape[0], int(current_median_y) + fine_range)
        
        search_region = correlation_map[search_min:search_max, :]
        
        if search_region.size > 0:
            # 在精细搜索区域内找最大值
            local_max_val = np.max(search_region)
            if local_max_val > 10:  # 设置最小阈值避免噪声
                local_max_coords = np.where(search_region == local_max_val)
                y_local = local_max_coords[0][0]
                y_position = search_min + y_local
            else:
                # 如果精细区域无显著变化，使用前一帧位置（如果有）或当前中位数
                if y_positions:
                    y_position = y_positions[-1]
                else:
                    y_position = current_median_y
        else:
            y_position = current_median_y
        
        y_positions.append(y_position)
        batch_y_values.append(y_position)
        
        # 每batch_size帧输出一次中位数
        if len(batch_y_values) >= batch_size:
            batch_median = np.median(batch_y_values)
            batch_start = frame_index - batch_size + 1
            batch_end = frame_index + 1
            print(f"[精细] 批次 {frame_index//batch_size}: 帧 {batch_start}-{batch_end}, y_median = {batch_median:.2f}")
            batch_y_values = []  # 清空当前批次
        
        # 可视化（可选，每50帧显示一次避免卡顿）
        if frame_index % 50 == 0 or frame_index < 10:
            try:
                marked_frame = curr_frame.copy()
                correlation_color = cv2.applyColorMap(correlation_map, cv2.COLORMAP_JET)
                
                # 标记搜索区域
                cv2.rectangle(correlation_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
                cv2.rectangle(marked_frame, (0, search_min), (width, search_max), (255, 255, 0), 1)
                
                # 标记中位数参考线
                cv2.line(correlation_color, (0, int(current_median_y)), (width, int(current_median_y)), (0, 255, 255), 1)
                cv2.line(marked_frame, (0, int(current_median_y)), (width, int(current_median_y)), (0, 255, 255), 1)
                
                # 标记选择的位置
                cv2.line(marked_frame, (0, y_position), (width, y_position), (0, 255, 0), 2)
                
                # 添加文本信息
                displacement = y_position - current_median_y
                progress = (frame_index / total_frames * 100) if total_frames else 0
                
                cv2.putText(marked_frame, f'Y: {y_position}', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(marked_frame, f'Displacement: {displacement:.1f}', (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(marked_frame, f'Frame: {frame_index}/{total_frames}', (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(marked_frame, f'Median: {current_median_y:.1f}', (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                cv2.putText(correlation_color, f'Search Range: ±{fine_range}', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                cv2.putText(correlation_color, f'Median: {current_median_y:.1f}', (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(correlation_color, f'Progress: {progress:.1f}%', (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # 显示结果
                combined = np.hstack([marked_frame, correlation_color])
                cv2.imshow('Full Video Tracking - Left: Original, Right: Correlation Map', combined)
            except Exception as e:
                print(f"可视化错误: {e}")
        
        if out is not None:
            # 始终保存到输出视频
            try:
                marked_frame = curr_frame.copy()
                correlation_color = cv2.applyColorMap(correlation_map, cv2.COLORMAP_JET)
                cv2.rectangle(correlation_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
                cv2.line(marked_frame, (0, y_position), (width, y_position), (0, 255, 0), 2)
                combined = np.hstack([marked_frame, correlation_color])
                out.write(combined)
            except Exception as e:
                print(f"保存视频错误: {e}")
        
        # 更新参考帧
        prev_gray = curr_gray
        
        # 键盘控制
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("用户中断处理")
            break
        
        frame_index += 1
        
        if frame_index % 100 == 0:
            progress = (frame_index / total_frames * 100) if total_frames else 0
            print(f"精细处理: {frame_index}/{total_frames} 帧 ({progress:.1f}%)")
    
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    
    print(f"精细处理完成! 共处理 {frame_index} 帧")
    return y_positions

def detect_and_remove_jump_outliers(y_positions, max_jump=10):
    """检测并移除跳跃异常点"""
    cleaned_y = y_positions.copy()
    outliers = []
    
    for i in range(1, len(y_positions)):
        jump = abs(y_positions[i] - y_positions[i-1])
        if jump > max_jump:
            outliers.append(i)
            # 使用线性插值替换异常点
            if i < len(y_positions) - 1:
                cleaned_y[i] = (y_positions[i-1] + y_positions[i+1]) / 2
            else:
                cleaned_y[i] = y_positions[i-1]
            
            if len(outliers) <= 10:  # 只输出前10个异常点，避免输出太多
                print(f"帧 {i}: 检测到跳跃异常 (跳跃: {jump:.1f} 像素)")
    
    print(f"共检测到 {len(outliers)} 个跳跃异常点")
    return cleaned_y, outliers

def advanced_smoothing(y_positions, window_size=5):
    """使用滑动窗口平均进行平滑"""
    smoothed = []
    half_window = window_size // 2
    
    for i in range(len(y_positions)):
        start = max(0, i - half_window)
        end = min(len(y_positions), i + half_window + 1)
        window = y_positions[start:end]
        smoothed.append(np.mean(window))
    
    return smoothed

def plot_full_video_comparison(y_original, y_cleaned, y_smoothed, median_y_array, fps, total_frames):
    """绘制整个视频的三个处理结果对比"""
    t = np.arange(len(y_original)) / fps
    duration = total_frames / fps
    
    # 计算位移（相对于动态中位数）
    displacement_original = np.array(y_original) - median_y_array[:len(y_original)]
    displacement_cleaned = np.array(y_cleaned) - median_y_array[:len(y_cleaned)]
    displacement_smoothed = np.array(y_smoothed) - median_y_array[:len(y_smoothed)]
    
    plt.figure(figsize=(16, 12))
    
    # 原始数据 - 整个视频
    plt.subplot(3, 1, 1)
    plt.plot(t, displacement_original, 'b-', linewidth=0.8, alpha=0.7, label='原始数据')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.ylabel('位移 (像素)')
    plt.title(f'原始跟踪数据 - 整个视频 ({duration:.1f}秒) - 使用动态中位数参考')
    plt.grid(True, alpha=0.2)
    plt.legend(fontsize=9)
    
    # 清理异常点后 - 整个视频
    plt.subplot(3, 1, 2)
    plt.plot(t, displacement_cleaned, 'g-', linewidth=0.8, alpha=0.8, label='清理跳跃异常后')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.ylabel('位移 (像素)')
    plt.title('清理跳跃异常后 - 整个视频')
    plt.grid(True, alpha=0.2)
    plt.legend(fontsize=9)
    
    # 平滑后 - 整个视频
    plt.subplot(3, 1, 3)
    plt.plot(t, displacement_smoothed, 'r-', linewidth=1, alpha=1.0, label='滑动窗口平滑后')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('时间 (秒)')
    plt.ylabel('位移 (像素)')
    plt.title('滑动窗口平滑后 - 整个视频')
    plt.grid(True, alpha=0.2)
    plt.legend(fontsize=9)
    
    plt.tight_layout()
    plt.savefig('full_video_tracking_comparison.png', dpi=600, bbox_inches='tight')
    plt.show()

def save_all_data(y_original, y_cleaned, y_smoothed, median_y_array, fps, total_frames):
    """保存所有处理阶段的数据"""
    # 计算位移
    displacement_original = np.array(y_original) - median_y_array[:len(y_original)]
    displacement_cleaned = np.array(y_cleaned) - median_y_array[:len(y_cleaned)]
    displacement_smoothed = np.array(y_smoothed) - median_y_array[:len(y_smoothed)]
    
    t = np.arange(len(y_original)) / fps
    
    # 保存CSV文件
    data_to_save = np.column_stack((
        t,
        y_original,
        y_cleaned,
        y_smoothed,
        median_y_array[:len(y_original)],
        displacement_original,
        displacement_cleaned,
        displacement_smoothed
    ))
    
    np.savetxt('full_video_all_processing_stages.csv', 
               data_to_save, 
               delimiter=',',
               header='time_seconds,original_y,cleaned_y,smoothed_y,dynamic_median,original_displacement,cleaned_displacement,smoothed_displacement',
               comments='')
    
    print("完整视频所有处理阶段数据已保存到: full_video_all_processing_stages.csv")
    print("列说明: 时间(秒), 原始Y, 清理后Y, 平滑后Y, 动态中位数, 原始位移, 清理后位移, 平滑后位移")

def main():
    print("开始视频处理程序...")
    videofile = glob.glob('**/1018*.avi', recursive=True)
    
    if not videofile:
        print("错误: 未找到匹配 '1018*.avi' 的视频文件")
        print("当前目录文件列表:")
        for file in os.listdir('.'):
            print(f"  {file}")
        return
    
    for video in videofile:
        videopath = os.path.abspath(video)
                
        if not os.path.exists(videopath):
            print(f"错误: 视频文件不存在: {videopath}")
            continue
        
        print(f"开始处理视频: {videopath}")
        
        # 完整视频两阶段跟踪，指定批次大小为50帧
        print("\n开始完整视频两阶段跟踪分析（分批处理，每50帧输出中位数）...")
        result = two_stage_tracking_full_video(videopath, "full_video_tracking_analysis.avi", 
                                             coarse_range=50, fine_range=15, batch_size=50)
        
        if result is None:
            print("处理失败！")
            continue
        
        y_positions, median_y_array, fps, total_frames = result
        print(f"\n完整视频跟踪完成! 共处理 {len(y_positions)} 帧")
        print(f"动态中位数范围: {np.min(median_y_array):.2f} - {np.max(median_y_array):.2f}")
        
        # 数据处理
        print("\n开始数据处理...")
        
        # 1. 检测并移除跳跃异常点
        y_cleaned, jump_outliers = detect_and_remove_jump_outliers(y_positions, max_jump=10)
        
        # 2. 高级平滑
        y_smoothed = advanced_smoothing(y_cleaned, window_size=5)
        
        # 3. 绘制完整视频对比图
        plot_full_video_comparison(y_positions, y_cleaned, y_smoothed, median_y_array, fps, total_frames)
        
        # 4. 保存所有数据
        save_all_data(y_positions, y_cleaned, y_smoothed, median_y_array, fps, total_frames)
        
        print(f"\n{video}处理完成! 算法已成功应用到整个视频")

if __name__ == "__main__":
    main()