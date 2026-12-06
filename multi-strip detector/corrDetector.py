import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob
import os

def two_stage_tracking_full_video(video_path, output_video_path=None, coarse_range=50, fine_range=10):
    """两阶段跟踪：应用到整个视频"""
    capture = cv2.VideoCapture(video_path)
    
    # 获取视频属性
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"视频总帧数: {total_frames}, 时长: {total_frames/fps:.2f} 秒")
    
    # 第一阶段：粗略处理，计算中位数位置
    print("第一阶段：粗略定位...")
    coarse_y_positions = coarse_tracking_full(capture, coarse_range)
    
    if coarse_y_positions is None or len(coarse_y_positions) == 0:
        print("粗略定位失败！")
        return None
    
    # 计算粗略中位数位置
    valid_coarse = [y for y in coarse_y_positions if y is not None]
    if len(valid_coarse) == 0:
        print("无有效粗略定位数据！")
        return None
    
    median_y = np.median(valid_coarse)
    mean_y = np.mean(valid_coarse)

    print(f"粗略中位数位置: {median_y:.2f}")
    print(f"粗略平均位置: {mean_y:.2f} (参考)")
    print(f"中位数 vs 平均值差异: {abs(median_y - mean_y):.2f} 像素")
    
    # 重置视频
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # 第二阶段：在中位数附近精细搜索整个视频
    print("第二阶段：精细搜索整个视频...")
    fine_y_positions = fine_tracking_full(capture, median_y, fine_range, output_video_path, total_frames)
    
    capture.release()
    return fine_y_positions, median_y, fps, total_frames

def coarse_tracking_full(capture, search_range):
    """粗略跟踪：整个视频"""
    y_positions = []
    frame_index = 0
    prev_y = None
    
    # 读取第一帧作为参考
    ret, prev_frame = capture.read()
    if not ret:
        return None
    
    if len(prev_frame.shape) == 3:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        prev_gray = prev_frame.astype(np.float32)
    
    while True:
        ret, curr_frame = capture.read()
        if not ret:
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
        prev_gray = curr_gray
        prev_y = y_position
        
        frame_index += 1
        
        if frame_index % 100 == 0:
            print(f"粗略处理: {frame_index} 帧")
    
    print(f"粗略处理完成! 共处理 {frame_index} 帧")
    return y_positions

def fine_tracking_full(capture, median_y, fine_range, output_video_path=None, total_frames=None):
    """精细跟踪：整个视频"""
    # 获取视频属性
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 设置输出视频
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
    
    print("开始精细跟踪整个视频...按 'q' 键退出")
    print(f"精细搜索范围: 中位数 {median_y:.1f} ± {fine_range} 像素")
    
    while True:
        ret, curr_frame = capture.read()
        if not ret:
            break
        
        if len(curr_frame.shape) == 3:
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            curr_gray = curr_frame.astype(np.float32)
        
        # 计算帧间差分
        frame_diff = np.abs(curr_gray - prev_gray)
        diff_blur = cv2.GaussianBlur(frame_diff, (15, 15), 0)
        correlation_map = cv2.normalize(diff_blur, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        # 精细搜索：在中位数附近小范围搜索
        search_min = max(0, int(median_y) - fine_range)
        search_max = min(correlation_map.shape[0], int(median_y) + fine_range)
        
        search_region = correlation_map[search_min:search_max, :]
        
        if search_region.size > 0:
            # 在精细搜索区域内找最大值
            local_max_val = np.max(search_region)
            if local_max_val > 10:  # 设置最小阈值避免噪声
                local_max_coords = np.where(search_region == local_max_val)
                y_local = local_max_coords[0][0]
                y_position = search_min + y_local
            else:
                # 如果精细区域无显著变化，使用前一帧位置（如果有）或中位数
                if y_positions:
                    y_position = y_positions[-1]
                else:
                    y_position = median_y
        else:
            y_position = median_y
        
        y_positions.append(y_position)
        
        # 可视化（可选，每50帧显示一次避免卡顿）
        if frame_index % 50 == 0 or frame_index < 10:
            marked_frame = curr_frame.copy()
            correlation_color = cv2.applyColorMap(correlation_map, cv2.COLORMAP_JET)
            
            # 标记搜索区域
            cv2.rectangle(correlation_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
            cv2.rectangle(marked_frame, (0, search_min), (width, search_max), (255, 255, 0), 1)
            
            # 标记中位数参考线
            cv2.line(correlation_color, (0, int(median_y)), (width, int(median_y)), (0, 255, 255), 1)
            cv2.line(marked_frame, (0, int(median_y)), (width, int(median_y)), (0, 255, 255), 1)
            
            # 标记选择的位置
            cv2.line(marked_frame, (0, y_position), (width, y_position), (0, 255, 0), 2)
            
            # 添加文本信息
            displacement = y_position - median_y
            progress = (frame_index / total_frames * 100) if total_frames else 0
            
            cv2.putText(marked_frame, f'Y: {y_position}', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(marked_frame, f'Displacement: {displacement:.1f}', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(marked_frame, f'Frame: {frame_index}/{total_frames}', (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(marked_frame, f'Progress: {progress:.1f}%', (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(marked_frame, f'Median: {median_y:.1f}', (10, 180), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            cv2.putText(correlation_color, f'Search Range: ±{fine_range}', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(correlation_color, f'Median: {median_y:.1f}', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(correlation_color, f'Progress: {progress:.1f}%', (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # 显示结果
            combined = np.hstack([marked_frame, correlation_color])
            cv2.imshow('Full Video Tracking - Left: Original, Right: Correlation Map', combined)
        
        if output_video_path:
            # 始终保存到输出视频
            marked_frame = curr_frame.copy()
            correlation_color = cv2.applyColorMap(correlation_map, cv2.COLORMAP_JET)
            cv2.rectangle(correlation_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
            cv2.line(marked_frame, (0, y_position), (width, y_position), (0, 255, 0), 2)
            combined = np.hstack([marked_frame, correlation_color])
            out.write(combined)
        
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
    
    if output_video_path:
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
            
            if i % 500 == 0:  # 减少输出频率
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

def plot_full_video_comparison(y_original, y_cleaned, y_smoothed, median_y, fps, total_frames):
    """绘制整个视频的三个处理结果对比"""
    t = np.arange(len(y_original)) / fps
    duration = total_frames / fps
    
    # 计算位移（相对于中位数）
    displacement_original = np.array(y_original) - median_y
    displacement_cleaned = np.array(y_cleaned) - median_y
    displacement_smoothed = np.array(y_smoothed) - median_y
    
    plt.figure(figsize=(16, 12))
    
    # 原始数据 - 整个视频
    plt.subplot(3, 1, 1)
    plt.plot(t, displacement_original, 'b-', linewidth=0.8, alpha=0.7, label='原始数据')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.axhline(y=10, color='red', linestyle=':', alpha=0.3, label='搜索范围 ±10')
    plt.axhline(y=-10, color='red', linestyle=':', alpha=0.3)
    plt.ylabel('位移 (像素)')
    plt.title(f'原始跟踪数据 - 整个视频 ({duration:.1f}秒) - 中位数参考: {median_y:.1f}')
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
    
    # 额外绘制0-1秒的详细视图
    plot_0_to_1_second_detail(y_original, y_cleaned, y_smoothed, median_y, fps)
    
    # 打印完整统计信息
    print_full_video_statistics(displacement_original, displacement_cleaned, displacement_smoothed, t, duration)

def plot_0_to_1_second_detail(y_original, y_cleaned, y_smoothed, median_y, fps):
    """绘制0-1秒的详细视图"""
    t = np.arange(len(y_original)) / fps
    
    # 计算位移
    displacement_original = np.array(y_original) - median_y
    displacement_cleaned = np.array(y_cleaned) - median_y
    displacement_smoothed = np.array(y_smoothed) - median_y
    
    # 找到0-1秒范围内的数据
    end_idx = min(len(t), int(fps))
    t_0_to_1 = t[:end_idx]
    disp_orig_0_to_1 = displacement_original[:end_idx]
    disp_clean_0_to_1 = displacement_cleaned[:end_idx]
    disp_smooth_0_to_1 = displacement_smoothed[:end_idx]
    
    plt.figure(figsize=(15, 10))
    
    # 三个处理阶段在0-1秒的对比
    plt.subplot(2, 1, 1)
    plt.plot(t_0_to_1, disp_orig_0_to_1, 'b-', linewidth=1, alpha=0.7, label='原始数据')
    plt.plot(t_0_to_1, disp_clean_0_to_1, 'g-', linewidth=1.2, alpha=0.8, label='清理异常后')
    plt.plot(t_0_to_1, disp_smooth_0_to_1, 'r-', linewidth=1.5, alpha=1.0, label='平滑后')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.ylabel('位移 (像素)')
    plt.title('0-1秒范围: 三个处理阶段对比')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, 1)
    
    # 仅显示平滑后的0-1秒数据
    plt.subplot(2, 1, 2)
    plt.plot(t_0_to_1, disp_smooth_0_to_1, 'r-', linewidth=2, label='最终平滑数据')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('时间 (秒)')
    plt.ylabel('位移 (像素)')
    plt.title('0-1秒范围: 最终平滑数据')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, 1)
    
    plt.tight_layout()
    plt.savefig('0_to_1_second_detail_full_video.png', dpi=600, bbox_inches='tight')
    plt.show()

def print_full_video_statistics(disp_original, disp_cleaned, disp_smoothed, t, duration):
    """打印完整视频的统计信息"""
    print(f"\n=== 完整视频数据分析 ===")
    print(f"视频时长: {duration:.2f} 秒")
    print(f"总帧数: {len(t)}")
    
    print(f"\n位移统计 (整个视频):")
    print(f"  原始数据: {np.min(disp_original):.2f} 到 {np.max(disp_original):.2f} 像素, 标准差: {np.std(disp_original):.2f}")
    print(f"  清理后:   {np.min(disp_cleaned):.2f} 到 {np.max(disp_cleaned):.2f} 像素, 标准差: {np.std(disp_cleaned):.2f}")
    print(f"  平滑后:   {np.min(disp_smoothed):.2f} 到 {np.max(disp_smoothed):.2f} 像素, 标准差: {np.std(disp_smoothed):.2f}")
    
    # 0-1秒统计
    end_idx = min(len(t), int(t[1] * len(t)/t[-1])) if t[-1] > 1 else len(t)
    if end_idx > 0:
        print(f"\n0-1秒位移统计:")
        print(f"  原始数据: {np.min(disp_original[:end_idx]):.2f} 到 {np.max(disp_original[:end_idx]):.2f} 像素")
        print(f"  平滑后:   {np.min(disp_smoothed[:end_idx]):.2f} 到 {np.max(disp_smoothed[:end_idx]):.2f} 像素")

def save_all_data(y_original, y_cleaned, y_smoothed, median_y, fps, total_frames):
    """保存所有处理阶段的数据"""
    # 计算位移
    displacement_original = np.array(y_original) - median_y
    displacement_cleaned = np.array(y_cleaned) - median_y
    displacement_smoothed = np.array(y_smoothed) - median_y
    
    t = np.arange(len(y_original)) / fps
    
    # 保存CSV文件
    data_to_save = np.column_stack((
        t,
        y_original,
        y_cleaned,
        y_smoothed,
        displacement_original,
        displacement_cleaned,
        displacement_smoothed
    ))
    
    np.savetxt('full_video_all_processing_stages.csv', 
               data_to_save, 
               delimiter=',',
               header='time_seconds,original_y,cleaned_y,smoothed_y,original_displacement,cleaned_displacement,smoothed_displacement',
               comments='')
    
    print("完整视频所有处理阶段数据已保存到: full_video_all_processing_stages.csv")
    print("列说明: 时间(秒), 原始Y, 清理后Y, 平滑后Y, 原始位移, 清理后位移, 平滑后位移")

def main():
    print("开始视频处理程序...")
    videofile = glob.glob('./python/1018*.avi')
    if not videofile:
        print("错误: 未找到匹配 '1018*.avi' 的视频文件")
        print("当前目录文件列表:")
        for file in os.listdir('.'):
            print(f"{file}")
        return
    
    for video in videofile:
        videopath = os.path.abspath(video)                
        if not os.path.exists(videopath):
            print(f"错误: 视频文件不存在: {videopath}")
            return       
        print(f"开始处理视频: {videopath}")
        
        # 完整视频两阶段跟踪
        print("\n开始完整视频两阶段跟踪分析（基于中位数±10像素）...")
        result = two_stage_tracking_full_video(videopath, "full_video_tracking_analysis.avi", coarse_range=50, fine_range=15)
        
        if result is None:
            print("处理失败！")
            return
        
        y_positions, median_y, fps, total_frames = result
        print(f"\n完整视频跟踪完成! 共处理 {len(y_positions)} 帧")
        print(f"参考中位数位置: {median_y:.2f}")
        print(f"精细搜索范围: {median_y:.1f} ± 10 像素")
        
        # 数据处理
        print("\n开始数据处理...")
        
        # 1. 检测并移除跳跃异常点
        y_cleaned, jump_outliers = detect_and_remove_jump_outliers(y_positions, max_jump=10)
        
        # 2. 高级平滑
        y_smoothed = advanced_smoothing(y_cleaned, window_size=5)
        
        # 3. 计算最终统计
        final_median = np.median(y_smoothed)
        final_mean = np.mean(y_smoothed)
        print(f"最终中位数位置: {final_median:.2f}")
        print(f"最终平均位置: {final_mean:.2f} (参考)")
        
        # 4. 绘制完整视频对比图
        plot_full_video_comparison(y_positions, y_cleaned, y_smoothed, median_y, fps, total_frames)
        
        # 5. 保存所有数据
        save_all_data(y_positions, y_cleaned, y_smoothed, median_y, fps, total_frames)
        
        print(f"\n{video}处理完成! 算法已成功应用到整个视频")

if __name__ == "__main__":
    main()