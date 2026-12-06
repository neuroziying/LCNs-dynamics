import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob
import os
from scipy import interpolate

def two_stage_tracking_full_video(video_path, output_video_path=None, coarse_range=50, fine_range=10, window_size=50, brightness_threshold=200):
    """两阶段跟踪：应用到整个视频"""
    capture = cv2.VideoCapture(video_path)
    
    # 获取视频属性
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"视频总帧数: {total_frames}, 时长: {total_frames/fps:.2f} 秒")
    print(f"亮度阈值: {brightness_threshold} (大于此值的像素梯度将被置零)")
    
    # 第一阶段：粗略处理，基于梯度最大值计算中位数位置（应用亮度筛选）
    print("第一阶段：基于梯度最大值粗略定位（应用亮度筛选）...")
    coarse_y_positions = coarse_tracking_full(capture, coarse_range, brightness_threshold)
    
    if coarse_y_positions is None or len(coarse_y_positions) == 0:
        print("粗略定位失败！")
        return None
    
    # 计算粗略中位数位置
    valid_coarse = [y for y in coarse_y_positions if y is not None]
    if len(valid_coarse) == 0:
        print("无有效粗略定位数据！")
        return None
    
    # 重置视频
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # 第二阶段：生成滑动窗口中位数模板并进行精细搜索（同样应用亮度筛选）
    print("第二阶段：生成滑动窗口中位数模板并精细搜索（应用亮度筛选）...")
    fine_y_positions = fine_tracking_with_sliding_window_template(
        capture, coarse_y_positions, fine_range, window_size, output_video_path, total_frames, brightness_threshold
    )
    
    capture.release()
    return fine_y_positions, coarse_y_positions, fps, total_frames

def compute_vertical_gradient(correlation_map, brightness_threshold=200):
    """
    计算相关性图像在竖直方向上的导数 (dCorr/dy)
    对亮度大于阈值的像素，梯度赋值为0
    
    参数:
        correlation_map: 输入的相关性图像
        brightness_threshold: 亮度阈值，大于此值的像素梯度置零
    
    返回:
        gradient_y: 竖直方向梯度图像 (dCorr/dy)
        gradient_y_normalized: 归一化后的梯度图像
        mask: 使用的掩码（用于可视化）
    """
    # 确保图像是浮点类型以便计算梯度
    if correlation_map.dtype != np.float32:
        correlation_float = correlation_map.astype(np.float32)
    else:
        correlation_float = correlation_map
    
    # 计算竖直方向梯度 (dCorr/dy)
    # 使用Sobel算子计算y方向梯度
    gradient_y = cv2.Sobel(correlation_float, cv2.CV_32F, 0, 1, ksize=3)
    
    # 创建掩码：亮度大于阈值的区域
    bright_mask = correlation_map > brightness_threshold
    
    # 对高亮区域梯度置零
    gradient_y[bright_mask] = 0
    
    # 可选：使用高斯模糊平滑梯度以减少噪声
    gradient_y_smoothed = cv2.GaussianBlur(gradient_y, (3, 3), 0)
    
    # 归一化梯度图像到0-255范围用于显示
    gradient_y_normalized = cv2.normalize(gradient_y_smoothed, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # 创建掩码可视化
    mask_visual = np.zeros_like(correlation_map, dtype=np.uint8)
    mask_visual[bright_mask] = 255
    
    return gradient_y_smoothed, gradient_y_normalized, mask_visual, bright_mask

def find_gradient_max_position(gradient_y, search_min=None, search_max=None, min_gradient_threshold=0.1):
    """
    在梯度图像中找到最大梯度值的位置
    
    参数:
        gradient_y: 梯度图像
        search_min: 搜索范围最小值
        search_max: 搜索范围最大值
        min_gradient_threshold: 最小梯度阈值，避免在无梯度区域选择
    
    返回:
        y_position: 最大梯度位置的y坐标
        max_gradient_value: 最大梯度值
        reliable: 是否可靠（梯度值足够大）
    """
    if search_min is None:
        search_min = 0
    if search_max is None:
        search_max = gradient_y.shape[0]
    
    # 确保搜索范围有效
    search_min = max(0, search_min)
    search_max = min(gradient_y.shape[0], search_max)
    
    if search_min >= search_max:
        # 如果搜索范围无效，使用全局搜索
        search_min = 0
        search_max = gradient_y.shape[0]
    
    # 提取搜索区域
    search_region = gradient_y[search_min:search_max, :]
    
    if search_region.size == 0:
        return search_min, 0, False
    
    # 在搜索区域内找到最大梯度值的位置
    # 使用梯度绝对值的最大值，因为梯度有正负
    abs_gradient_region = np.abs(search_region)
    max_gradient_val = np.max(abs_gradient_region)
    
    # 检查梯度是否足够大
    reliable = max_gradient_val > min_gradient_threshold
    
    if max_gradient_val > 0:
        # 找到最大梯度位置
        max_coords = np.where(abs_gradient_region == max_gradient_val)
        y_local = max_coords[0][0]
        y_position = search_min + y_local
    else:
        # 如果没有显著梯度，使用搜索范围的中心
        y_position = (search_min + search_max) // 2
    
    return y_position, max_gradient_val, reliable

def coarse_tracking_full(capture, search_range, brightness_threshold=200):
    """粗略跟踪：基于梯度最大值的整个视频跟踪（应用亮度筛选）"""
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
    
    print("开始粗筛跟踪（应用亮度筛选）...")
    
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
        
        # 计算竖直方向梯度（应用亮度阈值）
        gradient_y, gradient_y_normalized, mask_visual, bright_mask = compute_vertical_gradient(
            correlation_map, brightness_threshold
        )
        
        # 统计高亮像素比例
        bright_pixels = np.sum(bright_mask)
        total_pixels = bright_mask.size
        bright_ratio = bright_pixels / total_pixels * 100
        
        # 基于梯度最大值进行粗略搜索
        if prev_y is None:
            # 第一帧：使用全局梯度最大值
            y_position, max_grad, reliable = find_gradient_max_position(gradient_y)
            if not reliable:
                print(f"帧 {frame_index}: 警告 - 全局梯度值过低 ({max_grad:.2f})")
        else:
            # 在较大范围内搜索梯度最大值
            search_min = max(0, prev_y - search_range)
            search_max = min(gradient_y.shape[0], prev_y + search_range)
            y_position, max_grad, reliable = find_gradient_max_position(gradient_y, search_min, search_max)
            
            # 如果梯度值太小或不可靠，使用前一帧位置
            if not reliable:
                if frame_index % 100 == 0:  # 减少输出频率
                    print(f"帧 {frame_index}: 梯度不可靠 ({max_grad:.2f})，使用前一帧位置")
                y_position = prev_y
        
        y_positions.append(y_position)
        prev_gray = curr_gray
        prev_y = y_position
        
        frame_index += 1
        
        if frame_index % 100 == 0:
            print(f"粗筛处理: {frame_index} 帧, 高亮像素: {bright_ratio:.1f}%, 梯度: {max_grad:.2f}")
    
    print(f"粗筛处理完成! 共处理 {frame_index} 帧")
    
    # 输出粗筛统计信息
    if y_positions:
        median_y = np.median(y_positions)
        std_y = np.std(y_positions)
        print(f"粗筛结果统计: 中位数={median_y:.2f}, 标准差={std_y:.2f}, 范围=[{np.min(y_positions):.1f}, {np.max(y_positions):.1f}]")
    
    return y_positions

def create_sliding_window_template(coarse_y_positions, window_size, total_frames):
    """
    创建滑动窗口中位数模板
    
    参数:
        coarse_y_positions: 粗略跟踪得到的y位置数组
        window_size: 滑动窗口大小
        total_frames: 总帧数
    
    返回:
        template_positions: 插值后的模板位置数组，长度=total_frames
        window_medians: 每个窗口的中位数
        window_centers: 每个窗口的中心位置
    """
    print(f"生成滑动窗口中位数模板...")
    print(f"窗口大小: {window_size} 帧, 总帧数: {total_frames}")
    
    n_frames = len(coarse_y_positions)
    window_medians = []
    window_centers = []
    
    # 计算每个滑动窗口的中位数
    for i in range(0, n_frames, window_size):
        end_idx = min(i + window_size, n_frames)
        window_data = coarse_y_positions[i:end_idx]
        
        if len(window_data) > 0:
            window_median = np.median(window_data)
            window_center = i + len(window_data) // 2  # 窗口中心位置
            
            window_medians.append(window_median)
            window_centers.append(window_center)
            
            if i % 500 == 0:  # 减少输出频率
                print(f"窗口 [{i}-{end_idx}]: 中位数 = {window_median:.2f}, 数据点={len(window_data)}")
    
    # 确保有足够的数据点进行插值
    if len(window_medians) < 2:
        print("警告: 窗口数据点不足，使用全局中位数")
        global_median = np.median(coarse_y_positions)
        return [global_median] * total_frames, [global_median], [0]
    
    # 使用样条插值生成连续模板
    window_centers = np.array(window_centers)
    window_medians = np.array(window_medians)
    
    # 创建插值函数
    try:
        # 尝试使用三次样条插值
        spline = interpolate.CubicSpline(window_centers, window_medians)
        template_positions = spline(np.arange(total_frames))
    except:
        # 如果样条插值失败，使用线性插值
        print("三次样条插值失败，使用线性插值")
        template_positions = np.interp(
            np.arange(total_frames), 
            window_centers, 
            window_medians
        )
    
    print(f"滑动窗口模板生成完成! 共 {len(window_medians)} 个窗口")
    print(f"模板范围: {np.min(template_positions):.2f} 到 {np.max(template_positions):.2f}")
    
    return template_positions, window_medians, window_centers

def fine_tracking_with_sliding_window_template(capture, coarse_y_positions, fine_range, window_size, output_video_path=None, total_frames=None, brightness_threshold=200):
    """精细跟踪：使用滑动窗口中位数模板的整个视频精细跟踪（应用亮度筛选）"""
    # 获取视频属性
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # 创建滑动窗口中位数模板
    template_positions, window_medians, window_centers = create_sliding_window_template(
        coarse_y_positions, window_size, total_frames
    )
    
    # 设置输出视频
    if output_video_path:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width * 4, height))
    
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
    
    print("开始基于滑动窗口模板的精细跟踪（应用亮度筛选）...按 'q' 键退出")
    print(f"精细搜索范围: 模板位置 ± {fine_range} 像素")
    print(f"亮度阈值: {brightness_threshold}")
    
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
        
        # 计算竖直方向梯度（应用亮度阈值）
        gradient_y, gradient_y_normalized, mask_visual, bright_mask = compute_vertical_gradient(
            correlation_map, brightness_threshold
        )
        
        # 获取当前帧的模板位置
        template_y = template_positions[frame_index]
        
        # 精细搜索：在模板位置附近小范围搜索梯度最大值
        search_min = max(0, int(template_y) - fine_range)
        search_max = min(gradient_y.shape[0], int(template_y) + fine_range)
        
        y_position, max_grad, reliable = find_gradient_max_position(gradient_y, search_min, search_max)
        
        # 梯度质量检查
        if not reliable:
            # 如果梯度值太小，可能不可靠，使用前一帧位置（如果有）或模板位置
            if y_positions:
                y_position = y_positions[-1]
                if frame_index % 100 == 0:
                    print(f"帧 {frame_index}: 梯度不可靠 ({max_grad:.2f})，使用前一帧位置")
            else:
                y_position = template_y
                if frame_index % 100 == 0:
                    print(f"帧 {frame_index}: 梯度不可靠 ({max_grad:.2f})，使用模板位置")
        
        y_positions.append(y_position)
        
        # 可视化（可选，每50帧显示一次避免卡顿）
        if frame_index % 50 == 0 or frame_index < 10:
            marked_frame = curr_frame.copy()
            correlation_color = cv2.applyColorMap(correlation_map, cv2.COLORMAP_JET)
            gradient_color = cv2.applyColorMap(gradient_y_normalized, cv2.COLORMAP_JET)
            mask_color = cv2.cvtColor(mask_visual, cv2.COLOR_GRAY2BGR)
            
            # 在mask_color上标记高亮区域为红色
            mask_color[mask_visual > 0] = [0, 0, 255]  # 红色
            
            # 标记搜索区域
            cv2.rectangle(correlation_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
            cv2.rectangle(marked_frame, (0, search_min), (width, search_max), (255, 255, 0), 1)
            cv2.rectangle(gradient_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
            cv2.rectangle(mask_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
            
            # 标记模板位置参考线
            cv2.line(correlation_color, (0, int(template_y)), (width, int(template_y)), (0, 255, 255), 1)
            cv2.line(marked_frame, (0, int(template_y)), (width, int(template_y)), (0, 255, 255), 1)
            cv2.line(gradient_color, (0, int(template_y)), (width, int(template_y)), (0, 255, 255), 1)
            cv2.line(mask_color, (0, int(template_y)), (width, int(template_y)), (0, 255, 255), 1)
            
            # 标记选择的位置（基于梯度最大值）
            cv2.line(marked_frame, (0, y_position), (width, y_position), (0, 255, 0), 2)
            cv2.line(correlation_color, (0, y_position), (width, y_position), (0, 255, 0), 2)
            cv2.line(gradient_color, (0, y_position), (width, y_position), (0, 255, 0), 2)
            cv2.line(mask_color, (0, y_position), (width, y_position), (0, 255, 0), 2)
            
            # 添加文本信息
            displacement = y_position - template_y
            progress = (frame_index / total_frames * 100) if total_frames else 0
            bright_pixels = np.sum(bright_mask)
            total_pixels = bright_mask.size
            bright_ratio = bright_pixels / total_pixels * 100
            
            cv2.putText(marked_frame, f'Y: {y_position}', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(marked_frame, f'Displacement: {displacement:.1f}', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(marked_frame, f'Frame: {frame_index}/{total_frames}', (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(marked_frame, f'Progress: {progress:.1f}%', (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(marked_frame, f'Template: {template_y:.1f}', (10, 180), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(marked_frame, f'Gradient: {max_grad:.1f}', (10, 210), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(marked_frame, f'Bright: {bright_ratio:.1f}%', (10, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            reliability_text = "可靠" if reliable else "不可靠"
            cv2.putText(marked_frame, f'Reliable: {reliability_text}', (10, 270), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if reliable else (0, 0, 255), 2)
            
            cv2.putText(correlation_color, f'Search Range: ±{fine_range}', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(correlation_color, f'Template: {template_y:.1f}', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(correlation_color, f'Progress: {progress:.1f}%', (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            cv2.putText(gradient_color, f'Vertical Gradient', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(gradient_color, f'Max Gradient: {max_grad:.1f}', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(gradient_color, f'Y Position: {y_position}', (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.putText(mask_color, f'Brightness Mask', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(mask_color, f'Threshold: {brightness_threshold}', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(mask_color, f'Masked: {bright_ratio:.1f}%', (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # 显示结果 - 现在有四列
            combined = np.hstack([marked_frame, correlation_color, gradient_color, mask_color])
            cv2.imshow('Brightness-Aware Tracking - Left: Original, Middle: Correlation, Right: Gradient, FarRight: Mask', combined)
        
        if output_video_path:
            # 始终保存到输出视频
            marked_frame = curr_frame.copy()
            correlation_color = cv2.applyColorMap(correlation_map, cv2.COLORMAP_JET)
            gradient_color = cv2.applyColorMap(gradient_y_normalized, cv2.COLORMAP_JET)
            mask_color = cv2.cvtColor(mask_visual, cv2.COLOR_GRAY2BGR)
            mask_color[mask_visual > 0] = [0, 0, 255]  # 红色
            
            cv2.rectangle(correlation_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
            cv2.rectangle(gradient_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
            cv2.rectangle(mask_color, (0, search_min), (width, search_max), (255, 255, 0), 2)
            
            cv2.line(marked_frame, (0, y_position), (width, y_position), (0, 255, 0), 2)
            cv2.line(correlation_color, (0, y_position), (width, y_position), (0, 255, 0), 2)
            cv2.line(gradient_color, (0, y_position), (width, y_position), (0, 255, 0), 2)
            cv2.line(mask_color, (0, y_position), (width, y_position), (0, 255, 0), 2)
            
            combined = np.hstack([marked_frame, correlation_color, gradient_color, mask_color])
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
            bright_pixels = np.sum(bright_mask)
            total_pixels = bright_mask.size
            bright_ratio = bright_pixels / total_pixels * 100
            print(f"精细处理: {frame_index}/{total_frames} 帧 ({progress:.1f}%), 高亮像素: {bright_ratio:.1f}%, 梯度: {max_grad:.2f}")
    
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

def advanced_smoothing(y_positions, window_size=3):
    """使用滑动窗口平均进行平滑"""
    smoothed = []
    half_window = window_size // 2
    
    for i in range(len(y_positions)):
        start = max(0, i - half_window)
        end = min(len(y_positions), i + half_window + 1)
        window = y_positions[start:end]
        smoothed.append(np.mean(window))
    
    return smoothed

def plot_full_video_comparison(y_original, y_cleaned, y_smoothed, median_y, fps, total_frames, video_name=None):
    """绘制整个视频的三个处理结果对比"""
    t = np.arange(len(y_original)) / fps
    duration = total_frames / fps
    
    # 计算位移（相对于中位数）
    displacement_original = np.array(y_original) 
    displacement_cleaned = np.array(y_cleaned) 
    displacement_smoothed = np.array(y_smoothed) 
    
    plt.figure(figsize=(16, 12))
    
    # 原始数据 - 整个视频
    plt.subplot(3, 1, 1)
    plt.plot(t, displacement_original, 'b-', linewidth=0.8, alpha=0.7, label='原始数据')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.axhline(y=10, color='red', linestyle=':', alpha=0.3, label='搜索范围 ±10')
    plt.axhline(y=-10, color='red', linestyle=':', alpha=0.3)
    plt.ylabel('位移 (像素)')
    title = f'原始跟踪数据 - 整个视频 ({duration:.1f}秒) - 中位数参考: {median_y:.1f}'
    if video_name:
        title = f'{video_name} - {title}'
    plt.title(title)
    plt.grid(True, alpha=0.2)
    plt.legend(fontsize=9)
    
    # 清理异常点后 - 整个视频
    plt.subplot(3, 1, 2)
    plt.plot(t, displacement_cleaned, 'g-', linewidth=0.8, alpha=0.8, label='清理跳跃异常后')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.ylabel('位移 (像素)')
    title = '清理跳跃异常后 - 整个视频'
    if video_name:
        title = f'{video_name} - {title}'
    plt.title(title)
    plt.grid(True, alpha=0.2)
    plt.legend(fontsize=9)
    
    # 平滑后 - 整个视频
    plt.subplot(3, 1, 3)
    plt.plot(t, displacement_smoothed, 'r-', linewidth=1, alpha=1.0, label='滑动窗口平滑后')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('时间 (秒)')
    plt.ylabel('位移 (像素)')
    title = '滑动窗口平滑后 - 整个视频'
    if video_name:
        title = f'{video_name} - {title}'
    plt.title(title)
    plt.grid(True, alpha=0.2)
    plt.legend(fontsize=9)
    
    plt.tight_layout()
    
    # 使用视频名保存
    filename = 'full_video_tracking_comparison.png'
    if video_name:
        filename = f'{video_name}_{filename}'
    plt.savefig(filename, dpi=600, bbox_inches='tight')
    #plt.show()
    
    # 额外绘制0-1秒的详细视图
    plot_0_to_1_second_detail(y_original, y_cleaned, y_smoothed, median_y, fps, video_name)
    
    # 打印完整统计信息
    print_full_video_statistics(displacement_original, displacement_cleaned, displacement_smoothed, t, duration)

def plot_0_to_1_second_detail(y_original, y_cleaned, y_smoothed, median_y, fps, video_name=None):
    """绘制0-1秒的详细视图"""
    t = np.arange(len(y_original)) / fps
    
    # 计算位移
    displacement_original = np.array(y_original) 
    displacement_cleaned = np.array(y_cleaned) 
    displacement_smoothed = np.array(y_smoothed) 
    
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
    title = '0-1秒范围: 三个处理阶段对比'
    if video_name:
        title = f'{video_name} - {title}'
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, 1)
    
    # 仅显示平滑后的0-1秒数据
    plt.subplot(2, 1, 2)
    plt.plot(t_0_to_1, disp_smooth_0_to_1, 'r-', linewidth=2, label='最终平滑数据')
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.xlabel('时间 (秒)')
    plt.ylabel('位移 (像素)')
    title = '0-1秒范围: 最终平滑数据'
    if video_name:
        title = f'{video_name} - {title}'
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.xlim(0, 1)
    
    plt.tight_layout()
    
    # 使用视频名保存
    filename = '0_to_1_second_detail_full_video.png'
    if video_name:
        filename = f'{video_name}_{filename}'
    plt.savefig(filename, dpi=600, bbox_inches='tight')
    #plt.show()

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

def save_all_data(y_original, y_cleaned, y_smoothed, median_y, fps, total_frames, videoname):
    """保存所有处理阶段的数据"""
    # 计算位移
    displacement_original = np.array(y_original) - median_y
    displacement_cleaned = np.array(y_cleaned) - median_y
    displacement_smoothed = np.array(y_smoothed) - median_y
    
    t = np.arange(len(y_original)) / fps
    
    # 保存CSV文件 - 修正文件名格式
    filename = f'{videoname}_full_video_all_processing_stages.csv'
    
    data_to_save = np.column_stack((
        t,
        y_original,
        y_cleaned,
        y_smoothed,
        displacement_original,
        displacement_cleaned,
        displacement_smoothed
    ))
    
    np.savetxt(filename, 
               data_to_save, 
               delimiter=',',
               header='time_seconds,original_y,cleaned_y,smoothed_y,original_displacement,cleaned_displacement,smoothed_displacement',
               comments='')
    
    print(f"完整视频所有处理阶段数据已保存到: {filename}")
    print("列说明: 时间(秒), 原始Y, 清理后Y, 平滑后Y, 原始位移, 清理后位移, 平滑后位移")

def main():
    print("开始基于亮度感知和滑动窗口模板的视频处理程序...")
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
        
        # 从视频路径提取文件名（不含扩展名）
        video_name = os.path.splitext(os.path.basename(video))[0]
        print(f"视频名称: {video_name}")
        
        # 完整视频两阶段跟踪
        print("\n开始完整视频基于亮度感知和滑动窗口模板的两阶段跟踪分析...")
        result = two_stage_tracking_full_video(
            videopath, 
            f"{video_name}_brightness_aware_tracking_analysis.avi",
            coarse_range=30, 
            fine_range=20,
            window_size=20,
            brightness_threshold=150  # 可以调整这个值
        )
        
        if result is None:
            print("处理失败！")
            return
        
        y_positions, coarse_y_positions, fps, total_frames = result
        print(f"\n完整视频基于亮度感知的跟踪完成! 共处理 {len(y_positions)} 帧")
        print(f"粗略跟踪数据点数: {len(coarse_y_positions)}")
        
        # 数据处理
        print("\n开始数据处理...")
        
        # 1. 检测并移除跳跃异常点
        y_cleaned, jump_outliers = detect_and_remove_jump_outliers(y_positions, max_jump=10)
        
        # 2. 高级平滑
        y_smoothed = advanced_smoothing(y_cleaned, window_size=3)
        
        # 3. 计算最终统计
        final_median = np.median(y_smoothed)
        final_mean = np.mean(y_smoothed)
        print(f"最终中位数位置: {final_median:.2f}")
        print(f"最终平均位置: {final_mean:.2f} (参考)")
        
        # 4. 绘制完整视频对比图 - 传递计算好的中位数值
        plot_full_video_comparison(y_positions, y_cleaned, y_smoothed, final_median, fps, total_frames, video_name)
        
        # 5. 保存所有数据
        save_all_data(y_positions, y_cleaned, y_smoothed, final_median, fps, total_frames, video_name)
        
        print(f"\n{video}基于亮度感知的处理完成! 算法已成功应用到整个视频")

if __name__ == "__main__":
    main()