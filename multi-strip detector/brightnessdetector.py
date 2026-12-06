import cv2
import os
import numpy as np
from tqdm import tqdm

# 全局变量用于存储当前图像和亮度信息
current_image = None
current_gray = None
brightness_info = []

def mouse_callback(event, x, y, flags, param):
    """鼠标回调函数，显示鼠标所指位置的亮度值"""
    global current_image, current_gray, brightness_info
    
    if current_image is None or current_gray is None:
        return
    
    if event == cv2.EVENT_MOUSEMOVE:
        # 获取当前位置的亮度值
        brightness = current_gray[y, x]
        
        # 获取BGR值
        if len(current_image.shape) == 3:
            b, g, r = current_image[y, x]
            color_info = f"BGR: ({b}, {g}, {r})"
        else:
            color_info = "Grayscale"
        
        # 判断亮度区域
        if brightness < 20:
            region = "特别黑 (0-20)"
        elif brightness < 60:
            region = "不太黑 (20-60)"
        else:
            region = "亮区 (60+)"
        
        # 创建显示图像副本
        display_img = current_image.copy()
        
        # 在图像上绘制信息
        cv2.putText(display_img, f"亮度: {brightness}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display_img, f"区域: {region}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display_img, color_info, (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(display_img, f"坐标: ({x}, {y})", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # 绘制十字准星
        cv2.line(display_img, (x-15, y), (x+15, y), (0, 255, 0), 1)
        cv2.line(display_img, (x, y-15), (x, y+15), (0, 255, 0), 1)
        cv2.circle(display_img, (x, y), 3, (0, 255, 0), -1)
        
        # 显示图像
        cv2.imshow("亮度检测 - 按ESC退出，按S保存亮度信息", display_img)
        
        # 存储当前亮度信息（用于保存）
        brightness_info = [x, y, brightness, region]

def interactive_brightness_check(input_folder):
    """交互式亮度检测功能"""
    global current_image, current_gray, brightness_info
    
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.jpeg'))]
    
    if not image_files:
        print(f"在文件夹 {input_folder} 中没有找到JPG图片！")
        return
    
    image_files.sort()
    
    print("\n交互式亮度检测模式")
    print("=" * 40)
    print("操作说明:")
    print("- 鼠标移动: 查看当前位置的亮度值")
    print("- 按 S: 保存当前点的亮度信息到文件")
    print("- 按 N: 查看下一张图片")
    print("- 按 P: 查看上一张图片")
    print("- 按 ESC: 退出检测模式")
    print("- 按 C: 显示/隐藏十字准星")
    
    current_index = 0
    show_crosshair = True
    
    while current_index < len(image_files):
        image_path = os.path.join(input_folder, image_files[current_index])
        current_image = cv2.imread(image_path)
        
        if current_image is None:
            print(f"无法读取图片: {image_path}")
            current_index += 1
            continue
        
        # 创建灰度图用于亮度检测
        current_gray = cv2.cvtColor(current_image, cv2.COLOR_BGR2GRAY)
        
        # 创建显示窗口并设置鼠标回调
        window_name = f"亮度检测 - [{current_index+1}/{len(image_files)}] {image_files[current_index]}"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)
        
        # 初始显示
        display_img = current_image.copy()
        cv2.putText(display_img, f"图片: {image_files[current_index]}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display_img, "移动鼠标查看亮度值", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow(window_name, display_img)
        
        print(f"\n当前图片: {image_files[current_index]}")
        print("整体亮度统计:")
        print(f"  平均亮度: {np.mean(current_gray):.1f}")
        print(f"  最暗: {np.min(current_gray)}, 最亮: {np.max(current_gray)}")
        print(f"  特别黑像素 (0-20): {np.sum((current_gray >= 0) & (current_gray < 20))}")
        print(f"  不太黑像素 (20-60): {np.sum((current_gray >= 20) & (current_gray < 60))}")
        print(f"  亮区像素 (60+): {np.sum(current_gray >= 60)}")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC键
                cv2.destroyAllWindows()
                return
            elif key == ord('n') or key == ord('N'):  # 下一张
                current_index += 1
                cv2.destroyWindow(window_name)
                break
            elif key == ord('p') or key == ord('P'):  # 上一张
                current_index = max(0, current_index - 1)
                cv2.destroyWindow(window_name)
                break
            elif key == ord('s') or key == ord('S'):  # 保存亮度信息
                if brightness_info:
                    save_brightness_info(image_files[current_index], brightness_info)
            elif key == ord('c') or key == ord('C'):  # 切换十字准星显示
                show_crosshair = not show_crosshair
                print(f"十字准星: {'显示' if show_crosshair else '隐藏'}")
        
        # 防止索引越界
        if current_index >= len(image_files):
            break
    
    cv2.destroyAllWindows()
    print("\n亮度检测模式结束")

def save_brightness_info(image_name, info):
    """保存亮度信息到文件"""
    x, y, brightness, region = info
    timestamp = cv2.getTickCount() / cv2.getTickFrequency()
    
    with open("brightness_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{image_name}, 坐标: ({x}, {y}), 亮度: {brightness}, 区域: {region}, 时间: {timestamp:.2f}s\n")
    
    print(f"已保存亮度信息: {image_name} 位置({x}, {y}) 亮度{brightness}")

def brighten_dark_areas_smooth(image,
                             very_dark_range=(0, 20),
                             dark_range=(20, 60),
                             very_dark_boost=30,
                             dark_boost=80):
    """
    平滑分段提高图像暗区亮度 - 使用线性过渡
    """
    # 转换为灰度图来识别暗区
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    # 创建输出图像
    result = image.copy().astype(np.float32)
    
    # 计算每个像素的亮度提升权重
    boost_weights = np.zeros_like(gray, dtype=np.float32)
    
    # 特别黑区域：固定提升
    very_dark_mask = (gray >= very_dark_range[0]) & (gray < very_dark_range[1])
    boost_weights[very_dark_mask] = very_dark_boost
    
    # 不太黑区域：从暗到亮线性递减提升
    dark_mask = (gray >= dark_range[0]) & (gray < dark_range[1])
    dark_pixels = gray[dark_mask]
    
    # 线性映射：越暗提升越多，越亮提升越少
    normalized = (dark_pixels - dark_range[0]) / (dark_range[1] - dark_range[0])
    boost_values = dark_boost * (1 - normalized)  # 从dark_boost线性递减到0
    boost_weights[dark_mask] = boost_values
    
    # 应用亮度提升到所有通道
    for channel in range(3):
        result[:, :, channel] = np.clip(result[:, :, channel] + boost_weights, 0, 255)
    
    return result.astype(np.uint8), boost_weights

def process_images_to_video(input_folder, output_video_path, fps=30):
    """
    处理文件夹中的所有JPG图片并生成视频
    """
    # 获取所有JPG文件
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.jpeg'))]
    
    if not image_files:
        print(f"在文件夹 {input_folder} 中没有找到JPG图片！")
        return
    
    image_files.sort()
    
    print(f"找到 {len(image_files)} 张JPG图片")
    print("使用分段亮度提升策略：")
    print("  - 特别黑区域 (0-20): 提升 30 单位")
    print("  - 不太黑区域 (20-60): 提升 80 单位（平滑过渡）")
    
    # 读取第一张图片来获取视频尺寸
    first_image_path = os.path.join(input_folder, image_files[0])
    first_image = cv2.imread(first_image_path)
    
    if first_image is None:
        print(f"无法读取第一张图片: {first_image_path}")
        return
    
    height, width = first_image.shape[:2]
    
    # 创建视频写入对象
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    print("开始处理图片并生成视频...")
    
    # 处理每一张图片
    for image_file in tqdm(image_files, desc="处理进度"):
        image_path = os.path.join(input_folder, image_file)
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"无法读取图片: {image_path}，跳过")
            continue
        
        # 提高暗区亮度
        processed_image, _ = brighten_dark_areas_smooth(
            image, 
            very_dark_range=(0, 20),
            dark_range=(20, 60),
            very_dark_boost=30,
            dark_boost=80
        )
        
        # 写入视频
        out.write(processed_image)
    
    # 释放资源
    out.release()
    print(f"视频生成完成！保存为: {output_video_path}")

if __name__ == "__main__":
    # 配置参数
    input_folder = "E:/data & works/LCNs/1025_9"  # 替换为您的图片文件夹路径
    output_video = "output_video.avi"
    
    # 检查输入文件夹是否存在
    if not os.path.exists(input_folder):
        print(f"错误：文件夹 {input_folder} 不存在！")
        print("请创建该文件夹并将JPG图片放入其中")
        exit(1)
    
    print("分段暗区亮度提升视频生成器")
    print("=" * 50)
    
    # 提供选择菜单
    while True:
        print("\n请选择操作:")
        print("1. 交互式亮度检测（查看图片各位置亮度）")
        print("2. 直接处理图片生成视频")
        print("3. 退出")
        
        choice = input("请输入选择 (1/2/3): ").strip()
        
        if choice == '1':
            interactive_brightness_check(input_folder)
        elif choice == '2':
            # 可选预览
            preview_choice = input("是否先预览处理效果？(y/n): ").lower()
            if preview_choice == 'y':
                # 这里可以添加之前的预览功能
                print("预览功能需要单独实现")
            
            # 处理所有图片并生成视频
            process_images_to_video(input_folder, output_video, fps=24)
            print(f"\n处理完成！输出视频: {output_video}")
            break
        elif choice == '3':
            print("程序退出")
            break
        else:
            print("无效选择，请重新输入")