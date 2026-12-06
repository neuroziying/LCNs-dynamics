import cv2
import os
import numpy as np
from tqdm import tqdm

def brighten_dark_areas(image, dark_threshold=10, brightness_boost=150):
    """
    提高图像暗区亮度
    参数:
        image: 输入图像
        dark_threshold: 暗区阈值 (0-255)，值越小识别为暗区的像素越多
        brightness_boost: 亮度提升值 (0-255)，值越大暗区提亮越多
    """
    # 转换为灰度图来识别暗区
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 创建暗区掩码 - 找出暗部区域
    dark_mask = (5 < gray) & (gray < dark_threshold)
    
    # 创建输出图像
    result = image.copy()
    
    # 只对暗区进行亮度提升
    for channel in range(3):  # 对BGR三个通道分别处理
        channel_data = result[:, :, channel]
        channel_data[dark_mask] = np.clip(channel_data[dark_mask] + brightness_boost, 0, 255)
        result[:, :, channel] = channel_data
    
    return result

def process_images_to_video(input_folder, output_video_path, fps=30):
    """
    处理文件夹中的所有JPG图片并生成视频
    参数:
        input_folder: 输入图片文件夹路径
        output_video_path: 输出视频路径
        fps: 输出视频的帧率
    """
    # 获取所有JPG文件
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.jpg')]
    
    if not image_files:
        print(f"在文件夹 {input_folder} 中没有找到JPG图片！")
        return
    
    # 按文件名排序
    image_files.sort()
    
    print(f"找到 {len(image_files)} 张JPG图片")
    
    # 读取第一张图片来获取视频尺寸
    first_image_path = os.path.join(input_folder, image_files[0])
    first_image = cv2.imread(first_image_path)
    
    if first_image is None:
        print(f"无法读取第一张图片: {first_image_path}")
        return
    
    height, width = first_image.shape[:2]
    
    # 创建视频写入对象
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # 使用XVID编码器，兼容性较好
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
        processed_image = brighten_dark_areas(image, dark_threshold=10, brightness_boost=150)
        
        # 写入视频
        out.write(processed_image)
    
    # 释放资源
    out.release()
    print(f"视频生成完成！保存为: {output_video_path}")

def preview_effect(input_folder, num_images=3):
    """
    预览处理效果 - 显示前几张图片的处理前后对比
    """
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.jpg')]
    image_files.sort()
    
    preview_count = min(num_images, len(image_files))
    
    for i in range(preview_count):
        image_path = os.path.join(input_folder, image_files[i])
        original = cv2.imread(image_path)
        processed = brighten_dark_areas(original)
        
        # 并排显示
        comparison = np.hstack([original, processed])
        
        # 调整显示大小（如果图片太大）
        scale = 0.5  # 调整这个值来改变显示大小
        if comparison.shape[1] > 1200:
            new_width = int(comparison.shape[1] * scale)
            new_height = int(comparison.shape[0] * scale)
            comparison = cv2.resize(comparison, (new_width, new_height))
        
        cv2.imshow(f'对比图 {i+1} (左: 原图, 右: 处理后)', comparison)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # 配置参数
    input_folder = "G:/1025_92"  # 替换为您的图片文件夹路径
    output_video = "output_video.avi"
    
    # 检查输入文件夹是否存在
    if not os.path.exists(input_folder):
        print(f"错误：文件夹 {input_folder} 不存在！")
        print("请创建该文件夹并将JPG图片放入其中，或者修改 input_folder 变量为您的图片文件夹路径")
        exit(1)
    
    print("暗区亮度提升视频生成器")
    print("=" * 50)
    
    # 可选：预览处理效果（取消注释下面的行来启用预览）
    print("正在显示处理效果预览...")
    preview_effect(input_folder)
    print("预览结束，开始正式处理...")
    
    # 处理所有图片并生成视频
    process_images_to_video(input_folder, output_video, fps=24)  # 可以调整fps
    
    print("\n处理完成！")
    print(f"输入文件夹: {input_folder}")
    print(f"输出视频: {output_video}")
    print(f"视频编码: XVID (可以用VLC、PotPlayer等播放器打开)")

