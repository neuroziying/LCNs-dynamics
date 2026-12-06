import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

def plot_staggered_curves(folder_path, fixed_offset=None):
    """
    将CSV数据画成上下错开的一张图
    """
    
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    
    if not csv_files:
        print(f"在文件夹 {folder_path} 中未找到CSV文件")
        return
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(14, 10))
    
    n_files = len(csv_files)
    colors = plt.cm.tab10(np.linspace(0, 1, n_files))
    if n_files > 10:
        colors = plt.cm.tab20(np.linspace(0, 1, n_files))
    if n_files > 20:
        colors = plt.cm.viridis(np.linspace(0, 1, n_files))
    
    # 处理固定偏移量参数
    if fixed_offset is not None:
        try:
            fixed_offset = float(fixed_offset)
        except (ValueError, TypeError):
            print("固定偏移量参数无效，使用自动计算")
            fixed_offset = None
    
    # 如果没有提供固定偏移量，自动计算
    if fixed_offset is None:
        all_ranges = []
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                # 检查数据格式：有列名还是只有数据
                if 'time_seconds' in df.columns and any(col in df.columns for col in ['original_y', 'cleaned_y', 'smoothed_y']):
                    # 有列名的格式
                    for col in ['original_y', 'cleaned_y', 'smoothed_y']:
                        if col in df.columns:
                            data_range = df[col].max() - df[col].min()
                            all_ranges.append(data_range)
                else:
                    # 只有数据的格式：第一列是t，第二列是y
                    if df.shape[1] >= 2:
                        y = df.iloc[:, 1].values
                        data_range = np.max(y) - np.min(y)
                        all_ranges.append(data_range)
            except:
                continue
        
        if all_ranges:
            fixed_offset = float(max(all_ranges)) * 1.2
        else:
            fixed_offset = 50.0
    
    print(f"使用偏移量: {fixed_offset:.2f}")
    
    # 处理每个文件
    for i, file_path in enumerate(csv_files):
        try:
            df = pd.read_csv(file_path)
            file_name = os.path.splitext(os.path.basename(file_path))[0]
            
            # 简化标签
            label = file_name
            
            # 检查数据格式并获取数据
            if 'time_seconds' in df.columns:
                # 格式1: 有列名
                time = df['time_seconds']
                # 优先使用smoothed_y，如果没有则用cleaned_y，再没有则用original_y
                if 'smoothed_y' in df.columns:
                    y_data = df['smoothed_y']
                elif 'cleaned_y' in df.columns:
                    y_data = df['cleaned_y']
                elif 'original_y' in df.columns:
                    y_data = df['original_y']
                else:
                    print(f"文件 {file_name} 中没有找到y数据列，跳过")
                    continue
            else:
                # 格式2: 只有数据，第一列是t，第二列是y
                if df.shape[1] >= 2:
                    time = df.iloc[:, 0]  # 第一列是时间
                    y_data = df.iloc[:, 1]  # 第二列是y值
                else:
                    print(f"文件 {file_name} 数据列不足，跳过")
                    continue
            
            # 计算偏移量（从中间开始向上下展开）
            offset = (i - (n_files - 1) / 2) * fixed_offset
            
            # 绘制曲线
            ax.plot(time, y_data + offset, 
                   color=colors[i], linewidth=1.5, 
                   label=f"{label}")
            
            print(f"已绘制: {label}, 偏移量: {offset:.2f}")
                
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
            continue
    
    # 设置图形属性
    ax.set_xlabel('time(s)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    
    ax.set_title('Y(t)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # 保存图像
    output_path = os.path.join(folder_path, 'staggered_curves_plot.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"图像已保存到: {output_path}")
    
    plt.show()

def plot_staggered_centered(folder_path, fixed_offset=None):
    """
    将CSV数据先中心化再上下错开显示
    """
    
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    
    if not csv_files:
        print(f"在文件夹 {folder_path} 中未找到CSV文件")
        return
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(14, 10))
    
    n_files = len(csv_files)
    colors = plt.cm.tab10(np.linspace(0, 1, n_files))
    if n_files > 10:
        colors = plt.cm.tab20(np.linspace(0, 1, n_files))
    if n_files > 20:
        colors = plt.cm.viridis(np.linspace(0, 1, n_files))
    
    # 处理固定偏移量参数
    if fixed_offset is not None:
        try:
            fixed_offset = float(fixed_offset)
        except (ValueError, TypeError):
            print("固定偏移量参数无效，使用自动计算")
            fixed_offset = None
    
    # 如果没有提供固定偏移量，自动计算
    if fixed_offset is None:
        all_ranges = []
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                if 'time_seconds' in df.columns and any(col in df.columns for col in ['original_y', 'cleaned_y', 'smoothed_y']):
                    for col in ['original_y', 'cleaned_y', 'smoothed_y']:
                        if col in df.columns:
                            centered_data = df[col] - df[col].mean()
                            data_range = centered_data.max() - centered_data.min()
                            all_ranges.append(data_range)
                else:
                    if df.shape[1] >= 2:
                        y = df.iloc[:, 1].values
                        centered_data = y - np.mean(y)
                        data_range = np.max(centered_data) - np.min(centered_data)
                        all_ranges.append(data_range)
            except:
                continue
        
        if all_ranges:
            fixed_offset = float(max(all_ranges)) * 1.2
        else:
            fixed_offset = 50.0
    
    print(f"使用偏移量: {fixed_offset:.2f}")
    
    # 处理每个文件
    for i, file_path in enumerate(csv_files):
        try:
            df = pd.read_csv(file_path)
            file_name = os.path.splitext(os.path.basename(file_path))[0]
            label = file_name
            
            # 获取数据
            if 'time_seconds' in df.columns:
                time = df['time_seconds']
                if 'smoothed_y' in df.columns:
                    y_data = df['smoothed_y']
                elif 'cleaned_y' in df.columns:
                    y_data = df['cleaned_y']
                elif 'original_y' in df.columns:
                    y_data = df['original_y']
                else:
                    continue
            else:
                if df.shape[1] >= 2:
                    time = df.iloc[:, 0]
                    y_data = df.iloc[:, 1]
                else:
                    continue
            
            # 中心化数据
            centered_data = y_data - np.mean(y_data)
            
            # 计算偏移量
            offset = (i - (n_files - 1) / 2) * fixed_offset
            
            # 绘制曲线
            ax.plot(time, centered_data + offset, 
                   color=colors[i], linewidth=1.5, 
                   label=f"{label}")
            
            print(f"已绘制: {label}, 偏移量: {offset:.2f}")
                
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
            continue
    
    # 设置图形属性
    ax.set_xlabel('time(s)', fontsize=12, fontweight='bold')
    ax.set_ylabel('normalized Y', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    
    ax.set_title('normalized Y', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # 保存图像
    output_path = os.path.join(folder_path, 'staggered_centered_curves_plot.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"图像已保存到: {output_path}")
    
    plt.show()

def clean_folder_path(folder_path):
    """清理文件夹路径，移除可能的引号"""
    folder_path = folder_path.strip()
    if folder_path.startswith('"') and folder_path.endswith('"'):
        folder_path = folder_path[1:-1]
    elif folder_path.startswith("'") and folder_path.endswith("'"):
        folder_path = folder_path[1:-1]
    return folder_path

# 使用示例
if __name__ == "__main__":
    while True:
        print("\n" + "="*50)
        print("上下错开曲线绘制工具")
        print("1. 原始数据上下错开")
        print("2. 中心化后上下错开")
        print("3. 退出")
        
        choice = input("请选择模式 (1/2/3): ").strip()
        
        if choice == '3':
            print("程序退出")
            break
        elif choice not in ['1', '2']:
            print("无效选择，请重新输入")
            continue
        
        folder_path = input("请输入CSV文件所在的文件夹路径: ").strip()
        
        if folder_path.lower() == 'x':
            break
        
        # 清理路径
        folder_path = clean_folder_path(folder_path)
        
        if not folder_path:
            folder_path = "."
        
        if not os.path.exists(folder_path):
            print(f"文件夹 {folder_path} 不存在")
            continue
        
        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        if not csv_files:
            print(f"在文件夹 {folder_path} 中未找到CSV文件")
            continue
        
        print(f"找到 {len(csv_files)} 个CSV文件")
        
        offset_value = input("请输入固定偏移量（直接回车使用自动计算）: ").strip()
        
        # 如果用户输入了偏移量，确保它是浮点数
        if offset_value:
            try:
                offset_value = float(offset_value)
            except ValueError:
                print("输入无效，使用自动计算偏移量")
                offset_value = None
        else:
            offset_value = None
        
        if choice == '1':
            plot_staggered_curves(folder_path, offset_value)
        elif choice == '2':
            plot_staggered_centered(folder_path, offset_value)