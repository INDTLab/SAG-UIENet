import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def split_comparison_image(image_path):
    """
    将拼接的对比图分割为三部分:原图、二值图、增强图
    """
    img = Image.open(image_path)
    img_array = np.array(img)

# 获取图像宽度并分成三等份
    height, width = img_array.shape[:2]
    w_split = width // 3

# 分割图像
    original = img_array[:, :w_split]
    binary_map = img_array[:, w_split:2 * w_split]
    enhanced = img_array[:, 2 * w_split:]

    return original, binary_map, enhanced


def generate_heatmap_from_arrays(img1, img2, save_path, show_overlay=True):
    """
    从numpy数组生成热力图
    img1, img2: numpy数组, 形状为 (H, W, 3), 范围 [0, 255]
    show_overlay: 是否同时生成叠加在原图上的热力图
    """
# 转换到 [0, 1] 范围
    img1 = img1.astype(np.float32) / 255.0
    img2 = img2.astype(np.float32) / 255.0

# 计算差异 (L2范数)
    diff = np.sqrt(np.sum((img1 - img2) ** 2, axis=2))

# 归一化到 [0, 1]
    diff_min, diff_max = diff.min(), diff.max()
    if diff_max - diff_min > 1e-8:
        diff_norm = (diff - diff_min) / (diff_max - diff_min)
    else:
        diff_norm = np.zeros_like(diff)
        print("警告: 两张图像几乎完全相同")

# 打印统计信息
    print(f"\n差异统计:")
    print(f"  平均差异: {diff.mean():.4f}")
    print(f"  最大差异: {diff_max:.4f}")
    print(f"  最小差异: {diff_min:.4f}")
    print(f"  标准差:   {diff.std():.4f}")

# 生成热力图
    heatmap = cv2.applyColorMap((diff_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

# 保存纯热力图
    Image.fromarray(heatmap_rgb).save(save_path)
    print(f"热力图已保存: {save_path}")

# 如果需要,生成叠加热力图
    if show_overlay:
# 将热力图叠加到原图上 (50%透明度)
        overlay = (img1 * 0.5 + heatmap_rgb.astype(np.float32) / 255.0 * 0.5)
        overlay = (overlay * 255).astype(np.uint8)

        overlay_path = save_path.replace('.png', '_overlay.png')
        Image.fromarray(overlay).save(overlay_path)
        print(f"叠加热力图已保存: {overlay_path}")

    return heatmap_rgb, diff_norm


def create_heatmap_visualization(original, enhanced, heatmap, save_path):
    """
    创建一个包含原图、增强图和热力图的可视化对比
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original)
    axes[0].set_title('Original Image', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(enhanced)
    axes[1].set_title('Enhanced Image', fontsize=12)
    axes[1].axis('off')

    im = axes[2].imshow(heatmap, cmap='jet')
    axes[2].set_title('Difference Heatmap', fontsize=12)
    axes[2].axis('off')

# 添加颜色条
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"可视化对比图已保存: {save_path}")


def main(comparison_image_path, output_dir='./'):
    """
    主函数:处理拼接图并生成热力图

    Args:
        comparison_image_path: 拼接图路径
        output_dir: 输出目录
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    print(f"正在处理图像: {comparison_image_path}")

# 分割拼接图
    original, binary_map, enhanced = split_comparison_image(comparison_image_path)
    print(f"图像尺寸: {original.shape}")

# 生成热力图
    base_name = os.path.splitext(os.path.basename(comparison_image_path))[0]
    heatmap_path = os.path.join(output_dir, f'{base_name}_heatmap.png')

    heatmap_rgb, diff_norm = generate_heatmap_from_arrays(
        original, enhanced, heatmap_path, show_overlay=True
    )

# 创建完整的可视化对比
    viz_path = os.path.join(output_dir, f'{base_name}_visualization.png')
    create_heatmap_visualization(original, enhanced, diff_norm, viz_path)

    print("\n处理完成!")
    return original, enhanced, heatmap_rgb


# 使用示例
if __name__ == '__main__':
# 替换为您的图像路径
    comparison_image_path = "/data1/qinghe/End_to_end_Yolov11_Improve/results/USIS10K_1/single_image_results/test_00200_comparison.png"
    output_dir = './heatmap_results'

    try:
        original, enhanced, heatmap = main(comparison_image_path, output_dir)
        print("\n所有文件已生成:")
        print(f"  - 纯热力图: {output_dir}/xxx_heatmap.png")
        print(f"  - 叠加热力图: {output_dir}/xxx_heatmap_overlay.png")
        print(f"  - 可视化对比: {output_dir}/xxx_visualization.png")
    except FileNotFoundError:
        print(f"错误: 找不到文件 {comparison_image_path}")
        print("请修改 comparison_image_path 为您的实际文件路径")