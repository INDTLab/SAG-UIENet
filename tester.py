# -*- coding:utf-8 -*-
import argparse
import os
import time
import torch
import numpy as np
import torch.nn as nn
from utils import Logger, denorm, ImagePool, GaussianNoise
from models import Generator, Discriminator, Generator_EESN
from tqdm import *
from yolo_dataloader import InputFetcher
import matplotlib.pyplot as plt
from pathlib import Path
from yolov11.my_ultralytics import YOLO

torch.cuda.empty_cache()


def plot_pr_curve_custom(px, py, ap, names, save_dir="pr_curve.png"):
    fig, ax = plt.subplots(figsize=(8, 6))
    line_width = 1

    for i, (p, class_ap) in enumerate(zip(py.T, ap)):  # loop over classes
        label = f'{names[i]} {class_ap.item():.3f}'
        ax.plot(px, p, linewidth=line_width, label=label)

    mean_p = py.mean(1)
    mean_ap = ap.mean()
    ax.plot(px, mean_p, color='navy', linestyle='-', linewidth=3,
            label=f'all classes {mean_ap:.3f} mAP@0.5')

    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.set_title('Precision-Recall Curve')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True)

    save_dir = Path(save_dir)
    save_dir.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_dir, dpi=200)
    plt.close(fig)


def count_parameters(model):
    """计算模型参数量(百万)- 使用简单统计方法"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params / 1e6, trainable_params / 1e6


def calculate_flops_and_params(model, input_size=(1, 3, 320, 320), device='cuda'):
    try:
        from thop import profile, clever_format

        model.eval()
        input_tensor = torch.randn(input_size).to(device)

        flops, params = profile(model, inputs=(input_tensor,), verbose=False)

        flops_formatted, params_formatted = clever_format([flops, params], "%.3f")

        flops_g = flops / 1e9  # 转换为G
        params_m = params / 1e6  # 转换为M

        return flops_g, params_m, flops_formatted, params_formatted

    except ImportError:
        print("Warning: thop not installed. Run: pip install thop")
        return None, None, None, None
    except Exception as e:
        print(f"Error calculating FLOPs: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None


def measure_fps(model, input_size=(1, 3, 320, 320), device='cuda', num_warmup=50, num_iterations=500):
    model.eval()
    input_tensor = torch.randn(input_size).to(device)

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_tensor)

    if device != 'cpu':
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(device) if device != 'cpu' else None
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(input_tensor)

    if device != 'cpu':
        torch.cuda.synchronize()

    end_time = time.time()
    total_time = end_time - start_time
    fps = num_iterations / total_time
    latency_ms = (total_time / num_iterations) * 1000  # 单张推理延迟(ms)

    return fps, latency_ms


def measure_fps_with_latency_stats(model, input_size=(1, 3, 320, 320), device='cuda',
                                    num_warmup=50, num_iterations=500):
    model.eval()
    input_tensor = torch.randn(input_size).to(device)

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_tensor)

    if device != 'cpu':
        torch.cuda.synchronize()

    latencies = []
    torch.cuda.reset_peak_memory_stats(device) if device != 'cpu' else None

    with torch.no_grad():
        for _ in range(num_iterations):
            if device != 'cpu':
                torch.cuda.synchronize()
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = model(input_tensor)
                end_event.record()
                torch.cuda.synchronize()
                latencies.append(start_event.elapsed_time(end_event))
            else:
                t_start = time.time()
                _ = model(input_tensor)
                latencies.append((time.time() - t_start) * 1000)

    latencies = np.array(latencies)
    mean_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    fps = 1000.0 / mean_latency  # 基于平均延迟计算FPS

    return fps, mean_latency, std_latency, latencies


def measure_gpu_memory(model, input_size=(1, 3, 320, 320), device='cuda'):
    if device == 'cpu':
        return 0.0

    model.eval()
    input_tensor = torch.randn(input_size).to(device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        _ = model(input_tensor)

    peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 2)  # 转换为MB

    return peak_memory




class Tester(object):
    def __init__(self, loaders, args):
        self.loaders = loaders

        self.args = args
        self.device = torch.device(f'cuda:{self.args.gpu_ids[0]}' if torch.cuda.is_available() else 'cpu')

        self.model_save_path = os.path.join(args.save_root_dir, args.version, args.model_save_path)
        self.test_result_path = os.path.join(args.save_root_dir, args.version, args.test_result_path)

        self.test_steps_per_epoch = len(self.loaders.tes)

        self.class_names = ['wrecks/ruins', 'fish', 'reefs', 'aquatic plants', 'human divers', 'robots', 'sea-floor']
        self.custom_colors = self.get_custom_colors()

        self.build_model()

    def get_custom_colors(self):

        colors = {
            0: (128, 255, 255),  # wrecks/ruins - 青色
            1: (11, 218, 237),  # fish - 青蓝色
            2: (243, 242, 247),  # reefs - 浅灰白色
            3: (128, 255, 128),  # aquatic plants - 浅绿色
            4: (16, 31, 101),  # human divers - 深蓝色
            5: (255, 128, 0),  # robots - 橙色
            6: (192, 192, 192),  # sea-floor - 银色
        }
        return colors

    def get_text_color(self, cls_id):

        if cls_id == 4:  # human divers
            return (255, 255, 255)  # 白色
        else:
            return (0, 0, 0)  # 黑色

    def calculate_model_metrics(self, input_size=(1, 3, 320, 320)):

        print("\n" + "=" * 70)
        print("CALCULATING MODEL PERFORMANCE METRICS")
        print("=" * 70)

        print("\n[1] Calculating Params & FLOPs...")
        print("-" * 70)

        g_params_m = 0.0
        g_flops_g = 0.0
        yolo_params_m = 0.0
        yolo_flops_g = 0.0

        try:
            print("Generator:")
            g_flops_g, g_params_m, g_flops_fmt, g_params_fmt = calculate_flops_and_params(
                self.G, input_size, self.device
            )

            if g_params_m is not None:
                print(f"  Params: {g_params_fmt} ({g_params_m:.2f} M)")
                print(f"  FLOPs:  {g_flops_fmt} ({g_flops_g:.2f} G)")
            else:
                g_params_m, _ = count_parameters(self.G)
                print(f"  Params (fallback): {g_params_m:.2f} M")
                g_flops_g = 0.0

            print("YOLO Detector:")
            yolo_input_size = (1, 3, 320, 320)
            yolo_flops_g, yolo_params_m, yolo_flops_fmt, yolo_params_fmt = calculate_flops_and_params(
                self.validator_model, yolo_input_size, self.device
            )

            if yolo_params_m is not None:
                print(f"  Params: {yolo_params_fmt} ({yolo_params_m:.2f} M)")
                print(f"  FLOPs:  {yolo_flops_fmt} ({yolo_flops_g:.2f} G)")
            else:
                yolo_params_m, _ = count_parameters(self.validator_model)
                print(f"  Params (fallback): {yolo_params_m:.2f} M")
                yolo_flops_g = 0.0

            total_params_m = g_params_m + yolo_params_m
            total_flops_g = g_flops_g + yolo_flops_g

            print(f"\n  Total Params: {total_params_m:.2f} M")
            print(f"  Total FLOPs:  {total_flops_g:.2f} G")

        except Exception as e:
            print(f"Error calculating complexity: {e}")
            import traceback
            traceback.print_exc()

            g_params_m, _ = count_parameters(self.G)
            yolo_params_m, _ = count_parameters(self.validator_model)
            total_params_m = g_params_m + yolo_params_m
            total_flops_g = 0.0

            print(f"\n  [Fallback] Generator Params:  {g_params_m:.2f} M")
            print(f"  [Fallback] YOLO Params:       {yolo_params_m:.2f} M")
            print(f"  [Fallback] Total Params:       {total_params_m:.2f} M")


        print("\n[2] Calculating FPS & Latency (warmup=50, iterations=500)...")
        print("-" * 70)

        print("Generator:")
        g_fps, g_mean_lat, g_std_lat, g_latencies = measure_fps_with_latency_stats(
            self.G, input_size, self.device, num_warmup=50, num_iterations=500
        )
        print(f"  FPS:     {g_fps:.2f}")
        print(f"  Latency: {g_mean_lat:.2f} ± {g_std_lat:.2f} ms")

        print("End-to-End Pipeline (Generator + YOLO):")
        pipeline_fps, pipe_mean_lat, pipe_std_lat, pipe_latencies = self.measure_pipeline_fps_with_latency(
            input_size, num_warmup=50, num_iterations=500
        )
        print(f"  FPS:     {pipeline_fps:.2f}")
        print(f"  Latency: {pipe_mean_lat:.2f} ± {pipe_std_lat:.2f} ms")


        print("\n[3] Calculating GPU Memory...")
        print("-" * 70)

        g_gpu_mem = measure_gpu_memory(self.G, input_size, self.device)
        print(f"Generator Peak GPU Memory:       {g_gpu_mem:.2f} MB")

        pipeline_gpu_mem = self.measure_pipeline_gpu_memory(input_size)
        print(f"Pipeline Peak GPU Memory:        {pipeline_gpu_mem:.2f} MB")


        print("\n" + "=" * 70)
        print("PERFORMANCE METRICS SUMMARY")
        print("=" * 70)
        print(f"{'Metric':<30} {'Generator':<20} {'YOLO':<20} {'Pipeline':<20}")
        print("-" * 70)
        print(f"{'Params (M)':<30} {g_params_m:<20.2f} {yolo_params_m:<20.2f} {total_params_m:<20.2f}")
        print(f"{'FLOPs (G)':<30} {g_flops_g:<20.2f} {yolo_flops_g:<20.2f} {total_flops_g:<20.2f}")
        print(f"{'FPS':<30} {g_fps:<20.2f} {'-':<20} {pipeline_fps:<20.2f}")
        print(f"{'Latency (ms)':<30} {f'{g_mean_lat:.2f}±{g_std_lat:.2f}':<20} {'-':<20} {f'{pipe_mean_lat:.2f}±{pipe_std_lat:.2f}':<20}")
        print(f"{'GPU Memory (MB)':<30} {g_gpu_mem:<20.2f} {'-':<20} {pipeline_gpu_mem:<20.2f}")
        print("=" * 70 + "\n")

        metrics_dict = {
            'Generator': {
                'params_m': g_params_m,
                'flops_g': g_flops_g,
                'fps': g_fps,
                'latency_mean_ms': g_mean_lat,
                'latency_std_ms': g_std_lat,
                'gpu_memory_mb': g_gpu_mem,
            },
            'YOLO': {
                'params_m': yolo_params_m,
                'flops_g': yolo_flops_g,
            },
            'Pipeline': {
                'total_params_m': total_params_m,
                'total_flops_g': total_flops_g,
                'end_to_end_fps': pipeline_fps,
                'latency_mean_ms': pipe_mean_lat,
                'latency_std_ms': pipe_std_lat,
                'gpu_memory_mb': pipeline_gpu_mem,
            }
        }

        self.save_metrics_to_file(metrics_dict)

    def measure_pipeline_fps_with_latency(self, input_size=(1, 3, 320, 320),
                                           num_warmup=50, num_iterations=500):

        self.G.eval()
        self.validator_model.eval()

        input_tensor = torch.randn(input_size).to(self.device)

        with torch.no_grad():
            for _ in range(num_warmup):
                fake_exp, _, _ = self.G(input_tensor)
                _ = self.validator_model(fake_exp)

        torch.cuda.synchronize()

        latencies = []
        with torch.no_grad():
            for _ in range(num_iterations):
                torch.cuda.synchronize()
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                fake_exp, _, _ = self.G(input_tensor)
                _ = self.validator_model(fake_exp)
                end_event.record()
                torch.cuda.synchronize()
                latencies.append(start_event.elapsed_time(end_event))

        latencies = np.array(latencies)
        mean_latency = np.mean(latencies)
        std_latency = np.std(latencies)
        fps = 1000.0 / mean_latency

        return fps, mean_latency, std_latency, latencies

    def measure_pipeline_gpu_memory(self, input_size=(1, 3, 320, 320)):

        if self.device.type == 'cpu':
            return 0.0

        self.G.eval()
        self.validator_model.eval()

        input_tensor = torch.randn(input_size).to(self.device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        with torch.no_grad():
            fake_exp, _, _ = self.G(input_tensor)
            _ = self.validator_model(fake_exp)

        peak_memory = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)

        return peak_memory

    def save_metrics_to_file(self, metrics_dict):

        output_file = os.path.join(self.test_result_path, 'model_metrics.txt')
        os.makedirs(self.test_result_path, exist_ok=True)

        with open(output_file, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("Model Performance Metrics\n")
            f.write("=" * 70 + "\n\n")

            for model_name, metrics in metrics_dict.items():
                f.write(f"[{model_name}]\n")
                for key, value in metrics.items():
                    if isinstance(value, float):
                        f.write(f"  {key}: {value:.3f}\n")
                    else:
                        f.write(f"  {key}: {value}\n")
                f.write("\n")

        print(f"Metrics saved to: {output_file}")

    def test(self, pretrained_model, test_bestModel):

        dt, augment, validation_model, test_dataloader = self.yolov11_validator.validator_before_options(
            model=self.validator_model)

        """ Test UEGAN ."""
        self.load_pretrained_model(pretrained_model, test_bestModel)

        self.G.eval()
        self.net_YOLOV11.eval()

        self.calculate_model_metrics(input_size=(1, 3, 320, 320))

        test_start = 0
        test_total_steps = len(self.loaders.tes)
        fetcher_tes = InputFetcher(test_dataloader, device=self.device)

        output_dir = Path(self.test_result_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        save_img_dir = output_dir / "images"
        save_img_dir.mkdir(parents=True, exist_ok=True)

        pbar = tqdm(total=(test_total_steps - test_start), desc='Test epoches', position=test_start)

        with torch.no_grad():
            for test_step in range(test_start, test_total_steps):
                input = next(fetcher_tes)
                test_yolo_batch = input.batch

                test_real_raw = test_yolo_batch['img']

                test_real_raw = test_real_raw.float() / 255.0
                mean = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).to(test_real_raw.device)
                std = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).to(test_real_raw.device)
                test_real_raw = (test_real_raw - mean) / std

                test_fake_exp, test_saliency, binary_map = self.G(test_real_raw)

                img_names = []
                for p in test_yolo_batch['im_file']:
                    name = os.path.splitext(os.path.basename(p))[0]
                    img_names.append(name)

                save_det_dir = output_dir / "detect_results"
                save_det_dir.mkdir(parents=True, exist_ok=True)

                for b in range(test_fake_exp.size(0)):
                    img_denorm = test_fake_exp[b:b + 1][0].cpu()  # [3,H,W], float32

                    img_name = img_names[b]

                    results = self.net_YOLOV11(img_denorm.unsqueeze(0), imgsz=320, device=str(self.args.gpu_ids[0]))

                    result = results[0]  # 一张图
                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy().astype(int)

                    from PIL import Image, ImageDraw, ImageFont
                    import numpy as np

                    img_np = (img_denorm.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    img_pil = Image.fromarray(img_np)
                    draw = ImageDraw.Draw(img_pil)

                    for (x1, y1, x2, y2), conf, cls in zip(boxes, scores, classes):
                        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                        color = self.custom_colors.get(cls, (255, 255, 255))  # 默认白色

                        line_width = max(1, int((img_pil.width + img_pil.height) / 2 * 0.002))

                        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

                        label = f"{result.names[cls]} {conf:.2f}"

                        try:
                            font = ImageFont.truetype("arial.ttf", 16)  # 从12改为16
                        except:
                            try:
                                font = ImageFont.truetype("DejaVuSans.ttf", 16)
                            except:
                                font = ImageFont.load_default()

                        try:
                            bbox = draw.textbbox((0, 0), label, font=font)
                            text_w = bbox[2] - bbox[0]
                            text_h = bbox[3] - bbox[1]
                        except:
                            text_w, text_h = font.getsize(label)

                        pad_x = 4
                        pad_y = 2

                        bg_x1, bg_y1 = x1, y1 - text_h - pad_y * 2
                        if bg_y1 < 0:
                            bg_y1 = y1
                            bg_y2 = bg_y1 + text_h + pad_y * 2
                        else:
                            bg_y2 = y1

                        bg_x2 = bg_x1 + text_w + pad_x * 2

                        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=color)

                        text_color = self.get_text_color(cls)

                        draw.text((bg_x1 + pad_x, bg_y1 + pad_y), label, fill=text_color, font=font)

                    save_path = save_det_dir / f"{img_name}_detect.jpg"
                    img_pil.save(save_path)

                test_yolo_batch['img'] = test_fake_exp

                from torchvision.utils import save_image

                test_real_raw_denorm = denorm(test_real_raw)
                test_fake_exp_denorm = test_fake_exp

                for b in range(test_real_raw.size(0)):
                    raw_img = test_real_raw_denorm[b:b + 1]

                    saliency_map = binary_map[b:b + 1]
                    if saliency_map.size(1) == 1:  # 如果是单通道
                        saliency_map = saliency_map.repeat(1, 3, 1, 1)
                    saliency_map = torch.clamp(saliency_map, 0, 1)

                    enhanced_img = test_fake_exp_denorm[b:b + 1]

                    diff_img = torch.abs(enhanced_img - raw_img)
                    diff_img = torch.clamp(diff_img * 2.0, 0, 1)  # 放大2倍并限制范围

                    concat_img = torch.cat([
                        raw_img,  # 原始图像
                        saliency_map,  # 显著图
                        enhanced_img,  # 增强图像
                        diff_img  # 差异图
                    ], dim=3)  # dim=3 表示在宽度维度拼接

                    save_path = save_img_dir / f"{img_names[b]}_4views.png"
                    save_image(concat_img, str(save_path))

                self.yolov11_validator(dt, augment, test_step, test_yolo_batch, model=validation_model)

                pbar.update(1)

        pbar.close()

        stats = self.yolov11_validator.validator_after_options(None, validation_model, dt)

        print(stats)

    """define some functions"""

    def build_model(self):
        self.G = Generator_EESN(self.args.g_conv_dim, self.args.g_norm_fun, self.args.g_act_fun,
                                self.args.g_use_sn).to(self.device)

        self.net_YOLOV11 = YOLO("/data1/qinghe/End_to_end_Yolov11_Improve/results/感知损失——取值0.1——USIS10K数据集/models/best_detect.pt")
        self.net_YOLOV11.model.to(self.device)

        self.yolov11_validator, self.validator_model = self.net_YOLOV11.val(
            data='USIS10K.yaml', imgsz=320, batch=32, split='test',
            device=str(self.args.gpu_ids[0]))  # ★ 改为动态

        self.validator_model.to(self.device)

        if self.args.parallel:
            self.G.to(self.args.gpu_ids[0])
            self.G = nn.DataParallel(self.G, self.args.gpu_ids)
        print("=== Models have been created ===")

        if self.args.is_print_network:
            self.print_network(self.G, 'Generator')
            self.print_network(self.net_YOLOV11, 'net_YOLOV11')

    def print_network(self, model, name):
        num_params = 0
        for p in model.parameters():
            num_params += p.numel()
        print("=== The number of parameters of the above model [{}] is [{}] or [{:>.4f}M] ===".format(name, num_params,
                                                                                                      num_params / 1e6))

    def load_pretrained_model(self, resume_epochs, test_bestModel):
        if test_bestModel:
            checkpoint_path = self.args.bestModelPath
        else:
            checkpoint_path = os.path.join(self.model_save_path,
                                           '{}_{}_{}.pth'.format(self.args.version, self.args.adv_loss_type,
                                                                 resume_epochs))

        print("验证模型地址:{}".format(checkpoint_path))

        if torch.cuda.is_available():
            checkpoint = torch.load(checkpoint_path, map_location=f"cuda:{self.args.gpu_ids[0]}")
            self.G.load_state_dict(checkpoint['G_net'])
        else:
            checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
            self.G.load_state_dict(checkpoint['G_net'])

        print("=========== loaded trained models (epochs: {})! ===========".format(resume_epochs))