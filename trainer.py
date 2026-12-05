# -*- coding:utf-8 -*-
import argparse
import csv
import os
import time
import torch
import datetime
import torch.nn as nn
from pathlib import Path
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.utils import save_image
from torchmetrics.detection import MeanAveragePrecision
from utils import Logger, denorm, ImagePool, reduce_dict
from tqdm import *
from models import Generator, Discriminator, Generator_EESN
from yolo_dataloader import InputFetcher
from losses import PerceptualLoss, GANLoss, FFTloss, ColorLoss, No_Salient_Loss, SpatialLoss, MaskedTVLoss
from yolov11.my_ultralytics import YOLO
from PIL import Image
import numpy as np


class Trainer(object):
    def __init__(self, loaders, args):
        self.loaders = loaders

        self.args = args
        self.device = torch.device(f'cuda:{self.args.gpu_ids[0]}' if torch.cuda.is_available() else 'cpu')

        self.model_save_path = os.path.join(args.save_root_dir, args.version, args.model_save_path)
        self.sample_path = os.path.join(args.save_root_dir, args.version, args.sample_path)
        self.log_path = os.path.join(args.save_root_dir, args.version, args.log_path)
        self.val_result_path = os.path.join(args.save_root_dir, args.version, args.val_result_path)

        self.max_map = 0.0

        self.train_steps_per_epoch = len(self.loaders.ref)
        self.batch_index = 0
        self.yolo_epoch = -1
        self.tloss = None
        self.epoch_start = True
        self.epoch_end = True

        self.build_model()


    '''
        三阶段训练策略
    '''
    def train(self):
        self.fetcher = InputFetcher(self.train_loader, device=self.device)
        self.fetcher_val = InputFetcher(self.test_loader, device=self.device)

        self.model_save_step = int(self.args.model_save_epoch * self.train_steps_per_epoch)

        self.criterionPercep = PerceptualLoss().to(self.device)  # 感知损失
        self.criterionGAN = GANLoss(self.args.adv_loss_type, tensor=torch.cuda.FloatTensor)  # 对抗损失


        if self.args.pretrained_model:
            start_step = int(self.args.pretrained_model * self.train_steps_per_epoch)
            self.load_pretrained_model(self.args.pretrained_model)
        else:
            start_step = 0

        print("======================================= start training =======================================")
        self.start_time = time.time()
        total_steps = int(self.args.total_epochs * self.train_steps_per_epoch)
        self.val_start_steps = int(self.args.num_epochs_start_val * self.train_steps_per_epoch)
        self.val_each_steps = int(self.args.val_each_epochs * self.train_steps_per_epoch)

        print("=========== start to iteratively train generator and discriminator ===========")
        pbar = tqdm(total=total_steps, desc='Train epoches', initial=start_step)

        batch_num = 0
        for step in range(start_step, total_steps):
            current_epoch = step // self.train_steps_per_epoch

            if step % self.train_steps_per_epoch == 0:
                self.epoch_start = True
            else:
                self.epoch_start = False

            if (step + 1) % self.train_steps_per_epoch == 0:
                self.epoch_end = True
            else:
                self.epoch_end = False


            if current_epoch < 5:
                stage = 1  # 训练G（不加检测损失）
            elif current_epoch < 15:
                stage = 2  # 训练F
            elif current_epoch < 30:
                stage = 3  # 训练G（加检测损失）
            elif current_epoch < 160:
                stage = 4  # 训练F
            else:
                stage = 5  # 联合训练G + F

            if stage == 1:
                self.G.train()
                self.set_requires_grad(self.G, True)
            elif stage == 2:
                self.G.eval()
                '''
                    在yolo的train方法中，会自己设置为train状态
                '''
                self.set_requires_grad(self.G, False)
            elif stage == 3:
                self.G.train()
                self.set_requires_grad(self.G, True)
            elif stage == 4:
                self.G.eval()
                self.set_requires_grad(self.G, False)
            else:
                if current_epoch % 10 == 0:
                    self.G.train()
                    self.set_requires_grad(self.G, True)
                else:
                    self.G.eval()
                    self.set_requires_grad(self.G, False)

            input = next(self.fetcher)
            self.yolo_batch = input.batch

            self.real_raw = self.yolo_batch['img']
            self.real_raw = self.real_raw.float() / 255.0
            mean = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).to(self.real_raw.device)
            std = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).to(self.real_raw.device)
            self.real_raw = (self.real_raw - mean) / std

            self.real_raw_name = self.extract_image_names(self.yolo_batch['im_file'])


            with torch.no_grad() if stage == 2 or stage == 4 or (stage == 5 and current_epoch % 10 != 0) else torch.enable_grad():
                self.fake_exp, self.color_img, self.binary_map = self.G(self.real_raw)

            self.yolo_batch['img'] = self.fake_exp
            self.yolo_batch['sod_map'] = self.binary_map




            self.fake_exp_store = self.fake_exp_pool.query(self.fake_exp)  # 缓存机制，避免生成器过度依赖最新生成结果。query 方法可能从历史生成样本中随机采样，从而提升模型稳定性
            self.real_raw = denorm(self.real_raw)  # 原始输入图像， denorm反归一化操作，将数据恢复到标准的图像像素范围

            if stage == 1 or stage == 3 or (stage == 5 and current_epoch % 10 == 0):
                self.g_optimizer.zero_grad()

                g_percep_loss = 0.1 * self.criterionPercep(self.fake_exp, self.real_raw)  # 感知损失，对比生成图像 fake_exp 与输入图像 real_raw 在高层特征空间的差异
                self.g_percep_loss = g_percep_loss.item()
                g_loss = g_percep_loss

                if stage != 1:
                    if stage == 3 or (stage == 5 and current_epoch % 10 == 0):
                        detect_loss_metrics = self.yolov11_trainer._do_train(self.nb, self.nw, self.last_opt_step, step, current_epoch, self.tloss, self.world_size, self.yolo_batch, need_update=False, epoch_start=self.epoch_start, epoch_end=self.epoch_end)
                    else:
                        detect_loss_metrics = self.yolov11_trainer._do_train(self.nb, self.nw, self.last_opt_step, step, current_epoch, self.tloss, self.world_size, self.yolo_batch, epoch_start=self.epoch_start, epoch_end=self.epoch_end)
                    self.detectLosses = detect_loss_metrics['loss'].sum().to(self.device)
                    g_loss += 4.0 * self.detectLosses


                    self.last_opt_step = detect_loss_metrics['last_opt_step']
                    self.tloss = detect_loss_metrics['tloss']


                g_loss.backward()
                self.g_optimizer.step()
                self.g_loss = g_loss.item()

            else:
                self.g_loss = 0.0
                self.g_percep_loss = 0.0

            if stage == 2 or stage == 4 or (stage == 5 and current_epoch % 10 != 0):
                detect_loss_metrics = self.yolov11_trainer._do_train(self.nb, self.nw, self.last_opt_step, self.batch_index, self.yolo_epoch, self.tloss, self.world_size, self.yolo_batch, epoch_start=self.epoch_start, epoch_end=self.epoch_end)
                self.detectLosses = detect_loss_metrics['loss'].sum().item()

                self.batch_index = self.batch_index + 1
                self.last_opt_step = detect_loss_metrics['last_opt_step']
                self.tloss = detect_loss_metrics['tloss']

            else:
                self.detectLosses = 0.0


            self.print_info(step, total_steps, pbar, stage)

            if step % self.train_steps_per_epoch == 0:
                current_epoch = step // self.train_steps_per_epoch

                self.tloss = None

                if stage == 1 or stage == 3 or (stage == 5 and current_epoch % 10 == 0):
                    self.lr_scheduler_g.step(epoch=current_epoch)

                if stage == 2 or stage == 4 or stage == 5:
                    self.yolo_epoch = self.yolo_epoch + 1
                    self.batch_index = 0

                for param_group in self.g_optimizer.param_groups:
                    pbar.write("====== Epoch: {:>3d}/{}, Learning rate(lr) of Encoder(E) and Generator(G): [{}], ".format(((step + 1) // self.train_steps_per_epoch), self.args.total_epochs, param_group['lr']),end='')


            pbar.update(1)
            pbar.set_description(f"Train epoch %.2f" % ((step + 1.0) / self.train_steps_per_epoch))

        pbar.write("=========== Complete training ===========")
        pbar.close()

    def extract_image_names(self, path_list):
        image_names = []
        for path in path_list:
            filename = os.path.basename(path)  # 提取文件名，比如 train_01946.jpg
            name, _ = os.path.splitext(filename)  # 去掉扩展名，得到 train_01946
            image_names.append(name)
        return image_names


    '''
        根据LR路径获得显著图，并转为tensor
    '''
    def get_sod_map_from_lr_path(self, lr_paths, transform=None):
        single_input = isinstance(lr_paths, str)
        if single_input:
            lr_paths = [lr_paths]

        sod_tensors = []

        for lr_path in lr_paths:
            sod_path = lr_path.replace('/images/', '/SOD_MAP/')
            sod_path = sod_path.replace('jpg', 'png')

            try:
                sod_image = Image.open(sod_path)

                if sod_image.mode == 'RGB':
                    sod_image = sod_image.convert('L')

                if transform:
                    sod_tensor = transform(sod_image)
                else:
                    sod_array = np.array(sod_image).astype(np.float32) / 255.0
                    sod_tensor = torch.from_numpy(sod_array).unsqueeze(0)  # 添加通道维度

                sod_tensors.append(sod_tensor)

            except FileNotFoundError:
                print(f"警告: 找不到对应的显著图文件: {sod_path}")
                continue
            except Exception as e:
                print(f"错误: 处理文件 {sod_path} 时出错: {e}")
                continue

        if len(sod_tensors) == 0:
            if single_input:
                return torch.empty(1, 1, 0, 0)  # 单个输入时返回[1, 1, 0, 0]
            else:
                return torch.empty(0, 1, 0, 0)  # 批量输入时返回[0, 1, 0, 0]

        sod_batch = torch.stack(sod_tensors, dim=0)

        return sod_batch


    def set_requires_grad(self, model, flag):
        for p in model.parameters():
            p.requires_grad = flag

    def tensor_to_uint8_image(self, tensor):
        tensor = tensor.clone()  # 拷贝一份，避免原 tensor 被修改

        result = tensor.mul(255).add(0.5).clamp(0, 255).to(torch.uint8)

        return result


    def print_info(self, step, total_steps, pbar, stage):
        current_epoch = (step + 1) / self.train_steps_per_epoch

        if (step + 1) % self.args.info_step == 0:
            elapsed_num = time.time() - self.start_time
            elapsed = str(datetime.timedelta(seconds=elapsed_num))

            pbar.write(
                "Elapse:{:>.12s}, D_Step:{:>6d}/{}, G_Step:{:>6d}/{}, G_loss:{:>.4f}, net_YOLOV11_loss:{:>.4f}".format(
                    elapsed, step + 1, total_steps, (step + 1), total_steps, self.g_loss, self.detectLosses))

        if (step + 1) % self.args.sample_step == 0: # 每隔sample_step步执行一次保存
            for i in range(0, self.real_raw.size(0)): # 遍历batch中每个样本
                save_imgs = torch.cat(
                    [self.real_raw.data[i:i + 1, :, :, :], self.fake_exp.data[i:i + 1, :, :, :], self.binary_map.repeat(1, 3, 1, 1).data[i:i + 1, :, :, :]], 3)
                save_image(save_imgs, os.path.join(self.sample_path,
                                                   '{:s}_{:0>3.2f}_{:0>2d}_realRaw_fakeExp_realExp.png'.format(
                                                       self.real_raw_name[i], current_epoch, i)))

        if (step + 1) % self.model_save_step == 0:
            if self.args.parallel:
                if torch.cuda.device_count() > 1:
                    checkpoint = {
                        "G_net": self.G.module.state_dict(),
                        "YOLOV11": self.net_YOLOV11.module.state_dict(),
                        "epoch": current_epoch,
                        "g_optimizer": self.g_optimizer.state_dict(),
                        "lr_scheduler_g": self.lr_scheduler_g.state_dict(),
                    }
            else:
                checkpoint = {
                    "G_net": self.G.state_dict(),
                    "YOLOV11": self.net_YOLOV11.state_dict(),
                    "epoch": current_epoch,
                    "g_optimizer": self.g_optimizer.state_dict(),
                    "lr_scheduler_g": self.lr_scheduler_g.state_dict(),
                }

            modelGan_path = os.path.join(self.model_save_path,
                                                '{}_{}_{}.pth'.format(self.args.version, self.args.adv_loss_type,
                                                                      current_epoch))
            torch.save(checkpoint, modelGan_path)

            if stage != 1 and stage != 3:
                map_all = self.detectModel_validation() # 返回 mAP50
                if map_all > self.max_map:
                    self.max_map = map_all
                    torch.save(checkpoint, os.path.join(self.model_save_path, 'best_epoch{}_maxMap{}.pth'.format(current_epoch, self.max_map)))
                    save_path = Path(self.model_save_path) / 'best_detect.pt'
                    self.yolov11_trainer.save_model(save_path)
                else:
                    print('Epoch：{}的检测MAP为{}，小于目前最大MAP{}'.format(current_epoch, map_all, self.max_map))

            pbar.write("======= Save model checkpoints into {} ======".format(self.model_save_path))

    def detectModel_validation(self):

        dt, augment, validation_model = self.yolov11_validator.validator_before_options(trainer=self.yolov11_trainer)

        val_start = 0
        val_total_steps = len(self.loaders.val)

        self.G.eval()
        self.net_YOLOV11.eval()

        pbar = tqdm(total=(val_total_steps - val_start), desc='Validation epoches', position=val_start)
        with torch.no_grad():
            for val_step in range(val_start, val_total_steps):

                input = next(self.fetcher_val)
                val_yolo_batch = input.batch


                val_real_raw = val_yolo_batch['img']
                val_real_raw = val_real_raw.float() / 255.0
                mean = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).to(val_real_raw.device)
                std = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).to(val_real_raw.device)
                val_real_raw = (val_real_raw - mean) / std

                val_fake_exp, _, _ = self.G(val_real_raw)

                val_yolo_batch['img'] = val_fake_exp

                self.yolov11_validator(dt, augment, val_step, val_yolo_batch, trainer = self.yolov11_trainer, model = validation_model)

                pbar.update(1)

        pbar.close()

        stats = self.yolov11_validator.validator_after_options(self.yolov11_trainer, validation_model, dt)

        return stats['metrics/mAP50(B)'] # 返回 mAP@[0.5]


    def build_model(self):
        self.G = Generator_EESN(self.args.g_conv_dim, self.args.g_norm_fun, self.args.g_act_fun, self.args.g_use_sn).to(self.device)


        '''
            定义YOLOV11模型
        '''
        self.net_YOLOV11 = YOLO("yolo11.yaml")
        self.yolov11_trainer = self.net_YOLOV11.train(data="UIIS.yaml", device=self.args.gpu_ids, imgsz=320, batch=self.args.train_batch_size, epochs=self.args.total_epochs)

        self.world_size = self.yolov11_trainer.train()
        self.nb, self.nw, self.last_opt_step, self.yolov11_validator, self.train_loader, self.test_loader = self.yolov11_trainer.before_train_options(self.train_steps_per_epoch, self.world_size)


        if self.args.parallel:
            self.G.to(self.args.gpu_ids[0])
            self.G = nn.DataParallel(self.G, self.args.gpu_ids)
        print("=== Models have been created ===")

        if self.args.is_print_network:
            self.print_network(self.G, 'Generator')
            self.print_network(self.net_YOLOV11, 'net_YOLOV11')

        if self.args.init_type:
            self.init_weights(self.G, init_type=self.args.init_type, gain=0.02)

        if self.args.optimizer_type == 'adam':
            self.g_optimizer = torch.optim.Adam(params=self.G.parameters(), lr=self.args.g_lr, betas=[self.args.beta1, self.args.beta2], weight_decay=0.0001)
        elif self.args.optimizer_type == 'rmsprop':
            self.g_optimizer = torch.optim.RMSprop(params=self.G.parameters(), lr=self.args.g_lr, alpha=self.args.alpha)
        else:
            raise NotImplementedError("=== Optimizer [{}] is not found ===".format(self.args.optimizer_type))

        if self.args.lr_decay:
            def lambda_rule(epoch):
                return 1.0 - max(0, epoch + 1 - self.args.lr_num_epochs_decay) / self.args.lr_decay_ratio

            self.lr_scheduler_g = torch.optim.lr_scheduler.LambdaLR(self.g_optimizer, lr_lambda=lambda_rule)
            print("=== Set learning rate decay policy for Generator(G) and Discriminator(D) ===")

        self.fake_exp_pool = ImagePool(self.args.pool_size)

    def init_weights(self, net, init_type='kaiming', gain=0.02):
        def init_func(m):
            classname = m.__class__.__name__
            if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
                if init_type == 'normal':
                    torch.nn.init.normal_(m.weight.data, 0.0, gain)
                elif init_type == 'xavier':
                    torch.nn.init.xavier_normal_(m.weight.data, gain=gain)
                elif init_type == 'xavier_uniform':
                    torch.nn.init.xavier_uniform_(m.weight.data, gain=1.0)
                elif init_type == 'kaiming':
                    torch.nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'kaiming_uniform':
                    torch.nn.init.kaiming_uniform_(m.weight.data, a=0, mode='fan_in')
                elif init_type == 'orthogonal':
                    torch.nn.init.orthogonal_(m.weight.data, gain=gain)
                elif init_type == 'none':  # uses pytorch's default init method
                    m.reset_parameters()
                else:
                    raise NotImplementedError('Initialization method [{}] is not implemented'.format(init_type))
                if hasattr(m, 'bias') and m.bias is not None:
                    torch.nn.init.constant_(m.bias.data, 0.0)
            elif classname.find('BatchNorm2d') != -1:
                if hasattr(m, 'weight') and m.weight is not None:
                    torch.nn.init.normal_(m.weight.data, 1.0, gain)
                if hasattr(m, 'bias') and m.bias is not None:
                    torch.nn.init.constant_(m.bias.data, 0.0)
            elif classname.find('InstanceNorm2d') != -1:
                if hasattr(m, 'weight') and m.weight is not None:
                    torch.nn.init.normal_(m.weight.data, 1.0, gain)
                if hasattr(m, 'bias') and m.bias is not None:
                    torch.nn.init.constant_(m.bias.data, 0.0)

        print("=== Initialize network with [{}] ===".format(init_type))
        net.apply(init_func)

    def print_network(self, model, name):
        num_params = 0
        for p in model.parameters():
            num_params += p.numel()
        print("=== The number of parameters of the above model [{}] is [{}] or [{:>.4f}M] ===".format(name, num_params,
                                                                                                      num_params / 1e6))

    def load_pretrained_model(self, resume_epochs):
        checkpoint_path = os.path.join(self.model_save_path,
                                       '{}_{}_{}.pth'.format(self.args.version, self.args.adv_loss_type, resume_epochs))
        if torch.cuda.is_available():
            checkpoint = torch.load(checkpoint_path)
            self.G.load_state_dict(checkpoint['G_net'])
            self.net_YOLOV11.load_state_dict(checkpoint['YOLOV11'])
            self.g_optimizer.load_state_dict(checkpoint['g_optimizer'])
            self.lr_scheduler_g.load_state_dict(checkpoint['lr_scheduler_g'])
        else:
            checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
            self.G.load_state_dict(checkpoint['G_net'])
            self.net_YOLOV11.load_state_dict(checkpoint['YOLOV11'])
            self.g_optimizer.load_state_dict(checkpoint['g_optimizer'])
            self.lr_scheduler_g.load_state_dict(checkpoint['lr_scheduler_g'])

        print("=========== loaded trained models (epochs: {})! ===========".format(resume_epochs))


