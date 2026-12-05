# -*-coding:utf-8-*-
from trainer import Trainer
from tester import Tester
from utils import create_folder, setup_seed
from config import get_config
import torch
from munch import Munch
from yolo_dataloader import getDataloaders

'''
    运行代码时，如果修改了数据集
    1、修改yolo_dataloader中的data_config
    2、修改yaml文件
'''

def main(args):
# for fast training.
    torch.backends.cudnn.benchmark = True

    setup_seed(args.seed)

# 如果目录不存在，创建目录
    create_folder(args.save_root_dir, args.version, args.model_save_path) # results/PDDNet-Re/models
    create_folder(args.save_root_dir, args.version, args.sample_path) # results/PDDNet-Re/samples
    create_folder(args.save_root_dir, args.version, args.log_path) # results/PDDNet-Re/logs
    create_folder(args.save_root_dir, args.version, args.val_result_path) # results/PDDNet-Re/validation
    create_folder(args.save_root_dir, args.version, args.test_result_path) # results/PDDNet-Re/test_UIEB

    train_loader, val_loader, test_loader = getDataloaders(args)

    if args.mode == 'train':
        loaders = Munch(ref=train_loader, val=val_loader)

        trainer = Trainer(loaders, args)

# 训练gan的生成器和判别器
        trainer.train()

    elif args.mode == 'test':
        loaders = Munch(tes=test_loader, val=val_loader)

        tester = Tester(loaders, args)

        tester.test(args.pretrained_model, args.test_bestModel)

    else:
        raise NotImplementedError('Mode [{}] is not found'.format(args.mode))


if __name__ == '__main__':
    args = get_config()
# if args.is_print_network:
#     print(args)

    main(args)