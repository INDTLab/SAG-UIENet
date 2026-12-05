import os
import torch
from torch.utils.data import DataLoader
from yolov11.my_ultralytics import YOLO
from yolov11.my_ultralytics.data import YOLODataset
from yolov11.my_ultralytics.data.utils import check_det_dataset
from yolov11.my_ultralytics.utils import LOGGER
from pathlib import Path
from munch import Munch
from config import get_config

class YOLOv11DataLoader:

    def __init__(self,
                 data_config=None,
                 img_size=640,
                 batch_size=16,
                 stride=32,
                 single_cls=False,
                 pad=0.0,
                 rect=False,
                 workers=8,
                 image_weights=False,
                 quad=False,
                 prefix='',
                 shuffle=True,
                 seed=0,
                 task='detect'):

        self.data_config = data_config
        self.img_size = img_size
        self.batch_size = batch_size
        self.stride = stride
        self.single_cls = single_cls
        self.pad = pad
        self.rect = rect
        self.workers = workers
        self.image_weights = image_weights
        self.quad = quad
        self.prefix = prefix
        self.shuffle = shuffle
        self.seed = seed
        self.task = task

        self.data_dict = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None

    def load_data_config(self, config_path):

        if isinstance(config_path, str):
            self.data_dict = check_det_dataset(config_path)
        elif isinstance(config_path, dict):
            self.data_dict = config_path
            self._validate_data_dict()
        else:
            raise ValueError("data_config必须是文件路径或字典")

    def _validate_data_dict(self):

        required_keys = ['path']
        for key in required_keys:
            if key not in self.data_dict:
                raise ValueError(f"数据配置中缺少必需的键: {key}")

        data_path = Path(self.data_dict['path'])
        if not data_path.exists():
            raise FileNotFoundError(f"数据集路径不存在: {data_path}")

        for split in ['train', 'val', 'test']:
            if split in self.data_dict:
                split_path = data_path / self.data_dict[split]
                if split_path.exists():
                    self.data_dict[split] = str(split_path)
                else:
                    LOGGER.warning(f"{split}路径不存在: {split_path}")

        if 'names' in self.data_dict:
            if 'nc' not in self.data_dict:
                self.data_dict['nc'] = len(self.data_dict['names'])
        elif 'nc' in self.data_dict:
            self.data_dict['names'] = {i: f'class{i}' for i in range(self.data_dict['nc'])}
        else:
            raise ValueError("数据配置中必须包含'names'或'nc'")

        default_config = {
            'channels': 3,  # RGB图像
            'task': 'detect',
            'mode': 'train'
        }

        for key, value in default_config.items():
            if key not in self.data_dict:
                self.data_dict[key] = value

    def create_dataset(self, img_path, mode='train'):

        dataset_args = {
            'img_path': img_path,
            'imgsz': self.img_size,
            'augment': mode == 'train',  # 只在训练时使用数据增强
            'cache': False,  # 可以设置为True来缓存图像
            'prefix': f'{self.prefix}{mode}: ',
            'data': self.data_dict
        }

        optional_args = {
            'rect': self.rect,
            'single_cls': self.single_cls,
            'stride': int(self.stride),
            'pad': self.pad,
            'task': self.task,
            'fraction': 1.0
        }

        for key, value in optional_args.items():
            try:
                dataset_args[key] = value
            except:
                pass

        try:
            return YOLODataset(**dataset_args)
        except Exception as e:
            LOGGER.warning(f"使用完整参数创建{mode}数据集失败: {e}")
            return YOLODataset(
                img_path=img_path,
                imgsz=self.img_size,
                augment=mode == 'train',
                cache=False,
                prefix=f'{self.prefix}{mode}: ',
                data=self.data_dict
            )

    def create_dataloader(self, dataset, shuffle=None):

        if shuffle is None:
            shuffle = self.shuffle

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.workers,
            pin_memory=True,
            collate_fn=getattr(dataset, 'collate_fn', None),  # 使用数据集的collate函数
            drop_last=True # 训练集验证集都丢弃最后一个batch，避免报错
        )

    def setup_dataloaders(self, data_config=None):

        if data_config is not None:
            self.data_config = data_config

        if self.data_config is None:
            raise ValueError("必须提供数据配置")

        self.load_data_config(self.data_config)

        if 'train' in self.data_dict:
            train_dataset = self.create_dataset(self.data_dict['train'], 'train')
            self.train_loader = self.create_dataloader(train_dataset, shuffle=True)
            LOGGER.info(f'{self.prefix}训练集: {len(train_dataset)} 张图像')

        if 'val' in self.data_dict:
            val_dataset = self.create_dataset(self.data_dict['val'], 'val')
            self.val_loader = self.create_dataloader(val_dataset, shuffle=False)
            LOGGER.info(f'{self.prefix}验证集: {len(val_dataset)} 张图像')

        if 'test' in self.data_dict:
            test_dataset = self.create_dataset(self.data_dict['test'], 'test')
            self.test_loader = self.create_dataloader(test_dataset, shuffle=False)
            LOGGER.info(f'{self.prefix}测试集: {len(test_dataset)} 张图像')

    def get_dataloader(self, split='train'):

        if split == 'train':
            return self.train_loader
        elif split == 'val':
            return self.val_loader
        elif split == 'test':
            return self.test_loader
        else:
            raise ValueError(f"不支持的数据分割: {split}")

    def __len__(self):
        if self.train_loader:
            return len(self.train_loader)
        return 0

    def __iter__(self):
        if self.train_loader:
            return iter(self.train_loader)
        else:
            raise ValueError("训练数据加载器未初始化")



def getDataloaders(args):
    data_config = {
        'path': '/data1/qinghe/数据集/USIS10K/',
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'names': {
            0: 'wrecks/ruins',
            1: 'fish',
            2: 'reefs',
            3: 'aquatic plants',
            4: 'human divers',
            5: 'robots',
            6: 'sea-floor'
        }
    }


# data_config = {
#     'path': '/data1/qinghe/数据集/UIIS/',
#     'train': 'train/images',
#     'val': 'val/images',
#     'test': 'val/images',
#     'names': {
#         0: 'fish',
#         1: 'reefs',
#         2: 'plants',
#         3: 'ruins',
#         4: 'human',
#         5: 'robot',
#         6: 'seafloor',
#     },
# }

# data_config = {
#     'path': '/data1/qinghe/数据集/USIS16K/',
#     'train': 'train/images',
#     'val': 'val/images',
#     'test': 'val/images',
#     'nc': 158
# }


# data_config = {
#      'path': '/data1/qinghe/数据集/UIIS10K/',
#      'train': 'train/images',
#      'val': 'test/images',
#      'test': 'test/images',
#      'nc': 10
# }

# 创建数据加载器
    dataloader = YOLOv11DataLoader(
        data_config=data_config,
        img_size=args.image_height,
        batch_size=args.train_batch_size,
        workers=args.num_workers,
        shuffle=True,
    )

# 设置数据加载器
    dataloader.setup_dataloaders()

# 获取数据加载器
    train_loader = dataloader.get_dataloader('train')
    val_loader = dataloader.get_dataloader('val')
    test_loader = dataloader.get_dataloader('test')

    return train_loader, val_loader, test_loader



class InputFetcher:
    def __init__(self, loader, use_yolo_format=True, device=None):
        self.loader = loader
        self.use_yolo_format = use_yolo_format
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _fetch_refs(self):
        try:
            if self.use_yolo_format:
                batch = next(self.iter)
            else:
                x, name, targets, sod_map = next(self.iter)
        except (AttributeError, StopIteration):
            self.iter = iter(self.loader)
            if self.use_yolo_format:
                batch = next(self.iter)
            else:
                x, name, targets, sod_map = next(self.iter)

        if self.use_yolo_format:
            return batch
        else:
            return x, name, targets, sod_map

    def __next__(self):
        if self.use_yolo_format:
            batch = self._fetch_refs()

            for key in ['img', 'bboxes', 'cls', 'batch_idx', 'sod_maps', 'ori_shape', 'resized_shape', 'ratio_pad']:
                if key in batch and isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(self.device)


            inputs = Munch(
                batch = batch
            )
        else:
            x, img_name, targets, sod_map = self._fetch_refs()
            inputs = Munch(img_raw=x, img_name=img_name, targets=targets, sod_map=sod_map)

        return inputs
