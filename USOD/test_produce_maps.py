import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.baai.ac.cn'
import torch
import torch.nn.functional as F
from USOD.Code.lib.sodnet import SODNet
import time
from USOD.Code.lib.HDEM import MainModel as HDEM

# ====== 懒加载：不在 import 时加载模型 ======
_model = None
_model_kos = None
_device = None

def _get_device():
    global _device
    if _device is None:
        if torch.cuda.is_available():
            _device = torch.device("cuda")
        else:
            _device = torch.device("cpu")
    return _device

def _load_models():
    global _model, _model_kos

    if _model is not None and _model_kos is not None:
        return

    test_name = "HDANet"

    _model = SODNet(32)
    _model.load_state_dict(
        torch.load('/data1/qinghe/End_to_end_FCOS/USOD/Checkpoint/' + test_name + '/USODNet.pth',
                   map_location='cpu')
    )
    _model.eval()

    _model_kos = HDEM()
    _model_kos.load_state_dict(
        torch.load('/data1/qinghe/End_to_end_FCOS/USOD/Checkpoint/' + test_name + '/HDEM.pth',
                   map_location='cpu')
    )
    _model_kos.eval()


def produce_sodMaps(x):
    _load_models()
    device = x.device  # 跟随输入 x 所在的设备

# 将模型动态移到输入所在设备
    _model.to(device)
    _model_kos.to(device)

    bin = torch.tensor([])

    x_denorm = x * 0.5 + 0.5
    image = x_denorm.to(device)
    bin = bin.to(device)

    trans_map, atm_map______, HazefreeImage, loss_acc = _model_kos(image, not_acc=True)

    min_val = trans_map.min()
    max_val = trans_map.max()
    normalized_trans_map = (trans_map - min_val) / (max_val - min_val)

    pre_res = _model(HazefreeImage, normalized_trans_map, bin)

    res = pre_res[2]

    H, W = image.size()[2], image.size()[3]
    res = F.interpolate(res, size=(H, W), mode='bilinear', align_corners=False)
    res = res.sigmoid().data.cpu().numpy().squeeze()
    res = (res - res.min()) / (res.max() - res.min() + 1e-16)

    return res
