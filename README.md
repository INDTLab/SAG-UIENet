<img width="1029" height="153" alt="image" src="https://github.com/user-attachments/assets/75701731-33ea-4aea-bde7-63354abff02f" />


<p align="center"> 
<a href="https://indtlab.github.io/projects/SAG-UIENet.html" ><img src="https://img.shields.io/badge/HOME-Paper-important.svg"></a>
<a href="https://indtlab.github.io/projects/Packages/SAG-UIENet/Data/SAG-UIENet.pdf" ><img src="https://img.shields.io/badge/PDF-Paper-blueviolet.svg"></a>
</p>

# Architecture
![](https://indtlab.github.io/projects/Packages/SAG-UIENet/Data/network/SAG-UIENet.png)

# Usage

> Before running, update the dataset paths in `yolo_dataloader.py` and the dataset YAML file. Also select the target dataset in `trainer.py` or `tester.py`.

#### Dependencies
```
- Linux or Windows
- Python 3.10
- PyTorch 2.0 or higher, recommended 2.1
- CUDA 11.7 or higher, recommended 12.1
```

### Installation
1. Create a virtual environment named `SAGUIENet`:
```
conda create -n SAGUIENet python=3.10 -y
```
2. Activate the new environment:
```
conda activate SAGUIENet
```
3. Install dependencies:
```
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121

pip install numpy opencv-python pillow matplotlib scipy pyyaml tqdm pandas
pip install munch tensorboard torchmetrics kornia thop tensorflow
```

### Data Sets
We provide data sets used in the paper: [USIS10K](https://drive.google.com/file/d/1LdjLPaieWA4m8vLV6hEeMvt5wHnLg9gV/view?usp=sharing), [USIS16K](https://drive.google.com/file/d/14tbW3Ie8MfVjQy9DJKXnFlJ_g-6Z6xcX/view?usp=drive_link), [UIIS](https://drive.google.com/file/d/1MwGvsr2kJgKBGbU3zoZlXiqSSiP1ysGR/view?usp=sharing), [UIIS10K](https://drive.google.com/file/d/1MYQwWrQW_n9N-q_VPMuQaroIp5gS2f-u/view?usp=sharing)

### Models Weights
All the model weights for SAG-UIENet are available here: [GoogleLink](https://drive.google.com/drive/folders/1nOYL0BdTaZ-2kXq7WsauR5EhfZrl-3h_?usp=sharing)

### Train
```
python ./main.py \
--mode train \
--gpu_ids 0 \
--image_width 320 \
--image_height 320 \
--train_batch_size 16 \
--total_epochs 200 \
--version USIS10K
```

### Test
```
python ./main.py \
--mode test \
--gpu_ids 0 \
--test_bestModel True \
--bestModelPath "./weights/Yolov11 + SAG-UIENet/best_epoch_USIS10K.pth" \
--version USIS10K
```

### Citation
```
@article{dai2026sag,
    title={SAG-UIENet: A Salient-Attention-Guided Image Enhancement Network for Underwater Object Detection},
    author={Dai, Qinghe and Wang, Chengjia and Dong, Junyu and Dong, Xinghui},
    journal={IEEE Transactions on Circuits and Systems for Video Technology},
    year={2026},
    publisher={IEEE}
}
```
