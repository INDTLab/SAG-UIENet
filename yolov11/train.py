import os
import random
import numpy as np
import torch
os.environ['WANDB_DISABLED'] = 'true'
from yolov11.my_ultralytics import YOLO

model = YOLO("yolo11.yaml")

print(model)

model.train(data="USIS10K.yaml",device=[5], imgsz=[320, 240], batch=64, epochs=50)  # train the model

