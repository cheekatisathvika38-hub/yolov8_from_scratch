## accessing images and labels
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
import os
import yaml
import cv2
import torch
import numpy as np
from PIL import Image
import math
from torch.utils.data import Dataset


class breadboarddataset(Dataset):
  def __init__(self,yaml_path,train=True,transform=None):
    self.transform=transform
    with open(yaml_path,"r") as f:
     data=yaml.safe_load(f)
     split_file=data["train"] if train else data["val"]
     split_path=os.path.join(data["path"],split_file)

    with open(split_path,"r") as f:
      self.image_paths=[line.strip() for line in f]

  def __len__(self):
    return len(self.image_paths)

  def __getitem__(self, idx):
      image_path = self.image_paths[idx]

      image = Image.open(image_path).convert("RGB")
      img_w, img_h = image.size

      label_path = image_path.replace("images", "labels")
      label_path = os.path.splitext(label_path)[0] + ".txt"

      boxes = []
      labels = []

      if os.path.exists(label_path):
          with open(label_path, "r") as f:
              for line in f:
                  cls, x, y, w, h = map(float, line.strip().split())

                  x1 = (x - w / 2) * img_w
                  y1 = (y - h / 2) * img_h
                  x2 = (x + w / 2) * img_w
                  y2 = (y + h / 2) * img_h

                  boxes.append([x1, y1, x2, y2])
                  labels.append(int(cls))

      if self.transform:
          image = self.transform(image)

      if len(boxes):
          boxes = torch.tensor(boxes, dtype=torch.float32)

          target_w = 640
          target_h = 640

          scale_x = target_w / img_w
          scale_y = target_h / img_h

          boxes[:, [0, 2]] *= scale_x
          boxes[:, [1, 3]] *= scale_y

          labels = torch.tensor(labels, dtype=torch.long)

      else:
          boxes = torch.zeros((0, 4), dtype=torch.float32)
          labels = torch.zeros((0,), dtype=torch.long)

      return image, labels, boxes
  
  
  def collate_fn(batch):
    images=[]
    labels=[]
    boxes=[]
    for image,label,box in batch:
        images.append(image)
        labels.append(label)
        boxes.append(box)
    images=torch.stack(images,dim=0)
    return images,labels,boxes
  
  

