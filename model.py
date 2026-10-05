# DEPENDENCIES & IMPORTS

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import math
from copy import copy


# Convolution module
class Convmodule(nn.Module):
    """Standard Convolution block: Convolution + Batch Normalization + SiLU"""
    def __init__(self, c1, c2, kernel_size=1, stride=1, padding=None):
        super().__init__()

        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(c1, c2, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
    

# BottleNeckModule
class BottleNeckmodule(nn.Module):
    def __init__(self, c1, c2, shortcut=True):
        super().__init__()
        self.cv1 = Convmodule(c1, c2, kernel_size=3, stride=1, padding=1)
        self.cv2 = Convmodule(c2, c2, kernel_size=3, stride=1, padding=1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        if self.add:
            return x + self.cv2(self.cv1(x))
        else:
            return self.cv2(self.cv1(x))



# C2f module
class C2fmodule(nn.Module):
  def __init__(self,c1,c2,n=3,shortcut=True):
    super().__init__()
    self.c_hidden = c2//2
    self.cv1=Convmodule(c1,2*self.c_hidden,kernel_size=1,stride=1,padding=0)

    self.bottlenecks = nn.ModuleList([
            BottleNeckmodule(self.c_hidden, self.c_hidden, shortcut=shortcut)
            for _ in range(n)
        ])
    self.cv2=Convmodule((2+n)*self.c_hidden,c2,kernel_size=1,stride=1,padding=0)
  def forward(self,x):
    x=self.cv1(x)
    x1,x2=x.chunk(2,dim=1)
    outputs=[x1,x2]
    for bottleneck in self.bottlenecks:
      x2=bottleneck(x2)
      outputs.append(x2)
    x2=torch.cat(outputs,dim=1)
    return self.cv2(x2)
  
  # sppf module
class Sppfmodule(nn.Module):
  def __init__ (self,c1,c2,k=5):
    super(). __init__()
    self.c_hidden=c1//2
    self.cv1=Convmodule(c1,self.c_hidden,kernel_size=1,stride=1,padding=0)
    self.maxpool=nn.MaxPool2d(kernel_size=k,stride=1,padding=k//2)
    self.cv2=Convmodule(self.c_hidden*4,c2,kernel_size=1,stride=1,padding=0)
  def forward(self,x):
    x=self.cv1(x)
    pool1=self.maxpool(x)
    pool2=self.maxpool(pool1)
    pool3=self.maxpool(pool2)
    out=torch.cat([x,pool1,pool2,pool3],dim=1)
    return self.cv2(out)
  
  #upsample module
class Upsample(nn.Module):
  def __init__(self,scale_factor=2,mode='nearest'):
    super(). __init__()
    self.upsample=nn.Upsample(scale_factor=scale_factor,mode=mode)
  def forward(self,x):
    return self.upsample(x)
  
  # downsample module
class Downsample(nn.Module):
  def __init__(self,c1,c2,kernel_size=3,stride=2,padding=1):
    super(). __init__()
    self.downsample=Convmodule(c1,c2,kernel_size=3,stride=2,padding=1)
  def forward(self,x):
    return self.downsample(x)
  

  #Backbone module
class Backbone(nn.Module):
  def __init__(self):
    super(). __init__()
    self.layer1=Convmodule(c1=3,c2=16,kernel_size=3,stride=2,padding=1)
    self.layer2=Convmodule(c1=16,c2=32,kernel_size=3,stride=2,padding=1)
    self.layer3=C2fmodule(c1=32,c2=32,n=1,shortcut=True)
    self.layer4=Convmodule(c1=32,c2=64,kernel_size=3,stride=2,padding=1)
    self.layer5=C2fmodule(c1=64,c2=64,n=2,shortcut=True)
    self.layer6=Convmodule(c1=64,c2=128,kernel_size=3,stride=2,padding=1)
    self.layer7=C2fmodule(c1=128,c2=128,n=2,shortcut=True)
    self.layer8=Convmodule(c1=128,c2=256,kernel_size=3,stride=2,padding=1)
    self.layer9=C2fmodule(c1=256,c2=256,n=1,shortcut=True)
    self.layer10=Sppfmodule(c1=256,c2=256,k=5)

  def forward(self,x):
    x1=self.layer1(x)
    x2=self.layer2(x1)
    x3=self.layer3(x2)
    x4=self.layer4(x3)
    x5=self.layer5(x4)
    x6=self.layer6(x5)
    x7=self.layer7(x6)
    x8=self.layer8(x7)
    x9=self.layer9(x8)
    x10=self.layer10(x9)
    return x3,x5,x7,x10
  

  # TopDownNeckModule
class FPNNeck(nn.Module):
  def __init__(self):
    super(). __init__()
    self.upsample=Upsample(scale_factor=2,mode='nearest')
    self.c2f1=C2fmodule(c1=384,c2=128,n=1,shortcut=False)
    self.c2f2=C2fmodule(c1=192,c2=64,n=1,shortcut=False)
    self.c2f3=C2fmodule(c1=96,c2=32,n=1,shortcut=False)
  def forward(self,x3,x5,x7,x10):
    p5=x10
    p4=self.upsample(x10)
    p4=torch.cat([p4,x7],dim=1)
    p4=self.c2f1(p4)
    p3=self.upsample(p4)
    p3=torch.cat([p3,x5],dim=1)
    p3=self.c2f2(p3)
    p2=self.upsample(p3)
    p2=torch.cat([p2,x3],dim=1)
    p2=self.c2f3(p2)
    return p2,p3,p4,p5


# BottomUpNeckModule
class PANNeck(nn.Module):
  def __init__(self):
    super(). __init__()
    self.down1=Downsample(c1=32,c2=32,kernel_size=3,stride=2,padding=1)
    self.down2=Downsample(c1=64,c2=64,kernel_size=3,stride=2,padding=1)
    self.down3=Downsample(c1=128,c2=128,kernel_size=3,stride=2,padding=1)
    self.c2f1=C2fmodule(c1=96,c2=64,n=1,shortcut=False)
    self.c2f2=C2fmodule(c1=192,c2=128,n=1,shortcut=False)
    self.c2f3=C2fmodule(c1=384,c2=256,n=1,shortcut=False)
  def forward(self,p2,p3,p4,p5):
    x3=self.down1(p2)
    x3=torch.cat([x3,p3],dim=1)
    x3=self.c2f1(x3)
    x4=self.down2(x3)
    x4=torch.cat([x4,p4],dim=1)
    x4=self.c2f2(x4)
    x5=self.down3(x4)
    x5=torch.cat([x5,p5],dim=1)
    x5=self.c2f3(x5)
    return p2,x3,x4,x5
  

  #Detect module
class Detect_module(nn.Module):
  def __init__ (self,c1,nc=1,reg_max=4):
    super(). __init__()
    self.cv1c=Convmodule(c1=c1,c2=32,kernel_size=3,stride=1,padding=1)
    self.cv2c=Convmodule(c1=32,c2=32,kernel_size=3,stride=1,padding=1)
    self.cv1b=Convmodule(c1=c1,c2=32,kernel_size=3,stride=1,padding=1)
    self.cv2b=Convmodule(c1=32,c2=32,kernel_size=3,stride=1,padding=1)
    self.cv3=nn.Conv2d(in_channels=32,out_channels=nc,kernel_size=1,stride=1,padding=0)
    self.cv4=nn.Conv2d(in_channels=32,out_channels=4*reg_max,kernel_size=1,stride=1,padding=0)
  def forward(self,x):
    x1= self.cv3(self.cv2c(self.cv1c(x)))
    x2=self.cv4(self.cv2b(self.cv1b(x)))
    return x1,x2
  

  # Detect headmodule
class Headmodule(nn.Module):
  def __init__(self,nc=4,reg_max=16):
    super(). __init__()
    self.detect_p2=Detect_module(32,nc=nc,reg_max=reg_max)
    self.detect_p3=Detect_module(64,nc=nc,reg_max=reg_max)
    self.detect_p4=Detect_module(128,nc=nc,reg_max=reg_max)
    self.detect_p5=Detect_module(256,nc=nc,reg_max=reg_max)
  def forward(self,x_list):
    p2,p3,p4,p5=x_list
    cls_p2,box_p2=self.detect_p2(p2)
    cls_p3,box_p3=self.detect_p3(p3)
    cls_p4,box_p4=self.detect_p4(p4)
    cls_p5,box_p5=self.detect_p5(p5)
    return (
        (cls_p2,box_p2),
        (cls_p3,box_p3),
        (cls_p4,box_p4),
        (cls_p5,box_p5),
    )


class YOLOv8(nn.Module):
  def __init__(self,nc,reg_max=16):
    super(). __init__()
    self.backbone=Backbone()
    self.fpn=FPNNeck()
    self.pan=PANNeck()
    self.head=Headmodule(nc=nc,reg_max=reg_max)
  def forward(self,x):
    x3,x5,x7,x10=self.backbone(x)
    p2,p3,p4,p5=self.fpn(x3,x5,x7,x10)
    p2,p3,p4,p5=self.pan(p2,p3,p4,p5)
    return self.head([p2,p3,p4,p5])
  