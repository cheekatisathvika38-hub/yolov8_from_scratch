import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
import os
import cv2
import torch
import numpy as np
from PIL import Image
import math
import yaml
from torch.utils.data import Dataset
from assign2 import TaskAlignedAssigner  
#u can also use assign1 TA it is similar to ultralytics assigner

class DFLoss(nn.Module):
    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max

    def forward(self, pred_dist, target_dist):
        target_dist = target_dist.clamp(
            0,
            self.reg_max - 1 - 0.01
        )
        left = target_dist.long()
        right = left + 1
        weight_left = right.float() - target_dist
        weight_right = 1.0 - weight_left
        pred_dist = pred_dist.reshape(-1, self.reg_max)
        left = left.reshape(-1)
        right = right.reshape(-1)
        loss_left = F.cross_entropy(
            pred_dist,
            left,
            reduction="none"
        )
        loss_right = F.cross_entropy(
            pred_dist,
            right,
            reduction="none"
        )
        loss_left = loss_left.view(-1, 4)
        loss_right = loss_right.view(-1, 4)
        loss = (
            loss_left * weight_left +
            loss_right * weight_right
        )
        return loss.mean(dim=-1, keepdim=True)

class ClassificationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
    def forward(
        self,
        pred_scores,
        target_scores,
        target_scores_sum
    ):
        loss = self.bce(pred_scores, target_scores)
        loss = loss.sum() / max(1e-7,target_scores_sum)
        return loss
    
def bbox_ciou(box1, box2, eps=1e-7):
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.unbind(-1)

    inter_x1 = torch.maximum(b1_x1, b2_x1)
    inter_y1 = torch.maximum(b1_y1, b2_y1)
    inter_x2 = torch.minimum(b1_x2, b2_x2)
    inter_y2 = torch.minimum(b1_y2, b2_y2)
    inter = (
        (inter_x2-inter_x1).clamp(0)
        *
        (inter_y2-inter_y1).clamp(0)
    )
    area1=(b1_x2-b1_x1)*(b1_y2-b1_y1)
    area2=(b2_x2-b2_x1)*(b2_y2-b2_y1)
    union=area1+area2-inter+eps
    iou=inter/union
    cw=torch.maximum(b1_x2,b2_x2)-torch.minimum(b1_x1,b2_x1)
    ch=torch.maximum(b1_y2,b2_y2) -torch.minimum(b1_y1,b2_y1)
    c2=cw.pow(2)+ch.pow(2)+eps
    rho2=(
        ((b1_x1+b1_x2-b2_x1-b2_x2) ** 2)
        +
        ((b1_y1+b1_y2-b2_y1-b2_y2) ** 2)
    ) / 4
    w1=b1_x2-b1_x1
    h1=b1_y2-b1_y1
    w2=b2_x2-b2_x1
    h2=b2_y2-b2_y1
    v = (
        4
        /
        math.pi**2
    ) * (
        torch.atan(w2/(h2 + eps))
        -
        torch.atan(w1/(h1 + eps))
    ).pow(2)

    with torch.no_grad():
        alpha=v/(1 - iou + v + eps)

    ciou=iou-(rho2/c2 + alpha*v)
    return ciou

def bbox2dist(anchor_points, bbox, reg_max):
    anchor_points=anchor_points.unsqueeze(0)  # (1,N,2)
    lt=anchor_points-bbox[..., :2]
    rb=bbox[..., 2:]-anchor_points
    dist=torch.cat((lt,rb),dim=-1)
    return dist.clamp(0, reg_max-0.01)

class BboxLoss(nn.Module):
    def __init__(self, reg_max=16):
        super().__init__()
        self.dfl_loss=DFLoss(reg_max)
        self.reg_max=reg_max
    def forward(
        self,
        pred_dist,          # (B,N,4,reg_max)
        pred_boxes,         # (B,N,4)
        anchor_points,      # (N,2)
        target_boxes,       # (B,N,4)
        target_scores,      # (B,N,C)
        target_scores_sum,  # scalar
        fg_mask             # (B,N)
    ):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        pred_boxes_pos=pred_boxes[fg_mask]
        target_boxes_pos=target_boxes[fg_mask]
        ciou=bbox_ciou(
            pred_boxes_pos,
            target_boxes_pos
        )
        loss_ciou=(
            (1.0-ciou)
            *weight.squeeze(-1)
        ).sum()/target_scores_sum

        target_ltrb=bbox2dist(
            anchor_points,
            target_boxes,
            self.reg_max
        )
        pred_dist=pred_dist[fg_mask]
        target_ltrb=target_ltrb[fg_mask]
        loss_dfl=self.dfl_loss(
            pred_dist,
            target_ltrb
        )
        loss_dfl=(
            loss_dfl*weight
        ).sum()/target_scores_sum
        return loss_ciou, loss_dfl
    
    
class YOLOLoss(nn.Module):
    def __init__(self, nc=4, reg_max=16):
        super().__init__()
        self.assigner = TaskAlignedAssigner(
            topk=10,
            alpha=1.0,
            beta=6.0,
        )
        self.cls_loss = ClassificationLoss()
        self.box_loss = BboxLoss(reg_max)
        self.reg_max = reg_max

    def forward(
        self,
        cls_preds,
        reg_preds,
        box_preds,
        anchor_points,
        gt_boxes,
        gt_labels,
    ):
        target_boxes, target_scores, fg_mask = self.assigner(
            cls_preds.detach().sigmoid(),
            box_preds.detach(),
            anchor_points,
            gt_boxes,
            gt_labels,
        )
        target_scores_sum=target_scores.sum().clamp(min=1)
        loss_cls = self.cls_loss(
            cls_preds,
            target_scores,
            target_scores_sum,
        )
        B, N, _ = reg_preds.shape
        pred_dist = reg_preds.view(
            B,
            N,
            4,
            self.reg_max,
        )
        loss_ciou, loss_dfl=self.box_loss(
            pred_dist,
            box_preds,
            anchor_points,
            target_boxes,
            target_scores,
            target_scores_sum,
            fg_mask,
        )
        total_loss = (7.5*loss_ciou+0.5*loss_cls+1.5*loss_dfl)
        return (
            total_loss,
            loss_ciou,
            loss_cls,
            loss_dfl,
        )