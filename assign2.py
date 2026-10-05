import torch 
import torch.nn as nn

def bbox_iou(box1, box2):
    lt=torch.max(box1[:, None, :2],box2[:, :2])
    rb=torch.min(box1[:, None, 2:],box2[:, 2:])
    wh=(rb-lt).clamp(min=0)
    inter=wh[..., 0]*wh[..., 1]
    area1=(
        (box1[:, 2]-box1[:, 0])*
        (box1[:, 3]-box1[:, 1])
    )
    area2=(
        (box2[:, 2]-box2[:, 0])*
        (box2[:, 3]-box2[:, 1])
    )
    union=area1[:, None]+area2-inter
    return inter/(union+1e-7)


class TaskAlignedAssigner(nn.Module):
    def __init__(self,
                 topk=10,
                 alpha=1.0,
                 beta=6.0):
        super().__init__()

        self.topk = topk
        self.alpha = alpha
        self.beta = beta

    @torch.no_grad()
    def forward(
        self,
        pred_scores,
        pred_boxes,
        anchor_points,
        gt_boxes,
        gt_labels
    ):
        B, N, C = pred_scores.shape
        target_boxes = torch.zeros_like(pred_boxes)
        target_scores = torch.zeros_like(pred_scores)
        fg_mask = torch.zeros(
            (B, N),
            dtype=torch.bool,
            device=pred_boxes.device
        )
        for b in range(B):
            boxes = gt_boxes[b]
            labels = gt_labels[b]
            if boxes.numel() == 0:
                continue
            ious = bbox_iou(
                boxes,
                pred_boxes[b]
            )
            cls_score = pred_scores[b][:, labels]
            metric = (
                cls_score.pow(self.alpha)
                *
                ious.pow(self.beta)
            )
            topk_idx = metric.topk(
                self.topk,
                dim=1
            ).indices
            for gt_idx in range(boxes.shape[0]):
                idx = topk_idx[gt_idx]
                fg_mask[b, idx] = True
                target_boxes[b, idx] = boxes[gt_idx]
                target_scores[
                    b,
                    idx,
                    labels[gt_idx]
                ] = 1.0
        return target_boxes, target_scores, fg_mask
