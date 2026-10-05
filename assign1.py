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
    def __init__(self, topk=10, alpha=1.0, beta=6.0):
        super().__init__()
        self.topk = topk
        self.alpha = alpha
        self.beta = beta

    @torch.no_grad()
    def select_candidates_in_gts(self, anchor_points, gt_boxes):
        x = anchor_points[:, 0]
        y = anchor_points[:, 1]

        x1 = gt_boxes[:, 0].unsqueeze(1)
        y1 = gt_boxes[:, 1].unsqueeze(1)
        x2 = gt_boxes[:, 2].unsqueeze(1)
        y2 = gt_boxes[:, 3].unsqueeze(1)

        inside_mask = (
        (x >= x1) &
        (x <= x2) &
        (y >= y1) &
        (y <= y2)
        )
        return inside_mask

    @torch.no_grad()
    def get_box_metrics(
        self,
        pred_scores,
        pred_boxes,
        gt_labels,
        gt_boxes,
        mask_in_gts,
    ):
        overlaps = bbox_iou(
        gt_boxes,
        pred_boxes
        )                       
        overlaps *= mask_in_gts.float()
        cls_scores = pred_scores[:, gt_labels].T     
        cls_scores *= mask_in_gts.float()
        align_metric = (
        cls_scores.pow(self.alpha)
        *
        overlaps.pow(self.beta)
        )
        return align_metric, overlaps

    @torch.no_grad()
    def select_topk_candidates(self, align_metric):
        M, N = align_metric.shape
        topk_metrics, topk_idx = torch.topk(
        align_metric,
        k=min(self.topk, align_metric.shape[1]),
        dim=1,
        largest=True)
        valid_mask = topk_metrics > 0
        mask_topk = torch.zeros_like(
        align_metric,
        dtype=torch.bool
        )
        rows = torch.arange(
        align_metric.shape[0],
        device=align_metric.device
        ).unsqueeze(1)
        mask_topk[
        rows.expand_as(topk_idx),
        topk_idx
        ] = valid_mask
        return mask_topk
    
    @torch.no_grad()
    def select_highest_overlaps(self, mask_pos, overlaps):
        fg_mask = mask_pos.sum(dim=0)      # (N,)
        if fg_mask.max() > 1:
            max_iou_idx = overlaps.argmax(dim=0)      # (N,)
            new_mask = torch.zeros_like(mask_pos)
            new_mask[max_iou_idx, torch.arange(mask_pos.shape[1])] = True
            conflict = fg_mask > 1
            mask_pos[:, conflict] = new_mask[:, conflict]

        fg_mask = mask_pos.sum(dim=0).bool()
        target_gt_idx = mask_pos.float().argmax(dim=0)
        return target_gt_idx, fg_mask, mask_pos
    
    @torch.no_grad()
    def get_targets(
        self,
        gt_labels,
        gt_boxes,
        target_gt_idx,
        fg_mask,
        pred_scores,
        norm_align_metric,
        ):
        device = pred_scores.device
        N, C = pred_scores.shape
        target_boxes = torch.zeros(
        (N, 4),
        dtype=gt_boxes.dtype,
        device=device
        )
        target_scores = torch.zeros(
        (N, C),
        dtype=pred_scores.dtype,
        device=device
        )
        fg_idx = fg_mask.nonzero(as_tuple=False).squeeze(1)

        if fg_idx.numel() == 0:
            return target_boxes, target_scores
        assigned_gt = target_gt_idx[fg_idx]
        target_boxes[fg_idx] = gt_boxes[assigned_gt]
        target_scores[
        fg_idx,
        gt_labels[assigned_gt]
        ] = norm_align_metric[
        assigned_gt,
        fg_idx
        ]
        return target_boxes, target_scores

    @torch.no_grad()
    def forward(
      self,
      pred_scores,
      pred_boxes,
      anchor_points,
      gt_boxes,
      gt_labels,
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

          mask_in_gts = self.select_candidates_in_gts(
              anchor_points,
            boxes
          )

          align_metric, overlaps = self.get_box_metrics(
            pred_scores[b],
            pred_boxes[b],
            labels,
            boxes,
            mask_in_gts
          )

          mask_topk = self.select_topk_candidates(
            align_metric
          )
          mask_pos = mask_in_gts & mask_topk

          target_gt_idx, fg, mask_pos = \
              self.select_highest_overlaps(
                mask_pos,
                overlaps
            )

          align_metric = align_metric * mask_pos.float()

          pos_align = align_metric.max(
            dim=1,
            keepdim=True
          )[0]

          pos_iou = (
            overlaps * mask_pos.float()
        ).max(
            dim=1,
            keepdim=True
        )[0]

          norm_align_metric = (
            align_metric *
            pos_iou /
            (pos_align + 1e-9)
        )

          tb, ts = self.get_targets(
            labels,
            boxes,
            target_gt_idx,
            fg,
            pred_scores[b],
            norm_align_metric
        )

          target_boxes[b] = tb
          target_scores[b] = ts
          fg_mask[b] = fg

      return target_boxes, target_scores, fg_mask