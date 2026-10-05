

import torch
from torchvision.ops import batched_nms, box_iou
from torchmetrics.detection.mean_ap import MeanAveragePrecision


@torch.no_grad()
def postprocess(cls_preds, box_preds, conf_thresh=0.25, iou_thresh=0.5):
   
    scores_all = cls_preds.sigmoid()
    batch_size = cls_preds.shape[0]
    detections = []

    for i in range(batch_size):
        scores, labels = scores_all[i].max(dim=1)   # best class per predicted box
        keep_mask = scores > conf_thresh             # confidence filter

        boxes_i = box_preds[i][keep_mask]
        scores_i = scores[keep_mask]
        labels_i = labels[keep_mask]

        if boxes_i.shape[0] == 0:
            detections.append({"boxes": boxes_i, "scores": scores_i, "labels": labels_i})
            continue

        keep_idx = batched_nms(boxes_i, scores_i, labels_i, iou_thresh)

        detections.append({
            "boxes": boxes_i[keep_idx],
            "scores": scores_i[keep_idx],
            "labels": labels_i[keep_idx],
        })

    return detections


def count_tp_fp_fn(det, gt_boxes, gt_labels, iou_thresh=0.5):
    
    boxes = det["boxes"].detach().cpu()
    scores = det["scores"].detach().cpu()
    labels = det["labels"].detach().cpu()
    gt_boxes = gt_boxes.detach().cpu()
    gt_labels = gt_labels.detach().cpu()

    order = torch.argsort(scores, descending=True)
    boxes, labels = boxes[order], labels[order]

    matched_gt = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)
    tp = 0
    fp = 0

    for i in range(boxes.shape[0]):
        cls = labels[i].item()
        found_match = False

        if gt_boxes.shape[0] > 0:
            same_class = (gt_labels == cls) & (~matched_gt)
            if same_class.any():
                ious = box_iou(boxes[i].unsqueeze(0), gt_boxes[same_class]).squeeze(0)
                best_iou, best_idx = ious.max(0)
                if best_iou >= iou_thresh:
                    found_match = True
                    real_idx = same_class.nonzero(as_tuple=True)[0][best_idx]
                    matched_gt[real_idx] = True

        if found_match:
            tp += 1
        else:
            fp += 1

    fn = gt_boxes.shape[0] - matched_gt.sum().item()
    return tp, fp, fn


@torch.no_grad()
def validate(model, loader, decoder, criterion, device,
             conf_thresh=0.25, nms_iou_thresh=0.5, pr_iou_thresh=0.5):
    
    model.eval()

    running_total, running_ciou, running_cls, running_dfl = 0.0, 0.0, 0.0, 0.0
    total_tp, total_fp, total_fn = 0, 0, 0

    # torchmetrics handles the mAP@0.5 and mAP@0.5:0.95 calculation for us
    map_metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

    for images, labels, boxes in loader:
        images = images.to(device)
        labels = [t.to(device) for t in labels]
        boxes = [t.to(device) for t in boxes]

        # ---- forward pass ----
        predictions = model(images)
        cls_preds, reg_preds, box_preds, anchor_points = decoder(predictions)

        # ---- loss (same formula as training, but no backward pass) ----
        total_loss, ciou_loss, cls_loss, dfl_loss = criterion(
            cls_preds, reg_preds, box_preds, anchor_points, boxes, labels
        )
        running_total += total_loss.item()
        running_ciou += ciou_loss.item()
        running_cls += cls_loss.item()
        running_dfl += dfl_loss.item()

        # ---- turn raw predictions into real detections ----
        detections = postprocess(cls_preds, box_preds, conf_thresh, nms_iou_thresh)

        # ---- update precision/recall counters, image by image ----
        for i in range(len(detections)):
            tp, fp, fn = count_tp_fp_fn(detections[i], boxes[i], labels[i], pr_iou_thresh)
            total_tp += tp
            total_fp += fp
            total_fn += fn

        # ---- update torchmetrics mAP metric ----
        # torchmetrics expects predictions and targets as lists of dicts, on CPU
        preds_for_metric = [
            {"boxes": d["boxes"].cpu(), "scores": d["scores"].cpu(), "labels": d["labels"].cpu()}
            for d in detections
        ]
        targets_for_metric = [
            {"boxes": boxes[i].cpu(), "labels": labels[i].cpu()}
            for i in range(len(boxes))
        ]
        map_metric.update(preds_for_metric, targets_for_metric)

    # ---- average the losses over all batches ----
    n_batches = len(loader)
    total_loss_avg = running_total / n_batches
    ciou_loss_avg = running_ciou / n_batches
    cls_loss_avg = running_cls / n_batches
    dfl_loss_avg = running_dfl / n_batches

    # ---- final precision / recall ----
    precision = total_tp / (total_tp + total_fp + 1e-9)
    recall = total_tp / (total_tp + total_fn + 1e-9)

    # ---- final mAP values from torchmetrics ----
    map_results = map_metric.compute()
    map50 = map_results["map_50"].item()
    map50_95 = map_results["map"].item()

    return (
        total_loss_avg, ciou_loss_avg, cls_loss_avg, dfl_loss_avg,
        precision, recall, map50, map50_95,
    )
