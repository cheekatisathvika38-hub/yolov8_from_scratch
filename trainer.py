

import torch
from tqdm import tqdm

from validator import validate

def train_one_epoch(model, loader, decoder, criterion, optimizer, device):
    
    model.train()
    running_total, running_ciou, running_cls, running_dfl = 0.0, 0.0, 0.0, 0.0
    
    progress_bar = tqdm(loader, desc="Training", leave=False)

    for images, labels, boxes in progress_bar:
        images = images.to(device)
        labels = [t.to(device) for t in labels]
        boxes = [t.to(device) for t in boxes]

        optimizer.zero_grad()

        predictions = model(images)
        cls_preds, reg_preds, box_preds, anchor_points = decoder(predictions)

        total_loss, ciou_loss, cls_loss, dfl_loss = criterion(
            cls_preds, reg_preds, box_preds, anchor_points, boxes, labels
        )

        total_loss.backward()
        optimizer.step()

        running_total += total_loss.item()
        running_ciou += ciou_loss.item()
        running_cls += cls_loss.item()
        running_dfl += dfl_loss.item()

        progress_bar.set_postfix(loss=total_loss.item())

    n_batches = len(loader)
    return (
        running_total / n_batches,
        running_ciou / n_batches,
        running_cls / n_batches,
        running_dfl / n_batches,
    )


def run_training(model, decoder, criterion, optimizer, train_loader, val_loader,
                  device, epochs=100, conf_thresh=0.25, nms_iou_thresh=0.5, pr_iou_thresh=0.5):
    
    history = {
        "train_total": [], "train_ciou": [], "train_cls": [], "train_dfl": [],
        "val_total": [], "val_ciou": [], "val_cls": [], "val_dfl": [],
        "precision": [], "recall": [], "map50": [], "map50_95": [],
    }

    best_map50 = 0.0

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        train_total, train_ciou, train_cls, train_dfl = train_one_epoch(
            model, train_loader, decoder, criterion, optimizer, device
        )

        (val_total, val_ciou, val_cls, val_dfl,
         precision, recall, map50, map50_95) = validate(
            model, val_loader, decoder, criterion, device,
            conf_thresh=conf_thresh, nms_iou_thresh=nms_iou_thresh, pr_iou_thresh=pr_iou_thresh,
        )

        history["train_total"].append(train_total)
        history["train_ciou"].append(train_ciou)
        history["train_cls"].append(train_cls)
        history["train_dfl"].append(train_dfl)
        history["val_total"].append(val_total)
        history["val_ciou"].append(val_ciou)
        history["val_cls"].append(val_cls)
        history["val_dfl"].append(val_dfl)
        history["precision"].append(precision)
        history["recall"].append(recall)
        history["map50"].append(map50)
        history["map50_95"].append(map50_95)

        torch.save(model.state_dict(), "last_model.pth")

        if map50 > best_map50:
            best_map50 = map50
            torch.save(model.state_dict(), "best_model.pth")
            print(f"New best model saved! (mAP@0.5 = {map50:.4f})")

        print(f"Train -> Total: {train_total:.4f} | CIoU: {train_ciou:.4f} | "
              f"CLS: {train_cls:.4f} | DFL: {train_dfl:.4f}")
        print(f"Val   -> Total: {val_total:.4f} | CIoU: {val_ciou:.4f} | "
              f"CLS: {val_cls:.4f} | DFL: {val_dfl:.4f}")
        print(f"Metrics -> Precision: {precision:.4f} | Recall: {recall:.4f} | "
              f"mAP@0.5: {map50:.4f} | mAP@0.5:0.95: {map50_95:.4f}")

    return history
