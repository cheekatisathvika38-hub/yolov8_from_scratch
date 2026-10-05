import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import cv2


from decoder import PredictionDecoder


def predict_image(
    model,
    image_path,
    class_names,
    device,
    conf_threshold=0.25,
    iou_threshold=0.5,
):

    decoder = PredictionDecoder(reg_max=16).to(device)

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    original = image.copy()
    h0, w0 = image.shape[:2]
    image = cv2.resize(image, (640, 640))
    image = image.astype(np.float32) / 255.0
    image = torch.from_numpy(image)
    image = image.permute(2, 0, 1)
    image = image.unsqueeze(0)
    image = image.to(device)

    with torch.no_grad():
        predictions = model(image)
        cls_preds, reg_preds, box_preds, anchor_points = decoder(predictions)
        scores = cls_preds.sigmoid()
    scores_max, labels = scores.max(dim=2)
    mask = scores_max[0] > conf_threshold
    boxes = box_preds[0][mask]
    scores = scores_max[0][mask]
    labels = labels[0][mask]

    if len(boxes) == 0:
        print("No detections.")
        return original

    keep = nms(boxes, scores, iou_threshold)
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    boxes[:, [0, 2]] *= w0 / 640
    boxes[:, [1, 3]] *= h0 / 640

    image = original.copy()

    for box, score, label in zip(boxes, scores, labels):
        x1, y1, x2, y2 = box.int().cpu().numpy()
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )
        text = f"{class_names[int(label)]}: {score:.2f}"

        cv2.putText(
            image,
            text,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )

    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    plt.axis("off")
    plt.show()
    return image