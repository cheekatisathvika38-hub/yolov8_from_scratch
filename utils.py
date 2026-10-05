import torch

from model import YOLOv8


def load_model(weights_path, nc, device):
    model = YOLOv8(nc=nc).to(device)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    return model