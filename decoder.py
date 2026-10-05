import torch
import torch.nn as nn

class DFL(nn.Module):
  def __init__(self,reg_max=16):
    super(). __init__()
    self.reg_max=reg_max
    self.register_buffer(
        "proj",
        torch.arange(reg_max,dtype=torch.float)
    )
  def forward(self,x):
    B,_,H,W=x.shape
    x=x.view(B,4,self.reg_max,H,W)
    x=torch.softmax(x,dim=2)
    x=(x*self.proj.view(1,1,self.reg_max,1,1)).sum(dim=2)
    return x
  
class GridGenerator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,H,W,device):
        x = torch.arange(W,device=device,dtype=torch.float32)+0.5
        y = torch.arange(H,device=device,dtype=torch.float32)+0.5
        yy, xx = torch.meshgrid(y, x, indexing="ij")

        # Flatten
        xx = xx.reshape(-1)
        yy = yy.reshape(-1)
        anchor_points = torch.stack((xx, yy), dim=1)
        return anchor_points
    
class BBoxDecoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, distances, anchor_points):
        B, _, H, W = distances.shape
        # (B,4,H,W) -> (B,H,W,4)
        distances = distances.permute(0, 2, 3, 1)
        # (B,H,W,4) -> (B,H*W,4)
        distances = distances.reshape(B, H * W, 4)
        # Split distances
        left   = distances[..., 0]
        top    = distances[..., 1]
        right  = distances[..., 2]
        bottom = distances[..., 3]
        # Anchor coordinates
        x = anchor_points[:, 0].unsqueeze(0)   # (1, H*W)
        y = anchor_points[:, 1].unsqueeze(0)
        # Decode boxes
        x1 = x-left
        y1 = y-top
        x2 = x+right
        y2 = y+bottom
        boxes = torch.stack((x1, y1, x2, y2), dim=-1)
        return boxes
    
class PredictionDecoder(nn.Module):
    def __init__(self, reg_max=16):
        super().__init__()
        self.dfl = DFL(reg_max)
        self.grid_generator = GridGenerator()
        self.box_decoder = BBoxDecoder()
    def forward(self, predictions):
        all_cls = []
        all_boxes = []
        all_reg = []
        all_anchor_points = []
        strides = [4, 8, 16, 32]
        for (cls_pred, reg_pred), stride in zip(predictions,strides):
            B, nc, H, W = cls_pred.shape
            distances = self.dfl(reg_pred)
            anchors = self.grid_generator(H, W, cls_pred.device)
            anchors=anchors*stride
            distances=distances*stride
            boxes = self.box_decoder(distances, anchors)
            cls = cls_pred.permute(0, 2, 3, 1)
            cls = cls.reshape(B, H * W, nc)
            reg = reg_pred.permute(0,2,3,1).reshape(B,H*W,64)
            all_anchor_points.append(anchors)
            all_cls.append(cls)
            all_reg.append(reg)
            all_boxes.append(boxes)
        anchor_points = torch.cat(all_anchor_points,dim=0)
        cls_preds = torch.cat(all_cls, dim=1)
        reg_preds = torch.cat(all_reg, dim=1)
        box_preds = torch.cat(all_boxes, dim=1)
        return cls_preds,reg_preds,box_preds,anchor_points