import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomDetectionLoss(nn.Module):
    # Experimental loss; class_weights act as BCE positive-term weights.
    def __init__(self, class_weights, lambda_box=5.0, lambda_obj=1.0,
                 lambda_cls=1.0, noobj_weight=0.05):
        super().__init__()
        self.lambda_box, self.lambda_obj, self.lambda_cls = lambda_box, lambda_obj, lambda_cls
        self.noobj_weight = noobj_weight
        self.register_buffer("class_weights", class_weights.detach().clone())
    def forward(self, predictions, targets):
        box_sum = predictions[0].new_tensor(0.)
        obj_sum = predictions[0].new_tensor(0.)
        cls_sum = predictions[0].new_tensor(0.)
        for raw, target in zip(predictions, targets):
            b, _, h, w = raw.shape
            p = raw.view(b, 3, 11, h, w).permute(0, 1, 3, 4, 2).contiguous()
            pos, neg = target[..., 4] == 1, target[..., 4] != 1
            if pos.any():
                true = target[..., :4][pos]
                box_sum += F.smooth_l1_loss(p[..., :2][pos].sigmoid(), true[:, :2])
                box_sum += F.smooth_l1_loss(p[..., 2:4][pos], true[:, 2:4])
                cls_sum += F.binary_cross_entropy_with_logits(
                    p[..., 5:][pos], target[..., 5:][pos], pos_weight=self.class_weights)
            obj_pos = F.binary_cross_entropy_with_logits(p[..., 4][pos], target[..., 4][pos]) if pos.any() else p.new_tensor(0.)
            obj_neg = F.binary_cross_entropy_with_logits(p[..., 4][neg], target[..., 4][neg]) if neg.any() else p.new_tensor(0.)
            obj_sum += obj_pos + self.noobj_weight * obj_neg
        n = len(predictions)
        box, obj, cls = box_sum / n, obj_sum / n, cls_sum / n
        total = self.lambda_box * box + self.lambda_obj * obj + self.lambda_cls * cls
        return {"total_loss": total, "box_loss": box, "objectness_loss": obj, "classification_loss": cls}
