import torch

def assign_targets(targets, anchors, batch_size, device, input_size=416, num_classes=6):
    # Prototype: one best anchor per object; collisions retain the higher-IoU object.
    sizes, strides = [52, 26, 13], [8, 16, 32]
    maps = [torch.zeros(batch_size, 3, s, s, 5 + num_classes, device=device) for s in sizes]
    best = [torch.full((batch_size, 3, s, s), -1.0, device=device) for s in sizes]
    flat_anchors = anchors.reshape(-1, 2).to(device)
    for row in targets:
        bi, cls = int(row[0].item()), int(row[1].item())
        if not 0 <= cls < num_classes: continue
        cx, cy, bw, bh = (row[2:].to(device) * input_size).tolist()
        if bw <= 0 or bh <= 0: continue
        gt = torch.tensor([bw, bh], device=device)
        inter = torch.minimum(gt[0], flat_anchors[:, 0]) * torch.minimum(gt[1], flat_anchors[:, 1])
        union = bw * bh + flat_anchors[:, 0] * flat_anchors[:, 1] - inter
        ious = inter / (union + 1e-9)
        flat_idx = int(ious.argmax().item())
        scale_idx, anchor_idx = divmod(flat_idx, 3)
        size, stride = sizes[scale_idx], strides[scale_idx]
        gx, gy = cx / stride, cy / stride
        gi, gj = min(int(gx), size - 1), min(int(gy), size - 1)
        score = float(ious[flat_idx].item())
        if score <= best[scale_idx][bi, anchor_idx, gj, gi].item(): continue
        best[scale_idx][bi, anchor_idx, gj, gi] = score
        aw, ah = anchors[scale_idx, anchor_idx].to(device).tolist()
        values = [gx - gi, gy - gj, torch.log(torch.tensor(bw / aw)).item(),
                  torch.log(torch.tensor(bh / ah)).item(), 1.0]
        values += [1.0 if c == cls else 0.0 for c in range(num_classes)]
        maps[scale_idx][bi, anchor_idx, gj, gi] = torch.tensor(values, device=device)
    return maps
