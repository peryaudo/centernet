"""CenterNet target generation (training) and detection decoding (inference)."""
import numpy as np
import torch
import torch.nn.functional as F


def gaussian_radius(det_size, min_overlap=0.7):
    """Radius such that a box shifted by it still has IoU >= min_overlap with the GT (CornerNet)."""
    height, width = det_size

    a1 = 1
    b1 = height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + np.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2

    a2 = 4
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + np.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + np.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def gaussian2d(radius):
    d = 2 * radius + 1
    sigma = d / 6
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h.astype(np.float32)


def draw_gaussian(heatmap, center, radius):
    g = gaussian2d(radius)
    x, y = center
    H, W = heatmap.shape
    left, right = min(x, radius), min(W - x, radius + 1)
    top, bottom = min(y, radius), min(H - y, radius + 1)
    region = heatmap[y - top:y + bottom, x - left:x + right]
    patch = g[radius - top:radius + bottom, radius - left:radius + right]
    np.maximum(region, patch, out=region)


def get_targets(boxes, labels, output_size, num_classes, stride=4):
    """Build dense CenterNet targets.

    Args:
        boxes: float array [N, 4], x1 y1 x2 y2 in input-image pixels.
        labels: int array [N], 0..num_classes-1.
        output_size: (H, W) of the output feature map (input size / stride).
    Returns dict of float32 arrays: heatmap [C,H,W], wh [2,H,W] (output-map units), offset [2,H,W], reg_mask [H,W].
    """
    H, W = output_size
    heatmap = np.zeros((num_classes, H, W), np.float32)
    wh = np.zeros((2, H, W), np.float32)
    offset = np.zeros((2, H, W), np.float32)
    reg_mask = np.zeros((H, W), np.float32)
    for (x1, y1, x2, y2), c in zip(np.asarray(boxes, np.float32).reshape(-1, 4) / stride, labels):
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < W and 0 <= iy < H):
            continue
        radius = max(0, int(gaussian_radius((np.ceil(h), np.ceil(w)))))
        draw_gaussian(heatmap[int(c)], (ix, iy), radius)
        wh[:, iy, ix] = (w, h)
        offset[:, iy, ix] = (cx - ix, cy - iy)
        reg_mask[iy, ix] = 1
    return {"heatmap": heatmap, "wh": wh, "offset": offset, "reg_mask": reg_mask}


@torch.no_grad()
def decode(heatmap, wh, offset, k=100, stride=4):
    """Peaks of the heatmap -> boxes.

    Args: heatmap [B,C,H,W] (after sigmoid), wh [B,2,H,W], offset [B,2,H,W].
    Returns boxes [B,K,4] (x1 y1 x2 y2, input pixels), scores [B,K], classes [B,K].
    """
    B, C, H, W = heatmap.shape
    peaks = heatmap * (F.max_pool2d(heatmap, 3, stride=1, padding=1) == heatmap)
    scores, idx = peaks.view(B, -1).topk(min(k, C * H * W))
    classes = idx // (H * W)
    pix = idx % (H * W)
    ys, xs = (pix // W).float(), (pix % W).float()
    gather = lambda t: t.view(B, 2, -1).gather(2, pix[:, None, :].expand(-1, 2, -1))  # [B,2,K]
    off, size = gather(offset), gather(wh)
    cx, cy = xs + off[:, 0], ys + off[:, 1]
    w, h = size[:, 0], size[:, 1]
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1) * stride
    return boxes, scores, classes
