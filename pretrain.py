"""Low-resolution ImageNet-1k pretraining of the ResNet backbone.

    python pretrain.py --config configs/pretrain_resnet18.yaml [key=value ...]

The packed dataset (prep_imagenet.py) is taken from $DATA_DIR if present, else pulled from R2
(`dataset` spec), else built from Hugging Face (and published to R2 when publish_dataset=true).
"""
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import io
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T
from omegaconf import OmegaConf

from backbone import build_resnet
from common import Metrics, StopFlag, load_config, pick_device, r2_enabled, save_and_upload, unwrap
from packed import PackedReader, packed_exists
import prep_imagenet

MEAN = torch.tensor([0.485, 0.456, 0.406]) * 255
STD = torch.tensor([0.229, 0.224, 0.225]) * 255


class PackedImageNet(Dataset):
    def __init__(self, root, split, res, train, limit=None):
        self.r = PackedReader(root, split)
        self.n = min(len(self.r), limit) if limit else len(self.r)
        if train:
            self.tf = T.Compose([T.RandomResizedCrop(res, scale=(0.25, 1.0), antialias=True), T.RandomHorizontalFlip()])
        else:
            self.tf = T.Compose([T.Resize(round(res / 0.875), antialias=True), T.CenterCrop(res)])
        self.to_tensor = T.PILToTensor()

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        im = Image.open(io.BytesIO(self.r.blob(i))).convert("RGB")
        return self.to_tensor(self.tf(im)), self.r.meta[i]


def get_dataset_dir(cfg):
    root = Path(os.environ.get("DATA_DIR", "data"))
    local = root / prep_imagenet.DATASET_NAME
    if packed_exists(local, "train") and packed_exists(local, "val"):
        return local
    if r2_enabled():
        from tools import r2

        try:
            r2.resolve_dataset(cfg.dataset)
            print(f"pulling {cfg.dataset} from R2", flush=True)
            return r2.pull_dataset(cfg.dataset, root)
        except r2.R2Error as e:
            print(f"{cfg.dataset} not in R2 ({e}); building from Hugging Face", flush=True)
    prep_imagenet.build(local, short_side=cfg.store_short_side, limit_files=cfg.get("prep_limit_files"),
                        limit_rows=cfg.get("prep_limit_rows"))
    if cfg.publish_dataset and r2_enabled():
        print("published", prep_imagenet.publish(local, cfg.store_short_side), flush=True)
    return local


def param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def to_input(x, device, channels_last):
    x = x.to(device, non_blocking=True).float()
    x = (x - MEAN.to(device).view(1, 3, 1, 1)) / STD.to(device).view(1, 3, 1, 1)
    return x.contiguous(memory_format=torch.channels_last) if channels_last else x


@torch.no_grad()
def evaluate(model, loader, device, cfg, amp):
    model.eval()
    n = correct1 = correct5 = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = to_input(x, device, cfg.channels_last), y.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(x)
        out = out.float()
        loss_sum += F.cross_entropy(out, y, reduction="sum").item()
        top5 = out.topk(5, dim=1).indices
        correct1 += (top5[:, 0] == y).sum().item()
        correct5 += (top5 == y[:, None]).any(1).sum().item()
        n += y.numel()
    model.train()
    return {"val_loss": loss_sum / n, "val_top1": correct1 / n, "val_top5": correct5 / n}


def main(argv):
    cfg = load_config(argv)
    print(OmegaConf.to_yaml(cfg), flush=True)
    device = pick_device(cfg)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp = device.type == "cuda"

    data_dir = get_dataset_dir(cfg)
    train_ds = PackedImageNet(data_dir, "train", cfg.res, True, cfg.get("limit_train"))
    val_ds = PackedImageNet(data_dir, "val", cfg.res, False, cfg.get("limit_val"))
    workers = cfg.get("num_workers") or min(os.cpu_count() or 4, 16)
    print(f"train {len(train_ds)} val {len(val_ds)} images, {workers} workers", flush=True)
    kw = dict(num_workers=workers, pin_memory=amp, persistent_workers=workers > 0, prefetch_factor=4 if workers else None)
    train_dl = DataLoader(train_ds, cfg.batch_size, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, cfg.eval_batch_size, shuffle=False, **kw)

    model = build_resnet(cfg.arch, 1000).to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(param_groups(model, cfg.weight_decay), lr=cfg.lr, momentum=0.9, nesterov=True)
    steps_per_epoch = len(train_dl)
    total, warm = cfg.epochs * steps_per_epoch, cfg.warmup_epochs * steps_per_epoch

    def lr_at(step):  # linear warmup, then linear decay to 0
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total - step) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    start_epoch, step, best = 0, 0, 0.0
    if os.environ.get("RESUME_CKPT"):
        ck = torch.load(os.environ["RESUME_CKPT"], map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck.get("best_top1", 0.0)
        print(f"resumed from epoch {ck['epoch']} step {step}", flush=True)

    fwd = torch.compile(model) if cfg.compile else model
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    metrics, stop = Metrics(), StopFlag()
    for epoch in range(start_epoch, cfg.epochs):
        t0, seen = time.time(), 0
        for x, y in train_dl:
            x, y = to_input(x, device, cfg.channels_last), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss = crit(fwd(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            seen += y.numel()
            if step % cfg.log_interval == 0:
                if not math.isfinite(loss.item()):
                    raise SystemExit(f"non-finite loss at step {step}")
                metrics.log(step=step, epoch=epoch, loss=loss.item(), lr=sched.get_last_lr()[0],
                            img_per_s=seen / (time.time() - t0))
            if stop.stop:
                break
        ev = evaluate(fwd, val_dl, device, cfg, amp)
        metrics.log(step=step, epoch=epoch, epoch_time_s=time.time() - t0, **ev)
        state = {"model": unwrap(model).state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                 "epoch": epoch, "step": step, "best_top1": max(best, ev["val_top1"]), "arch": cfg.arch,
                 "cfg": OmegaConf.to_container(cfg), "eval": ev}
        ev_path = Path(os.environ.get("RUN_DIR", "run/local")) / "eval.json"
        ev_path.write_text(__import__("json").dumps({"epoch": epoch, "step": step, **ev}, indent=2))
        save_and_upload(state, step, sample=ev_path)
        if ev["val_top1"] > best:
            best = ev["val_top1"]
            save_and_upload({"model": state["model"], "arch": cfg.arch, "epoch": epoch, "eval": ev}, step, best=True)
        if stop.stop:
            raise SystemExit(143)
    print(f"done: best val top1 {best:.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
