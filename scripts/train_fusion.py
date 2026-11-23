"""Train material classifiers from scratch with vision, touch, or both modalities."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from material_data import load_split
from tactile_features import DATA, OUTPUTS, ROOT, file_hash
from train_visual_cnn import save_tensors
from training_plot import save_training_loss

OUTPUT = OUTPUTS / "fusion"
MODES = ("vision", "touch", "fusion")
INPUT_FIELDS = {"vision": ("vision",), "touch": ("touch",), "fusion": ("vision", "touch")}


def conv_block(inputs, outputs, kernel, stride):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
        nn.GELU(),
    )


class SpatialEncoder(nn.Module):
    """Summarize local feature responses in a 4 by 4 grid, one token per region."""

    def __init__(self, width, dim, grid, pyramid):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, width, 5, 2),
            conv_block(width, width, 3, 2),
            conv_block(width, 2 * width, 3, 1),
            conv_block(2 * width, 2 * width, 3, 2),
            conv_block(2 * width, 2 * width, 3, 1),
        )
        self.grid = grid
        self.pyramid = pyramid
        self.projection = nn.Linear((10 if pyramid else 4) * width, dim)
        self.position = nn.Parameter(torch.empty(1, grid * grid, dim))
        nn.init.trunc_normal_(self.position, std=0.02)

    def pool(self, maps):
        means = F.adaptive_avg_pool2d(maps, self.grid)
        seconds = F.adaptive_avg_pool2d(maps.square(), self.grid)
        deviation = (seconds - means.square()).clamp_min(1e-5).sqrt()
        return torch.cat((means, deviation), 1)

    def forward(self, images):
        maps = images
        statistics = []
        for i, layer in enumerate(self.features):
            maps = layer(maps)
            if self.pyramid and i in (0, 2):
                statistics.append(self.pool(maps))
        statistics.append(self.pool(maps))
        pooled = torch.cat(statistics, 1).flatten(2).transpose(1, 2)
        return self.projection(pooled) + self.position


class AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.output = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous())
        x = x + self.dropout(self.output(attended.transpose(1, 2).reshape(b, n, d)))
        return x + self.dropout(self.mlp(x))


class CrossAttentionUpdate(nn.Module):
    """Update one modality's tokens using keys and values from the other modality."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2 * dim),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, context):
        query = self.query_norm(tokens)
        context = self.context_norm(context)
        update, _ = self.attention(query, context, context, need_weights=False)
        tokens = tokens + self.dropout(update)
        return tokens + self.dropout(self.mlp(tokens))


def summarize(tokens):
    return torch.cat((tokens.mean(1), (tokens.var(1, unbiased=False) + 1e-5).sqrt()), dim=1)


def enhance_touch(touch, strength):
    if strength:
        return touch + strength * (touch - F.avg_pool2d(touch, 9, 1, 4, count_include_pad=False))
    return touch


class SingleModalityModel(nn.Module):
    def __init__(self, cfg, mode):
        super().__init__()
        self.mode = mode
        self.encoder = SpatialEncoder(cfg["width"], cfg["dim"], cfg["grid"], cfg.get("pyramid", False))
        self.head = nn.Linear(2 * cfg["dim"], cfg["classes_n"])
        self.detail = cfg["tactile_detail"] if mode == "touch" else 0.

    def forward(self, image):
        if self.detail:
            image = enhance_touch(image, self.detail)
        return {self.mode: self.head(summarize(self.encoder(image)))}


class JointModel(nn.Module):
    def __init__(self, cfg, *, auxiliary_heads=True):
        super().__init__()
        dim, grid = cfg["dim"], cfg["grid"]
        self.visual = SpatialEncoder(cfg["width"], dim, grid, cfg.get("pyramid", False))
        self.tactile = SpatialEncoder(cfg["width"], dim, grid, cfg.get("pyramid", False))
        self.fusion_method = cfg.get("fusion_method", "transformer")
        if self.fusion_method == "transformer":
            self.shared_projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim),
                                                   nn.GELU(), nn.Linear(dim, dim))
            self.global_position = nn.Parameter(torch.empty(1, 2 * grid * grid, dim))
            nn.init.trunc_normal_(self.global_position, std=0.02)
            self.transformer = nn.Sequential(*[AttentionBlock(dim, cfg["heads"], cfg["dropout"])
                                              for _ in range(cfg["depth"])], nn.LayerNorm(dim))
        elif self.fusion_method == "cross_attention":
            self.cross_layers = nn.ModuleList(
                nn.ModuleList([CrossAttentionUpdate(dim, cfg["heads"], cfg["dropout"]),
                               CrossAttentionUpdate(dim, cfg["heads"], cfg["dropout"])])
                for _ in range(cfg["depth"])
            )
            self.visual_norm = nn.LayerNorm(dim)
            self.tactile_norm = nn.LayerNorm(dim)
        self.auxiliary_heads = auxiliary_heads
        if auxiliary_heads:
            self.vision_head = nn.Linear(2 * dim, cfg["classes_n"])
            self.touch_head = nn.Linear(2 * dim, cfg["classes_n"])
        self.fusion_head = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(4 * dim, cfg["classes_n"]))
        self.tactile_detail = cfg["tactile_detail"]

    def forward(self, vision, touch):
        touch = enhance_touch(touch, self.tactile_detail)
        v, t = self.visual(vision), self.tactile(touch)
        fused_v, fused_t = v, t
        if self.fusion_method == "transformer":
            tokens = torch.cat((v, t), 1)
            tokens = tokens + self.shared_projection(tokens) + self.global_position
            fused_v, fused_t = self.transformer(tokens).chunk(2, dim=1)
        elif self.fusion_method == "cross_attention":
            for update_visual, update_tactile in self.cross_layers:
                # Both directions read the streams as they were at the start of this layer.
                fused_v, fused_t = update_visual(fused_v, fused_t), update_tactile(fused_t, fused_v)
            fused_v, fused_t = self.visual_norm(fused_v), self.tactile_norm(fused_t)
        fused = torch.cat((summarize(fused_v), summarize(fused_t)), 1)
        scores = {"fusion": self.fusion_head(fused)}
        if self.auxiliary_heads:
            scores.update(vision=self.vision_head(summarize(v)), touch=self.touch_head(summarize(t)))
        return scores


def read_images(rows, size, fields=INPUT_FIELDS["fusion"]):
    def load_row(row):
        images = []
        for field in fields:
            image = cv2.imread(str(ROOT / row[field]))
            if image is None:
                raise ValueError(f"Cannot decode {row[field]}")
            images.append(cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        return np.stack(images)
    with ThreadPoolExecutor(4) as pool:
        images = np.stack(list(pool.map(load_row, rows)))
    return torch.from_numpy(images).permute(0, 1, 4, 2, 3).contiguous()


def jitter(image, strength):
    # A global lighting variation per image preserves local material texture.
    shape = (len(image), 1, 1, 1)
    brightness = (torch.rand(shape, device=image.device) - 0.5) * strength
    contrast = 1 + (torch.rand(shape, device=image.device) - 0.5) * strength
    flip = torch.rand(shape, device=image.device) < 0.5
    return torch.where(flip, image.flip((-1,)), image) * contrast + brightness


def crop_visual(vision):
    n = len(vision)
    matrix = torch.zeros(n, 2, 3, device=vision.device)
    scale = torch.rand(n, device=vision.device) * 0.25 + 0.75
    matrix[:, 0, 0] = matrix[:, 1, 1] = scale
    matrix[:, :, 2] = (2 * torch.rand(n, 2, device=vision.device) - 1) * (1 - scale[:, None])
    grid = F.affine_grid(matrix, vision.shape, align_corners=False)
    return F.grid_sample(vision, grid, padding_mode="zeros", align_corners=False)


def inputs(batch, fields=INPUT_FIELDS["fusion"], *, augment=False, crop=False):
    images = batch.float().div_(127.5).sub_(1).unbind(1)
    if not augment:
        return images
    views = [jitter(image, 0.30 if field == "vision" else 0.10)
             for field, image in zip(fields, images, strict=True)]
    if crop and "vision" in fields:
        index = fields.index("vision")
        views[index] = crop_visual(views[index])
    return views


@torch.inference_mode()
def score_batches(model, images, batch_size):
    model.eval()
    chunks = {}
    for batch in images.split(batch_size):
        scores = model(*inputs(batch))
        for key, logits in scores.items():
            chunks.setdefault(key, []).append(logits.cpu())
    return {key: torch.cat(values) for key, values in chunks.items()}


def predict_scores(rows, checkpoint, device, mode):
    cfg = checkpoint["config"]
    if mode == "fusion":
        # Older joint checkpoints include the auxiliary heads even with a zero loss weight.
        model = JointModel(cfg, auxiliary_heads="vision_head.weight" in checkpoint["state"])
    else:
        model = SingleModalityModel(cfg, mode)
    model.load_state_dict(checkpoint["state"])
    model.to(device)
    images = read_images(rows, cfg["size"], INPUT_FIELDS[mode]).to(device)
    return score_batches(model, images, cfg["batch"])


def predict_mode(rows, checkpoint, device, mode):
    if mode not in MODES or checkpoint.get("mode", "fusion") != mode:
        raise ValueError(f"Checkpoint modality does not match the requested {mode!r} mode")
    return predict_scores(rows, checkpoint, device, mode)[mode]


def predict(rows, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    cfg = checkpoint["config"]
    if cfg.get("strategy") == "staged":
        from train_staged_fusion import predict as predict_staged
        return predict_staged(rows, checkpoint_path, device)
    return predict_scores(rows, checkpoint, device, checkpoint.get("mode", "fusion"))


def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def train(cfg, destination, device, data=DATA, mode="fusion"):
    if cfg["epochs"] < 1:
        raise ValueError("Set --epochs to a positive number")
    train_rows, classes = load_split(data, "train")
    data_digest = file_hash(data / "samples.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.mkdir()
    except FileExistsError:
        raise FileExistsError(f"Choose a fresh run directory: {destination}") from None
    cfg["classes_n"] = len(classes)
    torch.manual_seed(cfg["seed"])
    rng = torch.Generator().manual_seed(cfg["seed"])
    mix_rng = np.random.default_rng(cfg["seed"])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    fields = INPUT_FIELDS[mode]
    images = read_images(train_rows, cfg["size"], fields).to(device)
    labels = torch.tensor([row["label"] for row in train_rows], device=device)
    weights = len(labels) / (len(classes) * torch.bincount(labels).float())
    by_contact = {}
    for i, row in enumerate(train_rows):
        by_contact.setdefault(row["contact"], []).append(i)
    if cfg["one_per_contact"]:
        if any(len(indices) != 3 for indices in by_contact.values()):
            raise ValueError("Expected three frames per training contact")
        contact_frames = torch.tensor([indices for indices in by_contact.values()])
        order = torch.rand(contact_frames.shape, generator=rng).argsort(1)
        contact_frames = contact_frames.gather(1, order)
    if mode == "fusion":
        model = JointModel(cfg, auxiliary_heads=cfg["aux"] > 0)
    else:
        model = SingleModalityModel(cfg, mode)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
    if cfg["epochs"] >= 6:
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg["lr"], total_steps=cfg["epochs"],
                                                       pct_start=0.2, div_factor=4, final_div_factor=50)
    else:
        # A 20% one-cycle warmup needs more than one step to interpolate.
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    history = []
    started = time.monotonic()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        rate = optimizer.param_groups[0]["lr"]
        if cfg["one_per_contact"]:
            indices = contact_frames[torch.randperm(len(contact_frames), generator=rng), (epoch - 1) % 3]
        else:
            indices = torch.randperm(len(labels), generator=rng)
        for idx in indices.split(cfg["batch"]):
            idx = idx.to(device)
            views = inputs(images[idx], fields, augment=True, crop=cfg["crop"])
            targets = labels[idx]
            if cfg["mixup"] > 0:
                ratio = float(mix_rng.beta(cfg["mixup"], cfg["mixup"]))
                perm = torch.randperm(len(idx), generator=rng).to(device)
                views = [ratio * view + (1 - ratio) * view[perm] for view in views]
            scores = model(*views)
            losses = {}
            for key, logits in scores.items():
                loss = F.cross_entropy(logits, targets, weight=weights, label_smoothing=0.04)
                if cfg["mixup"] > 0:
                    alternate = F.cross_entropy(logits, targets[perm], weight=weights, label_smoothing=0.04)
                    loss = ratio * loss + (1 - ratio) * alternate
                losses[key] = loss
            loss = losses[mode]
            if mode == "fusion" and cfg["aux"]:
                loss = loss + cfg["aux"] * (losses["vision"] + losses["touch"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            loss_sum += loss.detach() * len(idx)
        schedule.step()
        history.append(dict(epoch=epoch, lr=rate, loss=loss_sum.item() / len(indices)))
        print(f"epoch {epoch:2d}/{cfg['epochs']} {time.monotonic()-started:6.1f}s "
              f"loss {history[-1]['loss']:.3f}", flush=True)
        write_json(destination / "history.json", history)
    save_tensors(dict(config=cfg, mode=mode, classes=classes, epoch=cfg["epochs"], checkpoint_policy="final_epoch",
                      ntrain=len(train_rows), data_sha256=data_digest, state=model.cpu().state_dict()),
                 destination / "model.pt")
    save_training_loss(history, destination / "training_loss.png", title=f"{mode.title()} Training Loss")


def main(*, legacy_fusion=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--mode", choices=MODES, required=not legacy_fusion, default="fusion")
    p.add_argument("--fusion-method", choices=("concat", "transformer", "cross_attention"),
                   help="Concatenate global features, apply joint self-attention, or apply bidirectional cross-attention")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, help="Directory containing runs (default: outputs/material_recognition/<mode>)")
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--size", type=int, choices=(64, 96, 128, 160), default=96)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--grid", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--decay", type=float, default=0.02)
    p.add_argument("--aux", type=float, help="Optional auxiliary losses for joint training")
    p.add_argument("--tactile-detail", type=float, default=0.)
    p.add_argument("--mixup", type=float, default=0.)
    p.add_argument("--pyramid", action="store_true")
    p.add_argument("--crop", action="store_true")
    p.add_argument("--one-per-contact", action="store_true")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("mps", "cpu", "auto"), default="auto")
    cfg = vars(p.parse_args())
    name = cfg.pop("run")
    mode = cfg.pop("mode")
    data = cfg.pop("data")
    output = cfg.pop("output") or OUTPUTS / mode
    device = cfg.pop("device")
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if Path(name).name != name or name in ("", ".", ".."):
        p.error("--run must be a directory name")
    if min(cfg["epochs"], cfg["grid"], cfg["width"], cfg["dim"], cfg["batch"]) < 1:
        p.error("Epochs, grid size, width, embedding dimension and batch size must be positive")
    if (cfg["size"] // 8) % cfg["grid"]:
        p.error("Choose a grid that evenly divides the final feature map")
    if mode == "fusion":
        if cfg["fusion_method"] is None:
            cfg["fusion_method"] = "transformer" if legacy_fusion else "concat"
        if cfg["fusion_method"] in ("transformer", "cross_attention") and (
                min(cfg["heads"], cfg["depth"]) < 1 or cfg["dim"] % cfg["heads"]):
            p.error("Attention depth and head count must be positive and heads must divide the embedding dimension")
        if cfg["aux"] is None:
            cfg["aux"] = 0.6 if legacy_fusion else 0.
        if cfg["aux"] < 0:
            p.error("--aux must be nonnegative")
    else:
        if cfg.pop("fusion_method") is not None or cfg.pop("aux") is not None:
            p.error("--fusion-method and --aux apply only to fusion training")
    train(cfg, output / name, device, data, mode)


if __name__ == "__main__":
    main(legacy_fusion=True)
