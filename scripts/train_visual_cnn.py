"""Train a multiscale visual CNN from random weights on Touch and Go material labels."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from material_data import load_split
from tactile_features import DATA, OUTPUTS, ROOT, file_hash
from training_plot import save_training_loss

DEFAULT_OUT = OUTPUTS / 'visual_cnn'


def save_tensors(obj, path):
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(obj, temporary)
    temporary.replace(path)


def convolution(inputs, outputs, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
        nn.GELU(),
    )


class VisualTextureCNN(nn.Module):
    """Trainable RGB encoder pooling both shallow texture and regional scene features."""

    def __init__(self, width, nclasses, bilinear_rank=0):
        super().__init__()
        self.stem = convolution(3, width, stride=2, kernel=5)
        self.stages = nn.ModuleList()
        channels = width
        for output_channels in (2 * width, 3 * width, 4 * width):
            self.stages.append(nn.Sequential(
                convolution(channels, output_channels, stride=2),
                convolution(output_channels, output_channels),
            ))
            channels = output_channels
        dim = 2 * width * (1 + 2 + 3 + 4) + 4 * channels
        self.projections = nn.ModuleList()
        if bilinear_rank:
            # Learn a compact subspace in which to measure local co-occurrence of filters.
            self.projections.extend(nn.Conv2d(width * factor, bilinear_rank, 1)
                                    for factor in (2, 3, 4))
            triangle = torch.triu_indices(bilinear_rank, bilinear_rank)
            self.register_buffer('triangle', triangle)
            dim += len(self.projections) * triangle.shape[1]
        self.normalization = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, nclasses))

    def forward(self, images):
        x = self.stem(images)
        maps = [x]
        for stage in self.stages:
            x = stage(x)
            maps.append(x)
        features = []
        for activation in maps:
            variance, mean = torch.var_mean(activation, dim=(2, 3), unbiased=False)
            features.extend((mean, (variance + 1.e-5).sqrt()))
        # Restrict adaptive pooling to divisible spatial shapes for MPS support.
        size = 2 * (x.shape[-1] // 2)
        features.append(F.adaptive_avg_pool2d(x[:, :, :size, :size], 2).flatten(1))
        for projection, activation in zip(self.projections, maps[1:]):
            projected = projection(activation).flatten(2)
            gram = (projected @ projected.transpose(1, 2)) / projected.shape[2]
            upper = gram[:, self.triangle[0], self.triangle[1]]
            features.append(upper.sign() * (upper.abs() + 1.e-6).sqrt())
        encoded = self.normalization(torch.cat(features, dim=1))
        return encoded, self.head(encoded)


def load_images(rows, size):
    def read(row):
        image = cv2.imread(str(ROOT / row['vision']))
        if image is None:
            raise ValueError(f"Cannot read external camera frame {row['vision']}")
        rgb = cv2.cvtColor(cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return torch.stack(list(pool.map(read, rows)))


def augment(images, rng):
    """Independently crop, horizontally reflect and gently change each training image."""
    n = len(images)
    scale = rng.uniform(0.72, 1., n)
    x = rng.uniform(-1., 1., n) * (1 - scale)
    y = rng.uniform(-1., 1., n) * (1 - scale)
    theta = np.zeros((n, 2, 3), np.float32)
    theta[:, 0, 0] = scale * rng.choice([-1, 1], size=n)
    theta[:, 1, 1] = scale
    theta[:, 0, 2] = x
    theta[:, 1, 2] = y
    grid = F.affine_grid(torch.from_numpy(theta), images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode='border', align_corners=False)
    gain = rng.uniform(0.84, 1.16, (n, 1, 1, 1)) * rng.uniform(0.95, 1.05, (n, 3, 1, 1))
    offset = rng.uniform(-0.04, 0.04, (n, 1, 1, 1))
    return (images * torch.from_numpy(gain.astype(np.float32))
            + torch.from_numpy(offset.astype(np.float32))).clamp_(0., 1.)


@torch.inference_mode()
def extract_batches(model, images, mean, std, device):
    model.eval()
    embeddings, logits = [], []
    for start in range(0, len(images), 64):
        rgb = images[start:start + 64].float().div_(255)
        features, scores = model(((rgb - mean) / std).to(device))
        embeddings.append(features.cpu())
        logits.append(scores.cpu())
    return torch.cat(embeddings), torch.cat(logits)


def encode_rows(rows, checkpoint, device):
    """Load the scratch encoder from checkpoint and return raw CPU features, raw CPU logits."""
    cfg = checkpoint['config']
    model = VisualTextureCNN(cfg['width'], len(checkpoint['classes']), cfg.get('bilinear_rank', 0))
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    return extract_batches(model, load_images(rows, cfg['size']), checkpoint['mean'],
                           checkpoint['std'], device)


def train(args):
    if args.epochs < 1 or args.batch < 1:
        raise ValueError('Epochs and batch size must be positive')
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    study = args.output / args.name
    rows, classes = load_split(args.data, 'train')
    data_digest = file_hash(args.data / 'samples.json')
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['contact']].append(i)
    # Cycle through all frames in each contact before using one a second time.
    sequences = [rng.permutation(ids) for ids in groups.values()]
    images = load_images(rows, args.size)
    sums, squares, pixels = torch.zeros(3), torch.zeros(3), 0
    for batch in images.split(64):
        batch = batch.float() / 255
        sums += batch.sum((0, 2, 3))
        squares += batch.square().sum((0, 2, 3))
        pixels += len(batch) * args.size ** 2
    mean = (sums / pixels).view(1, 3, 1, 1)
    std = ((squares / pixels).view_as(mean) - mean.square()).clamp_min(1.e-6).sqrt()
    labels = torch.tensor([r['label'] for r in rows])
    study.mkdir(parents=True, exist_ok=False)
    counts = labels.bincount(minlength=len(classes))
    weights = (len(labels) / (len(classes) * counts)).float().to(args.device)
    model = VisualTextureCNN(args.width, len(classes), args.bilinear_rank).to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.025)
    config = dict(width=args.width, bilinear_rank=args.bilinear_rank, mixup=args.mixup, size=args.size, lr=args.lr, epochs=args.epochs,
                  batch=args.batch, seed=args.seed, weight_decay=.025, label_smoothing=.03,
                  optimizer='AdamW', epoch_sampling='one rotating frame per contact',
                  device=args.device)
    log = []
    start_time = time.monotonic()
    for epoch in range(args.epochs):
        lr = args.lr * (.06 + .94 * (1 + math.cos(math.pi * epoch / max(1, args.epochs - 1))) / 2)
        optim.param_groups[0]['lr'] = lr
        order = rng.permutation([ids[epoch % len(ids)] for ids in sequences])
        model.train()
        loss_sum = torch.zeros((), device=args.device)
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            batch = augment(images[idx].float() / 255, rng)
            target = labels[idx].to(args.device)
            fraction = rng.beta(args.mixup, args.mixup) if args.mixup else 1.
            if args.mixup:
                batch = fraction * batch + (1. - fraction) * batch.roll(1, dims=0)
            _, scores = model(((batch - mean) / std).to(args.device))
            loss = F.cross_entropy(scores, target, weight=weights, label_smoothing=.03)
            if args.mixup:
                second_loss = F.cross_entropy(scores, target.roll(1), weight=weights, label_smoothing=.03)
                loss = fraction * loss + (1. - fraction) * second_loss
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optim.step()
            loss_sum += loss.detach() * len(idx)
        elapsed = time.monotonic() - start_time
        entry = dict(epoch=epoch + 1, lr=lr, loss=loss_sum.item() / len(order), elapsed_seconds=elapsed)
        log.append(entry)
        (study / 'history.json').write_text(json.dumps(log, indent=2) + '\n')
        print(f"{args.name} epoch {epoch+1}/{args.epochs} loss {entry['loss']:.3f} "
              f"time {elapsed:.1f}s", flush=True)
    checkpoint = dict(config=config, classes=classes, mean=mean, std=std, data_sha256=data_digest,
                      state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                      epoch=args.epochs, checkpoint_policy='final_epoch', ntrain=len(rows),
                      training_contacts=len(groups))
    save_tensors(checkpoint, study / 'model.pt')
    features, logits = extract_batches(model, images, mean, std, args.device)
    save_tensors(dict(keys=[r['official_frame'] for r in rows], features=features,
                      logits=logits, model_sha256=file_hash(study / 'model.pt')), study / 'features.pt')
    save_training_loss(log, study / 'training_loss.png', title='Visual CNN Training Loss')
    print('Exported', study, tuple(features.shape), 'epoch', checkpoint['epoch'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--name', required=True)
    parser.add_argument('--size', type=int, choices=[64, 80, 96, 128], default=80)
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--bilinear-rank', type=int, default=0)
    parser.add_argument('--mixup', type=float, default=0.)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--lr', type=float, default=.002)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    train(parser.parse_args())
