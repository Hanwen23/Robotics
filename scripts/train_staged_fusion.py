"""Train cross-modal attention on spatial CNN tokens from two task-only encoders."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from material_data import load_split
from train_fusion import AttentionBlock, OUTPUT, write_json
from train_visual_cnn import VisualTextureCNN, load_images, save_tensors
from tactile_features import DATA, ROOT, SCALES, file_hash, tactile_inputs, texture_features
from training_plot import save_training_loss


def spatial_tokens(activation, grid):
    means = F.adaptive_avg_pool2d(activation, grid)
    second = F.adaptive_avg_pool2d(activation.square(), grid)
    std = (second - means.square()).clamp_min(1e-6).sqrt()
    return torch.cat((means, std), dim=1).flatten(2).transpose(1, 2)


@torch.inference_mode()
def visual_features(rows, base, grid):
    checkpoint = base['cnn']
    cfg = checkpoint['config']
    cnn = VisualTextureCNN(cfg['width'], len(base['classes']), cfg.get('bilinear_rank', 0))
    cnn.load_state_dict(checkpoint['state_dict'])
    cnn.eval()
    spatial, globals_, native = [], [], []
    layer_maps = []

    def capture(module, args, result):
        layer_maps.append(spatial_tokens(result, grid))

    hooks = [module.register_forward_hook(capture) for module in [cnn.stem, *cnn.stages]]
    try:
        for images in load_images(rows, cfg['size']).split(32):
            layer_maps.clear()
            z, logits = cnn((images.float() / 255 - checkpoint['mean']) / checkpoint['std'])
            spatial.append(torch.cat(layer_maps, dim=2))
            globals_.append(z)
            native.append(logits)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.cat(spatial), torch.cat(globals_), torch.cat(native)


@torch.inference_mode()
def extract(rows, base, grid):
    visual, visual_global, native = visual_features(rows, base, grid)
    touch_images = tactile_inputs(rows)
    weights = base['filters']
    tactile_global = torch.from_numpy(texture_features(touch_images, weights))
    tactile = []
    for rgb in torch.from_numpy(touch_images).permute(0, 3, 1, 2).split(32):
        image = rgb.float() / 255
        blocks = []
        for scale in SCALES:
            layer = F.avg_pool2d(image, scale) if scale > 1 else image
            blocks.append(spatial_tokens(F.conv2d(layer, weights, stride=2).relu(), grid))
        tactile.append(torch.cat(blocks, dim=2))
    globals_ = []
    for z, stats in [(visual_global, base['vision_stats']), (tactile_global, base['touch_stats'])]:
        globals_.append(F.normalize((z - stats['mean']) / stats['std'], dim=1))
    visual_global, tactile_global = globals_
    heads = base['heads']
    return dict(visual=visual, tactile=torch.cat(tactile), visual_global=visual_global, tactile_global=tactile_global,
                native=native if base['pure_vision'] == 'supervised_cnn' else visual_global @ heads['vision']['vision'],
                touch=tactile_global @ heads['touch']['touch'],
                anchor=visual_global @ heads['fusion']['vision'] + tactile_global @ heads['fusion']['touch'])


def normalize_spatial(features, stats=None):
    if stats is None:
        stats = {}
        for key in ('visual', 'tactile'):
            frames = features[key]
            stats[key] = dict(mean=frames.mean((0, 1)), std=frames.std((0, 1), unbiased=False).clamp_min(1e-3))
    for key, stat in stats.items():
        features[key] = ((features[key] - stat['mean']) / stat['std']).clamp(-8, 8)
    return stats


class StagedTransformer(nn.Module):
    def __init__(self, config, dimensions):
        super().__init__()
        dim = config['dim']
        self.local = nn.ModuleList(nn.Linear(n, dim) for n in dimensions[:2])
        self.global_input = nn.ModuleList(nn.Linear(n, dim) for n in dimensions[2:])
        n_tokens = config['grid'] ** 2 + 1
        self.local_positions = nn.Parameter(torch.empty(2, n_tokens, dim))
        self.global_positions = nn.Parameter(torch.empty(2 * n_tokens, dim))
        nn.init.trunc_normal_(self.local_positions, std=.02)
        nn.init.trunc_normal_(self.global_positions, std=.02)
        self.shared = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.transformer = nn.Sequential(*[AttentionBlock(dim, config['heads'], config['dropout'])
                                           for _ in range(config['depth'])], nn.LayerNorm(dim))
        self.readout = nn.Sequential(nn.Dropout(config['dropout']), nn.Linear(4 * dim, 5))
        self.anchor_scale = config['anchor']
        if self.anchor_scale:
            nn.init.zeros_(self.readout[-1].weight)
            nn.init.zeros_(self.readout[-1].bias)

    def forward(self, visual, tactile, visual_global, tactile_global, anchor):
        streams = []
        for j, (spatial, global_) in enumerate(((visual, visual_global), (tactile, tactile_global))):
            # Global descriptors have unit L2 norm, while spatial tokens have unit channel variance.
            summary = self.global_input[j](global_ * math.sqrt(global_.shape[1])).unsqueeze(1)
            streams.append(torch.cat((summary, self.local[j](spatial)), dim=1) + self.local_positions[j])
        x = torch.cat(streams, 1)
        vision, touch = self.transformer(x + self.shared(x) + self.global_positions).chunk(2, dim=1)
        pooled = torch.cat((vision[:, 0], touch[:, 0], vision[:, 1:].mean(1), touch[:, 1:].mean(1)), dim=1)
        return self.readout(pooled) + self.anchor_scale * anchor


INPUTS = ('visual', 'tactile', 'visual_global', 'tactile_global', 'anchor')


@torch.inference_mode()
def fusion_scores(model, features, indices, device):
    model.eval()
    batches = [model(*(features[key][idx].to(device) for key in INPUTS)).cpu() for idx in indices.split(64)]
    return torch.cat(batches)


def predict(rows, checkpoint_path, device, *, include_concat_ablation=False):
    model = torch.load(checkpoint_path, weights_only=True, map_location='cpu')
    features = extract(rows, model['base'], model['config']['grid'])
    normalize_spatial(features, model['spatial_stats'])
    transformer = StagedTransformer(model['config'], model['dimensions']).to(device)
    transformer.load_state_dict(model['state'])
    scores = dict(vision=features['native'], touch=features['touch'],
                  fusion=fusion_scores(transformer, features, torch.arange(len(rows)), device))
    if include_concat_ablation:
        scores['concat_ablation'] = features['anchor']
    return scores


def train(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    output = args.output / args.run
    if output.exists():
        raise FileExistsError(output)
    if args.epochs < 1:
        raise ValueError('Set --epochs to a positive number')
    rows, classes = load_split(args.data, 'train')
    base_path = ROOT / args.base
    model_hash = file_hash(base_path)
    base = torch.load(base_path, map_location='cpu', weights_only=True)
    data_digest = file_hash(args.data / 'samples.json')
    if base.get('data_sha256') != data_digest or base['classes'] != classes:
        raise ValueError('The base model was not trained on the current prepared data')
    cnn = base['cnn']
    if (base.get('checkpoint_policy') != 'final_epoch' or cnn.get('checkpoint_policy') != 'final_epoch'
            or cnn['epoch'] != cnn['config']['epochs']):
        raise ValueError('Use a concatenation model fitted to the final visual CNN checkpoint')
    keys = [r['official_frame'] for r in rows]
    cache = args.output / '.staged_features'
    cache.mkdir(exist_ok=True, parents=True)
    cached = cache / f'{model_hash}_{args.grid}.pt'
    if cached.is_file():
        cached_features = torch.load(cached, map_location='cpu', weights_only=True)
        if cached_features['keys'] != keys:
            raise ValueError('Cached frame identities changed')
        features = cached_features['features']
    else:
        features = extract(rows, base, args.grid)
        save_tensors(dict(keys=keys, features=features), cached)
    spatial_stats = normalize_spatial(features)
    dimensions = [features[k].shape[-1] for k in INPUTS[:4]]
    cfg = dict(strategy='staged', base=args.base, grid=args.grid, dim=args.dim, heads=args.heads, depth=args.depth,
               dropout=args.dropout, anchor=args.anchor, lr=args.lr, epochs=args.epochs, seed=args.seed)
    model = StagedTransformer(cfg, dimensions)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs, eta_min=.08 * args.lr)
    y = torch.tensor([r['label'] for r in rows])
    weights = len(rows) / (len(classes) * y.bincount())
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row['contact']].append(i)
    rng = np.random.default_rng(args.seed)
    contacts = [rng.permutation(value) for value in grouped.values()]
    output.mkdir()
    history = []
    t0 = time.monotonic()
    for epoch in range(args.epochs):
        model.train()
        indices = rng.permutation([ids[epoch % len(ids)] for ids in contacts]).copy()
        sum_loss = 0.
        for idx in torch.from_numpy(indices).split(64):
            scores = model(*(features[k][idx] for k in INPUTS))
            loss = F.cross_entropy(scores, y[idx], weight=weights, label_smoothing=.08)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optim.step()
            sum_loss += loss.item() * len(idx)
        history.append(dict(epoch=epoch+1, loss=sum_loss / len(indices), lr=scheduler.get_last_lr()[0],
                            seconds=time.monotonic()-t0))
        scheduler.step()
        write_json(output / 'history.json', history)
        print(f"{args.run} epoch {epoch+1}/{args.epochs} loss {history[-1]['loss']:.4f}", flush=True)
    save_tensors(dict(config=cfg, classes=classes, data_sha256=data_digest, ntrain=len(rows),
                      checkpoint_policy='final_epoch', epoch=args.epochs, dimensions=dimensions,
                      spatial_stats=spatial_stats, base=base, state=model.state_dict(), base_sha256=model_hash),
                 output / 'model.pt')
    save_training_loss(history, output / 'training_loss.png', title='Staged Fusion Training Loss')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--output', type=Path, default=OUTPUT, help='Root for run directories and spatial-token cache')
    p.add_argument('--base', required=True, help='Self-contained scratch CNN + tactile dictionary control model')
    p.add_argument('--grid', type=int, default=3)
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--depth', type=int, default=1)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--lr', type=float, default=.0006)
    p.add_argument('--dropout', type=float, default=.2)
    p.add_argument('--anchor', type=float, default=0, help='Fixed multiplier on the train-fitted concat logits')
    p.add_argument('--seed', type=int, default=42)
    train(p.parse_args())
