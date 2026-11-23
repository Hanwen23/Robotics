"""Learn a shallow texture CNN from training GelSight patches, then fit modality classifiers."""
import hashlib
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
import cv2
import numpy as np
from scipy.linalg import solve
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".cache/paired_frames"
OUTPUTS = ROOT / "outputs/material_recognition"
SCALES = (1, 2, 4)


def file_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def tactile_inputs(rows):
    frames = []
    for row in rows:
        bgr = cv2.imread(str(ROOT / row["touch"]))
        if bgr is None:
            raise ValueError(f"Cannot read {row['touch']}")
        frames.append(cv2.resize(bgr[:, :, ::-1], (160, 120), interpolation=cv2.INTER_AREA))
    return np.stack(frames)


def train_dictionary(frames, contacts, seed=42):
    # Each independent contact supplies the same number of locally centered RGB patches.
    rng = np.random.default_rng(seed)
    unique = sorted(set(contacts))
    lookup = {}
    for index, contact in enumerate(contacts):
        lookup.setdefault(contact, []).append(index)
    patches = []
    width = 5
    for contact in unique:
        idx = rng.choice(lookup[contact])
        frame = frames[idx].astype(np.float32) / 255
        for scale in SCALES:
            img = cv2.resize(frame, (frame.shape[1] // scale, frame.shape[0] // scale), interpolation=cv2.INTER_AREA)
            ys = rng.integers(0, img.shape[0] - width + 1, 16)
            xs = rng.integers(0, img.shape[1] - width + 1, 16)
            for y, x in zip(ys, xs):
                patch = img[y:y+width, x:x+width]
                patch = patch - patch.mean(axis=(0, 1))
                patches.append(patch.reshape(-1))
    patches = np.array(patches)
    # Shrunk whitening preserves low-amplitude oriented patterns without amplifying sensor noise.
    covariance = (patches.T @ patches) / len(patches)
    eig, vec = np.linalg.eigh(covariance)
    transform = ((vec / np.sqrt(eig.clip(0) + 0.25 * eig.mean() + 1e-6)) @ vec.T).astype(np.float32)
    normalized = patches @ transform
    normalized /= np.sqrt((normalized ** 2).sum(1, keepdims=True) + 0.05)
    cv2.setRNGSeed(seed)
    _, _, directions = cv2.kmeans(normalized, 48, None,
                                   (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 18, 1e-4),
                                   1, cv2.KMEANS_PP_CENTERS)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True).clip(1e-8)
    weights = (directions @ transform.T).reshape(-1, width, width, 3)
    weights -= weights.mean((1, 2), keepdims=True)
    weights /= np.linalg.norm(weights.reshape(len(weights), -1), axis=1)[:, None, None, None].clip(1e-8)
    return torch.from_numpy(weights.transpose(0, 3, 1, 2)).contiguous()


@torch.inference_mode()
def texture_features(frames, weights):
    # Signed learned convolutions at three scales, ReLU, spatial and bilinear pooling.
    out = []
    triangle = torch.triu_indices(len(weights), len(weights))
    for start in range(0, len(frames), 24):
        source = torch.from_numpy(frames[start:start+24]).permute(0, 3, 1, 2).float() / 255
        blocks = []
        for scale in SCALES:
            x = F.avg_pool2d(source, scale) if scale > 1 else source
            act = F.relu(F.conv2d(x, weights, stride=2))
            flat = act.flatten(2)
            spatial = F.adaptive_avg_pool2d(act, (2, 2)).flatten(1)
            variance = flat.var(dim=2, unbiased=False).sqrt()
            gram = (flat @ flat.transpose(1, 2)) / flat.shape[2]
            bilinear = gram[:, triangle[0], triangle[1]].clamp_min(0).sqrt()
            blocks.extend([spatial, variance, bilinear])
        out.append(torch.cat(blocks, dim=1))
    return torch.cat(out).numpy()


def feature_transform(raw, state=None):
    if state is None:
        state = dict(mean=raw.mean(axis=0), std=raw.std(axis=0).clip(1e-5))
    features = (raw - state['mean']) / state['std']
    norms = np.sqrt((features ** 2).sum(1, keepdims=True)).clip(1e-8)
    return features / norms, state


def balanced_metrics(scores, labels):
    return metrics_from_predictions(scores.argmax(1), labels)


def metrics_from_predictions(predictions, labels):
    confusion = np.bincount(labels * 5 + predictions, minlength=25).reshape(5, 5)
    f1 = 2 * confusion.diagonal() / np.maximum(confusion.sum(1) + confusion.sum(0), 1)
    return {'accuracy': float((predictions == labels).mean()), 'macro_f1': float(f1.mean()),
            'per_class_recall': (confusion.diagonal() / confusion.sum(1)).tolist(),
            'confusion': confusion.tolist()}


def class_weights(labels):
    counts = np.bincount(labels, minlength=5)
    return np.sqrt(len(labels) / (5 * counts[labels])).astype(np.float32)


def fit_dual(kernel, labels, penalty):
    weights = class_weights(labels)
    gram = weights[:, None] * kernel * weights[None, :]
    gram.flat[::len(labels) + 1] += penalty
    y = np.eye(5, dtype=np.float32)[labels] - 0.2
    return weights[:, None] * solve(gram, weights[:, None] * y, assume_a='pos', check_finite=False)


def fit_heads(touch, vision, labels, ridge_penalty, touch_fraction):
    vision_gram = vision @ vision.T
    touch_gram = touch @ touch.T
    fusion_gram = (1 - touch_fraction) * vision_gram + touch_fraction * touch_gram
    vision_dual = fit_dual(vision_gram, labels, ridge_penalty)
    touch_dual = fit_dual(touch_gram, labels, ridge_penalty)
    fusion_dual = fit_dual(fusion_gram, labels, ridge_penalty)
    return {
        'vision': {'vision': torch.from_numpy(vision.T @ vision_dual)},
        'touch': {'touch': torch.from_numpy(touch.T @ touch_dual)},
        'fusion': {
            'vision': torch.from_numpy((1 - touch_fraction) * (vision.T @ fusion_dual)),
            'touch': torch.from_numpy(touch_fraction * (touch.T @ fusion_dual)),
        },
    }


def tensor_stats(stats):
    return {k:torch.from_numpy(v) for k,v in stats.items()}


def predict_heads(heads, touch, vision):
    predictions = {}
    for head_name, head in heads.items():
        if head_name == 'fusion':
            features = np.concatenate([vision, touch], axis=1)
            weights = np.concatenate([head['vision'].numpy(), head['touch'].numpy()], axis=0)
        elif head_name == 'vision':
            features, weights = vision, head['vision'].numpy()
        else:
            features, weights = touch, head['touch'].numpy()
        predictions[head_name] = features @ weights
    return predictions
