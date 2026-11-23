"""Evaluate one independently trained material classifier on its held-out test recordings."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
from filelock import FileLock
import numpy as np
import torch

from material_data import load_split
from tactile_features import DATA, OUTPUTS, ROOT, file_hash, metrics_from_predictions
from train_fusion import MODES

MODE_NAMES = {'vision': '仅视觉', 'touch': '仅触觉', 'fusion': '视触融合'}
FUSION_NAMES = {'concat': '特征拼接', 'transformer': 'Transformer', 'cross_attention': '双向交叉注意力'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def stored_path(path):
    path = path.resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def write_atomic(path, content):
    with NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as stream:
        stream.write(content)
    Path(stream.name).replace(path)


def save(path, value):
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def align_predictions(raw, rows, classes, modes=MODES):
    if 'classes' in raw and raw['classes'] != classes:
        raise ValueError('Class ordering differs from the data manifest')
    predictions = raw['predictions']
    indexed = {row['official_frame']: row for row in predictions}
    keys = [row['official_frame'] for row in rows]
    if len(indexed) != len(predictions) or set(indexed) != set(keys):
        raise ValueError('Prediction frame identities do not match the fixed split')
    targets = np.array([row['label'] for row in rows])
    if [indexed[key]['label'] for key in keys] != targets.tolist():
        raise ValueError('Ground-truth labels differ from the data manifest')
    aligned = {mode: np.array([indexed[key][mode] for key in keys]) for mode in modes}
    for mode, labels in aligned.items():
        if labels.dtype.kind not in 'iu' or (labels < 0).any() or (labels >= len(classes)).any():
            raise ValueError(f'Invalid predicted class in {mode}')
    return targets, aligned


def score(targets, predictions):
    metrics = {}
    for mode, predicted in predictions.items():
        metrics[mode] = metrics_from_predictions(predicted, targets)
        metrics[mode]['recall'] = metrics[mode].pop('per_class_recall')
        metrics[mode]['correct'] = int((targets == predicted).sum())
    return metrics


def table(columns, values):
    return '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in [columns, ['---'] * len(columns), *values])


def final_checkpoint(path, classes, data_digest):
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    epoch = checkpoint.get('epoch')
    if (checkpoint.get('checkpoint_policy') != 'final_epoch' or
            not isinstance(epoch, int) or epoch < 1 or epoch != checkpoint.get('config', {}).get('epochs')):
        raise ValueError(f'Expected a completed final-epoch checkpoint at {path}')
    if checkpoint['classes'] != classes or checkpoint['data_sha256'] != data_digest:
        raise ValueError('The prepared data or material classes differ from this training run.')
    return checkpoint


def checkpoint_mode(checkpoint):
    if 'mode' in checkpoint:
        return checkpoint['mode']
    # Standalone visual checkpoints written by train_visual_cnn.py predate the mode field.
    visual_keys = {'stem.0.weight', 'head.1.weight', 'normalization.weight'}
    if {'mean', 'std', 'state_dict'} <= checkpoint.keys() and visual_keys <= checkpoint['state_dict'].keys():
        return 'vision'
    # Older joint runs used two encoders with auxiliary classifier heads.
    joint_keys = {'visual.features.0.0.weight', 'tactile.features.0.0.weight', 'fusion_head.1.weight'}
    if joint_keys <= checkpoint.get('state', {}).keys():
        return 'fusion'
    raise ValueError('Unrecognized checkpoint training mode. Use a run trained with scripts/train.py.')


@torch.inference_mode()
def predict(rows, checkpoint, mode, device):
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    if mode == 'vision' and 'mode' not in checkpoint:
        from train_visual_cnn import encode_rows
        _, logits = encode_rows(rows, checkpoint, device)
    else:
        from train_fusion import predict_mode
        logits = predict_mode(rows, checkpoint, device, mode)
    if logits.shape != (len(rows), len(checkpoint['classes'])) or not torch.isfinite(logits).all():
        raise ValueError(f'Invalid {mode} test logits')
    labels = logits.argmax(dim=1).cpu().tolist()
    return [dict(official_frame=row['official_frame'], label=row['label'], **{mode: label})
            for row, label in zip(rows, labels)]


def write_report(directory, info, rows, config, metrics):
    mode = info['mode']
    result = metrics[mode]
    summary = dict(info, config=config, pairs=len(rows), recordings=len({r['sequence'] for r in rows}),
                   contacts=len({r['contact'] for r in rows}), metrics=metrics)
    save(directory / 'summary.json', summary)
    labels = summary['classes']
    counts = np.array(result['confusion']).sum(axis=1)
    per_class = [[name, int(n), f'{recall:.2%}'] for name, n, recall in zip(labels, counts, result['recall'])]
    method = f"编码器使用 `{info['encoder']}`。"
    if mode == 'fusion':
        fusion = FUSION_NAMES[info['fusion_method']]
        method += f'两路特征通过{fusion}融合。'
    report = [
        f"# {MODE_NAMES[mode]}材质识别",
        method,
        f"训练使用 {summary['ntrain']} 个样本。第 {summary['epoch']} 轮权重在 "
        f"{summary['recordings']} 段留出录像的 {len(rows)} 个样本上答对 {result['correct']} 个。"
        f"准确率为 {result['accuracy']:.2%}，Macro-F1 为 {result['macro_f1']:.2%}。",
        table(['材质', '测试样本数', '召回率'], per_class),
        '[逐帧预测](test.json) · [混淆矩阵与训练配置](summary.json)',
    ]
    write_atomic(directory / 'report.md', '\n\n'.join(report) + '\n')


def test_split_hash(rows):
    frames = [(row['official_frame'], row['label']) for row in rows]
    return sha256(json.dumps(frames, separators=(',', ':')).encode()).hexdigest()


def evaluate(args):
    rows, classes = load_split(args.data, 'test')
    path = args.runs / args.run / 'model.pt'
    data_digest = file_hash(args.data / 'samples.json')
    model = final_checkpoint(path, classes, data_digest)
    actual_mode = checkpoint_mode(model)
    if actual_mode != args.mode:
        raise ValueError(f'Requested {args.mode} evaluation, but this checkpoint was trained for {actual_mode}.')
    test_digest = test_split_hash(rows)
    legacy_visual = args.mode == 'vision' and 'mode' not in model
    info = dict(mode=args.mode, encoder='VisualTextureCNN' if legacy_visual else 'SpatialEncoder',
                run=args.run, checkpoint=stored_path(path), checkpoint_sha256=file_hash(path),
                data_sha256=data_digest, test_sha256=test_digest, checkpoint_policy='final_epoch',
                epoch=model['epoch'], ntrain=model['ntrain'], classes=classes)
    if args.mode == 'fusion':
        info['fusion_method'] = model['config'].get('fusion_method', 'transformer')
    args.study.mkdir(parents=True, exist_ok=True)
    target = args.study / 'test.json'
    with FileLock(args.study / '.evaluation.lock'):
        if target.exists():
            raw = read_json(target)
            if any(raw.get(k) != v for k, v in info.items()):
                raise ValueError(f'{target} belongs to a different mode, model, or dataset.')
        else:
            raw = dict(info, predictions=predict(rows, model, args.mode, args.device))
        labels, predicted = align_predictions(raw, rows, classes, (args.mode,))
        metrics = score(labels, predicted)
        if not target.exists():
            save(target, dict(raw, metrics=metrics))
        write_report(args.study, info, rows, model['config'], metrics)
    result = metrics[args.mode]
    print(f"{args.mode} | final epoch {model['epoch']} | {result['correct']}/{len(rows)} | "
          f"accuracy {result['accuracy']:.2%} | macro-F1 {result['macro_f1']:.2%} | {args.study / 'report.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--run', required=True, help='Training run name')
    parser.add_argument('--runs', type=Path, help='Parent of training run directories (default: outputs/material_recognition/<mode>)')
    parser.add_argument('--study', type=Path, help='Result directory (default: evaluation/<mode>/<run>)')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu'], default='auto')
    args = parser.parse_args()
    if not args.run or Path(args.run).name != args.run or args.run in ('.', '..'):
        parser.error('--run must be a single directory name; use --runs to specify its parent')
    if args.runs is None:
        args.runs = OUTPUTS / args.mode
    if args.study is None:
        args.study = OUTPUTS / 'evaluation' / args.mode / args.run
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    evaluate(args)


if __name__ == '__main__':
    main()
