"""Fit and evaluate a feature-concatenation control with a from-scratch vision CNN."""
import argparse
import json
from pathlib import Path

from material_data import load_split
from tactile_features import (
    DATA, OUTPUTS, balanced_metrics, feature_transform, file_hash, fit_heads, predict_heads,
    tactile_inputs, tensor_stats, texture_features, train_dictionary,
)
from train_visual_cnn import encode_rows, save_tensors
import cv2
from filelock import FileLock
import numpy as np
import torch


OUT = OUTPUTS / 'concat'


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix('.json.part')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def fit(run, output, data, ridge_penalty, touch_fraction):
    if not np.isfinite(ridge_penalty) or ridge_penalty <= 0 or not 0 <= touch_fraction <= 1:
        raise ValueError('Use a positive, finite ridge penalty and a touch fraction in [0, 1]')
    if any((output / name).exists() for name in ('model.pt', 'test.json', 'selection.json', 'candidates')):
        raise FileExistsError(f'Choose a fresh directory for fitting: {output}')
    rows, classes = load_split(data, 'train')
    data_digest = file_hash(data / 'samples.json')
    checkpoint_path = run / 'model.pt'
    cnn = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if cnn.get('checkpoint_policy') != 'final_epoch' or cnn['epoch'] != cnn['config']['epochs']:
        raise ValueError('Fit the control with the final epoch of a completed visual CNN run')
    if cnn['data_sha256'] != data_digest or cnn['classes'] != classes or cnn['ntrain'] != len(rows):
        raise ValueError('Visual CNN was not trained on this dataset')
    encoder_digest = file_hash(checkpoint_path)
    features = torch.load(run / 'features.pt', map_location='cpu', weights_only=True)
    if features['keys'] != [row['official_frame'] for row in rows] or features['model_sha256'] != encoder_digest:
        raise ValueError('Visual features do not match the training rows and final CNN checkpoint')
    frames = tactile_inputs(rows)
    filters = train_dictionary(frames, [row['contact'] for row in rows])
    touch, touch_stats = feature_transform(texture_features(frames, filters))
    vision, vision_stats = feature_transform(features['features'].float().numpy())
    labels = np.array([row['label'] for row in rows])
    heads = fit_heads(touch, vision, labels, ridge_penalty, touch_fraction)
    save_tensors(dict(cnn=cnn, classes=classes, filters=filters, heads=heads,
                      pure_vision='ridge', vision_stats=tensor_stats(vision_stats),
                      touch_stats=tensor_stats(touch_stats), epoch=cnn['epoch'], checkpoint_policy='final_epoch',
                      ntrain=len(rows), data_sha256=data_digest, source_cnn_sha256=encoder_digest,
                      ridge_penalty=ridge_penalty, touch_fraction=touch_fraction), output / 'model.pt')
    print(f"Fitted concatenation heads on {len(rows)} training pairs using visual epoch {cnn['epoch']}")


def evaluate(output, device, data):
    rows, classes = load_split(data, 'test')
    checkpoint = output / 'model.pt'
    model = torch.load(checkpoint, weights_only=True, map_location='cpu')
    data_digest = file_hash(data / 'samples.json')
    if model.get('checkpoint_policy') != 'final_epoch' or model['epoch'] != model['cnn']['config']['epochs']:
        raise ValueError('Expected a final-epoch concatenation control')
    if model['classes'] != classes or model['data_sha256'] != data_digest:
        raise ValueError('Concatenation model does not match the current prepared dataset')
    model_digest = file_hash(checkpoint)
    target = output / 'test.json'
    if target.exists():
        previous = read_json(target)
        if previous.get('model_sha256') != model_digest or previous.get('data_sha256') != data_digest:
            raise ValueError('Existing test results belong to a different model or dataset')
        print(f'Found test results for this model at {target}')
        return
    raw_v, _ = encode_rows(rows, model['cnn'], device)
    raw_t = texture_features(tactile_inputs(rows), model['filters'])
    visual, _ = feature_transform(raw_v.float().numpy(), {k: v.numpy() for k, v in model['vision_stats'].items()})
    touch, _ = feature_transform(raw_t, {k: v.numpy() for k, v in model['touch_stats'].items()})
    scores = predict_heads(model['heads'], touch, visual)
    labels = np.array([r['label'] for r in rows])
    predictions = {name: values.argmax(axis=1) for name, values in scores.items()}
    v_correct = predictions['vision'] == labels
    f_correct = predictions['fusion'] == labels
    sequences = np.array([r['sequence'] for r in rows])
    recordings = np.unique(sequences)
    grouped = np.array([[int(f_correct[sequences == seq].sum() - v_correct[sequences == seq].sum()),
                         int((sequences == seq).sum())] for seq in recordings])
    draws = np.random.default_rng(42).integers(len(recordings), size=(20000, len(recordings)))
    totals = grouped[draws].sum(axis=1)
    ci = np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).tolist()
    result = dict(
        checkpoint_policy=model['checkpoint_policy'], epoch=model['epoch'], ntrain=model['ntrain'],
        model_sha256=model_digest, data_sha256=data_digest,
        classes=model['classes'], pairs=len(rows), recordings=len(recordings),
        contacts=len({row['contact'] for row in rows}),
        metrics={name: balanced_metrics(values, labels) for name, values in scores.items()},
        vision_errors_corrected=int((~v_correct & f_correct).sum()),
        vision_correct_to_error=int((v_correct & ~f_correct).sum()),
        paired_accuracy_difference_95pct_recording_bootstrap=ci,
        predictions=[dict(official_frame=row['official_frame'], label=row['label'],
                          **{mode: int(values[i]) for mode, values in predictions.items()})
                     for i, row in enumerate(rows)],
    )
    write_json(target, result)
    print({mode: (r['accuracy'], r['macro_f1']) for mode, r in result['metrics'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=OUT)
    commands = parser.add_subparsers(dest='command', required=True)
    fit_parser = commands.add_parser('fit', help='Fit fixed ridge heads on training features')
    fit_parser.add_argument('run', type=Path, help='Final visual CNN run directory')
    fit_parser.add_argument('--ridge-penalty', type=float, default=1.0)
    fit_parser.add_argument('--touch-fraction', type=float, default=0.5,
                            help='Tactile fraction of the joint training Gram matrix')
    commands.add_parser('test').add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.command == 'fit':
        args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / '.run.lock'):
        if args.command == 'fit':
            fit(args.run, args.output, args.data, args.ridge_penalty, args.touch_fraction)
        else:
            evaluate(args.output, args.device, args.data)
