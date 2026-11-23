"""Evaluate the final epoch of one specified fusion run on held-out recordings."""
import argparse
import json
from pathlib import Path
import shlex

import cv2
from filelock import FileLock
import numpy as np
import torch

from material_data import load_split

from train_fusion import MODES, OUTPUT
from tactile_features import DATA, OUTPUTS, ROOT, file_hash
from evaluate import align_predictions, final_checkpoint, read_json, save, score, stored_path, table, write_atomic

HEADS = ['仅视觉', '仅触觉', '视触融合']

DEFAULT_STUDY = OUTPUTS / 'evaluation'


def paired_change(rows, first, second, targets):
    correct_first = first == targets
    correct_second = second == targets
    sequences = np.array([r['sequence'] for r in rows])
    delta = correct_second.astype(int) - correct_first.astype(int)
    cluster = np.array([[delta[sequences == s].sum(), (sequences == s).sum()] for s in sorted(set(sequences))])
    samples = np.random.default_rng(42).integers(0, len(cluster), size=(20000, len(cluster)))
    totals = cluster[samples].sum(axis=1)
    return dict(gain=float(delta.mean()), corrected=int((delta == 1).sum()), introduced=int((delta == -1).sum()),
                bootstrap_unit='recording', repeats=len(samples), seed=42,
                ci95=np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).tolist())


def flags(parameters):
    result = []
    for key, value in parameters.items():
        flag = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            if value:
                result.append(flag)
        else:
            result.extend([flag, str(value)])
    return result


@torch.inference_mode()
def test_predictions(rows, classes, path, staged, device):
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    if staged:
        from train_staged_fusion import predict
        scores = predict(rows, path, device, include_concat_ablation=True)
    else:
        from train_fusion import predict
        scores = predict(rows, path, device)
    labels = {}
    for mode, values in scores.items():
        if values.shape != (len(rows), len(classes)) or not torch.isfinite(values).all():
            raise ValueError(f'Invalid {mode} test scores')
        labels[mode] = values.argmax(dim=1).cpu().tolist()
    return [dict(official_frame=row['official_frame'], label=row['label'],
                 **{mode: values[i] for mode, values in labels.items()}) for i, row in enumerate(rows)]


def reproduction_commands(checkpoint, data):
    python = '.venv/bin/python'
    prefix = OUTPUTS / 'reproduction'
    data_flags = ['--data', stored_path(data)]
    prep = read_json(data / 'summary.json')
    prepare = [python, 'scripts/prepare_pairs.py', '--output', stored_path(data)]
    if 'seed' in prep:
        prepare.extend(['--seed', str(prep['seed'])])
    for split, cap in prep.get('contact_caps_per_class', {}).items():
        prepare.extend([f'--{split}-contacts', str(cap)])
    commands = [prepare]
    cfg = checkpoint['config']
    params = {k: v for k, v in cfg.items() if k not in ('strategy', 'classes_n')}
    trainer = 'scripts/train_fusion.py'
    if cfg.get('strategy') == 'staged':
        trainer = 'scripts/train_staged_fusion.py'
        cnn = checkpoint['base']['cnn']['config']
        cnn_options = {k: cnn[k] for k in ('size', 'width', 'bilinear_rank', 'mixup', 'epochs',
                                            'lr', 'batch', 'seed', 'device')}
        visual = prefix / 'visual_cnn'
        concat = prefix / 'concat'
        base = checkpoint['base']
        commands.extend([
            [python, 'scripts/train_visual_cnn.py', '--name', 'reproduction', '--output', stored_path(visual),
             *data_flags, *flags(cnn_options)],
            [python, 'scripts/train_concat.py', '--output', stored_path(concat), *data_flags, 'fit',
             stored_path(visual / 'reproduction'), '--ridge-penalty', str(base['ridge_penalty']),
             '--touch-fraction', str(base['touch_fraction'])],
        ])
        params['base'] = stored_path(concat / 'model.pt')
    runs = stored_path(prefix / 'fusion')
    commands.append([python, trainer, '--output', runs, '--run', 'reproduction', *data_flags, *flags(params)])
    commands.append([python, 'scripts/evaluate_fusion.py', 'test', '--runs', runs, '--run', 'reproduction',
                     '--study', stored_path(prefix / 'evaluation'), *data_flags])
    return '\n'.join(shlex.join(cmd) for cmd in commands)


def report(args, rows, raw, checkpoint, targets, predictions):
    metrics = score(targets, {mode: predictions[mode] for mode in MODES})
    diff = paired_change(rows, predictions['vision'], predictions['fusion'], targets)
    summary = {key: raw[key] for key in ('run', 'checkpoint', 'checkpoint_sha256', 'data_sha256',
                                         'checkpoint_policy', 'epoch', 'ntrain', 'classes')}
    cfg = checkpoint['config']
    summary.update(config=cfg, pairs=len(rows), contacts=len({r['contact'] for r in rows}),
                   recordings=len({r['sequence'] for r in rows}), metrics=metrics,
                   fusion_minus_vision=diff, references={})
    results = [[head, f"{metrics[m]['correct']}/{len(rows)}", f"{metrics[m]['accuracy']:.2%}",
                f"{metrics[m]['macro_f1']:.2%}"] for m, head in zip(MODES, HEADS)]
    by_class = [[name, int((targets == i).sum()), *(f"{metrics[m]['recall'][i]:.2%}" for m in MODES)]
                for i, name in enumerate(raw['classes'])]
    lo, hi = diff['ci95']
    if cfg.get('strategy') == 'staged':
        base = checkpoint['base']
        method = (f"视觉 CNN 使用第 {base['cnn']['epoch']} 轮的权重。拼接分类器在训练集上拟合，"
                  f"岭正则系数为 {base['ridge_penalty']:g}，触觉权重为 {base['touch_fraction']:g}。"
                  f"固定两路编码器后训练 {cfg['depth']} 层、每层 {cfg['heads']} 个注意力头的融合 Transformer。")
    elif cfg.get('fusion_method') == 'concat':
        method = '两路 CNN 分别编码视觉和触觉图像，池化后的特征拼接后送入融合分类头。'
    elif cfg.get('fusion_method') == 'cross_attention':
        method = (f"视觉与触觉 CNN 端到端联合训练。{cfg['depth']} 层双向交叉注意力均使用 {cfg['heads']} 个注意力头，"
                  "视觉区域查询触觉区域，触觉区域也查询视觉区域。")
    else:
        method = (f"两路 CNN 与融合 Transformer 端到端联合训练。Transformer 有 {cfg['depth']} 层，"
                  f"每层 {cfg['heads']} 个注意力头，嵌入维数为 {cfg['dim']}。")
    lines = ['# Touch and Go 五类材质识别', '## 训练与测试', method,
             f"配置 `{args.run}` 使用 {raw['ntrain']} 对训练图像。按预设轮数训练完毕，测试使用第 "
             f"{raw['epoch']} 轮的权重。测试集包含 {summary['recordings']} 段独立录像、"
             f"{summary['contacts']} 个接触片段，共 {len(rows)} 对图像。",
             table(['输入', '预测正确数', '准确率', 'Macro-F1'], results),
             '### 各材质召回率', table(['材质', '测试帧数', *HEADS], by_class),
             f"融合纠正了 {diff['corrected']} 个视觉错误，新增 {diff['introduced']} 个错误。"
             f"准确率变化为 {diff['gain'] * 100:+.2f} 个百分点。按录像分组重采样 20,000 次，"
             f"探索性 95% 区间为 {lo * 100:+.2f} 至 {hi * 100:+.2f} 个百分点。"]
    if 'concat_ablation' in predictions:
        ablated = predictions['concat_ablation']
        base_metrics = score(targets, {'fusion': ablated})['fusion']
        change = paired_change(rows, ablated, predictions['fusion'], targets)
        summary['same_encoder_concat_ablation'] = dict(metrics=base_metrics, fusion_change=change)
        lines.extend(['### 同一编码器的拼接对照',
                      f"直接使用拼接头答对 {base_metrics['correct']}/{len(rows)} 对，"
                      f"准确率 {base_metrics['accuracy']:.2%}，Macro-F1 为 {base_metrics['macro_f1']:.2%}。"
                      f"加入 Transformer 后准确率变化为 {change['gain'] * 100:+.2f} 个百分点。"])
    for name, path in [('预训练模型', args.pretrained_test), ('独立拼接模型', args.concat_test)]:
        if path is None:
            continue
        _, ref = align_predictions(read_json(path), rows, raw['classes'])
        reference = score(targets, ref)
        summary['references'][name] = {'test': dict(
            path=stored_path(path), metrics=reference,
            joint_minus_reference_fusion=paired_change(rows, ref['fusion'], predictions['fusion'], targets))}
        lines.extend([f'### {name}', table(['输入', '准确率', 'Macro-F1'],
                      [[head, f"{reference[m]['accuracy']:.2%}", f"{reference[m]['macro_f1']:.2%}"]
                       for m, head in zip(MODES, HEADS)])])
    lines.extend(['## 复现', '使用同一批原始录像和标注，在项目根目录执行以下命令。',
                  '```bash\n' + reproduction_commands(checkpoint, args.data) + '\n```',
                  '[逐帧预测](test.json) · [混淆矩阵与配对统计](summary.json)'])
    save(args.study / 'summary.json', summary)
    write_atomic(args.study / 'report.md', '\n\n'.join(lines) + '\n')
    print(f"Final epoch {raw['epoch']} | fusion {metrics['fusion']['correct']}/{len(rows)} "
          f"({metrics['fusion']['accuracy']:.2%}) | {args.study / 'report.md'}")


def evaluate(args):
    rows, classes = load_split(args.data, 'test')
    path = args.runs / args.run / 'model.pt'
    data_digest = file_hash(args.data / 'samples.json')
    model = final_checkpoint(path, classes, data_digest)
    if model.get('mode', 'fusion') != 'fusion':
        raise ValueError('To evaluate a standalone model, use scripts/evaluate.py with its training mode.')
    if 'mode' in model and 'vision_head.weight' not in model['state']:
        from evaluate import evaluate as evaluate_mode
        if args.pretrained_test or args.concat_test:
            raise ValueError('Use the independent model reports for comparisons between explicit training modes.')
        if args.action == 'report' and not (args.study / 'test.json').is_file():
            raise FileNotFoundError(args.study / 'test.json')
        args.mode = 'fusion'
        return evaluate_mode(args)
    info = dict(run=args.run, checkpoint=stored_path(path), checkpoint_sha256=file_hash(path),
                data_sha256=data_digest, checkpoint_policy='final_epoch', epoch=model['epoch'],
                ntrain=model['ntrain'], classes=classes)
    staged = model['config'].get('strategy') == 'staged'
    modes = (*MODES, 'concat_ablation') if staged else MODES
    target = args.study / 'test.json'
    args.study.mkdir(parents=True, exist_ok=True)
    with FileLock(args.study / '.evaluation.lock'):
        if args.action == 'report' or target.exists():
            raw = read_json(target)
            if any(raw.get(k) != v for k, v in info.items()):
                raise ValueError(f'{target} belongs to a different run, model or dataset.')
            targets, predictions = align_predictions(raw, rows, classes, modes)
        else:
            raw = dict(info, predictions=test_predictions(rows, classes, path, staged, args.device))
            targets, predictions = align_predictions(raw, rows, classes, modes)
            raw['metrics'] = score(targets, {m: predictions[m] for m in MODES})
            save(target, raw)
        report(args, rows, raw, model, targets, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['test', 'report'], default='test', nargs='?')
    parser.add_argument('--run', required=True, help='Name of the training run whose final model will be tested')
    parser.add_argument('--runs', type=Path, default=OUTPUT, help='Directory containing training runs')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--study', type=Path, help='Result directory (default: evaluation/<run>)')
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu'], default='auto')
    parser.add_argument('--pretrained-test', type=Path, help='Optional test predictions from a pretrained reference')
    parser.add_argument('--concat-test', type=Path, help='Optional test predictions from a concatenation reference')
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in ('', '.', '..'):
        parser.error('--run must be a run name; use --runs to specify its parent directory')
    if args.study is None:
        args.study = DEFAULT_STUDY / args.run
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    evaluate(args)


if __name__ == '__main__':
    main()
