"""Compare independent vision, touch and fusion predictions for the same material test set."""
import argparse
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

from evaluate import FUSION_NAMES, align_predictions, read_json, score, table, test_split_hash, write_atomic
from material_data import load_split
from tactile_features import DATA, OUTPUTS, ROOT, file_hash


def link(label, path, report):
    relative = os.path.relpath(path.resolve(), report.parent.resolve())
    return f'[{label}]({quote(relative)})'


def compare(args):
    rows, classes = load_split(args.data, 'test')
    data_digest = file_hash(args.data / 'samples.json')
    test_digest = test_split_hash(rows)
    labels = np.array([row['label'] for row in rows])
    sources = {'vision': args.vision, 'touch': args.touch, 'fusion': args.fusion}
    alternatives = {f'alternative_{i}': path for i, path in enumerate(args.alternative)}
    sources.update(alternatives)
    names = {'vision': '仅视觉', 'touch': '仅触觉'}
    predictions, checkpoints = {}, set()
    for key, path in sources.items():
        mode = 'fusion' if key in alternatives else key
        raw = read_json(path)
        if raw.get('mode') != mode or raw.get('checkpoint_policy') != 'final_epoch':
            raise ValueError(f'{path}: expected predictions from a final-epoch {mode} run.')
        if (raw.get('data_sha256'), raw.get('test_sha256'), raw.get('classes')) != (data_digest, test_digest, classes):
            raise ValueError(f'{path}: the dataset, test frames or class order differs.')
        digest = raw.get('checkpoint_sha256')
        if not digest or digest in checkpoints:
            raise ValueError(f'{path}: each result must identify a distinct checkpoint.')
        checkpoints.add(digest)
        _, aligned = align_predictions(raw, rows, classes, (mode,))
        predictions[key] = aligned[mode]
        if mode == 'fusion':
            name = FUSION_NAMES[raw['fusion_method']]
            if name in names.values():
                raise ValueError(f'{path}: each fusion result must use a different fusion method.')
            names[key] = name

    metrics = score(labels, predictions)
    totals = [[link(names[key], sources[key], args.output), f"{m['correct']}/{len(rows)}",
               f"{m['accuracy']:.2%}", f"{m['macro_f1']:.2%}"] for key, m in metrics.items()]
    vision_ok = predictions['vision'] == labels
    fusion_ok = predictions['fusion'] == labels
    corrected = ~vision_ok & fusion_ok
    introduced = vision_ok & ~fusion_ok
    by_class = []
    for ix, material in enumerate(classes):
        same = labels == ix
        gain = metrics['fusion']['recall'][ix] - metrics['vision']['recall'][ix]
        by_class.append([material, int(same.sum()), *(f"{metrics[key]['recall'][ix]:.2%}" for key in sources),
                         int((corrected & same).sum()), int((introduced & same).sum()), f'{gain * 100:+.2f}'])

    sections = ['# 材质识别对照', f"各模型使用同一测试集的 {len(rows)} 个样本，来自 "
                f"{len({r['sequence'] for r in rows})} 段录像。模型名称链接至各自的逐帧预测。",
                table(['模型', '答对 / 总数', '准确率', 'Macro-F1'], totals),
                '## 各材质的召回率',
                f"比较仅视觉和{names['fusion']}的逐帧预测。纠正数统计视觉判错、融合判对的样本。"
                '新增错误数统计视觉判对、融合判错的样本。',
                table(['材质', '样本数', *(names[k] for k in sources), '纠正数', '新增错误数',
                       '融合相对视觉的变化（百分点）'], by_class)]
    for key in alternatives:
        delta = metrics[key]['accuracy'] - metrics['fusion']['accuracy']
        sections.append(f"在相同测试帧上，{names[key]}相对{names['fusion']}的总体准确率变化为 "
                        f'{delta * 100:+.2f} 个百分点。')

    examples = []
    for label, mask in [('融合纠正', corrected), ('融合新增错误', introduced), ('视觉和融合均错', ~vision_ok & ~fusion_ok),
                        ('仅触觉模型判错', vision_ok & fusion_ok & (predictions['touch'] != labels))]:
        contacts = set()
        for index in np.flatnonzero(mask):
            row = rows[index]
            if row['contact'] in contacts:
                continue
            images = ' · '.join(link(caption, ROOT / row[field], args.output)
                                for caption, field in [('视觉图', 'vision'), ('触觉图', 'touch')])
            examples.append([label, row['official_frame'], classes[labels[index]],
                             *(classes[predictions[k][index]] for k in sources), images])
            contacts.add(row['contact'])
            if len(contacts) == 2:
                break
    sections.extend(['## 代表性样本',
                     table(['情况', '来源帧', '真实材质', *(names[k] for k in sources), '原图'], examples)
                     if examples else '仅视觉、仅触觉和主融合模型在这批测试帧上均判断正确。'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(args.output, '\n\n'.join(sections) + '\n')
    print(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in ('vision', 'touch', 'fusion'):
        parser.add_argument(f'--{mode}', type=Path, required=True, help=f'test.json for the {mode} run')
    parser.add_argument('--alternative', type=Path, action='append', default=[],
                        help='test.json for another fusion method (repeat for each additional method)')
    parser.add_argument('--data', type=Path, default=DATA, help='Prepared paired dataset')
    parser.add_argument('--output', type=Path, default=OUTPUTS / 'comparison.md')
    compare(parser.parse_args())
