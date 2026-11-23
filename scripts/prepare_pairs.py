"""Build the image pairs for five-material classification from local Touch and Go recordings."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import groupby
import json
from pathlib import Path
import random
import tempfile
from typing import NamedTuple

import av
import cv2
from filelock import FileLock
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from material_data import SPLITS

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / '.cache/paired_frames'
FILES = {'vision': 'video.mp4', 'touch': 'gelsight.mp4'}
MATERIALS = {0: 'Concrete', 3: 'Wood', 4: 'Metal', 8: 'Synthetic Fabric', 15: 'Rock'}
DEFAULT_CAPS = (202, 23)
CACHE_MARKER = '.paired_frames_cache'


class Contact(NamedTuple):
    sequence: str
    source_label: int
    first: int
    last: int
    splits: tuple

    @property
    def frames(self):
        return self.first, (self.first + self.last) // 2, self.last


def find_file(root, name):
    matches = sorted(root.rglob(name))
    if len(matches) > 1:
        raise ValueError(f'Multiple copies of {name} under {root}. Specify a single dataset with --data.')
    return matches[0] if matches else None


def read_labels(path, sequences):
    values = defaultdict(dict)
    with path.open(encoding='utf-8-sig') as annotations:
        for line_number, line in enumerate(annotations, 1):
            if not line.strip():
                continue
            try:
                key, label = line.strip().rsplit(',', 1)
                sequence, frame = Path(key).parts[-2:]
                if sequence not in sequences:
                    continue
                index, label = int(Path(frame).stem), int(label)
                old = values[sequence].setdefault(index, label)
                if old != label or index < 0:
                    raise ValueError
            except ValueError:
                raise ValueError(f'Invalid frame annotation in {path} at line {line_number}') from None
    return values


def read_contacts(raw):
    if not raw.is_dir():
        raise ValueError(f'Raw data directory does not exist: {raw}')
    recordings = {}
    for video in sorted(raw.rglob(FILES['vision'])):
        folder = video.parent
        if not (folder / FILES['touch']).is_file():
            continue
        if folder.name in recordings:
            raise ValueError(f'Duplicate recording {folder.name} under {raw}. Select one dataset with --data.')
        recordings[folder.name] = folder
    if not recordings:
        raise ValueError(f'No paired recordings found under {raw}. Extract video.mp4 and gelsight.mp4 '
                         'into the same original recording directory.')
    labels_path = find_file(raw, 'label.txt')
    if not labels_path:
        raise ValueError(f'Missing original label.txt under {raw}.')
    train_file, test_file = (find_file(raw, f'{name}.txt') for name in ('train', 'test'))
    if bool(train_file) != bool(test_file):
        raise ValueError('Supply both official train.txt and test.txt to use the official split.')
    labels = read_labels(labels_path, recordings)
    train = read_labels(train_file, recordings) if train_file else {}
    test = read_labels(test_file, recordings) if test_file else {}
    contacts = []
    for seq, annotations in sorted(labels.items()):
        train_frames, test_frames = train.get(seq, {}), test.get(seq, {})
        if train_frames.keys() & test_frames.keys():
            raise ValueError(f'Official train.txt and test.txt overlap in recording {seq}.')
        for frame_labels in (train_frames, test_frames):
            if any(annotations.get(i) != material for i, material in frame_labels.items()):
                raise ValueError(f'Official split labels disagree with label.txt in {seq}.')
        # A gap or a material change ends a contact. Keep only complete annotated runs.
        def run_key(item):
            offset, frame = item
            return frame - offset, annotations[frame]
        for (_, material), group in groupby(enumerate(sorted(annotations)), key=run_key):
            frames = [frame for _, frame in group]
            if material not in MATERIALS or len(frames) < 3:
                continue
            splits = SPLITS
            if train_file:
                if all(i in train_frames for i in frames):
                    splits = ('train',)
                elif all(i in test_frames for i in frames):
                    splits = ('test',)
                else:
                    continue
            contacts.append(Contact(seq, material, frames[0], frames[-1], splits))
    return recordings, contacts, bool(train_file)


def select_contacts(contacts, caps, seed):
    sequences = sorted({c.sequence for c in contacts})
    sequence_index = {name: i for i, name in enumerate(sequences)}
    material_index = {source: i for i, source in enumerate(MATERIALS)}
    counts = np.zeros((len(sequences), len(SPLITS), len(MATERIALS)), dtype=int)
    for contact in contacts:
        for split in contact.splits:
            counts[sequence_index[contact.sequence], SPLITS.index(split),
                   material_index[contact.source_label]] += 1
    details = []
    for k, name in enumerate(MATERIALS.values()):
        per_split = np.count_nonzero(counts[:, :, k], axis=0)
        distinct = np.count_nonzero(counts[:, :, k].sum(axis=1))
        if distinct < len(SPLITS) or min(per_split) == 0:
            details.append(f'{name}: {distinct} distinct recordings '
                           f'(train/test candidates {"/".join(map(str, per_split))})')
    if details:
        raise ValueError('Insufficient raw recordings for disjoint five-class splits. '
                         'Add original paired recordings and matching labels. ' + '; '.join(details))

    # Binary variables assign each recording to one split. Continuous variables count
    # available contacts up to the requested cap, with a minimum of one per material/split.
    n = len(sequences)
    sizes = np.repeat(caps, len(MATERIALS))
    groups = len(sizes)
    n_splits = len(SPLITS)
    num_binary = n * n_splits
    constraints = lil_matrix((n + groups, num_binary + groups))
    for i in range(n):
        constraints[i, i * n_splits:(i + 1) * n_splits] = 1
    for j in range(groups):
        sp, material = divmod(j, len(MATERIALS))
        constraints[n + j, sp:num_binary:n_splits] = -counts[:, sp, material]
        constraints[n + j, num_binary + j] = 1
    rng = random.Random(seed)
    # Prefer the seeded proportional split when multiple assignments attain the same caps.
    preferences = rng.choices(range(n_splits), weights=caps, k=n)
    penalty = np.array([int(preferences[i] != sp) + rng.random() / (n + 1)
                        for i in range(n) for sp in range(n_splits)]) / ((n + 1) * max(caps) * 4)
    solution = milp(np.r_[penalty, -1 / sizes],
                    integrality=np.r_[np.ones(num_binary), np.zeros(groups)],
                    bounds=Bounds(np.r_[np.zeros(num_binary), np.ones(groups)],
                                  np.r_[np.ones(num_binary), sizes]),
                    constraints=LinearConstraint(constraints.tocsr(), np.r_[np.ones(n), np.full(groups, -np.inf)],
                                                 np.r_[np.ones(n), np.zeros(groups)]),
                    options={'time_limit': 60})
    if solution.x is None:
        raise ValueError(f'Could not assign whole recordings to all five classes in train and test. '
                         f'Add recordings for the scarce materials. Solver: {solution.message}')
    chosen_splits = solution.x[:num_binary].reshape(n, n_splits).argmax(axis=1)
    assignments = {name: SPLITS[index] for name, index in zip(sequences, chosen_splits)}
    selected = defaultdict(list)
    for sp, cap in zip(SPLITS, caps):
        for material in MATERIALS:
            buckets = defaultdict(list)
            for c in contacts:
                if c.source_label == material and assignments[c.sequence] == sp and sp in c.splits:
                    buckets[c.sequence].append(c)
            if not buckets:
                raise ValueError(f'No {MATERIALS[material]} contacts available for {sp}.')
            # Draw from different recordings before taking another contact from the same one.
            names = sorted(buckets)
            rng.shuffle(names)
            for name in names:
                rng.shuffle(buckets[name])
            picked = 0
            while names and picked < cap:
                for name in names:
                    selected[name].append((sp, buckets[name].pop()))
                    picked += 1
                    if picked == cap:
                        break
                names = [name for name in names if buckets[name]]
    return selected


def extract(video_path, indices, folder, suffix):
    def write_frame(index, frame):
        target = folder / f'{index:010d}_{suffix}.jpg'
        if not cv2.imwrite(str(target), frame.to_ndarray(format='bgr24'), [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise ValueError(f'Failed to save frame {index} of {video_path}')
    with av.open(str(video_path)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        ticks = 1 / (stream.average_rate * stream.time_base) if stream.average_rate else None
        if ticks and ticks.denominator == 1 and stream.duration == stream.frames * ticks:
            origin = stream.start_time or 0
            for i in indices:
                target = int(origin + i * ticks)
                video.seek(target, stream=stream)
                for frame in video.decode(stream):
                    if frame.pts == target:
                        write_frame(i, frame)
                        break
                    if frame.pts is not None and frame.pts > target:
                        raise ValueError(f'Missing frame {i} of {video_path}')
                else:
                    raise ValueError(f'Could not decode frame {i} of {video_path}')
        else:
            # Frame-number annotations also work for streams without a regular timestamp grid.
            wanted = set(indices)
            for i, frame in enumerate(video.decode(stream)):
                if i in wanted:
                    write_frame(i, frame)
                    wanted.remove(i)
                if not wanted:
                    break
            if wanted:
                raise ValueError(f'Missing frame {min(wanted)} of {video_path}')


def build_recording(seq, selected, source, stage, output):
    directory = stage / seq
    directory.mkdir()
    indices = sorted(i for _, contact in selected for i in contact.frames)
    for field, filename in FILES.items():
        extract(source / filename, indices, directory, field)
    times = []
    time_paths = [source / f'time{i}.npy' for i in (1, 2)]
    if all(p.is_file() for p in time_paths):
        times = [np.load(p, allow_pickle=False).reshape(-1) for p in time_paths]
        if min(map(len, times)) <= indices[-1]:
            raise ValueError(f'Timestamp arrays are too short for recording {seq}')
    rows = []
    base = output.relative_to(ROOT) if output.is_relative_to(ROOT) else output
    for split, c in selected:
        for i in c.frames:
            row = dict(id=f'{seq}_{i:010d}', sequence=seq, contact=f'{seq}_{c.first}_{c.last}',
                       label=list(MATERIALS).index(c.source_label), source_label=c.source_label,
                       material=MATERIALS[c.source_label], split=split, official_frame=f'{seq}/{i:010d}.jpg',
                       vision_frame=i, touch_frame=i)
            if times:
                delta = float(abs(float(times[0][i]) - float(times[1][i])))
                if not np.isfinite(delta):
                    raise ValueError(f'Invalid timestamp in {seq} frame {i}')
                row['time_error_seconds'] = delta
            for field in FILES:
                filename = f'{i:010d}_{field}.jpg'
                row[field] = str(base / seq / filename)
                row[f'{field}_sha256'] = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
            rows.append(row)
    return rows


def build(raw, output, caps, seed, workers):
    raw, output = raw.resolve(), output.resolve()
    if raw.is_relative_to(output) or output.is_relative_to(raw) or ROOT.is_relative_to(output):
        raise ValueError('The output cache must be separate from the raw data and project root.')
    recordings, contacts, official = read_contacts(raw)
    selected = select_contacts(contacts, caps, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + '.lock'), tempfile.TemporaryDirectory(dir=output.parent) as temp:
        if output.exists() and not (output / CACHE_MARKER).is_file():
            if not output.is_dir() or any(output.iterdir()):
                raise ValueError(f'Refusing to replace unrelated files in {output}. Choose an empty --output.')
        stage = Path(temp) / 'new'
        stage.mkdir()
        def process(seq):
            return build_recording(seq, selected[seq], recordings[seq], stage, output)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = [row for batch in pool.map(process, sorted(selected)) for row in batch]
        rows.sort(key=lambda r: (SPLITS.index(r['split']), r['sequence'], r['vision_frame']))
        summary = dict(classes=list(MATERIALS.values()), source_label_ids=list(MATERIALS),
                       pairs=len(rows), contacts=len(rows) // 3, seed=seed,
                       source='Local Touch and Go recordings and label.txt', split_unit='recording',
                       split_source='official train.txt/test.txt' if official else 'local recording split',
                       contact_caps_per_class=dict(zip(SPLITS, caps)),
                       split_counts=dict(Counter(r['split'] for r in rows)),
                       class_counts={sp: dict(Counter(r['material'] for r in rows if r['split'] == sp))
                                     for sp in SPLITS})
        for sp in SPLITS:
            summary[f'{sp}_sequences'] = sorted({r['sequence'] for r in rows if r['split'] == sp})
        errors = [r['time_error_seconds'] for r in rows if 'time_error_seconds' in r]
        summary['max_alignment_error_ms'] = max(errors) * 1000 if errors else None
        (stage / 'samples.json').write_text(json.dumps(rows, indent=2) + '\n')
        (stage / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        (stage / CACHE_MARKER).touch()
        previous = Path(temp) / 'previous'
        if output.exists():
            output.rename(previous)
        try:
            stage.rename(output)
        except OSError:
            if previous.exists():
                previous.rename(output)
            raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data', help='extracted original dataset')
    parser.add_argument('--output', type=Path, default=OUTPUT, help='generated cache directory')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4)
    for sp, cap in zip(SPLITS, DEFAULT_CAPS):
        parser.add_argument(f'--{sp}-contacts', type=int, default=cap, help=f'maximum {sp} contacts per class')
    args = parser.parse_args()
    caps = [getattr(args, f'{sp}_contacts') for sp in SPLITS]
    if min(caps + [args.workers]) <= 0:
        parser.error('Contact limits and worker count must be positive.')
    try:
        summary = build(args.data, args.output, caps, args.seed, args.workers)
    except (ValueError, OSError) as error:
        parser.exit(1, f'{error}\n')
    print(f"{summary['pairs']} pairs in {args.output} ({summary['split_counts']})")


if __name__ == '__main__':
    main()
