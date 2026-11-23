"""Read the recording-disjoint training or test examples from a prepared dataset."""
import json

SPLITS = ('train', 'test')


def load_split(data, split):
    if split not in SPLITS:
        raise ValueError(f'Unknown split {split!r}. Expected train or test.')
    rows = json.loads((data / 'samples.json').read_text())
    classes = json.loads((data / 'summary.json').read_text())['classes']
    if len(classes) != 5 or len(set(classes)) != 5:
        raise ValueError('Expected five distinct material classes.')
    if {r['split'] for r in rows} != set(SPLITS):
        raise ValueError('Expected a train/test dataset. Rebuild the prepared cache with scripts/prepare_pairs.py.')

    if len({r['official_frame'] for r in rows}) != len(rows):
        raise ValueError('Duplicate frame IDs in the prepared dataset.')
    recording_splits = {}
    labels = {name: set() for name in SPLITS}
    for row in rows:
        name, sequence = row['split'], row['sequence']
        if recording_splits.setdefault(sequence, name) != name:
            raise ValueError(f'Recording {sequence} occurs in both train and test.')
        labels[name].add(row['label'])
    expected = set(range(len(classes)))
    for name, observed in labels.items():
        if observed != expected:
            raise ValueError(f'Expected all five material classes in {name}.')
    return [row for row in rows if row['split'] == split], classes
