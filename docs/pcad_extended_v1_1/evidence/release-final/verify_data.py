"""Focused release artifact check; run with run_pcad.sh --model, no replay."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pcad_extended.grammar import parse, tokens_from_ids, pointer_selections, bank_name
from pcad_extended.model import GeometryEncoder, key_string
from pcad_extended.datum_frame import model_datum, source_geometry
from cadquery2crs.crs.geometry.selection import world_datum_geometry


class CompiledActions(Dataset):
    def __init__(self, root):
        self.root = root
        self.record = json.loads((root / 'supervision.json').read_text())
        self.actions = [*self.record['actions'], self.record['end']]

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, index):
        payload = self.actions[index]
        snapshot = json.loads((self.root / payload['snapshot']).read_text())
        return payload, snapshot


def identity(value):
    return value


def verify(root):
    dataset = CompiledActions(root)
    geometry = GeometryEncoder().eval()
    transform = dataset.record['normalization']['global']
    steps = []
    datums = []
    # Iterate through the actual PyTorch DataLoader, including terminal Native.
    with torch.no_grad():
        for payload, snapshot in DataLoader(dataset, batch_size=None, num_workers=0, collate_fn=identity):
            assert snapshot['global_transform'] == transform
            values = payload['value_ids']
            sidecar = payload['pointer_values']
            assert len(values) == len(sidecar)
            selections = pointer_selections(values, sidecar)
            _, events = parse(tokens_from_ids(values), selections, terminal=payload['operation'] == 'End')
            assert events == payload['pointer_targets']
            assert all(v == 'NA' for i, v in enumerate(sidecar) if i not in selections)
            embeddings = geometry(root / 'native', snapshot)
            for bank in snapshot['candidate_banks'].values():
                for key in bank:
                    vector = embeddings[key_string(key)]
                    assert vector.shape == (128,) and torch.isfinite(vector).all()
            for event in events:
                assert event['key'] in snapshot['candidate_banks'][bank_name(event['slot'], event['field'])]
            for row in snapshot['parameter_candidates']:
                key = row['key']
                assert key['kind'] == 'WORLD_DATUM'
                assert row['geometry'] == model_datum(key['owner'], transform)
                original = world_datum_geometry(key['owner'])
                restored = source_geometry(row['geometry'], transform)
                for field in ('origin', 'normal', 'x_axis', 'y_axis'):
                    np.testing.assert_allclose(list(restored[field].values()), list(original[field].values()), atol=1e-9, rtol=0)
            datums.extend(e['key'] for e in events if e['key']['kind'] == 'WORLD_DATUM')
            steps.append(dict(operation=payload['operation'], tokens=len(values), pointers=len(events), owners=len(snapshot['owners']), embeddings=len(embeddings)))
    if 'test__08219' in dataset.record['record_key']:
        assert datums == [dict(kind='WORLD_DATUM', owner='XY', local_index=0)]
        assert transform['center'][2] == .004
        assert steps[-1]['owners'] == 1
    arrays = 0
    for path in (root / 'native').glob('*.npz'):
        with np.load(path, allow_pickle=False) as packed:
            for name in packed.files:
                assert np.isfinite(packed[name]).all(), (path, name)
                arrays += 1
    return dict(record=str(root.resolve()), split=dataset.record['split'], normalization=dataset.record['normalization'], datums=datums, dataloader_steps=steps, finite_native_arrays=arrays, status='PASS')


if __name__ == '__main__':
    result = [verify(Path(arg)) for arg in sys.argv[1:]]
    print(json.dumps(result, indent=2))
