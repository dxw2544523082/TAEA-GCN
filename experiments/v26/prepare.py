"""Verify local source files and prepare only the 60 s stimulus portion, never edit legacy data."""
from pathlib import Path
import hashlib
import pickle
import os
import json
import numpy as np
import h5py

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / 'experiments/results/v2.6'
STIM = BASE / 'data_eeg_DEAP_A_v26_stim'
MEEG = BASE / 'data_eeg_MEEG_A/sub0.hdf'
GRAPH = BASE / 'num_chan_local_graph_fro.hdf'
ORDER = [0,1,16,17,2,3,19,20,18,4,5,21,22,6,23,24,8,9,27,26,11,10,15,28,29,12,30,13,14,31,7,25]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def prepare():
    STIM.mkdir(exist_ok=True)
    assert sorted(ORDER) == list(range(32))
    with h5py.File(GRAPH) as f:
        graph = f['data'][:].tolist()
        assert graph == [2,2,2,2,1,2,2,3,4,5,2,3,1,1]
    with h5py.File(MEEG) as f:
        a, b = f['data'][:], f['label'][:]
        assert a.shape == (20,14,1,32,800) and b.shape == (20,14)
        assert np.isfinite(a).all() and np.all(b==b[:, :1]) and set(np.unique(b))=={0,1}
    record = dict(graph=graph, meeg_sha256=sha(MEEG), graph_sha256=sha(GRAPH),
                  channel_indices=ORDER, fs=128, deap_samples=[384,8064], subjects=[])
    for sid in range(32):
        path = BASE / f'data_raw_DEAP/data_preprocessed_python/s{sid+1:02d}.dat'
        with path.open('rb') as f:
            raw = pickle.load(f, encoding='latin1')
        eeg = raw['data'][:, ORDER, :]
        arousal = raw['labels'][:,1]
        assert eeg.shape==(40,32,8064) and np.isfinite(eeg).all()
        assert arousal.shape==(40,) and np.all((arousal>=1)&(arousal<=9))
        labels = np.repeat((arousal>5).astype('int64')[:,None],15,axis=1)
        def windows(offset):
            return eeg[:,:,offset:offset+7680].reshape(40,32,15,512).transpose(0,2,1,3)[:,:,None]
        old = BASE / f'data_eeg_DEAP_A/sub{sid}.hdf'
        with h5py.File(old) as f:
            assert np.array_equal(f['label'][:],labels), sid
            offset0 = np.array_equal(f['data'][:],windows(0))
        data = windows(384).astype('float32')
        new = STIM / old.name
        if not new.exists():
            tmp = new.with_suffix('.tmp')
            with h5py.File(tmp,'w') as f:
                f['data'],f['label']=data,labels
                f.attrs.update(fs=128, source_start=384, source_stop=8064)
            os.replace(tmp,new)
        with h5py.File(new) as f:
            assert np.array_equal(f['data'][:], data) and np.array_equal(f['label'][:], labels)
        record['subjects'].append(dict(subject=sid, source=sha(path), legacy=sha(old),
            legacy_equals_first_7680=bool(offset0), prepared=sha(new), high_trials=int(labels[:,0].sum())))
        print(sid,offset0,flush=True)
    assert len({x['prepared'] for x in record['subjects']})==32
    save(OUT/'inputs.json',record)


if __name__ == '__main__':
    prepare()

