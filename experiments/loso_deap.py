"""Controlled DEAP-A subject-wise LOSO runner.

The runner is deliberately separate from the legacy ``experiments/loso.py``.
It uses fit-subject statistics only, writes a hashed global LOSO manifest before
training, and supports a one-subject smoke run without pretending it is a full
32-subject evaluation.
"""

# Dynamic repository imports are intentional; see pilot_bandattn.py.
# ruff: noqa: E402, I001

import argparse
import contextlib
import json
import os
import random
import sys
import time

import h5py
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_argv = sys.argv
sys.argv = _argv[:1]
from experiments.deap_adapter import inspect_deap_folder, load_subjects  # noqa: E402
from experiments.loso_manifest import make_loso_manifest, write_loso_manifest  # noqa: E402
from experiments.pilot_bandattn import build_model, make_loaders, run_epoch  # noqa: E402
from experiments.pilot_preprocessing import (  # noqa: E402
    apply_channelwise_zscore, fit_channelwise_zscore,
)
sys.argv = _argv

VARIANTS = ['AT-DGNN', 'BandAttn (static)', 'BandAttn (adaptive)']


def _write_json(path, payload):
    temp = f'{path}.tmp'
    try:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(temp, 'w', encoding='utf-8', newline='\n') as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except (OSError, TypeError, ValueError) as exc:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise RuntimeError(f'cannot write result JSON: {path}') from exc


def _flatten(subjects, ids):
    data_parts = [subjects[index][0].reshape(-1, *subjects[index][0].shape[2:])
                  for index in ids]
    label_parts = [subjects[index][1].reshape(-1) for index in ids]
    return np.concatenate(data_parts, axis=0), np.concatenate(label_parts, axis=0)


def _prepare_fold(subjects, fold):
    fit_ids = [int(value) for value in fold['fit_subjects']]
    val_ids = [int(value) for value in fold['val_subjects']]
    test_ids = [int(value) for value in fold['test_subjects']]
    fit_x, fit_y = _flatten(subjects, fit_ids)
    stats = fit_channelwise_zscore(fit_x)
    train_x = apply_channelwise_zscore(fit_x, stats)
    del fit_x
    val_raw, val_y = _flatten(subjects, val_ids)
    test_raw, test_y = _flatten(subjects, test_ids)
    val_x = apply_channelwise_zscore(val_raw, stats)
    test_x = apply_channelwise_zscore(test_raw, stats)
    return {
        'train': (torch.from_numpy(train_x).float(), torch.from_numpy(fit_y).long()),
        'val': (torch.from_numpy(val_x).float(), torch.from_numpy(val_y).long()),
        'test': (torch.from_numpy(test_x).float(), torch.from_numpy(test_y).long()),
        'fit_subjects': fit_ids,
        'val_subjects': val_ids,
        'test_subjects': test_ids,
    }


def _run_fold(name, fold_data, args, idx_graph, device):
    train_x, train_y = fold_data['train']
    val_x, val_y = fold_data['val']
    test_x, test_y = fold_data['test']
    generator = torch.Generator().manual_seed(args.seed + fold_data['test_subjects'][0])
    pin = device.type == 'cuda'
    train_loader = make_loaders(train_x, train_y, args.batch_size, generator, pin)
    val_loader = make_loaders(val_x, val_y, args.batch_size, generator, pin)
    test_loader = make_loaders(test_x, test_y, args.batch_size, generator, pin)

    torch.manual_seed(args.seed + fold_data['test_subjects'][0])
    np.random.seed(args.seed + fold_data['test_subjects'][0])
    random.seed(args.seed + fold_data['test_subjects'][0])
    model = build_model(name, args, idx_graph).to(device)
    n_params = int(sum(parameter.numel() for parameter in model.parameters()
                        if parameter.requires_grad))
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val, best_state = -1.0, None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        run_epoch(train_loader, model, loss_fn, optimizer, device=device)
        _, val_pred, val_actual = run_epoch(val_loader, model, loss_fn, device=device)
        val_acc = accuracy_score(val_actual, val_pred)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {key: value.detach().clone()
                          for key, value in model.state_dict().items()}
        if epoch == 1 or epoch == args.epochs or epoch % 10 == 0:
            print(f'      [{name}] subject={fold_data["test_subjects"][0]} '
                  f'epoch={epoch}/{args.epochs} val_acc={val_acc:.4f}', flush=True)

    if best_state is None:
        raise RuntimeError('No validation checkpoint was recorded.')
    _, test_pred, test_actual = run_epoch(test_loader, model, loss_fn, device=device)
    final_acc = accuracy_score(test_actual, test_pred)
    final_f1 = f1_score(test_actual, test_pred, average='macro')
    model.load_state_dict(best_state)
    _, selected_pred, selected_actual = run_epoch(test_loader, model, loss_fn, device=device)
    selected_acc = accuracy_score(selected_actual, selected_pred)
    elapsed = time.time() - t0
    print(f'    [{name}] test_subject={fold_data["test_subjects"][0]} '
          f'final_acc={final_acc:.4f} best_val_acc={selected_acc:.4f} '
          f'f1={final_f1:.4f} ({elapsed:.1f}s)', flush=True)
    return {
        'test_subject': fold_data['test_subjects'][0],
        'fit_subjects': fold_data['fit_subjects'],
        'val_subjects': fold_data['val_subjects'],
        'final_acc': float(final_acc),
        'selected_acc': float(selected_acc),
        'final_f1': float(final_f1),
        'seconds': float(elapsed),
        'params': n_params,
    }


def _summarize(name, rows):
    acc = [row['final_acc'] for row in rows]
    f1 = [row['final_f1'] for row in rows]
    selected = [row['selected_acc'] for row in rows]
    return {
        'variant': name,
        'params': rows[0]['params'],
        'acc_mean': float(np.mean(acc)),
        'acc_std': float(np.std(acc)),
        'f1_mean': float(np.mean(f1)),
        'f1_std': float(np.std(f1)),
        'vsel_acc_mean': float(np.mean(selected)),
        'vsel_acc_std': float(np.std(selected)),
        'seconds': float(sum(row['seconds'] for row in rows)),
        'fold_acc': [float(value) for value in acc],
        'fold_f1': [float(value) for value in f1],
        'fold_subject_ids': [int(row['test_subject']) for row in rows],
        'fold_details': rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-folder', default='data_eeg_DEAP_A')
    parser.add_argument('--label-id', default='arousal', choices=['arousal'])
    parser.add_argument('--expected-subjects', type=int, default=32)
    parser.add_argument('--test-subject', type=int, default=-1,
                        help='one held-out subject for smoke; -1 executes all subjects')
    parser.add_argument('--val-subjects', type=int, default=2)
    parser.add_argument('--input-shape', default='1,32,512')
    parser.add_argument('--target-rate', type=int, default=128)
    parser.add_argument('--num-class', type=int, default=2)
    parser.add_argument('--T', type=int, default=64)
    parser.add_argument('--hidden', type=int, default=32)
    parser.add_argument('--pool', type=int, default=16)
    parser.add_argument('--pool-step-rate', type=float, default=0.25)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--graph-type', default='fro')
    parser.add_argument('--band-kind', default='fft', choices=['fft', 'fir'])
    parser.add_argument('--band-fuse', default='residual', choices=['residual', 'replace'])
    parser.add_argument('--band-numtaps', type=int, default=129)
    parser.add_argument('--band-hidden', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--variants', nargs='*', default=VARIANTS)
    parser.add_argument('--out', default='experiments/results/deap_loso_smoke_seed3407.json')
    parser.add_argument('--manifest-out', default='')
    args = parser.parse_args()

    args.input_shape = tuple(int(value) for value in args.input_shape.split(','))
    report = inspect_deap_folder(args.data_folder, args.expected_subjects, args.label_id)
    subject_ids = [int(item['subject_id']) for item in report['subjects']]
    run_subjects = subject_ids if args.test_subject < 0 else [args.test_subject]
    if not set(run_subjects).issubset(subject_ids):
        raise ValueError(f'test subject outside dataset: {run_subjects}')
    if not set(args.variants).issubset(set(VARIANTS)) or not args.variants:
        raise ValueError(f'variants must be selected from {VARIANTS}')

    protocol = {
        'script': 'experiments/loso_deap.py',
        'dataset_id': 'DEAP_A',
        'label_id': args.label_id,
        'unit_level': 'subject',
        'normalization': 'channelwise_stats_fit_on_fit_subjects_only',
        'validation': 'subject-level fixed validation subjects per fold',
        'checkpoint_selection_policy': 'validation_subjects_only_fixed_budget',
        'epochs': args.epochs,
        'variants': list(args.variants),
        'target_rate': args.target_rate,
        'input_shape': list(args.input_shape),
        'val_subjects': args.val_subjects,
    }
    manifest = make_loso_manifest(
        dataset_id='DEAP_A', label_id=args.label_id, seed=args.seed,
        subject_ids=subject_ids, val_subjects=args.val_subjects,
        test_subject_ids=run_subjects, protocol=protocol)
    manifest_out = args.manifest_out or f'{os.path.splitext(args.out)[0]}.manifest.json'
    split_hash = write_loso_manifest(manifest_out, manifest)
    print(f'>>> DEAP-A subjects={len(subject_ids)} run_folds={len(manifest["folds"])} '
          f'epochs={args.epochs} device={args.device}', flush=True)
    print(f'>>> manifest={manifest_out} split_hash={split_hash}', flush=True)

    use_cuda = args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())
    device = torch.device('cuda' if use_cuda else 'cpu')
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f'>>> resolved_device={device}', flush=True)
    subjects = load_subjects(args.data_folder, subject_ids)
    with h5py.File(f'num_chan_local_graph_{args.graph_type}.hdf', 'r') as handle:
        idx_graph = list(np.array(handle['data']))

    rows_by_variant = {name: [] for name in args.variants}
    for fold in manifest['folds']:
        fold_data = _prepare_fold(subjects, fold)
        for name in args.variants:
            print(f'\n=== LOSO fold {fold["fold"]}: {name} ===', flush=True)
            rows_by_variant[name].append(_run_fold(name, fold_data, args, idx_graph, device))
        del fold_data

    results = [_summarize(name, rows) for name, rows in rows_by_variant.items()]
    result_protocol = {
        **protocol,
        'seed': args.seed,
        'split_hash': split_hash,
        'protocol_hash': manifest['protocol_hash'],
        'manifest_file': os.path.relpath(manifest_out).replace(os.sep, '/'),
        'checkpoint_selection_policy': 'validation_subjects_only_fixed_budget',
        'executed_test_subjects': run_subjects,
        'folds_run': len(manifest['folds']),
        'complete_loso': len(manifest['folds']) == len(subject_ids),
        'device': str(device),
    }
    _write_json(args.out, {'protocol': result_protocol, 'results': results})
    print('\n=== DEAP LOSO SUMMARY ===')
    for row in results:
        print(f'{row["variant"]:24s} ACC={row["acc_mean"] * 100:.2f}±{row["acc_std"] * 100:.2f}% '
              f'F1={row["f1_mean"] * 100:.2f}±{row["f1_std"] * 100:.2f}%')
    print(f'saved -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
