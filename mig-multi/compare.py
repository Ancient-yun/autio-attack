"""Revalidate matching P and D outputs before emitting paired per-clip metrics."""
import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'mig-pure'))
from verify import read, sha, validate


def paired(pure, multi):
    if not __debug__:
        raise RuntimeError('Validation requires Python assertions')
    p, d = (read(root/'protocol.json') for root in (pure, multi))
    hp, hd = (sha(root/'protocol.json') for root in (pure, multi))
    if p['arms'] != ['P'] or d['arms'] != ['D'] or hp != d['pure_protocol_sha256']:
        raise ValueError('Expected the original P protocol and a matching D protocol')
    for key in ('ids', 'manifest_sha256', 'seed', 'updates', 'pgd', 'hallo'):
        if p[key] != d[key]:
            raise ValueError(f'Protocol mismatch: {key}')
    refs = read(pure/'references.json')
    if refs != read(multi/'references.json'):
        raise ValueError('Different archived controls')
    for k in p['ids']:
        left = validate(pure/'out'/k, k, refs[k], p, hp)
        right = validate(multi/'out'/k, k, refs[k], d, hd)
        yield dict(clip=k, donors=' '.join(right['donors']),
                   P_minus_D=left['sync']['P'] - right['sync']['D'],
                   P_minus_D_matching=left['matching']['P'] - right['matching']['D'],
                   D_minus_P_snr=right['snr']['D'] - left['snr']['P'],
                   D_minus_P_stoi=right['stoi']['D'] - left['stoi']['P'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pure', type=Path)
    parser.add_argument('multi', type=Path)
    parser.add_argument('csv', type=Path)
    args = parser.parse_args()
    records = list(paired(args.pure, args.multi))
    with args.csv.open('x', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print('Verified pairs:', len(records))
    for key in list(records[0])[2:]:
        print(key, 'mean', statistics.fmean(row[key] for row in records))
