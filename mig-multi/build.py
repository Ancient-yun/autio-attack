"""Plan or stage the multi-portrait D arm without launching any GPU jobs."""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PURE = HERE.parent / 'mig-pure'
MANIFEST = HERE.parent / 'mig-eval50' / 'clips.csv'
sys.path.insert(0, str(PURE))
from deploy import blob, digest, read, references, sha


def plan(count, manifest=MANIFEST):
    spec = read(PURE / 'protocol.json')
    if sha(manifest) != spec['manifest_sha256']['clips.csv']:
        raise ValueError('Manifest does not match P')
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        rows = {row['clip']: row for row in csv.DictReader(stream)}
    ids = sorted(rows)
    if not 1 <= count < len(ids) or ids != spec['ids']:
        raise ValueError(f'Expected 1 to {len(ids)-1} donor portraits per clip')
    donors = {}
    for k, row in rows.items():
        first = row['donor']
        if first == k or rows[first]['eval_png_sha256'] != row['donor_png_sha256']:
            raise ValueError(f'Invalid P donor for {k}')
        # Nested sets across counts. Keep the original P donor, then use a
        # seed-stable ordering independent of CSV order and worker assignment.
        others = sorted(set(ids) - {k, first}, key=lambda d: digest(f"42/{k}/{d}".encode()))
        donors[k] = [first] + others[:count-1]
        hashes = {rows[d]['eval_png_sha256'] for d in [k, *donors[k]]}
        if len(hashes) != count + 1:
            raise ValueError(f'Repeated or held-out portrait for {k}')

    spec.update(run=f'fb-multi-d{count}-early50-v1', arms=['D'], donors=donors,
                donor_count=count, host_prefix='jupyter-fb-multi-',
                pure_protocol_sha256=sha(PURE / 'protocol.json'),
                reduction='mean_per_donor_before_sign',
                comparison=dict(primary='Original WAV SyncNet P minus D, paired by clip.',
                                secondary='Matching SyncNet P minus D, SNR and STOI D minus P.',
                                scope='Same update count as P. D evaluates N donors per update.'))
    spec['bridge']['independent_score'] = 'Mean over the same donors for clean and final D, one state per block.'
    return spec


def build(spec, destination, refs):
    if sorted(refs) != spec['ids']:
        raise ValueError('Incomplete control references')
    for k, item in refs.items():
        d = spec['donors'][k][0]
        if item['donor'] != d or item['donor_sha'] != refs[d]['face_sha']:
            raise ValueError(f'Control donor mismatch for {k}')
    spec = dict(spec, face_hashes={k: item['face_sha'] for k, item in refs.items()})
    files = {'protocol.json': blob(spec), 'references.json': blob(refs),
             'clips.csv': MANIFEST.read_bytes()}
    sources = [PURE / name for name in ('fit_pure.py', 'archive.py', 'verify.py', 'setup.sh', 'worker.sh')]
    sources += [HERE / 'fit_multi.py', HERE / 'ensemble.py']
    sources += sorted(p for p in (PURE / 'runtime').iterdir() if p.suffix in ('.py', '.sh'))
    for path in sources:
        data = path.read_bytes().replace(b'\r\n', b'\n')
        if path.suffix == '.py':
            compile(data, path.name, 'exec')
        files[path.name] = data
    files['source_hashes.json'] = blob({key: digest(value) for key, value in files.items()})
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (destination / name).write_bytes(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--donors', type=int, default=4)
    parser.add_argument('--output', type=Path, help='Parent of a new run directory. Omit for a dry run.')
    parser.add_argument('--references', type=Path, help='Existing verified P references.json')
    args = parser.parse_args()
    spec = plan(args.donors)
    if args.output:
        refs = read(args.references) if args.references else references(spec)
        target = args.output / spec['run']
        build(spec, target, refs)
        print('Staged', target)
    else:
        k = spec['ids'][0]
        print(spec['run'], 'clips', len(spec['ids']), 'donor blocks', spec['blocks'] * args.donors,
              'gradient evaluations', len(spec['ids']) * args.donors * spec['updates'])
        print('Example held-out', k, 'donors', *spec['donors'][k])
