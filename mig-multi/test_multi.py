"""No network, model files or dataset required. Uses PyTorch on CPU."""
import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import MANIFEST, blob, build, plan, read, sha
from compare import paired
from ensemble import mean_gradient


class MultiTests(unittest.TestCase):
    def test_plan(self):
        with MANIFEST.open(encoding='utf-8-sig', newline='') as stream:
            rows = {row['clip']: row for row in csv.DictReader(stream)}
        one, four = plan(1), plan(4)
        self.assertEqual(four, plan(4))
        self.assertEqual(len(four['donors']), 50)
        for k, donors in four['donors'].items():
            self.assertEqual(one['donors'][k], [rows[k]['donor']])
            self.assertEqual(donors[:1], one['donors'][k])
            self.assertEqual(len({rows[d]['eval_png_sha256'] for d in [k, *donors]}), 5)
        for n in (0, -1, 50):
            with self.assertRaises(ValueError):
                plan(n)

    def test_staging(self):
        spec = plan(4)
        refs = {k: dict(donor=ds[0], donor_sha=ds[0], face_sha=k)
                for k, ds in spec['donors'].items()}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/spec['run']
            build(spec, run, refs)
            hashes = read(run/'source_hashes.json')
            for name in ('fit_multi.py', 'ensemble.py', 'render_dev.py', 'worker.sh',
                         'verify.py', 'bridge_runtime.py', 'sync_dev.sh'):
                self.assertIn(name, hashes)
            for name, digest in hashes.items():
                self.assertEqual(sha(run/name), digest)
            with self.assertRaises(FileExistsError):
                build(spec, run, refs)
            refs['0002']['donor'] = '0002'
            with self.assertRaises(ValueError):
                build(spec, run, refs)

    def test_sequential_matches_joint_autograd(self):
        delta = torch.tensor([.001, -.002], requires_grad=True)
        weights = {'A': [4., 1.], 'B': [-1., -3.], 'C': [-1., 1.]}
        sizes = {'A': 1, 'B': 7, 'C': 8}

        def evaluate(x, donor):
            return torch.dot(x, torch.tensor(weights[donor])) + x.square().sum(), sizes[donor]

        for donors in (['A'], list(weights), list(reversed(weights))):
            expected = torch.stack([evaluate(delta, d)[0] for d in donors]).mean()
            joint, = torch.autograd.grad(expected, delta)
            actual, stats = mean_gradient(delta, donors, evaluate)
            torch.testing.assert_close(actual, joint)
            self.assertAlmostEqual(stats['bridge'], expected.item())
            self.assertEqual(stats['valid_rows'], sum(sizes[d] for d in donors))
        # Two negative gradients on coordinate 0, but a positive average.
        self.assertGreater(actual[0], 0)
        self.assertIsNone(delta.grad)

    def test_invalid_gradient(self):
        for donors, value, n in [([], 1, 1), (['a', 'a'], 1, 1), (['a'], math.nan, 1),
                                 (['a'], 1, 0)]:
            with self.assertRaises(ValueError):
                mean_gradient(torch.zeros(3), donors, lambda x, _: (x.sum()*value, n))
        with self.assertRaises(ValueError):
            mean_gradient(torch.zeros(1), ['a'], lambda x, _: (x.sqrt().sum(), 1))

    def test_paired_metrics_and_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, d = Path(tmp)/'pure', Path(tmp)/'multi'
            self.fixture(p, 'P')
            self.fixture(d, 'D', sha(p/'protocol.json'))
            pair, = paired(p, d)
            self.assertEqual(pair['P_minus_D'], 1.)
            self.assertEqual(pair['D_minus_P_snr'], -2.)
            self.assertEqual(pair['D_minus_P_stoi'], .125)
            folder = d/'out'/'k'
            for name, change in [
                ('fit-config.json', dict(donors=['a','k'])),
                ('fit-config.json', dict(donor_hashes={'a':'A','b':'X'})),
                ('D/008.json', dict(donor_losses={'a':1.})),
                ('D/008.json', dict(bridge=4.)),
                ('D/008.json', dict(donor_rows={'a':0,'b':5})),
                ('D/008.json', dict(linf=.01)),
                ('D-render.json', dict(subject='b')),
            ]:
                file = folder/name
                old = read(file)
                file.write_bytes(blob({**old, **change}))
                with self.assertRaises(AssertionError):
                    list(paired(p, d))
                file.write_bytes(blob(old))

    @staticmethod
    def fixture(root, arm, pure_sha=None):
        folder = root/'out'/'k'
        target = folder/arm
        target.mkdir(parents=True)
        spec = plan(2)
        spec.update(ids=['k'], arms=[arm], donors={'k':['a','b']},
                    pure_protocol_sha256=pure_sha, face_hashes={'a':'A','b':'B'})
        ref = dict(clean='orig', vocal='voice', donor='a', donor_sha='A', frames=16,
                   initial_sha='init', clean_video='clean', archive='archive',
                   **{key: dict(M=2., H=3.) for key in ('sync','matching','snr','stoi')})

        def save(file, value):
            file.write_bytes(blob(value))

        save(root/'protocol.json', spec)
        save(root/'references.json', {'k':ref})
        schedule = [[0, 1+2*(i%4)] for i in range(50)]
        version = {'protocol.json':sha(root/'protocol.json'), 'clean':'orig', 'vocal':'voice', 'donor':'A'}
        cfg = dict(clip='k', arm=arm, donor='a', seed=42, updates=50, steps=40, frames=16,
                   blocks=1, schedule=schedule, kl=0, embedding=0, stft=0, alpha=.0002,
                   epsilon=.004, loss='flow_bridge_only', version=version, initial_sha='init')
        if arm=='D':
            cfg.update(donors=['a','b'], donor_hashes=spec['face_hashes'], reduction=spec['reduction'])
        save(folder/'fit-config.json', cfg)
        for i, (b,j) in enumerate(schedule, 1):
            step = dict(clip='k', arm=arm, update=i, block=b, index=j, timestep=999-25*j,
                        valid_rows=5, bridge=1., bridge_rms=.01, linf=.003)
            if arm=='D':
                step.update(donor_losses={'a':0.,'b':2.}, donor_rows={'a':3,'b':2})
            if i in (1,5,10,25,50):
                wav = target/f'{i:03d}.wav'
                wav.write_bytes(f'{arm}{i}'.encode())
                step['sha'] = sha(wav)
            save(target/f'{i:03d}.json', step)
        audio = step['sha']
        (target/'vocals.wav').write_bytes(b'vocals')
        voice = sha(target/'vocals.wav')
        save(target/'separation.json', dict(voice=voice))
        save(target/'result.json', dict(arm=arm, completed=50, sha=audio, probe=[1.], probe_clean=[0.]))
        movie = folder/(arm+'.mp4')
        movie.write_bytes(arm.encode())
        media = dict(video=sha(movie), audio=audio)
        save(folder/(arm+'-render.json'), dict(clip='k', subject='k', frames=16, seed=42,
                                               steps=40, voice=voice, **media))
        quality = dict(linf=.003, snr=30 if arm=='P' else 28, stoi=.75 if arm=='P' else .875, **media)
        save(folder/'quality.json', {'C':dict(audio='orig',video='clean'), arm:quality})
        sync = dict(confidence=3 if arm=='P' else 2, **media)
        save(folder/'syncnet.json', dict(original={arm:{**sync,'audio':'orig'}}, matching={arm:sync}))


if __name__ == '__main__':
    unittest.main()
