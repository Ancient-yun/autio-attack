"""D arm. Optimize one waveform over several independently cached portraits."""
import math
import sys
from types import SimpleNamespace

import torch

from devlib import SPEC, read, sha, slots, where
from ensemble import mean_gradient
from fit_pure import Pure
from render_dev import INDICES, face, validate_gpu


class Multi(Pure):
    arm = 'D'

    def extra_metadata(self):
        return dict(donors=self.donors, donor_hashes=self.hashes, reduction=SPEC['reduction'])

    @torch.no_grad()
    def cache_blocks(self, row):
        self.donors = SPEC['donors'][self.clip]
        assert len(set(self.donors)) == len(self.donors) == SPEC['donor_count']
        assert self.clip not in self.donors and self.donors[0] == row['donor']
        refs = read('references.json')
        self.hashes, self.targets = {}, {}
        for subject in self.donors:
            folder = self.out/'cache'/subject
            info = read(folder/'donor-render.json')
            assert info['subject'] == subject and info['clip'] == self.clip
            assert info['audio'] == refs[self.clip]['clean'] and info['voice'] == refs[self.clip]['vocal']
            assert info['seed'] == 42 and info['steps'] == 40 and info['frames'] == self.frames
            portrait = self.donor if subject == row['donor'] else face(subject)
            self.hashes[subject] = sha(f'prep/{subject}/face.safetensors')
            assert self.hashes[subject] == refs[subject]['face_sha']
            region = portrait['mask_2_0'].reshape(64, 64).cuda() >= .5
            assert 0 < region.sum() < 4096
            for b in range(self.blocks):
                data = self.load_block(folder/f'{b:02d}.pt', subject, region, b)
                fb = data['fb']
                # Retain only the mask and endpoint rows. Stream the large
                # attention banks and DDIM states from disk one block at a time.
                self.targets[subject, b] = SimpleNamespace(
                    solution=SimpleNamespace(active_mask=fb.solution.active_mask),
                    clean_rows=fb.clean_rows, erased_rows=fb.erased_rows)
                del data, fb

    def evaluate(self, delta, subject, b, j):
        path = self.out/'cache'/subject/f'{b:02d}.pt'
        data = self.read_block(path, subject, b)
        data['fb'] = target = self.targets[subject, b]
        return self.loss(delta, b, j, data), target.clean_rows.shape[0]

    def gradient(self, delta, b, j):
        gradient, metrics = mean_gradient(
            delta, self.donors, lambda x, subject: self.evaluate(x, subject, b, j))
        # read_block verifies the actual recorded timestep for every donor.
        metrics['timestep'] = 999 - 25*j
        return gradient, metrics

    @torch.no_grad()
    def probe(self, delta):
        return [math.fsum(self.evaluate(delta, subject, b, j)[0].item()
                          for subject in self.donors) / len(self.donors)
                for b, j in self.probes]


if __name__ == '__main__':
    k = sys.argv[1]
    assert k in slots[where()] and SPEC['arms'] == ['D']
    assert tuple(SPEC['bridge']['ddim_indices_zero_based']) == INDICES == (1,3,5,7)
    assert SPEC['reduction'] == 'mean_per_donor_before_sign'
    validate_gpu()
    Multi(k).optimize()
