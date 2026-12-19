"""CPU-only protocol and collector checks using disposable, non-media fixtures."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from deploy import D, HERE, read, sha, blob
from verify import validate


class PureRun(unittest.TestCase):
    @unittest.skipUnless((D/'deployed.ok').exists(), 'No local deployment receipt')
    def test_deployed_files(self):
        for name, h in read(D/'source_hashes.json').items():
            self.assertEqual(sha(D/name),h)
        self.assertEqual(sha(D/'source.tgz'),(D/'deployed.ok').read_text())
        self.assertEqual(sha(D/'fit_pure.py'),sha(HERE/'fit_pure.py'))

    def test_pure_sources(self):
        for name in ('fit_pure.py','runtime/bridge_runtime.py'):
            code=(HERE/name).read_text(encoding='utf-8')
            self.assertNotRegex(code,r'mute_core|prepare_mute|base_gradient|spectral\(|import mute')
        cfg=read(HERE/'protocol.json')
        self.assertEqual(cfg['loss'],'flow_bridge_only')
        for key in ('phase_kl_weight','phase_embed_weight','stft_weight'):
            self.assertEqual(cfg['pgd'][key],0)
        self.assertEqual(cfg['updates'],50)
        self.assertEqual(cfg['hallo']['ddim_steps'],40)
        self.assertEqual(cfg['prior_protocol_sha256'],sha(HERE.parent/'mig-eval50/protocol.json'))

    def test_schedule(self):
        spec=read(HERE/'protocol.json')
        js=spec['bridge']['ddim_indices_zero_based']
        self.assertEqual(js,[1,3,5,7])
        self.assertEqual(sorted(sum(spec['slots'].values(),[])),spec['ids'])
        manifest=HERE.parent/'mig-eval50/clips.csv'
        self.assertEqual(sha(manifest),spec['manifest_sha256']['clips.csv'])
        with manifest.open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),50)
        self.assertEqual(sum(int(x['blocks16']) for x in rows),404)
        for row in rows:
            n=int(row['blocks16'])
            plan=[(i%n,js[(i//n+i%n)%4]) for i in range(50)]
            self.assertEqual({b for b,j in plan},set(range(n)))
            self.assertEqual({j for b,j in plan},set(js))

    def test_verify_and_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            (folder/'P').mkdir()
            def write(f,o):
                (folder/f).write_bytes(blob(o))
            spec=read(HERE/'protocol.json')
            indices=[1,3,5,7]
            clip='test'
            ref=dict(clean='orig',vocal='voc',donor='face',donor_sha='bank',clean_video='cvideo',
                     initial_sha='init',frames=80,archive='arch',sync=dict(M=3,H=2),
                     matching=dict(M=2,H=3),snr=dict(M=30,H=29),stoi=dict(M=.875,H=.75))
            schedule=[[i%5,indices[(i//5+i%5)%4]] for i in range(50)]
            cfg=dict(clip=clip,arm='P',updates=50,seed=42,loss='flow_bridge_only',kl=0,embedding=0,stft=0,
                     alpha=.0002,epsilon=.004,steps=40,blocks=5,schedule=schedule,initial_sha='init',
                     frames=80,donor='face',version={'protocol.json':'v','clean':'orig','vocal':'voc','donor':'bank'})
            write('fit-config.json',cfg)
            for step,(b,j) in enumerate(schedule,1):
                info=dict(clip=clip,arm='P',update=step,block=b,index=j,timestep=999-25*j,
                          bridge=1.,bridge_rms=.01,valid_rows=3,linf=.003999)
                if step in [1,5,10,25,50]:
                    w=folder/'P'/f'{step:03d}.wav'
                    w.write_bytes(str(step).encode())
                    info['sha']=sha(w)
                write(f'P/{step:03d}.json',info)
            a=info['sha']
            (folder/'P.mp4').write_bytes(b'video fixture')
            v=sha(folder/'P.mp4')
            (folder/'P'/'vocals.wav').write_bytes(b'vocal fixture')
            voc=sha(folder/'P'/'vocals.wav')
            write('P/separation.json',dict(voice=voc))
            write('P/result.json',dict(arm='P',completed=50,sha=a,probe=[1.]*5,probe_clean=[2.]*5))
            write('P-render.json',dict(audio=a,voice=voc,video=v,clip=clip,subject=clip,steps=40,seed=42,frames=80))
            write('quality.json',dict(C=dict(audio='orig',video='cvideo'),P=dict(linf=.003999,audio=a,video=v,snr=31,stoi=.75)))
            write('syncnet.json',dict(original=dict(P=dict(confidence=1.,video=v,audio='orig')),
                                      matching=dict(P=dict(confidence=2.,video=v,audio=a))))
            def check():
                return validate(folder,clip,ref,spec,'v')
            result=check()
            self.assertEqual(result['M_minus_P'],2)
            self.assertEqual(result['H_minus_P_matching'],1)
            self.assertEqual(result['P_minus_H_snr'],2)
            self.assertEqual(result['P_minus_M_stoi'],-.125)
            for change in [dict(index=24),dict(base=1.),dict(bridge_rms=0),dict(timestep=200),dict(linf=.005)]:
                write('P/050.json',{**info,**change})
                with self.assertRaises(AssertionError):
                    check()
            write('P/050.json',info)
            write('fit-config.json',{**cfg,'stft':5})
            with self.assertRaises(AssertionError):
                check()
            write('fit-config.json',cfg)
            (folder/'P'/'050.wav').write_bytes(b'bad')
            with self.assertRaises(AssertionError):
                check()


if __name__=='__main__':
    unittest.main()
