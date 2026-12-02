"""Diagnostic only (fold-0 val + 360 fold-0 TRAIN images; never the test set): epoch-12 pilot checkpoints, with parts switched off."""
import sys, os, torch, json
from mmengine.config import Config
from mmengine.runner import Runner
S = sys.argv[1]; P = '../paper_tools/runs_preeval/'
OFF = {'side': ('backbone.side.proj', 'backbone.mod.', 'backbone.mod_mid.'), 'calib': ('backbone.calib.',)}
JOBS = [('raw_adapter', []), ('muzone_d', []), ('muzone_d', ['side']), ('muzone_d', ['side', 'calib']),
        ('muzone_d2', []), ('muzone_d2', ['side']), ('muzone_d2', ['side', 'calib']),
        ('direct_d', []), ('direct_d', ['side']), ('direct_d', ['side', 'calib'])]
res = []
for run, off in JOBS:
    for split, ann in (('val', os.path.abspath('../paper_tools/splits/lod_f0_val.txt')), ('train360', S + '/train_sub360.txt')):
        cfg = Config.fromfile(P + f'{run}_frz_16bit_f0_s0_e12d/config.py')
        cfg.work_dir = S + '/abl_work'; cfg.load_from = None; cfg.test_dataloader.dataset.ann_file = ann
        cfg.default_hooks.pop('visualization', None); cfg.log_level = 'WARNING'
        r = Runner.from_cfg(cfg)
        sd = torch.load(P + f'{run}_frz_16bit_f0_s0_e12d/epoch_12.pth', map_location='cpu', weights_only=False)['state_dict']
        for k in sd:
            if any(k.startswith(p) for o in off for p in OFF[o]): sd[k] = torch.zeros_like(sd[k])
        r.model.load_state_dict(sd, strict=True)
        m = r.test()['pascal_voc/mAP'] * 100
        res.append((run, '+'.join(off) or 'full', split, m)); print('RESULT', res[-1], flush=True)
json.dump(res, open(S + '/ablate_eval.json', 'w'), indent=0)
