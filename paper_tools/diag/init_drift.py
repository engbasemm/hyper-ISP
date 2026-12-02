import sys,torch,collections
sys.path.insert(0,'.')
from mmengine.config import Config
from mmengine.runner import set_random_seed
from mmdet.utils import register_all_modules; register_all_modules()
from mmdet.registry import MODELS
P='../paper_tools/runs_preeval/'
for r in sys.argv[1:]:
    cfg=Config.fromfile(P+f'{r}_frz_16bit_f0_s0_e12d/config.py')
    set_random_seed(0)
    m=MODELS.build(cfg.model); m.init_weights()
    init={k:v.detach().clone() for k,v in m.state_dict().items()}
    sd=torch.load(P+f'{r}_frz_16bit_f0_s0_e12d/epoch_12.pth',map_location='cpu',weights_only=False)['state_dict']
    g=collections.OrderedDict()
    for k,v in sd.items():
        if not torch.is_floating_point(v) or 'running' in k or k not in init: continue
        if k.startswith('backbone.') and any(k.startswith('backbone.'+p) for p in ('conv1','bn1','layer')): top='resnet'
        elif k.startswith('backbone.'): top='.'.join(k.split('.')[:3])
        else: top=k.split('.')[0]
        a=g.setdefault(top,[0.,0.]); a[0]+=float((v.float()-init[k].float()).pow(2).sum()); a[1]+=float(init[k].float().pow(2).sum())
    print(f'\n{r}: |W12-W0| / |W0|  (|W0|=0 -> abs)')
    for k,(d,i) in g.items(): print(f'  {k:40s} drift={d**.5:8.4f}  |W0|={i**.5:8.3f}  rel={(d/i)**.5 if i>0 else float("nan"):7.3f}')
