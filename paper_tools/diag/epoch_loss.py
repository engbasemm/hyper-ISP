import re,sys,glob,statistics as st
pat=re.compile(r"Epoch\(train\)\s+\[(\d+)\]\[\s*(\d+)/(\d+)\]\s+lr: ([0-9.e+-]+).*?grad_norm: ([0-9.]+)\s+loss: ([0-9.]+)\s+loss_cls: ([0-9.]+)\s+loss_bbox: ([0-9.]+)")
vp=re.compile(r"pascal_voc/mAP: ([0-9.]+)")
for r in sys.argv[1:]:
    f=sorted(glob.glob(f"runs_preeval/{r}_frz_16bit_f0_s0_e12d/*/*.log"))[-1]
    E={};V=[]
    for l in open(f,errors='ignore'):
        m=pat.search(l)
        if m:
            e=int(m[1]); E.setdefault(e,[]).append((float(m[4]),float(m[5]),float(m[6]),float(m[7]),float(m[8])))
        v=vp.search(l)
        if v: V.append(float(v[1])*100)
    print(f"\n{r}  (iters/epoch logged: {len(E.get(1,[]))})")
    print(" ep        lr   grad   loss    cls   bbox   valmAP")
    for e in sorted(E):
        a=E[e]; mean=lambda i: st.mean(x[i] for x in a)
        print(f"{e:3d} {a[-1][0]:9.1e} {mean(1):6.2f} {mean(2):6.4f} {mean(3):6.4f} {mean(4):6.4f}  {V[e-1] if e-1<len(V) else float('nan'):6.1f}")
