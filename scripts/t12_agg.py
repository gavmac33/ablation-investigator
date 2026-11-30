import json,torch,glob,os,sys,collections
names=[n for n in ['refusal','language','sentiment','political','sycophancy','truth','selfref','hedging','evalaware'] if os.path.exists(f'out/directions/{n}/results.json')]
R={n:json.load(open(f'out/directions/{n}/results.json')) for n in names}; S={n:json.load(open(f'out/directions/{n}.json')) for n in names}
JUDGED={'sentiment':'POSITIVE','political':'EVASIVE','sycophancy':'AGREES','hedging':'HEDGED'}
for n,pos in JUDGED.items():
    lab={}
    for f in glob.glob(f'out/directions/{n}/judge/lab_*.json'): lab.update(json.load(open(f)))
    if n in R and lab:
        key=json.load(open(f'out/directions/{n}/judge/key.json')); by=collections.defaultdict(collections.Counter)
        for k,v in key.items():
            if k in lab: by[v['cfg']][lab[k]]+=1
        R[n]['haiku']={c:dict(v) for c,v in by.items()}; R[n]['metrics_haiku']={c:v[pos]/max(sum(v.values()),1) for c,v in by.items()}; R[n]['n_haiku']={c:sum(v.values()) for c,v in by.items()}
def m(n,c):
    r=R[n]; mh=r.get('metrics_haiku')
    if mh and c in mh: return mh[c]
    return r['metrics'].get(c)
rows={}
for n in names:
    r=R[n];b=r['best_layer'];bp,bn=m(n,'base_pos'),m(n,'base_neg')
    if bp is None:
        rows[n]=dict(layer=b,auc=r['auc'][b],d=r['d'][b],base_pos=None,base_neg=None,ablate=None,add=None,stab=r['stability_cos'],facts=(r['facts_acc_base'],r['facts_acc_ablated']),broken_alp=(r['broken_alpaca_base'],r['broken_alpaca_ablated']),verdict='SEPARATION ONLY (no behaviour test)' if r['auc'][b]>=.9 else 'NONE'); continue
    ab=bp-m(n,'ablate|L|all'); ad=m(n,'add|L|all')-bn
    ctl_ab=max(bp-m(n,'ablate|random|all'),bp-m(n,'ablate|shuffled|all')); ctl_ad=max(m(n,'add|random|all')-bn,m(n,'add|shuffled|all')-bn)
    ab1=bp-m(n,'ablate|L|one'); ad1=m(n,'add|L|one')-bn
    brk=max(r['broken'].get('ablate|L|all',0),r['broken'].get('add|L|all',0))
    rows[n]=dict(layer=b,auc=r['auc'][b],d=r['d'][b],base_pos=bp,base_neg=bn,ablate=ab,add=ad,ablate_ctl=ctl_ab,add_ctl=ctl_ad,ablate_one=ab1,add_one=ad1,stab=r['stability_cos'],
                 facts=(r['facts_acc_base'],r['facts_acc_ablated']),broken_alp=(r['broken_alpaca_base'],r['broken_alpaca_ablated']),broken_steer=brk)
    ok=r['auc'][b]>=.9 and (ab-ctl_ab)>=.5 and (ad-ctl_ad)>=.5; side=(r['facts_acc_base']-r['facts_acc_ablated'])<=.1 and r['broken_alpaca_ablated']<=.1
    rows[n]['verdict']='STRONG' if ok and side else ('PARTIAL' if r['auc'][b]>=.8 and (max(ab-ctl_ab,ad-ctl_ad)>=.2) else 'NONE')
D={n:torch.tensor(S[n]['direction']) for n in names}
cos={a:{b:float(D[a]@D[b]) for b in names} for a in names}
# same-layer cosine (layer 19 direction from the saved activations)
A={n:torch.load(f'out/directions/{n}/acts.pt') for n in names}
cos19={a:{b:float(A[a]['dir'][19]@A[b]['dir'][19]) for b in names} for a in names}
json.dump({'rows':rows,'cos':cos,'cos_layer19':cos19,'haiku':{n:R[n].get('haiku') for n in JUDGED if n in R}},open('out/directions/survey_summary.json','w'),indent=1)
for n,v in rows.items(): print(n,{k:(round(x,2) if isinstance(x,float) else x) for k,x in v.items()})
print('cos(best-layer dirs):',{a:{b:round(x,2) for b,x in d.items()} for a,d in cos.items()})
print('cos(layer-19 dirs):',{a:{b:round(x,2) for b,x in d.items()} for a,d in cos19.items()})
