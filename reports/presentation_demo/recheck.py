import csv,collections,pathlib
data=collections.defaultdict(list)
for r in csv.DictReader(open(pathlib.Path(__file__).parent/'observations.csv')):
 if int(r['step']):data[r['policy'],r['episode']].append(r)
with open(pathlib.Path(__file__).parent/'threshold.csv','w') as f:
 w=csv.writer(f);w.writerow(['policy','threshold','n','correct','contacts','earlier','new_errors','corrected'])
 for p in sorted(set(k[0] for k in data)):
  for t in [.6,.7,.75,.8,.85,.88]:
   pairs=[(next((r for r in rows if float(r['confidence'])>=t),rows[-1]),rows[-1]) for (q,e),rows in data.items() if q==p]
   ok=lambda r:r['truth']==r['prediction']
   w.writerow([p,t,len(pairs),sum(ok(r) for r,b in pairs),sum(int(r['step']) for r,b in pairs),sum(r!=b for r,b in pairs),sum(ok(b) and not ok(r) for r,b in pairs),sum(ok(r) and not ok(b) for r,b in pairs)])
