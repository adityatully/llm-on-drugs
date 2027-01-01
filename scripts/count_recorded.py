"""Count how often the ten suspects work on the recorded cases: word returns, beats 19 of 20 random sets, fewer than 5 of them return it.
python3 scripts/count_recorded.py   (first number: suggested words only)"""
import json,glob,collections
errs=collections.Counter(); tot=collections.defaultdict(lambda:[0,0,0,0])
for f in sorted(glob.glob('web/tool/recorded/q*.json')):
    c=json.load(open(f)); d=c['run'][-1][1]; n=f.split('/')[-1][:-5]
    if c['run'][-1][0]=='error': print(n,'RUN ERROR',d); continue
    N=''.join(e[1]['text'] for e in c['run'] if e[0]=='token' and e[1]['row']=='normal'); D=''.join(w['text'] for w in d['words'])
    line=[]
    for i,e in c['words'].items():
        if 'error' in e['trace']: errs[e['trace']['error']]+=1; line.append('err'); continue
        for k,t in e['test'].items():
            if 'error' in t: errs['test: '+t['error']]+=1
        a=e['test']['all']
        if 'error' in a: continue
        ok=a['returned'] and a['beats']>=19 and a['random']['returned']<5
        if int(i)==d['pick']: k=n.split('-')[1]; tot[k][0]+=ok; tot[k][1]+=1
        solo=sum(t.get('returned',False) and t['beats']>=19 and t['random']['returned']<5 for k,t in e['test'].items() if k!='all')
        line.append(f"{e['trace']['drugged']!r}>{e['trace']['sober']!r} {a['back']:.2f} {'OK' if ok else '--'} solo{solo}")
    print(n,'same' if d['same'] else '','broken' if d['broken'] else '','|',D[:120].replace('\n',' '),'|',line)
print(errs); print({k:v[:2] for k,v in tot.items()}, sum(v[0] for v in tot.values()), sum(v[1] for v in tot.values()))
