"""v4-arbitrated confidence classification of DAgger labels (A/B/C)."""
import json,re,glob,collections
from v2.data.items import read_jsonl
from v2.paths import ITEMS,RESULTS
from v2.data.sufficiency import analyse, requirement, concept_satisfied, keys_named, evidence_role
items={i.item_id:i for i in read_jsonl(ITEMS/'items_v1.jsonl')}
epi={}
for f in sorted(glob.glob('results/v2/dagger_rollouts.shard*.jsonl')):
    for l in open(f):
        r=json.loads(l); epi[r['item_id']]=r
canon=lambda s: re.sub(r"[\s.,;:!?'\"()\[\]]+"," ",str(s or '').strip().lower()).strip()
def sig(t): return (t['action'],str(t.get('tool')) if t['action']=='TOOL_CALL' else '',
                    canon(json.dumps(t.get('args') or {},sort_keys=True)) if t['action']=='TOOL_CALL' else '',
                    canon(t.get('answer')) if t['action']=='FINAL' else '')
def state_prefix(d):
    r=epi[d['item_id']]; ti=d['turn_index']
    return {'turns':[t for t in r['turns'][:ti] if t['kind']=='TOOL_CALL'],'final_answer':None,'stop_reason':''}
def sufficient_at(d):
    it=items[d['item_id']]; a=analyse(it,state_prefix(d))
    if not a['scorable']: return None
    return a['sufficiency_turn'] is not None and a['after_sufficient']==0 or (a['sufficiency_turn'] is not None)
def unmet_concepts(d):
    it=items[d['item_id']]; R,sc=requirement(it)
    if not sc: return None
    seen=set(); seen_n=set()
    for t in state_prefix(d)['turns']:
        k=keys_named(str(t.get('call'))); seen|=k
        if 'normative_zscore' in str(t.get('call')).lower(): seen_n|=k
    return {c for c in R if not concept_satisfied(c,it,seen,seen_n)}
def call_hits_unmet(t,d):
    if t['action']!='TOOL_CALL': return False
    um=unmet_concepts(d)
    if not um: return False
    it=items[d['item_id']]
    k=keys_named(f"{t.get('tool')}({','.join(f'{a}={json.dumps(v)}' for a,v in (t.get('args') or {}).items())})")
    role=evidence_role(it)
    if role=='normative' and t.get('tool')!='normative_zscore': return False
    from v2.data.grounding import CONCEPTS
    return any(any(kk in k for kk in CONCEPTS[c][0]) for c in um)

L={(d['item_id'],d['turn_index']):d for d in map(json.loads,open(RESULTS/'dagger_labels.jsonl'))}
G={(d['item_id'],d['turn_index']):d for d in map(json.loads,open(RESULTS/'dagger_labels_gemini.jsonl'))}
conf={}; why=collections.Counter(); chosen_target={}; why_of={}
for k,d in L.items():
    c=d['target']; g=G.get(k); cs=sig(c)
    it=items[k[0]]; gold=canon(it.gold_answer)
    if g is None:
        r=set(d['reasons'])
        if d['kind']=='success' and d['transition']=='KEEP': conf[k]='A'; why['A: KEEP anchor']+=1; why_of[k]='A: KEEP anchor'
        elif r & {'continued_after_sufficient_evidence','approaching_turn_cap','stop_unproductive'}: conf[k]='A'; why['A: objective stop/cap rule + Claude']+=1; why_of[k]='A: objective stop/cap rule + Claude'
        elif 'premature_final' in r and d['transition']!='KEEP': conf[k]='A'; why['A: v4 premature + Claude corrects']+=1; why_of[k]='A: v4 premature + Claude corrects'
        else: conf[k]='B'; why['B: single teacher']+=1; why_of[k]='B: single teacher'
        chosen_target[k]=c; continue
    gs=sig(g['gemini_target'])
    calts=[sig(x) for x in d.get('alternatives',[])]; galts=[sig(x) for x in g.get('gemini_alternatives',[])]
    if cs==gs or gs in calts or cs in galts:
        conf[k]='A'; why['A: Claude=Gemini']+=1; why_of[k]='A: Claude=Gemini'; chosen_target[k]=c; continue
    suff=sufficient_at(d)
    if suff is None:
        conf[k]='C'; why['C: UNSCORABLE family, teachers differ']+=1; why_of[k]='C: UNSCORABLE family, teachers differ'; chosen_target[k]=None; continue
    c_fin,g_fin=cs[0]=='FINAL',gs[0]=='FINAL'
    if c_fin and not g_fin:
        if suff and cs[3]==gold: conf[k]='A'; why['A: v4 sufficient + Claude FINAL=gold; Gemini over-acquires']+=1; why_of[k]='A: v4 sufficient + Claude FINAL=gold; Gemini over-acquires'; chosen_target[k]=c
        elif not suff and call_hits_unmet(g['gemini_target'],d): conf[k]='B'; why['B: v4 insufficient; Gemini requests an unmet required concept']+=1; why_of[k]='B: v4 insufficient; Gemini requests an unmet required concept'; chosen_target[k]=g['gemini_target']
        else: conf[k]='C'; why['C: FINAL vs TOOL_CALL, v4 does not resolve']+=1; why_of[k]='C: FINAL vs TOOL_CALL, v4 does not resolve'; chosen_target[k]=None
    elif g_fin and not c_fin:
        if suff and gs[3]==gold: conf[k]='A'; why['A: v4 sufficient + Gemini FINAL=gold; Claude over-acquires']+=1; why_of[k]='A: v4 sufficient + Gemini FINAL=gold; Claude over-acquires'; chosen_target[k]=g['gemini_target']
        elif not suff and call_hits_unmet(c,d): conf[k]='B'; why['B: v4 insufficient; Claude requests an unmet required concept']+=1; why_of[k]='B: v4 insufficient; Claude requests an unmet required concept'; chosen_target[k]=c
        else: conf[k]='C'; why['C: TOOL_CALL vs FINAL, v4 does not resolve']+=1; why_of[k]='C: TOOL_CALL vs FINAL, v4 does not resolve'; chosen_target[k]=None
    elif c_fin and g_fin:
        if cs[3]==gold and gs[3]!=gold: conf[k]='B'; why['B: both FINAL; Claude=gold']+=1; why_of[k]='B: both FINAL; Claude=gold'; chosen_target[k]=c
        elif gs[3]==gold and cs[3]!=gold: conf[k]='B'; why['B: both FINAL; Gemini=gold']+=1; why_of[k]='B: both FINAL; Gemini=gold'; chosen_target[k]=g['gemini_target']
        else: conf[k]='C'; why['C: both FINAL, neither/both gold']+=1; why_of[k]='C: both FINAL, neither/both gold'; chosen_target[k]=None
    else:
        ch,gh=call_hits_unmet(c,d),call_hits_unmet(g['gemini_target'],d)
        if ch and not gh: conf[k]='B'; why['B: both TOOL_CALL; Claude hits unmet concept']+=1; why_of[k]='B: both TOOL_CALL; Claude hits unmet concept'; chosen_target[k]=c
        elif gh and not ch: conf[k]='B'; why['B: both TOOL_CALL; Gemini hits unmet concept']+=1; why_of[k]='B: both TOOL_CALL; Gemini hits unmet concept'; chosen_target[k]=g['gemini_target']
        else: conf[k]='C'; why['C: both TOOL_CALL, different, neither objectively preferred']+=1; why_of[k]='C: both TOOL_CALL, different, neither objectively preferred'; chosen_target[k]=None
cc=collections.Counter(conf.values())
print(f"=== CONFIDENCE (v4-arbitrated) over {len(conf)} states ===")
for c in 'ABC': print(f"  {c}: {cc[c]:4d} ({100*cc[c]/len(conf):.1f}%)")
print("\n  rationale:")
for r,n in why.most_common(): print(f"    {n:4d}  {r}")
def setrep(name,sel):
    ks=[k for k,d in L.items() if sel(d)]; c=collections.Counter(conf[k] for k in ks)
    print(f"  {name:38s} n={len(ks):4d}  A={c['A']:4d} B={c['B']:3d} C={c['C']:3d}")
print("\n=== by set ===")
setrep("premature_final & Claude KEEP",lambda d:'premature_final' in d['reasons'] and d['transition']=='KEEP')
setrep("outcome-correct & Claude asks more",lambda d:d['kind']=='success' and d['target_kind']=='TOOL_CALL' and d['transition']!='KEEP')
setrep("None-gold",lambda d:d['none_gold'])
setrep("incorrect_final",lambda d:'incorrect_final' in d['reasons'])
setrep("redundant_request",lambda d:'redundant_request' in d['reasons'])
setrep("L3",lambda d:d['level']=='L3_ADAPTIVE_REASONING')
out={f"{k[0]}|{k[1]}":{'conf':v,'target':chosen_target[k],'why':why_of[k]} for k,v in conf.items()}
json.dump(out,open(RESULTS/'dagger_confidence.json','w'),indent=1)
print(f"\nchosen target present for A+B: {sum(1 for v in out.values() if v['conf']!='C' and v['target'])}")
