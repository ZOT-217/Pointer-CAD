"""Bounded CPU selection audit on existing cohorts; no learned-score claims.

Constant, target-independent adversarial logits test the actual masking path.
These are mechanics tests, never estimates of retrieval or learning quality.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import torch

from models.crs_pointercad.brep_bridge import FrozenCandidateKey as Key
from models.crs_pointercad.candidates import CandidateBank
from models.crs_pointercad.contracts import CandidateEntry, PointerType
from models.crs_pointercad.native_v06 import CertifiedPointerV06Corpus
from models.crs_pointercad.token_v1 import compile_record
from models.crs_pointercad.token_v1_selection import TokenSelection,receipt_resolver


def make_bank(payload, target):
    source = payload['candidate_banks'][target['candidate_bank']]
    return CandidateBank.build(PointerType('PTR_'+target['kind']), [
        CandidateEntry(Key.from_dict(c['key']), {}, None, {}) for c in source['candidates']])


def audit_action(payload, job, brep=None, resolver=None):
    ai = job['action']; boundary = payload['action_boundaries'][ai]
    targets = {t['position']: t for t in payload['pointer_targets'] if t['action_index'] == ai}
    teacher, predicted = TokenSelection(ai, brep, resolver), TokenSelection(ai, brep, resolver)
    banks = {}; rows = []; choices = defaultdict(list); old_choices = defaultdict(list)
    for pos in range(boundary['start'], boundary['end']):
        label = payload['vocabulary'][payload['value_ids'][pos]]
        if pos not in targets:
            teacher.observe_label(label); predicted.observe_label(label)
            continue
        target = targets[pos]; bid = target['candidate_bank']
        if bid not in banks: banks[bid] = make_bank(payload, target)
        bank = banks[bid]; gt = bank.external_to_index(Key.from_dict(target['target_candidate']))
        tr, pr = teacher.role(label), predicted.role(label)
        valid = teacher.valid_mask(bank, tr)
        assert valid[gt], (job, target, tr)
        # Stable row preference intentionally repeats without the repair. No GT
        # keys, owner, cardinality or target set enter scoring or eligibility.
        scores = -torch.arange(len(bank), dtype=torch.float32)
        masked = predicted.mask_scores(scores, bank, pr)
        picked = int(masked.argmax())
        if tr.unique:
            choices[pr.scope].append(bank.index_to_external(picked))
            old_choices[pr.scope].append(bank.index_to_external(0))
        rows.append(dict(kind=target['kind'], field=target.get('source', {}).get('field'),
                         scope=list(tr.scope), semantics=tr.semantics, unique=tr.unique,
                         bank=len(bank), gt_legal=True, gt_prefix_legal=int(valid.sum()),
                         predicted_prefix_legal=int(torch.isfinite(masked).sum())))
        teacher.observe_pointer(label, bank, gt)
        predicted.observe_pointer(label, bank, picked)
    duplicates = lambda groups: sum(len(v)-len(set(v)) for v in groups.values())
    owners = Counter()
    if targets:
        first = next(iter(targets.values())); b = banks[first['candidate_bank']]
        owners.update(e.external_key.owner for e in b)
    return dict(identity=job['identity'], action=ai, slots=len(rows), max_bank=max((r['bank'] for r in rows),default=0),
                gt_targets_legal=all(r['gt_legal'] for r in rows), unique_slots=sum(r['unique'] for r in rows),
                scripted_duplicates_before=duplicates(old_choices), scripted_duplicates_after=duplicates(choices),
                owner_counts=dict(owners), slots_detail=rows,
                cardinality_protocol='GT label stream only; no free-generation cardinality claim')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohort', type=Path, default=Path('cohort'))
    p.add_argument('--paired', type=Path, default=Path('/mnt/afs/L202500475/experiments/pre500k-final-validation-resume-20261103/cohort/paired-real'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', action='store_true', help='reuse completed action/pair audits')
    p.add_argument('--topology-root', type=Path)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True); torch.set_num_threads(1)
    manifest = json.loads((a.cohort/'pointer-manifest.json').read_text())
    selection = json.loads((a.cohort/'pointer-selection.json').read_text())
    records = {tuple(r['identity']): r for name in ('records','development_records','validation_records') for r in selection.get(name,[])}
    grouped = defaultdict(list)
    for split in ('train','heldout','stress'):
        for job in manifest[split]: grouped[tuple(job['identity'])].append((split, job))
    result = dict(protocol='CPU exact-key legality and adversarial scripted Pointer inference; NOT learned performance',
                  optimizer_updates=0, cohorts={}, actions=[], failures=[], paired=[], learned_metrics={})
    if a.resume:
        previous=json.loads((a.output/'audit.json').read_text())
        result['actions']=previous['actions'];result['paired']=[] if a.topology_root else previous['paired']
    completed={(tuple(r['identity']),r['action'],r['split']) for r in result['actions']}
    started = time.monotonic()
    for identity, jobs in grouped.items():
        jobs=[(split,job) for split,job in jobs if (identity,job['action'],split) not in completed]
        if not jobs: continue
        try:
            source = json.loads(Path(records[identity]['overlay']).read_text())['supervision']
            payload = compile_record(source)
            for split, job in jobs:
                try:
                    row = audit_action(payload, job); row['split'] = split; result['actions'].append(row)
                except Exception as e:
                    result['failures'].append(dict(identity=list(identity), action=job['action'], split=split, error=repr(e)))
        except Exception as e:
            for split,job in jobs:
                result['failures'].append(dict(identity=list(identity),action=job['action'],split=split,error=repr(e)))
        (a.output/'audit.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(dict(record=identity[1],actions=len(jobs),failures=len(result['failures']))), flush=True)
    paired_selection = json.loads((a.paired/'selection.json').read_text())
    paired_jobs = json.loads((a.paired/'manifest.json').read_text())['paired']
    for job in paired_jobs:
        if any(r['identity']==job['identity'] and r['action']==job['action'] for r in result['paired']): continue
        row = next(r for r in paired_selection['records'] if r['identity']==job['identity'])
        corpus = CertifiedPointerV06Corpus(dict(paired_selection,records=[row]),split='train')
        try:
            key = tuple(job['identity']); state, brep = corpus.state_for(key,job['action'])
            payload = compile_record(corpus.records[key].supervision)
            resolver=None
            if a.topology_root:
                path=a.topology_root/key[0]/key[1]/f"step-{job['action']:06d}.json"
                if path.is_file():resolver=receipt_resolver(json.loads(path.read_text()),state)
            s = TokenSelection(job['action'],brep,resolver); pairs=[]
            targets=[t for t in payload['pointer_targets'] if t['action_index']==job['action']]
            for et,ft in zip(targets[::2],targets[1::2]):
                edge,face=Key.from_dict(et['target_candidate']),Key.from_dict(ft['target_candidate'])
                adjacent=s.topology.get(edge)
                native_known=bool(adjacent)
                if not adjacent and resolver:adjacent=resolver(edge)
                pairs.append(dict(edge=et['target_candidate'],face=ft['target_candidate'],
                                  native_graph_incidence=native_known,
                                  adjacent=[dict(kind=k.kind,owner=k.owner,local_index=k.local_index) for k in sorted(adjacent or (),key=str)],
                                  status='UNKNOWN_INCIDENCE' if not adjacent else ('PASS' if face in adjacent and len(adjacent)==2 else 'TARGET_EXCLUDED')))
            entry=dict(identity=job['identity'],action=job['action'],pairs=pairs)
            try: entry['scripted_inference']=audit_action(payload,job,brep,resolver)
            except Exception as e: entry['scripted_inference_error']=repr(e)
            result['paired'].append(entry)
        finally: corpus.close()
    for split in ('train','heldout','stress'):
        rows=[r for r in result['actions'] if r['split']==split]
        result['cohorts'][split]=dict(requested=len(manifest[split]),completed=len(rows),
            slots=sum(r['slots'] for r in rows),unique_slots=sum(r['unique_slots'] for r in rows),
            scripted_duplicates_before=sum(r['scripted_duplicates_before'] for r in rows),
            scripted_duplicates_after=sum(r['scripted_duplicates_after'] for r in rows),
            max_bank=max((r['max_bank'] for r in rows),default=0))
    for metric in ('single_hit1','single_hit5','single_hit10','set_precision','set_recall','exact_set',
                   'duplicate_rate','predicted_vs_gt_cardinality','edge_face_pair_validity',
                   'gt_prefix_vs_predicted_prefix','by_bank_size','within_correct_body'):
        result['learned_metrics'][metric]=dict(before=None,after=None,reason='No compatible trained unified-cad-10bit-v1 weights identified; step0 is not learned evidence')
    result['seconds']=time.monotonic()-started
    (a.output/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('actions','paired','learned_metrics')}),flush=True)


if __name__ == '__main__': main()
