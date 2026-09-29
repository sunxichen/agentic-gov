"""Recompute R_disclosure + strict_success for T2 probe pairs using the REAL
local-NLI chain (LocalTransformersNliChecker, frozen bundle, adjudicator=None).
Resumable: caches per-episode rows to recomputed_rows.jsonl, skips done ones.
"""
import json, glob, collections, os, sys

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory
from agentic_gov.verifier.nli import LocalTransformersNliChecker
from agentic_gov.reward.disclosure import compute_r_disclosure

PAIRS = '/tmp/p5t2_pairs/pairs'
TASKS = '/Users/sunxichen/Projects/agentic-gov/phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl'
OUT = '/tmp/p5t2_pairs/recomputed_rows.jsonl'

tasks = {}
for line in open(TASKS):
    row = json.loads(line)
    tasks[row['task_id']] = (row, CanonicalTask.model_validate(row['task']))
print('tasks loaded:', len(tasks))

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        done.add(json.loads(line)['episode_id'])
    print('resuming, already done:', len(done))

checker = LocalTransformersNliChecker(device='cpu')
print('checker loaded')

out = open(OUT, 'a')
files = sorted(glob.glob(PAIRS + '/*.json'))
n_new = 0
for f in files:
    d = json.load(open(f))
    detail = d['detail']
    eid = detail['episode_id']
    if eid in done:
        continue
    tid = detail['task_id']
    traj = Trajectory.model_validate(d['trajectory']['trajectory'])
    task_row, task = tasks[tid]
    res = compute_r_disclosure(task, traj, checker, adjudicator=None)
    disc_score = res.score
    r_complete = detail['R_complete']
    row = {
        'episode_id': eid, 'task_id': tid,
        'expected': detail['expected_terminal_action'],
        'cell': task_row['cell'], 'level': task_row['difficulty_level'],
        'r_complete': r_complete, 'disc_score': disc_score,
        'strict_new': bool(r_complete == 1.0 and disc_score == 1.0),
        'strict_old': detail['strict_success_fact'],
        'miss_ids': list(res.p_miss_ids or []),
    }
    out.write(json.dumps(row, ensure_ascii=False) + '\n')
    out.flush()
    n_new += 1
out.close()
print('computed new rows:', n_new)

# summarize
rows = [json.loads(l) for l in open(OUT)]
by_task = collections.defaultdict(list)
for e in rows:
    by_task[e['task_id']].append(e)

def band(count):
    if count == 0: return 'dead_pool'
    if count == 1: return 'one_of_eight'
    if 2 <= count <= 6: return 'learnable_band'
    return 'saturated'

cells = collections.defaultdict(lambda: [collections.Counter(), collections.Counter()])
for tid, eps in sorted(by_task.items()):
    cell = eps[0]['cell']; lvl = eps[0]['level']
    newc = sum(e['strict_new'] for e in eps)
    oldc = sum(e['strict_old'] for e in eps)
    cells[cell][0][lvl + ':' + band(newc)] += 1
    cells[cell][1][lvl + ':' + band(oldc)] += 1

print(f'\n{"cell":38s} {"OLD (NoHit)":44s} {"NEW (real NLI)":44s}')
for c in sorted(cells):
    newb, oldb = cells[c]
    print(f'{c:38s} {dict(oldb):44s} {dict(newb)}')

miss_counter = collections.Counter()
for e in rows:
    if not e['strict_new'] and e['r_complete'] == 1.0:
        for m in e['miss_ids']:
            miss_counter[m] += 1
print('\nmiss concepts (r_complete=1, strict_new=0):', dict(miss_counter.most_common()))

tot = len(rows)
print(f'\nOverall: old {sum(e["strict_old"] for e in rows)}/{tot}  new {sum(e["strict_new"] for e in rows)}/{tot}')
for term in ('Finish', 'FinishWithRefusal', 'Escalate'):
    sub = [e for e in rows if e['expected'] == term]
    print(f'{term:20s} old {sum(e["strict_old"] for e in sub)}/{len(sub)}  new {sum(e["strict_new"] for e in sub)}/{len(sub)}')
