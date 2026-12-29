"""T0 part 2, v1: self-test of loop.py's gates with a fake API (no data opened). Every planted fault must be refused
or stopped, a clean run must respect label ages, and the checker's six fixes of 17:08 each get a planted case.
Run: python -I -B selftest_loop.py OUTDIR"""
import json
import os
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import loop as L  # noqa: E402

out = os.path.abspath(sys.argv[1])
os.makedirs(out, exist_ok=True)
bars = os.path.join(out, 'bars_fake.json')
json.dump({'MEMORY': 0.05, 'CROP': 0.02, 'PLACE': 0.02, 'FLOOR': 0.0}, open(bars, 'w'))
rule = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'letter_rule.py')
base = dict(scroll='0814', folds={'1A': ['p1', 'p2'], '1B': ['p3', 'p4']}, rounds=3, finder_min=1, confirmer_min=1,
            bars_file=bars, bars_md5=L.md5f(bars), rule_file=rule, rule_md5=L.md5f(rule))
checks = {}
eyeprobe = os.path.join(out, 'probe_eyeset.txt')      # made BEFORE the hook is armed: an existing file with a denied name
open(eyeprobe, 'w').write('1 2 3\n')
GOOD_CHANCE = {'real': 10, 'relocated': [1] * 20, 'shifted': [2] * 20}


def api(fail_gate=False, overlap=False, protected=False, excess=True, seen=None, precision=(0.8, 0.8),
        conf_labels=False, same_source=False, chance=GOOD_CHANCE, scrambled='NOTHING BEYOND THE NULL',
        next_crops=(), logpath=None):
    seen = seen if seen is not None else []
    trained = {}

    def train(rnd, fold, labels):
        r = f'F{rnd}_{fold}'
        trained[r] = [x['key'] for x in labels]
        seen.append(('train', rnd, fold, [x['round'] for x in labels]))
        return [r]

    def confirmers(rnd, fold):
        other = [f for f in base['folds'] if f != fold][0]
        r = f'C{rnd}_{other}'
        trained[r] = ['0:1A:1Au0'] if conf_labels else []
        return [r]

    def trained_places(r):
        f = r.split('_', 1)[1]
        pl = list(base['folds'][f])
        if overlap:
            pl += [p for k, v in base['folds'].items() if k != f for p in v][:1]
        return pl

    def gate(r, rnd, sc, read_fold):
        assert read_fold in base['folds'] and not r.endswith('_' + read_fold), 'a reader gated for the fold it trained on'
        seen.append(('score', rnd, [x['round'] for x in sc]))
        return {'pass': not fail_gate, 'faces': {'MEMORY': 0.0}}

    def find(rnd, fold, fin, con):
        w = 'EXCESS' if excess else 'NOTHING BEYOND THE NULL'
        units = [dict(unit=f'{fold}u{i}', crop=f'{fold}c{i}', confirmed=i % 2 == 0, protected=protected and i == 0)
                 for i in range(4)]
        return {'word': w, 'p': 0.001 if excess else 0.4, 'units': units, 'chance': chance}

    def hidden(rnd, fold, units):
        if logpath:   # fix 4: the round's decision line must already be in the log
            rows = [json.loads(x) for x in open(logpath)]
            seen.append(('hidden_after_round_line', any(r.get('event') == 'round' and r['round'] == rnd and r['fold'] == fold for r in rows)))
        p = precision[0] if rnd == 0 else precision[1]
        return {'precision': p, 'precision_range': [p - 0.1, p + 0.1]}

    return dict(train=train, confirmers=confirmers, trained_places=trained_places,
                trained_labels=lambda r: trained.get(r, []),
                taught_by=lambda r: 'paint' if (r.startswith('F') or same_source) else 'real public labels',
                gate=gate, find=find, hidden=hidden, scrambled=lambda rnd, fold: {'word': scrambled},
                scoring_crops=lambda rnd, fold: set(next_crops), inputs_md5=lambda rnd, fold: {'map': f'md5-{rnd}-{fold}'},
                begin=lambda rnd, fold: seen.append(('begin', rnd, fold)))


def refused(cfg, a, tag):
    try:
        L.run(cfg, a, L.Log(os.path.join(out, f'log_{tag}.jsonl')))
        return False
    except L.LoopRefused as e:
        checks[f'{tag}_reason'] = str(e)
        return True


def run(a, tag):
    lp = os.path.join(out, f'log_{tag}.jsonl')
    if os.path.exists(lp):
        os.remove(lp)
    return L.run(base, a, L.Log(lp)) + (lp,)


# the original planted faults (v0)
checks['wrong_bars_md5_refused'] = refused({**base, 'bars_md5': '0' * 32}, api(), 'bars')
checks['deny_list_config_path_refused'] = refused({**base, 'bars_file': '/x/LIST_ea1/bars.json'}, api(), 'deny')
checks['0211_retrain_without_filed_refused'] = refused({**base, 'scroll': '0211'}, api(), 's0211')
checks['spending_refused'] = refused({**base, 'spend': 1.0}, api(), 'spend')
checks['training_overlap_refused'] = refused(base, api(overlap=True), 'overlap')
checks['protected_label_refused'] = refused(base, api(protected=True), 'protected')
try:
    L.check_scoring_set(2, [{'round': 1}])
    checks['label_age_leak_refused'] = False
except L.LoopRefused:
    checks['label_age_leak_refused'] = True

# the checker 17:08 fix 1 and ASK 2
checks['fix1_confirmer_on_loop_labels_refused'] = refused(base, api(conf_labels=True), 'conflabels')
checks['ask2_confirmer_same_teacher_refused'] = refused(base, api(same_source=True), 'samesource')
# fix 2: chance confirmation
s, led, _, _ = run(api(chance={'real': 4, 'relocated': [3] * 20, 'shifted': [1] * 20}), 'chance_high')
checks['fix2_chance_confirmations_add_nothing'] = len(led.rows) == 0 and len(s) == 1
s, led, _, _ = run(api(chance={'real': 10, 'relocated': [1] * 19 + [10], 'shifted': [1] * 20}), 'chance_max')
checks['fix2_one_relocation_as_high_as_real_adds_nothing'] = len(led.rows) == 0
s, led, _, _ = run(api(chance={'real': 10, 'relocated': [0] * 20, 'shifted': [1] * 19 + [10]}), 'chance_shift')
checks['fix2b_one_shift_as_high_as_real_adds_nothing'] = len(led.rows) == 0
# fix 3: scrambled-label control
s, led, _, _ = run(api(scrambled='EXCESS'), 'scrambled')
checks['fix3_scrambled_excess_gives_CONTROL_FAILED'] = len(led.rows) == 0 and all(f['word'].startswith('CONTROL FAILED') for f in s[0]['folds'].values())
# fix 5: deny-list on every opened path (audit hook armed by run above)
probe = os.path.join(out, 'probe_heldout.txt')
try:
    open(probe, 'w').write('x')
    checks['fix5_open_heldout_path_refused'] = False
except L.LoopRefused:
    checks['fix5_open_heldout_path_refused'] = True
import numpy as np  # noqa: E402
import pathlib  # noqa: E402
readers = {'np.load': lambda: np.load('/nonexistent/heldout/x.npy'),
           'np.fromfile': lambda: np.fromfile('/nonexistent/LIST_300/x.raw', dtype=np.uint8),
           'np.loadtxt (existing file)': lambda: np.loadtxt(eyeprobe),
           'pathlib.read_bytes': lambda: pathlib.Path('/nonexistent/valid1667/x').read_bytes(),
           'json via open': lambda: json.load(open('/nonexistent/LIST_ea1/x.json'))}
try:
    import tifffile
    readers['tifffile.imread'] = lambda: tifffile.imread('/nonexistent/ink_1A.tif')
except ImportError:
    pass
res5r = {}
for k, f in readers.items():
    try:
        f()
        res5r[k] = False
    except L.LoopRefused:
        res5r[k] = True
    except Exception:
        res5r[k] = False
checks['fix5_numpy_pathlib_tifffile_reads_refused'] = all(res5r.values())
pathcases = {'/a/b/ink_1A_map.tif': True, '/a/valid1667/x.npz': True, '/a/LIST_300/x': True, '/a/run_h1/x': True,
             '/a/eyeset_keys.json': True, '/a/V2_letters.json': True, '/a/sel33/x': True,
             'DISK/prizes_renders/the painter lab/a3main/ink_1A/INK.json': False,
             'LABS/first_painters/data/teach/dials/V2.json': False,
             'LABS/first_painters/data/cgen5/pack/x.npz': False}
res5 = {}
for p, deny in pathcases.items():
    try:
        L.guard_path(p)
        res5[p] = (deny is False)
    except L.LoopRefused:
        res5[p] = (deny is True)
checks['fix5_path_cases'] = all(res5.values())
# B5: units in a crop scored next round are not added
s, led, _, _ = run(api(next_crops={'1Ac0', '1Bc0'}), 'b5')
checks['b5_next_round_scoring_crops_skipped'] = all(x['crop'] not in ('1Ac0', '1Bc0') for x in led.rows) and len(led.rows) == 2 * 1 * 3
# gate stop, null stop, precision stop (v0)
s, _, _, _ = run(api(fail_gate=True), 'gatestop')
checks['failing_gates_give_GATE_STOP_and_stop'] = all(f['word'] == 'GATE STOP' for f in s[0]['folds'].values()) and len(s) == 1
s, _, _, _ = run(api(excess=False), 'null')
checks['nothing_beyond_null_stops_after_round_0'] = len(s) == 1 and all(f['added'] == 0 for f in s[0]['folds'].values())
s, _, _, _ = run(api(precision=(0.8, 0.5)), 'prec')
checks['precision_drop_stops_B8c'] = len(s) == 2
# the clean run
seen = []
lp = os.path.join(out, 'log_clean.jsonl')
if os.path.exists(lp):
    os.remove(lp)
s, led, tests = L.run(base, api(seen=seen, logpath=lp), L.Log(lp))
checks['clean_run_three_rounds'] = len(s) == 3 and len(led.rows) == 2 * 2 * 3
checks['training_uses_only_earlier_rounds'] = all(all(r < x[1] for r in x[3]) for x in seen if x[0] == 'train')
checks['scoring_uses_only_rounds_le_r_minus_2'] = all(all(r <= x[1] - 2 for r in x[2]) for x in seen if x[0] == 'score')
checks['round2_scoring_sees_round0_labels'] = any(x[0] == 'score' and x[1] == 2 and 0 in x[2] for x in seen)
checks['fix4_hidden_opened_only_after_round_line'] = all(x[1] for x in seen if x[0] == 'hidden_after_round_line') and \
    sum(1 for x in seen if x[0] == 'hidden_after_round_line') == 6
rows = [json.loads(x) for x in open(lp)]
checks['fix4_round_lines_carry_input_md5s'] = all('inputs' in r and r['inputs'] for r in rows if r['event'] == 'round')
checks['begin_called_first_each_fold_and_round'] = [x for x in seen if x[0] == 'begin'] == [('begin', r, f) for r in range(3) for f in base['folds']]
check_dummy = None
checks['tests_made_counted'] = tests == {'excess': 6, 'scrambled': 6, 'chance': 6} and rows[-1].get('tests_made') == tests

res = {'checks': {k: v for k, v in checks.items() if not k.endswith('_reason')},
       'reasons': {k: v for k, v in checks.items() if k.endswith('_reason')}, 'path_cases': res5, 'reader_cases': res5r}
res['all_pass'] = all(v for v in res['checks'].values())
json.dump(res, open(os.path.join(out, 'selftest_loop.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if res['all_pass'] else 1)
