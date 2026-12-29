"""lab loop skeleton v1 (LOOP_DESIGN.md Part B): rounds of find -> check -> add -> retrain with the gates built in.
Report-only. The loop holds no reader code itself: the readers, maps and scores come through an API (dict of callables),
so the same loop runs the T0 fakes, the T1 CPU stand-in and, later, the T2 family (not yet: the checker 17:08).
Every refusal raises LoopRefused; every decision is a JSON line in the log (time from the OS clock).
v1 = the checker's six fixes of 17:08: confirmers never train on loop labels and are taught by another source (real public
labels vs paint); chance confirmation against a shifted confirmer map; a scrambled-label control per fold and round;
decisions logged (with input md5s) BEFORE hidden labels open; deny-list on every opened path (audit hook); B5's
next-round scoring crops; the number of tests made is counted and printed."""
import hashlib
import json
import os
import re
import subprocess
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import letter_rule as R  # noqa: E402  (A9(e)'s one decision rule)

DENY_CASE = ('/V2', '_V2', 'V2_')                                   # the V2 letter set (case as named)
DENY_ANY = ('sel33', 'sealed', 'quarantine', 'split_bb', 'in_ef/in/', 'valid1667', 'heldout', 'holdout', '_h1', '_h2',
            'h1_harness', 'eyeset')                                 # any case (the checker 17:08 adds the last seven)
DENY_RE = (re.compile(r'(^|/)ink_[^/]*\.tiff?$', re.I),)           # reader maps ink_*.tif
ALLOW = {'LABS/first_painters/data/teach/dials/V2.json'}   # the painter lab's paint dials, not the V2 set
CHANCE_SHARE = 0.2                                                  # A9(d): mean shifted <= 20 % of the real count
_ARMED = {'on': False}


class LoopRefused(Exception):
    pass


def md5f(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def now():
    return subprocess.run(['date', '+%Y-%m-%d %H:%M:%S'], capture_output=True, text=True).stdout.strip()


def guard_path(path):
    """B10: refuse any path on the deny-list. Returns the path if allowed."""
    p = os.path.abspath(os.fsdecode(path))
    if p in ALLOW:
        return p
    for d in DENY_CASE:
        if d in p:
            raise LoopRefused(f'deny-list: {d!r} in {p}')
    low = p.lower()
    for d in DENY_ANY:
        if d in low:
            raise LoopRefused(f'deny-list: {d!r} in {p}')
    for r in DENY_RE:
        if r.search(p):
            raise LoopRefused(f'deny-list: reader map {p}')
    return p


def _audit(event, args):
    if _ARMED['on'] and event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        guard_path(args[0])


def arm_deny_list():
    """B10 on every path: a process-wide audit hook checks every Python-level open() (numpy, json, tifffile ...).
    C-level readers (e.g. cv2.imread) are not seen: the API must not use them on data paths."""
    if not getattr(arm_deny_list, 'installed', False):
        sys.addaudithook(_audit)
        arm_deny_list.installed = True
    _ARMED['on'] = True


class Log:
    def __init__(self, path):
        self.path = path

    def __call__(self, **kw):
        kw = {'time': now(), **kw}
        with open(self.path, 'a') as f:
            f.write(json.dumps(kw, default=str) + '\n')
        return kw


class Ledger:
    """Labels added by the loop. B6: a label added in round r never judges round r or r+1."""

    def __init__(self):
        self.rows = []

    def add(self, rnd, fold, unit, crop, finders, confirmers, rule_md5, protected_hit):
        if protected_hit:
            raise LoopRefused(f'B5: label on protected papyrus (round {rnd}, fold {fold}, unit {unit})')
        self.rows.append(dict(key=f'{rnd}:{fold}:{unit}', round=rnd, fold=fold, unit=unit, crop=crop,
                              finders=tuple(finders), confirmers=tuple(confirmers), rule=rule_md5))

    def keys(self):
        return {x['key'] for x in self.rows}

    def for_training(self, rnd):
        """B7: round rnd's FINDERS may train on labels added in rounds < rnd (confirmers never: fix 1)."""
        return [x for x in self.rows if x['round'] < rnd]

    def for_scoring(self, rnd):
        """B6: round rnd may be judged only by labels added in rounds <= rnd - 2."""
        return [x for x in self.rows if x['round'] <= rnd - 2]


def check_scoring_set(rnd, scoring_labels):
    bad = [x for x in scoring_labels if x['round'] > rnd - 2]
    if bad:
        raise LoopRefused(f'B6: {len(bad)} label(s) from round >= {rnd - 1} in round {rnd} scoring set')


def check_no_overlap(readers, fold, fold_places, trained_places):
    for rd in readers:
        common = set(trained_places[rd]) & set(fold_places[fold])
        if common:
            raise LoopRefused(f'GP no-overlap: reader {rd} trained on {sorted(common)[:3]} which fold {fold} holds')


def check_confirmers(confirmers, finders, api, ledger_keys):
    """fix 1: a confirmer never trains on labels the loop added; ASK 2: it is taught ink by another source."""
    for c in confirmers:
        tl = set(api['trained_labels'](c))
        if tl:
            raise LoopRefused(f'A9 fix 1: confirmer {c} trained on {len(tl)} loop label(s) '
                              f'({len(tl & ledger_keys)} of this run)')
        for f in finders:
            if api['taught_by'](c) == api['taught_by'](f):
                raise LoopRefused(f'A9(c): confirmer {c} and finder {f} were both taught ink by {api["taught_by"](c)!r}')


def chance_ok(ch):
    """A9(e): letter_rule.chance_allows on the find step's counts (real, relocated, shifted)."""
    return R.chance_allows(ch['real'], ch['relocated'], ch['shifted'], CHANCE_SHARE)


def check_config(cfg):
    for k in ('bars_file', 'rule_file'):
        guard_path(cfg[k])
    if md5f(cfg['bars_file']) != cfg['bars_md5']:
        raise LoopRefused('B3: the bars file is not the frozen one (md5 differs)')
    if md5f(cfg['rule_file']) != cfg['rule_md5']:
        raise LoopRefused('A: the letter rule is not the filed one (md5 differs)')
    if cfg['scroll'] == '0211' and cfg.get('retrain', True):
        r = cfg.get('filed_selftrain')
        if not r or not os.path.exists(r['path']) or md5f(r['path']) != r['md5']:
            raise LoopRefused('B7 / (87) 3.4: retraining on 0211 labels needs its own test rules file (none or md5 differs)')
    if cfg.get('spend', 0):
        raise LoopRefused('B9: the loop spends nothing; write a request file for the checker instead')


def run(cfg, api, log):
    """api: dict of callables
       train(rnd, fold, labels) -> finder ids (trained on the fold's places + the loop labels given)
       confirmers(rnd, fold) -> confirmer ids (never given loop labels)
       trained_places(reader) -> place ids it trained on;   trained_labels(reader) -> loop-label keys it trained on
       taught_by(reader) -> what taught it ink ('paint' / 'real public labels' / ...)
       gate(reader, rnd, scoring_labels, read_fold) -> dict(pass=bool, faces=dict); its letters come from neither the
                                                    reader's training folds nor the read fold
       scrambled(rnd, fold) -> dict(word=...): the same rule with a scrambled-label reader on this fold
       find(rnd, fold, finders, confirmers) -> dict(word, p, units=[dict(unit, crop, confirmed, protected)],
                                                     chance=dict(real, relocated=[...], shifted=[...]))
       scoring_crops(rnd, fold) -> crop ids scored in round rnd for readers that train on this fold's labels
       inputs_md5(rnd, fold) -> dict;   begin(rnd, fold) (optional) -> called first for each fold and round
       hidden(rnd, fold, units) -> dict (dry test only; called AFTER the round's decisions are logged)"""
    check_config(cfg)
    arm_deny_list()
    log(event='start', scroll=cfg['scroll'], rounds=cfg['rounds'], bars_md5=cfg['bars_md5'], rule_md5=cfg['rule_md5'])
    ledger = Ledger()
    folds = cfg['folds']
    summary = []
    tests = {'excess': 0, 'scrambled': 0, 'chance': 0}
    for rnd in range(cfg['rounds']):
        row = {'round': rnd, 'folds': {}}
        stop_all = True
        for fold in folds:
            if 'begin' in api:
                api['begin'](rnd, fold)      # T1: the adapter's guard locks this fold's labels until its round line is logged
            others = [f for f in folds if f != fold]
            labels = ledger.for_training(rnd)
            if cfg['scroll'] == '0211' and labels and not cfg.get('filed_selftrain'):
                raise LoopRefused('B7: 0211 labels in training without a test rules')
            finders = [r for f in others for r in api['train'](rnd, f, [x for x in labels if x['fold'] == f])]
            confirmers = api['confirmers'](rnd, fold)
            tp = {r: api['trained_places'](r) for r in finders + confirmers}
            check_no_overlap(finders + confirmers, fold, folds, tp)
            check_confirmers(confirmers, finders, api, ledger.keys())
            sc = ledger.for_scoring(rnd)
            check_scoring_set(rnd, sc)
            gated = {r: api['gate'](r, rnd, sc, fold) for r in finders + confirmers}   # fold: the read fold (T1 plan 2)
            for r, g in gated.items():
                log(event='gate', round=rnd, fold=fold, reader=r, passed=g['pass'], faces=g.get('faces'))
            fin = [r for r in finders if gated[r]['pass']]
            con = [r for r in confirmers if gated[r]['pass']]
            if len(fin) < cfg['finder_min'] or len(con) < cfg['confirmer_min']:
                log(event='GATE STOP', round=rnd, fold=fold, finders=len(fin), confirmers=len(con))
                row['folds'][fold] = {'word': 'GATE STOP', 'added': 0}
                continue
            scr = api['scrambled'](rnd, fold)
            tests['scrambled'] += 1
            res = api['find'](rnd, fold, fin, con)
            tests['excess'] += 1
            units = res['units']
            word = res['word']
            if scr['word'] == 'EXCESS':
                word = 'CONTROL FAILED: a scrambled-label reader reads EXCESS here'
            added, skipped_next, allowed = 0, 0, False
            if word == 'EXCESS':
                tests['chance'] += 1
                allowed = chance_ok(res['chance'])
                if allowed:
                    nxt = set(api['scoring_crops'](rnd + 1, fold))   # crops scored in r+1 for readers that train on this fold's labels
                    for u in units:
                        if not u['confirmed']:
                            continue
                        if u['crop'] in nxt:
                            skipped_next += 1
                            continue
                        ledger.add(rnd, fold, u['unit'], u['crop'], fin, con, cfg['rule_md5'], u['protected'])
                        added += 1
                stop_all = stop_all and not allowed
            log(event='round', round=rnd, fold=fold, word=word, p=res.get('p'), scrambled=scr['word'],
                found=len(units), confirmed=sum(u['confirmed'] for u in units), chance=res.get('chance'),
                labels_allowed=allowed, added=added, skipped_next_round_scoring=skipped_next,
                inputs=api['inputs_md5'](rnd, fold))
            hid = api['hidden'](rnd, fold, units) if 'hidden' in api else None    # fix 4: only after the decisions
            if hid is not None:
                log(event='hidden', round=rnd, fold=fold, hidden=hid)
            row['folds'][fold] = {'word': word, 'found': len(units), 'added': added, 'hidden': hid}
        summary.append(row)
        p0 = [f.get('hidden') for f in summary[0]['folds'].values() if isinstance(f.get('hidden'), dict)]
        pr = [f.get('hidden') for f in row['folds'].values() if isinstance(f.get('hidden'), dict)]
        if rnd > 0 and p0 and pr:
            lo0 = min(h['precision_range'][0] for h in p0)
            if any(h['precision'] < lo0 for h in pr):
                log(event='STOP', round=rnd, why='B8(c) precision of added labels fell below round 0 lower end', lo0=lo0)
                break
        if stop_all:
            log(event='STOP', round=rnd, why='no fold added labels (null, control, chance or gate stops)')
            break
    log(event='end', rounds_run=len(summary), labels=len(ledger.rows), tests_made=tests)
    return summary, ledger, tests
