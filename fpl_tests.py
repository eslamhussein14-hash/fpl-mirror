#!/usr/bin/env python3
"""Regression tests for the closing audit. Run: python3 fpl_tests.py (needs a full git clone).
Each test works on a throwaway copy, so nothing in the repository changes."""
import csv, datetime as dt, json, os, pathlib, shutil, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parent; TMP = pathlib.Path(tempfile.mkdtemp()); R = []
def copy(name):
    d = TMP / name; subprocess.run(['git', 'clone', '-q', '--shared', str(ROOT), str(d)], check=True)
    shutil.rmtree(d / 'data'); shutil.copytree(ROOT / 'data', d / 'data')
    for f in ('fpl_model.py', 'fpl_system.py', 'config.json'): shutil.copy(ROOT / f, d / f)
    (d / 'data/last-updated.txt').write_text(dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')); return d
def edit(d, f, fn): p = d / 'data' / f; x = json.loads(p.read_text()); fn(x); p.write_text(json.dumps(x))
def model(d): r = subprocess.run([sys.executable, 'fpl_model.py', '.', '.o'], cwd=d, capture_output=True, text=True); return r
def past(d): return [tuple(r) for r in csv.reader(open(d / '.o/backtest_predictions.csv'))][1:]
def state(d, i): return next(r['state'] for r in csv.DictReader(open(d / '.o/player_states.csv')) if r['id'] == str(i))
OK = []                                                       # owned players who really lack data today: confirmed, so only the tested player can block
def decide(d, *a): r = subprocess.run([sys.executable, 'fpl_system.py', 'decide', *OK, *a], cwd=d, capture_output=True, text=True); return r.returncode, r.stdout
def test(name, ok, detail=''): R.append(bool(ok)); print('PASS' if ok else 'FAIL', name, detail)

base = copy('base'); assert model(base).returncode == 0, 'model does not run'; P0 = past(base)
boot = json.loads((base / 'data/bootstrap-static.json').read_text()); nxt = next(e['id'] for e in boot['events'] if e['is_next']); done = [e['id'] for e in boot['events'] if e['finished'] and e['data_checked']]

# 1 fixtures: later changes cannot reach earlier predictions
d = copy('fix_past')
def moved(fx):
    for f in [f for f in fx if f['event'] in done][:30]: f['event'] = min(38, f['event'] + 6)            # "postponed" after the event
    for f in [f for f in fx if f['event'] in done][-20:]: f['team_h'], f['team_a'] = f['team_a'], f['team_h']
edit(d, 'fixtures.json', moved); r = model(d); test('fixtures changed after a deadline do not change that deadline\'s predictions', r.returncode == 0 and past(d) == P0, f'({len(P0)} predictions compared)')
d = copy('blank')
def blank(fx):
    f = next(f for f in fx if f['event'] == nxt); f['event'] = f['kickoff_time'] = None; blank.teams = (f['team_h'], f['team_a'])
edit(d, 'fixtures.json', blank); r = model(d); S = {x['id']: x for x in csv.DictReader(open(d / '.o/projections.csv'))}; T = {e['id']: e['team'] for e in boot['elements']}
z = [float(x['next1']) for x in S.values() if T[int(x['id'])] in blank.teams]; test('a blank gameweek gives zero, labelled NO_MATCH', z and max(z) == 0 and any(state(d, x['id']) == 'NO_MATCH' for x in S.values() if T[int(x['id'])] in blank.teams), f'({len(z)} players)')

# 2 point in time: later results and live fields cannot reach earlier predictions
d = copy('future'); last = done[-1]
def scramble(x):
    for e in x['elements']: e['stats'].update(total_points=17, minutes=90, starts=1, expected_goal_involvements='3.0', expected_goals='2.0')
edit(d, f'live/gw{last}.json', scramble); model(d); a = [p for p in P0 if int(p[0]) <= last]; b = [p for p in past(d) if int(p[0]) <= last]; test(f'GW{last} results do not change any prediction made up to GW{last}', a == b, f'({len(a)} compared)')
d = copy('crowd')
def crowd(x):
    for e in x['elements']: e.update(selected_by_percent='50.0', transfers_in_event=10 ** 6, transfers_out_event=0)
edit(d, 'bootstrap-static.json', crowd); model(d); key = lambda d: [(r['id'], r['next1'], r['next4']) for r in csv.DictReader(open(d / '.o/projections.csv'))]; test('ownership and net transfers do not affect projections', key(d) == key(base))
g = done[-1]; dl = boot['events'][g - 1]['deadline_time']; ref = subprocess.run(['git', '-C', str(ROOT), 'log', '-1', '--before=' + dl, '--format=%cI', '--', 'data/bootstrap-static.json'], capture_output=True, text=True).stdout.strip()
test('the snapshot used was committed before the deadline', dt.datetime.fromisoformat(ref) < dt.datetime.fromisoformat(dl.replace('Z', '+00:00')), f'(GW{g}: {ref})')

# 3 every owned player is accounted for
st = json.loads((base / 'data/derived/league-state.json').read_text()); cfg = json.loads((base / 'config.json').read_text()); me = next(e for e in st['entries'] if e['entry'] == cfg['entry_id']); own = [p['element_id'] for p in me['squad']]
E = {e['id']: e for e in boot['elements']}; pick = next(i for i in own if E[i]['element_type'] == 3 and E[i]['minutes'] > 900 and state(base, i) == 'PROJECTED')
OK += [f'zero={i}' for i in own if state(base, i) == 'INSUFFICIENT']; rc, out = decide(base)
test('complete data gives a recommendation', rc == 0 and 'Starting:' in out, '' if rc == 0 else out[-200:])
def case(name, boot_fn=None, live_fn=None, want=None, stop=True, args=()):
    d = copy(name.replace(' ', '_')[:30])
    if boot_fn: edit(d, 'bootstrap-static.json', lambda x: boot_fn(next(e for e in x['elements'] if e['id'] == pick), x))
    for q in done:
        if live_fn: edit(d, f'live/gw{q}.json', lambda x: live_fn(q, x))
    m = model(d); s = state(d, pick) if m.returncode == 0 else 'MODEL STOPPED'; rc, out = decide(d, *args); blocked = rc != 0 and 'NO RECOMMENDATION' in out and 'Starting:' not in out
    named = E[pick]['web_name'] in out if stop and s != 'MODEL STOPPED' else True; test(name, (s in want if want else True) and blocked == stop and named, f'(state {s})')
def mins(vals):
    def f(q, x):
        for e in x['elements']:
            if e['id'] == pick: e['stats'].update(minutes=vals(q), starts=int(vals(q) >= 60), total_points=min(e['stats']['total_points'], 2) if vals(q) else 0)
    return f
tot = lambda vals: lambda e, x: e.update(minutes=sum(vals(q) for q in done), total_points=0)
low = lambda q: 50 if q in done[:4] else 0; back = lambda q: 90 if q < done[-1] - 7 else 10 if q == done[-1] else 0; never = lambda q: 0
case('fit player with 200 season minutes and none recently blocks advice', tot(low), mins(low), ['INSUFFICIENT'])
case('returning player with 10 recent minutes blocks advice', tot(back), mins(back), ['INSUFFICIENT'])
case('the same player confirmed as not playing is allowed', tot(back), mins(back), ['INSUFFICIENT'], stop=False, args=(f'zero={pick}',))
case('missing value blocks advice', lambda e, x: e.update(ep_next=None), None, ['MISSING_DATA'])
case('player absent from the source blocks advice', None, lambda q, x: x.update(elements=[e for e in x['elements'] if e['id'] != pick]), ['MISSING_DATA', 'MODEL STOPPED'])
case('confirmed unavailable is a known zero', lambda e, x: e.update(status='u', chance_of_playing_next_round=0, news='Left the club'), None, ['UNAVAILABLE'], stop=False)
case('fit but never played is a known zero', tot(never), mins(never), ['ZERO'], stop=False)
case('unknown status code stops the model', lambda e, x: e.update(status='zz'), None, ['MODEL STOPPED'])
d = copy('stale'); (d / 'data/last-updated.txt').write_text('2026-12-30T00:00:00Z'); rc, out = decide(d); test('data over 12 hours old gives no advice', rc != 0 and 'NO RECOMMENDATION' in out)

# 4 publishing is all or nothing
d = copy('publish'); code = '''
import fpl_system as F, json
F.save_new('x/good.csv', 'ok'); F.publish(); (F.DATA / 'x/table.csv').write_text('previous valid')
def half(): F.write_csv('x/table.csv', ['new'], []); F.save_new('x/half.csv', 'partial'); raise RuntimeError('server error')
def never(): F.save_new('x/never.csv', 'x')
s = F.run_all([('first', lambda: F.save_new('x/first.csv', 'ok'), True), ('half', half, True), ('never', never, True)])
e = lambda n: (F.DATA / 'x' / n).exists(); j = json.loads((F.DATA / 'run_status.json').read_text())
print(s == j['state'] == 'FAILED' and e('first.csv') and not e('half.csv') and not e('never.csv') and (F.DATA / 'x/table.csv').read_text() == 'previous valid' and 'half' in j['failed'][0])
s = F.run_all([('optional', half, False), ('later', lambda: None, True)]); print(s == 'PARTIAL')
try: F.save_new('x/good.csv', 'changed'); print(False)
except FileExistsError: print(True)
'''; v = [x for x in subprocess.run([sys.executable, '-c', code], cwd=d, capture_output=True, text=True).stdout.split('\n') if x in ('True', 'False')]
v += ['False'] * (3 - len(v)); test('a failed stage publishes nothing, keeps old files and marks the run FAILED', v[0] == 'True'); test('an optional failure marks the run PARTIAL, not SUCCESS', v[1] == 'True'); test('a saved record cannot be overwritten', v[2] == 'True')
shutil.rmtree(TMP, ignore_errors=True); print(f'{sum(R)} of {len(R)} regression tests passed'); sys.exit(0 if all(R) else 1)
