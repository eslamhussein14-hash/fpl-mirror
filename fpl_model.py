#!/usr/bin/env python3
"""FPL validation and projection, v1.4 (2027-01-01).

v1.4, closing audit: past team ratings use only matches finished in the fixture list
archived before each deadline; the ownership and net-transfer signal is removed (no
gain on data with proven pre-deadline timestamps); every player gets an explicit state.
Earlier versions: v1.3 upload 85532bcc, v1.2 ecdeaf20, v1.1 e7e0b073, v1.0 fpl_validate.py.

Usage: python3 fpl_model.py <full git clone of the fpl-mirror fork> [out_dir]
Needs numpy and the repo's git history: each past gameweek is predicted from
the last snapshot committed BEFORE its deadline, so no future data leaks in.

Stages: 1 collect  2 validate (stops on HIGH failures)  3 features
        4 walk-forward ridge  5 backtest against baselines  6 report files
Writes validation_log.csv, backtest.csv, projections.csv.
"""
import csv, datetime as dt, json, re, subprocess, sys, pathlib
from collections import defaultdict
import numpy as np

REPO = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else '.')
OUT.mkdir(parents=True, exist_ok=True)
NOW = dt.datetime.now(dt.timezone.utc)
RIDGE, SHRINK_MIN, FIRST_GW, MIN_RECENT = 50.0, 900, 7, 30   # fixed in advance, not tuned
POS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
VERSION = '1.4'
class Missing(Exception): pass
def num(x, field='value'):
    if x in (None, ''): raise Missing(field)
    return float(x)
load = lambda p: json.loads((REPO / 'data' / p).read_text())
git = lambda *a: subprocess.run(['git', '-C', str(REPO), *a], capture_output=True, text=True, check=True).stdout

# 1 collect -----------------------------------------------------------------
boot, fixtures = load('bootstrap-static.json'), load('fixtures.json')
events = {e['id']: e for e in boot['events']}
done = [g for g in events if events[g]['finished'] and events[g]['data_checked']]
nxt = next((g for g in events if events[g]['is_next']), None)
if nxt is None: sys.exit('no gameweek left to predict: the season is over')
live = {g: {e['id']: e['stats'] for e in load(f'live/gw{g}.json')['elements']} for g in done}
snap, snap_time, fix_then = {}, {}, {}
for g in done:
    ref = git('log', '-1', '--before=' + events[g]['deadline_time'], '--format=%H %cI', '--', 'data/bootstrap-static.json').split()
    if ref:
        fr = git('log', '-1', '--before=' + events[g]['deadline_time'], '--format=%H', '--', 'data/fixtures.json').strip()
        if fr: fix_then[g] = json.loads(git('show', fr + ':data/fixtures.json'))
        b = json.loads(git('show', ref[0] + ':data/bootstrap-static.json'))
        if [e['id'] for e in b['events'] if e['is_next']] == [g]:
            snap[g], snap_time[g] = {e['id']: e for e in b['elements']}, ref[1]
snap[nxt] = {e['id']: e for e in boot['elements']}

# 2 validate ----------------------------------------------------------------
log = []
MONTH = {m: i + 1 for i, m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}
season0 = int(boot['events'][0]['deadline_time'][:4])
STATUS = {'a': 1.0, 'd': .5, 'i': 0.0, 's': 0.0, 'u': 0.0, 'n': 0.0}   # used only when FPL gives no percentage
def availability(e, g, h):
    """chance of being available in each of the next h gameweeks"""
    c, st = e['chance_of_playing_next_round'], e['status']; gone = st in ('u', 'n')     # u = left the club, n = not eligible
    if st not in STATUS: raise Missing(f'status {st!r}')
    now = 0 if gone else STATUS[st] if c is None else c / 100; out = [now]
    m = re.search(r'(?:back|until) (\d{1,2}) (\w{3})', e['news'] or '')
    back = f"{season0 + (MONTH[m[2]] < 7)}-{MONTH[m[2]]:02}-{int(m[1]):02}" if m and m[2] in MONTH else None
    for k in range(1, h):
        if e['status'] == 'a': out.append(now)
        elif gone: out.append(0)
        elif back: out.append(float(events[min(g + k, 38)]['deadline_time'][:10] >= back))
        else: out.append(max(now, (.5, .6, .7)[k - 1]) if now > 0 else (.15, .25, .35)[k - 1])
    return out
def check(ok, sev, var, expected, got, src, todo):
    if not ok: log.append([NOW.isoformat(timespec='seconds'), var, expected, got, src, sev, todo])
updated = dt.datetime.fromisoformat((REPO / 'data/last-updated.txt').read_text().strip().replace('Z', '+00:00'))
age = (NOW - updated).total_seconds() / 3600
check(age <= 12, 'HIGH', 'snapshot age (h)', '<=12', f'{age:.1f}', 'last-updated.txt', 'run the snapshot workflow')
check(len(fixtures) == 380, 'HIGH', 'fixture count', 380, len(fixtures), 'fixtures.json', 'refetch fixtures')
for g in done:
    check(g in snap, 'MEDIUM', f'GW{g} pre-deadline snapshot', 'present', 'missing', 'git history', 'GW left out of backtest')
ids = [e['id'] for e in boot['elements']]; clubs = {t['id'] for t in boot['teams']}
check(len(ids) == len(set(ids)), 'HIGH', 'duplicate player ids', 0, len(ids) - len(set(ids)), 'bootstrap', 'refetch')
check(len(clubs) == 20, 'HIGH', 'clubs', 20, len(clubs), 'bootstrap', 'refetch')
if done and done[-1] in snap:
    lost = set(snap[done[-1]]) - set(ids); check(not lost, 'MEDIUM', 'players missing since last deadline', 0, len(lost), 'bootstrap', 'check ids')
for f in fixtures:
    check(f['event'] is None or f['event'] in events, 'HIGH', f"fixture {f['id']} gameweek", '1-38', f['event'], 'fixtures.json', 'refetch')
    if f['event'] in events and f['kickoff_time']: check(f['kickoff_time'] >= events[f['event']]['deadline_time'], 'MEDIUM', f"fixture {f['id']} starts before its deadline", events[f['event']]['deadline_time'], f['kickoff_time'], 'fixtures.json', 'gameweek mapping')
for g in done[-1:]:
    for i, x in live[g].items():
        for k in ('minutes', 'total_points', 'starts', 'expected_goals', 'expected_goal_involvements'):
            check(x.get(k) not in (None, ''), 'MEDIUM', f'GW{g} player {i} {k}', 'present', 'MISSING', f'live/gw{g}.json', 'player excluded, not set to zero')
        check(x.get('expected_goals') in (None, '') or 0 <= float(x['expected_goals']) < 6, 'MEDIUM', f'GW{g} player {i} xG', '0-6', x.get('expected_goals'), f'live/gw{g}.json', 'impossible value')
per = defaultdict(int)
for f in fixtures:
    if f['event']: per[f['event'], f['team_h']] += 1; per[f['event'], f['team_a']] += 1
for g in events:
    for t in boot['teams']:
        n = per[g, t['id']]
        check(n == 1, 'LOW', f"GW{g} {t['short_name']} fixtures", 1, n, 'fixtures.json', 'blank or double gameweek: confirm')
for i, e in snap[nxt].items():
    s = [sum(live[g].get(i, {}).get(k, 0) for g in done) for k in ('minutes', 'total_points')]
    check(s == [e['minutes'], e['total_points']], 'MEDIUM', e['web_name'] + ' minutes/points total', s, [e['minutes'], e['total_points']], 'live vs bootstrap', 'points correction or stale live file')
    check(e['element_type'] in POS and e['team'] in clubs, 'HIGH', e['web_name'] + ' position/club', 'valid', (e['element_type'], e['team']), 'bootstrap', 'refetch')
    check(e['status'] in STATUS, 'HIGH', e['web_name'] + ' status', '/'.join(STATUS), e['status'], 'bootstrap', 'new status code: update the rules')
    check(e['status'] == 'a' or e['chance_of_playing_next_round'] is not None, 'MEDIUM', e['web_name'] + ' chance of playing', 'present', 'MISSING', 'bootstrap', 'default for the status used')
    check(35 <= e['now_cost'] <= 180, 'HIGH', e['web_name'] + ' price', '3.5-18.0', e['now_cost'] / 10, 'bootstrap', 'refetch')
    for g in done[-1:]:
        if g in snap and i in snap[g]:
            check(snap[g][i]['team'] == e['team'], 'LOW', e['web_name'] + ' club', snap[g][i]['team'], e['team'], 'bootstrap', 'transfer: history is from old club')
def write(name, head, rows):
    with open(OUT / name, 'w', newline='') as fh: w = csv.writer(fh); w.writerow(head); w.writerows(rows)
LOGHEAD = ['timestamp', 'variable', 'expected', 'retrieved', 'source', 'severity', 'investigate']
write('validation_log.csv', LOGHEAD, log)
if any(r[5] == 'HIGH' for r in log): sys.exit('HIGH validation failure, no projections made. See validation_log.csv')

# 3 features ----------------------------------------------------------------
def schedule(fx):
    d = defaultdict(list)
    for f in fx:
        if f['event']:
            d[f['event'], f['team_h']].append((f['team_a'], 1.1)); d[f['event'], f['team_a']].append((f['team_h'], .9))
    return d
fix_then[nxt] = fixtures
planned = {g: schedule(f) for g, f in fix_then.items()}                                  # what was scheduled, as known then
played_then = {g: schedule([x for x in f if x['finished']]) for g, f in fix_then.items()}   # what had been played, as known then
for g in done:
    if g in snap and g not in planned: del snap[g]; check(False, 'MEDIUM', f'GW{g} archived fixtures', 'present', 'MISSING', 'git history', 'gameweek left out of the backtest')
xgf = defaultdict(float)
for g in done:
    for i, s in live[g].items():
        if g in snap and i in snap[g]: xgf[g, snap[g][i]['team']] += num(s['expected_goals'])
def ratings(g):
    past = [q for q in done if q < g]; games = played_then[g]; mu = np.mean([xgf[q, t] for q in past for t in range(1, 21)]); A, D = {}, {}
    for t in range(1, 21):
        a = [xgf[q, t] for q in past for _ in games[q, t]]; d = [xgf[q, o] for q in past for o, _ in games[q, t]]
        A[t] = (sum(a) + 6 * mu) / (len(a) + 6) / mu; D[t] = (sum(d) + 6 * mu) / (len(d) + 6) / mu
    return A, D
def build(g, h):
    past = [q for q in done if q < g]; A, D = ratings(g); R = []; plan = planned[g]
    for i, e in snap[g].items():
        st = [live[q].get(i, {}) for q in past]; m = [s.get('minutes', 0) for s in st]; p = [s.get('total_points', 0) for s in st]
        if sum(m[-5:]) < MIN_RECENT: continue
        try:
            avs = availability(e, g, h); av = sum(avs) / h; nf = [len(plan[q, e['team']]) for q in range(g, g + h)]
            R.append(dict(g=g, i=i, name=e['web_name'], pos=e['element_type'], cost=e['now_cost'] / 10, sm=sum(m), sp=sum(p), m3=sum(m[-3:]) / 3, m5=m[-5:], s5=[s.get('starts', 0) for s in st[-5:]], yellows=e['yellow_cards'], av=av, avs=avs, nf=nf,
                season=sum(p) / len(p) * h, form5=sum(p[-5:]) / 5 * h, ep=num(e['ep_next']) * h, xgi=sum(num(s.get('expected_goal_involvements'), 'xG involvement') for s in st if s)   # {} = not registered yet
                 / sum(m) * 90,
                fix=sum(((D[o] if e['element_type'] >= 3 else 2 - A[o]) * k) for q in range(g, g + h) for o, k in plan[q, e['team']]) / h))
            played = [(s['minutes'], s['starts']) for s in st if s.get('minutes', 0) > 0]; zero = next((k for k, v in enumerate(reversed(m[-6:])) if v > 0), 6)
            R[-1]['ret'] = [sum(s > 0 for _, s in played) / len(played), sum(v for v, _ in played) / len(played) / 90, zero / 5, float(m[-1] > 0 and sum(v == 0 for v in m[-6:-1]) >= 3), sum(s > 0 for _, s in played[-8:]) / len(played[-8:])]
        except Missing as x:
            if R and R[-1]['i'] == i: R.pop()
            check(False, 'MEDIUM', f"GW{g} {e['web_name']} {x}", 'present', 'MISSING', 'snapshot', 'player excluded, not set to zero')
    for k in POS:
        v = [r for r in R if r['pos'] == k]; mu = sum(r['sp'] for r in v) / sum(r['sm'] for r in v)
        for r in v:
            r['rate'] = (r['sp'] + mu * SHRINK_MIN) / (r['sm'] + SHRINK_MIN)
            r['shrunk'] = r['rate'] * r['m3'] * h * r['av']      # kept as a baseline
    for r in R:
        r['h'] = h
        r['xm'] = [1, *(v / 90 for v in r['m5']), r['sm'] / len(past) / 90, sum(r['s5']) / 5, r['s5'][-1], r['av'], r['av'] * r['m5'][-1] / 90, r['cost'], r['pos'] == 1, r['pos'] == 2, r['pos'] == 4, *r['ret']]
        if g + h - 1 <= done[-1]:
            r['y'] = sum(live[q].get(r['i'], {}).get('total_points', 0) for q in range(g, g + h))
            r['ym'] = sum(live[q].get(r['i'], {}).get('minutes', 0) for q in range(g, g + h)) / h
    return R

# 4 walk-forward ridge: trained only on windows that had finished ------------
def ridge(R, xk, yk):
    X = np.array([r[xk] for r in R], float); y = np.array([r[yk] for r in R], float)
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1; mu[0], sd[0] = 0, 1; Z = (X - mu) / sd
    P = np.eye(Z.shape[1]) * RIDGE; P[0, 0] = 0; w = np.linalg.solve(Z.T @ Z + P, Z.T @ y)
    return lambda r: float((np.array(r[xk], float) - mu) / sd @ w)
def features(r, mins):
    em = min(90, max(0, mins(r))) * (r['av'] > 0); h = r['h']; s = r['rate'] * em * h; r['em'] = em
    r['x'] = [1, s, r['season'], r['ep'], r['xgi'] * em / 90 * h, r['cost'], (r['fix'] - 1) * s, em / 90, r['av'], r['pos'] == 1, r['pos'] == 2, r['pos'] == 4]
def fit(R):
    mins = ridge(R, 'xm', 'ym')
    for r in R: features(r, mins)
    pts = ridge(R, 'x', 'y')
    def predict(r):
        features(r, mins); return pts(r) if r['av'] > 0 and sum(r['nf']) else 0.0      # out, or no match
    return predict

proj, bt, cal, spread, past_pred = defaultdict(dict), [], [], {}, []
for h in (1, 4):
    W = {g: build(g, h) for g in done if g >= FIRST_GW and g in snap and g + h - 1 <= done[-1]}; test = []
    for g in W:
        tr = [q for q in W if q + h <= g]
        if len(tr) < 2: continue
        m = fit([r for q in tr for r in W[q]])
        for r in W[g]: v = m(r); test.append({**r, 'model': v}); past_pred.append([g, h, r['i'], f'{v:.6f}'])
    # 5 backtest
    cal += [[h, f'{a}-{b}', len(z), round(np.mean([r['model'] for r in z]), 2), round(np.mean([r['y'] for r in z]), 2), round(np.std([r['y'] - r['model'] for r in z]), 2)]
            for a, b in zip((-9, 1, 2, 3, 4, 5, 6), (1, 2, 3, 4, 5, 6, 99)) for z in [[r for r in test if a * h ** .9 <= r['model'] < b * h ** .9]] if len(z) >= 20]
    band = {k: [float(np.std([r['y'] - r['model'] for r in test if r['pos'] == k and lo <= r['em'] < hi] or [np.nan])) for lo, hi in ((0, 45), (45, 75), (75, 91))] for k in POS}; spread[h] = band
    for lab, T in [('ALL', test)] + [(POS[k], [r for r in test if r['pos'] == k]) for k in POS] + [(f'GW{g}', [r for r in test if r['g'] == g]) for g in W] + [(f'price {a}-{b}', [r for r in test if a <= r['cost'] < b]) for a, b in ((0, 5.5), (5.5, 8), (8, 20))] + [(f'minutes {a}-{b}', [r for r in test if a <= r['em'] < b]) for a, b in ((0, 45), (45, 75), (75, 91))]:
        if len(T) < 20: continue
        for k in ('season', 'form5', 'ep', 'shrunk', 'model'):
            e = np.array([r[k] - r['y'] for r in T])
            bt.append([h, lab, k, len(T), *(round(float(v), 2) for v in (abs(e).mean(), (e ** 2).mean() ** .5, e.mean(), np.corrcoef([r[k] for r in T], [r['y'] for r in T])[0, 1]))])
    m = fit([r for g in W for r in W[g]])
    for r in build(nxt, h): p = m(r); proj[r['i']].update(r, **{f'p{h}': p, f'em{h}': r['em']})
# 6 report
def state(i, e):
    """Every player gets exactly one state. Absence of a projection is never a zero."""
    st = [live[q].get(i) for q in done]; recent = [x['minutes'] for x in st[-5:] if x]; have = [x for x in st if x]
    out4 = not any(availability(e, nxt, 4)); out1 = availability(e, nxt, 1)[0] == 0; nf = [len(planned[nxt][q, e['team']]) for q in range(nxt, nxt + 4)]
    if out4: return 'UNAVAILABLE', 'confirmed out for four gameweeks: ' + (e['news'] or e['status'])
    if out1: return ('UNAVAILABLE_NOW', 'out this gameweek, may return: ' + (e['news'] or e['status'])) if i in proj else ('INSUFFICIENT', 'out now and could return, too few recent minutes to project')
    if i in proj: return ('NO_MATCH', 'no fixture this gameweek') if nf[0] == 0 else ('PROJECTED', '')
    if not have or len(recent) < min(5, len(done)): return 'MISSING_DATA', 'match records are missing'
    if e['minutes'] == 0 and all(x['minutes'] == 0 for x in have): return 'ZERO', 'fit, but has not played this season'
    if any(f"{e['web_name']} " in str(r[1]) and r[1].startswith(f'GW{nxt} ') for r in log): return 'MISSING_DATA', 'a required value is missing'
    return 'INSUFFICIENT', f"only {sum(recent)} minutes in the last five gameweeks"
write('player_states.csv', ['id', 'player', 'state', 'reason'], [[i, e['web_name'], *state(i, e)] for i, e in snap[nxt].items()])
write('backtest_predictions.csv', ['predicted_for_gw', 'horizon', 'id', 'prediction'], past_pred)
write('calibration.csv', ['horizon', 'projected_band_1gw_units', 'n', 'mean_projected', 'mean_actual', 'typical_error'], cal)
write('validation_log.csv', LOGHEAD, log)
write('backtest.csv', ['horizon_gws', 'group', 'method', 'n', 'MAE', 'RMSE', 'bias', 'corr'], bt)
write('projections.csv', ['made_utc', 'data_utc', 'next_gw', 'id', 'player', 'pos', 'price', 'next1', 'next4', 'last3_mins', 'availability', 'exp_mins', 'yellows', 'model_version', 'typical_error1', 'typical_error4', 'state'],
      [[NOW.isoformat(timespec='seconds'), updated.isoformat(), nxt, r['i'], r['name'], POS[r['pos']], r['cost'], round(r['p1'], 2), round(r['p4'], 2), round(r['m3']), r['avs'][0], round(r['em1']), r['yellows'], VERSION, *(round(spread[h][r['pos']][0 if r[f'em{h}'] < 45 else 1 if r[f'em{h}'] < 75 else 2], 1) for h in (1, 4)), 'ESTIMATED']
       for r in sorted(proj.values(), key=lambda r: -r['p4'])])
print(f'GW{nxt}: {len(proj)} projections, {len(log)} log entries, data {updated}')
for r in bt:
    if r[1] == 'ALL': print(r)
