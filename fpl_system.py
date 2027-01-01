#!/usr/bin/env python3
"""FPL system: top-200 tracker, prediction archive, squad optimizer, league simulator.

  python3 fpl_system.py all       every step that is due (used by GitHub Actions)
  python3 fpl_system.py elite     capture the top-200 cohort and squads (needs the FPL API)
  python3 fpl_system.py archive   save projections before a deadline, score old ones
  python3 fpl_system.py decide    squad options and league simulation -> data/reports/

Rules: captured files are never overwritten. The cohort for gameweek N is fixed from
the ranking after N-1, so results are never judged on managers picked with hindsight.
Managers are stored by entry id, rank and points only, without names.
"""
import csv, datetime as dt, itertools, json, pathlib, subprocess, sys, time, urllib.request, urllib.error
from collections import Counter, defaultdict
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent; DATA = ROOT / 'data'; API = 'https://fantasy.premierleague.com/api'
NOW = dt.datetime.now(dt.timezone.utc); STAMP = NOW.strftime('%Y%m%dT%H%M%SZ')
COHORT, PAUSE, FT_VALUE, BENCH = 200, .25, 1.0, .1     # FT_VALUE and BENCH are judgment, not fitted
POS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
load = lambda p: json.loads((DATA / p).read_text())
when = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00'))

def save_new(path, obj):
    """Write once; an existing file is never changed."""
    p = DATA / path; p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'x') as fh: fh.write(obj if isinstance(obj, str) else json.dumps(obj, separators=(',', ':')))
    print('saved', path)
def write_csv(path, head, rows):
    p = DATA / path; p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', newline='') as fh: w = csv.writer(fh); w.writerow(head); w.writerows(rows)
def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(API + url, headers={'User-Agent': 'fpl-mirror (personal use)'}), timeout=40) as r:
                time.sleep(PAUSE); return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            err = e
        except Exception as e: err = e
        time.sleep(3 * 2 ** k)
    raise RuntimeError(f'{url}: {err}')
def timeline(boot):
    ev = {e['id']: e for e in boot['events']}
    return ev, next((g for g in ev if ev[g]['is_next']), None), next((g for g in ev if ev[g]['is_current']), None)

# ---- top 200 ---------------------------------------------------------------
def elite():
    boot = get('/bootstrap-static/'); ev, nxt, cur = timeline(boot)
    if nxt and cur and ev[cur]['finished'] and ev[cur]['data_checked'] and NOW < when(ev[nxt]['deadline_time']) and not (DATA / f'elite/cohort_gw{nxt:02}.json').exists():
        rows = []
        for page in range(1, COHORT // 50 + 1):
            s = get(f'/leagues-classic/314/standings/?page_standings={page}')
            rows += [{'entry': r['entry'], 'rank': r['rank_sort'], 'total': r['total']} for r in s['standings']['results']]
        if len({r['entry'] for r in rows}) < COHORT * .98: raise RuntimeError(f'cohort incomplete: {len(rows)}')
        save_new(f'elite/cohort_gw{nxt:02}.json', {'captured_utc': NOW.isoformat(timespec='seconds'), 'ranking_after_gw': cur, 'managers': rows[:COHORT]})
    c = DATA / f'elite/cohort_gw{cur:02}.json'
    if cur and c.exists() and not (DATA / f'elite/squads_gw{cur:02}.json').exists():
        out, missing = [], []
        for m in json.loads(c.read_text())['managers']:
            e = m['entry']; p = get(f'/entry/{e}/event/{cur}/picks/')
            if p is None:
                missing.append(e)
                if len(missing) > 10: print('squads not published yet'); return
                continue
            t = [x for x in get(f'/entry/{e}/transfers/') or [] if x['event'] == cur]
            out.append({'entry': e, 'rank': m['rank'], 'chip': p['active_chip'], 'hit': p['entry_history']['event_transfers_cost'], 'n_transfers': p['entry_history']['event_transfers'],
                        'xi': [q['element'] for q in p['picks'] if q['position'] <= 11], 'bench': [q['element'] for q in p['picks'] if q['position'] > 11],
                        'captain': next(q['element'] for q in p['picks'] if q['is_captain']), 'vice': next(q['element'] for q in p['picks'] if q['is_vice_captain']),
                        'transfers': [[x['element_out'], x['element_in'], x['time']] for x in t]})
        save_new(f'elite/squads_gw{cur:02}.json', {'captured_utc': NOW.isoformat(timespec='seconds'), 'gameweek': cur, 'missing': missing, 'managers': out})

def elite_tables():
    boot = load('bootstrap-static.json'); ev, _, _ = timeline(boot); E = {e['id']: e for e in boot['elements']}; prev, score = None, []
    groups = [('1-20', 1, 20), ('21-50', 21, 50), ('51-100', 51, 100), ('101-200', 101, 10 ** 9)]
    for f in sorted((DATA / 'elite').glob('squads_gw*.json')):
        s = json.loads(f.read_text()); g, M = s['gameweek'], s['managers']; n = len(M)
        keep = [m for m in M if m['chip'] not in ('freehit', 'wildcard')]                 # chip squads distort transfer signals
        own = Counter(p for m in M for p in m['xi'] + m['bench']); cap = Counter(m['captain'] for m in M)
        buy, sell = (Counter(t[k] for m in keep for t in m['transfers']) for k in (1, 0)); gown = {}
        for lab, a, b in groups:
            G = [m for m in M if a <= m['rank'] <= b]; c = Counter(p for m in G for p in m['xi'] + m['bench']); gown[lab] = (c, max(len(G), 1))
        rows = [[g, i, E[i]['web_name'], POS[E[i]['element_type']], round(own[i] / n * 100, 1), '' if prev is None else round(own[i] / n * 100 - prev.get(i, 0), 1),
                 *(round(gown[l][0][i] / gown[l][1] * 100) for l, _, _ in groups), round(buy[i] / max(len(keep), 1) * 100, 1), round(sell[i] / max(len(keep), 1) * 100, 1), round(cap[i] / n * 100, 1), E[i]['selected_by_percent']]
                for i in set(own) | set(buy) | set(sell)]
        write_csv(f'elite/ownership_gw{g:02}.csv', ['gw', 'id', 'player', 'pos', 'top200_pct', 'change', *('r' + l for l, _, _ in groups), 'bought_pct', 'sold_pct', 'captain_pct', 'overall_pct_now'], sorted(rows, key=lambda r: -r[4]))
        prev = {i: own[i] / n * 100 for i in own}
        live = lambda q: {e['id']: e['stats']['total_points'] for e in load(f'live/gw{q}.json')['elements']} if q in ev and ev[q]['data_checked'] and (DATA / f'live/gw{q}.json').exists() else None
        P = live(g); P4 = [live(q) for q in range(g, g + 4)]
        if P is None: continue
        d = lambda c, k: (lambda top: sum(P[i] * v for i, v in top) / max(sum(v for _, v in top), 1))(c.most_common(k))
        top_cap = cap.most_common(1)[0][0]; r20 = Counter(m['captain'] for m in M if m['rank'] <= 20).most_common(1)[0][0]
        four = lambda c: round(np.mean([sum(x.get(i, 0) for x in P4) for i, _ in c.most_common(10)]), 2) if all(P4) and c else ''
        score.append([g, n, E[top_cap]['web_name'], P[top_cap], E[r20]['web_name'], P[r20], P.get(411, 0), round(d(buy, 10), 2), round(d(sell, 10), 2), four(buy), four(sell), round(np.mean([m['hit'] for m in M]), 2), dict(Counter(m['chip'] for m in M if m['chip']))])
    if score: write_csv('elite/scoreboard.csv', ['gw', 'managers', 'top200_captain', 'pts', 'top20_captain', 'pts20', 'haaland_pts', 'top10_buys_next1', 'top10_sells_next1', 'top10_buys_next4', 'top10_sells_next4', 'avg_hit', 'chips'], score)

# ---- projections -----------------------------------------------------------
def projections():
    out = ROOT / '.fpl_out'; r = subprocess.run([sys.executable, str(ROOT / 'fpl_model.py'), str(ROOT), str(out)], capture_output=True, text=True)
    print(r.stdout.splitlines()[0] if r.stdout else r.stderr[-400:])
    return None if r.returncode else list(csv.DictReader(open(out / 'projections.csv')))
def archive():
    boot = load('bootstrap-static.json'); ev, nxt, _ = timeline(boot)
    if nxt and dt.timedelta(0) < when(ev[nxt]['deadline_time']) - NOW < dt.timedelta(hours=36) and projections():
        save_new(f'predictions/gw{nxt:02}/{STAMP}.csv', (ROOT / '.fpl_out/projections.csv').read_text())
    rows = []
    for d in sorted((DATA / 'predictions').glob('gw*')):
        g = int(d.name[2:]); files = [f for f in sorted(d.glob('*.csv')) if dt.datetime.strptime(f.stem, '%Y%m%dT%H%M%SZ').replace(tzinfo=dt.timezone.utc) < when(ev[g]['deadline_time'])]
        if not files: continue
        P = list(csv.DictReader(open(files[-1])))
        for h, k in ((1, 'next1'), (4, 'next4')):
            if all(q in ev and ev[q]['data_checked'] and (DATA / f'live/gw{q}.json').exists() for q in range(g, g + h)):
                L = [{e['id']: e['stats']['total_points'] for e in load(f'live/gw{q}.json')['elements']} for q in range(g, g + h)]
                e = np.array([float(p[k]) - sum(x.get(int(p['id']), 0) for x in L) for p in P]); rows.append([g, h, files[-1].name, len(e), *(round(float(v), 2) for v in (abs(e).mean(), (e ** 2).mean() ** .5, e.mean()))])
    if rows: write_csv('predictions/scores.csv', ['gw', 'horizon', 'file', 'n', 'MAE', 'RMSE', 'bias'], rows)

# ---- squad optimizer -------------------------------------------------------
def squad_options(P):
    boot = load('bootstrap-static.json'); ev, nxt, _ = timeline(boot); E = {e['id']: e for e in boot['elements']}; st = load('derived/league-state.json')
    me = next(e for e in st['entries'] if e['entry'] == json.loads((ROOT / 'config.json').read_text())['entry_id'])
    sell = {p['element_id']: round(p['selling'] * 10) for p in me['squad']}; bank = round(me['bank'] * 10); ft = me['free_transfers']; notes = []
    behind = nxt - st['ft_for_gw']                                                   # 1 between a deadline and the next squad refresh
    if behind: notes.append(f"Squad data is from GW{st['as_of_gw']}; later moves and free transfers are estimated.")
    mv = ROOT / 'my_moves.json'                                                     # transfers made but not public until the deadline
    for m in [m for q in range(st['as_of_gw'] + 1, nxt + 1) for m in (json.loads(mv.read_text()).get(str(q), []) if mv.exists() else [])]:
        if m['out'] in sell:
            bank += round((m['sold_for'] - m['bought_for']) * 10); del sell[m['out']]; rise = E[m['in']]['now_cost'] - round(m['bought_for'] * 10)
            sell[m['in']] = E[m['in']]['now_cost'] if rise < 0 else round(m['bought_for'] * 10) + rise // 2; ft -= 1
    ft = min(5, max(ft, 0) + behind)
    fx = defaultdict(list)
    for f in load('fixtures.json'):
        if f['event']: fx[f['event'], f['team_h']].append(f['team_h_difficulty']); fx[f['event'], f['team_a']].append(f['team_a_difficulty'])
    V = {}
    for p in P:
        i, a, b = int(p['id']), float(p['next1']), float(p['next4']); t = E[i]['team']; f = np.array([sum(1.15 - .05 * d for d in fx[q, t]) for q in range(nxt + 1, nxt + 4)])
        rest = max(b - a, 0) * (f / f.sum() if f.sum() else np.zeros(3)); v = [max(a, 0), *rest]
        if nxt <= 19 and int(p['yellows']) == 4: v[1] *= .86                         # 14% of such players were booked when playing (25 of 177)
        V[i] = v
    zero = [0, 0, 0, 0]; memo = {}
    def val(S, k):
        key = (S, k)
        if key not in memo:
            by = {c: sorted((V.get(i, zero)[k] for i in S if E[i]['element_type'] == c), reverse=True) for c in POS}; best = 0
            for d in (3, 4, 5):
                for m in (2, 3, 4, 5):
                    w = 10 - d - m
                    if 1 <= w <= 3: best = max(best, by[1][0] + sum(by[2][:d]) + sum(by[3][:m]) + sum(by[4][:w]))
            allp = sum(map(sum, by.values())); memo[key] = best + max(x[0] for x in by.values()) + BENCH * (allp - best)
        return memo[key]
    legal = lambda S: max(Counter(E[i]['team'] for i in S).values()) <= 3
    S0 = frozenset(sell); base = [val(S0, k) for k in range(4)]
    pool = defaultdict(list)
    for i in V:
        if i not in S0 and E[i]['status'] == 'a': pool[E[i]['element_type']].append(i)
    top = {c: sorted(v, key=lambda i: -sum(V[i]))[:14] + sorted(v, key=lambda i: -sum(V[i]) / E[i]['now_cost'])[:6] for c, v in pool.items()}
    ones = [(o, i) for o in S0 for i in set(top[E[o]['element_type']])]; cost = lambda m: E[m[1]]['now_cost'] - sell[m[0]]
    swap = lambda S, *ms: frozenset((S - {m[0] for m in ms}) | {m[1] for m in ms}); tot = lambda S, a=0: sum(val(S, k) for k in range(a, 4))
    nm = lambda m: f"{E[m[0]]['web_name']} -> {E[m[1]]['web_name']}"; res = [('Do nothing', tot(S0) + FT_VALUE * min(ft, 4), 0, bank, '')]
    def add(lab, pts, used_now, used_next, b):
        h = 4 * max(0, used_now - ft); left = min(5, max(ft - used_now, 0) + 1); h += 4 * max(0, used_next - left)
        res.append((lab, pts - h + FT_VALUE * min(4, max(0, left - used_next - 1)), h, b, ''))
    good = []
    for m in ones:
        S = swap(S0, m)
        if legal(S) and cost(m) <= bank: add(nm(m) + ' now', tot(S), 1, 0, bank - cost(m)); add(nm(m) + ' next GW', base[0] + tot(S, 1), 0, 1, bank - cost(m))
    for a, b in itertools.combinations(ones, 2):
        if a[0] == b[0] or a[1] == b[1] or cost(a) + cost(b) > bank: continue
        S = swap(S0, a, b)
        if not legal(S): continue
        later = tot(S, 1); left = bank - cost(a) - cost(b); lab = f'{nm(a)} and {nm(b)}'
        add(lab + ', both next GW', base[0] + later, 0, 2, left); add(lab + ', both now', val(S, 0) + later, 2, 0, left)
        for x, y in ((a, b), (b, a)):
            M = swap(S0, x)
            if cost(x) <= bank and legal(M): add(f'{nm(x)} now, {nm(y)} next GW', val(M, 0) + later, 1, 1, left)
    res.sort(key=lambda r: -r[1]); k0 = [(V.get(i, zero)[0], i) for i in S0]
    def xi():
        by = {c: sorted([x for x in k0 if E[x[1]]['element_type'] == c], reverse=True) for c in POS}; o = []
        for d in (3, 4, 5):
            for m in (2, 3, 4, 5):
                w = 10 - d - m
                if 1 <= w <= 3: t = by[1][:1] + by[2][:d] + by[3][:m] + by[4][:w]; o.append((sum(x[0] for x in t), t))
        t = max(o)[1]; return t, sorted([x for x in k0 if x not in t], key=lambda x: (E[x[1]]['element_type'] == 1, -x[0]))
    return dict(gw=nxt, deadline=ev[nxt]['deadline_time'], bank=bank, ft=ft, options=res, xi=xi(), E=E, V=V, sell=sell, notes=notes, me=me, state=st)

# ---- mini-league simulation ------------------------------------------------
def league_points():
    st = load('derived/league-state.json'); H = {}
    for e in st['entries']:
        h = load(f"rivals/history-entry{e['entry']}.json")['current'] if (DATA / f"rivals/history-entry{e['entry']}.json").exists() else load('entry-history.json')['current']
        H[e['entry']] = {c['event']: c['points'] - c['event_transfers_cost'] for c in h}
    return st, H
def simulate(X, totals, left, lift=None, spread=None, n=20000, seed=7):
    """X: managers x past gameweeks (NaN if absent). Returns final totals, one row per simulation."""
    rng = np.random.default_rng(seed); D = X - np.nanmean(X, 0); k = (~np.isnan(D)).sum(1); m = np.nanmean(D, 1); s2 = np.nanvar(D, 1, ddof=1).mean()
    tau2 = max(np.var(m, ddof=1) - (s2 / k).mean(), .25); w = tau2 / (tau2 + s2 / k); mu = w * m; sd = np.sqrt(w * s2 / k)   # shrink luck out of past averages
    R = np.where(np.isnan(D), 0, D - m[:, None]); R *= np.sqrt(s2 / (R ** 2).mean())
    if spread is not None: R = R * spread[:, None]
    T = totals + (mu + (0 if lift is None else lift) + sd * rng.standard_normal((n, len(m)))) * left
    for _ in range(left): T = T + R[:, rng.integers(0, R.shape[1], n)].T            # whole gameweeks are resampled, which keeps shared ownership effects
    return T
def win_table():
    st, H = league_points(); ids = [e['entry'] for e in st['entries']]; gws = range(1, st['as_of_gw'] + 1); X = np.array([[H[i].get(g, np.nan) for g in gws] for i in ids], float)
    tot = np.array([e['total'] for e in st['entries']], float); left = 38 - st['as_of_gw']; me = ids.index(json.loads((ROOT / 'config.json').read_text())['entry_id'])
    def p(lift=0, spread=1):
        l, s = np.zeros(len(ids)), np.ones(len(ids)); l[me], s[me] = lift, spread; T = simulate(X, tot, left, l, s); r = (T > T[:, [me]]).sum(1) + 1
        return (r == 1).mean(), (r <= 3).mean(), np.median(r), (T.argmax(1)[:, None] == np.arange(len(ids))).mean(0)
    b = p(); names = [e['team_name'] for e in st['entries']]
    return dict(base=b, names=names, wins=b[3], left=left, levers=[(l, p(a, s)[0]) for l, a, s in (('+1 point a gameweek', 1, 1), ('+2 points a gameweek', 2, 1), ('20% more varied scores, same average', 0, 1.2), ('20% more varied scores, 1 point a gameweek worse', -1, 1.2))])

# ---- report ----------------------------------------------------------------
def decide():
    P = projections()
    if not P: print('no projections: report skipped'); return
    o = squad_options(P); w = win_table(); E, V = o['E'], o['V']; t, b = o['xi']; best = o['options'][0][1]; none = next(r for r in o['options'] if r[0] == 'Do nothing'); cap = sorted(t, reverse=True)
    nm = lambda x: f"{E[x[1]]['web_name']} {x[0]:.1f}"; L = [f"# GW{o['gw']} decision report", '', f"Made {NOW:%d %b %Y %H:%M} UTC from data of {(DATA / 'last-updated.txt').read_text().strip()}. Deadline {o['deadline']}. Estimates, not certainties. Team news is NOT included, and players back from injury are usually rated too low.", '',
        f"**League:** {o['me']['rank']} of {len(w['names'])}, {o['state']['entries'][0]['total'] - o['me']['total']} behind the leader. Estimated chance of winning {w['base'][0]:.0%}, of a top-3 finish {w['base'][1]:.0%}.", '',
        '**XI:** ' + ', '.join(map(nm, t)), '', '**Bench:** ' + ', '.join(map(nm, b)), '', f"**Captain / vice:** {nm(cap[0])} / {nm(cap[1])}", '', f"**Bank** £{o['bank'] / 10:.1f}m, **free transfers** {o['ft']}", *(['', *o['notes']] if o['notes'] else []), '',
        '## Transfer plans over 4 gameweeks', '', '| Plan | Gain vs doing nothing | Hit | Bank left |', '| --- | --- | --- | --- |']
    L += [f"| {r[0]} | {r[1] - none[1]:+.1f} | {r[2]} | £{r[3] / 10:.1f}m |" for r in o['options'][:10]] + ([f'| Do nothing | +0.0 | 0 | £{none[3] / 10:.1f}m |'] if none not in o['options'][:10] else [])
    L += ['', '## Win chances', '', '| Team | Chance |', '| --- | --- |'] + [f"| {n} | {p:.0%} |" for n, p in sorted(zip(w['names'], w['wins']), key=lambda x: -x[1])[:8]] + ['', '| If Eslam had | Chance of winning |', '| --- | --- |'] + [f'| {a} | {c:.0%} |' for a, c in w['levers']]
    f = sorted((DATA / 'elite').glob('ownership_gw*.csv'))
    if f:
        R = list(csv.DictReader(open(f[-1]))); mine = set(o['sell']); L += ['', f"## Top 200 in GW{R[0]['gw']}", '', '- Most owned that Eslam lacks: ' + ', '.join(f"{r['player']} {r['top200_pct']}%" for r in [r for r in R if int(r['id']) not in mine][:8]),
            '- Most bought: ' + ', '.join(f"{r['player']} {r['bought_pct']}%" for r in sorted(R, key=lambda r: -float(r['bought_pct']))[:6]), '- Most sold: ' + ', '.join(f"{r['player']} {r['sold_pct']}%" for r in sorted(R, key=lambda r: -float(r['sold_pct']))[:6]),
            '- Captains: ' + ', '.join(f"{r['player']} {r['captain_pct']}%" for r in sorted(R, key=lambda r: -float(r['captain_pct']))[:4])]
    else: L += ['', '## Top 200', '', 'No squads captured yet.']
    txt = '\n'.join(L) + '\n'; (DATA / 'reports').mkdir(exist_ok=True); (DATA / 'reports/latest.md').write_text(txt)
    if when(o['deadline']) - NOW < dt.timedelta(hours=36): save_new(f"reports/gw{o['gw']:02}_{STAMP}.md", txt)
    print(txt)

if __name__ == '__main__':
    step = sys.argv[1] if len(sys.argv) > 1 else 'all'; failed = []
    for name, fn in (('elite', elite), ('tables', elite_tables), ('archive', archive), ('decide', decide)):
        if step in ('all', name) or (step == 'elite' and name == 'tables'):
            try: fn()
            except Exception as e: failed.append(name); print(f'FAILED {name}: {type(e).__name__}: {e}')
    sys.exit(1 if failed else 0)
