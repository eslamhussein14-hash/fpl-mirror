#!/usr/bin/env python3
"""FPL system: top-200 tracker, prediction archive, squad optimizer, league simulator.

  python3 fpl_system.py all       elite + tables + archive (used by GitHub Actions). It never
                                  writes decisions: the repository is public and rivals can read it.
  python3 fpl_system.py elite     capture the top-200 cohort and squads (needs the FPL API)
  python3 fpl_system.py archive   save projections before a deadline, score old ones
  python3 fpl_system.py test      self-checks; "all" refuses to run if one fails
  python3 fpl_system.py decide [OUT:IN:SOLD:BOUGHT ...]   the one decision report, printed only.
                                  Arguments are transfers already made but not yet public, or
                                  zero=ID to confirm that a player you own is not expected to play.

Rules: captured files are never overwritten. The cohort for gameweek N is fixed from
the ranking after N-1, so results are never judged on managers picked with hindsight.
Managers are stored by entry id, rank and points only, without names.
"""
import csv, datetime as dt, io, itertools, json, os, pathlib, subprocess, sys, time, shutil, urllib.request, urllib.error
from collections import Counter, defaultdict
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent; DATA = ROOT / 'data'; API = 'https://fantasy.premierleague.com/api'
NOW = dt.datetime.now(dt.timezone.utc); STAMP = NOW.strftime('%Y%m%dT%H%M%SZ')
COHORT, PAUSE, BENCH = 200, .25, .1
BAR = 2.5   # projected points over 4 GWs needed per transfer. PROVISIONAL: 1 to 4 performed alike on unseen seasons
POS = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
load = lambda p: json.loads((DATA / p).read_text())
when = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00'))

PENDING = {}                                   # a stage's files reach data/ only if the whole stage succeeds
def save_new(path, obj):
    """Write once; an existing file is never changed."""
    if (DATA / path).exists() or path in PENDING: raise FileExistsError(path)
    PENDING[path] = obj if isinstance(obj, str) else json.dumps(obj, separators=(',', ':'))
def write_csv(path, head, rows):
    f = io.StringIO(newline=''); w = csv.writer(f); w.writerow(head); w.writerows(rows); PENDING[path] = f.getvalue()
def publish():
    for path, text in PENDING.items():
        p = DATA / path; p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name(p.name + '.tmp')
        with open(t, 'w', newline='') as fh: fh.write(text)
        t.replace(p); print('saved', path)
    PENDING.clear()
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
            out.append({'entry': e, 'rank': m['rank'], 'chip': p['active_chip'], 'hit': p['entry_history']['event_transfers_cost'], 'n_transfers': p['entry_history']['event_transfers'], 'value': p['entry_history']['value'], 'bank': p['entry_history']['bank'],
                        'xi': [q['element'] for q in p['picks'] if q['position'] <= 11], 'bench': [q['element'] for q in p['picks'] if q['position'] > 11],
                        'captain': next(q['element'] for q in p['picks'] if q['is_captain']), 'vice': next(q['element'] for q in p['picks'] if q['is_vice_captain']),
                        'transfers': [[x['element_out'], x['element_in'], x['time']] for x in t]})
        save_new(f'elite/squads_gw{cur:02}.json', {'captured_utc': NOW.isoformat(timespec='seconds'), 'gameweek': cur, 'missing': missing, 'managers': out})

def elite_tables():
    boot = load('bootstrap-static.json'); ev, _, _ = timeline(boot); E = {e['id']: e for e in boot['elements']}; prev, score, cons = None, [], []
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
        for lab, top_n in (('top 20', 20), ('top 50', 50), ('top 100', 100), ('top 200', 10 ** 9)):
            G = [m for m in M if m['rank'] <= top_n]; c = Counter(m['captain'] for m in G); k0, v0 = c.most_common(1)[0]
            bb, ss = (Counter(t[k] for m in G if m['chip'] not in ('freehit', 'wildcard') for t in m['transfers']) for k in (1, 0))
            one = lambda q: round(np.mean([P.get(i, 0) for i, _ in q.most_common(5)]), 2) if q else ''; fr = lambda q: round(np.mean([sum(x.get(i, 0) for x in P4) for i, _ in q.most_common(5)]), 2) if q and all(P4) else ''
            cons.append([g, lab, E[k0]['web_name'], P.get(k0, 0), round(v0 / len(G) * 100), one(bb), one(ss), fr(bb), fr(ss)])
        score.append([g, n, E[top_cap]['web_name'], P[top_cap], E[r20]['web_name'], P[r20], P.get(411, 0), round(d(buy, 10), 2), round(d(sell, 10), 2), four(buy), four(sell), round(np.mean([m['hit'] for m in M]), 2), dict(Counter(m['chip'] for m in M if m['chip']))])
    C = {int(f.stem[-2:]): {m['entry']: m for m in json.loads(f.read_text())['managers']} for f in (DATA / 'elite').glob('cohort_gw*.json')}; mv = []
    for g in sorted(C):
        if g - 1 in C:
            a, b = C[g - 1], C[g]; mv += [[g, e, a[e]['rank'] if e in a else '', b[e]['rank'] if e in b else '', 'stayed' if e in a and e in b else 'entered' if e in b else 'left'] for e in sorted(set(a) | set(b))]
    if mv: write_csv('elite/movements.csv', ['cohort_for_gw', 'entry', 'rank_before', 'rank_now', 'status'], mv)
    if cons: write_csv('elite/consensus_test.csv', ['gw', 'group', 'captain', 'captain_pts', 'agreement_pct', 'top5_buys_next1', 'top5_sells_next1', 'top5_buys_next4', 'top5_sells_next4'], cons)
    if score: write_csv('elite/scoreboard.csv', ['gw', 'managers', 'top200_captain', 'pts', 'top20_captain', 'pts20', 'haaland_pts', 'top10_buys_next1', 'top10_sells_next1', 'top10_buys_next4', 'top10_sells_next4', 'avg_hit', 'chips'], score)

# ---- projections -----------------------------------------------------------
def projections():
    out = ROOT / '.fpl_out'; shutil.rmtree(out, ignore_errors=True)            # never fall back to an older result
    r = subprocess.run([sys.executable, str(ROOT / 'fpl_model.py'), str(ROOT), str(out)], capture_output=True, text=True)
    if r.returncode or not (out / 'player_states.csv').exists():
        bad = [x['variable'] for x in csv.DictReader(open(out / 'validation_log.csv')) if x['severity'] == 'HIGH'][:3] if (out / 'validation_log.csv').exists() else []
        raise RuntimeError('NO RECOMMENDATION: the model stopped. ' + ('Failed checks: ' + '; '.join(bad) if bad else r.stderr.strip()[-200:]))
    print(r.stdout.splitlines()[0]); return list(csv.DictReader(open(out / 'projections.csv')))
def states(): return {int(r['id']): (r['state'], r['reason']) for r in csv.DictReader(open(ROOT / '.fpl_out/player_states.csv'))}
def owned_check(ids, st, names, confirmed=()):
    """Accounts for every owned player. Raises if anyone's value is unknown; returns notes on known zeros."""
    stop, note = [], []
    for i in ids:
        s, why = st.get(i, ('MISSING_DATA', 'not in the player list'))
        if i in confirmed and s in ('INSUFFICIENT', 'ZERO'): note.append(f'{names[i]}: counted as zero, confirmed by you')
        elif s in ('MISSING_DATA', 'INSUFFICIENT'): stop.append(f'{names[i]} [{s}: {why}]')
        elif s != 'PROJECTED': note.append(f'{names[i]}: {s}, {why}')
    if stop: raise RuntimeError('NO RECOMMENDATION for transfers, line-up, bench or captain. Unknown value for: ' + '; '.join(stop) + '. Fix the data, or confirm he will not play with zero=ID.')
    return note

def archive():
    boot = load('bootstrap-static.json'); ev, nxt, _ = timeline(boot)
    if nxt and dt.timedelta(0) < when(ev[nxt]['deadline_time']) - NOW < dt.timedelta(hours=36):
        projections(); save_new(f'predictions/gw{nxt:02}/{STAMP}.csv', (ROOT / '.fpl_out/projections.csv').read_text())
    canon, rows, head = canonical(ev), [], ARCHIVE
    if canon: write_csv('predictions/archive.csv', head, canon)
    for g, h in sorted({(r[6], r[8]) for r in canon}):
        e = np.array([r[12] for r in canon if (r[6], r[8]) == (g, h) and r[12] != '']); v = next(r[2] for r in canon if (r[6], r[8]) == (g, h))
        if len(e): rows.append([g, h, v, len(e), *(round(float(x), 2) for x in (abs(e).mean(), (e ** 2).mean() ** .5, -e.mean()))])
    write_csv('predictions/scores.csv', ['first_gw', 'horizon_gws', 'model_version', 'n', 'MAE', 'RMSE', 'bias'], rows); reconcile(canon, PENDING.get('predictions/archive.csv', ''))
ARCHIVE = ['player_id', 'player', 'model_version', 'source', 'data_retrieved_utc', 'predicted_utc', 'first_gw', 'last_gw', 'horizon_gws', 'projected_points', 'expected_minutes', 'actual_points', 'error', 'state']
def canonical(ev):
    """One table, rebuilt from the write-once files: the last prediction before each deadline."""
    out = []
    raw = {str(f.relative_to(DATA)): None for f in (DATA / 'predictions').glob('gw*/*.csv')} | {k: v for k, v in PENDING.items() if k.startswith('predictions/gw')}
    for g in sorted({int(k.split('/')[1][2:]) for k in raw}):
        files = [f for f in sorted(pathlib.Path(k) for k in raw if k.startswith(f'predictions/gw{g:02}/')) if dt.datetime.strptime(f.stem, '%Y%m%dT%H%M%SZ').replace(tzinfo=dt.timezone.utc) < when(ev[g]['deadline_time'])]
        if not files: continue
        last = str(files[-1]); P = list(csv.DictReader(io.StringIO(raw[last] if raw[last] is not None else (DATA / last).read_text())))
        for h, k in ((1, 'next1'), (4, 'next4')):
            if g + h - 1 > 38: continue
            ok = all(ev[q]['data_checked'] and (DATA / f'live/gw{q}.json').exists() for q in range(g, g + h)); L = [{e['id']: e['stats']['total_points'] for e in load(f'live/gw{q}.json')['elements']} for q in range(g, g + h)] if ok else []
            for p in P:
                i = int(p['id']); act = sum(x[i] for x in L if i in x) if ok and any(i in x for x in L) else ''; pr = float(p[k])
                out.append([i, p['player'], p.get('model_version') or '1.1-1.2', 'fpl_model.py', p['data_utc'], p['made_utc'], g, g + h - 1, h, pr, p.get('exp_mins', '') if h == 1 else '', act, round(act - pr, 2) if act != '' else '', 'OBSERVED result' if act != '' else 'ESTIMATED'])
    return out
def reconcile(canon, text):
    """Fails if the archive on disk and the raw prediction files disagree."""
    disk = list(csv.reader(io.StringIO(text)))[1:] if canon else []
    if [[str(x) for x in r] for r in canon] != disk: raise RuntimeError('archive.csv does not match the raw predictions')
    keys = [(r[0], r[2], r[6], r[8]) for r in canon]
    if len(keys) != len(set(keys)): raise RuntimeError('duplicate rows in archive.csv')
    if any(r[7] - r[6] + 1 != r[8] for r in canon): raise RuntimeError('a forecast horizon is wrong')

# ---- sources and privacy ---------------------------------------------------
SOURCES = [('Official FPL API', 'https://fantasy.premierleague.com/api/bootstrap-static/', 'prices, status, points, xG, fixtures', 'JSON feed', '8 times a day', '2026-27 snapshots since 13 Aug 2026', 'high', 'hides transfers until the deadline', 'Unholy-smoke/fpl-mirror'),
    ('Backup mirror', 'https://raw.githubusercontent.com/Unholy-smoke/fpl-mirror/main/data/last-updated.txt', 'copy of the official feed', 'GitHub', '8 times a day', 'same', 'high', 'squad files belong to another manager', 'none'),
    ('Past seasons', 'https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/README.md', 'points, minutes, prices, ownership', 'GitHub', 'occasional', '2016-17 onwards; xG from GW16 of 2022-23', 'high', 'no injury news as it stood', 'none'),
    ('FPL-Core-Insights', 'https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/README.md', 'match statistics', 'GitHub', 'daily', '2024-25 onwards', 'medium', 'may share a supplier with FPL', 'official API'),
    ('FPL Copilot', 'https://fplcopilot.com/expected-points', 'projections', 'web page', 'several times a week', 'none kept', 'unscored', 'no update time shown', 'our model'),
    ('LiveFPL', 'https://www.livefpl.com/expected-points', 'projections, elite ownership', 'web page, needs a browser', 'on each visit', 'none kept', 'unscored', 'table not readable from the cloud', 'our model'),
    ('Fantasy Football Scout', 'https://www.fantasyfootballscout.co.uk/', 'team news', 'web page', 'daily', 'articles', 'medium', 'some content is paid', 'club sites')]
def sources():
    p = DATA / 'sources.csv'; old = {r['source']: r['last_success_utc'] for r in csv.DictReader(open(p))} if p.exists() else {}; rows = []
    for name, url, what, how, often, cover, trust, limits, fallback in SOURCES:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (fpl-mirror, personal use)'}), timeout=30) as r: state = f'OBSERVED {r.status}'
            ok = NOW.isoformat(timespec='seconds')
        except Exception as e: state, ok = f"UNAVAILABLE {getattr(e, 'code', type(e).__name__)}", old.get(name, 'never')
        rows.append([name, url, what, how, ok, often, cover, trust, limits, fallback, state])
    write_csv('sources.csv', ['source', 'url', 'data', 'access', 'last_success_utc', 'refresh', 'history', 'reliability', 'limits', 'fallback', 'state_now'], rows)
def source_line():
    p = DATA / 'sources.csv'
    if not p.exists(): return 'not checked yet'
    bad = [r['source'] for r in csv.DictReader(open(p)) if not r['state_now'].startswith('OBSERVED')]; return 'all reachable at the last run' if not bad else 'UNAVAILABLE at the last run: ' + ', '.join(bad)
def privacy():
    for f in (DATA / 'reports').glob('*.md') if (DATA / 'reports').exists() else []: f.unlink(); print('removed public report', f.name)   # still in git history

# ---- self-checks -----------------------------------------------------------
def tests():
    import ast
    src = (ROOT / 'fpl_model.py').read_text(); tree = ast.parse(src); ns = {'re': __import__('re'), 'MONTH': {m: i + 1 for i, m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}, 'season0': 2026, 'events': {g: {'deadline_time': f'2027-01-{5 * (g - 18):02}T00:00'} if g < 24 else {'deadline_time': '2027-06-01'} for g in range(18, 39)}}
    for node in tree.body:
        nm = getattr(node, 'name', '') or (node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else '')
        if nm in ('Missing', 'num', 'STATUS', 'availability'): exec(compile(ast.Module([node], []), 'model', 'exec'), ns)
    A = lambda st, c, news='', h=4: ns['availability']({'status': st, 'chance_of_playing_next_round': c, 'news': news}, 19, h)
    T = {'fit, no percentage': A('a', None) == [1, 1, 1, 1], 'injured, no percentage is not fit': A('i', None)[0] == 0, 'suspended, no percentage': A('s', None)[0] == 0, 'left club never returns': A('u', 0) == [0] * 4 and A('n', 0) == [0] * 4,
         'doubtful 75%': A('d', 75)[0] == .75, 'return date used': A('i', 0, 'Knee injury - Expected back 12 Jan') == [0, 0., 1., 1.], 'suspension date used': A('s', 0, 'Suspended until 10 Jan') == [0, 1., 1., 1.]}
    for bad, lab in ((lambda: A('x', None), 'unknown status is refused'), (lambda: ns['num'](None), 'missing number is refused'), (lambda: ns['num'](''), 'blank number is refused')):
        try: bad(); T[lab] = False
        except ns['Missing']: T[lab] = True
    T['zero stays zero'] = ns['num'](0) == 0
    cfg = json.loads((ROOT / 'config.json').read_text()); st = load('derived/league-state.json'); T['right entry and league'] = load('entry.json')['id'] == cfg['entry_id'] and load('league-standings.json')['league']['id'] == cfg['league_id'] and cfg['entry_id'] in {e['entry'] for e in st['entries']}
    boot = load('bootstrap-static.json'); ev, _, _ = timeline(boot)
    if (DATA / 'predictions/archive.csv').exists():
        disk = list(csv.reader(open(DATA / 'predictions/archive.csv')))[1:]; raw = {(str(r[0]), str(r[6]), str(r[8])): str(r[9]) for r in canonical(ev)}
        T['forecast horizons are consistent'] = all(int(r[7]) - int(r[6]) + 1 == int(r[8]) for r in disk)
        T['archive matches raw predictions'] = all(raw.get((r[0], r[6], r[8]), r[9]) == r[9] for r in disk if when(ev[int(r[6])]['deadline_time']) < NOW)
    bad = [k for k, v in T.items() if not v]; print(f'self-checks: {len(T) - len(bad)} of {len(T)} passed', bad or '')
    if bad: raise RuntimeError('self-checks failed: ' + ', '.join(bad))

# ---- squad optimizer -------------------------------------------------------
def squad_options(P):
    boot = load('bootstrap-static.json'); ev, nxt, _ = timeline(boot); E = {e['id']: e for e in boot['elements']}; st = load('derived/league-state.json')
    me = next(e for e in st['entries'] if e['entry'] == json.loads((ROOT / 'config.json').read_text())['entry_id'])
    sell = {p['element_id']: round(p['selling'] * 10) for p in me['squad']}; bank = round(me['bank'] * 10); ft = me['free_transfers']; notes = []
    behind = nxt - st['ft_for_gw']                                                   # 1 between a deadline and the next squad refresh
    if behind: notes.append(f"Squad data is from GW{st['as_of_gw']}; later moves and free transfers are estimated.")
    mv = [dict(zip(('out', 'in', 'sold_for', 'bought_for'), (int(a), int(b), float(c), float(d)))) for a, b, c, d in (x.split(':') for x in sys.argv[2:] if ':' in x)]   # made, not yet public
    for m in mv:
        if m['out'] in sell:
            bank += round((m['sold_for'] - m['bought_for']) * 10); del sell[m['out']]; rise = E[m['in']]['now_cost'] - round(m['bought_for'] * 10)
            sell[m['in']] = E[m['in']]['now_cost'] if rise < 0 else round(m['bought_for'] * 10) + rise // 2; ft -= 1
    ft = min(5, max(ft, 0) + behind)
    fx = defaultdict(list)
    for f in load('fixtures.json'):
        if f['event']: fx[f['event'], f['team_h']].append(f['team_h_difficulty']); fx[f['event'], f['team_a']].append(f['team_a_difficulty'])
    V, risk = {}, {}
    for p in P:
        i, a, b = int(p['id']), float(p['next1']), float(p['next4']); t = E[i]['team']; f = np.array([sum(1.15 - .05 * d for d in fx[q, t]) for q in range(nxt + 1, nxt + 4)])
        rest = max(b - a, 0) * (f / f.sum() if f.sum() else np.zeros(3)); v = [max(a, 0), *rest]
        y, apps = int(p['yellows']), E[i]['minutes'] / 90; book = (y + 1.4) / (apps + 10) * min(1, float(p['exp_mins']) / 60)      # own rate, pulled to the 14% average
        if (y == 4 and nxt <= 19) or (y == 9 and nxt <= 32): v[1] *= 1 - book; v[2] *= 1 - book * (y == 9); risk[i] = book    # one-match ban, or two at ten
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
    nm = lambda m: f"{E[m[0]]['web_name']} -> {E[m[1]]['web_name']}"; res = [('Save the transfer', 0.0, 0, bank)]; t0 = tot(S0)
    for m in ones:
        S = swap(S0, m)
        if legal(S) and cost(m) <= bank: res.append((nm(m), tot(S) - t0, 1, bank - cost(m)))
    if ft >= 2:
        for a, b in itertools.combinations(ones, 2):
            if a[0] == b[0] or a[1] == b[1] or cost(a) + cost(b) > bank: continue
            S = swap(S0, a, b)
            if legal(S): res.append((f'{nm(a)} and {nm(b)}', tot(S) - t0, 2, bank - cost(a) - cost(b)))
    res.sort(key=lambda r: -(r[1] - BAR * r[2])); k0 = [(V.get(i, zero)[0], i) for i in S0]
    notes += owned_check(S0, states(), {i: E[i]['web_name'] for i in S0}, {int(x[5:]) for x in sys.argv[2:] if x.startswith('zero=')})
    def xi():
        by = {c: sorted([x for x in k0 if E[x[1]]['element_type'] == c], reverse=True) for c in POS}; o = []
        for d in (3, 4, 5):
            for m in (2, 3, 4, 5):
                w = 10 - d - m
                if 1 <= w <= 3: t = by[1][:1] + by[2][:d] + by[3][:m] + by[4][:w]; o.append((sum(x[0] for x in t), t))
        t = max(o)[1]; return t, sorted([x for x in k0 if x not in t], key=lambda x: (E[x[1]]['element_type'] == 1, -x[0]))
    return dict(gw=nxt, deadline=ev[nxt]['deadline_time'], bank=bank, ft=ft, options=res, xi=xi(), E=E, V=V, sell=sell, notes=notes, me=me, state=st, risk=risk, pool=top)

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
    tot = np.array([e['total'] for e in st['entries']], float); left = 38 - st['as_of_gw']
    T = simulate(X, tot, left); return {e['team_name']: float(v) for e, v in zip(st['entries'], (T.argmax(1)[:, None] == np.arange(len(ids))).mean(0))}   # not precise; not used in the report

# ---- rivals ----------------------------------------------------------------
def rivals(o):
    """Exposure to the teams above, and a replay of past gameweeks with today's squads (experimental)."""
    st, V, E = o['state'], o['V'], o['E']; me = o['me']; above = [e for e in st['entries'] if e['rank'] < me['rank']] or st['entries'][1:5]; mine = set(o['sell'])
    sq = {e['entry']: [p['element_id'] for p in e['squad']] for e in st['entries']}; n = len(above); c = Counter(i for e in above for i in sq[e['entry']])
    threat = sorted([i for i in c if i not in mine], key=lambda i: -c[i] * V.get(i, [0])[0])[:5]; edge = sorted([i for i in mine if c[i] <= n / 4 and i in V], key=lambda i: -V[i][0])[:5]
    done = [g for g in range(1, st['as_of_gw'] + 1) if (DATA / f'live/gw{g}.json').exists()]; pts = {g: {e['id']: e['stats']['total_points'] for e in load(f'live/gw{g}.json')['elements']} for g in done}
    def xi(S):
        by = {k: sorted([(V.get(i, [0])[0], i) for i in S if E[i]['element_type'] == k], reverse=True) for k in POS}
        t = max((by[1][:1] + by[2][:d] + by[3][:m] + by[4][:10 - d - m] for d in (3, 4, 5) for m in (2, 3, 4, 5) if 1 <= 10 - d - m <= 3), key=lambda t: sum(x[0] for x in t)); return [i for _, i in t], max(t)[1]
    avg = lambda i: np.mean([pts[g].get(i, 0) for g in done]); dev = {i: np.array([pts[g].get(i, 0) for g in done]) - avg(i) for S in (*sq.values(), mine) for i in S}
    def line(S): t, k = xi(S); return sum(V.get(i, [0])[0] + dev[i] for i in t) + V.get(k, [0])[0] + dev[k]
    d = line(mine) - line(sq[above[0]['entry']]); return threat, edge, c, n, d

# ---- report ----------------------------------------------------------------
def decide():
    tests(); P = projections()
    o = squad_options(P); STATE = states(); E, V, st = o['E'], o['V'], o['state']; t, b = o['xi']; caps = sorted(t, reverse=True); R = {int(p['id']): p for p in P}; nm = lambda i: E[i]['web_name']; opt = o['options']; best = opt[0]
    plan = [x for x in opt if x[2]]; alt = next((x for x in plan if x is not best), None); hal = next((x for x in t if nm(x[1]) == 'Haaland'), None); cap = caps[0] if not hal or caps[0][0] - hal[0] >= 1 else hal; vice = next(x for x in caps if x != cap)
    threat, edge, c, n, d = rivals(o); log = list(csv.DictReader(open(ROOT / '.fpl_out/validation_log.csv'))); age = (NOW - when((DATA / 'last-updated.txt').read_text().strip())).total_seconds() / 3600
    risky = [f"{nm(i)} ({E[i]['news'] or E[i]['status']})" for i in o['sell'] if E[i]['status'] != 'a' or E[i]['news']] + [f"{nm(i)} on {E[i]['yellow_cards']} yellows, about {o['risk'][i]:.0%} to be banned next" for i in o['sell'] if i in o['risk']] + [f"{nm(x[1])} expected {R[x[1]]['exp_mins']} minutes" for x in t if float(R[x[1]]['exp_mins']) < 60]
    lines = [f"# GW{o['gw']} decision report", f"Deadline {o['deadline']}. Made {NOW:%d %b %H:%M} UTC. Model only: add team news before acting.", '', '## Facts',
        f"- League: {o['me']['rank']} of {len(st['entries'])}, {st['entries'][0]['total'] - o['me']['total']} behind the leader (after GW{st['as_of_gw']})", f"- Data: {age:.1f} hours old, {sum(x['severity'] == 'MEDIUM' for x in log)} warnings", f"- Bank {o['bank'] / 10:.1f}m, free transfers {o['ft']}", '- Sources: ' + source_line(), *(f'- {x}' for x in o['notes']), '', '## Estimates',
        '- Starting: ' + ', '.join(f"{nm(i)} {v:.1f} ({R[i]['exp_mins']} min)" for v, i in t), '- Bench: ' + ', '.join(f'{nm(i)} {v:.1f}' if i in R else f'{nm(i)} ({STATE[i][0]})' for v, i in b),
        f"- Captain {nm(cap[1])} {cap[0]:.1f}, vice {nm(vice[1])} {vice[0]:.1f}. Alternatives: " + ', '.join(f'{nm(i)} {v:.1f}' for v, i in caps[:4] if i != cap[1]), '- Best projected overall: ' + ', '.join(f"{p['player']} {float(p['next1']):.1f}" for p in sorted(P, key=lambda p: -float(p['next1']))[:6]), '- Risks: ' + ('; '.join(risky) or 'none flagged'), '',
        '## Transfer', f'- Rule (provisional): {best[0]}' + (f' ({best[1]:+.1f} over 4 GWs, bank {best[3] / 10:.1f}m)' if best[2] else f' (nothing reaches {BAR} points per transfer)'), *([f'- Alternative: {alt[0]} ({alt[1]:+.1f}, bank {alt[3] / 10:.1f}m)'] if alt else []), f"- Saving leaves {min(5, o['ft'] + 1)} free transfers next week", '- Hits: none advised', '- Chip: none advised by default; chip timing is untested', '',
        '## Rivals above you', '- They have, you lack: ' + ', '.join(f'{nm(i)} ({c[i]} of {n})' for i in threat), '- Your edges: ' + ', '.join(f'{nm(i)} ({c[i]} of {n})' for i in edge), f'- Replay of past weeks, you against the leader this week: typically {np.median(d):+.0f}, from {np.percentile(d, 10):+.0f} to {np.percentile(d, 90):+.0f} (experimental)', '', '## Top 200 (experimental, not used in the advice)']
    f = sorted((DATA / 'elite').glob('ownership_gw*.csv'))
    if f:
        Q = list(csv.DictReader(open(f[-1]))); top = [q for q in Q if int(q['id']) not in o['sell']][:6]; k = max(Q, key=lambda q: float(q['captain_pct'])); lines += [f"- After GW{Q[0]['gw']}, most owned that you lack: " + ', '.join(f"{q['player']} {float(q['top200_pct']):.0f}%" for q in top), '- Most bought: ' + ', '.join(f"{q['player']} {float(q['bought_pct']):.0f}%" for q in sorted(Q, key=lambda q: -float(q['bought_pct']))[:4]), f"- Captain: {k['player']} {float(k['captain_pct']):.0f}%" + ('' if k['player'] == nm(cap[1]) else ', different from ours: our projections favour ' + nm(cap[1]))]
    else: lines += ['- MISSING: no squads captured yet']
    gap = (caps[0][0] - caps[1][0]); conf = 'low' if log or age > 12 else 'medium'
    lines += ['', f"## Confidence: {conf}", f"- One-week projections typically miss by about {np.mean([float(R[i]['typical_error1']) for _, i in t if i in R]):.0f} points per player. Captain margin {gap:.1f}."]; print('\n'.join(lines))

def full_tests():
    """The regression suite takes about a minute, so GitHub runs it when the code changes."""
    if os.environ.get('GITHUB_EVENT_NAME') not in ('push', 'workflow_dispatch'): return
    r = subprocess.run([sys.executable, str(ROOT / 'fpl_tests.py')], capture_output=True, text=True); print(r.stdout[-3000:])
    if r.returncode: raise RuntimeError('regression tests failed')
STAGES = [('test', tests, True), ('regression', full_tests, True), ('elite', elite, False), ('tables', elite_tables, False), ('archive', archive, True), ('sources', sources, False), ('privacy', privacy, True)]
def run_all(stages=None):
    """A stage publishes everything or nothing. A failed critical stage stops the run."""
    done, failed, stop = [], [], False
    for name, fn, critical in stages or STAGES:
        PENDING.clear()
        try: fn(); publish(); done.append(name)
        except Exception as e:
            PENDING.clear(); failed.append(f'{name}: {type(e).__name__}: {e}'); print('FAILED', failed[-1])
            if critical: stop = True; break
    state = 'FAILED' if stop else 'PARTIAL' if failed else 'SUCCESS'; upd = DATA / 'last-updated.txt'
    info = {'state': state, 'finished_utc': NOW.isoformat(timespec='seconds'), 'data_time': upd.read_text().strip() if upd.exists() else 'MISSING', 'code_commit': os.environ.get('GITHUB_SHA', 'local')[:8], 'completed': done, 'failed': failed, 'sources': source_line()}
    (DATA / 'run_status.json').write_text(json.dumps(info, indent=1)); print(json.dumps(info))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as f: f.write(f"## {state}\n\n- Data: {info['data_time']}\n- Done: {', '.join(done) or 'nothing'}\n- Failed: {'; '.join(failed) or 'nothing'}\n- Sources: {info['sources']}\n")
    return state
if __name__ == '__main__':
    step = sys.argv[1] if len(sys.argv) > 1 else 'all'; one = {n: f for n, f, _ in STAGES} | {'decide': decide}
    if step == 'all': sys.exit(0 if run_all() == 'SUCCESS' else 1)
    try: one[step](); publish()
    except Exception as e: print(f'FAILED {step}: {type(e).__name__}: {e}'); sys.exit(1)
