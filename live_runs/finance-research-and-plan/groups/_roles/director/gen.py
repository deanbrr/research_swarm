import io
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
d = json.load(io.open(os.path.join(HERE, 'charters-r1.json'), encoding='utf-8'))

REFS = {
    'A': [('M000005', 'marginal IC table and coefficient sizes behind REF'),
          ('M000003', 'one-feature turnover and the f03-f06 redundancy'),
          ('M000007', 'quintile shapes for the map question'),
          ('M000084', 'effect proportional to vol, the units question'),
          ('M000008', 'vol is predictable, per-asset means are a trap'),
          ('M000017', 'the 15-20 observations per predictor rule'),
          ('M000018', '60-data-set check of unit weights'),
          ('M000014', 'capped allocation against rank truncation'),
          ('M000083', 'optional product term'),
          ('M000006', 'optional burst switch')],
    'B': [('M000005', 'in- and out-of-sample R^2 of the 12-feature fit'),
          ('M000009', 'f05 needs exact row alignment (lag test)'),
          ('M000008', 'per-asset intercept trap'),
          ('M000001', 'accuracy law for M fitted terms'),
          ('M000030', 'unregularised OLS fails out of sample'),
          ('M000033', 'L2 shrinkage, not sparsity'),
          ('M000012', 'linear shrinkage against non-linear learners'),
          ('M000057', 'down-weighting of fast signals under costs'),
          ('M000028', 'forgetting against windows'),
          ('M000015', 'decay of a frozen fit'),
          ('M000006', 'optional burst switch')],
    'C': [('M000086', 'the conjecture and its first test'),
          ('M000083', 'the scan that found the product'),
          ('M000084', 'vol units of the law'),
          ('M000005', 'f07 and f10 are dead alone'),
          ('M000003', 'persistence of f07 and f10'),
          ('M000085', 'turnover of the slow and all-signal books'),
          ('M000010', 'when sparse beats ridge'),
          ('M000012', 'non-linear against linear benchmark'),
          ('M000006', 'optional burst switch')],
    'D': [('M000074', 'two-barrier band and its transfer conditions'),
          ('M000077', 'clip as the one-step optimum for an absolute charge'),
          ('M000075', 'cumulative-gap band in hindsight'),
          ('M000078', 'band against schedule at equal action'),
          ('M000059', 'cube-root threshold law'),
          ('M000063', 'band for linear, smoothing for quadratic cost'),
          ('M000066', 'in-sample band tuning does not survive'),
          ('M000085', 'offline band figures on this panel'),
          ('M000081', 'the comparison is listed as NOT FOUND'),
          ('M000083', 'optional product term'),
          ('M000084', 'optional vol units'),
          ('M000006', 'optional burst switch')],
    'E': [('M000006', 'the burst facts'),
          ('M000085', 'offline size of the switch and two dead ends'),
          ('M000009', 'f05 alignment'),
          ('M000003', 'f05 has no persistence'),
          ('M000069', 'netting of trades in a combination'),
          ('M000057', 'fast signals down-weighted'),
          ('M000067', 'scale-free ratio, binding limits'),
          ('M000078', 'event against schedule'),
          ('M000083', 'optional product term'),
          ('M000084', 'optional vol units')],
    'F': [('M000005', 'the slow pair'),
          ('M000083', 'the product term'),
          ('M000084', 'vol units'),
          ('M000006', 'burst days'),
          ('M000085', 'offline levels and sizes'),
          ('M000074', 'band form and the renormalisation caveat'),
          ('M000049', 'best-of-N hurdle'),
          ('M000036', 'backtest against live Sharpe')],
}


LANES = {
    'A': 'a book with no fitted coefficients; the map from score to weight; volatility units',
    'B': 'a forecast learned walk-forward inside positions(): terms, label horizon, units, memory',
    'C': 'the long shot (conjecture M000086): a sparse closed-form law with one hand-written non-linear term',
    'D': 'the trading rule on a frozen forecast: no-trade band against smoothing at equal turnover',
    'E': 'the one-day signal f05: burst days as events on top of a slow core',
    'F': 'integration: a factorial of the components on the board, levels fixed in advance',
}


def lineup_row(c):
    return '- **%s** (%d seat): %s' % (c['group'], len(c['seats']), LANES[c['group']])


LINEUP = '\n'.join(lineup_row(c) for c in d['charters'])

for c in d['charters']:
    g = c['group']
    gd = os.path.join(RUN, 'groups', g)
    os.makedirs(gd, exist_ok=True)
    L = []
    L.append('# Charter, round 1, group %s: %s' % (g, c['title']))
    L.append('')
    shot = (' **LONG SHOT**, from conjecture %s.' % c['from_conjecture']) if c['long_shot'] else ''
    L.append('Author: director. Status: %s. Seats: %d.%s' % (c['status'], len(c['seats']), shot))
    L.append('')
    L.append('This charter is a set of questions to answer and tests to run. Nothing in it is a finding: every message '
             'it cites is unverified scout or synthesist evidence measured on the public dev file, and no number in it '
             'is an evaluator score.')
    L.append('')
    L.append('| | |')
    L.append('|---|---|')
    L.append('| Approach family | %s |' % c['approach_family'])
    L.append('| Problem variant | %s |' % c['variant'])
    L.append('| Information share | %s |' % c['information_share'])
    L.append('| Success | %s |' % c['success'].replace('|', '\\|'))
    L.append('| Stop when | %s |' % c['stop_when'].replace('|', '\\|'))
    L.append('| Forecast | %.2f. %s |' % (c['forecast'], d['forecast_event']))
    L.append('')
    L.append('## Ground rules (identical in every charter of round 1; they bind)')
    L.append('')
    for r in d['ground_rules']:
        head, body = r.split('.', 1)
        L.append('- **%s.** %s' % (head, body.strip()))
    L.append('')
    for s in c['seats']:
        L.append('## Brief for seat %s' % s['seat'])
        L.append('')
        L.append('**Idea to develop.** ' + s['angle'])
        L.append('')
        L.append('**Read first** (each with the one fact it carries; a seat has about 12 full reads per stage, so read '
                 'these and little else).')
        L.append('')
        L.append(s['read_first'])
        L.append('')
        L.append('**Do.**')
        L.append('')
        for p in re.split(r'\s(?=\d\) )', s['steps']):
            L.append('- ' + p)
        L.append('')
        L.append('**Red team (run it before you call anything viable, and post the outcome whichever way it goes).** '
                 + s['red_team'])
        L.append('')
    L.append('## Who owns what this round (so that you can stay in your lane)')
    L.append('')
    L.append(LINEUP)
    L.append('')
    L.append('Round 1 is a blind draft: you will not see the other groups\' work. Where your brief lists an optional '
             'component that another group owns, add it only on your own paired with/without evidence; an independent '
             'replication is a result.')
    L.append('')
    L.append('## References')
    L.append('')
    for i, w in REFS[g]:
        L.append('- %s: %s' % (i, w))
    L.append('')
    path = os.path.join(gd, 'charter-r1.md')
    io.open(path, 'w', encoding='utf-8', newline='\n').write('\n'.join(L))

    s0 = c['seats'][0]
    kind = ('LONG SHOT from conjecture %s' % c['from_conjecture']) if c['long_shot'] else 'Ordinary line'
    tmpl = ('Group %s, round 1, %d seat. %s. FAMILY: %s VARIANT: %s SHARE: %s SUCCESS: %s STOP WHEN: %s FORECAST %.2f '
            'that the group has a verified healthy finalist AND its own claim holds with paired t >= 2 on out-of-sample '
            'dev days. SEAT %s IDEA: %s Full brief (read first, steps, red team) and the ground rules G1-G8 shared by '
            'all groups: groups/%s/charter-r1.md.')

    def build(angle):
        return tmpl % (g, len(c['seats']), kind, c['approach_family'], c['variant'], c['information_share'],
                       c['success'], c['stop_when'], c['forecast'], s0['seat'], angle, g)

    result = build(s0['angle'])
    if len(result) > 2400:
        over = len(result) - 2400
        ang = s0['angle'][:len(s0['angle']) - over - 6].rsplit(' ', 1)[0] + ' ...'
        result = build(ang)
    assert len(result) <= 2400, (g, len(result))
    rationale = ('A set of questions and tests, not findings; every cited message is unverified dev-file evidence. '
                 + ' '.join('%s: %s.' % (i, w) for i, w in REFS[g])
                 + ' file:groups/%s/charter-r1.md: the full charter text.' % g)
    assert len(rationale) <= 1500, (g, len(rationale))
    msg = {'kind': 'charter', 'author': 'director', 'round': 1, 'channel': g,
           'subtask': 'Charter for group %s, round 1: %s' % (g, c['title']),
           'result': result, 'rationale': rationale,
           'refs': [i for i, _ in REFS[g]] + ['file:groups/%s/charter-r1.md' % g],
           'tags': ['charter', 'round-1'] + (['long-shot'] if c['long_shot'] else [])}
    mp = os.path.join(HERE, 'msg_charter_%s.json' % g)
    io.open(mp, 'w', encoding='utf-8', newline='\n').write(json.dumps(msg, indent=1))
    print(g, path, len(result), len(rationale))
