"""Paired online forecasting through an invisible branch change."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

HAZARDS = (0.0, 0.005, 0.01, 0.02)
HORIZON = 5
STEPS = 180


def propagate(q, hazard, steps=1):
    """Probability of branch A after unobserved, symmetric branch flips."""
    return 0.5 + (q - 0.5) * (1.0 - 2.0 * hazard)**steps


def filter_branch(signs, r, hazard):
    """Prior and posterior of branch A at each origin; -r denotes branch A."""
    log_odds = 0.0
    increment = np.log1p(-r)-np.log1p(r)
    prior, posterior = [], []
    for y in signs:
        prior.append(expit(log_odds))
        log_odds += y*increment
        posterior.append(expit(log_odds))
        if hazard:
            log_odds = np.logaddexp(np.log1p(-hazard)+log_odds,np.log(hazard)) - np.logaddexp(
                np.log1p(-hazard),np.log(hazard)+log_odds)
    return np.array(prior), np.array(posterior)


def trial(seed):
    rng = np.random.default_rng(seed)
    r = rng.uniform(.45, .85)
    phase = rng.uniform(-np.pi, np.pi)
    starts_a = bool(rng.integers(2))
    onset = int(rng.integers(70, 91))
    uniforms = rng.uniform(size=(STEPS, 4))
    x = 2*np.pi*np.mod(.381966*np.arange(STEPS+HORIZON)+.137, 1)
    # Observation schedule stays (1,2). Only the requested future response
    # uses (1,2.16). Both arms take their fourth shot at x*+phase=0 mod 2pi.
    means_a = r*np.cos(1.16*x+phase)
    means_b = r*np.cos(x+phase)
    means_a, means_b = means_a[HORIZON:], means_b[HORIZON:]
    outcomes = []
    for scenario in ('persistent', 'swap'):
        is_a = np.full(STEPS+HORIZON, starts_a)
        if scenario == 'swap':
            is_a[onset:] = not starts_a
        # The first three shots and the fourth passive shot carry zero branch
        # information because r and phase are known. The flag 0 is their
        # exact neutral likelihood ratio, not a missing observation.
        signs = np.where(uniforms[:,3] < (1+r*np.where(is_a[:STEPS],-1,1))/2, 1, -1)
        future_truth = np.where(is_a[HORIZON:],means_a,means_b)
        for acquisition in ('passive','phase'):
            q_sign = signs if acquisition=='phase' else np.zeros(STEPS,dtype=int)
            for h in HAZARDS:
                prior, post = filter_branch(q_sign, r, h)
                future_p = propagate(prior, h, HORIZON)
                pred = future_p*means_a + (1-future_p)*means_b
                loss = (pred-future_truth)**2
                support = np.where(is_a[:STEPS],post,1-post)
                first = np.flatnonzero(support[onset:onset+30] >= .9)
                outcomes.append(dict(scenario=scenario, acquisition=acquisition, hazard=h,
                    early_mse=float(np.mean(loss[onset:onset+15])),
                    branch_correct=float(np.mean(support[onset:onset+15])),
                    confident_delay=int(first[0]) if len(first) else None,
                    confident_error=bool(np.any(support[onset:onset+30] <= .1))))
    return dict(seed=seed,r=r,phase=phase,onset=onset,starts_a=starts_a,rows=outcomes)


def summarize(trials):
    summary=[]
    for k,shape in enumerate(trials[0]['rows']):
        group=[run['rows'][k] for run in trials]
        delays=[a['confident_delay'] for a in group if a['confident_delay'] is not None]
        summary.append({**{s:shape[s] for s in ('scenario','acquisition','hazard')},
            'early_mse':float(np.mean([a['early_mse'] for a in group])),
            'branch_correct':float(np.mean([a['branch_correct'] for a in group])),
            'confident_by_30':len(delays)/len(group),
            'median_delay_given_confident':float(np.median(delays)) if delays else None,
            'confident_error':float(np.mean([a['confident_error'] for a in group]))})
    contrasts={}
    rng=np.random.default_rng(55011)
    boot=rng.integers(len(trials),size=(20000,len(trials)))
    for scenario in ('swap','persistent'):
        def scores(policy,hazard):
            return np.array([next(row['early_mse'] for row in run['rows']
                if (row['scenario'],row['acquisition'],row['hazard'])==(scenario,policy,hazard))
                for run in trials])
        for name,left,right in [('static_minus_hazard',scores('phase',0),scores('phase',.01)),
                                ('passive_minus_phase',scores('passive',.01),scores('phase',.01))]:
            g=left-right
            contrasts[f'{scenario}_{name}']=dict(gain=float(np.mean(g)),
                interval=np.quantile(g[boot].mean(axis=1),[.025,.975]).tolist())
    return summary,contrasts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--runs',type=int,default=256)
    args=parser.parse_args()
    if args.runs < 2: parser.error('use at least two paired runs')
    trials=[trial(k) for k in range(58200,58200+args.runs)]
    summary,contrasts=summarize(trials)
    result=dict(protocol=dict(steps=STEPS,horizon=HORIZON,shots=4,known=['r','phase','query schedule'],
        observed_scales=[1,2],query_scales=[1,2.16],early_origins=15,confidence_window=30,
        primary_hazard=.01,confidence=.9,bootstrap_draws=20000,bootstrap_seed=55011),
        summary=summary,contrasts=contrasts,trials=trials)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for a in summary:
        if a['hazard'] in (0,.01): print(a)
    print(contrasts)


if __name__=='__main__':
    main()
