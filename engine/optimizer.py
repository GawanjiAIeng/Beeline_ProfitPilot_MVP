"""Budget-aware campaign portfolio heuristic with strict non-overlapping contacts.
Not a mathematical proof of global optimality: produces a feasible greedy portfolio.
"""
import numpy as np
import pandas as pd


def optimize(candidates,budget=85000,max_campaigns=10,max_contacts=5500,min_audience=35):
    if candidates.empty or budget<=0 or max_campaigns<1 or max_contacts<1:
        return pd.DataFrame(),pd.DataFrame(),_totals(pd.DataFrame(),budget)
    # Pick one best offer per subscriber first: guarantees no one is contacted twice.
    ranked=candidates.sort_values(['expected_net_kzt','probability'],ascending=False)
    single=ranked.drop_duplicates('subscriber_id').copy()
    groups=[]
    for key,g in single.groupby('campaign_key',sort=False):
        g=g.sort_values('expected_net_kzt',ascending=False)
        if len(g)<min_audience:continue
        groups.append((key,g))
    # Campaign ranking rewards incremental profit and uses the observed group audience.
    groups.sort(key=lambda t: t[1].expected_net_kzt.sum() / (1200 + t[1].contact_cost.sum()),reverse=True)
    remaining_budget=float(budget)
    remaining_contacts=int(max_contacts)
    chosen=[]
    detail=[]
    per_campaign_contacts=max(min_audience, int(np.ceil(max_contacts / max_campaigns * 1.45)))
    per_campaign_budget=max(1., float(budget)/max_campaigns*1.50)
    for key,g in groups:
        if len(chosen)>=max_campaigns or remaining_contacts<min_audience:break
        subset=[]
        spend=0.0
        for row in g.itertuples(index=False):
            if len(subset)>=min(remaining_contacts,per_campaign_contacts):break
            if spend+row.contact_cost>min(remaining_budget,per_campaign_budget)+1e-8:continue
            subset.append(row)
            spend+=float(row.contact_cost)
        if len(subset)<min_audience:continue
        picked=pd.DataFrame(subset,columns=g.columns)
        p_cost=float(picked.contact_cost.sum())
        gross=float(picked.expected_gross_kzt.sum())
        net=float(picked.expected_net_kzt.sum())
        if net<=0:continue
        first=picked.iloc[0]
        cid=f'C{len(chosen)+1:02d}'
        chosen.append({
            'campaign_id':cid,'segment':first.segment,'from_plan':first.current_plan,
            'to_plan':first.target_plan,'channel':first.channel,
            'audience':len(picked),'contact_cost_kzt':p_cost,
            'expected_gross_kzt':gross,'expected_net_kzt':net,
            'avg_conversion_pct':100*float(picked.probability.mean()),
            'roi_x':(net/p_cost if p_cost else np.nan),
            'avg_uplift_per_contact_kzt':net/len(picked),
        })
        picked=picked.copy()
        picked['campaign_id']=cid
        detail.append(picked)
        remaining_budget-=p_cost
        remaining_contacts-=len(picked)
    campaigns=pd.DataFrame(chosen)
    assignments=pd.concat(detail,ignore_index=True) if detail else pd.DataFrame()
    return campaigns,assignments,_totals(campaigns,budget)


def _totals(campaigns,budget):
    if campaigns.empty:return {'campaigns':0,'contacts':0,'spend':0.,'gross':0.,'net':0.,'budget':float(budget),'roi_x':0.}
    spend=float(campaigns.contact_cost_kzt.sum())
    gross=float(campaigns.expected_gross_kzt.sum())
    return {'campaigns':len(campaigns),'contacts':int(campaigns.audience.sum()),
            'spend':spend,'gross':gross,'net':gross-spend,'budget':float(budget),
            'roi_x':(gross-spend)/spend if spend else 0.}


def pilot_experiment(candidates, sample_size=400,seed=91):
    """Synthetic A/B-like exploratory simulation; not actual randomized customer trial."""
    if candidates.empty:return pd.DataFrame()
    rng=np.random.default_rng(seed)
    rows=[]
    for channel,g in candidates.groupby('channel'):
        pool=g.drop_duplicates('subscriber_id')
        if pool.empty:continue
        n=min(int(sample_size),len(pool))
        sample=pool.sample(n=n,random_state=seed)
        observed=rng.binomial(1,sample.probability.to_numpy())
        rows.append({'channel':channel,'pilot_audience':n,
                     'model_conversion_pct':100*float(sample.probability.mean()),
                     'simulated_conversions':int(observed.sum()),
                     'simulated_conversion_pct':100*float(observed.mean()),
                     'contact_cost_kzt':float(sample.contact_cost.sum()),
                     'simulated_net_kzt':float((observed*sample.monthly_uplift_kzt.to_numpy()*3-sample.contact_cost.to_numpy()).sum())})
    return pd.DataFrame(rows).sort_values('simulated_net_kzt',ascending=False)
