"""Deterministic, entirely fictional Beeline-like telecom demo data.
No actual company subscriber records, prices, outcomes or brand affiliation.
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 2026
N = 23441
PLANS = pd.DataFrame([
    ('Start', 1990, 6, 100),
    ('Lite', 2990, 12, 150),
    ('Smart', 3990, 20, 200),
    ('Plus', 4990, 35, 250),
    ('Max', 6490, 60, 400),
    ('Ultra', 7990, 100, 600),
    ('Infinity', 9990, 160, 900),
], columns=['plan','price','data_gb','minutes'])
CHANNELS = {'Push': 0.3, 'SMS': 9.0, 'In-app': 2.0, 'Call': 85.0}  # illustrative KZT/contact
CHANNEL_POWER = {'Push': -0.22, 'SMS': 0.08, 'In-app': 0.18, 'Call': 0.43}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_customers(n=N, seed=SEED):
    rng = np.random.default_rng(seed)
    plan_i = rng.choice(len(PLANS), size=n, p=[.12,.18,.24,.22,.13,.075,.035])
    price = PLANS.price.to_numpy()[plan_i]
    included = PLANS.data_gb.to_numpy()[plan_i]
    demand = np.exp(rng.normal(np.log(np.maximum(included*.84, 1)), .6, n))
    data = np.clip(demand, .2, 240)
    extra_spend = np.where(data > included, np.minimum((data-included)*55, 1700), 0)
    arpu = np.maximum(700, price + extra_spend + rng.normal(0, 200, n)).round(0)
    tenure = rng.integers(1, 97, n)
    days = np.clip(rng.normal(17, 7, n), 0, 30).round().astype(int)
    risk = np.clip(.12 + .24*(days<8) + .1*(tenure<6) + rng.normal(0,.08,n), .01,.95)
    frame = pd.DataFrame({
        'subscriber_id':[f'SUB-{i:06d}' for i in range(1,n+1)],
        'plan_idx':plan_i,
        'current_plan':PLANS.plan.to_numpy()[plan_i],
        'monthly_fee_kzt':price,
        'arpu_kzt':arpu,
        'data_used_gb':data.round(1),
        'included_data_gb':included,
        'voice_minutes':np.maximum(0, rng.normal(110,85,n)).round().astype(int),
        'tenure_months':tenure,
        'active_days_30d':days,
        'churn_risk':risk.round(3),
        'region':rng.choice(['Almaty','Astana','Shymkent','Karaganda','Aktobe','Other'],n,p=[.23,.19,.14,.13,.11,.20]),
        'preferred_channel':rng.choice(['Push','SMS','In-app','Call'], n, p=[.4,.27,.25,.08]),
        'marketing_consent':rng.choice([True,False],n,p=[.88,.12]),
    })
    frame['utilization']=(frame.data_used_gb / frame.included_data_gb).round(3)
    frame['segment']=np.select([frame.utilization<.65,frame.utilization<1.05,frame.utilization<1.65],["Light users","Balanced users","Data hungry"],default="Power users")
    return frame


def true_acceptance_probability(df):
    """Hidden fictional behavioral process; used only to make *demo* training labels."""
    gap=(df.target_price.to_numpy()-df.monthly_fee_kzt.to_numpy())/1000
    added=(df.target_data.to_numpy()-df.included_data_gb.to_numpy())
    need=np.maximum(df.data_used_gb.to_numpy()-df.included_data_gb.to_numpy(),0)
    value=np.minimum(added, need+5)/35
    pref=(df.channel.to_numpy()==df.preferred_channel.to_numpy()).astype(float)
    channel=np.array([CHANNEL_POWER[c] for c in df.channel])
    score=(-1.15 -.27*gap + 1.8*np.clip(value,0,3) + .47*np.log1p(need)
           + .6*pref + channel + .025*df.active_days_30d.to_numpy()
           - 1.3*df.churn_risk.to_numpy() + .12*np.log1p(df.tenure_months.to_numpy()))
    return np.clip(sigmoid(score),.025,.88)


def generate_history(customers, n=38000, seed=SEED+1):
    """Synthetic logged offers for a supervised response-model demonstration."""
    rng=np.random.default_rng(seed)
    ids=rng.integers(0,len(customers),n)
    rows=customers.iloc[ids].reset_index(drop=True).copy()
    jumps=rng.choice([1,2,3],n,p=[.68,.26,.06])
    targets=np.minimum(rows.plan_idx.to_numpy()+jumps,len(PLANS)-1)
    rows['target_idx']=targets
    rows['target_plan']=PLANS.plan.to_numpy()[targets]
    rows['target_price']=PLANS.price.to_numpy()[targets]
    rows['target_data']=PLANS.data_gb.to_numpy()[targets]
    rows['channel']=rng.choice(list(CHANNELS), n, p=[.35,.27,.28,.1])
    p=true_acceptance_probability(rows)
    rows['accepted']=rng.binomial(1,p)
    rows['logged_probability']=p
    return rows


def prepare_data(path='data/subscribers.csv'):
    destination=Path(path)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if not destination.exists():
        generate_customers().to_csv(destination,index=False)
    return pd.read_csv(destination)


def validate_uploaded_customers(df):
    needed={'subscriber_id','plan_idx','current_plan','monthly_fee_kzt','arpu_kzt',
            'data_used_gb','included_data_gb','voice_minutes','tenure_months',
            'active_days_30d','churn_risk','region','preferred_channel','marketing_consent'}
    missing=sorted(needed-set(df.columns))
    if missing: raise ValueError('Missing required columns: '+', '.join(missing))
    x=df.copy()
    if x.subscriber_id.isna().any() or x.subscriber_id.duplicated().any():
        raise ValueError('Subscriber IDs must be unique and non-null')
    numeric=['plan_idx','monthly_fee_kzt','arpu_kzt','data_used_gb','included_data_gb','voice_minutes','tenure_months','active_days_30d','churn_risk']
    for col in numeric:
        x[col]=pd.to_numeric(x[col],errors='coerce')
    if x[numeric].isna().any().any(): raise ValueError('Numeric fields contain missing/invalid values')
    if (~x.plan_idx.isin(range(len(PLANS)))).any(): raise ValueError('Invalid plan_idx')
    if (x.included_data_gb<=0).any() or (x.monthly_fee_kzt<=0).any():
        raise ValueError('Data allowances and fees must be positive')
    if (x.churn_risk.lt(0)|x.churn_risk.gt(1)).any(): raise ValueError('churn_risk must be between 0 and 1')
    if (~x.preferred_channel.isin(CHANNELS)).any():raise ValueError('Invalid preferred_channel')
    consent=x.marketing_consent.astype(str).str.lower()
    if (~consent.isin(['true','false','1','0'])).any():raise ValueError('Invalid marketing_consent')
    x['marketing_consent']=consent.isin(['true','1'])
    x['plan_idx']=x.plan_idx.astype(int)
    x['utilization']=x.data_used_gb/x.included_data_gb
    x['segment']=np.select([x.utilization<.65,x.utilization<1.05,x.utilization<1.65],['Light users','Balanced users','Data hungry'],default='Power users')
    return x
