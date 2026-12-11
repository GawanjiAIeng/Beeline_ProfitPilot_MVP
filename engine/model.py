"""Train and score a transparent demo propensity model."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data import PLANS, CHANNELS, generate_history

NUMERIC=['monthly_fee_kzt','arpu_kzt','data_used_gb','included_data_gb','tenure_months',
         'active_days_30d','churn_risk','utilization','price_gap_kzt','data_gain_gb',
         'unmet_need_gb','matches_preference']
CATEGORICAL=['current_plan','target_plan','channel','preferred_channel','region']


def offer_features(rows):
    x=rows.copy()
    x['price_gap_kzt']=x.target_price-x.monthly_fee_kzt
    x['data_gain_gb']=x.target_data-x.included_data_gb
    x['unmet_need_gb']=np.maximum(x.data_used_gb-x.included_data_gb,0)
    x['matches_preference']=(x.channel==x.preferred_channel).astype(int)
    x['utilization']=x.data_used_gb / x.included_data_gb
    return x


def train_model(customers, seed=42, history=None):
    if history is None:history=generate_history(customers)
    history=offer_features(history)
    X=history[NUMERIC+CATEGORICAL]
    y=history.accepted
    xtrain,xtest,ytrain,ytest=train_test_split(X,y,test_size=.25,random_state=seed,stratify=y)
    prep=ColumnTransformer([
        ('numeric',StandardScaler(),NUMERIC),
        ('category',OneHotEncoder(handle_unknown='ignore'),CATEGORICAL)
    ])
    pipe=Pipeline([('prep',prep),('clf',LogisticRegression(max_iter=400,C=.35))])
    pipe.fit(xtrain,ytrain)
    probabilities=pipe.predict_proba(xtest)[:,1]
    metrics={
        'roc_auc':float(roc_auc_score(ytest, probabilities)),
        'average_precision':float(average_precision_score(ytest,probabilities)),
        'brier_score':float(brier_score_loss(ytest,probabilities)),
        'observed_conversion':float(ytest.mean()),
        'training_offers':len(xtrain),'holdout_offers':len(xtest)
    }
    evaluation=pd.DataFrame({'actual':ytest.to_numpy(),'predicted':probabilities})
    return pipe,metrics,evaluation


def make_offer_candidates(customers,model,horizon=3,channels=('Push','SMS','In-app','Call')):
    eligible=customers[(customers.marketing_consent)&(customers.plan_idx<len(PLANS)-1)].copy()
    frames=[]
    # Only recommend upgrades, and forbid current/cheaper plans by construction.
    for jump in (1,2):
        base=eligible[eligible.plan_idx+jump<len(PLANS)].copy()
        if base.empty:continue
        ix=base.plan_idx.to_numpy()+jump
        base['target_idx']=ix
        base['target_plan']=PLANS.plan.to_numpy()[ix]
        base['target_price']=PLANS.price.to_numpy()[ix]
        base['target_data']=PLANS.data_gb.to_numpy()[ix]
        for channel in channels:
            item=base.copy()
            item['channel']=channel
            frames.append(item)
    if not frames:return pd.DataFrame()
    out=pd.concat(frames,ignore_index=True)
    features=offer_features(out)
    out['probability']=model.predict_proba(features[NUMERIC+CATEGORICAL])[:,1]
    out['contact_cost']=out.channel.map(CHANNELS).astype(float)
    # Conservative economic basis: uplift versus actual average spend, not plan sticker price.
    out['monthly_uplift_kzt']=out.target_price-out.arpu_kzt
    out['expected_gross_kzt']=out.probability*out.monthly_uplift_kzt*horizon
    out['expected_net_kzt']=out.expected_gross_kzt-out.contact_cost
    out=out[(out.monthly_uplift_kzt>0)&(out.expected_net_kzt>0)].copy()
    out['campaign_key']=out.segment+' · '+out.current_plan+' → '+out.target_plan+' · '+out.channel
    return out
