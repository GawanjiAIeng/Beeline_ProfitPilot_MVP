import numpy as np
import pandas as pd
import pytest
from engine.data import generate_customers,generate_history,validate_uploaded_customers,PLANS
from engine.model import train_model,make_offer_candidates
from engine.optimizer import optimize,pilot_experiment

@pytest.fixture(scope='module')
def fixture_pipeline():
    clients=generate_customers(1200,seed=15)
    history=generate_history(clients,n=4000,seed=15)
    model,metrics,_=train_model(clients,history=history)
    offers=make_offer_candidates(clients,model)
    return clients,model,metrics,offers

def test_default_shape():
    assert len(generate_customers())==23441
    assert len(PLANS)==7

def test_model_scores(fixture_pipeline):
    _,_,metrics,offers=fixture_pipeline
    assert metrics['roc_auc']>=0.5
    assert ((offers.probability>=0)&(offers.probability<=1)).all()
    assert (offers.expected_net_kzt>0).all()
    assert (offers.monthly_uplift_kzt>0).all()

def test_constraints_and_unique_contact(fixture_pipeline):
    customers,_,_,offers=fixture_pipeline
    campaigns,assignments,s=optimize(offers,budget=1100,max_campaigns=3,max_contacts=200,min_audience=4)
    assert len(campaigns)<=3
    assert s['spend']<=1100+1e-5
    assert s['contacts']<=200
    assert assignments.subscriber_id.is_unique
    assert set(assignments.subscriber_id).issubset(set(customers.loc[customers.marketing_consent,'subscriber_id']))
    assert s['net']>=0

def test_empty_budget(fixture_pipeline):
    _,_,_,offers=fixture_pipeline
    campaigns,assignments,summary=optimize(offers,budget=0)
    assert campaigns.empty and assignments.empty and summary['spend']==0

def test_pilots(fixture_pipeline):
    *_,offers=fixture_pipeline
    pilots=pilot_experiment(offers,sample_size=30)
    assert not pilots.empty
    assert (pilots.pilot_audience<=30).all()

def test_uploaded_validation():
    df=generate_customers(50)
    assert len(validate_uploaded_customers(df))==50
    with pytest.raises(ValueError):validate_uploaded_customers(df.drop(columns=['subscriber_id']))
    bad=df.copy();bad.loc[1,'subscriber_id']=bad.loc[0,'subscriber_id']
    with pytest.raises(ValueError):validate_uploaded_customers(bad)
