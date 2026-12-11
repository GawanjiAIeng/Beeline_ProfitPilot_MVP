"""Headless end-to-end run to verify and export a complete demo portfolio."""
from pathlib import Path
from engine.data import prepare_data
from engine.model import train_model,make_offer_candidates
from engine.optimizer import optimize,pilot_experiment

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    subs=prepare_data(root/'data'/'subscribers.csv')
    print(f'Loaded {len(subs):,} fictional customers')
    model,metrics,_=train_model(subs)
    print(f"Demo holdout ROC AUC: {metrics['roc_auc']:.3f}")
    offers=make_offer_candidates(subs,model,horizon=3)
    campaigns,assignments,summary=optimize(offers,budget=85000,max_campaigns=8,max_contacts=5500)
    folder=root/'outputs'
    folder.mkdir(exist_ok=True)
    campaigns.to_csv(folder/'campaign_plan.csv',index=False)
    assignments.to_csv(folder/'assignments.csv',index=False)
    pilot_experiment(offers).to_csv(folder/'pilot_simulation.csv',index=False)
    print('Campaigns:',summary['campaigns'],'Contacts:',summary['contacts'])
    print('Spend:',round(summary['spend']),'KZT; expected net:',round(summary['net']),'KZT')
    print('Exports saved in outputs/')
    assert summary['campaigns']<=8
    assert summary['spend']<=85000+1e-5
    assert summary['contacts']<=5500
    assert assignments.subscriber_id.is_unique if not assignments.empty else True
