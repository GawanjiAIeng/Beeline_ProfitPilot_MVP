"""ProfitPilot — local campaign intelligence MVP. Run: streamlit run app.py"""
from pathlib import Path
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from engine.data import PLANS, CHANNELS, prepare_data, validate_uploaded_customers, generate_history
from engine.model import train_model, make_offer_candidates
from engine.optimizer import optimize, pilot_experiment

st.set_page_config(page_title='ProfitPilot | Beeline Marketing Intelligence',page_icon='🟡',layout='wide',initial_sidebar_state='expanded')
ROOT=Path(__file__).resolve().parent
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[class*="css"],.stApp {font-family:'DM Sans',sans-serif!important}
.stApp {background:#090e19;color:#eef3ff}
[data-testid="stSidebar"] {background:#101826;border-right:1px solid #263148}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2rem;max-width:1540px}
h1,h2,h3,h4 {font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.035em}
h1{font-size:2.55rem!important;line-height:1.1}
h3{font-size:1.2rem!important}
[data-testid="stMetric"] {background:#141e30;border:1px solid #25344c;border-radius:16px;padding:17px 20px}
[data-testid="stMetricLabel"]{color:#aab8cf!important}
[data-testid="stMetricValue"]{color:#f4f7ff!important;font-family:'Space Grotesk',sans-serif}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"] {background:#ffe045!important;color:#191d23!important;border:none;border-radius:10px;font-weight:800}
.stButton>button {border-radius:10px}
[data-testid="stDataFrame"]{border:1px solid #273851;border-radius:13px}
.stTabs [data-baseweb="tab-list"]{gap:12px}.stTabs [data-baseweb="tab"]{background:#152135;border-radius:9px;padding:11px 19px}
.stTabs [aria-selected="true"]{background:#f8d93f!important;color:#101a2c!important}
.info-tile{background:linear-gradient(135deg,#18253a,#101b2c);border:1px solid #2e4058;padding:22px;border-radius:17px;margin-bottom:14px}
.info-tile .eyebrow{font-size:11px;letter-spacing:2px;color:#f9d840;font-weight:800}
.info-tile .big{font-family:'Space Grotesk';font-size:26px;font-weight:700;margin:10px 0;color:white}
.info-tile .desc{color:#aabbd1;font-size:13px}
.sectionlabel{font-weight:700;color:#a9b7cd;text-transform:uppercase;letter-spacing:1.4px;font-size:12px;margin:15px 0}
.brand{font-weight:800;font-size:27px;letter-spacing:-1.5px;color:white}.brand span{color:#ffdd37}
.hero{padding:27px 29px;border:1px solid #3b4050;border-radius:20px;background:radial-gradient(circle at 90% 15%,#534b1d 0%,#1d2634 38%,#121c2c 75%);margin-bottom:25px}
.hero .tag{color:#f4d94c;font-size:12px;font-weight:800;letter-spacing:2px}
.hero .desc{color:#bfccda;max-width:750px;font-size:15px}
.smallmuted{color:#9eacc1;font-size:13px}
</style>''',unsafe_allow_html=True)

@st.cache_data(show_spinner='Generating 23,441 fictional subscriber profiles...')
def default_data():return prepare_data(str(ROOT/'data'/'subscribers.csv'))

@st.cache_resource(show_spinner='Training demo conversion model...')
def cached_model():
    customer=default_data()
    return train_model(customer)

@st.cache_data(show_spinner='Scoring upgrade opportunities...')
def cached_offers(horizon):
    model,_,_=cached_model()
    return make_offer_candidates(default_data(),model,horizon=horizon)

fmt=lambda n:f'{n:,.0f}'

def kzt(n):
    if abs(n)>=1e6:return f'₸{n/1e6:,.2f}M'
    if abs(n)>=1000:return f'₸{n/1000:,.1f}K'
    return f'₸{n:,.0f}'

def chart_style(fig,height=360):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#131e30',plot_bgcolor='#131e30',
                      font=dict(family='DM Sans',color='#cad5e6',size=12),
                      margin=dict(l=18,r=18,t=40,b=15),height=height,
                      legend=dict(orientation='h',y=-.25),colorway=['#ffe04a','#63d6bd','#8898ff','#f38da9'])
    fig.update_xaxes(showgrid=False,zeroline=False)
    fig.update_yaxes(gridcolor='#26354b',zeroline=False)
    return fig

with st.sidebar:
    st.markdown('<div class="brand">◈ Profit<span>Pilot</span></div><p class="smallmuted">BEELINE • TARIFF INTELLIGENCE</p>',unsafe_allow_html=True)
    st.divider()
    st.markdown('##### Campaign controls')
    budget=st.slider('Marketing budget (KZT)',10000,500000,85000,5000)
    max_campaigns=st.slider('Maximum campaigns',1,10,8)
    max_contacts=st.slider('Maximum contacts',500,15000,5500,250)
    horizon=st.select_slider('Revenue horizon (months)',options=[1,2,3,4,6,12],value=3)
    st.markdown('##### Dataset')
    uploaded=st.file_uploader('Bring your own subscribers CSV',type=['csv'],help='Must use the demo-compatible schema; see data/SCHEMA.md')
    st.caption('Uses synthetic examples by default. No real customer data or external APIs.')
    st.divider()
    st.caption('⚠ Forecasts are simulated estimates, not verified causal uplift. KZT prices and contact costs are fictional.')

customers=default_data()
if uploaded is not None:
    try:
        customers=validate_uploaded_customers(pd.read_csv(uploaded))
        st.sidebar.success(f'Loaded {len(customers):,} subscribers')
    except Exception as e:
        st.sidebar.error(f'CSV validation: {e} • Using demo dataset')
        customers=default_data()

with st.spinner('Building a feasible campaign portfolio...'):
    model,metrics,evaluation=cached_model()
    if uploaded is None: candidates=cached_offers(horizon)
    else: candidates=make_offer_candidates(customers,model,horizon=horizon)
    campaigns,assignments,totals=optimize(candidates,budget,max_campaigns,max_contacts)

st.markdown('''<div class="hero"><div class="tag">◉  TELECOM GROWTH CONTROL CENTER  /  MVP 01</div>
<h1>Turn tariff offers into<br><span style="color:#ffe04a">profitable growth.</span></h1>
<p class="desc">AI-powered upgrade propensity, campaign simulations and constrained budget allocation. Know who to contact, what to offer, and how much value a campaign could create.</p>
<div class="smallmuted">● Local-first &nbsp; • &nbsp; Demo subscribers: 23,441 &nbsp; • &nbsp; Up to 10 campaigns &nbsp; • &nbsp; No API key required</div></div>''',unsafe_allow_html=True)

cols=st.columns(5)
for col,label,value,delta in zip(cols,
     ['Projected net uplift','Projected gross uplift','Campaign spend','Target subscribers','Selected campaigns'],
     [kzt(totals['net']),kzt(totals['gross']),kzt(totals['spend']),fmt(totals['contacts']),f"{totals['campaigns']} / {max_campaigns}"],
     [f'{horizon}-month forecast','Expected, not guaranteed',f"{totals['spend']/budget*100:.1f}% of budget",'Unique, consented','Limit enforced']):
    col.metric(label,value,delta)

st.caption('Economic model: expected incremental revenue = predicted offer acceptance × (new monthly tariff fee − existing monthly ARPU) × selected months. Net = incremental revenue − contact costs. Assumes full-horizon retention; no causal effect estimation.')

tab1,tab2,tab3,tab4,tab5=st.tabs(['◈ Mission control','✦ Campaign studio','♙ Subscriber explorer','◎ Model lab','ⓘ How it works'])
with tab1:
    a,b=st.columns([1.35,1])
    with a:
        st.subheader('Campaign value leaderboard')
        if len(campaigns):
            fig=px.bar(campaigns.sort_values('expected_net_kzt'),x='expected_net_kzt',y='campaign_id',orientation='h',
                 color='channel',hover_data=['segment','from_plan','to_plan','audience'],
                 labels={'expected_net_kzt':'Expected net uplift (KZT)','campaign_id':'Campaign'})
            st.plotly_chart(chart_style(fig,390),use_container_width=True)
        else:st.info('No profitable campaigns fit these constraints. Increase the budget or contact limit.')
    with b:
        st.subheader('Audience by current plan')
        dist=customers.current_plan.value_counts().reset_index()
        fig=px.pie(dist,values='count',names='current_plan',hole=.63,
                   color_discrete_sequence=['#ffe04a','#64d6bd','#7b9dff','#c490ee','#f5a77f','#a4b7c9','#e5eefa'])
        fig.update_traces(textinfo='percent',hovertemplate='%{label}: %{value:,} subscribers')
        st.plotly_chart(chart_style(fig,390),use_container_width=True)
    c,d=st.columns(2)
    with c:
        st.subheader('Portfolio budget utilization')
        fig=go.Figure(go.Bar(x=['Spend','Remaining'],y=[totals['spend'],max(0,budget-totals['spend'])],
                              marker_color=['#ffe04a','#2d3e55'],text=[kzt(totals['spend']),kzt(max(0,budget-totals['spend']))],textposition='auto'))
        fig.update_layout(yaxis_title='KZT')
        st.plotly_chart(chart_style(fig,270),use_container_width=True)
    with d:
        st.subheader('Potential demand pressure')
        hist=customers.segment.value_counts().rename_axis('segment').reset_index(name='subscribers')
        fig=px.bar(hist,x='segment',y='subscribers',color='segment',text='subscribers')
        fig.update_layout(showlegend=False)
        st.plotly_chart(chart_style(fig,270),use_container_width=True)

with tab2:
    st.subheader('The recommended campaign portfolio')
    st.markdown('<p class="smallmuted">Each subscriber is assigned to at most one campaign; selections are budget and contact constrained.</p>',unsafe_allow_html=True)
    if not campaigns.empty:
        display=campaigns[['campaign_id','segment','from_plan','to_plan','channel','audience',
                           'avg_conversion_pct','contact_cost_kzt','expected_net_kzt','roi_x']].copy()
        st.dataframe(display,hide_index=True,use_container_width=True,
          column_config={'avg_conversion_pct':st.column_config.NumberColumn('Expected conversion %',format='%.1f%%'),
                         'contact_cost_kzt':st.column_config.NumberColumn('Campaign cost (KZT)',format='%.0f'),
                         'expected_net_kzt':st.column_config.NumberColumn('Net forecast (KZT)',format='%.0f'),
                         'roi_x':st.column_config.NumberColumn('Net ROI (x)',format='%.1f')})
        st.download_button('↓ Export campaign plan CSV',campaigns.to_csv(index=False).encode(),
                           'campaign_plan.csv','text/csv',type='primary')
        st.download_button('↓ Export subscriber assignments CSV',assignments[['subscriber_id','campaign_id',
            'current_plan','target_plan','channel','probability','expected_net_kzt']].to_csv(index=False).encode(),
            'campaign_assignments.csv','text/csv')
        chosen_id=st.selectbox('Inspect a campaign',campaigns.campaign_id)
        r=campaigns.set_index('campaign_id').loc[chosen_id]
        cc=st.columns(3)
        cc[0].metric('Predicted acceptance',f"{r.avg_conversion_pct:.1f}%")
        cc[1].metric('Expected net contribution',kzt(r.expected_net_kzt))
        cc[2].metric('Unique customers',fmt(r.audience))
        st.info(f"**{r.segment}** subscribers currently on **{r.from_plan}** are offered **{r.to_plan}** via **{r.channel}**. Estimated cost is {kzt(r.contact_cost_kzt)} over {int(r.audience):,} contacts.")
    else:st.warning('No campaigns fit the selected constraints.')
    st.divider()
    st.subheader('Pilot experiment sandbox')
    st.caption('A simulated draw from predicted conversion probabilities, not live A/B testing or real causal evidence.')
    pilot_n=st.slider('Simulated contacts per channel',100,1000,300,100,key='pilots')
    if st.button('Run simulated channel pilots'):
        st.session_state['pilot_results']=pilot_experiment(candidates,pilot_n)
    if 'pilot_results' in st.session_state:
        st.dataframe(st.session_state['pilot_results'],hide_index=True,use_container_width=True)

with tab3:
    st.subheader('Explore the subscriber base')
    aa,bb,cc=st.columns(3)
    region=aa.multiselect('Regions',sorted(customers.region.unique()),default=[])
    plans=bb.multiselect('Current plans',list(PLANS.plan),default=[])
    seg=cc.multiselect('Usage segment',sorted(customers.segment.unique()),default=[])
    view=customers.copy()
    if region:view=view[view.region.isin(region)]
    if plans:view=view[view.current_plan.isin(plans)]
    if seg:view=view[view.segment.isin(seg)]
    st.caption(f'Showing {len(view):,} subscribers (first 250 rows). Export contains all filtered rows.')
    st.dataframe(view[['subscriber_id','region','current_plan','monthly_fee_kzt','arpu_kzt',
        'data_used_gb','included_data_gb','utilization','segment','active_days_30d','churn_risk','marketing_consent']].head(250),hide_index=True,use_container_width=True,height=420)
    st.download_button('↓ Download filtered subscribers',view.to_csv(index=False).encode(),
                       'filtered_subscribers.csv','text/csv')
    st.caption('Subscriber IDs are fabricated. Do not enter real PII without an appropriate privacy and security review.')

with tab4:
    st.subheader('Conversion propensity model')
    st.caption('Logistic regression trained on simulated historical upgrade offers; holdout metrics measure recovery of a fictional response process, not real-world accuracy.')
    mm=st.columns(4)
    mm[0].metric('Holdout ROC AUC',f"{metrics['roc_auc']:.3f}")
    mm[1].metric('Average precision',f"{metrics['average_precision']:.3f}")
    mm[2].metric('Brier score',f"{metrics['brier_score']:.3f}")
    mm[3].metric('Historical offers',fmt(metrics['training_offers']+metrics['holdout_offers']))
    a,b=st.columns(2)
    with a:
        st.subheader('Probability calibration (holdout)')
        ev=evaluation.copy()
        ev['bin']=pd.cut(ev.predicted,bins=np.linspace(0,1,11),include_lowest=True)
        calib=ev.groupby('bin',observed=False).agg(predicted=('predicted','mean'),actual=('actual','mean'),size=('actual','size')).dropna().reset_index()
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='Ideal',line=dict(color='#698098',dash='dash')))
        fig.add_trace(go.Scatter(x=calib.predicted,y=calib.actual,mode='lines+markers',name='Demo model',line=dict(color='#ffe04a',width=3)))
        fig.update_layout(xaxis_title='Mean predicted acceptance',yaxis_title='Observed synthetic acceptance')
        st.plotly_chart(chart_style(fig,330),use_container_width=True)
    with b:
        st.subheader('Tariff catalogue (fictional)')
        st.dataframe(PLANS.rename(columns={'plan':'Plan','price':'Monthly fee (KZT)','data_gb':'Data (GB)','minutes':'Minutes'}),hide_index=True,use_container_width=True,height=310)
    st.info('Model is a response propensity predictor, not an uplift / causal treatment-effect model. For production, estimate incremental effect with randomized holdouts, cost calibration, fairness, consent and retention tracking.')

with tab5:
    st.subheader('Decision workflow')
    a,b,c=st.columns(3)
    for col,no,heading,body in [(a,'01','Discover','Profile 23,441 fictional customers by current plan, consumption, engagement and consent.'),
        (b,'02','Predict','Score upgrades using a supervised response model trained on fictional offer history.'),
        (c,'03','Optimize','Keep only expected-positive upgrades, assign each contact once and respect budget, audience and 10-campaign limits.')]:
        col.markdown(f'<div class="info-tile"><div class="eyebrow">STEP {no}</div><div class="big">{heading}</div><div class="desc">{body}</div></div>',unsafe_allow_html=True)
    st.markdown('''### What this MVP proves
- A real runnable local UI with synthetic customer data, trained model, campaign ranking and downloadable output.
- Distinguishes the current **ARPU** from the nominal monthly fee. Offers with negative expected economic value are excluded.
- Every contacted subscriber has marketing consent; every selected audience is mutually exclusive.
- Contact costs, revenue horizon and resource limits are interactive.

### What remains for the actual challenge
- Import the organizer's real synthetic dataset and match its schema, tariff dictionary and official evaluator/API.
- Run real or challenge-provided randomized **pilot experiments** and estimate **incremental treatment uplift** rather than ordinary conversion.
- Improve optimization (mixed-integer solver, optimality bounds, fairness/coverage policies) and calibrate revenue, retention and treatment costs.
- Verify submission format and official scoring; this dashboard's CSV is **not** claimed to be judge-compatible.

### Responsible use
Not an official Beeline product. All labels, subscriber records, prices, costs, responses and forecasts are fictional educational examples. No personal data, official tariff prices or customer contact mechanisms are included.''')
    st.code('python -m pytest -q\npython demo_cli.py\npython -m streamlit run app.py',language='powershell')

st.markdown('<p class="smallmuted" style="margin-top:38px;text-align:center">PROFITPILOT • Independent proof of concept • Local execution • Illustrative results only</p>',unsafe_allow_html=True)
