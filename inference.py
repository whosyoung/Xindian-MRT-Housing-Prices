"""Run M5 inference on the saved training split with python inference.py."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data" / "train_data.csv"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input_csv", nargs="?", type=Path, default=TRAIN,
                    help="Saved training CSV (default) or an original eight-column UCI CSV")
parser.add_argument("output_dir", nargs="?", type=Path, default=ROOT / "inference_output")
args = parser.parse_args()

tr = pd.read_csv(args.input_csv)
if tr.shape[1] == 8:
    # Preserve the original raw-CSV command line and its seeded split.
    tr.columns = ["No", "date", "age", "distance", "stores", "latitude", "longitude", "price"]
    tr["date"] = 2012 + np.round((tr["date"] - 2012) * 12) / 12
    tr = tr.sample(frac=0.8, random_state=42).reset_index(drop=True)
elif args.input_csv.resolve() in {
    (ROOT / "data" / "cleaned_data.csv").resolve(),
    (ROOT / "data" / "test_data.csv").resolve(),
}:
    parser.error("Use data/train_data.csv for inference, or run python inference.py with no arguments.")

out = args.output_dir
out.mkdir(parents=True, exist_ok=True)
tr['log_price']=np.log(tr.price); tr['log_distance']=np.log(tr.distance)
AGE_MEAN=tr.age.mean(); tr['age_c']=tr.age-AGE_MEAN
print('n',len(tr),'age mean',AGE_MEAN)
F='log_price ~ log_distance + age_c + I(age_c**2) + date + stores + latitude + longitude'
m=smf.ols(F,tr).fit(); h=m.get_robustcov_results('HC3')
n,p=int(m.nobs),len(m.params); dfr=m.df_resid; tc=st.t.ppf(.975,dfr)
print(m.summary())
names=list(m.params.index)
tab=pd.DataFrame({'coef':m.params,'se':m.bse,'t':m.tvalues,'p':m.pvalues,
  'ci_lo':m.conf_int()[0],'ci_hi':m.conf_int()[1],
  'hc3_se':h.bse,'hc3_t':h.tvalues,'hc3_p':h.pvalues,'hc3_lo':h.conf_int()[:,0],'hc3_hi':h.conf_int()[:,1]})
# partial R2
tab['partial_r2']=tab.t**2/(tab.t**2+dfr)
tab.to_csv(f'{out}/table_coefficients.csv',float_format='%.6g'); print(tab.round(5).to_string())
print('sigma',np.sqrt(m.scale),'R2',m.rsquared,'adjR2',m.rsquared_adj,'F',m.fvalue,m.f_pvalue,'df',m.df_model,dfr)
print('one-sided p (b1<0):', st.t.cdf(m.tvalues['log_distance'],dfr))
# Partial F tests
def pf(label, restr, H):
    r=smf.ols(restr,tr).fit(); q=int(r.df_resid-m.df_resid)
    Fv=((r.ssr-m.ssr)/q)/(m.ssr/dfr); pv=st.f.sf(Fv,q,dfr)
    w=h.wald_test(H,scalar=True,use_f=True)
    return dict(test=label,df1=q,df2=int(dfr),SSE_reduced=r.ssr,SSE_full=m.ssr,F=Fv,p=pv,F_hc3=float(w.statistic),p_hc3=float(w.pvalue),adjR2_reduced=r.rsquared_adj)
rows=[]
allslopes=', '.join(f'{k} = 0' for k in names[1:])
rows.append(dict(test='Overall: all 7 slopes = 0',df1=7,df2=int(dfr),SSE_reduced=m.centered_tss,SSE_full=m.ssr,F=m.fvalue,p=m.f_pvalue,
  F_hc3=float(h.wald_test(allslopes,scalar=True,use_f=True).statistic),p_hc3=float(h.wald_test(allslopes,scalar=True,use_f=True).pvalue),adjR2_reduced=0))
rows.append(pf('log(distance) = 0 (research question)','log_price ~ age_c + I(age_c**2) + date + stores + latitude + longitude','log_distance = 0'))
rows.append(pf('Age block: age_c = age_c^2 = 0','log_price ~ log_distance + date + stores + latitude + longitude','age_c = 0, I(age_c ** 2) = 0'))
rows.append(pf('Curvature: age_c^2 = 0','log_price ~ log_distance + age_c + date + stores + latitude + longitude','I(age_c ** 2) = 0'))
rows.append(pf('Location block: latitude = longitude = 0','log_price ~ log_distance + age_c + I(age_c**2) + date + stores','latitude = 0, longitude = 0'))
rows.append(pf('Date: date = 0','log_price ~ log_distance + age_c + I(age_c**2) + stores + latitude + longitude','date = 0'))
rows.append(pf('Stores: stores = 0','log_price ~ log_distance + age_c + I(age_c**2) + date + latitude + longitude','stores = 0'))
rows.append(pf('All six control terms = 0','log_price ~ log_distance','age_c = 0, I(age_c ** 2) = 0, date = 0, stores = 0, latitude = 0, longitude = 0'))
rows.append(pf('Accessibility block: log(distance) = stores = 0','log_price ~ age_c + I(age_c**2) + date + latitude + longitude','log_distance = 0, stores = 0'))
ft=pd.DataFrame(rows); ft.to_csv(f'{out}/table_f_tests.csv',index=False,float_format='%.6g'); print(ft.round(4).to_string())
# Unadjusted vs adjusted distance elasticity
u=smf.ols('log_price ~ log_distance',tr).fit()
print('unadjusted',u.params['log_distance'],u.bse['log_distance'],u.conf_int().loc['log_distance'].values,u.rsquared)
# progressive adjustment
seq=[('log(distance) only','log_price ~ log_distance'),
     ('+ age, age^2','log_price ~ log_distance + age_c + I(age_c**2)'),
     ('+ date','log_price ~ log_distance + age_c + I(age_c**2) + date'),
     ('+ stores','log_price ~ log_distance + age_c + I(age_c**2) + date + stores'),
     ('+ latitude, longitude (M5)',F)]
pr=[]
for lab,f in seq:
    r=smf.ols(f,tr).fit(); hr=r.get_robustcov_results('HC3'); i=list(r.params.index).index('log_distance')
    pr.append(dict(model=lab,coef=r.params['log_distance'],se=r.bse['log_distance'],ci_lo=r.conf_int().loc['log_distance',0],ci_hi=r.conf_int().loc['log_distance',1],hc3_se=hr.bse[i],adj_r2=r.rsquared_adj))
pr=pd.DataFrame(pr); pr.to_csv(f'{out}/table_distance_adjustment.csv',index=False,float_format='%.6g'); print(pr.round(4).to_string())
# Distance effect translations
distance_coef = m.params["log_distance"]
ols_interval = m.conf_int().loc["log_distance"]
hc3_interval = h.conf_int()[names.index("log_distance")]
distance_changes = [
    ("1% farther", 1.01),
    ("10% farther", 1.10),
    ("25% farther", 1.25),
    ("50% farther", 1.5),
    ("Doubling distance", 2.0),
    ("300 m -> 1,000 m", 1000 / 300),
    ("100 m -> 1,000 m", 10.0),
    ("500 m -> 2,000 m", 4.0),
]
effects = []
for label, ratio in distance_changes:
    # Order the endpoints on the signed percentage-change scale.
    ci_lo, ci_hi = sorted(100 * (ratio**coef - 1) for coef in ols_interval)
    hc3_lo, hc3_hi = sorted(100 * (ratio**coef - 1) for coef in hc3_interval)
    effects.append({
        "change": label,
        "ratio": ratio,
        "pct_change": 100 * (ratio**distance_coef - 1),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "hc3_lo": hc3_lo,
        "hc3_hi": hc3_hi,
    })
effects = pd.DataFrame(effects)
effects.to_csv(out / "table_distance_effects.csv", index=False, float_format="%.6g")
print(effects.round(2).to_string())
# Age: marginal effect & turning point (delta method)
V=m.cov_params(); Vh=pd.DataFrame(h.cov_params(),index=names,columns=names)
ba,bq=m.params['age_c'],m.params['I(age_c ** 2)']
tp=AGE_MEAN-ba/(2*bq)
for VV,lab in [(V,'OLS'),(Vh,'HC3')]:
    g=np.array([-1/(2*bq), ba/(2*bq**2)])
    S=VV.loc[['age_c','I(age_c ** 2)'],['age_c','I(age_c ** 2)']].values
    se=np.sqrt(g@S@g); print('turning point',lab,tp,se,tp-tc*se,tp+tc*se)
ag=[]
for a in [0,5,10,17.6266,25,30,35,40]:
    g=np.array([1,2*(a-AGE_MEAN)]); S=V.loc[['age_c','I(age_c ** 2)'],['age_c','I(age_c ** 2)']].values
    me=ba+2*bq*(a-AGE_MEAN); se=np.sqrt(g@S@g)
    ag.append(dict(age=a,marginal_log=me,se=se,pct_per_year=100*(np.exp(me)-1),ci_lo=100*(np.exp(me-tc*se)-1),ci_hi=100*(np.exp(me+tc*se)-1),t=me/se,p=2*st.t.sf(abs(me/se),dfr)))
ag=pd.DataFrame(ag); ag.to_csv(f'{out}/table_age_marginal_effects.csv',index=False,float_format='%.5g'); print(ag.round(4).to_string())
# cumulative age effect relative to new (age 0)
for a in [10,20,30,40]:
    d=ba*((a-AGE_MEAN)-(0-AGE_MEAN))+bq*((a-AGE_MEAN)**2-(0-AGE_MEAN)**2)
    g=np.array([(a-0),(a-AGE_MEAN)**2-(0-AGE_MEAN)**2]); S=V.loc[['age_c','I(age_c ** 2)'],['age_c','I(age_c ** 2)']].values; se=np.sqrt(g@S@g)
    print('age',a,'vs 0: pct',100*(np.exp(d)-1),100*(np.exp(d-tc*se)-1),100*(np.exp(d+tc*se)-1))
# Other covariates: percent effects
def pct(name,scale,lab):
    c=m.params[name]*scale; l,u_=m.conf_int().loc[name]*scale; hl_,hh_=np.array(h.conf_int()[names.index(name)])*scale
    print(f'{lab}: {100*(np.exp(c)-1):.3f}% CI [{100*(np.exp(l)-1):.3f}, {100*(np.exp(u_)-1):.3f}] HC3 [{100*(np.exp(hl_)-1):.3f}, {100*(np.exp(hh_)-1):.3f}]')
pct('date',1,'date +1 year'); pct('date',1/12,'date +1 month'); pct('date',0.5,'date +6 months')
pct('stores',1,'stores +1'); pct('stores',5,'stores +5')
pct('latitude',0.01,'lat +0.01'); pct('longitude',0.01,'lon +0.01')
print('lat 0.01 deg km',0.01*111.0,'lon 0.01 deg km',0.01*111.32*np.cos(np.radians(24.97)))
print(tr[['distance','age','date','stores','latitude','longitude','price']].describe().round(4).to_string())
# Smearing & predicted price curve vs distance at typical values
smear=np.mean(np.exp(m.resid)); print('smearing',smear)
base=dict(age_c=0,date=tr.date.median(),stores=tr.stores.median(),latitude=tr.latitude.mean(),longitude=tr.longitude.mean())
print('base',base)
grid=pd.DataFrame([dict(base,distance=d) for d in [100,300,500,1000,2000,4000]]); grid['log_distance']=np.log(grid.distance)
pp=m.get_prediction(grid).summary_frame(); 
grid['pred_price']=np.exp(pp['mean'])*smear; grid['lo']=np.exp(pp['mean_ci_lower'])*smear; grid['hi']=np.exp(pp['mean_ci_upper'])*smear
print(grid[['distance','pred_price','lo','hi']].round(2).to_string())
grid[['distance','pred_price','lo','hi']].to_csv(f'{out}/table_predicted_price_by_distance.csv',index=False,float_format='%.3f')
# Figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
dg=np.linspace(tr.distance.min(),tr.distance.max(),300)
G=pd.DataFrame([dict(base,distance=d) for d in dg]); G['log_distance']=np.log(G.distance)
sf=m.get_prediction(G).summary_frame()
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
ax[0].scatter(tr.distance,tr.price,s=10,alpha=.35,color='grey',label='Training transactions')
ax[0].plot(dg,np.exp(sf['mean'])*smear,color='#1f4e79',lw=2,label='M5 fit (other variables at typical values)')
ax[0].fill_between(dg,np.exp(sf.mean_ci_lower)*smear,np.exp(sf.mean_ci_upper)*smear,color='#1f4e79',alpha=.2,label='95% CI for mean')
ax[0].set_xlabel('Distance to nearest MRT station (m)'); ax[0].set_ylabel('Unit price (NT$10,000 / ping)'); ax[0].legend(fontsize=8); ax[0].set_title('(a) Adjusted distance–price curve')
cf=tab.drop('Intercept'); lab={'log_distance':'log(distance)','age_c':'age (centered)','I(age_c ** 2)':'age² (centered)','date':'date','stores':'stores','latitude':'latitude','longitude':'longitude'}
# standardized (beta per 1 SD of predictor) for comparability
sd={'log_distance':tr.log_distance.std(),'age_c':tr.age_c.std(),'I(age_c ** 2)':(tr.age_c**2).std(),'date':tr.date.std(),'stores':tr.stores.std(),'latitude':tr.latitude.std(),'longitude':tr.longitude.std()}
y=np.arange(len(cf))[::-1]
est=np.array([cf.coef[k]*sd[k] for k in cf.index]); lo_=np.array([cf.ci_lo[k]*sd[k] for k in cf.index]); hi_=np.array([cf.ci_hi[k]*sd[k] for k in cf.index])
ax[1].errorbar(est,y,xerr=[est-lo_,hi_-est],fmt='o',color='#1f4e79',capsize=3); ax[1].axvline(0,color='k',lw=.8,ls='--')
ax[1].set_yticks(y); ax[1].set_yticklabels([lab[k] for k in cf.index]); ax[1].set_xlabel('Change in log(price) per 1 SD of predictor (95% CI)'); ax[1].set_title('(b) Coefficient estimates, 1-SD scale')
plt.tight_layout(); plt.savefig(f'{out}/figure11_inference.png',dpi=200)
print('sd-scaled',dict(zip(cf.index,est.round(4))))

# ---- HC3-based effects used in the 3-page write-up (Section 4) ----
def hc3_effect(g, label):
    g = pd.Series(g).reindex(names).fillna(0.0)
    est = float(g @ m.params); se = float(np.sqrt(g @ Vh @ g))
    return dict(effect=label, pct=100*(np.exp(est)-1), hc3_lo=100*(np.exp(est-tc*se)-1), hc3_hi=100*(np.exp(est+tc*se)-1))
A2 = 'I(age_c ** 2)'
rows = [hc3_effect({'log_distance': np.log(1.1)}, 'distance +10%'),
        hc3_effect({'log_distance': np.log(2.0)}, 'distance doubled'),
        hc3_effect({'age_c': 1, A2: 1}, 'age: mean -> mean+1 year'),
        hc3_effect({'age_c': 20, A2: (20-AGE_MEAN)**2 - AGE_MEAN**2}, 'age 20 vs 0'),
        hc3_effect({'date': 1/12}, 'date +1 month'),
        hc3_effect({'date': 1.0}, 'date +12 months (model-implied)'),
        hc3_effect({'date': 11/12}, 'date +11 months (sample span)'),
        hc3_effect({'stores': 1}, 'stores +1'),
        hc3_effect({'latitude': 0.01}, 'latitude +0.01 deg'),
        hc3_effect({'longitude': 0.01}, 'longitude +0.01 deg')]
g = np.array([-1/(2*bq), ba/(2*bq**2)]); S = Vh.loc[['age_c', A2], ['age_c', A2]].values; se_tp = np.sqrt(g @ S @ g)
rows.append(dict(effect='age turning point (years), HC3 delta method', pct=tp, hc3_lo=tp-tc*se_tp, hc3_hi=tp+tc*se_tp))
pd.DataFrame(rows).to_csv(f'{out}/table_hc3_effects.csv', index=False, float_format='%.4f')
print(pd.DataFrame(rows).round(3).to_string())
