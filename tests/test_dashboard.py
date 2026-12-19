"""Test-only synthetic fixtures. They are NOT benchmark results and never shipped as data."""
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
import zipfile

import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark import (load_bundle, BundleError, parse_series, local_seasonal_naive,
                       pareto, MODELS, DATASETS, HORIZONS)


def fixture_zip(complete=True, bonus=False, pilot=False):
    summary=[]; cov=[]; preds=[]; wm=[]; learning=[]
    data={}
    selected=MODELS if complete else MODELS[:2]
    for ds in DATASETS:
        t=pd.date_range("2020-01-01",periods=1200,freq="h")
        vals=10+np.sin(np.arange(len(t))*2*np.pi/24)
        data[ds]=pd.DataFrame({"timestamp":t,"target":vals})
        for h in HORIZONS:
            for k,m in enumerate(MODELS):
                cov.append(dict(dataset=ds,model=m,horizon=h,expected=2,
                                point_valid=2 if m in selected else 0,prob_valid=2 if m in selected else 0,
                                point_coverage=1 if m in selected else 0,prob_coverage=1 if m in selected else 0))
                if m not in selected: continue
                summary.append(dict(dataset=ds,model=m,horizon=h,MASE=.7+.1*k,QCRPS=.1+.02*k,
                         nQCRPS=.2+.01*k,MAE=.2,RMSE=.3,latency_ms=2+2*k,n_windows=2,
                         n_models=len(selected),official_complete=complete,rank_MASE=k+1,
                         train_s=0,hardware="CPU" if k<2 else "T4",quantile_method="native",
                         input_tokens=10 if k==7 else np.nan,output_tokens=20 if k==7 else np.nan))
                for o in [960,1056]:
                    wm.append(dict(dataset=ds,model=m,horizon=h,origin=t[o],MASE=.7+.1*k,
                        MAE=.2,RMSE=.3,QCRPS=.1,latency_s=.01,hardware="T4",quantile_method="native"))
                    for j in range(h):
                        preds.append(dict(dataset=ds,model=m,horizon=h,origin=t[o],timestamp=t[o+j],
                            step=j+1,actual=vals[o+j],prediction=vals[o+j]+.05*k,
                            q10=vals[o+j]-.2,q90=vals[o+j]+.2))
            for fraction in [.1,.25,.5,1.0]:
                learning.append(dict(dataset=ds,horizon=h,fraction=fraction,MASE=1.1-.4*fraction,
                      best_tsfm_mase=.85,n_origins=2,n_tsfms=3 if complete else 0,complete=complete,
                      best_tsfm="Chronos-2",train_windows=50,train_s=1))
    bsummary=[]; bpred=[]; bwm=[]
    if bonus:
        for h in HORIZONS:
            for k,m in enumerate(["Chronos-2 sans HUFL","Chronos-2 avec HUFL"]):
                bsummary.append(dict(horizon=h,model=m,MASE=.8-.2*k,QCRPS=.3-.1*k,
                                     latency_ms=10+4*k,n_windows=2,n_expected=2))
                for o in [960,1056]:
                    for j in range(h):
                        y=data["ETTh1"].target.iloc[o+j]
                        bpred.append(dict(dataset="ETTh1",model=m,horizon=h,origin=t[o],timestamp=t[o+j],
                                    step=j+1,actual=y,prediction=y+.2*(1-k),q10=y-.3,q90=y+.3))
                    bwm.append(dict(dataset="ETTh1",model=m,horizon=h,origin=t[o],MASE=.8-.2*k,
                                QCRPS=.3-.1*k,MAE=.2,RMSE=.3))
    buf=BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        z.writestr("results/status.json",json.dumps({"mode":"pilot" if pilot else "full","benchmark_complete":complete,
                    "learning_curve_complete":complete,"config_id":"TEST_FIXTURE_NOT_REAL"}))
        z.writestr("results/config.json",json.dumps({"mode":"pilot" if pilot else "full","context":288,"llm_protocol":"Constrained generation, 100 numeric levels",
          "splits":{d:{"train_end":720,"val_end":840,"cal_end":960,"n":1200} for d in DATASETS}}))
        for n,arr in [("benchmark_summary",summary),("coverage",cov),("predictions",preds),
                      ("window_metrics",wm),("learning_curve",learning)]:
            z.writestr("results/"+n+".csv",pd.DataFrame(arr).to_csv(index=False))
        if bonus:
            for n,arr in [("bonus_covariate_summary",bsummary),("bonus_covariate_predictions",bpred),("bonus_covariate_window_metrics",bwm)]:
                z.writestr("results/"+n+".csv",pd.DataFrame(arr).to_csv(index=False))
            z.writestr("results/bonus_covariate_errors.csv","horizon,origin,error\n")
        for ds,df in data.items(): z.writestr("data/"+ds+".csv",df.to_csv(index=False))
        z.writestr("results/errors.csv","model,dataset,horizon,phase,origin,error\n")
    return buf.getvalue()

class TestLoader(unittest.TestCase):
    def test_complete_bundle(self):
        b=load_bundle(fixture_zip(),"test_fixture.zip")
        self.assertTrue(b.complete)
        self.assertEqual(len(b.table("benchmark_summary")),32)
        self.assertEqual(len(b.datasets),2)
        self.assertEqual(b.state,"Benchmark complet")
    def test_incomplete_bundle(self):
        b=load_bundle(fixture_zip(False),"test_partial.zip")
        self.assertFalse(b.complete)
        self.assertEqual(b.state,"Résultats partiels")
        self.assertEqual(len(b.table("benchmark_summary")),8)
    def test_bonus_and_pilot(self):
        b=load_bundle(fixture_zip(True,bonus=True,pilot=True),"test_only.zip")
        self.assertFalse(b.complete)
        self.assertEqual(b.state,"Exécution pilote")
        self.assertEqual(len(b.table("bonus_covariate_summary")),4)
        self.assertEqual(len(b.table("bonus_covariate_window_metrics")),8)
        self.assertEqual(len(b.table("bonus_covariate_predictions")),480)
        self.assertEqual(len(b.table("benchmark_summary")),32)
    def test_invalid_zip(self):
        with self.assertRaises(BundleError): load_bundle(b"not a zip","bad.zip")
        buf=BytesIO()
        with zipfile.ZipFile(buf,"w") as z: z.writestr("../escape","bad")
        with self.assertRaises(BundleError): load_bundle(buf.getvalue(),"bad.zip")
    def test_series_and_forecast(self):
        i=pd.date_range("2020",periods=48,freq="h")
        series=pd.DataFrame({"timestamp":i,"target":np.arange(48)})
        series=parse_series(series.to_csv(index=False).encode(),custom=True)
        result=local_seasonal_naive(series,48,48)
        self.assertEqual(result.timestamp.iloc[0],i[-1]+pd.Timedelta(hours=1))
        self.assertTrue(np.array_equal(result.prediction.values,np.tile(np.arange(24,48),2)))
    def test_pareto(self):
        t=pd.DataFrame({"model":["A","B","C"],"MASE":[.8,.9,.7],"latency_ms":[1,3,4]})
        self.assertEqual(set(pareto(t).query("pareto").model),{"A","C"})

if __name__=="__main__": unittest.main()
