"""Reusable forecasting workbench: validated univariate CSV, local fitting and holdout."""
from __future__ import annotations
from io import BytesIO
from dataclasses import dataclass
import time
import numpy as np
import pandas as pd

class SeriesError(ValueError):
    pass

def read_user_csv(raw: bytes):
    if len(raw)>20*1024*1024: raise SeriesError("CSV limité à 20 Mo.")
    try:
        d=pd.read_csv(BytesIO(raw),sep=None,engine="python",encoding="utf-8-sig")
    except (ValueError,UnicodeError):
        raise SeriesError("CSV illisible. Utilise UTF-8 et un séparateur virgule ou point-virgule.") from None
    if len(d)<24 or len(d.columns)<2: raise SeriesError("Il faut au moins 24 observations et deux colonnes.")
    if len(d)>200_000: raise SeriesError("Maximum 200 000 observations par série.")
    return d

def prepare_series(df, date_col, value_col, dayfirst=False):
    if date_col==value_col: raise SeriesError("Sélectionne deux colonnes distinctes.")
    date=pd.to_datetime(df[date_col],errors="coerce",utc=True,dayfirst=dayfirst).dt.tz_localize(None)
    vals=pd.to_numeric(df[value_col],errors="coerce")
    if vals.isna().any() and df[value_col].dtype==object:
        vals=pd.to_numeric(df[value_col].astype(str).str.replace(",",".",regex=False),errors="coerce")
    if date.isna().any(): raise SeriesError(f"{int(date.isna().sum())} dates invalides. Utilise un format ISO ou coche JJ/MM/AAAA.")
    if not np.isfinite(vals.to_numpy(dtype=float)).all(): raise SeriesError("Valeurs manquantes/non numériques : nettoie la colonne cible.")
    d=pd.DataFrame({"timestamp":date,"target":vals.astype(float)}).sort_values("timestamp").reset_index(drop=True)
    if d.timestamp.duplicated().any(): raise SeriesError("Horodatages dupliqués : agrège ou corrige le fichier.")
    try: freq=pd.infer_freq(d.timestamp)
    except ValueError: freq=None
    if not freq:
        step=d.timestamp.diff().dropna()
        if len(step) and step.nunique()==1: freq=pd.tseries.frequencies.to_offset(step.iloc[0])
        else: raise SeriesError("Fréquence irrégulière ou dates manquantes. Rééchantillonne la série avant import.")
    return d,pd.tseries.frequencies.to_offset(freq)

def suggested_season(freq):
    try:
        ns=freq.nanos
        day=pd.Timedelta(days=1).value
        if ns<day and day%ns==0: return min(336,int(day//ns))
        if ns==day: return 7
        if ns==7*day: return 52
    except ValueError:
        if freq.name.startswith(("M","BM")): return 12
        if freq.name.startswith("W"): return 52
    return 1

def forecast_local(values,horizon,period,model):
    y=np.asarray(values,dtype=float)
    if len(y)<max(24,period) or horizon<1 or horizon>168 or not np.isfinite(y).all():
        raise SeriesError("Historique ou paramètres insuffisants.")
    if model=="Seasonal Naive":
        return np.resize(y[-period:],horizon)
    if model=="Holt (tendance)":
        # Additive exponential smoothing with damped trend. Fixed parameters; no hidden tuning.
        alpha,beta,phi=.35,.12,.94
        level=y[0]; trend=float(np.median(np.diff(y[:min(len(y),12)])))
        for val in y[1:]:
            new=alpha*val+(1-alpha)*(level+phi*trend)
            trend=beta*(new-level)+(1-beta)*phi*trend
            level=new
        return level+trend*np.cumsum(phi**np.arange(1,horizon+1))
    if model=="AR Ridge":
        lag=min(max(2,period),48,max(2,len(y)//4))
        # Fit using recent observations and recursive prediction, with standardization.
        y=y[-10000:]
        mu=float(y.mean()); sd=max(float(y.std()),1e-8)
        z=(y-mu)/sd
        windows=np.lib.stride_tricks.sliding_window_view(z,lag+1)
        x=windows[:,:-1]; target=windows[:,-1]
        x=np.column_stack([np.ones(len(x)),x])
        penalty=np.eye(x.shape[1])*.1; penalty[0,0]=0
        coef=np.linalg.solve(x.T@x+penalty,x.T@target)
        history=list(z); pred=[]
        for _ in range(horizon):
            val=float(np.dot(np.r_[1,history[-lag:]],coef))
            if not np.isfinite(val) or abs(val)>1e6: raise SeriesError("AR Ridge instable sur cette série.")
            history.append(val); pred.append(mu+sd*val)
        return np.array(pred)
    raise SeriesError("Méthode locale inconnue.")

def point_metrics(train,truth,pred,period):
    t=np.asarray(train,dtype=float); e=np.asarray(pred,dtype=float)-np.asarray(truth,dtype=float)
    mae=float(np.abs(e).mean())
    denom=float(np.abs(t[period:]-t[:-period]).mean()) if len(t)>period else np.nan
    return {"MAE":mae,"RMSE":float(np.sqrt(np.mean(e**2))),"MASE":mae/denom if np.isfinite(denom) and denom>1e-12 else np.nan}

def validate_prediction(point,horizon,lo=None,hi=None):
    point=np.asarray(point,dtype=float)
    if point.shape!=(horizon,) or not np.isfinite(point).all(): raise SeriesError("Sortie numérique invalide.")
    if lo is not None and hi is not None:
        lo,hi=np.asarray(lo,dtype=float),np.asarray(hi,dtype=float)
        if lo.shape!=point.shape or hi.shape!=point.shape or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo>point) or np.any(point>hi):
            raise SeriesError("Quantiles invalides.")
    return point,lo,hi

def run_method(series, freq, horizon, period, predict, evaluate=True):
    """Same last horizon held out across models. Future inference uses all observations."""
    values=series.target.to_numpy()
    metrics={}; backtest=None
    if evaluate:
        if len(values)-horizon<max(24,period+1): raise SeriesError("Historique trop court pour réserver un test de cet horizon.")
        train=values[:-horizon]; actual=values[-horizon:]
        start=time.perf_counter()
        pred,lo,hi=predict(train)
        pred,lo,hi=validate_prediction(pred,horizon,lo,hi)
        elapsed=time.perf_counter()-start
        metrics=point_metrics(train,actual,pred,period)
        metrics["test_time_s"]=elapsed
        backtest=pd.DataFrame({"timestamp":series.timestamp.iloc[-horizon:].to_numpy(),"actual":actual,"prediction":pred})
        if lo is not None:
            backtest["q10"]=lo; backtest["q90"]=hi
            metrics["coverage80"]=float(np.mean((actual>=lo)&(actual<=hi)))
    start=time.perf_counter()
    pred,lo,hi=predict(values)
    pred,lo,hi=validate_prediction(pred,horizon,lo,hi)
    metrics["forecast_time_s"]=time.perf_counter()-start
    future=pd.DataFrame({"timestamp":pd.date_range(series.timestamp.iloc[-1],periods=horizon+1,freq=freq)[1:],"forecast":pred})
    if lo is not None:
        future["q10"]=lo; future["q90"]=hi
    return future,backtest,metrics
