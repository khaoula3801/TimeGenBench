from __future__ import annotations

import zipfile
import os
import hashlib
import json
import html
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from workspace import SeriesError, read_user_csv, prepare_series, suggested_season, forecast_local, run_method
from copilot import CopilotError, DEFAULT_MODEL, DEFAULT_MODELS, provider_models, snapshot, analysis_messages, forecast_messages, parse_forecast

from server_ai import server_config, provider_complete
from pro_dashboard import render_dashboard

from benchmark import (Bundle, BundleError, load_bundle, parse_series, subset, pareto,
                       local_seasonal_naive, csv_bytes, MODELS, FAMILIES, COLORS,
                       FAMILY_COLORS, DATASETS, DATASET_NAMES, HORIZONS, DESCRIPTIONS)

st.set_page_config(page_title="TimeGenBench Pro V3 | Forecast Studio", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

# First-party CSS; no external assets, scripts or trackers.
BASE=Path(__file__).resolve().parent
st.markdown("<style>"+(BASE/"styles.css").read_text(encoding="utf-8")+"</style>",unsafe_allow_html=True)

PAGES=["Accueil","Données","Prévisions","Benchmark","Zero-shot vs entraîné","LLM Lab","Covariate Lab","AI Forecast Copilot","Audit & exports"]
PAGE_LABELS={"Accueil":"◈  Accueil","Données":"▥  Données","Prévisions":"↗  Prévisions","Benchmark":"▤  Benchmark",
             "Zero-shot vs entraîné":"⇄  Zero-shot vs entraîné","LLM Lab":"✦  LLM Lab","Covariate Lab":"⊕  Covariate Lab","AI Forecast Copilot":"✦  AI Forecast Copilot","Audit & exports":"↓  Audit & exports"}
ETT_URL="https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"

@st.cache_data(show_spinner=False)
def cached_bundle(raw:bytes,name:str):
    return load_bundle(raw,name)

@st.cache_data(show_spinner=False,ttl=3600)
def fetch_ett():
    # Fixed public source, no user-supplied URL and limited response size.
    req=urllib.request.Request(ETT_URL,headers={"User-Agent":"TimeGenBench/1.0"})
    with urllib.request.urlopen(req,timeout=30) as response:
        raw=response.read(10*1024*1024+1)
    if len(raw)>10*1024*1024: raise ValueError("Fichier trop volumineux")
    return parse_series(raw,custom=True)

def get_deployed():
    files=sorted((BASE/"experiments").glob("TimeGenBench_results_*.zip"))
    if len(files)>1:
        choice=st.sidebar.selectbox("Archive embarquée",[p.name for p in files],key="deployed")
        return next(p for p in files if p.name==choice)
    return files[0] if files else None

def metric_text(x,digits=3,suffix=""):
    try:
        return ("—" if not np.isfinite(float(x)) else f"{float(x):,.{digits}f}{suffix}".replace(","," "))
    except (TypeError,ValueError): return "—"

def esc(value):
    return html.escape(str(value),quote=True)

def animated_bars(frame, metric, *, max_value=None, suffix="", digits=3, colors=None, label_col="model"):
    """Accessible bars with animated, data-derived widths and explicit values."""
    if frame.empty or metric not in frame: return
    d=frame[[label_col,metric]].dropna().copy()
    d=d[np.isfinite(d[metric]) & (d[metric]>=0)]
    if d.empty: return
    d=d.sort_values(metric)
    scale=max(float(max_value or d[metric].max()),1e-12)
    colors=colors or COLORS
    rows=[]
    for i,(_,r) in enumerate(d.iterrows()):
        label=str(r[label_col]); val=float(r[metric])
        width=min(100,max(0,val/scale*100))
        color=colors.get(label,"#8b7bd7")
        rows.append(f'<div class="tg-rank-row"><span class="tg-rank-label">{esc(label)}</span><div class="tg-track" role="img" aria-label="{esc(label)} : {esc(metric_text(val,digits,suffix))}"><div class="tg-fill" style="width:{width:.4f}%;background:linear-gradient(95deg,{color},{color}bb);animation-delay:{min(i,10)*.065:.3f}s"></div></div><span class="tg-rank-val">{esc(metric_text(val,digits,suffix))}</span></div>')
    st.markdown('<div class="tg-rank-wrap">'+"".join(rows)+'</div>',unsafe_allow_html=True)

def header(title,desc):
    st.markdown(f'<div class="tg-page-header"><h1>{esc(title)}</h1><p>{esc(desc)}</p></div>',unsafe_allow_html=True)

def empty(message):
    st.info(message,icon="ℹ️")

def download(df,filename, label="Télécharger le CSV",key=None):
    if not df.empty: st.download_button(label,csv_bytes(df),file_name=filename,mime="text/csv",key=key)

def figstyle(fig,height=420,x=None,y=None,legend=True):
    fig.update_layout(template="plotly_white",height=height,
        margin=dict(l=12,r=15,t=34,b=14),font=dict(family="Inter, Segoe UI, Arial",size=13,color="#26364b"),
        paper_bgcolor="#ffffff",plot_bgcolor="#ffffff",colorway=list(COLORS.values()),
        transition=dict(duration=430,easing="cubic-in-out"),
        showlegend=legend,legend=dict(orientation="h",yanchor="bottom",y=1.01,xanchor="left",x=0),
        hoverlabel=dict(bgcolor="#fff",font_size=12))
    fig.update_xaxes(showgrid=True,gridcolor="#e9edf0",title=x,zeroline=False,automargin=True)
    fig.update_yaxes(showgrid=True,gridcolor="#e9edf0",title=y,zeroline=False,automargin=True)
    fig.update_traces(cliponaxis=False,selector=dict(type="bar"))
    return fig

def add_playback(fig,indices):
    """Reveal real test and predicted points progressively; no simulated data."""
    if not indices: return
    rows=[(list(fig.data[i].x),list(fig.data[i].y)) for i in indices]
    n=min(len(x) for x,_ in rows)
    if n<3: return
    ends=list(range(2,n+1, max(1,n//40)))
    if ends[-1]!=n: ends.append(n)
    fig.frames=[go.Frame(name=str(k),traces=indices,
              data=[go.Scatter(x=x[:k],y=y[:k]) for x,y in rows]) for k in ends]
    # Keep full trajectory visible until Play is pressed; frame 2 resets to first steps.
    fig.update_layout(updatemenus=[dict(type="buttons",direction="right",x=0,y=1.19,
        xanchor="left",yanchor="top",showactive=False,bgcolor="#f3efff",bordercolor="#e4dbfd",
        buttons=[
            dict(label="▶ Lire",method="animate",args=[None,{"frame":{"duration":80,"redraw":False},"transition":{"duration":55},"fromcurrent":False,"mode":"immediate"}]),
            dict(label="Ⅱ Pause",method="animate",args=[[None],{"frame":{"duration":0,"redraw":False},"transition":{"duration":0},"mode":"immediate"}]),
            dict(label="↺ Tout afficher",method="animate",args=[[str(n)],{"frame":{"duration":0,"redraw":False},"transition":{"duration":150},"mode":"immediate"}]),
        ])])

def chart(fig,height=420,x=None,y=None,legend=True,key=None):
    styled=figstyle(fig,height,x,y,legend)
    if fig.frames: styled.update_layout(margin=dict(l=12,r=15,t=80,b=14))
    st.plotly_chart(styled,width="stretch",
                    config={"displaylogo":False,"responsive":True},key=key)

def get_sources(b):
    result=dict(b.datasets)
    if "public_ett" in st.session_state and "ETTh1" not in result:
        result["ETTh1 (source publique)"]=st.session_state.public_ett
    if "custom_series" in st.session_state:
        result["CSV personnel"]=st.session_state.custom_series
    return result

def dataset_label(d): return DATASET_NAMES.get(d,d)
def family_label(m): return FAMILIES.get(m,"Autre")
def filter_pair(data,key,allow_default=True):
    ds=[d for d in DATASETS if "dataset" in data and d in set(data.dataset)]
    ds+=sorted(set(data.dataset)-set(ds)) if "dataset" in data else []
    if not ds: ds=DATASETS if allow_default else []
    if not ds: return None,None
    c1,c2=st.columns([3,2])
    name=c1.selectbox("Jeu de données",ds,format_func=dataset_label,key=key+"_data")
    hs=sorted(subset(data,name).horizon.dropna().astype(int).unique().tolist()) if "horizon" in data else []
    if not hs: hs=HORIZONS
    h=c2.selectbox("Horizon",hs,format_func=lambda v:f"{v} heures",key=key+"_h")
    return name,h

def show_state(b,scope=None):
    if not b.imported:
        empty("Importe l’archive TimeGenBench_results_….zip générée à la fin du notebook Colab dans le menu latéral.")
    elif b.status.get("mode",b.config.get("mode"))=="pilot":
        st.warning("Résultats pilotes : uniquement pour vérifier le pipeline, pas pour conclure scientifiquement.")
    elif not b.complete:
        st.warning("Benchmark incomplet ou non confirmé. Les valeurs affichées sont les résultats disponibles, pas un classement final des huit modèles.")
    elif scope is not None and "official_complete" in scope and not scope.official_complete.all():
        st.warning("Cette sélection contient une comparaison partielle.")

# Explicit page navigation: no nested selectbox or radio controls.
# Keep the same two state fields so existing page callbacks remain compatible.
NAV_SECTIONS = [
    ("Espace de travail", [
        ("Prévoir une série", "Studio de prévision", "space_dashboard", "studio"),
        ("AI Forecast Copilot", "AI Copilot", "auto_awesome", "copilot"),
    ]),
    ("Laboratoire", [
        ("Accueil", "Vue d’ensemble", "grid_view", "home"),
        ("Données", "Jeux de données", "database", "data"),
        ("Prévisions", "Prévisions", "show_chart", "forecast"),
        ("Benchmark", "Benchmark", "leaderboard", "benchmark"),
        ("Zero-shot vs entraîné", "Zero-shot / entraîné", "compare_arrows", "learning"),
        ("LLM Lab", "LLM Lab", "psychology", "llm"),
        ("Covariate Lab", "Covariables", "tune", "covariates"),
        ("Audit & exports", "Audit & exports", "folder_open", "audit"),
    ]),
]

def navigate(page):
    if page in ("AI Forecast Copilot", "Prévoir une série"):
        st.session_state["tg_area"]=page
    else:
        st.session_state["tg_area"]="Étude comparative"
        st.session_state["tg_page"]=page

if "tg_area" not in st.session_state:
    st.session_state.tg_area="Prévoir une série"
area=st.session_state.tg_area
page=st.session_state.get("tg_page","Accueil") if area=="Étude comparative" else area
if page not in ["Prévoir une série"]+PAGES: page="Accueil"

with st.sidebar:
    st.markdown("""<div class="tg3-brand"><div class="tg3-brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></div><div><b>TimeGen<span>Bench</span></b><small>Forecast Studio · V3</small></div></div>""",unsafe_allow_html=True)
    with st.container(key="tg3_nav"):
        for group,items in NAV_SECTIONS:
            st.caption(group.upper())
            for dest,label,icon,slug in items:
                st.button(label,icon=f":material/{icon}:",type="primary" if page==dest else "secondary",
                    width="stretch",key="tg3_nav_"+slug,on_click=navigate,args=(dest,))

    st.markdown('<div class="tg3-sidebar-sep"></div>',unsafe_allow_html=True)
    with st.expander("Archive Colab",icon=":material/folder_zip:",expanded=False):
        upload=st.file_uploader("Importer le ZIP des résultats",type=["zip"],accept_multiple_files=False,
            help="Le ZIP exporté à la fin du notebook, sans le décompresser.",key="tg3_archive")
    deployed=get_deployed() if upload is None else None
    b=Bundle()
    archive_bytes=None
    try:
        if upload is not None:
            archive_bytes=upload.getvalue()
            b=load_bundle(archive_bytes,upload.name)
        elif deployed is not None:
            archive_bytes=deployed.read_bytes()
            b=cached_bundle(archive_bytes,deployed.name)
    except (BundleError,OSError,ValueError,zipfile.BadZipFile) as exc:
        st.error(f"Import impossible : {exc}")
    archived_state="complete" if b.complete else ("partial" if b.imported else "empty")
    archive_sub="Archive chargée" if b.imported else "Aucun ZIP chargé"
    st.markdown(f'<div class="tg3-side-status {archived_state}"><span class="tg3-status-dot"></span><div><b>{esc(b.state)}</b><small>{esc(archive_sub)}</small></div></div>',unsafe_allow_html=True)
    if b.imported:
        with st.expander("Informations sur l’archive",expanded=False):
            st.caption(b.name)
            st.caption(f"Configuration : {b.status.get('config_id','non renseignée')}")
            for note in b.notices: st.caption(note)
    motion=st.toggle("Animations",value=True,key="motion")
    if not motion:
        st.markdown("<style>*,*::before,*::after{animation:none!important;transition:none!important}</style>",unsafe_allow_html=True)

# --------------- Laboratory overview ---------------
def lab_kpi(label, value, detail, color):
    return f'<article class="tg3-lab-kpi" style="--accent:{color}"><span>{esc(label)}</span><strong>{esc(value)}</strong><small>{esc(detail)}</small><i></i></article>'

def home():
    with st.container(key="tg3_home"):
        context=b.config.get("context",288)
        summary=b.table("benchmark_summary")
        coverage=b.table("coverage")
        if {"model","MASE"}<=set(summary):
            valid=summary[np.isfinite(pd.to_numeric(summary.MASE,errors="coerce"))]
            n_models=int(valid.model.nunique())
        else:
            valid=pd.DataFrame()
            n_models=0
        conditions=valid[["dataset","horizon"]].drop_duplicates().shape[0] if {"dataset","horizon"}<=set(valid) else 0
        windows=int(coverage.point_valid.sum()) if "point_valid" in coverage else None
        expected=int(coverage.expected.sum()) if "expected" in coverage else None
        ratio=min(100,max(0,100*windows/expected)) if expected and windows is not None else None
        state_class="complete" if b.complete else ("partial" if b.imported else "empty")
        if b.imported:
            run_line="Archive chargée · "+str(n_models)+" modèle(s) avec MASE"
            status_detail=b.name
        else:
            run_line="Importez le ZIP du notebook"
            status_detail="Aucun résultat scientifique chargé"
        st.markdown(f"""
        <div class="tg3-lab-banner">
          <div class="tg3-lab-title"><div class="tg3-title-line"><span class="tg3-title-mark"></span> TimeGenBench / Laboratoire</div>
            <h1>Laboratoire de modèles<span>.</span></h1>
            <p>Comparez les prévisions sur ETTh1 et Casablanca, à deux horizons. Explorez les erreurs, les coûts et la couverture du benchmark.</p>
          </div>
          <div class="tg3-run-card {state_class}">
            <div class="tg3-run-top"><span>État de l’expérience</span><i class="tg3-status-dot"></i></div>
            <strong>{esc(b.state)}</strong><p>{esc(run_line)}</p><small title="{esc(status_detail)}">{esc(status_detail)}</small>
          </div>
        </div>""",unsafe_allow_html=True)
        a,b1,c=st.columns([1.2,1,1])
        a.button("Comparer les modèles",icon=":material/leaderboard:",type="primary",width="stretch",on_click=navigate,args=("Benchmark",),key="go_benchmark")
        b1.button("Explorer les données",icon=":material/database:",width="stretch",on_click=navigate,args=("Données",),key="go_data")
        c.button("Ouvrir le Copilot",icon=":material/auto_awesome:",width="stretch",on_click=navigate,args=("AI Forecast Copilot",),key="go_copilot")
        st.markdown('<div class="tg3-kpi-grid">'+
            lab_kpi("Modèles prévus",str(len(MODELS)),"4 familles","#6B52FF")+
            lab_kpi("Jeux de données",str(len(DATASETS)),"ETTh1 · Casablanca","#00BCD6")+
            lab_kpi("Horizons","24 / 96","Heures de prévision","#F04B9F")+
            lab_kpi("Contexte",str(context),"Observations horaires","#00B995")+
            '</div>',unsafe_allow_html=True)
        # Nominal protocol, based on the notebook. Actual exported cut indices stay in Données/Audit.
        st.markdown("""
        <section class="tg3-protocol">
          <div class="tg3-section-top"><div><h2>Découpage temporel</h2><p>Protocole nominal du notebook · sans mélange des observations</p></div></div>
          <div class="tg3-timeline" role="img" aria-label="Entraînement 60 %, validation 10 %, calibration 10 %, test 20 %">
            <div style="--width:60;--c:#6651F5;--delay:0s"><b>60%</b></div><div style="--width:10;--c:#00AFCB;--delay:.10s"><b>10%</b></div><div style="--width:10;--c:#B44BEE;--delay:.20s"><b>10%</b></div><div style="--width:20;--c:#00AF87;--delay:.30s"><b>20%</b></div>
          </div>
          <div class="tg3-timeline-legend"><div><i style="--c:#6651F5"></i><span>Entraînement</span><b>60%</b></div><div><i style="--c:#00AFCB"></i><span>Validation</span><b>10%</b></div><div><i style="--c:#B44BEE"></i><span>Calibration</span><b>10%</b></div><div><i style="--c:#00AF87"></i><span>Test</span><b>20%</b></div></div>
        </section>""",unsafe_allow_html=True)
        if b.imported:
            coverage_value=f"{windows:,}".replace(","," ") if windows is not None else "—"
            progress_detail=f"{ratio:.1f}% des fenêtres attendues" if ratio is not None else "Couverture non renseignée"
            progress_html=f'<div class="tg3-coverage-track"><i style="width:{ratio:.3f}%"></i></div>' if ratio is not None else ""
            st.markdown(f'<section class="tg3-result-card"><div class="tg3-section-top"><div><h2>Résultats importés</h2><p>Couverture des expériences disponibles dans le ZIP</p></div></div><div class="tg3-results-grid"><div><span>Modèles avec MASE</span><strong>{n_models} / {len(MODELS)}</strong></div><div><span>Fenêtres ponctuelles valides</span><strong>{esc(coverage_value)}</strong></div><div><span>Conditions avec scores</span><strong>{conditions}</strong></div></div>{progress_html}<small>{esc(progress_detail)}</small></section>',unsafe_allow_html=True)
            show_state(b)

        left,right=st.columns([1.1,1],gap="medium")
        with left:
            groups=[]
            for idx,(family,color) in enumerate(FAMILY_COLORS.items()):
                models=[m for m in MODELS if FAMILIES[m]==family]
                count=len(models)
                chips="".join(f'<span>{esc(m)}</span>' for m in models)
                groups.append(f'<div class="tg3-family" style="--c:{color}"><div class="tg3-family-head"><span><i></i>{esc(family)}</span><b>{count}</b></div><div class="tg3-family-chips">{chips}</div><div class="tg3-family-track"><i style="width:{count/len(MODELS)*100:.3f}%;animation-delay:{idx*.1}s"></i></div></div>')
            st.markdown('<section class="tg3-lab-panel"><div class="tg3-section-top"><div><h2>Familles de modèles</h2><p>Architectures et méthodes du protocole</p></div></div>'+"".join(groups)+"</section>",unsafe_allow_html=True)
            with st.expander("Comprendre chaque modèle"):
                for m in MODELS:
                    st.markdown(f"**{m} — {DESCRIPTIONS[m][0]}**")
                    st.caption(DESCRIPTIONS[m][1])
        with right:
            cards=[]
            for ds,title,category,detail,color in [
                ("ETTh1","ETTh1","Énergie","Température d’huile d’un transformateur électrique.","#6B52FF"),
                ("Casablanca_2026","Casablanca 2026","Météo","Température de l’air à 2 m.","#00AFCB")]:
                series=b.datasets.get(ds)
                if series is not None and not series.empty and "timestamp" in series:
                    stats=f'{len(series):,}'.replace(","," ")+" observations · "+str(series.timestamp.min().date())+" — "+str(series.timestamp.max().date())
                else:
                    stats="Série non chargée dans l’archive"
                cards.append(f'<div class="tg3-dataset-card" style="--c:{color}"><div class="tg3-dataset-head"><h3>{esc(title)}</h3><span>{esc(category)}</span></div><p>{esc(detail)}</p><small>{esc(stats)}</small></div>')
            st.markdown('<section class="tg3-lab-panel"><div class="tg3-section-top"><div><h2>Données expérimentales</h2><p>Jeu classique et jeu récent</p></div></div>'+"".join(cards)+"</section>",unsafe_allow_html=True)
            st.button("Consulter les séries",icon=":material/show_chart:",width="stretch",on_click=navigate,args=("Données",),key="tg3_home_series")
            st.markdown('<section class="tg3-lab-panel tg3-bonus"><div class="tg3-section-top"><div><h2>Bonus · Chronos-2</h2><p>Mesurer l’apport de la covariable HUFL.</p></div></div><div class="tg3-bonus-comparison"><div><b>Sans HUFL</b><span>Température historique</span></div><span>vs</span><div><b>Avec HUFL</b><span>Température + charge passée</span></div></div><small>Comparaison appariée, hors classement principal.</small></section>',unsafe_allow_html=True)
            st.button("Analyser les covariables",icon=":material/tune:",width="stretch",on_click=navigate,args=("Covariate Lab",),key="tg3_home_bonus")

def data_page():
    header("Explorer les données","Inspecter les séries horaires, leur saisonnalité et le découpage temporel.")
    with st.expander("Ajouter une série pour la démonstration locale",expanded=not bool(get_sources(b))):
        p,q=st.columns(2)
        if p.button("Charger ETTh1 public",width="stretch"):
            try:
                with st.spinner("Téléchargement de la série publique…"):
                    st.session_state.public_ett=fetch_ett()
                st.success("Série publique disponible pour la démo locale.")
            except Exception as e: st.error(f"Téléchargement impossible : {e}. Tu peux importer un CSV.")
        csv=q.file_uploader("CSV horaire (timestamp, target)",type=["csv"],key="custom_data_"+str(st.session_state.get("custom_upload_version",0)))
        if csv is not None:
            try:
                st.session_state.custom_series=parse_series(csv.getvalue(),custom=True)
                st.caption("CSV personnel validé.")
            except Exception as e: st.error(str(e))
        if "custom_series" in st.session_state and st.button("Retirer le CSV personnel"):
            del st.session_state.custom_series
            st.session_state.custom_upload_version=st.session_state.get("custom_upload_version",0)+1
            st.rerun()
        st.caption("Sources locales uniquement pour l'exploration et la prévision Seasonal Naive, indépendantes du classement Colab.")
    sources=get_sources(b)
    if not sources:
        empty("Importe le ZIP Colab, charge ETTh1 depuis sa source publique ou ajoute ton CSV horaire.")
        return
    name=st.selectbox("Série",list(sources),format_func=dataset_label,key="explore_ds")
    d=sources[name].copy(); d["timestamp"]=pd.to_datetime(d.timestamp)
    cut=b.config.get("splits",{}).get(name,{}) if isinstance(b.config.get("splits",{}),dict) else {}
    genuine_train=int(cut.get("train_end",len(d))) if isinstance(cut,dict) else len(d)
    genuine_train=max(1,min(genuine_train,len(d)))
    train=d.iloc[:genuine_train]
    c=st.columns(4)
    c[0].metric("Observations",f"{len(d):,}".replace(","," "))
    c[1].metric("Début",d.timestamp.iloc[0].strftime("%d/%m/%Y"))
    c[2].metric("Fin",d.timestamp.iloc[-1].strftime("%d/%m/%Y"))
    c[3].metric("Moyenne",metric_text(train.target.mean(),2)+" °C" if name in DATASETS or "ETTh1" in name else metric_text(train.target.mean(),2))
    n=st.slider("Nombre d'observations à visualiser",min_value=min(168,len(d)),max_value=len(d),
                value=min(2000,len(d)),step=max(1,min(24,len(d)-1)),key="series_view") if len(d)>168 else len(d)
    start=st.slider("Position de la fenêtre",min_value=0,max_value=len(d)-n,value=0,step=1,key="series_pos") if len(d)>n else 0
    view=d.iloc[start:start+n]
    fig=go.Figure(go.Scatter(x=view.timestamp,y=view.target,name="Observé",mode="lines",
                             line=dict(color="#2458a9",width=2),fill="tozeroy",fillcolor="rgba(36,88,169,.08)"))
    if isinstance(cut,dict) and cut:
        for key,label,color in [("train_end","Fin train","#6754c9"),("val_end","Fin validation","#0284c7"),("cal_end","Début test","#ea580c")]:
            i=cut.get(key)
            if isinstance(i,int) and 0<i<len(d):
                t=d.timestamp.iloc[i]
                if view.timestamp.min()<=t<=view.timestamp.max():
                    fig.add_vline(x=t.timestamp()*1000,line_dash="dot",line_color=color)
                    fig.add_annotation(x=t,y=1,yref="paper",text=label,showarrow=False,yshift=10,font=dict(color=color,size=11))
    chart(fig,430,y="Température (°C)" if name in DATASETS or "ETTh1" in name else "Valeur",legend=False,key="data_series")
    st.caption("Découpage indiqué uniquement lorsqu'il provient de la configuration importée.")
    tabs=st.tabs(["Profil horaire","Autocorrélation","Table","Provenance"])
    with tabs[0]:
        hp=train.assign(heure=train.timestamp.dt.hour).groupby("heure").target.mean().reset_index()
        f=px.line(hp,x="heure",y="target",markers=True,color_discrete_sequence=["#6754c9"])
        chart(f,280,x="Heure",y="Moyenne",legend=False,key="hour_profile")
    with tabs[1]:
        lags=list(range(1,min(169,len(train))))
        acf=pd.DataFrame({"lag":lags,"autocorr":[train.target.autocorr(k) for k in lags]})
        f=px.bar(acf,x="lag",y="autocorr",color_discrete_sequence=["#8b9bd4"])
        f.add_vline(x=24,line_dash="dot",line_color="#ea580c")
        chart(f,290,x="Retard (heures)",y="Autocorrélation",legend=False,key="acf")
    with tabs[2]:
        st.dataframe(view,width="stretch",hide_index=True)
        download(d,"timegenbench_serie.csv",key="data_download")
    with tabs[3]:
        if name in b.provenance: st.json(b.provenance[name])
        else: st.caption("Série locale ou publique, hors archive expérimentale.")
    st.caption("Les statistiques descriptives sont calculées sur le train si le découpage est fourni ; sinon sur la série locale complète.")

def forecast_page():
    header("Forecasting Lab","Examiner les prévisions test réellement générées et lancer une baseline locale.")
    tabs=st.tabs(["Prévisions Colab","Démo Seasonal Naive"])
    with tabs[0]:
        p=b.table("predictions")
        if p.empty:
            empty("Aucune prévision Colab disponible. Après import, sélectionne un horizon, une origine et les modèles à comparer.")
        else:
            show_state(b)
            name,h=filter_pair(p,"forecast")
            q=subset(p,name,h).dropna(subset=["origin","timestamp","actual","prediction"])
            if q.empty: empty("Aucune fenêtre valide dans cette sélection.")
            else:
                origin=st.selectbox("Origine de prévision",sorted(q.origin.unique()),
                       format_func=lambda v:pd.Timestamp(v).strftime("%d/%m/%Y • %H:%M"),key="forecast_origin")
                q=q[q.origin==origin].sort_values(["model","step"])
                avail=[m for m in MODELS if m in q.model.unique()]
                chosen=st.multiselect("Modèles",avail,default=avail[:min(4,len(avail))],key="forecast_model")
                if not chosen: empty("Sélectionne au moins un modèle.")
                else:
                    q=q[q.model.isin(chosen)]
                    a=q.drop_duplicates("timestamp").sort_values("timestamp")
                    s=b.datasets.get(name)
                    hist=pd.DataFrame()
                    if s is not None:
                        hist=s[s.timestamp<pd.Timestamp(origin)].tail(int(b.config.get("context",288)))
                    lookback=st.slider("Historique affiché (heures)",24,max(24,len(hist)),
                          min(96,len(hist)),step=24,key="forecast_lookback") if len(hist)>=48 else len(hist)
                    interval=st.selectbox("Intervalle q10–q90 (80 %)",["Aucun"]+[m for m in chosen
                            if {"q10","q90"}<=set(q) and q[q.model==m][["q10","q90"]].notna().all().all()],key="interval_model")
                    f=go.Figure()
                    if not hist.empty:
                        hh=hist.tail(lookback)
                        f.add_scatter(x=hh.timestamp,y=hh.target,name="Contexte observé",line=dict(color="#9ca3af",width=1.5))
                    if interval!="Aucun":
                        band=q[q.model==interval].sort_values("timestamp")
                        if (band.q10<=band.q90).all():
                            f.add_scatter(x=band.timestamp,y=band.q90,line=dict(width=0),mode="lines",name="q90",showlegend=False,hoverinfo="skip")
                            f.add_scatter(x=band.timestamp,y=band.q10,line=dict(width=0),fill="tonexty",
                              fillcolor="rgba(103,84,201,0.14)",mode="lines",name=f"{interval} · intervalle 80 %")
                    dynamic=[len(f.data)]
                    f.add_scatter(x=a.timestamp,y=a.actual,name="Réel (test)",line=dict(color="#27364c",width=2.8))
                    for m in chosen:
                        z=q[q.model==m].sort_values("timestamp")
                        dynamic.append(len(f.data))
                        f.add_scatter(x=z.timestamp,y=z.prediction,name=m,line=dict(color=COLORS[m],width=1.8))
                    f.add_vline(x=pd.Timestamp(origin).timestamp()*1000,line_dash="dash",line_color="#65758b")
                    if motion and st.toggle("Activer la lecture progressive",key="forecast_playback"):
                        add_playback(f,dynamic)
                    chart(f,465,y="Température (°C)",key="forecast_overlay")
                    st.caption("Ligne verticale : première valeur à prévoir. Les valeurs réelles après cette origine servent uniquement à l’évaluation.")
                    wm=subset(b.table("window_metrics"),name,h,chosen)
                    if "origin" in wm: wm=wm[wm.origin==origin]
                    cols=[c for c in ["model","MASE","MAE","RMSE","QCRPS","latency_s","hardware","quantile_method"] if c in wm]
                    if not wm.empty:
                        st.subheader("Scores de cette fenêtre")
                        st.dataframe(wm[cols].round(4),hide_index=True,width="stretch")
                    download(q,"timegenbench_previsions_selection.csv",key="forecast_csv")
    with tabs[1]:
        st.markdown("**Prévision directe sans GPU**")
        st.caption("La baseline reproduit le dernier cycle de 24 h après la dernière observation. Il ne s’agit pas d’un score de benchmark : les valeurs futures ne sont pas connues.")
        sources=get_sources(b)
        if not sources:
            empty("Dans l’onglet Données, charge ETTh1 ou un CSV horaire. Tu peux aussi importer le ZIP Colab.")
        else:
            c1,c2=st.columns(2)
            name=c1.selectbox("Série locale",list(sources),format_func=dataset_label,key="local_series")
            h=c2.selectbox("Horizon de prévision",HORIZONS,format_func=lambda v:f"{v} heures",key="local_h")
            d=sources[name]
            if len(d)<24: empty("Au moins 24 observations nécessaires.")
            else:
                context=st.slider("Contexte disponible (heures)",24,min(288,len(d)),min(288,len(d)),step=1,key="local_context") if len(d)>24 else 24
                sig=int(pd.util.hash_pandas_object(d,index=False).sum())
                if st.button("Générer la prévision",type="primary"):
                    try: st.session_state.local_result=(name,h,context,sig,local_seasonal_naive(d,context,h))
                    except Exception as e: st.error(str(e))
                v=st.session_state.get("local_result")
                if v is not None and v[:4]==(name,h,context,sig):
                    fc=v[4]; hh=d.tail(context)
                    f=go.Figure()
                    f.add_scatter(x=hh.timestamp,y=hh.target,name="Historique",line=dict(color="#64748b",width=2))
                    f.add_scatter(x=fc.timestamp,y=fc.prediction,name="Prévision Seasonal Naive",line=dict(color="#7853de",width=2.8,dash="dash"))
                    chart(f,410,y="Valeur",key="local_prediction")
                    download(fc,"seasonal_naive_local.csv",key="local_csv")

def benchmark_page():
    header("Model Benchmark","Classements appariés, couverture expérimentale et compromis précision–temps.")
    s=b.table("benchmark_summary"); cov=b.table("coverage")
    show_state(b,s)
    if s.empty and cov.empty: return
    name,h=filter_pair(s if not s.empty else cov,"bench")
    g=subset(s,name,h)
    c=subset(cov,name,h)
    if not g.empty:
        g=g.copy()
        g["family"]=g.model.map(FAMILIES).fillna("Autre")
        finite=g.dropna(subset=["MASE"])
        p=pareto(g)
        cols=st.columns(4)
        best=finite.loc[finite.MASE.idxmin()] if not finite.empty else None
        cols[0].metric("Meilleure MASE disponible",metric_text(best.MASE) if best is not None else "—",help=str(best.model) if best is not None else None)
        cols[1].metric("Modèles comparables",f"{g.model.nunique()} / 8")
        cols[2].metric("Origines communes",int(g.n_windows.min()) if g.n_windows.notna().all() else "—")
        cols[3].metric("Front de Pareto",int(p.pareto.sum()) if not p.empty else "—")
        t1,t2,t3=st.tabs(["Classement","Précision / coût","Couverture"])
        with t1:
            metrics=[v for v in ["MASE","QCRPS","nQCRPS","MAE","RMSE","latency_ms"] if v in g and g[v].notna().any()]
            if metrics:
                m=st.selectbox("Métrique (plus faible = meilleur)",metrics,key="benchmark_metric",format_func=lambda x:"Latence médiane (ms)" if x=="latency_ms" else x)
                z=g.dropna(subset=[m]).sort_values(m,ascending=False)
                view=st.radio("Visualisation",["Barres animées","Graphique interactif"],horizontal=True,key="benchmark_chart_type",label_visibility="collapsed")
                if view=="Barres animées":
                    animated_bars(z,m,suffix=" ms" if m=="latency_ms" else "")
                else:
                    f=go.Figure(go.Bar(x=z[m],y=z.model,orientation="h",marker_color=[COLORS.get(x,"#94a3b8") for x in z.model],
                        text=[metric_text(x,3) for x in z[m]],textposition="outside",
                        customdata=z[["n_windows","family"]].values,hovertemplate="%{y}<br>%{x:.4f}<br>%{customdata[1]}<br>%{customdata[0]} fenêtres<extra></extra>"))
                    if m=="MASE": f.add_vline(x=1,line_dash="dot",line_color="#e68257")
                    f.update_xaxes(rangemode="tozero")
                    chart(f,435,x=m,legend=False,key="bench_bar")
                st.caption("MASE = 1 : erreur moyenne égale à la référence saisonnière d'entraînement. Les scores Q-CRPS proviennent d'une approximation par quantiles.")
            fields=[v for v in ["model","family","rank_MASE","MASE","QCRPS","RMSE","MAE","latency_ms","train_s","hardware","n_windows","quantile_method","official_complete"] if v in g]
            st.dataframe(g[fields].sort_values("MASE").round(4),width="stretch",hide_index=True)
            download(g,"timegenbench_classement.csv",key="rank_csv")
        with t2:
            if p.empty: empty("Latences et MASE valides nécessaires.")
            else:
                f=px.scatter(p,x="latency_ms",y="MASE",color="family",symbol="hardware" if "hardware" in p else None,
                  text="model",color_discrete_map=FAMILY_COLORS,log_x=True,
                  hover_data=[v for v in ["QCRPS","n_windows","train_s"] if v in p])
                f.update_traces(marker=dict(size=13,opacity=.9),textposition="top center")
                frontier=p[p.pareto].sort_values("latency_ms")
                f.add_scatter(x=frontier.latency_ms,y=frontier.MASE,mode="lines",line=dict(color="#475569",dash="dash"),name="Pareto")
                chart(f,435,x="Latence médiane (ms, échelle log)",y="MASE",key="pareto_plot")
                st.caption("Latence par fenêtre, batch 1. Les modèles CPU et GPU ne sont pas une comparaison de matériel identique. Entraînement, chargement et calibration exclus de la latence.")
                st.dataframe(frontier[[v for v in ["model","MASE","latency_ms","hardware"] if v in frontier]].round(4),hide_index=True,width="stretch")
        with t3: coverage_chart(c)
    else:
        empty("Aucun classement apparié n’a été exporté pour cette condition.")
        coverage_chart(c)
    st.divider()
    st.subheader("Changement de classement : classique vs récent")
    if not s.empty:
        a=s[s.horizon==h].pivot_table(index="model",columns="dataset",values="MASE",aggfunc="first")
        if set(DATASETS)<=set(a):
            a=a.dropna(subset=DATASETS)
            if len(a)>=2:
                ranks=a[DATASETS].rank(method="min")
                ranks["Variation de rang"]=ranks["Casablanca_2026"]-ranks["ETTh1"]
                rho=a.ETTh1.corr(a.Casablanca_2026,method="spearman")
                st.metric("Corrélation des rangs (Spearman)",metric_text(rho,2))
                st.dataframe(ranks.rename_axis("Modèle").reset_index(),hide_index=True,width="stretch")
                st.caption(f"Calcul sur {len(a)} modèles communs (H={h} h). Une différence de rang ne prouve pas une contamination des données anciennes.")
            else: empty("Moins de deux modèles communs aux deux jeux.")
        else: empty("Les deux datasets doivent être présents pour comparer les rangs.")

def coverage_chart(c):
    if c.empty: empty("Fichier de couverture absent ou condition non disponible."); return
    z=c.sort_values("model")
    st.caption("Couverture ponctuelle (%)")
    animated_bars(z.assign(percent=z.point_coverage*100),"percent",max_value=100,suffix=" %",digits=0)
    f=go.Figure()
    for field,label,color in [("point_coverage","Ponctuelle","#6383c9"),("prob_coverage","Probabiliste","#9f85dc")]:
        f.add_bar(x=z.model,y=z[field]*100,name=label,marker_color=color)
    f.update_layout(barmode="group")
    f.update_yaxes(range=[0,105],ticksuffix="%")
    chart(f,350,y="Fenêtres valides (%)",key="coverage")
    st.dataframe(z[["model","point_valid","prob_valid","expected","point_coverage","prob_coverage"]].round(3),hide_index=True,width="stretch")
    st.caption("Les modèles en erreur restent visibles dans la couverture ; aucun score n'est remplacé ou estimé artificiellement.")

def learning_page():
    header("Zero-shot vs entraîné","À quelle quantité d'entraînement PatchTST rejoint-il le meilleur modèle de fondation disponible ?")
    s=b.table("learning_curve")
    show_state(b)
    if s.empty: empty("Courbe d'apprentissage indisponible : elle est calculée dans la section 14 du notebook."); return
    name,h=filter_pair(s,"learning")
    g=subset(s,name,h).sort_values("fraction")
    if g.empty: empty("Aucune fraction d'entraînement disponible."); return
    f=go.Figure()
    f.add_scatter(x=g.fraction*100,y=g.MASE,name="PatchTST",mode="lines+markers",
       line=dict(color="#2563eb",width=3),marker=dict(size=10),customdata=g[["n_origins","n_tsfms"]].values,
       hovertemplate="Train %{x}%<br>MASE %{y:.4f}<br>%{customdata[0]} origines<extra></extra>")
    f.add_scatter(x=g.fraction*100,y=g.best_tsfm_mase,name="Meilleur TSFM disponible",mode="lines+markers",
       line=dict(color="#9a61c5",dash="dash",width=2.5))
    chart(f,440,x="Fraction de la période train (%)",y="MASE",key="learning_curve")
    valid=g[g.best_tsfm_mase.notna() & g.MASE.notna()]
    reached=valid[valid.MASE<=valid.best_tsfm_mase]
    c1,c2,c3=st.columns(3)
    c1.metric("Premier seuil observé",f"{reached.fraction.min()*100:.0f} %" if len(reached) else "Non atteint")
    c2.metric("Fractions comparées",f"{len(valid)} / 4")
    is_full=bool(g.complete.all() and len(g)==4 and b.status.get("learning_curve_complete") is True and b.complete)
    c3.metric("Comparaison", "Complète" if is_full else "Partielle")
    if not is_full: st.warning("Seuil provisoire : certaines fractions, origines ou TSFMs peuvent manquer.")
    st.dataframe(g[[v for v in ["fraction","MASE","best_tsfm","best_tsfm_mase","train_windows","n_origins","n_tsfms","train_s","complete"] if v in g]].round(4),hide_index=True,width="stretch")
    download(g,"timegenbench_learning_curve.csv",key="learn_csv")
    st.caption("Seuil discret sur les fractions testées. La fraction est la portion récente du train, pas une preuve d'un seuil universel ni d'un effet causal.")

def llm_page():
    header("LLM Lab","Comparer le prompting numérique de Qwen à des modèles de fondation spécialisés.")
    constrained="constrained" in str(b.config.get("llm_protocol","")).lower()
    with st.container(border=True):
        st.markdown("**Pipeline numérique du LLM**")
        c=st.columns(4)
        for item,label in zip(c,["Contexte 288 h","Encodage 00–99" if constrained else "Normalisation","Génération contrainte" if constrained else "Prompt JSON","Prévision 24/96 h"]): item.markdown(f"**{label}**")
        st.caption("Génération contrainte, 100 niveaux de quantification, aucun entraînement. Les intervalles sont estimés par résidus de calibration." if constrained else "Aucun entraînement du LLM ; prompting JSON libre dans le protocole initial. Les intervalles sont estimés par résidus de calibration.")
    s=b.table("benchmark_summary")
    cov=b.table("coverage")
    target=["Qwen2.5-1.5B","Chronos-2","TimesFM-2.5","Moirai-2.0"]
    show_state(b)
    name,h=filter_pair(s if not s.empty else cov,"llm")
    g=subset(s,name,h,target)
    c=subset(cov,name,h,["Qwen2.5-1.5B"])
    if not c.empty:
        x=c.iloc[0]
        cols=st.columns(3)
        cols[0].metric("Fenêtres LLM valides",f"{int(x.point_valid)} / {int(x.expected)}")
        cols[1].metric("Couverture probabiliste",metric_text(x.prob_coverage*100,1,"%"))
        z=g[g.model=="Qwen2.5-1.5B"] if not g.empty else pd.DataFrame()
        cols[2].metric("Tokens générés (moyenne)",metric_text(z.output_tokens.iloc[0],0) if not z.empty and "output_tokens" in z else "—")
    if not g.empty:
        cols=st.columns(2)
        with cols[0]:
            f=px.bar(g.sort_values("MASE"),x="model",y="MASE",color="model",color_discrete_map=COLORS)
            chart(f,330,y="MASE",legend=False,key="llm_mase")
        with cols[1]:
            f=px.bar(g.dropna(subset=["latency_ms"]),x="model",y="latency_ms",color="model",color_discrete_map=COLORS)
            positive=g.latency_ms.dropna()
            if not positive.empty and (positive>0).all(): f.update_yaxes(type="log")
            chart(f,330,y="Latence (ms)",legend=False,key="llm_latency")
        st.dataframe(g[[v for v in ["model","MASE","QCRPS","latency_ms","input_tokens","output_tokens","n_windows","hardware"] if v in g]].round(3),hide_index=True,width="stretch")
        download(g,"timegenbench_llm_vs_tsfm.csv",key="llm_csv")
    else: empty("Scores comparatifs du LLM indisponibles pour cette condition.")
    errors=b.table("errors")
    if not errors.empty:
        e=errors[errors.model=="Qwen2.5-1.5B"]
        if not e.empty:
            with st.expander("Échecs LLM enregistrés"):
                st.dataframe(e,hide_index=True,width="stretch")
    st.subheader("Exemple de prompt numérique")
    sources=get_sources(b)
    if name in sources and len(sources[name])>=288:
        d=sources[name]
        cut=b.config.get("splits",{}).get(name,{})
        # Show historical context from training, not future test values.
        end=int(cut.get("train_end",len(d))) if isinstance(cut,dict) else len(d)
        x=d.iloc[max(0,end-288):end].target.to_numpy(float)
        if len(x)==288:
            if constrained:
                span=max(float(x.max()-x.min()),1e-6)
                low,high=x.min()-.15*span,x.max()+.15*span
                codes=np.clip(np.round(99*(x-low)/(high-low)),0,99).astype(int)
                prompt=(f"Forecast the next {h} hourly values. The series has a daily period of 24. "
                    "Values are encoded as integers from 00 to 99. Historical values: "
                    +",".join(f"{v:02d}" for v in codes)+f"\nPredict exactly {h} future two-digit values, separated by commas.")
            else:
                z=(x-x.mean())/max(float(x.std()),1e-6)
                prompt=("Forecast the next numerical observations of a regularly sampled hourly time series. "
                        f"Return exactly {h} predicted standardized real numbers as one JSON array. "
                        "Observed values (oldest to newest): ["+", ".join(f"{v:.3f}" for v in z)+"]")
            with st.expander("Afficher le prompt reconstruit"):
                st.code(prompt,language="text")
            st.caption("Illustration reconstruite à partir d’un contexte historique ; ce n’est pas un journal de la génération effective du LLM.")
    else: st.code('Input: codes 00–99\nOutput: exactement 24 ou 96 codes, séparés par des virgules.' if constrained else 'Input: [valeur_1, …, valeur_288]\nOutput: exactement 24 ou 96 nombres au format JSON.',language="text")
    st.markdown("**Interprétation critique.** Un LLM généraliste n'est pas nécessairement meilleur qu'un modèle spécialisé. Comparer également les échecs de format, le temps d'inférence et le coût en tokens ; le test d'un seul checkpoint ne permet pas de conclure pour tous les LLM.")
    st.markdown("[Tan et al. (NeurIPS 2024) — Are Language Models Actually Useful for Time Series Forecasting?](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract-Conference.html)")

BONUS_MODELS=["Chronos-2 sans HUFL","Chronos-2 avec HUFL"]
BONUS_COLORS={BONUS_MODELS[0]:"#9479e2",BONUS_MODELS[1]:"#1aa89d"}

def covariate_page():
    header("Covariate Lab","Mesurer l'apport de la charge électrique historique HUFL à Chronos-2, sans fine-tuning.")
    st.markdown("""<div class="tg-workflow">
      <div class="tg-flow-card"><strong>Sans covariable</strong><p>Température historique (OT) → Chronos-2 → température future.</p></div>
      <div class="tg-flow-card teal"><strong>Avec covariable HUFL</strong><p>Température historique + charge électrique historique → Chronos-2 → température future.</p></div>
      </div>""",unsafe_allow_html=True)
    st.caption("ETTh1 · Comparaison appariée · Même horizon et mêmes origines · Aucune valeur future de HUFL fournie.")
    s=b.table("bonus_covariate_summary")
    preds=b.table("bonus_covariate_predictions")
    errors=b.table("bonus_covariate_errors")
    if s.empty:
        empty("Les résultats du bonus ne sont pas encore dans l'archive. Exécute les cellules Chronos-2 avec HUFL, puis réexporte le ZIP Colab.")
        if not errors.empty: st.dataframe(errors,hide_index=True,width="stretch")
        return
    horizons=sorted(s.horizon.dropna().astype(int).unique())
    h=st.selectbox("Horizon de prévision",horizons,format_func=lambda x:f"{x} heures",key="bonus_horizon")
    g=s[(s.horizon==h)&s.model.isin(BONUS_MODELS)].copy()
    g=g.drop_duplicates("model",keep=False)
    if len(g)!=2:
        st.warning("Il manque une des deux variantes pour cet horizon ; le gain ne peut pas être calculé.")
        st.dataframe(g,hide_index=True,width="stretch")
        return
    table=g.set_index("model")
    p=table.loc[BONUS_MODELS[0]]
    q=table.loc[BONUS_MODELS[1]]
    # Pairing is documented by notebook and independently checked against windows when exported.
    wm=b.table("bonus_covariate_window_metrics")
    paired=bool(pd.notna(p.n_windows) and pd.notna(q.n_windows) and p.n_windows==q.n_windows and p.n_windows>0)
    if not wm.empty:
        w=wm[wm.horizon==h]
        sets=[set(w[w.model==m].origin.dropna()) for m in BONUS_MODELS]
        paired=paired and sets[0]==sets[1] and len(sets[0])==int(p.n_windows)
    else:
        # Verify from available per-origin forecasts instead if possible.
        if not preds.empty:
            pp=preds[preds.horizon==h]
            sets=[set(pp[pp.model==m].origin.dropna()) for m in BONUS_MODELS]
            paired=paired and sets[0]==sets[1] and len(sets[0])==int(p.n_windows)
        else:
            paired=False
    expected=p.get("n_expected",np.nan)
    if not np.isfinite(expected):
        cfg=b.config.get("origins",{})
        if isinstance(cfg,dict) and isinstance(cfg.get("ETTh1"),dict) and isinstance(cfg["ETTh1"].get("test"),list):
            expected=len(cfg["ETTh1"]["test"])
    coverage_ok=paired and np.isfinite(expected) and expected==p.n_windows
    is_pilot=b.status.get("mode",b.config.get("mode"))=="pilot"
    if is_pilot: st.info("Résultats pilotes : analyse exploratoire du bonus, non définitive.")
    if not paired:
        st.warning("Origines communes non vérifiables ou différentes : les valeurs restent descriptives, aucun gain comparatif n'est annoncé.")
    elif not coverage_ok:
        st.warning("Comparaison sur les paires disponibles ; couverture complète non confirmée.")
    def relative(metric):
        a, z=float(p[metric]),float(q[metric])
        return 100*(a-z)/a if paired and np.isfinite(a) and np.isfinite(z) and a>0 else np.nan
    mase_gain=relative("MASE"); crps_gain=relative("QCRPS")
    latency_change=-relative("latency_ms")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Variation MASE (gain)",metric_text(mase_gain,1," %"))
    c2.metric("Variation Q-CRPS (gain)",metric_text(crps_gain,1," %"))
    c3.metric("Variation latence (coût)",metric_text(latency_change,1," %"))
    c4.metric("Paires de test",f"{int(p.n_windows)} / {int(expected)}" if paired and np.isfinite(expected) else metric_text(p.n_windows,0))
    st.caption("Gain positif = erreur réduite avec HUFL. Un coût de latence positif signifie une inférence plus lente.")
    cc=st.columns(3)
    for i,(metric,label,digits,suf) in enumerate([("MASE","Erreur MASE",3,""),("QCRPS","Q-CRPS",3,""),("latency_ms","Latence médiane",1," ms")]):
        with cc[i]:
            with st.container(border=True):
                st.markdown(f"**{label}**")
                animated_bars(g,metric,colors=BONUS_COLORS,digits=digits,suffix=suf)
    st.subheader("Prévisions des deux variantes")
    if not preds.empty:
        d=preds[(preds.horizon==h)&preds.model.isin(BONUS_MODELS)].dropna(subset=["origin","timestamp","actual","prediction"])
        origs=set.intersection(*(set(d[d.model==m].origin) for m in BONUS_MODELS))
        if origs:
            o=st.selectbox("Origine commune",sorted(origs),format_func=lambda v:pd.Timestamp(v).strftime("%d/%m/%Y · %H:%M"),key="bonus_origin")
            d=d[d.origin==o].sort_values(["model","step"])
            f=go.Figure()
            if "ETTh1" in b.datasets:
                x=b.datasets["ETTh1"]
                x=x[x.timestamp<pd.Timestamp(o)].tail(72)
                if not x.empty: f.add_scatter(x=x.timestamp,y=x.target,name="Contexte",line=dict(color="#9da9bd",width=1.4))
            act=d.drop_duplicates("timestamp").sort_values("timestamp")
            dynamic=[]
            dynamic.append(len(f.data))
            f.add_scatter(x=act.timestamp,y=act.actual,name="Réel (test)",line=dict(color="#26354e",width=3))
            for m in BONUS_MODELS:
                z=d[d.model==m].sort_values("timestamp")
                dynamic.append(len(f.data))
                f.add_scatter(x=z.timestamp,y=z.prediction,name=m,line=dict(color=BONUS_COLORS[m],width=2.5))
            f.add_vline(x=pd.Timestamp(o).timestamp()*1000,line_dash="dot",line_color="#97a5bc")
            if motion and st.toggle("Activer la lecture progressive",key="bonus_playback"):
                add_playback(f,dynamic)
            chart(f,445,y="Température d'huile (°C)",key="bonus_forecasts")
            download(d,"bonus_covariate_previsions.csv",key="bonus_forecasts_csv")
        else: empty("Aucune origine de prévision commune disponible.")
    else: empty("Prévisions détaillées non exportées.")
    st.subheader("Résultats détaillés")
    st.dataframe(g[[c for c in ["model","horizon","MASE","QCRPS","latency_ms","n_windows","n_expected"] if c in g]].round(4),hide_index=True,width="stretch")
    download(g,"bonus_covariate_summary.csv",key="bonus_summary_csv")
    if not errors.empty:
        with st.expander("Erreurs du bonus"): st.dataframe(errors,hide_index=True,width="stretch")

@st.cache_resource(show_spinner=False)
def load_chronos():
    try:
        import torch
        from chronos import Chronos2Pipeline
        device="cuda" if torch.cuda.is_available() else "cpu"
        return Chronos2Pipeline.from_pretrained("amazon/chronos-2",device_map=device)
    except ImportError:
        raise SeriesError("Installe le complément Chronos-2 : pip install -r requirements-chronos.txt") from None
    except Exception:
        raise SeriesError("Impossible de charger Chronos-2 : vérifie l'installation, la mémoire et l'accès au checkpoint Hugging Face.") from None

def chronos_forecast(values,horizon):
    try:
        pipe=load_chronos()
        quantiles,_=pipe.predict_quantiles([np.asarray(values[-2048:],dtype=np.float32)],prediction_length=horizon,quantile_levels=[.1,.5,.9])
        z=quantiles[0].detach().cpu().numpy()
        if z.shape!=(1,horizon,3):
            raise SeriesError("Format de quantiles Chronos inattendu.")
        return z[0,:,1],z[0,:,0],z[0,:,2]
    except SeriesError: raise
    except Exception: raise SeriesError("L'inférence Chronos-2 a échoué. Diminue l'horizon ou vérifie les ressources.") from None

def api_settings(prefix):
    provider,key,model=server_config()
    st.caption(f"Assistant : {provider} · {model}")
    if key:
        st.success("Accès API configuré côté serveur.")
    else:
        st.info("Copilot non configuré. Contactez l'administrateur.")
    consent=st.checkbox(f"J'autorise l'envoi des données sélectionnées et de mes messages à {provider}.",key=prefix+"_server_consent",disabled=not bool(key))
    st.caption("N'envoyez pas de données confidentielles à un service externe.")
    return provider,key,model,consent

def workspace_page():
    render_dashboard(b, fetch_ett, chronos_forecast, dataset_label, motion)

def copilot_page():
    header("AI Forecast Copilot", "Analyse des expériences et génération numérique en direct.")
    st.markdown("""<div class="tg-copilot-banner"><div class="tg-copilot-mark">✦</div><div><h2>Un assistant IA connecté</h2><p>Analyse les résultats de ton atelier ou du benchmark Colab avec un véritable LLM.</p></div></div>""",unsafe_allow_html=True)
    with st.expander("Accès au service IA",expanded=True):
        provider,key,model,consent=api_settings("copilot_api")
    analyse,generate=st.tabs(["Analyse des résultats", "Prévision numérique"])
    with analyse:
        scope=st.radio("Source de l'analyse",["Dernière prévision de l'atelier","Étude comparative Colab"],horizontal=True,key="copilot_scope")
        if scope=="Dernière prévision de l'atelier":
            prev=st.session_state.get("work_result")
            evidence={"archive_state":"Analyse de la dernière exécution locale","evaluation":"Un seul test chronologique, s'il est activé","results":[]}
            if prev:
                sig,result,failures=prev
                evidence["horizon"]=sig[1]; evidence["period"]=sig[2]; evidence["evaluated"]=sig[3]
                rows=[]
                for m,(fc,test,metrics) in result.items():
                    rows.append({"model":m,**metrics,"forecast_min":float(fc.forecast.min()),"forecast_max":float(fc.forecast.max()),"forecast_mean":float(fc.forecast.mean()),"future_values_are_unknown":True})
                evidence["results"]=json.loads(pd.DataFrame(rows).to_json(orient="records",double_precision=6))
            if not evidence["results"]: st.info("Lance d'abord les prévisions dans l'atelier pour recevoir une analyse personnalisée.")
        else:
            c1,c2=st.columns(2)
            selection=c1.selectbox("Périmètre des données",["Tous"]+DATASETS,format_func=lambda x:dataset_label(x),key="copilot_ds")
            h=c2.selectbox("Horizon",["Tous",24,96],format_func=lambda x:"Tous" if x=="Tous" else f"{x} h",key="copilot_h")
            evidence=snapshot(b,None if selection=="Tous" else selection,None if h=="Tous" else h)
            if not b.imported: st.info("Aucun résultat Colab chargé. Le Copilot peut expliquer la méthode, mais pas établir de classement.")
            else: show_state(b)
        tag=hashlib.sha256(json.dumps([provider,model,evidence],sort_keys=True).encode()).hexdigest()
        if st.session_state.get("copilot_context")!=tag:
            st.session_state.copilot_context=tag
            st.session_state.copilot_history=[]
            st.session_state.pop("copilot_meta",None)
        with st.expander("Données agrégées envoyées au LLM"):
            st.json(evidence)
        q1,q2,q3=st.columns(3)
        suggestions=[("Comparer les modèles","Compare les modèles pour le périmètre sélectionné. Indique les limites."),
                     ("Précision / coût","Quels compromis précision-temps peuvent être identifiés ?"),
                     ("Fiabilité","Quelles sont les limites des prévisions disponibles et comment les vérifier ?")]
        pending=None
        for col,(label,question) in zip((q1,q2,q3),suggestions):
            if col.button(label,key="ask_"+label,width="stretch",disabled=not (key and consent)): pending=question
        history=st.session_state.get("copilot_history",[])
        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        question=st.chat_input("Pose une question sur tes expériences…",key="copilot_query",disabled=not (key and consent))
        question=question or pending
        if question:
            with st.chat_message("user"): st.write(question)
            try:
                with st.chat_message("assistant"):
                    with st.spinner("Analyse par le LLM…"):
                        answer,meta=provider_complete(provider,key,model,analysis_messages(evidence,question,history))
                    st.markdown(answer)
                st.session_state.copilot_history=(history+[{"role":"user","content":question},{"role":"assistant","content":answer}])[-18:]
                st.session_state.copilot_meta=meta
            except CopilotError as e: st.error(str(e))
        if "copilot_meta" in st.session_state:
            m=st.session_state.copilot_meta
            st.caption(f"Modèle API : {m['model']} · Temps réseau + génération : {m['elapsed_s']:.2f} s · Tokens : {m['usage'].get('total_tokens','—')}")
        if history and st.button("Effacer la conversation",key="clear_copilot"):
            st.session_state.copilot_history=[]; st.session_state.pop("copilot_meta",None); st.rerun()
        st.caption("Les réponses sont générées par un LLM et doivent être vérifiées dans les tableaux d'origine. Aucun appel API ne modifie les résultats existants.")
    with generate:
        st.markdown("#### Prévision hors benchmark")
        st.caption("Le LLM reçoit les dernières observations uniquement, et génère une suite numérique. Les valeurs futures ne sont pas connues : aucun score de performance n'est calculé.")
        sources=get_sources(b)
        if not sources:
            empty("Charge un ZIP Colab ou une série horaire depuis la page Données pour tester une prévision.")
        else:
            c1,c2=st.columns([2,1])
            dname=c1.selectbox("Série horaire",list(sources),format_func=dataset_label,key="api_fc_dataset")
            horizon=c2.selectbox("Horizon à générer",HORIZONS,format_func=lambda value:f"{value} h",key="api_fc_horizon")
            series=sources[dname].sort_values("timestamp")
            if len(series)<24:
                st.warning("Au moins 24 observations horaires sont nécessaires.")
            else:
                cap=min(288,len(series))
                n=st.slider("Contexte transmis (heures)",24,cap,cap,key="api_fc_context") if cap>24 else 24
                hh=series.tail(n)
                valid=(hh.timestamp.diff().dropna()==pd.Timedelta(hours=1)).all()
                if not valid: st.warning("Le contexte choisi contient des interruptions ; réduis-le ou nettoie la série.")
                sig=hashlib.sha256(pd.util.hash_pandas_object(hh,index=False).values.tobytes()).hexdigest()
                result_key=(dname,horizon,n,sig,provider,model)
                st.caption(f"{n} valeurs numériques seront envoyées à {provider}, sans le fichier complet ni les dates.")
                if st.button("Générer avec le LLM ↗",type="primary",disabled=not (key and consent and valid),key="api_fc_run"):
                    st.session_state.pop("api_fc_result",None)
                    try:
                        with st.spinner(f"Inférence numérique sur {provider}…"):
                            raw,meta=provider_complete(provider,key,model,forecast_messages(hh.target.tolist(),horizon),max_tokens=4000)
                            values=parse_forecast(raw,horizon)
                        fc=pd.DataFrame({"timestamp":pd.date_range(hh.timestamp.iloc[-1]+pd.Timedelta(hours=1),periods=horizon,freq="h"),"forecast":values})
                        st.session_state.api_fc_result=(result_key,fc,meta)
                    except CopilotError as e: st.error(str(e))
                result=st.session_state.get("api_fc_result")
                if result and result[0]==result_key:
                    _,fc,meta=result
                    a1,a2,a3=st.columns(3)
                    a1.metric("Valeurs générées",len(fc))
                    a2.metric("Temps API",f"{meta['elapsed_s']:.2f} s")
                    a3.metric("Tokens",meta["usage"].get("total_tokens","—"))
                    f=go.Figure()
                    f.add_scatter(x=hh.timestamp,y=hh.target,name="Historique",line=dict(color="#244fa2",width=2.6))
                    f.add_scatter(x=[hh.timestamp.iloc[-1]]+fc.timestamp.tolist(),y=[hh.target.iloc[-1]]+fc.forecast.tolist(),name="Prévision LLM",line=dict(color="#d97568",width=2.8,dash="dot"))
                    f.add_vline(x=hh.timestamp.iloc[-1].timestamp()*1000,line_color="#78928b",line_dash="dash")
                    if motion and st.toggle("Lecture progressive",key="api_fc_play"):
                        add_playback(f,[1])
                    chart(f,440,y="Valeur",key="api_forecast_result")
                    download(fc,"prevision_llm.csv",key="download_api_fc")
                    st.caption(f"Modèle retourné : {meta['model']} · Aucune performance test mesurée. Prévisions exploratoires non garanties.")


def audit_page():
    header("Audit & exports","Vérifier la reproductibilité, les sorties manquantes et les fichiers de l'expérience.")
    if not b.imported:
        empty("Aucune archive expérimentale chargée."); return
    c=st.columns(4)
    c[0].metric("Mode",str(b.status.get("mode",b.config.get("mode","—"))))
    c[1].metric("Benchmark", "Complet" if b.complete else "Non complet")
    c[2].metric("Courbe", "Complète" if b.status.get("learning_curve_complete") is True else "Partielle")
    c[3].metric("Alertes d'import",len(b.notices))
    if archive_bytes:
        st.download_button("Télécharger l’archive originale",archive_bytes,file_name=b.name,mime="application/zip",key="original_zip")
    tabs=st.tabs(["Couverture et erreurs","Configuration","Figures Colab","Tables exportées","Sources"])
    with tabs[0]:
        c=b.table("coverage")
        if not c.empty: st.dataframe(c.round(3),hide_index=True,width="stretch")
        else: empty("Couverture non exportée.")
        errs=b.table("errors")
        st.subheader("Journal des erreurs")
        if errs.empty: st.caption("Aucune erreur enregistrée dans le fichier importé (ou journal absent).")
        else:
            st.dataframe(errs,hide_index=True,width="stretch")
            download(errs,"timegenbench_errors.csv",key="audit_errors")
        for note in b.notices: st.warning(note)
    with tabs[1]:
        st.json(b.status)
        st.json(b.config)
        if b.requirements:
            st.download_button("Versions des packages Colab",b.requirements,file_name="requirements_colab.txt",mime="text/plain")
    with tabs[2]:
        if not b.figures: empty("Aucune figure exportée.")
        else:
            f=st.selectbox("Figure",sorted(b.figures))
            st.image(b.figures[f],caption=f,width="stretch")
            st.download_button("Télécharger cette figure",b.figures[f],file_name=f,mime="image/png")
    with tabs[3]:
        available=[k for k,v in b.tables.items() if not v.empty]
        if available:
            k=st.selectbox("Table",available)
            d=b.table(k); st.caption(f"{len(d):,} lignes")
            st.dataframe(d.head(2000),width="stretch",hide_index=True)
            download(d,k+".csv",key="audit_table")
        else: empty("Aucune table disponible.")
    with tabs[4]:
        st.json(b.provenance)
        st.markdown("[ETDataset](https://github.com/zhouhaoyi/ETDataset) · [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)")
        st.markdown("[Chronos-2](https://huggingface.co/amazon/chronos-2) · [TimesFM-2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) · [Moirai-2.0](https://huggingface.co/Salesforce/moirai-2.0-R-small) · [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)")
        st.caption("Le checkpoint Moirai-2.0 est destiné à la recherche non commerciale (CC BY-NC 4.0).")

{"Prévoir une série":workspace_page,"Accueil":home,"Données":data_page,"Prévisions":forecast_page,"Benchmark":benchmark_page,
 "Zero-shot vs entraîné":learning_page,"LLM Lab":llm_page,"Covariate Lab":covariate_page,"AI Forecast Copilot":copilot_page,"Audit & exports":audit_page}[page]()
