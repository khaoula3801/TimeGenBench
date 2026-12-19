"""Client-facing forecasting studio; simulated sample and real CSV work independently of Colab."""
from __future__ import annotations
import hashlib
import html
import json
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from workspace import SeriesError, read_user_csv, prepare_series, suggested_season, forecast_local, run_method
from copilot import CopilotError, analysis_messages, forecast_messages, parse_forecast
from server_ai import server_config, provider_complete

METHODS=["Seasonal Naive","Holt (tendance)","AR Ridge","Chronos-2 (local)","LLM (API)"]
PALETTE=["#6954FF","#00B8DA","#F2599C","#A855F7","#00B894"]
def e(s): return html.escape(str(s),quote=True)
def num(v,d=2):
    try: return f"{float(v):,.{d}f}".replace(","," ") if np.isfinite(float(v)) else "—"
    except (ValueError,TypeError): return "—"
def demo_series():
    rng=np.random.default_rng(2026)
    t=np.arange(480)
    vals=82+13*np.sin(2*np.pi*(t-6)/24)+4*np.cos(2*np.pi*t/168)+.025*t+rng.normal(0,1.8,len(t))
    return pd.DataFrame({"timestamp":pd.date_range("2026-11-01",periods=len(t),freq="h"),"target":vals})
def heading(title,subtitle=""):
    st.markdown(f'<div class="pro-panel-heading"><h2>{e(title)}</h2><p>{e(subtitle)}</p></div>',unsafe_allow_html=True)

def kpi(label,value,detail,color):
    st.markdown(f'<div class="pro-kpi" style="--accent:{color}"><div class="tgx-kpi-signal"></div><div class="pro-kpi-label">{e(label)}</div><strong>{e(value)}</strong><small>{e(detail)}</small></div>',unsafe_allow_html=True)

def compute(data,freq,horizon,period,evaluate,methods,chronos,provider,key,model):
    results={}; fails={}
    p=st.progress(0,text="Calcul des prévisions…")
    for i,method in enumerate(methods):
        p.progress(i/len(methods),text=f"Exécution · {method}")
        try:
            if method=="Chronos-2 (local)":
                fn=lambda y:chronos(y,horizon)
            elif method=="LLM (API)":
                def fn(y):
                    response,_=provider_complete(provider,key,model,forecast_messages(y[-288:].tolist(),horizon,frequency=freq.freqstr),max_tokens=4000)
                    return parse_forecast(response,horizon),None,None
            else:
                fn=lambda y,m=method:(forecast_local(y,horizon,period,m),None,None)
            results[method]=run_method(data,freq,horizon,period,fn,evaluate)
        except (SeriesError,CopilotError,ValueError,np.linalg.LinAlgError) as exc:
            fails[method]=str(exc)
    p.empty()
    return results,fails

def score_frame(results):
    return pd.DataFrame([{"model":m,**r[2]} for m,r in results.items()])

def bars(scores,metric,colors):
    if scores.empty or metric not in scores: 
        st.caption("Aucun score de test disponible."); return
    d=scores[["model",metric]].dropna().sort_values(metric)
    d=d[np.isfinite(d[metric]) & (d[metric]>=0)]
    if d.empty:
        st.caption("Métrique indéfinie. Essayez MAE.");return
    scale=max(float(d[metric].max()),1e-12)
    rows=[]
    for i,(_,r) in enumerate(d.iterrows()):
        m=r.model; val=float(r[metric]); w=100*val/scale
        rows.append(f'<div class="pro-bar-row"><div class="pro-bar-name"><span><i style="background:{colors[m]}"></i>{e(m)}</span><b>{num(val,3)}</b></div><div class="pro-bar-track" role="img" aria-label="{e(m)} : {num(val,3)}"><div class="pro-bar-fill" style="--fill:{colors[m]};width:{w:.3f}%;animation-delay:{i*.10}s"></div></div></div>')
    st.markdown('<div class="pro-bars">'+''.join(rows)+'</div>',unsafe_allow_html=True)

def draw(data,results,colors,horizon,label,forecast=True,motion=True):
    f=go.Figure()
    hist=data.tail(min(len(data),max(96,horizon*2)))
    traces=[]
    if forecast:
        f.add_scatter(x=hist.timestamp,y=hist.target,name="Historique",line=dict(color="#16264A",width=2.7))
        for m,(fc,_,_) in results.items():
            if "q10" in fc:
                f.add_scatter(x=fc.timestamp,y=fc.q90,line=dict(width=0),showlegend=False,hoverinfo="skip")
                f.add_scatter(x=fc.timestamp,y=fc.q10,line=dict(width=0),fill="tonexty",fillcolor="rgba(168,85,247,.13)",name=m+" q10–q90")
            traces.append(len(f.data))
            f.add_scatter(x=[hist.timestamp.iloc[-1]]+fc.timestamp.tolist(),y=[hist.target.iloc[-1]]+fc.forecast.tolist(),name=m,line=dict(color=colors[m],width=3,dash="dot"))
        if results:
            f.add_vrect(x0=hist.timestamp.iloc[-1],x1=max(fc.timestamp.iloc[-1] for fc,_,_ in results.values()),fillcolor="#EAE6FF",opacity=.52,line_width=0,layer="below")
            f.add_vline(x=hist.timestamp.iloc[-1].timestamp()*1000,line_dash="dash",line_color="#8C86E4")
    else:
        for m,(_,test,_) in results.items():
            if test is None: continue
            if not len(f.data):
                f.add_scatter(x=test.timestamp,y=test.actual,name="Observé (test)",line=dict(color="#25375A",width=3))
            f.add_scatter(x=test.timestamp,y=test.prediction,name=m,line=dict(color=colors[m],width=2.4))
    f.update_layout(template="plotly_white",height=278,margin=dict(l=8,r=8,t=35,b=55),
        hovermode="x unified",paper_bgcolor="#fff",plot_bgcolor="#fff",
        legend=dict(orientation="h",yanchor="top",y=-.20,x=0,font=dict(size=11)),
        font=dict(family="Segoe UI, Arial",color="#475779",size=12),
        yaxis=dict(title=label,gridcolor="#E9EDF6",zeroline=False),
        xaxis=dict(showgrid=True,gridcolor="#F1F3F8",rangeslider=dict(visible=False)))
    # Animation of actual computed forecast traces, on demand, without altering values.
    if forecast and traces and motion:
        original=[(list(f.data[i].x), list(f.data[i].y)) for i in traces]
        n=min(len(x) for x,_ in original)
        ends=list(range(2,n+1,max(1,n//30)))
        if ends and ends[-1]!=n: ends.append(n)
        if len(ends)>1:
            f.frames=[go.Frame(name=str(j),traces=traces,data=[go.Scatter(x=x[:j],y=y[:j]) for x,y in original]) for j in ends]
            f.update_layout(margin=dict(l=8,r=8,t=40,b=55),updatemenus=[dict(type="buttons",direction="right",x=0,y=1.18,showactive=False,bgcolor="#F0EEFF",bordercolor="#DDD8FF",
              buttons=[dict(label="▶ Lire",method="animate",args=[None,{"frame":{"duration":90,"redraw":False},"transition":{"duration":50},"mode":"immediate"}]),dict(label="↺ Tout",method="animate",args=[[str(n)],{"frame":{"duration":0,"redraw":False},"transition":{"duration":0},"mode":"immediate"}])])])
    st.plotly_chart(f,width="stretch",config={"displaylogo":False,"responsive":True},key="pro_chart_future" if forecast else "pro_chart_test")

def compact_markdown(content):
    """Convert ordinary GFM tables into readable per-row lists for the split view.
    Keep other Markdown intact, including fenced blocks. Wide mode keeps real tables.
    """
    lines=str(content).splitlines()
    def cells(line):
        return [x.strip() for x in re.split(r"(?<!\\)\|",line.strip().strip("|"))]
    def separator(line):
        return "|" in line and all(re.fullmatch(r":?-{3,}:?",x) for x in cells(line))
    out=[]; i=0; fenced=False
    while i<len(lines):
        line=lines[i]
        if line.lstrip().startswith(("```","~~~")):
            fenced=not fenced
        if not fenced and "|" in line and i+1<len(lines) and separator(lines[i+1]):
            cols=cells(line)
            if len(cols)==len(cells(lines[i+1])):
                j=i+2; rows=[]
                while j<len(lines) and "|" in lines[j] and lines[j].strip():
                    vals=cells(lines[j])
                    if len(vals)!=len(cols): break
                    rows.append(vals);j+=1
                if rows:
                    out.append("")
                    for row in rows:
                        out.append(f"**{cols[0]} : {row[0]}**")
                        out.extend("- "+k+" : "+v for k,v in zip(cols[1:],row[1:]))
                        out.append("")
                    i=j;continue
        out.append(line);i+=1
    return "\n".join(out)

def chat_panel(results,sig,label,demo,provider,key,model,wide=False):
    with st.container(border=True,key="pro_copilot_panel"):
        st.markdown('<div class="tgx-ai-header"><div class="tgx-ai-logo">✦</div><div><h2>Forecast Copilot</h2><p>Analyse de vos résultats</p></div></div>',unsafe_allow_html=True)
        st.markdown(f'<div class="tgx-status-row"><span class="tgx-ai-status"><span class="pro-light {"on" if key else ""}"></span>{e(provider+" · clé configurée" if key else "Accès IA non configuré")}</span><span class="tgx-ai-status">{len(results)} modèle{"s" if len(results)!=1 else ""} exécuté{"s" if len(results)!=1 else ""}</span></div>',unsafe_allow_html=True)
        if not key: st.caption("Les prévisions locales restent disponibles. Contactez l’administrateur pour activer le Copilot.")
        if not wide:
            st.button("Agrandir le Copilot  ↗",width="stretch",key="tgx_expand_chat",on_click=lambda:st.session_state.update({"tgx_view":"Copilot grand écran"}))
        rows=[]
        for m,(fc,_,scores) in results.items():
            rows.append({"model":m,**scores,"forecast_min":float(fc.forecast.min()),"forecast_max":float(fc.forecast.max()),"forecast_mean":float(fc.forecast.mean())})
        safe=json.loads(pd.DataFrame(rows).to_json(orient="records",double_precision=6))
        evidence={"source":"simulation synthétique de démonstration" if demo else "série utilisateur ou publique",
                  "horizon":sig[1] if sig else None,"period":sig[2] if sig else None,
                  "evaluation":"Un seul test chronologique" if sig and sig[3] else "Aucun test", "results":safe,"numeric_llm":f"{provider} / {model}" if "LLM (API)" in results else None}
        tag=hashlib.sha256(json.dumps([sig,provider,model,evidence],default=str,sort_keys=True).encode()).hexdigest()
        if st.session_state.get("pro_chat_tag")!=tag:
            st.session_state.pro_chat_tag=tag
            st.session_state.pro_chat=[]
        history=st.session_state.get("pro_chat",[])
        consent=st.checkbox("Autoriser l’envoi des métriques et de mes messages à "+provider,key="pro_chat_consent",disabled=not bool(key))
        ready=bool(results and key and consent)
        if not results: st.caption("Calculez d'abord les prévisions pour poser une question sur les résultats.")
        pending=None
        suggestions=[("Quel modèle choisir ?","Compare les modèles disponibles sur le test et explique les limites."),("Comprendre les erreurs","Explique les métriques et principales limites de cette prévision.")]
        a,b=st.columns(2)
        for col,(title,q) in zip((a,b),suggestions):
            if col.button(title,width="stretch",disabled=not ready,key="pro_suggest_"+title): pending=q
        # Put the composer above the transcript so a long answer cannot push it out of reach.
        with st.form("pro_chat_form",clear_on_submit=True,border=False):
            typed=st.text_area("Votre question",placeholder="Ex. Pourquoi le MASE diffère-t-il entre les modèles ?",label_visibility="collapsed",max_chars=1800,height=94,disabled=not ready)
            send=st.form_submit_button("Envoyer  ↗",type="primary",width="stretch",disabled=not ready)
        question=pending or (typed.strip() if send else "")
        if question and ready:
            try:
                with st.spinner("Analyse des résultats…"):
                    messages=analysis_messages(evidence,question,history[-8:])
                    messages[0]["content"]+=" Formate en français, avec des paragraphes courts, des listes à puces et des titres brefs. Si un tableau serait utile, préfère une liste structurée par modèle. Ne présente pas la plage min/max de prévisions comme un intervalle de confiance."
                    answer,_=provider_complete(provider,key,model,messages)
                st.session_state.pro_chat=(history+[{"role":"user","content":question},{"role":"assistant","content":answer}])[-16:]
                st.rerun()
            except CopilotError as exc: st.warning(str(exc))
        # Natural-height transcript: no fixed height, no nested vertical scroll or clipping.
        with st.container(key="pro_chat_history"):
            if not history:
                st.markdown('<div class="tgx-chat-welcome"><div class="tgx-welcome-spark">✦</div><div><h3>Que souhaitez-vous analyser ?</h3><p>Comparez les modèles, interrogez les erreurs ou explorez les prévisions.</p></div></div>',unsafe_allow_html=True)
                sc=score_frame(results)
                if "MASE" in sc and sc.MASE.notna().any():
                    top=sc.dropna(subset=["MASE"]).sort_values("MASE").iloc[0]
                    st.markdown(f'<div class="tgx-local"><span>Meilleur MASE sur ce test</span><strong>{num(top.MASE,3)}</strong><small>{e(top.model)}</small></div>',unsafe_allow_html=True)
            else:
                if len(history)>2:
                    with st.expander("Messages précédents",expanded=False):
                        for message in history[:-2]:
                            with st.chat_message(message["role"]):
                                st.markdown(message["content"] if wide else compact_markdown(message["content"]))
                for message in history[-2:]:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"] if wide else compact_markdown(message["content"]))
                a,b=st.columns(2)
                a.download_button("Exporter la réponse",history[-1]["content"],"analyse_copilot.md","text/markdown",width="stretch",key="tgx_export_chat")
                if b.button("Effacer la discussion",width="stretch",key="tgx_clear_chat"):
                    st.session_state.pro_chat=[]
                    st.rerun()
        st.caption("Vérifiez les réponses de l’IA. N’envoyez pas de données confidentielles.")

def render_dashboard(bundle,fetch_ett,chronos,dataset_label,motion):
    with st.container(key="tgx_dashboard"):
        _render_dashboard(bundle,fetch_ett,chronos,dataset_label,motion)

def _render_dashboard(bundle,fetch_ett,chronos,dataset_label,motion):
    provider,key,model=server_config()
    st.markdown("""<div class="tgx-masthead"><div><h1>TimeGen<span>Bench.</span></h1><p>Prévisions temporelles & intelligence artificielle</p></div><div class="tgx-masthead-right"><span class="tgx-version">V3</span><span class="tgx-engine"><span class="pro-light on"></span> Moteur local</span></div></div>""",unsafe_allow_html=True)
    view=st.radio("Espace de travail",["Tableau de bord","Copilot grand écran"],horizontal=True,key="tgx_view",label_visibility="collapsed")
    data=None; freq=None; label=""; name="Valeur"; demo=False
    with st.expander("Données & paramètres de prévision",expanded=False):
        source=st.radio("Source des données",["Simulation de démonstration","Importer un CSV","ETTh1 public","Résultats Colab"],horizontal=True,key="pro_source")
        if source=="Simulation de démonstration":
            data,freq=prepare_series(demo_series(),"timestamp","target")
            label="Charge électrique simulée";name="Charge simulée";demo=True
            st.caption("Exemple synthétique reproductible. Les scores ne sont pas des résultats du notebook.")
        elif source=="Importer un CSV":
            sample=demo_series().rename(columns={"timestamp":"date","target":"value"}).to_csv(index=False).encode()
            st.download_button("Télécharger un exemple de CSV",sample,"exemple_simule.csv","text/csv")
            file=st.file_uploader("Importer une série (CSV)",type=["csv"],key="pro_file")
            if file:
                try:
                    raw=read_user_csv(file.getvalue()); cols=list(raw.columns)
                    a,b=st.columns(2)
                    default=next((i for i,x in enumerate(cols) if str(x).lower() in ("date","timestamp","time","datetime")),0)
                    date=a.selectbox("Date",cols,index=default,key="pro_date")
                    options=[c for c in cols if c!=date]
                    var=b.selectbox("Variable à prévoir",options,key="pro_variable")
                    dayfirst=st.checkbox("Dates JJ/MM/AAAA",key="pro_dayfirst")
                    data,freq=prepare_series(raw,date,var,dayfirst);label=file.name;name=str(var)
                except (SeriesError,ValueError) as exc: st.error(str(exc))
        elif source=="ETTh1 public":
            if st.button("Charger ETTh1",key="pro_load_ett"):
                try: st.session_state.public_ett=fetch_ett()
                except Exception: st.error("Téléchargement impossible ; importez le CSV local.")
            if "public_ett" in st.session_state:
                data,freq=prepare_series(st.session_state.public_ett,"timestamp","target");label="ETTh1";name="Température OT"
        else:
            if bundle.datasets:
                ds=st.selectbox("Série",list(bundle.datasets),format_func=dataset_label,key="pro_colab")
                try: data,freq=prepare_series(bundle.datasets[ds],"timestamp","target");label=str(ds);name=dataset_label(ds)
                except SeriesError as exc: st.error(str(exc))
            else: st.info("Importez l’archive ZIP de Colab via le menu latéral.")
        if data is not None:
            a,b,c=st.columns([1,1,1.4])
            horizon=int(a.number_input("Horizon (pas)",1,168,24,key="pro_horizon"))
            maxperiod=max(1,min(336,len(data)-1))
            period_key="pro_period_"+hashlib.sha256((label+freq.freqstr+str(len(data))).encode()).hexdigest()[:12]
            period=int(b.number_input("Période saisonnière",1,maxperiod,min(maxperiod,suggested_season(freq)),key=period_key))
            evaluate=c.toggle("Test chronologique",value=True,key="pro_evaluate")
            methods=st.multiselect("Modèles à exécuter",METHODS,default=METHODS[:3],key="pro_methods")
            consent=False
            if "Chronos-2 (local)" in methods: st.caption("Chronos-2 nécessite requirements-chronos.txt et le téléchargement du modèle.")
            if "LLM (API)" in methods:
                consent=st.checkbox(f"Autoriser l’envoi de 288 valeurs maximum par appel à {provider}.",key="pro_numeric_consent")
                if not key: st.warning("Le service distant n'est pas configuré.")
            enough=len(data)>=max(24,period) and (not evaluate or len(data)-horizon>=max(24,period+1))
            if not enough: st.warning("Réduisez l’horizon ou la période saisonnière.")
            run=st.button("Exécuter les prévisions",type="primary",width="stretch",key="pro_run",disabled=not enough or not methods or ("LLM (API)" in methods and not (key and consent)))
    if data is None:
        st.session_state.pop("work_result",None)
        st.info("Choisissez une source et chargez vos observations dans les paramètres ci-dessus.")
        return
    digest=hashlib.sha256(pd.util.hash_pandas_object(data,index=False).values.tobytes()).hexdigest()
    sig=(digest,horizon,period,evaluate,tuple(methods),provider,model)
    if demo:
        st.markdown('<div class="tgx-context"><span class="tgx-context-label">Démonstration</span><b>Charge électrique simulée</b><span>Données synthétiques — hors benchmark Colab</span></div>',unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="tgx-context real"><span class="tgx-context-label">Série active</span><b>{e(label)}</b><span>{e(freq.freqstr)} · {len(data):,} observations</span></div>',unsafe_allow_html=True)
    cached=st.session_state.get("work_result")
    auto=demo and not st.session_state.get("pro_demo_initialized") and methods==METHODS[:3] and enough
    if run or auto:
        results,failures=compute(data,freq,horizon,period,evaluate,methods,chronos,provider,key,model)
        st.session_state.work_result=(sig,results,failures)
        if demo: st.session_state.pro_demo_initialized=True
    elif not cached or cached[0]!=sig:
        st.session_state.pop("work_result",None)
    cached=st.session_state.get("work_result")
    results,failures=(cached[1],cached[2]) if cached and cached[0]==sig else ({},{})
    scores=score_frame(results)
    top=scores.dropna(subset=["MASE"]).sort_values("MASE") if "MASE" in scores else pd.DataFrame()
    for m,msg in failures.items(): st.warning(f"{m} : {msg}")
    if not results: st.info("Exécutez les prévisions depuis les paramètres. Le graphique montre l’historique seul.")
    if view=="Copilot grand écran":
        with st.container(key="tgx_focus"):
            chat_panel(results,sig,label,demo,provider,key,model,wide=True)
        return
    c=st.columns(4)
    with c[0]: kpi("Observations",f"{len(data):,}".replace(","," "),f"Fréquence : {freq.freqstr}","#6954FF")
    with c[1]: kpi("Horizon",str(horizon),"Pas de prévision","#00B8DA")
    with c[2]: kpi("Modèles exécutés",str(len(results)),f"Sur {len(methods)} sélectionnés","#F2599C")
    with c[3]: kpi("Meilleur MASE",num(top.iloc[0].MASE,3) if not top.empty else "—",top.iloc[0].model if not top.empty else "Test requis","#00B894")
    colors={m:PALETTE[METHODS.index(m)] for m in results}
    with st.container(key="tgx_split"):
        main,right=st.columns([1.25,1],gap="medium")
        with main:
            with st.container(border=True,key="pro_rank_panel"):
                heading("Performance des modèles","Test chronologique · une erreur faible est préférable")
                metric=st.radio("Métrique",["MASE","MAE","RMSE","forecast_time_s"],horizontal=True,format_func=lambda x:"Temps (s)" if x=="forecast_time_s" else x,key="pro_rank_metric",label_visibility="collapsed")
                bars(scores,metric,colors)
            with st.container(border=True,key="pro_chart_panel"):
                heading("Prévisions",f"{label} · {horizon} pas")
                mode=st.radio("Vue",["Prévision future","Test historique"],horizontal=True,key="pro_chart_mode",label_visibility="collapsed")
                if mode=="Test historique" and not any(r[1] is not None for r in results.values()):
                    st.info("Aucun résultat de test. Activez le test chronologique.")
                else: draw(data,results,colors,horizon,name,mode=="Prévision future",motion)
                st.caption("Zone violette et pointillés : prévisions futures. Quantiles affichés uniquement si disponibles." if mode=="Prévision future" else "Test chronologique : dernières observations réservées.")
                if results:
                    all_fc=pd.concat([fc.assign(model=m) for m,(fc,_,_) in results.items()],ignore_index=True)
                    a,b=st.columns(2)
                    a.download_button("Exporter les prévisions",all_fc.to_csv(index=False).encode(),"previsions.csv","text/csv",width="stretch")
                    b.download_button("Exporter les scores",scores.to_csv(index=False).encode(),"scores.csv","text/csv",width="stretch")
                    with st.expander("Tableau détaillé"):
                        st.dataframe(scores.round(5),hide_index=True,width="stretch")
                        st.dataframe(all_fc,hide_index=True,width="stretch")
        with right:
            chat_panel(results,sig,label,demo,provider,key,model,wide=False)
