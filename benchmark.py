"""Pure data and metric utilities for the TimeGenBench dashboard.
No training, external APIs, or Streamlit dependencies are used here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
import json
from pathlib import PurePosixPath
import zipfile
import numpy as np
import pandas as pd

MODELS = ["SeasonalNaive", "AutoETS", "DLinear", "PatchTST", "Chronos-2",
          "TimesFM-2.5", "Moirai-2.0", "Qwen2.5-1.5B"]
FAMILIES = {
    "SeasonalNaive": "Statistique", "AutoETS": "Statistique",
    "DLinear": "Entraîné", "PatchTST": "Entraîné",
    "Chronos-2": "Foundation · zero-shot", "TimesFM-2.5": "Foundation · zero-shot",
    "Moirai-2.0": "Foundation · zero-shot", "Qwen2.5-1.5B": "LLM · prompting",
}
DATASETS = ["ETTh1", "Casablanca_2026"]
DATASET_NAMES = {"ETTh1": "ETTh1 · température d’huile",
                 "Casablanca_2026": "Casablanca · météo 2026"}
HORIZONS = [24, 96]
DESCRIPTIONS = {
    "SeasonalNaive": ("Baseline saisonnière","Répète les dernières 24 heures du contexte."),
    "AutoETS": ("Lissage exponentiel","Sélection automatique d'une spécification ETS ajustée sur l'historique disponible."),
    "DLinear": ("Architecture linéaire","Décompose la série en tendance et résidu saisonnier, puis applique deux projections linéaires."),
    "PatchTST": ("Transformer spécialisé","Découpe les séries en patches, puis apprend leurs relations par attention. Entraîné sur le jeu cible."),
    "Chronos-2": ("Foundation model","Modèle de prévision préentraîné avec quantiles natifs ; utilisation zero-shot."),
    "TimesFM-2.5": ("Foundation model","Checkpoint PyTorch 200M ; quantiles natifs sans entraînement sur la série cible."),
    "Moirai-2.0": ("Foundation model","Checkpoint Moirai-2.0-R-small ; quantiles natifs et environnement Uni2TS isolé."),
    "Qwen2.5-1.5B": ("LLM généraliste","Série encodée en texte ; génération numérique sans mise à jour des poids, avec protocole consigné dans l’archive."),
}
COLORS = {"SeasonalNaive":"#64748B","AutoETS":"#00A88D","DLinear":"#00B1D1",
          "PatchTST":"#6552F4","Chronos-2":"#B34FEA","TimesFM-2.5":"#E24A9E",
          "Moirai-2.0":"#E28C2D","Qwen2.5-1.5B":"#D84A64"}
FAMILY_COLORS = {"Statistique":"#00A88D","Entraîné":"#6552F4",
                 "Foundation · zero-shot":"#B34FEA","LLM · prompting":"#E24A9E"}

# Only explicitly allowlisted files are parsed. We never extract archives.
SCHEMAS = {
    "benchmark_summary": {"dataset","model","horizon","MASE","QCRPS","latency_ms","n_windows"},
    "predictions": {"dataset","model","horizon","origin","timestamp","step","actual","prediction"},
    "window_metrics": {"dataset","model","horizon","origin","MASE","MAE","RMSE"},
    "coverage": {"dataset","model","horizon","expected","point_valid","prob_valid","point_coverage","prob_coverage"},
    "learning_curve": {"dataset","horizon","fraction","MASE","best_tsfm_mase","n_origins","n_tsfms","complete"},
    "errors": {"dataset","model","horizon","phase","origin","error"},
    "paired_origins": {"dataset","horizon","origin","n_models"},
    "pareto": {"dataset","model","horizon","MASE","latency_ms"},
    "llm_vs_tsfm": {"dataset","model","horizon","MASE"},
    "rank_changes": {"model","horizon"},
    "paired_stability": {"dataset","model","horizon","delta_MASE"},
    "bonus_covariate_summary": {"horizon","model","MASE","QCRPS","latency_ms","n_windows"},
    "bonus_covariate_predictions": {"dataset","model","horizon","origin","timestamp","step","actual","prediction"},
    "bonus_covariate_errors": {"horizon","origin","error"},
    "bonus_covariate_window_metrics": {"dataset","model","horizon","origin","MASE","MAE","RMSE"},
}
NUMERIC = {"horizon","step","actual","prediction","MASE","MAE","RMSE","QCRPS","nQCRPS",
           "latency_ms","latency_s","latency_mean_ms","train_s","n_windows","n_models","n_expected",
           "rank_MASE","coverage80","width80","interval80_coverage","interval80_width",
           "input_tokens","output_tokens","expected","point_valid","prob_valid","point_coverage",
           "prob_coverage","fraction","train_windows","n_origins","n_tsfms","best_tsfm_mase",
           "delta_MASE","ci_low","ci_high","n","q10","q20","q30","q40","q50","q60","q70","q80","q90"}
BOOLS = {"official_complete","complete","reached","pareto"}
MAX_ARCHIVE = 100 * 1024 * 1024
MAX_MEMBER = 80 * 1024 * 1024
MAX_TOTAL = 250 * 1024 * 1024

class BundleError(ValueError):
    pass

@dataclass
class Bundle:
    name: str = ""
    config: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    tables: dict[str,pd.DataFrame] = field(default_factory=dict)
    datasets: dict[str,pd.DataFrame] = field(default_factory=dict)
    figures: dict[str,bytes] = field(default_factory=dict)
    notices: list[str] = field(default_factory=list)
    requirements: str = ""

    def table(self, name: str) -> pd.DataFrame:
        return self.tables.get(name, pd.DataFrame()).copy()

    @property
    def imported(self) -> bool:
        return bool(self.name)

    @property
    def complete(self) -> bool:
        # Require both the explicit full-run flag and complete, valid benchmark groups.
        b=self.table("benchmark_summary")
        if not (self.status.get("benchmark_complete") is True and
                self.status.get("mode",self.config.get("mode")) == "full" and
                not b.empty and "official_complete" in b):
            return False
        if b.duplicated(["dataset","horizon","model"]).any(): return False
        valid=b["official_complete"].fillna(False).astype(bool)
        groups=b.assign(_ok=valid).groupby(["dataset","horizon"])
        return (len(groups)==4 and len(b)==32 and all(
            set(g.model)==set(MODELS) and g["_ok"].all() and
            np.isfinite(g[["MASE","QCRPS","latency_ms"]]).all().all()
            for _,g in groups))

    @property
    def state(self) -> str:
        if not self.imported:
            return "En attente des résultats"
        if self.status.get("mode",self.config.get("mode"))=="pilot":
            return "Exécution pilote"
        if self.complete:
            return "Benchmark complet"
        return "Résultats partiels"

def parse_bool(value):
    if pd.isna(value): return False
    return str(value).strip().lower() in {"true","1","yes"}

def read_csv(data: bytes) -> pd.DataFrame:
    try:
        return pd.read_csv(BytesIO(data), low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

def parse_table(name, data: bytes) -> pd.DataFrame:
    d=read_csv(data)
    if d.empty: return d
    missing=SCHEMAS[name]-set(d.columns)
    if missing: raise BundleError(f"{name}.csv : colonnes manquantes {', '.join(sorted(missing))}")
    for c in NUMERIC & set(d.columns):
        d[c]=pd.to_numeric(d[c],errors="coerce").replace([np.inf,-np.inf],np.nan)
    for c in BOOLS & set(d.columns):
        d[c]=d[c].map(parse_bool)
    for c in {"origin","timestamp"} & set(d.columns):
        # errors.csv can contain integer sentinels in origin, keep original there.
        if name not in {"errors","bonus_covariate_errors"}:
            d[c]=pd.to_datetime(d[c],errors="coerce",utc=True).dt.tz_localize(None)
    if "horizon" in d and name not in {"errors","bonus_covariate_errors"}:
        d=d[d.horizon.isin(HORIZONS)].copy()
        d["horizon"]=d.horizon.astype(int)
    if "model" in d:
        d["family"]=d.model.map(FAMILIES).fillna("Autre")
    return d

def parse_series(raw: bytes, custom=False) -> pd.DataFrame:
    d=read_csv(raw)
    if d.empty: raise BundleError("Le CSV est vide.")
    t=next((c for c in ["timestamp","date","datetime","time"] if c in d),None)
    y=next((c for c in ["target","OT","value","temperature_2m"] if c in d),None)
    if not t or not y:
        raise BundleError("Le CSV doit contenir timestamp et target (ou date et OT).")
    out=pd.DataFrame({"timestamp":pd.to_datetime(d[t],errors="coerce",utc=True).dt.tz_localize(None),
                      "target":pd.to_numeric(d[y],errors="coerce")})
    if out.timestamp.isna().any() or not np.isfinite(out.target).all():
        raise BundleError("Horodatages ou valeurs invalides : nettoyer les données avant import.")
    out=out.sort_values("timestamp").reset_index(drop=True)
    if out.timestamp.duplicated().any(): raise BundleError("Horodatages dupliqués.")
    if len(out)<2: raise BundleError("Au moins deux observations sont requises.")
    if custom and not (out.timestamp.diff().dropna()==pd.Timedelta(hours=1)).all():
        raise BundleError("Pour la démo locale, la série doit être horaire et sans interruption.")
    return out

def load_bundle(raw: bytes, name: str) -> Bundle:
    if len(raw)>MAX_ARCHIVE: raise BundleError("Archive supérieure à 100 Mo.")
    try:
        z=zipfile.ZipFile(BytesIO(raw))
    except (zipfile.BadZipFile,OSError) as e: raise BundleError("Archive ZIP illisible.") from e
    b=Bundle(name=name)
    with z:
        infos=z.infolist()
        if len(infos)>600 or sum(i.file_size for i in infos)>MAX_TOTAL:
            raise BundleError("Archive trop volumineuse après décompression.")
        names=[i.filename for i in infos]
        if len(names)!=len(set(names)):
            raise BundleError("Archive contenant des noms dupliqués.")
        for i in infos:
            p=PurePosixPath(i.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in i.filename:
                raise BundleError("Chemin interne ZIP non autorisé.")
            if i.file_size>MAX_MEMBER:
                raise BundleError("Un fichier interne est trop volumineux.")
        if not any(n.startswith("results/") for n in names):
            raise BundleError("Ce ZIP ne contient pas le dossier results/ attendu. Utilisez l'export Colab.")
        def optional_json(path):
            if path not in names: return {}
            try:
                v=json.loads(z.read(path))
                if not isinstance(v,dict): raise ValueError("objet JSON attendu")
                return v
            except (ValueError,UnicodeDecodeError,OSError) as e:
                b.notices.append(f"{path} illisible : {e}"); return {}
        b.config=optional_json("results/config.json")
        b.status=optional_json("results/status.json")
        b.provenance=optional_json("metadata/data_provenance.json") or b.config.get("data",{})
        if not isinstance(b.provenance,dict): b.provenance={}
        if "metadata/requirements_colab.txt" in names:
            b.requirements=z.read("metadata/requirements_colab.txt").decode("utf-8",errors="replace")
        for key in SCHEMAS:
            path=f"results/{key}.csv"
            if path in names:
                try: b.tables[key]=parse_table(key,z.read(path))
                except (BundleError,ValueError,pd.errors.ParserError,UnicodeDecodeError) as e:
                    b.notices.append(str(e))
        # Recovery for partial exports: notebook saves forecast CSVs independently.
        if b.table("predictions").empty:
            frames=[]
            for path in names:
                if path.startswith("results/pred_") and path.endswith(".csv"):
                    try:
                        frame=parse_table("predictions",z.read(path))
                        if not frame.empty: frames.append(frame)
                    except (BundleError,ValueError,pd.errors.ParserError) as e:
                        b.notices.append(f"{path} : {e}")
            if frames:
                b.tables["predictions"]=pd.concat(frames,ignore_index=True)
                b.notices.append("Prévisions récupérées des fichiers individuels ; classement apparié non reconstruit.")
        for d in DATASETS:
            path=f"data/{d}.csv"
            if path in names:
                try: b.datasets[d]=parse_series(z.read(path))
                except (ValueError,BundleError) as e: b.notices.append(f"{d} : {e}")
        for path in names:
            if path.startswith("figures/") and path.endswith(".png"):
                b.figures[PurePosixPath(path).name]=z.read(path)
    if not b.status: b.notices.append("status.json absent ou invalide : résultats non confirmés comme complets.")
    if b.table("benchmark_summary").empty: b.notices.append("Classement apparié absent ou vide.")
    return b

def subset(frame: pd.DataFrame, dataset=None,horizon=None, models=None) -> pd.DataFrame:
    d=frame.copy()
    if dataset is not None and "dataset" in d: d=d[d.dataset==dataset]
    if horizon is not None and "horizon" in d: d=d[d.horizon==horizon]
    if models is not None and "model" in d: d=d[d.model.isin(models)]
    return d

def pareto(frame: pd.DataFrame) -> pd.DataFrame:
    required=["MASE","latency_ms"]
    if not set(required)<=set(frame): return pd.DataFrame()
    g=frame.dropna(subset=required).copy()
    g=g[(g.latency_ms>0)&(g.MASE>=0)]
    a=g[required].to_numpy(float)
    g["pareto"]=[not np.any(np.all(a<=v,axis=1)&np.any(a<v,axis=1)) for v in a]
    return g

def local_seasonal_naive(series: pd.DataFrame, context: int, horizon: int, season: int=24):
    """Forecast after the last observed point. No future truth or benchmark score."""
    if context < season or len(series)<context:
        raise ValueError(f"Au moins {max(context,season)} observations sont nécessaires.")
    if not (series.timestamp.diff().dropna()==pd.Timedelta(hours=1)).all():
        raise ValueError("Série horaire régulière requise.")
    x=series.tail(context)
    values=np.resize(x.target.to_numpy(float)[-season:],horizon)
    time=pd.date_range(x.timestamp.iloc[-1]+pd.Timedelta(hours=1),periods=horizon,freq="h")
    return pd.DataFrame({"timestamp":time,"prediction":values})

def csv_bytes(d: pd.DataFrame) -> bytes:
    # Avoid untrusted spreadsheet formulas on textual columns exported from uploaded archives.
    out=d.copy()
    for c in out.select_dtypes(include=["object","string"]).columns:
        out[c]=out[c].map(lambda x: "'"+x if isinstance(x,str) and x.startswith(("=","+","-","@","\t","\r")) else x)
    return out.to_csv(index=False).encode("utf-8-sig")
