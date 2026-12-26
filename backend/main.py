from __future__ import annotations
import json, uuid, io, os, importlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from backend.config import CORTEX_ENABLED, DATA_DIR, MODEL_DIR, STORAGE_BACKEND, snowflake_configured
from backend.database.repositories import get_repository, repository_mode, SnowflakeConfigurationError
from backend.monitoring.drift_detection import PSI_THRESHOLDS, compare_frame, numeric_drift
from backend.monitoring.health_score import calculate_health
from backend.monitoring.performance import evaluate
from backend.services.diagnosis_service import diagnose

app=FastAPI(title="ModelSentinel API", version="1.0.0", description="AI model reliability monitoring and investigation")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173","http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])
@app.exception_handler(SnowflakeConfigurationError)
async def snowflake_configuration_error(_,exc): return JSONResponse(status_code=503,content={"detail":str(exc)})
repo=get_repository(); MODEL_DIR.mkdir(parents=True,exist_ok=True)
def now(): return datetime.now(timezone.utc).isoformat()
def uid(): return str(uuid.uuid4())
def artifact(mid): return MODEL_DIR/(mid+".joblib")
ML_UNAVAILABLE_MESSAGE="The scikit-learn ML engine is unavailable because its required modules could not be loaded. Training and inference are disabled until an administrator-approved Python environment is used."

def _probe_import(module_name,symbol=None):
    try:
        module=importlib.import_module(module_name)
        if symbol and not hasattr(module,symbol): raise ImportError(f"{symbol} is missing from {module_name}")
        return {"available":True,"error":None}
    except Exception as exc:
        return {"available":False,"error":f"{type(exc).__name__}: {exc}"[:500]}

def dependency_report():
    numpy_status=_probe_import("numpy"); pandas_status=_probe_import("pandas")
    forest_status=_probe_import("sklearn.ensemble","RandomForestClassifier")
    split_status=_probe_import("sklearn.model_selection","train_test_split")
    sklearn_available=forest_status["available"] and split_status["available"]
    snowflake={"configured":snowflake_configured(),"connected":False,"schema_ready":False,"ok":False,"error":None}
    if snowflake["configured"]:
        try:
            from backend.database.snowflake_connection import health_check
            status=health_check(); snowflake.update({"connected":status.get("connected",False),"schema_ready":status.get("schema_ready",False),"ok":status.get("ok",False),"missing_tables":status.get("missing_tables",[])})
        except Exception as exc:
            snowflake["error"]=f"Connection check failed ({type(exc).__name__}); details withheld."
    else:
        snowflake["schema_ready"]=False; snowflake["error"]="Credentials are not configured" if repository_mode()=="local" else "Snowflake storage is selected or credentials are partially present; configuration is incomplete."
    return {"numpy":numpy_status,"pandas":pandas_status,"scikit_learn":{"available":sklearn_available,"error":None if sklearn_available else forest_status["error"] or split_status["error"],"components":{"random_forest":forest_status,"stratified_split":split_status}},"xgboost":_probe_import("xgboost","XGBClassifier"),"snowflake":snowflake,"application_mode":repository_mode(),"ml_engine_available":sklearn_available}

def load_ml_components():
    try:
        forest=importlib.import_module("sklearn.ensemble").RandomForestClassifier
        splitter=importlib.import_module("sklearn.model_selection").train_test_split
        return forest,splitter
    except (ImportError,OSError) as exc:
        raise HTTPException(503,ML_UNAVAILABLE_MESSAGE+f" Loader detail: {type(exc).__name__}: {exc}") from exc

def synthetic_fraud_dataset(n_samples,n_features,seed,fraud_rate=.035,shifted=False):
    """Seeded labelled example generation; the classifier is still trained and evaluated normally."""
    rng=np.random.default_rng(seed); x=rng.normal(0,1,(n_samples,n_features)); y=(rng.random(n_samples)<fraud_rate).astype(int)
    x[y==1,0]+=2.2
    if n_features>1: x[y==1,1]+=1.1
    if shifted: x[:,0]+=2.4
    return x,y

def model_for(mid):
    m=repo.get("models",mid)
    if not m: raise HTTPException(404,"Model not found")
    if not artifact(mid).exists(): raise HTTPException(409,"Model artifact is unavailable")
    try: return m,joblib.load(artifact(mid))
    except (ImportError,OSError) as exc: raise HTTPException(503,ML_UNAVAILABLE_MESSAGE+f" Loader detail: {type(exc).__name__}: {exc}") from exc
class Register(BaseModel): name:str; model_type:str="classification"; framework:str="scikit-learn"; description:str=""; version:str="1.0.0"
class PredictionBatch(BaseModel): records:list[dict[str,Any]]=Field(min_length=1,max_length=10000); actual_labels:list[int]|None=None
class DriftRequest(BaseModel): records:list[dict[str,Any]]|None=None
class DiagnosisRequest(BaseModel): evidence:dict[str,Any]|None=None
class LabelRecord(BaseModel): prediction_id:str; actual_label:int=Field(ge=0,le=1)
class LabelUpdate(BaseModel): labels:list[LabelRecord]=Field(min_length=1,max_length=10000)
class ModelDecision(BaseModel): candidate_id:str; decision:str

@app.get("/api/health")
def health(): return {"status":"ok","mode":repository_mode(),"demo_mode":True,"time":now()}
@app.get("/api/snowflake/test")
def snowflake_test():
    if not snowflake_configured():
        mode=repository_mode()
        message="Snowflake credentials are not configured; local JSON persistence is active." if mode=="local" else "Snowflake storage is selected or credentials are partially present. Complete backend/.env; local fallback is disabled."
        return {"configured":False,"connected":False,"schema_ready":False,"ok":False,"mode":mode,"message":message}
    try:
        from backend.database.snowflake_connection import health_check
        return {"configured":True,"mode":repository_mode(),**health_check()}
    except Exception as exc: return {"configured":True,"connected":False,"schema_ready":False,"ok":False,"mode":repository_mode(),"message":f"Snowflake connection check failed ({type(exc).__name__}). Verify credentials, role, warehouse, database, schema and network."}
@app.get("/api/settings")
def settings():
    weights={name.lower().replace("health_weight_",""):float(os.getenv(name,default)) for name,default in (("HEALTH_WEIGHT_DATA_DRIFT","0.25"),("HEALTH_WEIGHT_PREDICTION_DRIFT","0.15"),("HEALTH_WEIGHT_DATA_QUALITY","0.20"),("HEALTH_WEIGHT_AVAILABILITY","0.10"),("HEALTH_WEIGHT_PERFORMANCE","0.30"))}
    return {"mode":repository_mode(),"drift_thresholds":PSI_THRESHOLDS,"health_weights":weights,"cortex_enabled":CORTEX_ENABLED}
@app.get("/api/system/dependencies")
def system_dependencies(): return dependency_report()

@app.get("/api/models")
def models(): return {"items":repo.all("models"),"mode":repository_mode()}
@app.post("/api/models/register")
def register(body:Register):
    model={"id":uid(),"name":body.name,"version":body.version,"type":body.model_type,"framework":body.framework,"description":body.description,"created_at":now(),"status":"registered","health_score":None,"metrics":{},"reference":{},"features":[]}
    repo.save("models",model); return model
@app.get("/api/models/{model_id}")
def get_model(model_id:str):
    m=repo.get("models",model_id)
    if not m: raise HTTPException(404,"Model not found")
    return m

def build_training(df:pd.DataFrame,target:str,name:str,description:str="",seed:int=42,save_model:bool=True,candidate:bool=False):
    if target not in df: raise HTTPException(422,f"Target column '{target}' was not found")
    df=df.dropna(subset=[target]).copy(); y=df.pop(target)
    if len(df)<30: raise HTTPException(422,"Provide at least 30 labelled rows")
    if y.nunique()!=2: raise HTTPException(422,"Initial fraud demo supports binary classification")
    label_values=sorted(y.unique(),key=str); label_mapping={"negative":str(label_values[0]),"positive":str(label_values[-1])}; y=(y==label_values[-1]).astype(int)
    # Exclude identifiers and reject unsupported feature data explicitly.
    df=df.select_dtypes(include=[np.number]).replace([np.inf,-np.inf],np.nan)
    if df.empty: raise HTTPException(422,"CSV requires at least one numeric feature")
    medians=df.median().fillna(0)
    df=df.fillna(medians).fillna(0)
    RandomForestClassifier,train_test_split=load_ml_components()
    try: Xtr,Xte,ytr,yte=train_test_split(df,y,test_size=.25,random_state=seed,stratify=y)
    except ValueError as e: raise HTTPException(422,f"Unable to stratify data: {e}")
    try:
        model=RandomForestClassifier(n_estimators=160,class_weight="balanced_subsample",min_samples_leaf=2,n_jobs=-1,random_state=seed)
        model.fit(Xtr,ytr); prob=model.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
    except (ImportError,OSError) as exc:
        raise HTTPException(503,ML_UNAVAILABLE_MESSAGE+f" Runtime detail: {type(exc).__name__}: {exc}") from exc
    metrics=evaluate((yte==sorted(y.unique())[-1]).astype(int),pred,prob)
    mid=uid(); version="1.0.0"; path=artifact(mid)
    if save_model: joblib.dump({"model":model,"columns":list(df.columns),"medians":medians.to_dict(),"positive_label":sorted(y.unique())[-1]},path)
    ref={c:df[c].sample(min(len(df),3000),random_state=seed).astype(float).tolist() for c in df.columns}
    record={"id":mid,"name":name,"version":version,"type":"fraud classification","framework":"scikit-learn RandomForestClassifier","description":description,"created_at":now(),"status":"healthy","deployment_status":"candidate" if candidate else "active","metrics":metrics,"health_score":calculate_health(performance_drop=None)["score"],"reference":ref,"reference_probabilities":prob[:min(len(prob),3000)].astype(float).tolist(),"features":list(df.columns),"target":target,"class_mapping":label_mapping,"class_balance":{str(k):int(v) for k,v in y.value_counts().items()},"validation_rows":len(yte),"artifact":str(path.name),"demo_simulated":description.startswith("Simulated")}
    repo.save("models",record); repo.save("metrics",{"id":uid(),"model_id":mid,"created_at":now(),**metrics,"health_score":record["health_score"]})
    repo.save("versions",{"id":uid(),"model_id":mid,"name":version,"metrics":metrics,"created_at":now()})
    return record

@app.post("/api/models/train")
async def train(file:UploadFile|None=File(default=None), target:str=Form(default="Class"), model_name:str=Form(default="Fraud Risk Classifier")):
    if file:
        try: df=pd.read_csv(io.BytesIO(await file.read()))
        except Exception as e: raise HTTPException(422,f"CSV could not be read: {e}")
        return build_training(df,target,model_name)
    # Reproducible synthetic demonstration, explicitly identified as simulated.
    x,y=synthetic_fraud_dataset(2400,12,42)
    df=pd.DataFrame(x,columns=[f"transaction_feature_{i+1}" for i in range(x.shape[1])]); df["fraud"]=y
    return build_training(df,"fraud",model_name,"Simulated demonstration data; not production or Kaggle data.")

@app.post("/api/demo/run")
def demo_run():
    m=build_training_demo()
    x,_=synthetic_fraud_dataset(280,len(m["features"]),2026,.07,shifted=True)
    shifted=pd.DataFrame(x,columns=m["features"])
    shifted[m["features"][0]]=shifted[m["features"][0]]+2.4
    records=shifted.to_dict(orient="records")
    predictions=predict(PredictionBatch(records=records),m["id"])
    drift=drift_for(m["id"],records)
    report=diagnose({"model":{"name":m["name"],"baseline_metrics":m["metrics"]},"drift":drift["features"],"prediction_drift":drift["prediction_drift"]})
    investigation={"id":uid(),"model_id":m["id"],"issue_type":"simulated input drift","root_cause":"; ".join(report["possible_root_causes"]),"recommendation":"; ".join(report["recommendations"]),"status":"open","created_at":now(),"report":report}
    repo.save("investigations",investigation)
    return {"model":m,"prediction_count":predictions["count"],"drift":drift,"diagnosis":report,"simulated":True}

def build_training_demo():
    x,y=synthetic_fraud_dataset(2400,12,42)
    df=pd.DataFrame(x,columns=[f"transaction_feature_{i+1}" for i in range(x.shape[1])]); df["fraud"]=y
    return build_training(df,"fraud","Fraud Risk Classifier","Simulated demonstration data; not production or Kaggle data.")

@app.post("/api/predictions")
def predict(body:PredictionBatch,model_id:str):
    if body.actual_labels is not None and len(body.actual_labels)!=len(body.records): raise HTTPException(422,"actual_labels must have one binary label per input record")
    m,bundle=model_for(model_id); estimator=bundle["model"]; cols=bundle["columns"]
    frame=pd.DataFrame(body.records).reindex(columns=cols)
    if frame.isna().all(axis=None): raise HTTPException(422,"No compatible model feature columns were provided")
    frame=frame.apply(pd.to_numeric,errors="coerce"); frame=frame.fillna(pd.Series(bundle["medians"]))
    try: probs=estimator.predict_proba(frame)[:,1]
    except (ImportError,OSError) as exc: raise HTTPException(503,ML_UNAVAILABLE_MESSAGE+f" Runtime detail: {type(exc).__name__}: {exc}") from exc
    labels=(probs>=.5).astype(int); output=[]
    for i,row in enumerate(body.records):
        p={"id":uid(),"model_id":model_id,"version":m["version"],"input":row,"predicted_label":int(labels[i]),"probability":float(probs[i]),"actual_label":body.actual_labels[i] if body.actual_labels and i<len(body.actual_labels) else None,"created_at":now()}; repo.save("predictions",p); output.append(p)
    return {"items":output,"count":len(output),"threshold":.5,"mode":repository_mode()}

@app.post("/api/predictions/labels")
def attach_labels(body:LabelUpdate):
    all_logs=repo.all("predictions"); by_id={x["id"]:x for x in all_logs}; updated=[]
    for label in body.labels:
        p=by_id.get(label.prediction_id)
        if not p: raise HTTPException(404,f"Prediction {label.prediction_id} was not found")
        p["actual_label"]=label.actual_label; repo.replace("predictions",p["id"],p); updated.append(p)
    return {"updated":len(updated),"items":updated}

def drift_for(mid,records=None,persist=True):
    m=repo.get("models",mid)
    if not m: raise HTTPException(404,"Model not found")
    if records is None:
        logs=[p for p in repo.all("predictions") if p["model_id"]==mid]
        records=[p["input"] for p in logs]
    if not records: return {"model_id":mid,"features":[],"prediction_drift":None,"message":"No predictions yet; submit records to establish a current window."}
    current=pd.DataFrame(records); ref=m.get("reference",{})
    numeric={c:current[c].dropna().astype(float).tolist() for c in current.select_dtypes(include=[np.number]).columns}
    out=compare_frame(ref,numeric)
    model_logs=[p for p in repo.all("predictions") if p["model_id"]==mid]
    probs=[p["probability"] for p in model_logs]
    pdift=numeric_drift(m.get("reference_probabilities",[]),probs,"predicted_probability") if probs and m.get("reference_probabilities") else None
    maxpsi=max([x.get("psi",0) for x in out] or [0]); h=calculate_health(drift=maxpsi,prediction_drift=(pdift or {}).get("psi",0))
    if persist:
        m["health_score"]=h["score"]; m["status"]="healthy" if h["score"]>=80 else "degraded" if h["score"]>=50 else "critical"; repo.replace("models",mid,m)
    severity={"LOW":"LOW","MEDIUM":"MEDIUM","HIGH":"HIGH","CRITICAL":"CRITICAL"}
    created=[]
    for x in out:
        if x.get("severity")!="LOW":
            recent=next((a for a in reversed(repo.all("alerts")) if a.get("model_id")==mid and a.get("feature_name")==x["feature"] and a.get("status")=="open" and (datetime.now(timezone.utc)-datetime.fromisoformat(a["created_at"])).total_seconds()<3600),None)
            if not recent and persist:
                a={"id":uid(),"model_id":mid,"feature_name":x["feature"],"drift_score":x.get("psi",x.get("max_frequency_delta",0)),"method":x.get("method"),"severity":severity[x["severity"]],"description":f"Feature distribution shift detected for {x['feature']}.","created_at":now(),"status":"open"}; repo.save("alerts",a); created.append(a)
    if persist: repo.save("metrics",{"id":uid(),"model_id":mid,"created_at":now(),"health_score":h["score"]})
    return {"model_id":mid,"features":out,"prediction_drift":pdift,"prediction_distribution":{"baseline_positive_rate":m.get("metrics",{}).get("positive_rate"),"current_positive_rate":sum(p["predicted_label"]==1 for p in model_logs)/len(model_logs) if model_logs else None,"volume":len(model_logs)},"health":h,"alerts_created":created,"window_size":len(records)}

@app.post("/api/drift/analyze")
def analyze(body:DriftRequest,model_id:str): return drift_for(model_id,body.records)
@app.get("/api/drift/{model_id}")
def get_drift(model_id:str): return {"items":[a for a in repo.all("alerts") if a["model_id"]==model_id],"analysis":drift_for(model_id,persist=False)}
@app.get("/api/monitoring/overview")
def overview():
    ms=repo.all("models"); alerts=repo.all("alerts"); scores=[m.get("health_score") for m in ms if m.get("health_score") is not None]
    return {"mode":repository_mode(),"demo_mode":any(m.get("demo_simulated") for m in ms),"total_models":len(ms),"healthy_models":sum((m.get("health_score") or 0)>=80 for m in ms),"degraded_models":sum(50<=(m.get("health_score") or 0)<80 for m in ms),"critical_alerts":sum(a["severity"]=="CRITICAL" and a.get("status")=="open" for a in alerts),"average_health":round(float(np.mean(scores)),1) if scores else None,"models":ms,"recent_alerts":sorted(alerts,key=lambda x:x["created_at"],reverse=True)[:8],"health_history":repo.all("metrics")[-30:]}
@app.get("/api/monitoring/{model_id}")
def monitoring(model_id:str):
    m=repo.get("models",model_id)
    if not m: raise HTTPException(404,"Model not found")
    logs=[p for p in repo.all("predictions") if p["model_id"]==model_id]
    labelled=[p for p in logs if p.get("actual_label") is not None]
    observed=evaluate([int(x["actual_label"]) for x in labelled],[x["predicted_label"] for x in labelled],[x["probability"] for x in labelled]) if len(labelled)>=2 and len({x["actual_label"] for x in labelled})>1 else None
    degradation=None
    performance_event=None
    if observed:
        baseline=m.get("metrics",{}); degradation={k:round(observed[k]-(baseline.get(k) or 0),5) for k in ("precision","recall","f1","pr_auc")}
        # Operational trigger is configurable in a production deployment; this MVP uses a visible 10 pp recall drop and a minimum of 30 labels.
        if len(labelled)>=30 and degradation["recall"]<=-.10:
            performance_event={"severity":"HIGH" if degradation["recall"]<=-.2 else "MEDIUM","recall_drop":-degradation["recall"],"sample_size":len(labelled),"threshold":.10,"message":"Observed recall is at least 10 percentage points below baseline; validate label representativeness before recovery action."}
            recent=next((a for a in reversed(repo.all("alerts")) if a.get("model_id")==model_id and a.get("feature_name")=="measured performance" and a.get("status")=="open" and (datetime.now(timezone.utc)-datetime.fromisoformat(a["created_at"])).total_seconds()<3600),None)
            if not recent:
                repo.save("alerts",{"id":uid(),"model_id":model_id,"feature_name":"measured performance","drift_score":-degradation["recall"],"method":"labelled recall vs baseline","severity":performance_event["severity"],"description":performance_event["message"],"created_at":now(),"status":"open"})
    perf_drop=max(0,-(degradation or {}).get("recall",0)) if observed else None
    drift_result=drift_for(model_id,persist=False)
    health_result=calculate_health(drift=max([x.get("psi",0) for x in drift_result["features"]] or [0]),performance_drop=perf_drop)
    return {"model":m,"metrics":m.get("metrics",{}),"current_labelled_metrics":observed,"performance_delta_vs_baseline":degradation,"performance_drift":performance_event,"performance_status":"measured" if observed else "unknown: add labels for at least two classes","health":health_result,"history":[x for x in repo.all("metrics") if x["model_id"]==model_id],"prediction_volume":len(logs),"labelled_volume":len(labelled),"drift":drift_result}
@app.get("/api/alerts")
def alerts(): return {"items":sorted(repo.all("alerts"),key=lambda x:x["created_at"],reverse=True)}
@app.get("/api/investigations")
def investigations(): return {"items":sorted(repo.all("investigations"),key=lambda x:x["created_at"],reverse=True)}
@app.post("/api/diagnosis/{model_id}")
def diagnosis(model_id:str,body:DiagnosisRequest|None=None):
    m=repo.get("models",model_id)
    if not m: raise HTTPException(404,"Model not found")
    evidence=body.evidence if body and body.evidence else {"model":{"name":m["name"],"metrics":m["metrics"]},"drift":drift_for(model_id)["features"],"alerts":[a for a in repo.all("alerts") if a["model_id"]==model_id][-10:]}
    result=diagnose(evidence); item={"id":uid(),"model_id":model_id,"issue_type":"drift investigation","root_cause":"; ".join(result["possible_root_causes"]),"recommendation":"; ".join(result["recommendations"]),"status":"open","created_at":now(),"report":result}; repo.save("investigations",item)
    return {**result,"investigation_id":item["id"]}
@app.post("/api/models/{model_id}/compare")
def compare(model_id:str,body:dict[str,Any]):
    inc=repo.get("models",model_id); cand=repo.get("models",body.get("candidate_id",""))
    if not inc or not cand: raise HTTPException(404,"Incumbent or candidate model not found")
    if not inc.get("comparison_context") or inc.get("comparison_context")!=cand.get("comparison_context"):
        raise HTTPException(409,"Candidates must be scored on the same holdout. Use the incumbent retrain workflow with labelled CSV data.")
    a=inc.get("comparison_metrics",inc.get("metrics",{})); b=cand.get("comparison_metrics",cand.get("metrics",{})); delta={k:round((b.get(k) or 0)-(a.get(k) or 0),5) for k in ("precision","recall","f1","roc_auc","pr_auc")}
    promote=delta["pr_auc"]>0 and delta["recall"]>=0 and delta["precision"]>=-0.02
    return {"incumbent":{"id":inc["id"],"name":inc["name"],"metrics":a},"candidate":{"id":cand["id"],"name":cand["name"],"metrics":b},"delta":delta,"recommendation":"Candidate merits human review" if promote else "Keep incumbent; candidate has not demonstrated a balanced improvement","promotion_recommended":promote,"approval_required":True}
@app.post("/api/models/{model_id}/retrain")
async def retrain(model_id:str,file:UploadFile=File(...),target:str=Form(default="Class")):
    inc=repo.get("models",model_id)
    if not inc: raise HTTPException(404,"Model not found")
    try: df=pd.read_csv(io.BytesIO(await file.read()))
    except Exception as e: raise HTTPException(422,f"CSV could not be read: {e}")
    try: incumbent_bundle=joblib.load(artifact(model_id))
    except (ImportError,OSError) as exc: raise HTTPException(503,ML_UNAVAILABLE_MESSAGE+f" Loader detail: {type(exc).__name__}: {exc}") from exc
    _,train_test_split=load_ml_components(); cols=incumbent_bundle["columns"]
    if target not in df: raise HTTPException(422,f"Target column '{target}' was not found")
    if set(cols)-set(df.columns): raise HTTPException(422,"Candidate dataset must include every incumbent model feature for a shared holdout comparison")
    df=df[cols+[target]]
    candidate=build_training(df,target,inc["name"]+" candidate","Candidate trained on supplied labelled data.",candidate=True)
    # Recreate the deterministic holdout used by build_training so both estimators are scored on identical examples.
    clean=df.dropna(subset=[target]).copy(); y=clean.pop(target); X=clean.select_dtypes(include=[np.number]).replace([np.inf,-np.inf],np.nan)
    X=X.fillna(X.median()).fillna(0); _,Xte,_,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    positive=sorted(y.unique())[-1]; actual=(yte==positive).astype(int)
    try: candidate_bundle=joblib.load(artifact(candidate["id"]))
    except (ImportError,OSError) as exc: raise HTTPException(503,ML_UNAVAILABLE_MESSAGE+f" Loader detail: {type(exc).__name__}: {exc}") from exc
    candidate_metrics=evaluate(actual,(candidate_bundle["model"].predict_proba(Xte)[:,1]>=.5).astype(int),candidate_bundle["model"].predict_proba(Xte)[:,1])
    incumbent_prob=incumbent_bundle["model"].predict_proba(Xte[cols])[:,1]
    incumbent_metrics=evaluate(actual,(incumbent_prob>=.5).astype(int),incumbent_prob)
    context=uid(); candidate["metrics"]=candidate_metrics; candidate["comparison_metrics"]=candidate_metrics; candidate["comparison_context"]=context
    repo.replace("models",candidate["id"],candidate)
    inc["comparison_metrics"]=incumbent_metrics; inc["comparison_context"]=context; repo.replace("models",inc["id"],inc)
    for metric in repo.all("metrics"):
        if metric.get("model_id")==candidate["id"]:
            metric.update(candidate_metrics); repo.replace("metrics",metric["id"],metric); break
    comparison=compare(model_id,{"candidate_id":candidate["id"]})
    comparison["incumbent"]["metrics"]=incumbent_metrics
    comparison["evaluation_note"]="Incumbent and candidate were scored on the same stratified holdout from the supplied labelled data."
    return {"candidate":candidate,"comparison":comparison}

@app.post("/api/models/{model_id}/decision")
def model_decision(model_id:str,body:ModelDecision):
    if body.decision not in ("promote","reject"): raise HTTPException(422,"decision must be promote or reject")
    incumbent=repo.get("models",model_id); candidate=repo.get("models",body.candidate_id)
    if not incumbent or not candidate: raise HTTPException(404,"Incumbent or candidate model not found")
    if not incumbent.get("comparison_context") or incumbent.get("comparison_context")!=candidate.get("comparison_context"):
        raise HTTPException(409,"Decision requires an incumbent and candidate evaluated on the same holdout")
    if body.decision=="promote":
        candidate["deployment_status"]="active"; incumbent["deployment_status"]="superseded"
        message=f"Candidate {candidate['name']} explicitly approved and set active; prior incumbent marked superseded."
    else:
        candidate["deployment_status"]="rejected"; incumbent["deployment_status"]="active"
        message=f"Candidate {candidate['name']} rejected; incumbent remains active."
    repo.replace("models",candidate["id"],candidate); repo.replace("models",incumbent["id"],incumbent)
    audit={"id":uid(),"model_id":model_id,"issue_type":"model promotion decision","root_cause":"Human decision after shared-holdout comparison.","recommendation":message,"status":body.decision,"created_at":now(),"candidate_id":candidate["id"]}
    repo.save("investigations",audit)
    return {"decision":body.decision,"message":message,"incumbent":incumbent,"candidate":candidate,"audit_id":audit["id"]}
