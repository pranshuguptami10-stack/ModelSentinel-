import json
from backend.config import CORTEX_ENABLED, CORTEX_MODEL

def diagnose(evidence):
    drift=evidence.get("drift",[]); high=[x for x in drift if x.get("severity") in ("HIGH","CRITICAL")]
    summary=(f"Observed statistically significant feature shifts in {len(high)} feature(s)." if high else "No high severity feature drift is present in the available monitoring window.")
    fallback={"summary":summary,"severity":"HIGH" if any(x.get("severity")=="CRITICAL" for x in high) else "MEDIUM" if high else "LOW","affected_features":[x["feature"] for x in high],"evidence":[f"{x['feature']}: PSI {x.get('psi')}, KS p={x.get('ks_pvalue')}" for x in high],"possible_root_causes":["Possible upstream population or instrumentation change; validate against source system release history." ] if high else [],"recommendations":["Review affected feature distributions and data pipeline changes.","Collect outcome labels and compare recall, precision and PR-AUC before changing the model."] if high else ["Continue monitoring and review performance once ground-truth labels are available."],"retraining_recommended":False,"rollback_recommended":False,"confidence":"medium" if high else "low","provider":"rule-based"}
    if not CORTEX_ENABLED: return fallback
    try:
        from backend.database.snowflake_connection import connection
        prompt=("Return only JSON with keys summary,severity,affected_features,evidence,possible_root_causes,recommendations,retraining_recommended,rollback_recommended,confidence. "
                "Use only supplied evidence. Causes are hypotheses. Do not invent measurements. Evidence: "+json.dumps(evidence,allow_nan=False))
        # Cortex model is allowlisted from env and prompt is bound as a parameter.
        with connection() as conn:
            cur=conn.cursor()
            try:
                cur.execute("SELECT AI_COMPLETE(%s, %s)",(CORTEX_MODEL,prompt)); raw=cur.fetchone()[0]
            finally: cur.close()
        parsed=json.loads(raw); required=set(fallback)-{"provider"}
        lists=("affected_features","evidence","possible_root_causes","recommendations")
        if not required.issubset(parsed) or parsed["severity"] not in ("LOW","MEDIUM","HIGH","CRITICAL"): return fallback
        if any(not isinstance(parsed.get(k),list) or any(not isinstance(v,str) for v in parsed[k]) for k in lists): return fallback
        if not isinstance(parsed.get("summary"),str) or not isinstance(parsed.get("retraining_recommended"),bool) or not isinstance(parsed.get("rollback_recommended"),bool): return fallback
        parsed["summary"]=parsed["summary"][:1000]
        for key in lists: parsed[key]=[v[:500] for v in parsed[key][:50]]
        parsed["provider"]="snowflake-cortex"; return parsed
    except Exception:
        return fallback
