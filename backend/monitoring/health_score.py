import os

def calculate_health(drift=0.0, prediction_drift=0.0, performance_drop=None, data_quality=None, availability=None):
    factors={"data_drift":max(0,min(100,100*drift)),"prediction_drift":max(0,min(100,100*prediction_drift)),"data_quality":None if data_quality is None else max(0,min(100,100*data_quality)),"availability":None if availability is None else max(0,min(100,100*availability))}
    defaults={"data_drift":.25,"prediction_drift":.15,"data_quality":.2,"availability":.1,"performance":.3}
    weights={key:float(os.getenv("HEALTH_WEIGHT_"+key.upper(),value)) for key,value in defaults.items()}
    if any(v<0 for v in weights.values()) or sum(weights.values())<=0: weights=defaults
    if performance_drop is not None:
        factors["performance"] = max(0,min(100,100*performance_drop))
    else: weights["performance"] = .3; factors["performance"] = None
    known=[k for k,v in factors.items() if v is not None]; known_weight=sum(weights[k] for k in known)
    score=round(sum((100-factors[k])*weights[k] for k in known)/known_weight,1)
    return {"score":score,"factors":factors,"known_factors":list(factors),"performance_status":"known" if performance_drop is not None else "unknown","explanation":"Heuristic composite for investigation; not a validated reliability metric."}
