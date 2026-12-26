"""Storage adapters. Local JSON is durable for single-user development; Snowflake is optional."""
import json, threading, re
from pathlib import Path
from backend.config import DATA_DIR, STORAGE_BACKEND, snowflake_configured, snowflake_credentials_present

class SnowflakeConfigurationError(RuntimeError): pass

class LocalRepository:
    def __init__(self, path: Path | None = None):
        self.path = path or DATA_DIR / "store.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        if not self.path.exists(): self._write(self._empty())
    @staticmethod
    def _empty(): return {k: [] for k in ("models", "alerts", "predictions", "investigations", "metrics", "versions")}
    def _read(self):
        try: return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError): return self._empty()
    def _write(self, data): self.path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    def all(self, table):
        with self.lock: return self._read().get(table, [])
    def save(self, table, item):
        with self.lock:
            data = self._read(); data.setdefault(table, []).append(item); self._write(data)
        return item
    def replace(self, table, item_id, item):
        with self.lock:
            data = self._read(); data[table] = [item if r.get("id") == item_id else r for r in data.get(table, [])]; self._write(data)
        return item
    def get(self, table, item_id): return next((x for x in self.all(table) if x.get("id") == item_id), None)

class SnowflakeRepository:
    """Snowflake-backed repository using a JSON VARIANT state table."""
    def __init__(self):
        from backend.config import SNOWFLAKE
        db, schema = SNOWFLAKE['DATABASE'], SNOWFLAKE['SCHEMA']
        if not re.fullmatch(r'[A-Za-z0-9_]+',db) or not re.fullmatch(r'[A-Za-z0-9_]+',schema):
            raise RuntimeError('Snowflake database and schema must be simple identifiers')
        self.table=f'"{db}"."{schema}"."APP_STATE"'
        self.lock=threading.RLock()
    def _ensure(self,cur): cur.execute(f"CREATE TABLE IF NOT EXISTS {self.table} (COLLECTION VARCHAR NOT NULL, ITEM_ID VARCHAR NOT NULL, PAYLOAD VARIANT NOT NULL, UPDATED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(), PRIMARY KEY (COLLECTION, ITEM_ID))")
    def all(self,table):
        from backend.database.snowflake_connection import connection
        with connection() as conn:
            cur=conn.cursor()
            try:
                self._ensure(cur); cur.execute(f"SELECT PAYLOAD FROM {self.table} WHERE COLLECTION=%s ORDER BY UPDATED_AT",(table,))
                return [json.loads(r[0]) if isinstance(r[0],str) else r[0] for r in cur.fetchall()]
            finally: cur.close()
    def get(self,table,item_id): return next((x for x in self.all(table) if x.get('id')==item_id),None)
    def save(self,table,item):
        from backend.database.snowflake_connection import connection
        with connection() as conn:
            cur=conn.cursor()
            try:
                self._ensure(cur); cur.execute(f"INSERT INTO {self.table} (COLLECTION,ITEM_ID,PAYLOAD) SELECT %s,%s,PARSE_JSON(%s) WHERE NOT EXISTS (SELECT 1 FROM {self.table} WHERE COLLECTION=%s AND ITEM_ID=%s)",(table,item['id'],json.dumps(item,allow_nan=False),table,item['id']))
                # Maintain the requested typed tables as queryable Snowflake projections.
                if table == 'models':
                    cur.execute("INSERT INTO MODEL_METADATA (MODEL_ID,MODEL_NAME,MODEL_VERSION,MODEL_TYPE,FRAMEWORK,DESCRIPTION) SELECT %s,%s,%s,%s,%s,%s WHERE NOT EXISTS (SELECT 1 FROM MODEL_METADATA WHERE MODEL_ID=%s)",(item['id'],item['name'],item['version'],item['type'],item['framework'],item.get('description',''),item['id']))
                elif table == 'metrics':
                    cur.execute("INSERT INTO MODEL_METRICS (METRIC_ID,MODEL_ID,ACCURACY,PRECISION_SCORE,RECALL_SCORE,F1_SCORE,ROC_AUC,PREDICTION_VOLUME,HEALTH_SCORE) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",(item['id'],item['model_id'],item.get('accuracy'),item.get('precision'),item.get('recall'),item.get('f1'),item.get('roc_auc'),item.get('prediction_volume',0),item.get('health_score')))
                elif table == 'alerts':
                    cur.execute("INSERT INTO DRIFT_ALERTS (ALERT_ID,MODEL_ID,FEATURE_NAME,DRIFT_SCORE,DRIFT_METHOD,SEVERITY,DESCRIPTION) VALUES (%s,%s,%s,%s,%s,%s,%s)",(item['id'],item['model_id'],item.get('feature_name','multiple'),item.get('drift_score',0),item.get('method','statistical'),item['severity'],item['description']))
                elif table == 'predictions':
                    cur.execute("INSERT INTO PREDICTION_LOGS (PREDICTION_ID,MODEL_ID,MODEL_VERSION,INPUT_FEATURES,PREDICTED_LABEL,PREDICTED_PROBABILITY,ACTUAL_LABEL) VALUES (%s,%s,%s,PARSE_JSON(%s),%s,%s,%s)",(item['id'],item['model_id'],item['version'],json.dumps(item['input'],allow_nan=False),str(item['predicted_label']),item['probability'],str(item['actual_label']) if item.get('actual_label') is not None else None))
                elif table == 'investigations':
                    cur.execute("INSERT INTO MODEL_INVESTIGATIONS (INVESTIGATION_ID,MODEL_ID,ISSUE_TYPE,ROOT_CAUSE,RECOMMENDATION,STATUS) VALUES (%s,%s,%s,%s,%s,%s)",(item['id'],item['model_id'],item.get('issue_type',''),item.get('root_cause',''),item.get('recommendation',''),item.get('status','open')))
                elif table == 'versions':
                    cur.execute("INSERT INTO MODEL_VERSIONS (VERSION_ID,MODEL_ID,VERSION_NAME,MODEL_METRICS,MODEL_PATH) VALUES (%s,%s,%s,PARSE_JSON(%s),%s)",(item['id'],item['model_id'],item['name'],json.dumps(item.get('metrics',{}),allow_nan=False),item.get('model_path','')))
            finally: cur.close()
        return item
    def replace(self,table,item_id,item):
        from backend.database.snowflake_connection import connection
        with connection() as conn:
            cur=conn.cursor()
            try:
                self._ensure(cur); cur.execute(f"UPDATE {self.table} SET PAYLOAD=PARSE_JSON(%s), UPDATED_AT=CURRENT_TIMESTAMP() WHERE COLLECTION=%s AND ITEM_ID=%s",(json.dumps(item,allow_nan=False),table,item_id))
            finally: cur.close()
        return item

local_repository = LocalRepository()
class UnavailableSnowflakeRepository:
    """Fail closed when Snowflake was selected or credentials were supplied but are incomplete."""
    def _unavailable(self):
        raise SnowflakeConfigurationError("Snowflake storage is selected but its configuration is incomplete. Local storage was not activated.")
    def all(self,table): self._unavailable()
    def get(self,table,item_id): self._unavailable()
    def save(self,table,item): self._unavailable()
    def replace(self,table,item_id,item): self._unavailable()

def repository_mode():
    if snowflake_configured(): return "snowflake"
    if STORAGE_BACKEND == "snowflake" or snowflake_credentials_present(): return "snowflake_unconfigured"
    return "local" if STORAGE_BACKEND == "local" else "invalid_storage_backend"

def get_repository():
    if snowflake_configured(): return SnowflakeRepository()
    if STORAGE_BACKEND == "snowflake" or snowflake_credentials_present(): return UnavailableSnowflakeRepository()
    if STORAGE_BACKEND == "local": return local_repository
    return UnavailableSnowflakeRepository()
