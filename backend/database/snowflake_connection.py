"""Snowflake connectivity and parameterized persistence primitives."""
from contextlib import contextmanager
import logging
import re
from backend.config import SNOWFLAKE, snowflake_configured

logging.getLogger("snowflake.connector").setLevel(logging.CRITICAL)

class SnowflakeOperationError(RuntimeError): pass

def connect():
    if not snowflake_configured():
        raise RuntimeError("Snowflake credentials are not configured")
    try:
        import snowflake.connector
    except ImportError as exc:
        raise RuntimeError("Install backend requirements to use Snowflake") from exc
    args = {k.lower(): v for k, v in SNOWFLAKE.items() if v}
    return snowflake.connector.connect(**args, login_timeout=15, network_timeout=30)

@contextmanager
def connection():
    try: conn = connect()
    except Exception as exc: raise SnowflakeOperationError(f"Snowflake connection failed ({type(exc).__name__}); details withheld.") from None
    try:
        yield conn
    except Exception as exc:
        raise SnowflakeOperationError(f"Snowflake operation failed ({type(exc).__name__}); details withheld.") from None
    finally:
        try: conn.close()
        except Exception: pass

def health_check():
    if not re.fullmatch(r"[A-Za-z0-9_]+",SNOWFLAKE["DATABASE"]) or not re.fullmatch(r"[A-Za-z0-9_]+",SNOWFLAKE["SCHEMA"]):
        raise RuntimeError("Configured Snowflake database/schema must be simple identifiers")
    required=("MODEL_METADATA","MODEL_METRICS","DRIFT_ALERTS","PREDICTION_LOGS","MODEL_INVESTIGATIONS","MODEL_VERSIONS","APP_STATE")
    with connection() as conn:
        cur = conn.cursor()
        try:
            cur.execute("SELECT CURRENT_VERSION(), CURRENT_DATABASE(), CURRENT_SCHEMA()")
            row = cur.fetchone()
            db_match=(row[1] or "").upper()==SNOWFLAKE["DATABASE"].upper()
            schema_match=(row[2] or "").upper()==SNOWFLAKE["SCHEMA"].upper()
            placeholders=", ".join(["%s"]*len(required))
            cur.execute(f'SELECT TABLE_NAME FROM "{SNOWFLAKE["DATABASE"]}".INFORMATION_SCHEMA.TABLES WHERE TABLE_SCHEMA = %s AND TABLE_NAME IN ({placeholders})',(SNOWFLAKE["SCHEMA"].upper(),*required))
            existing={r[0].upper() for r in cur.fetchall()}
            missing=[name for name in required if name not in existing]
            schema_ready=db_match and schema_match and not missing
            ready=schema_ready
            message=None if ready else "Connection succeeded, but configured database/schema or required tables are incomplete. Run backend/database/schema.sql and verify the selected database and schema."
            return {"ok":ready,"connected":True,"schema_ready":schema_ready,"database_matches":db_match,"schema_matches":schema_match,"version":row[0],"database":row[1],"schema":row[2],"required_tables":list(required),"missing_tables":missing,"message":message}
        finally:
            cur.close()
