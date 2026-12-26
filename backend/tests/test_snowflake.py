from contextlib import contextmanager
from pathlib import Path
import pytest
from backend import config
from backend.database import repositories, snowflake_connection

class FakeCursor:
    def __init__(self,tables): self.tables=tables; self.row=None
    def execute(self,sql,params=None):
        if "CURRENT_VERSION" in sql: self.row=("test-version","MODELSENTINEL_DB","MONITORING")
    def fetchone(self): return self.row
    def fetchall(self): return [(name,) for name in self.tables]
    def close(self): pass

class FakeConnection:
    def __init__(self,tables): self.cursor_value=FakeCursor(tables)
    def cursor(self): return self.cursor_value

@pytest.fixture
def fake_snowflake(monkeypatch):
    required=("MODEL_METADATA","MODEL_METRICS","DRIFT_ALERTS","PREDICTION_LOGS","MODEL_INVESTIGATIONS","MODEL_VERSIONS","APP_STATE")
    monkeypatch.setattr(snowflake_connection,"SNOWFLAKE",{**snowflake_connection.SNOWFLAKE,"DATABASE":"MODELSENTINEL_DB","SCHEMA":"MONITORING"})
    @contextmanager
    def opened(): yield FakeConnection(required)
    monkeypatch.setattr(snowflake_connection,"connection",opened)
    return required

def test_env_example_has_all_config_variable_names():
    env_path=Path(config.__file__).resolve().parent/'.env.example'
    names={line.split('=',1)[0].strip() for line in env_path.read_text(encoding='utf-8').splitlines() if '=' in line and not line.lstrip().startswith('#')}
    required={'STORAGE_BACKEND','DATA_DIR','MODEL_DIR','SNOWFLAKE_ACCOUNT','SNOWFLAKE_USER','SNOWFLAKE_PASSWORD','SNOWFLAKE_WAREHOUSE','SNOWFLAKE_DATABASE','SNOWFLAKE_SCHEMA','SNOWFLAKE_ROLE','SNOWFLAKE_AUTHENTICATOR','CORTEX_ENABLED','CORTEX_MODEL','PSI_MEDIUM_THRESHOLD','PSI_HIGH_THRESHOLD','PSI_CRITICAL_THRESHOLD','HEALTH_WEIGHT_DATA_DRIFT','HEALTH_WEIGHT_PREDICTION_DRIFT','HEALTH_WEIGHT_DATA_QUALITY','HEALTH_WEIGHT_AVAILABILITY','HEALTH_WEIGHT_PERFORMANCE'}
    assert required<=names
    assert config.ENV_FILE==Path(config.__file__).resolve().parent/'.env'

def test_snowflake_health_check_verifies_database_schema_and_tables(fake_snowflake):
    status=snowflake_connection.health_check()
    assert status['connected'] and status['ok'] and status['schema_ready']
    assert status['database_matches'] and status['schema_matches']
    assert set(status['required_tables'])==set(fake_snowflake)

def test_snowflake_health_check_reports_missing_table(fake_snowflake,monkeypatch):
    @contextmanager
    def opened(): yield FakeConnection(set(fake_snowflake)-{'DRIFT_ALERTS'})
    monkeypatch.setattr(snowflake_connection,'connection',opened)
    status=snowflake_connection.health_check()
    assert status['connected'] and not status['ok']
    assert status['missing_tables']==['DRIFT_ALERTS']

def test_snowflake_selection_never_silently_uses_local(monkeypatch):
    monkeypatch.setattr(repositories,'STORAGE_BACKEND','snowflake')
    monkeypatch.setattr(repositories,'snowflake_configured',lambda:False)
    selected=repositories.get_repository()
    assert isinstance(selected,repositories.UnavailableSnowflakeRepository)
    assert repositories.repository_mode()=='snowflake_unconfigured'
    with pytest.raises(repositories.SnowflakeConfigurationError): selected.all('models')

def test_partial_snowflake_credentials_do_not_fall_back_to_local(monkeypatch):
    monkeypatch.setattr(repositories,'STORAGE_BACKEND','local')
    monkeypatch.setattr(repositories,'snowflake_configured',lambda:False)
    monkeypatch.setattr(repositories,'snowflake_credentials_present',lambda:True)
    assert isinstance(repositories.get_repository(),repositories.UnavailableSnowflakeRepository)

def test_valid_credentials_select_snowflake_even_if_local_was_requested(monkeypatch):
    monkeypatch.setattr(repositories,'STORAGE_BACKEND','local')
    monkeypatch.setattr(repositories,'snowflake_configured',lambda:True)
    assert isinstance(repositories.get_repository(),repositories.SnowflakeRepository)
    assert repositories.repository_mode()=='snowflake'

def test_example_placeholder_values_are_not_treated_as_credentials(monkeypatch):
    monkeypatch.setattr(config,'SNOWFLAKE',{'ACCOUNT':'your_account_identifier','USER':'your_user','PASSWORD':'your_password','WAREHOUSE':'your_warehouse','DATABASE':'MODELSENTINEL_DB','SCHEMA':'MONITORING','ROLE':'your_role','AUTHENTICATOR':''})
    assert not config.snowflake_configured()
    assert not config.snowflake_credentials_present()
