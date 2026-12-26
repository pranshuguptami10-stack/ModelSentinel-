import ast
import builtins
import importlib
from pathlib import Path
import runpy
import pytest
from fastapi.testclient import TestClient
from backend import main
from backend.database.repositories import LocalRepository
from backend.database.repositories import UnavailableSnowflakeRepository
from backend.monitoring.drift_detection import psi, numeric_drift, categorical_drift, _wasserstein_1d
from backend.monitoring.health_score import calculate_health
from backend.monitoring.performance import evaluate
from backend.services.diagnosis_service import diagnose
from fastapi import HTTPException

client=TestClient(main.app)

@pytest.fixture(autouse=True)
def isolate_application_storage(tmp_path,monkeypatch):
    monkeypatch.setattr(main,'repo',LocalRepository(tmp_path/'application-state.json'))
    monkeypatch.setattr(main,'repository_mode',lambda:'local')
    monkeypatch.setattr(main,'snowflake_configured',lambda:False)

def test_health_api():
    assert client.get('/api/health').json()['status']=='ok'

def test_snowflake_missing_credentials_is_clear():
    body=client.get('/api/snowflake/test').json()
    assert body['ok'] is False and body['mode']=='local'

def test_unconfigured_snowflake_mode_does_not_serve_local_models(monkeypatch):
    monkeypatch.setattr(main,'repo',UnavailableSnowflakeRepository())
    monkeypatch.setattr(main,'repository_mode',lambda:'snowflake_unconfigured')
    response=client.get('/api/models')
    assert response.status_code==503
    assert 'Local storage was not activated' in response.json()['detail']

def test_psi_and_drift_detect_shift():
    baseline=[i/999 for i in range(1000)]; shifted=[2+i/999 for i in range(1000)]
    assert psi(baseline,shifted)>0.25
    drift=numeric_drift(baseline,shifted,'amount')
    assert drift['severity'] in ('HIGH','CRITICAL')
    assert drift['ks_statistic']==1.0 and drift['ks_pvalue']<1e-5
    assert _wasserstein_1d([0,1],[2,3])==2.0

def test_categorical_drift_is_pure_python_and_detects_frequency_change():
    result=categorical_drift(['a']*50+['b']*50,['a']*100,'channel')
    assert result['chi_square']==100.0
    assert result['p_value']<1e-10
    assert result['severity']=='HIGH'

def test_performance_metrics_without_sklearn():
    result=evaluate([0,0,1,1],[0,1,1,0],[.1,.4,.8,.2])
    assert result['confusion_matrix']==[[1,1],[1,1]]
    assert result['roc_auc']==.75
    assert result['pr_auc']==.8333333333333333

def test_application_has_no_eager_optional_ml_imports():
    source=Path(main.__file__).read_text(encoding='utf-8')
    tree=ast.parse(source)
    eager=[]
    for node in tree.body:
        if isinstance(node,ast.Import): eager.extend(x.name for x in node.names)
        elif isinstance(node,ast.ImportFrom) and node.module: eager.append(node.module)
    assert not any(name.startswith(('sklearn','xgboost','scipy')) for name in eager)

def test_fastapi_startup_survives_optional_ml_import_blocks(monkeypatch):
    original=builtins.__import__
    def blocked(name,*args,**kwargs):
        if name.startswith(('sklearn','xgboost')): raise ImportError('Application Control blocked native module')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',blocked)
    namespace=runpy.run_path(str(Path(main.__file__)),run_name='modelsentinel_blocked_import_probe')
    probe_client=TestClient(namespace['app'])
    assert probe_client.get('/api/health').status_code==200

def test_dependency_endpoint_reports_blocked_ml_import(monkeypatch):
    original=importlib.import_module
    def blocked(name,*args,**kwargs):
        if name.startswith('sklearn'): raise ImportError('Application Control blocked native module')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(main.importlib,'import_module',blocked)
    response=client.get('/api/system/dependencies')
    assert response.status_code==200
    body=response.json()
    assert {'numpy','pandas','scikit_learn','xgboost','snowflake','application_mode','ml_engine_available'}<=set(body)
    assert body['numpy']['available'] and body['pandas']['available']
    assert body['scikit_learn']['available'] is False
    assert body['ml_engine_available'] is False
    assert 'Application Control blocked' in body['scikit_learn']['error']

def test_training_returns_clear_503_when_ml_is_blocked(monkeypatch):
    original=importlib.import_module
    def blocked(name,*args,**kwargs):
        if name.startswith('sklearn'): raise ImportError('Application Control blocked native module')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(main.importlib,'import_module',blocked)
    assert client.get('/api/health').status_code==200
    before=len(main.repo.all('models'))
    response=client.post('/api/models/train')
    assert response.status_code==503
    assert 'Training and inference are disabled' in response.json()['detail']
    assert len(main.repo.all('models'))==before

def test_health_marks_performance_unknown():
    result=calculate_health(drift=.25)
    assert 0 <= result['score'] <= 100
    assert result['performance_status']=='unknown'
    assert result['factors']['performance'] is None
    assert result['factors']['data_quality'] is None
    assert result['factors']['availability'] is None

def test_rule_based_diagnosis_uses_evidence():
    result=diagnose({'drift':[{'feature':'amount','psi':.4,'ks_pvalue':.001,'severity':'HIGH'}]})
    assert result['provider']=='rule-based'
    assert 'amount' in result['affected_features']

def test_data_validation_rejects_missing_target():
    import pandas as pd
    try:
        main.build_training(pd.DataFrame({'amount':[1,2,3]}),'Class','bad')
    except HTTPException as exc:
        assert exc.status_code==422
    else:
        raise AssertionError('missing target should be rejected')

def test_model_comparison_api(tmp_path,monkeypatch):
    monkeypatch.setattr(main.repo,'path',tmp_path/'store.json')
    main.repo.path.write_text('{"models":[],"alerts":[],"predictions":[],"investigations":[],"metrics":[],"versions":[]}')
    a={'id':'test-incumbent','name':'incumbent','version':'1','comparison_context':'same','metrics':{'precision':.8,'recall':.7,'f1':.74,'roc_auc':.8,'pr_auc':.4}}
    b={'id':'test-candidate','name':'candidate','version':'2','comparison_context':'same','metrics':{'precision':.85,'recall':.75,'f1':.8,'roc_auc':.84,'pr_auc':.5}}
    main.repo.save('models',a); main.repo.save('models',b)
    result=client.post('/api/models/test-incumbent/compare',json={'candidate_id':'test-candidate'})
    assert result.status_code==200
    assert result.json()['promotion_recommended'] is True
    assert result.json()['approval_required'] is True
    decision=client.post('/api/models/test-incumbent/decision',json={'candidate_id':'test-candidate','decision':'promote'})
    assert decision.status_code==200
    assert decision.json()['candidate']['deployment_status']=='active'
    assert decision.json()['incumbent']['deployment_status']=='superseded'

def test_demo_training_and_prediction(tmp_path,monkeypatch):
    if not main._probe_import('sklearn.ensemble','RandomForestClassifier')['available']:
        pytest.skip('scikit-learn native runtime is unavailable in this environment')
    original_path=main.repo.path
    monkeypatch.setattr(main,'MODEL_DIR',tmp_path/'models')
    main.MODEL_DIR.mkdir()
    main.repo.path=tmp_path/'store.json'
    main.repo.path.write_text('{"models":[],"alerts":[],"predictions":[],"investigations":[],"metrics":[],"versions":[]}')
    try:
        model=main.build_training_demo()
        assert model['demo_simulated'] is True
        assert model['metrics']['pr_auc'] is not None
        pred=client.post('/api/predictions',params={'model_id':model['id']},json={'records':[{k:v[0] for k,v in model['reference'].items()}]})
        assert pred.status_code==200 and len(pred.json()['items'])==1
    finally:
        main.repo.path=original_path

