import csv
import io
import logging
from logging.handlers import RotatingFileHandler
import json
import os
import time
from pathlib import Path
from typing import Literal
from uuid import uuid4
from importlib import import_module

import mlflow
from mlflow import MlflowClient
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from tracing import configure_tracing
from drift_detection import detect_drift, MIN_BATCH_ROWS
from metrics import DRIFT_PERCENTAGE, DRIFT_STATUS
from metrics import observe_request, observe_batch, INFERENCE_TIME, REVIEWS, observe_performance
from performance_monitoring import evaluate_performance
from pydantic import BaseModel, Field, model_validator
from database import init_db, save_batch, get_history, get_batches, get_batch, save_feedback, delete_batch, clear_history

# --- Logging configuration (no extra dependency) ---
LOG_DIR = Path(__file__).resolve().parent / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger('crimpiq')
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    console = logging.StreamHandler()
    file_handler = RotatingFileHandler(LOG_DIR / 'app.log', maxBytes=5 * 1024 * 1024,
                                       backupCount=3, encoding='utf-8')
    for handler in (console, file_handler):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

app = FastAPI(title='CrimpIQ API', version='3.4.2')

@app.middleware('http')
async def log_requests(request: Request, call_next):
    # Do not count Prometheus scrapes as application traffic.
    if request.url.path == '/metrics':
        return await call_next(request)
    request_id = str(uuid4())
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        observe_request(request.method, getattr(request.scope.get('route'), 'path', 'unknown'), 500, time.perf_counter() - started)
        logger.exception('request_failed id=%s method=%s route=%s duration_ms=%.2f',
                         request_id, request.method, getattr(request.scope.get('route'), 'path', 'unknown'),
                         (time.perf_counter() - started) * 1000)
        raise
    observe_request(request.method, getattr(request.scope.get('route'), 'path', 'unknown'), response.status_code, time.perf_counter() - started)
    level = logging.ERROR if response.status_code >= 500 else (
        logging.WARNING if response.status_code >= 400 else logging.INFO)
    logger.log(level, 'request id=%s method=%s route=%s status=%s duration_ms=%.2f',
               request_id, request.method, getattr(request.scope.get('route'), 'path', 'unknown'),
               response.status_code, (time.perf_counter() - started) * 1000)
    response.headers['X-Request-ID'] = request_id
    return response

origins = os.getenv('CORS_ORIGINS', 'http://localhost:3000,http://127.0.0.1:3000')
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in origins.split(',') if o.strip()],
                   allow_credentials=False, allow_methods=['GET', 'POST', 'DELETE'], allow_headers=['*'])

# --- MLflow Model Registry ---
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000')
MODEL_NAME = 'CrimpingQualityModel'
MODEL_ALIAS = 'champion'

try:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_registry_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI,
                          registry_uri=MLFLOW_TRACKING_URI)

    # Resolve the alias once, then load that exact version for traceability.
    registered_version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    MODEL_URI = f'models:/{MODEL_NAME}/{registered_version.version}'
    # Resolve the native loader using the registered model metadata.
    model_metadata = mlflow.models.get_model_info(MODEL_URI)
    loader_module = model_metadata.flavors.get('python_function', {}).get('loader_module')

    # Allow only approved loaders from the trusted registry.
    allowed_loaders = {'mlflow.sklearn', 'mlflow.xgboost'}
    if loader_module not in allowed_loaders:
        raise RuntimeError(f'Unsupported model loader: {loader_module}')

    model = import_module(loader_module).load_model(MODEL_URI)
    MODEL_VERSION = f'{MODEL_NAME}:v{registered_version.version}'
except Exception:
    logger.critical('model_load_failed registry=%s model=%s alias=%s',
                    MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_ALIAS, exc_info=True)
    raise
CLASSES = {0: 'OK', 1: 'Missing Strands', 2: 'Crimped Insulation'}
CLASS_IDS = {label: idx for idx, label in CLASSES.items()}
FEATURES = [f'f{i}' for i in range(500)]
MAX_ROWS = 5000
MAX_FILE_SIZE = 32 * 1024 * 1024
if (not callable(getattr(model, 'predict_proba', None))
        or getattr(model, 'n_features_in_', None) != len(FEATURES)
        or set(getattr(model, 'classes_', [])) != set(CLASSES)):
    logger.critical('model_validation_failed')
    raise RuntimeError('Unexpected model interface, input or class mapping.')
logger.info('model_loaded version=%s loader=%s features=%s',
            MODEL_VERSION, loader_module, model.n_features_in_)
try:
    init_db()
except Exception:
    logger.critical('database_initialization_failed', exc_info=True)
    raise
logger.info('database_initialized')


@app.get('/metrics', include_in_schema=False)
def prometheus_metrics():
    return Response(content=generate_latest(), headers={'Content-Type': CONTENT_TYPE_LATEST})


@app.get('/')
@app.get('/health')
def health_check():
    return {'status': 'OK', 'model_loaded': True, 'features': int(model.n_features_in_),
            'model_version': MODEL_VERSION}


def read_csv(file):
    if not (file.filename or '').lower().endswith('.csv'):
        raise HTTPException(400, 'CSV file required.')
    try:
        content = file.file.read(MAX_FILE_SIZE + 1)
    finally:
        file.file.close()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(400, 'File is too large (maximum 32 MiB).')
    try:
        text = content.decode('utf-8-sig')
    except UnicodeDecodeError:
        raise HTTPException(400, 'Invalid CSV encoding. Use UTF-8.')
    reader = csv.DictReader(io.StringIO(text))
    headers = reader.fieldnames or []
    if not {'CrimpID', *FEATURES}.issubset(headers):
        raise HTTPException(400, 'CSV must contain CrimpID and f0 to f499.')
    if len(headers) != len(set(headers)):
        raise HTTPException(400, 'Duplicate column names.')
    signals, ids, actuals, seen = [], [], [], set()
    for row in reader:
        if len(signals) >= MAX_ROWS:
            raise HTTPException(400, 'Maximum 5000 operations.')
        try:
            crimp_id = row['CrimpID'].strip()
            if not crimp_id or crimp_id in seen:
                raise ValueError('Invalid or duplicate CrimpID.')
            if None in row:
                raise ValueError('Unexpected extra columns.')
            signal = [float(row[feature]) for feature in FEATURES]
            if not np.isfinite(signal).all():
                raise ValueError('Invalid force values.')
            actual = row.get('actual_class_id')
            actual = int(actual) if actual is not None and actual.strip() else None
            if actual is not None and actual not in CLASSES:
                raise ValueError('Invalid actual class.')
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise HTTPException(400, f'Invalid CSV row {reader.line_num}: {exc}') from exc
        seen.add(crimp_id)
        ids.append(crimp_id)
        signals.append(signal)
        actuals.append(actual)
    if not signals:
        raise HTTPException(400, 'CSV contains no data.')
    return ids, signals, actuals


def summarize(batch_id, products, latency, version):
    normal = [p for p in products if p['class_id'] == 0]
    defective = [p for p in products if p['class_id'] != 0]
    distribution = {label: 0 for label in CLASSES.values()}
    for p in products:
        distribution[p['prediction']] += 1
    labeled = [p for p in products if p['actual_class'] is not None]
    correct = sum(p['actual_class'] == p['prediction'] for p in labeled)
    total = len(products)
    return {'batch_id': batch_id, 'model_version': version, 'total': total,
            'normal_count': len(normal), 'defective_count': len(defective),
            'distribution': distribution, 'defect_rate': round(len(defective) / total * 100, 2),
            'latency_ms': round(latency, 2) if latency is not None else None,
            'avg_latency_ms': round(latency / total, 4) if latency is not None else None,
            'accuracy': round(correct / len(labeled) * 100, 2) if labeled else None,
            'labeled_count': len(labeled), 'normal_products': normal, 'defective_products': defective}


@app.post('/predict/batch')
def predict_batch(file: UploadFile = File(...)):
    batch_id = str(uuid4())
    logger.info('upload_received batch_id=%s', batch_id)
    try:
        with tracer.start_as_current_span('csv.validate') as span:
            ids, signals, actuals = read_csv(file)
            span.set_attribute('crimpiq.rows', len(ids))
    except HTTPException as exc:
        logger.warning('upload_rejected batch_id=%s status=%s', batch_id, exc.status_code)
        raise
    logger.info('csv_validated batch_id=%s rows=%s', batch_id, len(ids))
    X = np.asarray(signals, dtype=np.float64)
    logger.info('inference_started batch_id=%s', batch_id)
    with tracer.start_as_current_span('model.inference') as span:
        span.set_attribute('crimpiq.rows', len(ids))
        span.set_attribute('crimpiq.model_version', MODEL_VERSION)
        start = time.perf_counter()
        probabilities = model.predict_proba(X)
        latency = (time.perf_counter() - start) * 1000
    INFERENCE_TIME.observe(latency / 1000)
    predictions = model.classes_[np.argmax(probabilities, axis=1)]
    products = []
    for i, (prediction, proba) in enumerate(zip(predictions, probabilities)):
        class_id = int(prediction)
        products.append({'crimp_id': ids[i], 'prediction': CLASSES[class_id], 'class_id': class_id,
                         'quality': 'OK' if class_id == 0 else 'NOK',
                         'confidence': round(float(max(proba)) * 100, 2),
                         'probabilities': {CLASSES[int(c)]: round(float(p) * 100, 2)
                                           for c, p in zip(model.classes_, proba)},
                         'actual_class': CLASSES[actuals[i]] if actuals[i] is not None else None,
                         'signal': signals[i]})
    # Diagnostic threshold only; does not change the UI review threshold.
    low_confidence = sum(p['confidence'] < 80 for p in products)
    logger.info('inference_completed batch_id=%s rows=%s inference_ms=%.2f mean_confidence=%.2f',
                batch_id, len(products), latency, sum(p['confidence'] for p in products) / len(products))
    if low_confidence:
        logger.warning('low_confidence batch_id=%s count=%s threshold_pct=80', batch_id, low_confidence)
    with tracer.start_as_current_span('database.save_batch') as span:
        span.set_attribute('crimpiq.rows', len(products))
        save_batch(batch_id, products, MODEL_VERSION, Path(file.filename or 'dataset.csv').name, latency)
    logger.info('batch_saved batch_id=%s rows=%s', batch_id, len(products))
    with tracer.start_as_current_span('batch.summarize'):
        result = summarize(batch_id, products, latency, MODEL_VERSION)
        observe_batch(result, sum(p['confidence'] for p in products) / len(products))
    # Evaluate only rows with supplied ground truth; do not retrain.
    try:
        with tracer.start_as_current_span('model.performance') as span:
            performance = evaluate_performance(actuals, predictions)
            observe_performance(performance)
            result['performance'] = performance
            span.set_attribute('crimpiq.labeled_count', performance['labeled_count'])
            logger.info('performance_result batch_id=%s metrics=%s', batch_id, performance)
    except Exception:
        observe_performance({})
        logger.exception('performance_failed batch_id=%s', batch_id)
        result['performance'] = {'status': 'failed'}
    # Drift monitoring is diagnostic only; never discard a saved prediction on failure.
    try:
        with tracer.start_as_current_span('data.drift_detection') as span:
            span.set_attribute('crimpiq.rows', len(signals))
            drift = detect_drift(signals)
            if drift is None:
                DRIFT_PERCENTAGE.set(float('nan'))
                DRIFT_STATUS.set(float('nan'))
                logger.info('drift_skipped batch_id=%s rows=%s min_rows=%s', batch_id, len(signals), MIN_BATCH_ROWS)
                result['drift'] = {'status': 'not_evaluated', 'reason': 'insufficient_samples'}
            else:
                DRIFT_PERCENTAGE.set(drift['drift_percentage'])
                DRIFT_STATUS.set(int(drift['drift_detected']))
                span.set_attribute('crimpiq.drift_percent', drift['drift_percentage'])
                logger.log(logging.WARNING if drift['drift_detected'] else logging.INFO,
                           'drift_result batch_id=%s percent=%.2f detected=%s',
                           batch_id, drift['drift_percentage'], drift['drift_detected'])
                result['drift'] = {'status': 'evaluated', **drift}
    except Exception:
        DRIFT_PERCENTAGE.set(float('nan'))
        DRIFT_STATUS.set(float('nan'))
        logger.exception('drift_failed batch_id=%s', batch_id)
        result['drift'] = {'status': 'failed'}
    return result


@app.get('/history')
def inspection_history(limit: int = Query(100, ge=1, le=5000)):
    with tracer.start_as_current_span('database.get_history'):
        return {'inspections': get_history(limit)}


@app.get('/batches')
def batch_history(limit: int = Query(100, ge=1, le=500)):
    with tracer.start_as_current_span('database.get_batches'):
        return {'batches': get_batches(limit)}


# Local prototype only: keep destructive endpoints disabled unless explicitly enabled.
def require_history_delete():
    if os.getenv('ENABLE_HISTORY_DELETE', 'false').lower() != 'true':
        raise HTTPException(403, 'History deletion is disabled on this server.')


@app.delete('/batches/{batch_id}')
def remove_batch(batch_id: str):
    require_history_delete()
    with tracer.start_as_current_span('database.delete_batch'):
        deleted = delete_batch(batch_id)
    if not deleted['batches'] and not deleted['inspections']:
        raise HTTPException(404, 'Batch not found.')
    logger.warning('batch_deleted batch_id=%s counts=%s', batch_id, deleted)
    return {'deleted': deleted}


@app.delete('/history')
def remove_history(confirm: bool = Query(False)):
    require_history_delete()
    if not confirm:
        raise HTTPException(400, 'Explicit confirmation is required.')
    with tracer.start_as_current_span('database.clear_history'):
        deleted = clear_history()
    logger.warning('history_cleared counts=%s', deleted)
    return {'deleted': deleted}


@app.get('/batches/{batch_id}')
def restore_batch(batch_id: str):
    with tracer.start_as_current_span('database.get_batch'):
        stored = get_batch(batch_id)
    if stored is None:
        raise HTTPException(404, 'Batch not found.')
    rows, metadata = stored
    products = []
    for row in rows:
        class_id = CLASS_IDS[row['prediction']]
        products.append({'inspection_id': row['id'], 'crimp_id': row['crimp_id'],
                         'prediction': row['prediction'], 'class_id': class_id,
                         'quality': 'OK' if class_id == 0 else 'NOK', 'confidence': row['confidence'],
                         'probabilities': json.loads(row['probabilities']), 'signal': json.loads(row['signal']),
                         'actual_class': row['actual_class'], 'human_decision': row['human_decision'],
                         'defect_type': row['defect_type'], 'reviewed_at': row['reviewed_at']})
    return summarize(batch_id, products, metadata.get('latency_ms'), rows[0]['model_version'])


class FeedbackInput(BaseModel):
    inspection_id: int = Field(gt=0)
    human_decision: Literal['OK', 'NOK']
    defect_type: Literal['Missing Strands', 'Crimped Insulation'] | None = None

    @model_validator(mode='after')
    def validate_decision(self):
        if self.human_decision == 'OK' and self.defect_type is not None:
            raise ValueError('An OK review cannot have a defect type.')
        return self


@app.post('/feedback')
def operator_feedback(data: FeedbackInput):
    with tracer.start_as_current_span('database.save_feedback'):
        feedback = save_feedback(data.inspection_id, data.human_decision, data.defect_type)
    if feedback is None:
        raise HTTPException(404, 'Inspection not found.')
    REVIEWS.labels(data.human_decision).inc()
    logger.info('feedback_saved inspection_id=%s decision=%s', data.inspection_id, data.human_decision)
    return feedback


# Instrument after registering middleware and routes.
tracer = configure_tracing(app)
logger.info("tracing_configured service=crimpiq-backend")
