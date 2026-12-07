"""Prometheus instrumentation for a single CrimpIQ backend process."""
from prometheus_client import Counter, Gauge, Histogram
HTTP_REQUESTS = Counter('crimpiq_http_requests_total', 'Completed API requests', ['method', 'route', 'status'])
HTTP_RESPONSES = Counter('crimpiq_http_responses_total', 'API responses by HTTP status class', ['status_class'])
for status_class in ('1xx', '2xx', '3xx', '4xx', '5xx'):
    HTTP_RESPONSES.labels(status_class).inc(0)
HTTP_LATENCY = Histogram('crimpiq_http_request_seconds', 'Time until API response is available', ['method', 'route'])
PREDICTIONS = Counter('crimpiq_predictions_total', 'Successfully stored predictions', ['prediction'])
BATCHES = Counter('crimpiq_batches_total', 'Successfully stored batches')
REVIEWS = Counter('crimpiq_feedback_writes_total', 'Successful feedback writes, including updates', ['decision'])
CONFIDENCE = Gauge('crimpiq_latest_batch_confidence_percent', 'Latest stored batch mean confidence, percent')
DEFECT_RATE = Gauge('crimpiq_latest_batch_defect_percent', 'Latest stored batch predicted defect rate, percent')
INFERENCE_TIME = Histogram('crimpiq_inference_seconds', 'Successful model predict_proba duration in seconds', buckets=(.005,.01,.025,.05,.1,.25,.5,1,2.5,5,10,30,60))
def observe_request(method, route, status, duration):
    HTTP_REQUESTS.labels(method, route, str(status)).inc()
    HTTP_RESPONSES.labels(f'{int(status) // 100}xx').inc()
    HTTP_LATENCY.labels(method, route).observe(duration)
def observe_batch(result, mean_confidence):
    for label, count in result['distribution'].items():
        PREDICTIONS.labels(label).inc(count)
    CONFIDENCE.set(mean_confidence)
    DEFECT_RATE.set(result['defect_rate'])
    BATCHES.inc()
DRIFT_PERCENTAGE = Gauge('crimpiq_data_drift_percent', 'Percentage of drifted features in latest batch')
DRIFT_STATUS = Gauge('crimpiq_data_drift_status', 'Latest batch drift status: 0 no drift, 1 drift, NaN unknown')
DRIFT_PERCENTAGE.set(float('nan'))
DRIFT_STATUS.set(float('nan'))

PERFORMANCE = {
    key: Gauge('crimpiq_model_' + key, 'Latest batch ' + key.replace('_', ' '))
    for key in ('accuracy_percent', 'f1_macro_percent', 'nok_recall_percent', 'labeled_count', 'nok_support', 'label_coverage_percent')
}

def observe_performance(result):
    for key, gauge in PERFORMANCE.items():
        value = result.get(key)
        gauge.set(float('nan') if value is None else value)

observe_performance({})
