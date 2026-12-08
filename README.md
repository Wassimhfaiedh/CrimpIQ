# CrimpIQ — Industrial AI & End-to-End MLOps

**Intelligent crimp quality inspection with automated cloud deployment**

CrimpIQ is an industrial machine learning application that detects manufacturing defects from crimping force curves. It integrates model development, experiment tracking, model serving, monitoring, human feedback, and automated deployment on AWS.

## 1. Business Problem

Crimping connects electrical wires to metallic terminals. Incorrect crimping can compromise electrical reliability and manufacturing quality. CrimpIQ classifies force signals into three categories:

- **OK (Class 0):** Correctly manufactured crimp.
- **Missing Strands (Class 1):** Missing conductor strands.
- **Crimped Insulation (Class 2):** Incorrectly crimped wire insulation.

![Crimping process and three quality classes](assets/crimpiq-quality-classes.png)

*Figure 1. Illustrative schematic of conductor preparation and the three target classes: OK, Missing Strands, and Crimped Insulation. Not a photograph of dataset samples.*

The objective is to support industrial operators with automated quality inspection and defect identification.

## 2. Dataset and Data Preparation

Source: [Harvard Dataverse — DVN/WBDKN6](https://doi.org/10.7910/DVN/WBDKN6).

| Attribute | Value |
|---|---:|
| Total samples | 2,439 |
| Raw force curve points | 3,566 |
| Region of interest (ROI) features | 500 |
| Training samples | 1,951 |
| Testing samples | 488 |
| Target classes | 3 |

The workflow includes exploratory data analysis (EDA), missing-value verification, class distribution analysis, force curve visualization, use of the supplied ROI features, train/test splitting, and local data versioning with DVC.

## 3. Machine Learning and Evaluation

Random Forest and XGBoost were trained and evaluated for three-class classification. Hyperparameter optimization used Grid Search and cross-validation.

| Metric | Random Forest V1 | XGBoost V2 |
|---|---:|---:|
| Accuracy | 95.08% | **95.49%** |
| Macro Precision | 95.16% | **95.59%** |
| Macro Recall | 91.67% | **92.56%** |
| Macro F1-score | 93.28% | **93.98%** |
| Defect Recall | 88.89% | **90.12%** |

XGBoost V2 was selected as the Champion model. These are held-out test results, not a guarantee of performance on new industrial data.

## 4. System Architecture

![CrimpIQ research-style MLOps architecture](assets/crimpiq-architecture.png)

*Figure 2. Conceptual overview of data preparation, model development, model management, CI/CD, cloud deployment, observability, and the local continuous training prototype.*

The deployment uses six Docker containers on one AWS EC2 instance. Evidently AI and OpenTelemetry instrumentation run within the FastAPI backend. Prometheus scrapes backend metrics, Grafana queries Prometheus and evaluates alerts, and Jaeger receives OpenTelemetry traces. The browser accesses the frontend and backend through private SSH port forwarding. Continuous training is local and does not automatically promote models or deploy them to AWS.

The diagram is illustrative: its Ubuntu 22.04 label and CI test/lint label should not be treated as verified configuration. The implemented CI performs Python syntax validation and frontend build validation; see the deployment details below. The figure also omits DVC and the private SSH access boundary.

## 5. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, TypeScript |
| Data Analysis | NumPy, Pandas |
| Machine Learning | Scikit-learn, XGBoost |
| Experiment Tracking & Registry | MLflow |
| Data Versioning | DVC |
| Backend | FastAPI |
| Frontend | Next.js |
| Database | SQLite |
| Dependency Management | uv |
| Containerization | Docker, Docker Compose |
| Metrics & Monitoring | Prometheus, Grafana |
| Data Drift | Evidently AI |
| Distributed Tracing | OpenTelemetry, Jaeger |
| Alerting | Grafana, Gmail SMTP |
| CI/CD | GitHub Actions, Self-hosted Runner |
| Container Registry | GitHub Container Registry (GHCR) |
| Cloud | AWS EC2, EBS |

## 6. Model Management

MLflow tracks experiments, hyperparameters, evaluation metrics, and model artifacts. Its Model Registry manages model versions and Champion/Challenger aliases. The backend loads the Champion model dynamically at startup. Model promotion and rollback are controlled manual operations using registry aliases and a backend restart.

## 7. Application Features

- CSV-based batch predictions and force curve visualization.
- Three-class defect classification and prediction confidence scores.
- Batch inspection history and persistent SQLite storage.
- Operator feedback and model version tracking.
- Performance evaluation when ground-truth labels are available.
- Health endpoint for model availability checks.

## 8. Monitoring and Observability

**Prometheus** collects backend metrics, including availability, request activity, inference latency, predictions, model performance, data drift and operator feedback.

**Grafana** visualizes metrics and evaluates alert rules. The monitoring dashboard and provisioned alert rules were migrated to AWS. Gmail SMTP test notification delivery was verified.

| Alert | Configured condition |
|---|---|
| Backend Down | Backend status < 1 |
| High Inference Latency | Average inference latency > 100 ms over 5 minutes |
| Data Drift Detected | Drift percentage > 50% |

**Evidently AI** compares incoming batches against reference training features; the prototype requires at least 100 rows for drift evaluation. The backend flags drift at a drifted-feature share of at least 50%; the configured alert uses a strict greater-than threshold.

**OpenTelemetry and Jaeger** provide distributed tracing for request processing and latency diagnostics. Structured application logs support error investigation and model version tracking.

## 9. Continuous Integration and Continuous Deployment

```mermaid
flowchart LR
    A[Push to main] --> B[Backend syntax validation]
    A --> C[Frontend build validation]
    B --> D[Build Docker images]
    C --> D
    D --> E[Publish to GHCR]
    E --> F[Successful CI triggers CD]
    F --> G[Self-hosted runner on EC2]
    G --> H[Pull and update backend and frontend]
    H --> I[Backend and frontend health checks]
```

CI installs dependencies, validates Python syntax, builds Next.js, and builds the Docker images. Images are published to GHCR on pushes to `main`. After successful CI, CD runs on the self-hosted AWS runner, pulls updated images, updates the backend and frontend, and checks backend model availability and frontend HTTP response. The first automated deployment was reported successful.

The EC2 instance and runner must be online. Deployment currently uses mutable `latest` tags and does not implement automatic rollback.

## 10. AWS Cloud Deployment

| Resource | Configuration |
|---|---|
| Region | Stockholm (`eu-north-1`) |
| Instance | `m7i-flex.large` |
| OS | Ubuntu Linux |
| Compute | 2 vCPU, 8 GB RAM |
| Storage | 30 GB EBS gp3 (planned configuration) |
| Runtime | Docker Compose |
| Access | Private SSH tunneling |

| Service | Host port |
|---|---:|
| Next.js | 3000 |
| FastAPI | 8000 |
| MLflow | 5000 |
| Grafana | 3001 |
| Prometheus | 9090 |
| Jaeger | 16686 |

The six services bind to the host loopback interface. Model artifacts, databases, reference data and Grafana storage are retained on persistent storage. AWS deployment is private rather than a public HTTPS production service.

## 11. Continuous Training

The local continuous training prototype detects newly labeled CSV data, validates inputs, filters duplicate signals, trains an XGBoost candidate, evaluates it against the Champion and registers improved Challenger models in MLflow. Promotion remains manual. Automated cloud retraining and automatic feedback ingestion are not implemented.

## 12. Installation and Usage

Clone the repository (repository access required):

```bash
git clone https://github.com/Wassimhfaiedh/CrimpIQ.git
cd CrimpIQ
```

Prerequisites include Docker and Docker Compose, access to the container images, MLflow database and artifacts, reference training data, and the required monitoring files and volumes. These runtime assets must be prepared separately; cloning alone is not sufficient.

For a configured local environment:

```bash
docker compose up -d
```

For the configured AWS environment:

```bash
cd ~/CrimpIQ
sudo docker compose -f docker-compose.cloud.yml up -d
sudo docker compose -f docker-compose.cloud.yml ps
curl http://127.0.0.1:8000/health
```

Expected backend health response (Champion V2):

```json
{"status":"OK","model_loaded":true,"features":500,"model_version":"CrimpingQualityModel:v2"}
```

For private browser access, establish an SSH tunnel from your workstation using your current EC2 public address and private key:

```bash
ssh -N -o ExitOnForwardFailure=yes -i /path/to/key.pem -L 3000:127.0.0.1:3000 -L 8000:127.0.0.1:8000 -L 5000:127.0.0.1:5000 -L 9090:127.0.0.1:9090 -L 3001:127.0.0.1:3001 -L 16686:127.0.0.1:16686 ubuntu@YOUR_EC2_PUBLIC_IP
```

Replace the key path and IP placeholders. Open `http://127.0.0.1:3000` for the application. Stop the EC2 instance when not in use to limit compute charges; persistent storage can still incur costs.

Keep AWS private keys, tokens and SMTP credentials outside version control. The Grafana SMTP environment file is configured separately on the server.

## 13. Limitations and Future Improvements

- Automated cloud-based continuous training and independent model evaluation data.
- Comprehensive automated integration and end-to-end tests, including real alert triggering.
- Immutable container image versioning and automated rollback.
- Infrastructure as Code and reproducible provisioning of all cloud configuration.
- Public HTTPS access with authentication, if required.
- Managed production database, external DVC storage, high availability and horizontal scaling.
- Further industrial validation and operational security hardening.

## 14. Project Highlights

- 95.49% held-out classification accuracy and 93.98% macro F1-score.
- MLflow model versioning and controlled model promotion.
- Full-stack AI application with human-in-the-loop feedback.
- Six containerized services deployed to AWS EC2.
- Automated CI/CD, monitoring, data drift detection, tracing and email notification capability.

## Author

**Wassim Hfaiedh** — AI & Computer Vision Engineer | Data Science

- [LinkedIn](https://linkedin.com/in/wassimhfaiedh)
- [GitHub](https://github.com/Wassimhfaiedh)
