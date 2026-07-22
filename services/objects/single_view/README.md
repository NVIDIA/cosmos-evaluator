# Objects Single-View Service

A microservice for processing single-view objects analysis using computer vision and world model data. This service provides a standardized REST API interface for deployment as a containerized microservice.

## Overview

The Objects Single-View Service analyzes correspondence between segmented objects in camera images and tracked objects in the world model. It provides both synchronous and streaming APIs for processing video clips and returning correspondence scores and statistics.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check - returns service status and version |
| POST | `/process` | Process single-view objects analysis |
| GET | `/config` | Get default configuration |

## Environment Settings

The Objects Single-View Service inherits base settings from [`SettingsBase`](../settings_base.py). For local development, settings are loaded from `~/.cosmos_evaluator/.env` and `~/.aws/.env`.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `COSMOS_EVALUATOR_ENV` | `local` \| `dev` \| `staging` \| `production` | `local` | Deployment environment |
| `COSMOS_EVALUATOR_LOG_LEVEL` | `DEBUG` \| `INFO` \| `WARNING` \| `ERROR` | `INFO` | Logging verbosity |
| `COSMOS_EVALUATOR_STORAGE_TYPE` | `s3` \| `local` | `s3` | Storage backend for downloading inputs and uploading results |
| `COSMOS_EVALUATOR_STORAGE_BUCKET` | string | - | Storage bucket name (required when `COSMOS_EVALUATOR_STORAGE_TYPE=s3`) |
| `COSMOS_EVALUATOR_STORAGE_REGION` | string | - | Storage region. Also reads from `AWS_DEFAULT_REGION` (required when `COSMOS_EVALUATOR_STORAGE_TYPE=s3`) |
| `OBJECTS_PROCESS_CONCURRENCY_LIMIT` | integer >= 1 | `3` | Maximum number of concurrent `/process` requests; extra requests are rejected with 503 |

## Run the REST API on `localhost`

```bash
dazel run //services/objects/single_view:rest_api -- --help
usage: rest_api.py [-h] [--host HOST] [--port [1-65535]] [--log-level {DEBUG,INFO,WARNING,ERROR}]

Run the Objects Single-View API

options:
  -h, --help            show this help message and exit
  --host HOST           Host to bind to (default: 0.0.0.0)
  --port [1-65535]      Port to bind to (default: 8080)
  --log-level {DEBUG,INFO,WARNING,ERROR}
                        Log level (default: INFO)
```

## Release and Deployment

See [services/README.md](../README.md#release-and-deployment) for the release process and unified deployment script.
