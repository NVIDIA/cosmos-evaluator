# Hallucination Service 

A microservice for running hallucination detection on paired videos. This service wraps `HallucinationProcessor` and exposes a standardized REST API for deployment as a containerized microservice.

## Overview

The Hallucination Service compares an augmented video against its paired original video and computes a hallucination score based on dynamic pixel disagreement. It provides a synchronous API for validating inputs, processing a clip, and returning score metrics and pass/fail status.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check - returns service status and version |
| POST | `/process` | Process one clip and return hallucination metrics |
| GET | `/config` | Get default hallucination configuration |

## Request Model (`POST /process`)

```json
{
  "clip_id": "clip-123",
  "original_video_url": "s3://bucket/original.mp4",
  "augmented_video_url": "s3://bucket/augmented.mp4",
  "config": {
    "threshold": 0.682
  },
  "verbose": "INFO"
}
```

- `clip_id` (string): identifier for result output
- `original_video_url` (string): local or remote URI to original video
- `augmented_video_url` (string): local or remote URI to augmented video
- `config` (optional object): runtime overrides for `metropolis.hallucination` parameters
- `verbose` (optional): one of `DEBUG`, `INFO`, `WARNING`, `ERROR`

## Environment Settings

The Hallucination Service inherits base settings from [`SettingsBase`](../settings_base.py). For local development, settings are loaded from `~/.cosmos_evaluator/.env` and `~/.aws/.env`.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `COSMOS_EVALUATOR_ENV` | `local` \| `dev` \| `staging` \| `production` | `local` | Deployment environment |
| `COSMOS_EVALUATOR_LOG_LEVEL` | `DEBUG` \| `INFO` \| `WARNING` \| `ERROR` | `INFO` | Logging verbosity |
| `MULTISTORAGECLIENT_CONFIGURATION` | JSON string | - | Multistorage client config used to resolve remote URIs |

## Run the REST API on `localhost`

```bash
dazel run //services/hallucination:rest_api -- --help
usage: rest_api.py [-h] [--host HOST] [--port [1-65535]] [--log-level {DEBUG,INFO,WARNING,ERROR}]

Run the Hallucination API

options:
  -h, --help            show this help message and exit
  --host HOST           Host to bind to
  --port [1-65535]      Port to bind to
  --log-level {DEBUG,INFO,WARNING,ERROR}
                        Log level
```

## Release and Deployment

See [services/README.md](../README.md#release-and-deployment) for the release process and unified deployment script.
