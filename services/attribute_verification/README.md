# Attribute Verification Service

A microservice for running attribute verification on augmented videos. This service wraps `AttributeVerificationProcessor` and exposes a standardized REST API for deployment as a containerized microservice.

## Overview

The Attribute Verification Service validates whether expected scene attributes (for example, weather or time of day) are present in an augmented video. It provides a synchronous API for validating inputs, processing a clip, and returning per-check details with pass/fail summary metrics.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check - returns service status and version |
| POST | `/process` | Process one clip and return attribute verification results |
| GET | `/config` | Get default attribute verification configuration |

## Request Model (`POST /process`)

```json
{
  "clip_id": "clip-123",
  "augmented_video_url": "s3://bucket/augmented.mp4",
  "config": {
    "selected_variables": {
      "weather": "sunny"
    }
  },
  "verbose": "INFO"
}
```

- `clip_id` (string): identifier for result output
- `augmented_video_url` (string): local or remote URI to augmented video
- `config` (optional object): runtime overrides for `metropolis.attribute_verification` parameters
- `verbose` (optional): one of `DEBUG`, `INFO`, `WARNING`, `ERROR`

## Environment Settings

The Attribute Verification Service inherits base settings from [`SettingsBase`](../settings_base.py). For local development, settings are loaded from `~/.cosmos_evaluator/.env` and `~/.aws/.env`.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `COSMOS_EVALUATOR_ENV` | `local` \| `dev` \| `staging` \| `production` | `local` | Deployment environment |
| `COSMOS_EVALUATOR_LOG_LEVEL` | `DEBUG` \| `INFO` \| `WARNING` \| `ERROR` | `INFO` | Logging verbosity |
| `MULTISTORAGECLIENT_CONFIGURATION` | JSON string | - | Multistorage client config used to resolve remote URIs |

## Run the REST API on `localhost`

```bash
dazel run //services/attribute_verification:rest_api -- --help
usage: rest_api.py [-h] [--host HOST] [--port [1-65535]] [--log-level {DEBUG,INFO,WARNING,ERROR}]

Run the Attribute Verification API

options:
  -h, --help            show this help message and exit
  --host HOST           Host to bind to
  --port [1-65535]      Port to bind to
  --log-level {DEBUG,INFO,WARNING,ERROR}
                        Log level
```

## Release and Deployment

See [services/README.md](../README.md#release-and-deployment) for the release process and unified deployment script.
