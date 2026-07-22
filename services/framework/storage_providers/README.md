# Storage Providers

This module provides storage providers for various cloud providers, implementing the `StorageProvider` protocol for consistent storage operations across different backends.

## Available Storage Providers

| Provider | Description |
|---------|-------------|
| [`S3StorageProvider`](#s3-storage-provider) | Amazon S3 and S3-compatible storage services with encryption, multipart uploads, and presigned URLs |
| [`LocalStorageProvider`](#local-storage-provider) | Local filesystem storage for development and testing |

## Factory

Each checker service uses **two** storage providers per process: one for
downloading request inputs and one for uploading checker outputs. The
direction is configured independently so a single deployment can, for
example, download inputs from S3 while persisting outputs to a local
directory.

```python
from services.framework.storage_providers.factory import (
    build_input_storage_provider,
    build_output_storage_provider,
)
from services.settings_base import SettingsBase

settings = SettingsBase()
input_provider = build_input_storage_provider(settings)
output_provider = build_output_storage_provider(settings, key_prefix="my-output-prefix/")
```

`build_input_storage_provider` dispatches on `settings.input_storage_type` and
`build_output_storage_provider` dispatches on `settings.output_storage_type`.
Each setting reads its dedicated environment variable first and falls back to
`COSMOS_EVALUATOR_STORAGE_TYPE` when the dedicated variable is unset, so existing
single-mode deployments continue to work without changes:

| Direction | Primary env var                  | Fallback env var          | Default |
|-----------|----------------------------------|---------------------------|---------|
| Input     | `COSMOS_EVALUATOR_INPUT_STORAGE_TYPE`  | `COSMOS_EVALUATOR_STORAGE_TYPE` | `s3`    |
| Output    | `COSMOS_EVALUATOR_OUTPUT_STORAGE_TYPE` | `COSMOS_EVALUATOR_STORAGE_TYPE` | `s3`    |

The supported `_TYPE` values are:
- `"s3"` -- creates an `S3StorageProvider` (requires `COSMOS_EVALUATOR_STORAGE_BUCKET`
  and `COSMOS_EVALUATOR_STORAGE_REGION`)
- `"local"` -- creates a `LocalStorageProvider` using `key_prefix` as the base
  directory

Bucket / region / credentials / endpoint are shared across both directions and
are read from the same `COSMOS_EVALUATOR_STORAGE_*` fields on `SettingsBase`.

Mixed-mode example - download inputs from S3, write outputs locally:

```bash
COSMOS_EVALUATOR_STORAGE_TYPE=s3
COSMOS_EVALUATOR_OUTPUT_STORAGE_TYPE=local
COSMOS_EVALUATOR_STORAGE_BUCKET=my-input-bucket
COSMOS_EVALUATOR_STORAGE_REGION=us-west-2
```

> Note: `S3StorageProvider.download_from_url` accepts arbitrary `s3://` and
> presigned `https://` URLs, so the input provider can pull from any bucket
> regardless of `COSMOS_EVALUATOR_STORAGE_BUCKET`. It also accepts `file://` URIs
> and plain filesystem paths (absolute or relative); see
> [Local-URL fast path on the S3 provider](#local-url-fast-path-on-the-s3-provider)
> below.

### Per-service overrides

Each service's `Settings` class declares its own `env_prefix`
(`ATTRIBUTE_VERIFICATION_`, `DATABASE_`, `HALLUCINATION_`). The canonical source
is the per-service `Settings` classes themselves (`services/<svc>/settings.py`),
and the list above can be derived programmatically from each subclass's
`model_config["env_prefix"]` plus the aliased fields injected by
`SettingsBase.__pydantic_init_subclass__` (e.g.
`storage_region` / `COSMOS_EVALUATOR_STORAGE_REGION`) if a generator is preferred to
this hand-maintained list.
`SettingsBase.__pydantic_init_subclass__` walks every aliased field on the
subclass and prepends a `<env_prefix><FIELD_NAME_UPPER>` alias at the top of
its `AliasChoices`. The result is that any service can retarget any aliased
setting individually without changing the deployment-wide defaults. The
storage_* fields therefore have the following alias precedence (highest ->
lowest), illustrated for `storage_region` (which has the longest existing
chain):

1. `<SERVICE_PREFIX>STORAGE_REGION` (e.g. `ATTRIBUTE_VERIFICATION_STORAGE_REGION`) - new
2. `COSMOS_EVALUATOR_STORAGE_REGION`
3. `AWS_DEFAULT_REGION` - backward-compat
4. `storage_region` (Python kwarg / lowercase env)

The `*_storage_type` fields use the same shape with the umbrella
`COSMOS_EVALUATOR_STORAGE_TYPE` sitting under the per-direction
`COSMOS_EVALUATOR_*_STORAGE_TYPE`. The same rule applies to every aliased field on
`SettingsBase`, including `env` and `log_level`.

Worked example - flip attribute_verification alone to local storage while every
other service stays on S3:

```bash
export ATTRIBUTE_VERIFICATION_INPUT_STORAGE_TYPE=local
export ATTRIBUTE_VERIFICATION_OUTPUT_STORAGE_TYPE=local
```

## Building output keys: `make_key_prefix`

Each `StorageProvider` exposes `make_key_prefix(*parts) -> str` so callers can
join a per-request `output_storage_prefix` with service-internal segments
without knowing which backend they are talking to. The two backends interpret
the parts differently because object stores and filesystems treat leading
slashes differently:

| Backend                 | Semantics                                                                                                                                                  |
|-------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `S3StorageProvider`     | Strips leading and trailing slashes from every part, drops empties, joins with `/`, and ends with `/`. Leading slashes are not meaningful in S3 keys and break URL round-trip in `utils/s3.parse_s3_url`. |
| `LocalStorageProvider`  | Pathlib semantics: the first non-empty part is taken as-is so an absolute path (`/tmp/output`) anchors at the filesystem root, while a relative path resolves against the CWD when used as a key. Tail parts have leading slashes stripped to prevent accidental re-anchoring. The result ends with `/`. |

Examples:

```python
s3_provider.make_key_prefix("/tmp/x", "egomotion", "cam_front")
# -> "tmp/x/egomotion/cam_front/"

local_provider.make_key_prefix("/tmp/x", "egomotion", "cam_front")
# -> "/tmp/x/egomotion/cam_front/"

local_provider.make_key_prefix("rel-dir", "egomotion", "cam_front")
# -> "rel-dir/egomotion/cam_front/"
```

Callers concatenate with a filename to build the final key:

```python
prefix = output_storage_provider.make_key_prefix(
    request.output_storage_prefix, "egomotion", request.camera_name
)
await output_storage_provider.store_file(local_path, f"{prefix}{filename}", ...)
```

## S3 Storage Provider

### Quick Start

```python
from services.framework.storage_providers import S3StorageProvider
from services.framework.storage_providers.config import S3Config

# Configure and create provider
config = S3Config(bucket_name="my-bucket")
storage = S3StorageProvider(config)

# Basic operations
await storage.store({"key": "value"}, "data.json")
data = await storage.retrieve("data.json")
exists = await storage.exists("data.json")
await storage.delete("data.json")
await storage.close()
```

### Configuration

```python
config = S3Config(
    bucket_name="my-bucket",                    # Required
    aws_access_key_id="key",                   # Optional (use IAM roles)
    aws_secret_access_key="secret",            # Optional
    region_name="us-east-1",                   # Default region
    endpoint_url="https://s3.example.com",     # For S3-compatible services
    server_side_encryption="AES256",           # AES256 or aws:kms
    storage_class="STANDARD",                  # Storage class
    max_concurrency=10                         # Concurrent operations
)
```

### Advanced Usage

```python
# Context manager
async with S3StorageProvider(config) as storage:
    await storage.store("data", "key.txt")

# With metadata
await storage.store(
    data="document",
    key="file.txt",
    metadata={"author": "user", "category": "doc"}
)

# Copy objects
await storage.copy("source.txt", "destination.txt")

# Presigned URLs
url = await storage.generate_presigned_url("file.txt", expiration=3600)

# Custom endpoints (MinIO, DigitalOcean Spaces, etc.)
config = S3Config(
    bucket_name="bucket",
    endpoint_url="https://minio.example.com",
    use_ssl=False
)
```

### Error Handling

```python
from services.framework.storage_providers.exceptions import (
    StorageNotFoundError, StoragePermissionError, S3StorageError
)

try:
    data = await storage.retrieve("file.txt")
except StorageNotFoundError:
    # Handle missing file
except StoragePermissionError:
    # Handle access denied
except S3StorageError as e:
    # Handle S3-specific errors
    print(f"AWS Error: {e.aws_error_code}")
```

### Local-URL fast path on the S3 provider

`S3StorageProvider.download_from_url` accepts more than just `s3://` and presigned `https://` URLs. When the URL is
recognised as local by `utils/local.is_local_url`, the call short-circuits and delegates to
`utils/local.symlink_local_url` -- the same helper that backs `LocalStorageProvider.download_from_url`. This avoids any
boto3 / aiohttp round-trip and keeps cross-provider semantics in lock-step.

Recognised local-URL forms:

- `file:///abs/path/foo.mp4` -- standard empty-authority `file://` URI.
- `file://localhost/abs/path/foo.mp4` -- RFC 8089 `localhost` form, equivalent to the empty-authority form.
- `/abs/path/foo.mp4` -- absolute filesystem path with no URL scheme.
- `rel/path/foo.mp4`, `./foo.mp4`, `foo.mp4` -- relative path resolved against the current working directory.

Schemes `s3://`, `http(s)://`, `gs://`, etc. are *not* local and fall through to the normal S3 / HTTP code paths.

Materialisation mechanism: the destination is created as a **symlink** to the source, never a copy. Code that mutates
the destination will mutate the source; callers that need an independent copy should `shutil.copy2` the
result. If the destination already exists (including a dangling symlink) it is unlinked before the new symlink is
created. The destination's parent directory is created on demand. A missing source raises `FileNotFoundError`.

## Testing

```bash
# Run S3 storage tests
dazel test //services/framework/storage_providers/tests:s3_storage_provider_test
```

## Local Storage Provider

The `LocalStorageProvider` stores files on the local filesystem. It is useful for development, testing, and environments without cloud storage.

```python
from services.framework.storage_providers.local_storage_provider import LocalStorageProvider

provider = LocalStorageProvider(base_path="/tmp/cosmos-evaluator-output")
async with provider as p:
    urls = await p.store_file(Path("results.json"), "clip123/results.json", "application/json")
    # urls.raw contains the local file path; urls.presigned is None
```

Key behaviors:
- `store_file` copies files into the `base_path` directory.
- `download_from_url` delegates to the shared `utils/local.symlink_local_url`
  helper, which symlinks `file://` URIs and plain filesystem paths into
  `destination`. The same helper backs the local-URL fast path on
  `S3StorageProvider.download_from_url`.
- `generate_presigned_url` returns the local filesystem path (presigned URLs don't apply to local storage).
- `make_key_prefix` uses pathlib semantics: an absolute first part anchors at filesystem root, so a per-request
  `output_storage_prefix` of `/tmp/output` writes to `/tmp/output/...` regardless of `base_path`. See the
  [Building output keys](#building-output-keys-make_key_prefix) section above.

## Adding New Storage Providers

To add new storage providers, implement the `StorageProvider` protocol:

1. Create provider class implementing the protocol
2. Add Pydantic configuration class (if needed)
3. Register the new type in `factory.py`
4. Write comprehensive unit tests

Example structure:
```bash
storage_providers/
├── s3_storage_provider.py       # Amazon S3
├── local_storage_provider.py    # Local filesystem
├── gcs_storage_provider.py      # Google Cloud Storage (future)
├── factory.py                   # Provider factory
├── utils/                       # URL helpers, grouped by URL family
│   ├── s3.py                    #   parse_s3_url, S3UrlComponents, is_presigned_url_s3
│   └── local.py                 #   is_local_url, symlink_local_url
└── tests/                       # Unit tests for each provider
```
