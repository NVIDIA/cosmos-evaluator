# Response Formatters

Response formatters for HTTP APIs, providing standardized ways to format and return responses in different formats (e.g., JSON, streaming NDJSON).

| Name                        | Description                                                                                 |
|-----------------------------|---------------------------------------------------------------------------------------------|
| [**JsonResponseFormatter**](#jsonresponseformatter)    | Formats responses as standard JSON objects, with options for pretty-printing and timestamps.|
| [**StreamingResponseFormatter**](#streamingresponseformatter) | Formats responses as newline-delimited JSON (NDJSON) for efficient streaming of large or incremental data. Supports chunking and optional metadata. |

## JsonResponseFormatter

The `JsonResponseFormatter` provides standardized JSON API responses with consistent structure, error handling, and optional features like timestamps and pagination.

### Quick Start

```python
from services.framework.response_formatters.json_response_formatter import JsonResponseFormatter

# Create formatter
formatter = JsonResponseFormatter()

# Success response
response = await formatter.format_success(
    data={"user_id": 123, "name": "John Doe"},
    metadata={"request_id": "abc-123"}
)
# Returns: JSONResponse with {"success": true, "data": {...}, "metadata": {...}, "timestamp": "..."}

# Error response
response = await formatter.format_error(
    error=ValueError("Invalid input"),
    status_code=400
)
# Returns: JSONResponse with {"success": false, "error": {...}, "timestamp": "..."}

# Progress response
response = await formatter.format_progress(75.0, "Processing data...")
# Returns: JSONResponse with {"success": true, "progress": {...}, "timestamp": "..."}
```

### Configuration Options

```python
# Basic formatter
formatter = JsonResponseFormatter()

# Formatter with pretty printing and no timestamps
formatter = JsonResponseFormatter(
    pretty_print=True,
    include_timestamp=False
)
```

### Response Types

#### Success Responses
```python
# Simple data
await formatter.format_success({"message": "Hello World"})

# With metadata
await formatter.format_success(
    data={"items": [1, 2, 3]},
    metadata={"total": 3, "page": 1}
)
```

#### Error Responses
```python
# Basic error
await formatter.format_error(Exception("Something went wrong"))

# Custom status code
await formatter.format_error(ValueError("Invalid data"), 422)

# Validation errors
formatter.format_validation_error([
    {"field": "email", "message": "Invalid format"},
    {"field": "age", "message": "Must be positive"}
])
```

#### Pagination Responses
```python
formatter.format_paginated_response(
    items=[{"id": 1}, {"id": 2}],
    total=100,
    page=2,
    page_size=10,
    metadata={"query": "search term"}
)
# Includes pagination metadata: total_pages, has_next, has_prev
```

#### Progress Responses
```python
# Long-running operation progress
await formatter.format_progress(25.0, "Analyzing data...")
await formatter.format_progress(100.0, "Complete!")
```

## StreamingResponseFormatter

The `StreamingResponseFormatter` enables efficient streaming of large datasets, real-time data, and progressive responses using NDJSON, Server-Sent Events, and chunked transfers.

### Quick Start

```python
from services.framework.response_formatters.streaming_response_formatter import StreamingResponseFormatter

# Create formatter
formatter = StreamingResponseFormatter()

# Stream list data
response = await formatter.format_success([
    {"id": 1, "name": "Item 1"},
    {"id": 2, "name": "Item 2"},
    {"id": 3, "name": "Item 3"}
])
# Returns: StreamingResponse with NDJSON format

# Stream async generator
async def data_generator():
    for i in range(1000):
        yield {"batch": i, "data": f"item_{i}"}

response = await formatter.format_success(data_generator())
```

### Configuration Options

```python
# Default configuration
formatter = StreamingResponseFormatter()

# Custom configuration
formatter = StreamingResponseFormatter(
    chunk_size=2048,           # Larger chunks
    include_metadata=False,    # No metadata chunks
    newline_delimited=False    # No newlines between chunks
)
```

### Streaming Types

#### NDJSON Data Streaming
```python
# List data
data = [{"user": i} for i in range(1000)]
response = await formatter.format_success(data)

# Async generator
async def user_stream():
    async for user in database.stream_users():
        yield {"id": user.id, "name": user.name}

response = await formatter.format_success(user_stream())
```

#### Server-Sent Events (SSE)
```python
# Real-time notifications
async def notification_stream():
    while True:
        notification = await get_next_notification()
        yield {"type": "notification", "data": notification}

response = await formatter.format_server_sent_events(
    notification_stream(),
    event_type="notification",
    retry_ms=5000
)
```

#### File Streaming
```python
# Stream large files
response = await formatter.format_chunked_file(
    file_path="/path/to/large_file.json",
    content_type="application/json"
)
```

#### Log Streaming
```python
# Real-time logs
async def log_stream():
    async for log_line in tail_log_file("/var/log/app.log"):
        yield log_line

response = await formatter.format_log_stream(
    log_stream(),
    filter_level="ERROR"  # Only ERROR logs
)
```

#### Progress Streaming
```python
# Real-time progress updates
response = await formatter.format_progress(45.0, "Processing batch 45/100")
```

### Stream Structure

The streaming formatter creates structured NDJSON with the following chunk types:

```json
{"type": "metadata", "metadata": {"source": "api", "version": "1.0"}}
{"type": "start", "timestamp": "2025-01-01T12:00:00"}
{"type": "data", "data": {"id": 1}, "sequence": 0}
{"type": "data", "data": {"id": 2}, "sequence": 1}
{"type": "end", "total_chunks": 2, "timestamp": "2025-01-01T12:00:05"}
```

### Advanced Features

#### Custom Metadata
```python
response = await formatter.format_success(
    data_stream,
    metadata={"query": "search", "total_estimated": 10000}
)
```

#### Error Handling in Streams
```python
# Errors fall back to JSON responses
response = await formatter.format_error(
    Exception("Stream failed"),
    status_code=500
)
# Returns: JSONResponse (not streaming)
```

#### Mixed Content Types
```python
# The formatter handles various data types
mixed_data = [
    "string",
    42,
    {"object": True},
    [1, 2, 3],
    None
]
response = await formatter.format_success(mixed_data)
```

## Adding New Response Formatters

To add support for additional response formats, implement the `ResponseFormatter` protocol:

1. Create formatter class with `format_success()`, `format_error()`, `format_progress()`, and `get_content_type()` methods
2. Handle response data serialization and formatting
3. Set appropriate HTTP headers and content types
4. Write comprehensive tests

### File Structure for New Formatter

When adding a new response formatter (e.g., XML), create these files:

```bash
services/framework/response_formatters/
├── xml_response_formatter.py          # Main implementation
├── tests/
│   └── xml_response_formatter_test.py  # Unit tests
└── BUILD                              # Update with new target
```
