-- Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

-- Database schema for Cosmos Evaulator Arbitrator Service
-- PostgreSQL schema for tracking API requests and checker executions
--
-- This schema is bundled with the generic PostgreSQL container image (@cosmos_eval//database:image) and applied
-- automatically on first initialization. To run with a different schema set or load order, supply your own *.sql files
-- and a tables_manifest.txt through SCHEMA_DIR (see the database image README).
--
-- Design Principles:
-- - Clients are tracked by IP address with optional name/description
-- - Each arbitrator request creates an execution record with full request/response capture
-- - Individual checker executions are linked to their parent arbitrator request
-- - JSON/JSONB fields store flexible request/response payloads and metadata

-- =============================================================================
-- Clients Table
-- =============================================================================
-- Tracks API clients by IP address. Each unique client IP gets a record.
-- Optional name and description fields allow human-friendly identification.

CREATE TABLE IF NOT EXISTS clients (
    client_id   INTEGER     GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ip_address  inet        NOT NULL UNIQUE,
    name        TEXT,
    description TEXT
);

-- Unique constraint on ip_address prevents duplicate client records for the same IP
-- This is enforced at the database level to handle concurrent insert race conditions

-- =============================================================================
-- Arbitrator Executions Table
-- =============================================================================
-- Records each arbitration request submitted via POST /process/async.
-- Captures the full lifecycle: queued -> in_progress -> success/fail
--
-- Fields:
--   request_id    - Auto-generated unique identifier
--   client_id     - Foreign key to clients table
--   timestamp     - When the request was received
--   status        - Current state. One of:
--                     'queued'      - Admitted to the waiting room; no checker has accepted any of its jobs yet
--                                     (dispatches may have fired and been 503'd).
--                     'in_progress' - At least one checker has accepted a job from this request.
--                     'success'     - All jobs reached a terminal state and the response was assembled.
--                     'fail'        - Request terminated without producing a response (every job failed before any
--                                     reached the accepted phase, or an orchestration error occurred).
--   request_json  - Full request payload as received
--   response_json - Full response payload as returned
--   duration_ms   - Total processing time in milliseconds
--   metadata      - Additional structured data (JSONB for indexing)
--   version       - Service version string
--   commit_sha    - Git commit SHA of the service

CREATE TABLE IF NOT EXISTS arbitrator_executions (
    request_id    INTEGER     GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    client_id     INTEGER     NOT NULL,
    timestamp     TIMESTAMPTZ NOT NULL,
    status        VARCHAR     NOT NULL,
    request_json  JSON        NOT NULL,
    response_json JSON        NOT NULL,
    duration_ms   INTEGER     NOT NULL,
    metadata      JSONB,
    version       VARCHAR     NOT NULL,
    commit_sha    VARCHAR(64) NOT NULL,
    CONSTRAINT fk_arbitrator_client
        FOREIGN KEY (client_id)
        REFERENCES clients(client_id)
);

CREATE INDEX IF NOT EXISTS idx_arbitrator_executions_client_id ON arbitrator_executions(client_id);
CREATE INDEX IF NOT EXISTS idx_arbitrator_executions_timestamp ON arbitrator_executions(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_arbitrator_executions_status ON arbitrator_executions(status);

-- =============================================================================
-- Checker Executions Table
-- =============================================================================
-- Records each individual checker execution within an arbitrator request.
-- Multiple checker executions can be linked to a single arbitrator execution.
--
-- Fields:
--   request_id      - Foreign key to parent arbitrator_executions record
--   checker_name    - Base name of the checker service (e.g., 'av.objects_single_view', 'av.egomotion', 'av.vlm',
--                     'av.objects_multi_view'). For per-camera fan-out checkers, the camera identity is stored
--                     separately in camera_name (NOT embedded in checker_name).
--   camera_name     - Full RDS camera stream id (e.g., 'camera_front_wide_120fov') for per-camera (fanned-out)
--                     checker executions. NULL for non-parameterized checkers such as 'av.objects_multi_view'.
--   start_time      - Best available estimate of when the checker began processing. For STREAMING-dispatched
--                     checkers (av.egomotion, av.objects_single_view, av.objects_multi_view), this is refined by
--                     the arbitrator's streaming dispatcher to the moment the checker emitted {"event":"accepted"}
--                     on its /process/stream NDJSON body (i.e. the actual acceptance moment, recorded via
--                     record.accepted()). For SYNC-dispatched checkers (av.vlm, default /process), it is the
--                     row-insertion moment, which is approximately the wave-loop dispatch moment.
--   end_time        - When checker execution completed
--   duration_ms     - Checker processing time in milliseconds
--   status          - Execution state. One of:
--                       'queued'      - Row inserted; either dependencies are not yet met or the job is waiting on
--                                       the per-checker gate / scheduler. Also covers post-503 rebound (re-queued
--                                       for another try).
--                       'dispatched'  - HTTP request sent to the checker; awaiting accepted (streaming) or HTTP 200
--                                       (sync).
--                       'in_progress' - Checker confirmed acceptance and is processing. ``start_time`` is set /
--                                       refined at this transition.
--                       'success'     - Terminal: response stored in ``response_json``.
--                       'fail'        - Terminal: checker error or non-503 5xx / generic exception.
--                       'timeout'     - Terminal: per-call HTTP timeout fired.
--                       'skipped'     - Terminal: a dependency hit a non-success terminal state, so this job was
--                                       never dispatched.
--   request_json    - Request payload sent to the checker
--   response_json   - Response payload received from the checker
--   error_message   - Error details if status is 'fail'
--   output_metadata - Additional structured output data (JSONB for indexing)
--   version         - Checker service version string
--   commit_sha      - Git commit SHA of the checker service

CREATE TABLE IF NOT EXISTS checker_executions (
    execution_id    INTEGER     GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id      INTEGER     NOT NULL,
    checker_name    VARCHAR     NOT NULL,
    camera_name     VARCHAR,
    start_time      TIMESTAMPTZ NOT NULL,
    end_time        TIMESTAMPTZ NOT NULL,
    duration_ms     INTEGER     NOT NULL,
    status          VARCHAR     NOT NULL,
    request_json    JSON        NOT NULL,
    response_json   JSON        NOT NULL,
    error_message   TEXT,
    output_metadata JSONB,
    version         VARCHAR     NOT NULL,
    commit_sha      VARCHAR(64) NOT NULL,
    CONSTRAINT fk_checker_request
        FOREIGN KEY (request_id)
        REFERENCES arbitrator_executions(request_id)
);

CREATE INDEX IF NOT EXISTS idx_checker_executions_request_id ON checker_executions(request_id);
CREATE INDEX IF NOT EXISTS idx_checker_executions_checker_name ON checker_executions(checker_name);
CREATE INDEX IF NOT EXISTS idx_checker_executions_camera_name ON checker_executions(camera_name);
CREATE INDEX IF NOT EXISTS idx_checker_executions_status ON checker_executions(status);
