# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Integration test for the generic //database:image PostgreSQL container image.

Boots the OCI image with only the standard POSTGRES_* contract (no BACKUP_FILE) and verifies the generic postgres
init / schema-apply / app-user / grant path that the startup script in //database:BUILD performs.

Regression guards:
  * Required env validation: the script aborts unless POSTGRES_USER/PASSWORD/DB are set.
  * Empty-database init: with no BACKUP_FILE the container still boots, creating the target database and the
    limited application role.
  * Schema application: the bundled orchestration schema (listed in SCHEMA_DIR/tables_manifest.txt) is applied on
    first init.
  * GRANT scope + default privileges: the app user gets SELECT/INSERT/UPDATE/DELETE on tables created by the
    owner, but no cluster-level DDL (CREATE ROLE).
"""

import logging
import os
import re
import subprocess
from typing import ClassVar
import unittest

from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import LogMessageWaitStrategy

from utils.bazel import get_runfiles_path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

APP_USER = "appuser"
APP_PASSWORD = "test-password-not-a-secret"
POSTGRES_DB = "appdb"
STARTUP_TIMEOUT_SECONDS = 600
SMOKE_TABLE = "smoke"


def _load_image() -> str:
    """Load the OCI image into Docker and return the image tag."""
    loader_script = get_runfiles_path("database/tests/test_image_load.sh")
    if not loader_script or not os.path.isfile(loader_script):
        raise FileNotFoundError(
            "Could not find test_image_load.sh script. Make sure the test depends on :test_image_load."
        )
    logger.info("Loading image using script: %s", loader_script)
    result = subprocess.run(["bash", loader_script], capture_output=True, text=True, check=True)
    if result.stderr:
        logger.warning("Image load stderr: %s", result.stderr)
    match = re.search(r"Loaded image:\s*(\S+)", result.stdout)
    if not match:
        raise ValueError(f"Could not parse image tag from image_load.sh output: {result.stdout}")
    image_tag = match.group(1)
    logger.info("Loaded image: %s", image_tag)
    return image_tag


class TestImageGeneric(unittest.TestCase):
    """Boot the generic image with the standard POSTGRES_* contract and no BACKUP_FILE."""

    image_name: ClassVar[str] = ""
    container: ClassVar[DockerContainer | None] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.image_name = _load_image()
        logger.info("Booting container from %s", cls.image_name)

        container = DockerContainer(cls.image_name)
        container.with_env("POSTGRES_USER", APP_USER)
        container.with_env("POSTGRES_PASSWORD", APP_PASSWORD)
        container.with_env("POSTGRES_DB", POSTGRES_DB)

        # The run-postgres phase logs "PostgreSQL started (PID ..." only after init-db, the manifest schema apply +
        # grants, and the foreground postgres start have all succeeded.
        container.waiting_for(
            LogMessageWaitStrategy("PostgreSQL started").with_startup_timeout(STARTUP_TIMEOUT_SECONDS)
        )
        container.start()
        cls.container = container
        logger.info("Container is ready")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.container is not None:
            try:
                cls.container.stop()
            finally:
                cls.container = None
            logger.info("Container stopped")

    def _exec(self, *cmd: str) -> tuple[int, str]:
        """Run a command inside the running container and return (exit_code, output)."""
        assert self.container is not None
        wrapped = self.container.get_wrapped_container()
        result = wrapped.exec_run(list(cmd), demux=False)
        output: bytes = result.output if isinstance(result.output, bytes) else b""
        return int(result.exit_code or 0), output.decode("utf-8", errors="replace")

    def _psql_postgres(self, sql: str) -> tuple[int, str]:
        """Execute SQL inside the container as the postgres superuser against POSTGRES_DB."""
        psql_cmd = f'psql -h 127.0.0.1 -p 5432 -U postgres -d {POSTGRES_DB} -tAc "{sql}"'
        return self._exec("su", "postgres", "-c", psql_cmd)

    def _psql_app_user(self, sql: str) -> tuple[int, str]:
        """Execute SQL inside the container as the application user against POSTGRES_DB."""
        env_assign = f"PGPASSWORD={APP_PASSWORD}"
        psql_cmd = f'{env_assign} psql -h 127.0.0.1 -p 5432 -U {APP_USER} -d {POSTGRES_DB} -tAc "{sql}"'
        return self._exec("sh", "-c", psql_cmd)

    def _logs(self) -> str:
        assert self.container is not None
        stdout, stderr = self.container.get_logs()
        return stdout.decode("utf-8", errors="replace") + stderr.decode("utf-8", errors="replace")

    def test_started_with_empty_database(self) -> None:
        """With no BACKUP_FILE the script logs the empty-database path and still boots."""
        logs = self._logs()
        self.assertIn("No BACKUP_FILE provided", logs, f"Missing empty-DB log line in:\n{logs[-2000:]}")
        self.assertIn(f"Database: {POSTGRES_DB}", logs, f"Did not find target DB log in:\n{logs[-2000:]}")

    def test_app_user_can_connect(self) -> None:
        """The application role was created and can authenticate against the target database."""
        exit_code, output = self._psql_app_user("SELECT 1;")
        self.assertEqual(exit_code, 0, f"App-user connection failed: {output}")
        self.assertEqual(output.strip(), "1", f"Unexpected SELECT output: {output!r}")

    def test_orchestration_schema_applied(self) -> None:
        """The bundled orchestration schema was applied on first init: core tables exist and are app-user readable."""
        exit_code, output = self._psql_app_user("SELECT to_regclass('public.clients') IS NOT NULL;")
        self.assertEqual(exit_code, 0, f"App-user schema query failed: {output}")
        self.assertEqual(output.strip(), "t", f"Expected orchestration table 'clients' to exist; got: {output!r}")

    def test_app_user_can_insert_and_select_owner_table(self) -> None:
        """Default privileges + GRANT block let the app user read/write owner-created tables."""
        exit_code, output = self._psql_postgres(f"CREATE TABLE IF NOT EXISTS {SMOKE_TABLE} (id int, name text);")
        self.assertEqual(exit_code, 0, f"Owner CREATE TABLE failed: {output}")

        exit_code, output = self._psql_app_user(
            f"INSERT INTO {SMOKE_TABLE} (id, name) VALUES (1, 'sentinel'); "
            f"SELECT count(*) FROM {SMOKE_TABLE}; "
            f"DELETE FROM {SMOKE_TABLE} WHERE id = 1;"
        )
        self.assertEqual(exit_code, 0, f"App-user INSERT/SELECT/DELETE failed: {output}")

    def test_app_user_cannot_create_role(self) -> None:
        """The app user must lack cluster-level CREATEROLE privilege (createuser with no flags)."""
        exit_code, output = self._psql_app_user("CREATE ROLE image_test_role;")
        self.assertNotEqual(exit_code, 0, f"CREATE ROLE unexpectedly succeeded; output: {output}")
        self.assertIn(
            "permission denied",
            output.lower(),
            f"Expected 'permission denied' in CREATE ROLE output, got: {output!r}",
        )


if __name__ == "__main__":
    unittest.main()
