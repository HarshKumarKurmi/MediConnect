"""Isolated checks for synthetic/external database selection safety."""

import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_DATABASE = (PROJECT_ROOT / "data" / "mediconnect.db").resolve()
REAL_DEMO_DATABASE = (PROJECT_ROOT / "data" / "mediconnect_real_demo.db").resolve()


def run_python(source, *, database_path=None):
    environment = os.environ.copy()
    environment.pop("MEDICONNECT_DB_PATH", None)
    if database_path is not None:
        environment["MEDICONNECT_DB_PATH"] = str(database_path)
    return subprocess.run(
        [sys.executable, "-c", source],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )


def sqlite_snapshot(path):
    connection = sqlite3.connect(path)
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

        def count(table_name):
            if table_name not in tables:
                return 0
            return connection.execute(
                f"SELECT COUNT(*) FROM {table_name}"
            ).fetchone()[0]

        resources = []
        if "hospital_resources" in tables:
            resources = list(connection.execute(
                "SELECT hospital_id, available_general_beds, "
                "available_icu_beds, available_emergency_beds, "
                "ventilators_available, oxygen_units "
                "FROM hospital_resources ORDER BY hospital_id"
            ))
        return {
            "hospitals": count("hospitals"),
            "patients": count("patients"),
            "accounts": count("patient_accounts"),
            "resources": resources,
            "tables": tables,
        }
    finally:
        connection.close()


def make_structural_test_database(path):
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            """
            CREATE TABLE hospitals (
                hospital_id INTEGER PRIMARY KEY,
                hospital_name VARCHAR NOT NULL,
                latitude FLOAT,
                longitude FLOAT,
                total_beds INTEGER NOT NULL
            );
            INSERT INTO hospitals VALUES (1, 'External marker', 1, 1, 10);
            CREATE TABLE hospital_resources (
                resource_id INTEGER PRIMARY KEY,
                hospital_id INTEGER NOT NULL UNIQUE,
                available_general_beds INTEGER NOT NULL,
                available_icu_beds INTEGER NOT NULL,
                available_emergency_beds INTEGER NOT NULL,
                total_general_beds INTEGER NOT NULL,
                total_icu_beds INTEGER NOT NULL,
                total_emergency_beds INTEGER NOT NULL,
                ventilators_available INTEGER NOT NULL,
                oxygen_units INTEGER NOT NULL,
                total_ventilators INTEGER NOT NULL,
                total_oxygen_units INTEGER NOT NULL,
                operation_theatres INTEGER,
                hospital_load FLOAT NOT NULL,
                avg_waiting_time_minutes INTEGER NOT NULL,
                patient_queue_length INTEGER NOT NULL
            );
            INSERT INTO hospital_resources VALUES
                (1, 1, 4, 2, 1, 8, 4, 2, 9, 10, 90, 100, NULL, 0, 0, 0);
            CREATE TABLE patients (
                patient_id INTEGER PRIMARY KEY,
                age INTEGER NOT NULL,
                symptoms VARCHAR NOT NULL,
                severity_score INTEGER NOT NULL,
                priority VARCHAR NOT NULL,
                department VARCHAR NOT NULL,
                care_level VARCHAR NOT NULL,
                predicted_los FLOAT NOT NULL,
                requires_ventilator INTEGER NOT NULL,
                requires_oxygen INTEGER NOT NULL,
                allocated_hospital_id INTEGER
            );
            """
        )
        connection.commit()
    finally:
        connection.close()


before_live = sqlite_snapshot(SYNTHETIC_DATABASE)
before_demo = sqlite_snapshot(REAL_DEMO_DATABASE)

with tempfile.TemporaryDirectory() as temporary_directory:
    temporary_directory = Path(temporary_directory)
    external_path = temporary_directory / "external.db"
    external_path.touch()
    relative_path = os.path.relpath(external_path, PROJECT_ROOT)

    default_result = run_python(
        "from pathlib import Path; import utils.database as d; "
        "assert d.DATABASE_PATH == d.REAL_DEMO_DATABASE_PATH.resolve(); "
        "assert d.DATABASE_MODE == 'real_demo'; "
        "assert d.SessionLocal.kw['bind'] is d.engine; "
        "print(d.DATABASE_PATH)"
    )
    assert default_result.returncode == 0, default_result.stderr
    assert "Database mode: real_demo" in default_result.stdout
    assert "selection: default" in default_result.stdout

    explicit_demo_result = run_python(
        "import utils.database as d; from pathlib import Path; "
        "assert d.DATABASE_PATH == Path(r'''%s''').resolve(); "
        "assert d.DATABASE_MODE == 'real_demo'" % REAL_DEMO_DATABASE,
        database_path=REAL_DEMO_DATABASE,
    )
    assert explicit_demo_result.returncode == 0, explicit_demo_result.stderr

    explicit_synthetic_result = run_python(
        "import utils.database as d; from pathlib import Path; "
        "assert d.DATABASE_PATH == Path(r'''%s''').resolve(); "
        "assert d.DATABASE_MODE == 'synthetic'" % SYNTHETIC_DATABASE,
        database_path=SYNTHETIC_DATABASE,
    )
    assert explicit_synthetic_result.returncode == 0, explicit_synthetic_result.stderr

    relative_result = run_python(
        "import utils.database as d; from pathlib import Path; "
        "assert d.DATABASE_MODE == 'external'; "
        "assert d.DATABASE_PATH == Path(r'''%s''').resolve(); "
        "assert d.SessionLocal.kw['bind'] is d.engine; "
        "print(d.DATABASE_PATH)" % external_path,
        database_path=relative_path,
    )
    assert relative_result.returncode == 0, relative_result.stderr

    absolute_result = run_python(
        "import utils.database as d; from pathlib import Path; "
        "assert d.DATABASE_PATH == Path(r'''%s''').resolve(); "
        "assert d.DATABASE_MODE == 'external'" % external_path,
        database_path=external_path,
    )
    assert absolute_result.returncode == 0, absolute_result.stderr
    assert "selection: explicit override" in absolute_result.stdout

    missing_path = temporary_directory / "missing.db"
    missing_result = run_python(
        "import utils.database",
        database_path=missing_path,
    )
    assert missing_result.returncode != 0
    assert "does not exist" in missing_result.stderr.lower()
    assert not missing_path.exists()

    missing_default_result = run_python(
        "import utils.database as d; from pathlib import Path; "
        "d.REAL_DEMO_DATABASE_PATH = Path(r'''%s'''); "
        "d.os.environ.pop('MEDICONNECT_DB_PATH', None); "
        "d._resolve_database_path()" % missing_path,
    )
    assert missing_default_result.returncode != 0
    assert "default real-hospital demonstration database" in missing_default_result.stderr.lower()

    make_structural_test_database(external_path)
    external_before = sqlite_snapshot(external_path)
    external_result = run_python(
        "import utils.database as d; "
        "from sqlalchemy import inspect; "
        "i = inspect(d.engine); "
        "assert 'hospitals' in i.get_table_names(); "
        "assert d.DATABASE_MODE == 'external'",
        database_path=external_path,
    )
    assert external_result.returncode == 0, external_result.stderr
    external_after = sqlite_snapshot(external_path)
    assert external_after["resources"] == external_before["resources"]
    assert external_after["hospitals"] == external_before["hospitals"]
    connection = sqlite3.connect(external_path)
    try:
        patient_columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(patients)")
        }
    finally:
        connection.close()
    assert {"status", "allocated_at", "patient_account_id"} <= patient_columns

    # An empty external target receives no hospitals or copied patient data.
    empty_path = temporary_directory / "empty-external.db"
    empty_path.touch()
    empty_result = run_python(
        "import utils.database as d; import sqlite3; "
        "c = sqlite3.connect(d.DATABASE_PATH); "
        "assert c.execute(\"SELECT COUNT(*) FROM sqlite_master WHERE name='hospitals'\").fetchone()[0] == 0; "
        "assert c.execute(\"SELECT COUNT(*) FROM patient_accounts\").fetchone()[0] == 0",
        database_path=empty_path,
    )
    assert empty_result.returncode == 0, empty_result.stderr

    # The importer protects the fixed synthetic path even when an external
    # database is selected in the environment.
    importer_guard = run_python(
        "from scripts.import_real_hospitals import import_real_hospitals; "
        "import_real_hospitals(database_path=r'''%s''')" % SYNTHETIC_DATABASE
    )
    assert importer_guard.returncode != 0
    assert "refusing to import" in importer_guard.stderr.lower()

    # A real target selected through the environment remains a valid explicit
    # importer destination (the importer runs only in this temporary DB).
    import_target = temporary_directory / "import-target.db"
    import_target.touch()
    importer_result = run_python(
        "from scripts.import_real_hospitals import import_real_hospitals; "
        "import_real_hospitals(database_path=r'''%s''')" % import_target,
        database_path=import_target,
    )
    assert importer_result.returncode == 0, importer_result.stderr
    imported = sqlite_snapshot(import_target)
    assert imported["hospitals"] == 11
    assert imported["patients"] == 0
    assert imported["accounts"] == 0

    # The synthetic CSV migration script cannot be run against an external DB.
    migration_target = temporary_directory / "migration-target.db"
    migration_target.touch()
    migration_default_result = run_python(
        "import runpy; runpy.run_path('scripts/migrate_hospitals.py')"
    )
    assert migration_default_result.returncode != 0
    assert "explicit mediconnect_db_path" in migration_default_result.stderr.lower()
    migration_result = run_python(
        "import runpy; runpy.run_path('scripts/migrate_hospitals.py')",
        database_path=migration_target,
    )
    assert migration_result.returncode != 0
    assert "synthetic-only" in migration_result.stderr.lower()
    connection = sqlite3.connect(migration_target)
    try:
        migration_tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    finally:
        connection.close()
    assert migration_tables <= {"patient_accounts"}

    # Cookie names differ by mode, isolating numeric IDs across database files.
    default_cookie = run_python(
        "from app.app import app; "
        "assert app.config['SESSION_COOKIE_NAME'] == 'mediconnect_session_real_demo'"
    )
    assert default_cookie.returncode == 0, default_cookie.stderr
    external_cookie = run_python(
        "from app.app import app; "
        "assert app.config['SESSION_COOKIE_NAME'] == 'mediconnect_session_external'",
        database_path=external_path,
    )
    assert external_cookie.returncode == 0, external_cookie.stderr

after_live = sqlite_snapshot(SYNTHETIC_DATABASE)
assert after_live == before_live
after_demo = sqlite_snapshot(REAL_DEMO_DATABASE)
assert after_demo == before_demo

print("Database selection and isolation tests passed.")
