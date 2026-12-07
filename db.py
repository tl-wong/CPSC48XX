import sqlite3
from typing import Any, Dict, List, Optional
import pandas as pd

DB_PATH = "demo_data.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                temp_c REAL NOT NULL,
                humidity REAL NOT NULL,
                wind_kmh REAL NOT NULL,
                actual_pm2_5 REAL NOT NULL,
                predicted_pm2_5 REAL,
                abs_error REAL,
                rolling_mae REAL
            )
            """
        )
        conn.commit()


def insert_observation(row: Dict[str, Any]) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO observations (
                timestamp, source, temp_c, humidity, wind_kmh,
                actual_pm2_5, predicted_pm2_5, abs_error, rolling_mae
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["timestamp"],
                row["source"],
                row["temp_c"],
                row["humidity"],
                row["wind_kmh"],
                row["actual_pm2_5"],
                row.get("predicted_pm2_5"),
                row.get("abs_error"),
                row.get("rolling_mae"),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_latest_observation() -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM observations ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None


def get_recent_errors(window: int = 10) -> List[float]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT abs_error FROM observations
            WHERE abs_error IS NOT NULL
            ORDER BY id DESC LIMIT ?
            """,
            (window,),
        ).fetchall()
    errors = [float(r["abs_error"]) for r in rows if r["abs_error"] is not None]
    errors.reverse()
    return errors


def get_history_df(limit: int = 120) -> pd.DataFrame:
    with get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT id, timestamp, source, temp_c, humidity, wind_kmh,
                   actual_pm2_5, predicted_pm2_5, abs_error, rolling_mae
            FROM observations
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(limit,),
        )
    if df.empty:
        return df
    return df.iloc[::-1].reset_index(drop=True)
