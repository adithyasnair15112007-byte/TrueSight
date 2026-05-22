"""
TrueSight - Database Manager
SQLite-based storage for user registration and attendance logging.
"""

import sqlite3
import csv
import os
from datetime import datetime, timedelta


class DatabaseManager:
    """Manages SQLite database for users and attendance records."""

    def __init__(self, db_path="truesight.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        """Create users and attendance tables if they don't exist."""
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                confidence REAL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        self.conn.commit()

    # ── User Operations ──────────────────────────────────────

    def add_user(self, name):
        """Register a new user. Returns the user ID."""
        cursor = self.conn.cursor()
        try:
            cursor.execute("INSERT INTO users (name) VALUES (?)", (name,))
            self.conn.commit()
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            # User already exists, return their ID
            cursor.execute("SELECT id FROM users WHERE name = ?", (name,))
            row = cursor.fetchone()
            return row["id"] if row else None

    def get_all_users(self):
        """Return list of all registered users as dicts."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT id, name, created_at FROM users ORDER BY name")
        return [dict(row) for row in cursor.fetchall()]

    def get_user_by_id(self, user_id):
        """Get user name by their ID."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT name FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
        return row["name"] if row else None

    def get_user_count(self):
        """Return total number of registered users."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM users")
        return cursor.fetchone()["count"]

    def delete_user(self, user_id):
        """Delete a user and all their attendance records."""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM attendance WHERE user_id = ?", (user_id,))
        cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
        self.conn.commit()

    # ── Attendance Operations ────────────────────────────────

    def is_duplicate(self, user_id, time_window_minutes=30):
        """Check if user was already logged within the time window."""
        cursor = self.conn.cursor()
        cutoff = datetime.now() - timedelta(minutes=time_window_minutes)
        cursor.execute(
            "SELECT COUNT(*) as count FROM attendance WHERE user_id = ? AND timestamp > ?",
            (user_id, cutoff.strftime("%Y-%m-%d %H:%M:%S"))
        )
        return cursor.fetchone()["count"] > 0

    def log_attendance(self, user_id, name, confidence=None, time_window_minutes=30):
        """
        Log attendance for a user. Returns True if logged, False if duplicate.
        Prevents duplicate entries within the specified time window.
        """
        if self.is_duplicate(user_id, time_window_minutes):
            return False

        cursor = self.conn.cursor()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            "INSERT INTO attendance (user_id, name, timestamp, confidence) VALUES (?, ?, ?, ?)",
            (user_id, name, now, confidence)
        )
        self.conn.commit()
        return True

    def get_attendance_logs(self, limit=100, date_filter=None):
        """Fetch attendance records, optionally filtered by date."""
        cursor = self.conn.cursor()
        if date_filter:
            cursor.execute(
                "SELECT name, timestamp, confidence FROM attendance "
                "WHERE DATE(timestamp) = ? ORDER BY timestamp DESC LIMIT ?",
                (date_filter, limit)
            )
        else:
            cursor.execute(
                "SELECT name, timestamp, confidence FROM attendance "
                "ORDER BY timestamp DESC LIMIT ?",
                (limit,)
            )
        return [dict(row) for row in cursor.fetchall()]

    def get_today_attendance_count(self):
        """Return count of attendance records logged today."""
        cursor = self.conn.cursor()
        today = datetime.now().strftime("%Y-%m-%d")
        cursor.execute(
            "SELECT COUNT(*) as count FROM attendance WHERE DATE(timestamp) = ?",
            (today,)
        )
        return cursor.fetchone()["count"]

    def export_to_csv(self, filepath="attendance_export.csv"):
        """Export all attendance records to a CSV file."""
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT a.name, a.timestamp, a.confidence "
            "FROM attendance a ORDER BY a.timestamp DESC"
        )
        rows = cursor.fetchall()

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "Time", "Confidence"])
            for row in rows:
                ts = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")
                writer.writerow([
                    row["name"],
                    ts.strftime("%Y-%m-%d"),
                    ts.strftime("%H:%M:%S"),
                    f"{row['confidence']:.1f}" if row["confidence"] else "N/A"
                ])
        return filepath, len(rows)

    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
