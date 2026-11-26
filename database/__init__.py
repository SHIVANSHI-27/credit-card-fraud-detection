"""SQLite persistence layer for SentinelGuard transactions, predictions, and batch audits."""

from database.connection import DatabaseError, get_connection
from database.schema import initialize_database

__all__ = ["DatabaseError", "get_connection", "initialize_database"]
