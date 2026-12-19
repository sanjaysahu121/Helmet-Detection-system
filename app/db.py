import os
from datetime import datetime, timezone
from typing import Any

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import PyMongoError


def _load_mongo_config() -> tuple[str, str]:
    default_uri = ""
    default_db = "helmet_surveillance_db"

    try:
        from config.mongo_local import LOCAL_MONGO_DB, LOCAL_MONGO_URI

        if LOCAL_MONGO_URI:
            default_uri = str(LOCAL_MONGO_URI).strip()
        if LOCAL_MONGO_DB:
            default_db = str(LOCAL_MONGO_DB).strip()
    except Exception:
        pass

    env_uri = (os.getenv("MONGO_URI") or os.getenv("MONGODB_URI") or "").strip()
    env_db = (os.getenv("MONGO_DB") or "").strip()

    final_uri = env_uri or default_uri
    final_db = env_db or default_db
    return final_uri, final_db


class HelmetMongoStore:
    """Safe MongoDB persistence wrapper for YOLO26 Helmet Detection."""

    def __init__(self, uri: str | None = None, db_name: str | None = None) -> None:
        cfg_uri, cfg_db = _load_mongo_config()
        self.uri = (uri or cfg_uri or "").strip()
        self.db_name = (db_name or cfg_db or "helmet_surveillance_db").strip()
        self.client: MongoClient | None = None
        self.db = None
        self.connected = False
        self.last_error: str | None = None
        self._connect()

    def _connect(self) -> None:
        if not self.uri:
            self.connected = False
            self.last_error = "No MONGO_URI or config/mongo_local.py URI configured."
            return

        try:
            self.client = MongoClient(self.uri, serverSelectionTimeoutMS=3000)
            self.client.admin.command("ping")
            self.db = self.client[self.db_name]
            self._init_collections_and_indexes()
            self.connected = True
            self.last_error = None
        except PyMongoError as err:
            self.connected = False
            self.last_error = str(err)

    def _init_collections_and_indexes(self) -> None:
        if self.db is None:
            return

        existing = set(self.db.list_collection_names())
        for col_name in ("cameras", "detection_logs", "violation_alerts"):
            if col_name not in existing:
                self.db.create_collection(col_name)

        if self.db["cameras"].count_documents({}) == 0:
            self.db["cameras"].insert_many([
                {"camera_id": "CAM_0", "zone": "Main Gate", "status": "Active"},
                {"camera_id": "CAM_1", "zone": "Shop Floor", "status": "Standby"},
            ])

        self.db["detection_logs"].create_index([("created_at", DESCENDING)])
        self.db["detection_logs"].create_index([("Source", ASCENDING), ("No Helmet", DESCENDING)])
        self.db["violation_alerts"].create_index([("created_at", DESCENDING)])
        self.db["violation_alerts"].create_index([("status", ASCENDING), ("camera_id", ASCENDING)])

    def is_ready(self) -> bool:
        if not self.connected or self.db is None:
            self._connect()
        return self.connected

    def update_camera_status(self, camera_index: int, status: str) -> None:
        if not self.is_ready():
            return
        try:
            self.db["cameras"].update_one(
                {"camera_id": f"CAM_{camera_index}"},
                {"$set": {"status": status, "updated_at": datetime.now(timezone.utc)}},
                upsert=True,
            )
        except PyMongoError:
            self.connected = False

    def insert_detection_log(self, entry: dict[str, Any], raw_detections: list[dict[str, Any]]) -> str | None:
        if not self.is_ready():
            return None
        try:
            doc = {
                **entry,
                "created_at": datetime.now(timezone.utc),
                "detections": raw_detections,
            }
            res = self.db["detection_logs"].insert_one(doc)
            return str(res.inserted_id)
        except PyMongoError:
            self.connected = False
            return None

    def insert_violation_alert(self, alert_doc: dict[str, Any]) -> str | None:
        if not self.is_ready():
            return None
        try:
            doc = {
                **alert_doc,
                "camera_id": alert_doc.get("camera_id", "CAM_0"),
                "status": "Open",
                "created_at": datetime.now(timezone.utc),
            }
            res = self.db["violation_alerts"].insert_one(doc)
            return str(res.inserted_id)
        except PyMongoError:
            self.connected = False
            return None

    def get_recent_history(self, limit: int = 100, violations_only: bool = False) -> list[dict[str, Any]]:
        if not self.is_ready():
            return []
        try:
            query = {"No Helmet": {"$gt": 0}} if violations_only else {}
            cursor = (
                self.db["detection_logs"]
                .find(query, {"_id": 0, "created_at": 0, "detections": 0})
                .sort("created_at", DESCENDING)
                .limit(limit)
            )
            return list(cursor)
        except PyMongoError:
            self.connected = False
            return []

    def get_recent_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.is_ready():
            return []
        try:
            cursor = (
                self.db["violation_alerts"]
                .find({}, {"_id": 0, "created_at": 0})
                .sort("created_at", DESCENDING)
                .limit(limit)
            )
            return list(cursor)
        except PyMongoError:
            self.connected = False
            return []

    def get_compliance_summary(self) -> dict[str, Any]:
        if not self.is_ready():
            return {}
        try:
            pipeline = [
                {
                    "$group": {
                        "_id": None,
                        "total_helmet": {"$sum": "$Helmet"},
                        "total_no_helmet": {"$sum": "$No Helmet"},
                        "avg_latency_ms": {"$avg": "$Latency (ms)"},
                    }
                },
                {
                    "$project": {
                        "_id": 0,
                        "total_helmet": 1,
                        "total_no_helmet": 1,
                        "avg_latency_ms": {"$round": ["$avg_latency_ms", 1]},
                    }
                },
            ]
            rows = list(self.db["detection_logs"].aggregate(pipeline))
            return rows[0] if rows else {}
        except PyMongoError:
            self.connected = False
            return {}

    def clear_all(self) -> None:
        if not self.is_ready():
            return
        try:
            self.db["detection_logs"].delete_many({})
            self.db["violation_alerts"].delete_many({})
        except PyMongoError:
            self.connected = False


if __name__ == "__main__":
    store = HelmetMongoStore()
    print("Mongo Connected:", store.connected)
    if store.last_error:
        print("Info/Error:", store.last_error)
    if store.connected and store.db is not None:
        print("Database:", store.db_name)
        print("Collections:", store.db.list_collection_names())