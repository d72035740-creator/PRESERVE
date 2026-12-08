"""Hash-addressed, bounded evidence intake and byte audit."""

import sqlite3
from base64 import b64decode
from binascii import Error
from contextlib import closing
from hashlib import sha256
from typing import Literal

from preserve.schemas import EvidenceReference
from preserve.schemas.base import Contract

from .history import EvidenceHistory

MAX_BYTES = 4 * 1024 * 1024


class ByteAudit(Contract):
    reference: EvidenceReference
    status: Literal["verified", "missing_bytes", "digest_mismatch", "unhashed"]


class EvidenceBytes:
    def __init__(self, history: EvidenceHistory) -> None:
        self.history = history
        with closing(history._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS evidence_blobs (digest TEXT PRIMARY KEY, body BLOB)"
            )

    def upload(self, encoded: str, digest: str) -> str:
        if len(encoded) > 4 * ((MAX_BYTES + 2) // 3):
            raise ValueError("evidence exceeds upload limit")
        try:
            data = b64decode(encoded, validate=True)
        except Error as exc:
            raise ValueError("invalid base64 evidence") from exc
        if not 0 < len(data) <= MAX_BYTES:
            raise ValueError("invalid evidence length")
        if sha256(data).hexdigest() != digest:
            raise ValueError("evidence digest mismatch")
        with closing(self.history._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute(
                "SELECT body FROM evidence_blobs WHERE digest=?", (digest,)
            ).fetchone()
            if current is not None and current[0] != data:
                raise ValueError("stored evidence bytes are inconsistent")
            db.execute("INSERT OR IGNORE INTO evidence_blobs VALUES (?,?)", (digest, data))
        return digest

    @staticmethod
    def check(
        db: sqlite3.Connection, references: tuple[EvidenceReference, ...]
    ) -> tuple[ByteAudit, ...]:
        results = []
        for ref in references:
            status: Literal["verified", "missing_bytes", "digest_mismatch", "unhashed"]
            if ref.sha256 is None:
                status = "unhashed"
            else:
                row = db.execute(
                    "SELECT body FROM evidence_blobs WHERE digest=?", (ref.sha256,)
                ).fetchone()
                status = (
                    "missing_bytes"
                    if row is None
                    else "verified"
                    if sha256(row[0]).hexdigest() == ref.sha256
                    else "digest_mismatch"
                )
            results.append(ByteAudit(reference=ref, status=status))
        return tuple(results)
