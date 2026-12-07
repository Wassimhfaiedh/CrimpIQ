import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

DB_PATH = Path(os.getenv('DATABASE_PATH', str(Path(__file__).parent / 'crimpiq.db')))

@contextmanager
def connection():
    with closing(sqlite3.connect(DB_PATH, timeout=30)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys = ON')
        with conn:
            yield conn


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connection() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL, crimp_id TEXT NOT NULL,
            signal TEXT NOT NULL, prediction TEXT NOT NULL,
            confidence REAL NOT NULL, probabilities TEXT NOT NULL,
            model_version TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(batch_id, crimp_id))''')
        conn.execute('''CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id INTEGER NOT NULL UNIQUE,
            human_decision TEXT NOT NULL CHECK(human_decision IN ('OK', 'NOK')),
            defect_type TEXT, reviewed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (inspection_id) REFERENCES inspections(id))''')
        # Preserve existing database and add missing fields, if needed.
        columns = {row['name'] for row in conn.execute('PRAGMA table_info(inspections)')}
        if 'actual_class' not in columns:
            conn.execute('ALTER TABLE inspections ADD COLUMN actual_class TEXT')
        conn.execute('''CREATE TABLE IF NOT EXISTS batches (
            batch_id TEXT PRIMARY KEY, filename TEXT NOT NULL,
            latency_ms REAL, model_version TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP)''')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_inspections_batch ON inspections(batch_id)')
    print('Database initialized successfully')


def save_batch(batch_id, products, model_version, filename, latency_ms):
    # One transaction: either all records are saved, or none are saved.
    with connection() as conn:
        conn.execute('INSERT INTO batches (batch_id, filename, latency_ms, model_version) VALUES (?, ?, ?, ?)',
                     (batch_id, filename, latency_ms, model_version))
        for p in products:
            cursor = conn.execute('''INSERT INTO inspections
                (batch_id, crimp_id, signal, prediction, confidence, probabilities, model_version, actual_class)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                (batch_id, p['crimp_id'], json.dumps(p['signal']), p['prediction'],
                 p['confidence'], json.dumps(p['probabilities']), model_version, p['actual_class']))
            p['inspection_id'] = cursor.lastrowid
            p['human_decision'] = None
            p['defect_type'] = None
            p['reviewed_at'] = None


def get_history(limit=100):
    with connection() as conn:
        rows = conn.execute('''SELECT i.id AS inspection_id, i.batch_id, i.crimp_id,
            i.prediction, i.confidence, i.model_version, i.created_at,
            i.actual_class, f.human_decision, f.defect_type, f.reviewed_at
            FROM inspections i LEFT JOIN feedback f ON f.inspection_id = i.id
            ORDER BY i.id DESC LIMIT ?''', (limit,)).fetchall()
        return [dict(row) for row in rows]


def get_batches(limit=100):
    with connection() as conn:
        rows = conn.execute('''SELECT i.batch_id, b.filename,
            MIN(i.created_at) AS created_at, COUNT(*) AS total,
            SUM(CASE WHEN i.prediction = 'OK' THEN 1 ELSE 0 END) AS normal_count,
            SUM(CASE WHEN i.prediction <> 'OK' THEN 1 ELSE 0 END) AS defective_count,
            COUNT(f.id) AS reviewed_count
            FROM inspections i LEFT JOIN batches b ON b.batch_id = i.batch_id
            LEFT JOIN feedback f ON f.inspection_id = i.id
            GROUP BY i.batch_id ORDER BY MAX(i.id) DESC LIMIT ?''', (limit,)).fetchall()
        return [dict(row) for row in rows]


def get_batch(batch_id):
    with connection() as conn:
        rows = conn.execute('''SELECT i.*, f.human_decision, f.defect_type, f.reviewed_at
            FROM inspections i LEFT JOIN feedback f ON f.inspection_id = i.id
            WHERE i.batch_id = ? ORDER BY i.id''', (batch_id,)).fetchall()
        if not rows:
            return None
        metadata = conn.execute('SELECT * FROM batches WHERE batch_id = ?', (batch_id,)).fetchone()
        return [dict(row) for row in rows], dict(metadata) if metadata else {}


def save_feedback(inspection_id, human_decision, defect_type):
    with connection() as conn:
        if not conn.execute('SELECT 1 FROM inspections WHERE id = ?', (inspection_id,)).fetchone():
            return None
        # Store the latest operator decision; never overwrite the AI prediction.
        conn.execute('''INSERT INTO feedback (inspection_id, human_decision, defect_type)
            VALUES (?, ?, ?) ON CONFLICT(inspection_id) DO UPDATE SET
            human_decision = excluded.human_decision, defect_type = excluded.defect_type,
            reviewed_at = CURRENT_TIMESTAMP''', (inspection_id, human_decision, defect_type))
        return dict(conn.execute('SELECT * FROM feedback WHERE inspection_id = ?', (inspection_id,)).fetchone())


def delete_batch(batch_id):
    with connection() as conn:
        conn.execute('BEGIN IMMEDIATE')
        feedback = conn.execute('DELETE FROM feedback WHERE inspection_id IN (SELECT id FROM inspections WHERE batch_id = ?)', (batch_id,)).rowcount
        inspections = conn.execute('DELETE FROM inspections WHERE batch_id = ?', (batch_id,)).rowcount
        batches = conn.execute('DELETE FROM batches WHERE batch_id = ?', (batch_id,)).rowcount
        return {'batches': batches, 'inspections': inspections, 'feedback': feedback}


def clear_history():
    with connection() as conn:
        conn.execute('BEGIN IMMEDIATE')
        feedback = conn.execute('DELETE FROM feedback').rowcount
        inspections = conn.execute('DELETE FROM inspections').rowcount
        batches = conn.execute('DELETE FROM batches').rowcount
        return {'batches': batches, 'inspections': inspections, 'feedback': feedback}


if __name__ == '__main__':
    init_db()
