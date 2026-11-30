import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine, text

from app import config
from app.ingest import ingest_file
from app.store import ensure_index

ensure_index()
engine = create_engine(config.PG_CONNECTION_STRING)


def count(source=None):
    with engine.connect() as conn:
        if source:
            return conn.execute(
                text("SELECT count(*) FROM langchain_pg_embedding WHERE cmetadata->>'source'=:s"),
                {"s": source},
            ).scalar()
        return conn.execute(text("SELECT count(*) FROM langchain_pg_embedding")).scalar()


before = count()
ingested = ingest_file("remote_work_policy.docx", (Path("store") / "remote_work_policy.docx").read_bytes())
after = count()
print("total before/after re-ingest:", before, after)
print("re-ingested chunks:", ingested, "rows for source:", count("remote_work_policy.docx"))
assert before == after, "re-ingest must replace, not duplicate"
assert count("remote_work_policy.docx") == ingested
print("OVERRIDE OK")
