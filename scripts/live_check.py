import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingest import ingest_file
from app.store import get_vectorstore

with contextlib.redirect_stdout(io.StringIO()):
    counts = {
        f: ingest_file(f, (Path("store") / f).read_bytes())
        for f in [
            "contract_heat_2022.docx",
            "remote_work_policy.docx",
            "onboarding_guide.docx",
            "remote_work_training.pptx",
        ]
    }
sys.stdout.write("INGESTED: %r\n" % counts)
docs = get_vectorstore().similarity_search("какой юридический адрес поставщика?", k=4)
sys.stdout.write("TOP1: %s\n" % docs[0].page_content[:150])
sys.stdout.write("TOP1 META: %r\n" % docs[0].metadata)
assert "Лободы" in docs[0].page_content, "chapter-13 chunk not ranked first"
sys.stdout.write("GATE PASSED: top-1 contains the chapter-13 address\n")
