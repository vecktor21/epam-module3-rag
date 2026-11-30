import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
start = time.time()
r = client.post("/query", json={"question": "какой юридический адрес поставщика?"})
d = r.json()
sys.stdout.write("ANSWER: %s\n" % d["answer"])
sys.stdout.write("TOP SOURCES: %r\n" % [s["source"] for s in d["sources"]])
sys.stdout.write("%.0fs\n" % (time.time() - start))
assert "Лободы" in d["sources"][0]["text"]
sys.stdout.write("LIVE QUERY GATE PASSED\n")
