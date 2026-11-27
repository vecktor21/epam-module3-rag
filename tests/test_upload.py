import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app import config, ingest
from app.main import app


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_openapi_exposes_binary_file_array(self):
        schema = self.client.get("/openapi.json").json()
        content = schema["paths"]["/upload"]["post"]["requestBody"]["content"]
        reference = content["multipart/form-data"]["schema"]["$ref"]
        body = schema["components"]["schemas"][reference.rsplit("/", 1)[-1]]
        self.assertIn("files", body["required"])
        self.assertEqual(body["properties"]["files"]["type"], "array")
        self.assertEqual(
            body["properties"]["files"]["items"],
            {"type": "string", "format": "binary"},
        )

    def test_multipart_upload_and_same_filename_replacement(self):
        vectors = {}
        deleted = []
        parsed = []

        def parse(filename, content):
            parsed.append((filename, content))
            return [Document(page_content=content.decode(), metadata={"source": filename})]

        def delete_source(filename):
            deleted.append(filename)
            vectors.pop(filename, None)

        class VectorStore:
            def add_documents(self, documents, ids):
                for document, document_id in zip(documents, ids):
                    vectors[document.metadata["source"]] = (document, document_id)

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(config, "LOCAL_STORE_DIR", Path(directory)),
                patch.object(ingest, "parse_and_chunk", side_effect=parse),
                patch.object(ingest, "ensure_index"),
                patch.object(ingest, "check_dimension"),
                patch.object(ingest, "delete_source", side_effect=delete_source),
                patch.object(ingest, "get_vectorstore", return_value=VectorStore()),
            ):
                response = self.client.post(
                    "/upload",
                    files=[
                        ("files", ("policy.docx", b"first version")),
                        ("files", ("slides.PPTX", b"slides")),
                    ],
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), {"results": [
                    {"file": "policy.docx", "chunks": 1, "status": "ingested"},
                    {"file": "slides.PPTX", "chunks": 1, "status": "ingested"},
                ]})
                self.assertEqual((Path(directory) / "policy.docx").read_bytes(), b"first version")
                self.assertEqual((Path(directory) / "slides.PPTX").read_bytes(), b"slides")

                response = self.client.post(
                    "/upload", files=[("files", ("policy.docx", b"new version"))]
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual((Path(directory) / "policy.docx").read_bytes(), b"new version")
                self.assertEqual(vectors["policy.docx"][0].page_content, "new version")
                self.assertEqual(vectors["policy.docx"][0].metadata["chunk"], 0)
                self.assertEqual(vectors["policy.docx"][1], "policy.docx::0")
                self.assertEqual(deleted, ["policy.docx", "slides.PPTX", "policy.docx"])
                self.assertEqual(parsed, [
                    ("policy.docx", b"first version"),
                    ("slides.PPTX", b"slides"),
                    ("policy.docx", b"new version"),
                ])

    def test_sample_documents_are_parsed_and_ingested(self):
        samples = Path(__file__).resolve().parent.parent / "sample_docs"
        document = (samples / "onboarding_guide.docx").read_bytes()
        presentation = (samples / "remote_work_training.pptx").read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(config, "LOCAL_STORE_DIR", Path(directory)),
                patch.object(ingest, "ensure_index"),
                patch.object(ingest, "check_dimension"),
                patch.object(ingest, "delete_source"),
                patch.object(ingest, "get_vectorstore") as get_vectorstore,
            ):
                response = self.client.post(
                    "/upload",
                    files=[
                        ("files", ("onboarding_guide.docx", document)),
                        ("files", ("remote_work_training.pptx", presentation)),
                    ],
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertTrue(all(result["chunks"] > 0 for result in response.json()["results"]))
                self.assertEqual(get_vectorstore.return_value.add_documents.call_count, 2)
                self.assertEqual((Path(directory) / "onboarding_guide.docx").read_bytes(), document)
                self.assertEqual((Path(directory) / "remote_work_training.pptx").read_bytes(), presentation)

    def test_rejects_unsupported_extension_before_ingestion(self):
        with patch.object(ingest, "ingest_file") as ingest_file:
            response = self.client.post(
                "/upload", files=[("files", ("notes.txt", b"not supported"))]
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Unsupported file type", response.json()["detail"])
        ingest_file.assert_not_called()


if __name__ == "__main__":
    unittest.main()
