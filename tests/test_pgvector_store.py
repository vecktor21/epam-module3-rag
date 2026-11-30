import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from app import pgvector_store


class PgVectorStoreTests(unittest.TestCase):
    def test_module_functions_exist_with_pinecone_interface(self):
        for name in ("get_vectorstore", "ensure_index", "delete_source", "check_dimension"):
            self.assertTrue(callable(getattr(pgvector_store, name)))

    def test_delete_source_runs_sql_with_source_parameter(self):
        executed = []

        class Cursor:
            def execute(self, stmt, params):
                executed.append((stmt, params))

        class Transaction:
            def __enter__(self):
                return Cursor()

            def __exit__(self, *args):
                return False

        engine = pgvector_store._engine()
        with patch.object(engine, "begin", return_value=Transaction()):
            pgvector_store.delete_source("policy.docx")
        stmt, params = executed[0]
        stmt = str(stmt)
        self.assertIn("langchain_pg_embedding", stmt)
        self.assertIn("cmetadata->>'source'", stmt)
        self.assertEqual(params, {"src": "policy.docx"})

    def test_check_dimension_raises_on_mismatch(self):
        class FakeEmbeddings:
            def embed_query(self, text):
                return [0.0] * 512  # wrong size on purpose

        with (
            patch.object(pgvector_store, "_get_embeddings", return_value=FakeEmbeddings()),
            patch.object(pgvector_store, "config") as cfg,
        ):
            cfg.EMBEDDING_MODEL, cfg.EMBEDDING_DIM = "fake-model", 1024
            with self.assertRaises(RuntimeError) as ctx:
                pgvector_store.check_dimension()
        self.assertIn("512", str(ctx.exception))

    def test_get_vectorstore_uses_configured_dim_and_collection(self):
        captured = {}
        real_init = pgvector_store.PGVector.__init__

        def spy(self, embeddings, **kwargs):
            captured.update(kwargs)  # record args; do NOT construct a real store

        with patch.object(pgvector_store, "_get_embeddings", return_value=None):
            pgvector_store.get_vectorstore.cache_clear()
            try:
                with patch.object(pgvector_store.PGVector, "__init__", spy):
                    pgvector_store.get_vectorstore()
            finally:
                pgvector_store.get_vectorstore.cache_clear()
        self.assertEqual(captured.get("embedding_length"), 1024)
        self.assertEqual(captured.get("collection_name"), "epam_rag")


class SelectorTests(unittest.TestCase):
    def test_default_backend_is_pgvector(self):
        from app import store
        self.assertEqual(store.backend.__name__, "app.pgvector_store")

    def test_pinecone_backend_selected_by_env(self):
        import importlib
        from app import config, store
        with patch.object(config, "VECTOR_BACKEND", "pinecone"):
            reloaded = importlib.reload(store)
            try:
                self.assertEqual(reloaded.backend.__name__, "app.vectorstore")
            finally:
                importlib.reload(store)


if __name__ == "__main__":
    unittest.main()
