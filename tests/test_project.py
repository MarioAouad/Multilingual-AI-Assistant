"""No external services, no downloads and no paid calls."""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from assistant import models
from assistant.config import PDF_DIR, load_settings
from assistant.corpus import PILOTS, digest, render
from assistant.illustrate import CHECKS, ECLIPSE, VERIFICATION_SCHEMA, Candidate, eclipse, verify_image
from assistant.index import Index, ROOT, ingest_documents, load
from assistant.pipeline import Assistant, GAP, language_of, requests_drawing, translate_input
from benchmark import CASES, gold_tokens

PASS = {**dict.fromkeys(CHECKS, True), "uncertain": False, "issues": []}
DRAFT = {"coverage": "supported", "claims": [
    {"text": "The Moon casts its shadow on Earth.", "sources": ["S1"]}]}


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Index(mode="bm25")
        cls.offline = Assistant(cls.index, record=False)
        cls.cloud = Assistant(cls.index, cloud=True, record=False)

    def test_integrity(self):
        self.index.check_sources()
        self.assertEqual(len(self.index.pages), 100)
        self.assertEqual({d["sha256"] for d in self.index.data["sources"]}, set(PILOTS))
        self.assertEqual(len(self.index.data["errors"]), 2)
        self.assertEqual(len([a for p,a in self.index.assets if a["kind"]=="Figure"]), 66)

    def test_pdf_directory(self):
        self.assertEqual(PDF_DIR, ROOT / "data" / "pdfs")
        self.assertEqual({digest(p) for p in PDF_DIR.glob("*.pdf")}, set(PILOTS))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "No PDFs found"):
                ingest_documents(tmp, sparse=True, root=Path(tmp) / "index")

    def test_local_settings(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CHAT_MODEL":"shell"}, clear=True):
            path = Path(tmp) / ".env"
            load_settings(path)
            self.assertNotIn("OPENROUTER_API_KEY", os.environ)
            path.write_text('OPENROUTER_API_KEY="test-only"\nCHAT_MODEL=file\nEMBED_A=\nOTHER=ignore\n',
                            encoding="utf-8-sig")
            load_settings(path)
            self.assertEqual(os.environ["CHAT_MODEL"], "shell")
            self.assertEqual(os.environ["OPENROUTER_API_KEY"], "test-only")
            self.assertNotIn("EMBED_A", os.environ)
            self.assertNotIn("OTHER", os.environ)

    def test_figures(self):
        for ref, printed, pdf in [("4.22", 125, 27), ("6.3", 161, 3), ("15.1", 501, 41)]:
            r = self.offline.answer("Show Figure " + ref)
            self.assertIn(f"p. {printed}", r["images"][0]["label"])
            self.assertTrue(r["images"][0]["href"].endswith(f"#page={pdf}"))

    def test_description_and_ambiguity(self):
        r = self.offline.answer("Show the figure about phases of the Moon.")
        self.assertIn("Figure 4.14", r["images"][0]["label"])
        for q in ("Show the figure", "Show Figure 3.123", "Figure 4.22 or Figure 6.3?"):
            self.assertEqual(self.offline.answer(q)["route"], "clarify")

    def test_structured_cells(self):
        a = self.index.pages["astro-43"]["assets"][0]
        self.assertIn("3.8 × 10²⁶ W", [row[-1] for row in a["cells"]])
        r = self.offline.answer("What is the effective temperature in Table 15.1?")
        self.assertIn("5800 K", r["answer"])
        self.assertIn("p. 503", r["sources"][1]["label"])

    def test_gap(self):
        self.assertEqual(self.offline.answer("What is the capital of Iceland?")["answer"], GAP)
        with patch.object(models, "ask", return_value={"coverage":"missing"}):
            r = self.cloud.answer("Draw a portrait of an imaginary city")
        self.assertEqual(r["generation"], "skipped")
        self.assertFalse(r["images"])

    def test_benchmark_annotations(self):
        cases = load(CASES)
        self.assertEqual(sum(c["id"][0] == "d" for c in cases), 20)
        for case in cases:
            self.assertEqual(bool(gold_tokens(self.index, case)), bool(case["gold"]))

    def test_no_double_count(self):
        chunks = self.index.chunks
        packed = self.index.pack([chunks[0]] + chunks)
        keys = [(s["page"], i) for s in packed for i in range(s["start"],s["end"])]
        self.assertEqual(len(keys), 1200)
        self.assertEqual(len(set(keys)), len(keys))

    def test_explicit_only(self):
        for q in ("Do not draw it", "Show Figure 4.22", "How do I draw an eclipse?",
                  "Ne dessine pas de schéma", "Describe the image", "What does this figure illustrate?"):
            self.assertFalse(requests_drawing(q), q)
        for q in ("Draw an eclipse", "Create a diagram", "Dessine un schéma", "Génère une image"):
            self.assertTrue(requests_drawing(q), q)

    @patch.object(models, "ask", side_effect=[{"observations":"Earth, Moon, Sun"}, DRAFT, PASS])
    def test_both_images(self, api):
        result = self.cloud.answer("Show Figure 4.22 and draw a total solar eclipse.")
        self.assertEqual([a["kind"] for a in result["images"]], ["original", "generated"])
        self.assertEqual(result["verification"], "pass")
        self.assertEqual(api.call_count, 3)

    def test_retry_and_fail_closed(self):
        failed = {**PASS, "labels":False, "issues":["Fix labels"]}
        with patch.object(models, "ask", side_effect=[{}, DRAFT, failed, failed]), \
             patch.object(models, "image", return_value=eclipse()) as generator:
            result = self.cloud.answer("Show Figure 4.22 and draw a total solar eclipse.", style="ai")
            self.assertEqual(generator.call_count, 2)
            self.assertEqual(result["verification"], "unverified")
            self.assertEqual(len(result["images"]), 1)
            self.assertIn("[S1]", result["answer"])

    def test_verifier_outage(self):
        with patch.object(models, "ask", side_effect=[{}, DRAFT, models.Unavailable("Offline")]):
            r = self.cloud.answer("Show Figure 4.22 and draw a total solar eclipse.")
        self.assertEqual(r["verification"], "unverified")
        self.assertEqual(r["images"][0]["kind"], "original")

    def test_verifier_requires_boolean_checks(self):
        candidate = Candidate("test", eclipse())
        malformed = {**PASS, "objects": ["Sun", "Moon", "Earth"], "layout": "horizontal", "labels": ["Moon"]}
        diagnostics = {}
        with patch.object(models, "ask", return_value=malformed) as ask:
            verdict, issues = verify_image(candidate, ECLIPSE, [], diagnostics=diagnostics)
        self.assertEqual(verdict, "unverified")
        self.assertIn("objects, layout, labels", issues[0])
        self.assertEqual(diagnostics["invalid_fields"], ["objects", "layout", "labels"])
        self.assertEqual(diagnostics["response"], malformed)
        self.assertEqual(ask.call_args.kwargs["response_schema"], VERIFICATION_SCHEMA)

    def test_verifier_records_checks_and_repairs(self):
        candidate = Candidate("test", eclipse())
        for result, expected in [(PASS, "pass"),
                                 ({**PASS, "labels": False, "issues": ["Correct the Moon label"]}, "retry"),
                                 ({**PASS, "directions": False}, "unverified"),
                                 ({**PASS, "uncertain": True}, "unverified")]:
            with self.subTest(expected=expected, result=result), patch.object(models, "ask", return_value=result):
                diagnostics = {}
                verdict, _ = verify_image(candidate, ECLIPSE, [], diagnostics=diagnostics)
                self.assertEqual(verdict, expected)
                self.assertEqual(diagnostics["failed_checks"], [name for name in CHECKS if result[name] is False])

    def test_reject_invalid_citation(self):
        with patch.object(models, "ask", return_value={"coverage":"supported","claims":[
            {"text":"Fabricated", "sources":["S1000"]}]}):
            r = self.cloud.answer("What is fog?")
        self.assertNotIn("Fabricated", r["answer"])

    def test_french(self):
        self.assertEqual(language_of("Comment se forme le brouillard ?"), "fr")
        with patch.object(models, "ask", side_effect=[{"text":"Show Figure 4.22"}, {}, DRAFT,
                                                        {"text":"La Lune projette son ombre sur la Terre. [S1]"}]):
            r = self.cloud.answer("Montre la figure 4.22")
        self.assertEqual(r["reply_language"], "fr")
        self.assertIn("La Lune", r["answer"])
        self.assertIn("#page=27", r["sources"][0]["href"])

    def test_translation_failures(self):
        with patch.object(models, "ask", return_value={"text":"Show Figure 4.23"}):
            r = self.cloud.answer("Montre la figure 4.22")
            self.assertEqual(r["route"], "translation_failed")
            self.assertFalse(r["query"])
        with patch.object(models, "ask", side_effect=[DRAFT, {"text":"Faux [S3]"}]):
            r = self.cloud.answer("Explain the Moon's shadow", reply="fr")
            self.assertEqual(r["draft"], r["answer"])
            self.assertTrue(r["warnings"])

    def test_openrouter_contract(self):
        urls = []
        def fake(req, timeout):
            urls.append(req.full_url)
            payload = json.loads(req.data)
            if "messages" in payload:
                self.assertIn("image_url", payload["messages"][1]["content"][1])
                if payload["response_format"]["type"] == "json_schema":
                    self.assertEqual(payload["response_format"]["json_schema"], VERIFICATION_SCHEMA)
                    self.assertIs(payload["provider"]["require_parameters"], True)
                data = {"choices":[{"message":{"content":json.dumps(PASS)}}]}
            else:
                data = {"data":[{"b64_json":models.encode(eclipse())}]}
            return io.BytesIO(json.dumps(data).encode())
        with patch.dict("os.environ", {"OPENROUTER_API_KEY":"fake-test-value"}), \
             patch.object(models, "urlopen", side_effect=fake):
            self.assertEqual(models.ask("inspect", {}, image=eclipse()), PASS)
            self.assertEqual(models.ask("inspect", {}, image=eclipse(), response_schema=VERIFICATION_SCHEMA), PASS)
            self.assertEqual(models.image({}).size, (1100,500))
        self.assertEqual(urls, ["https://openrouter.ai/api/v1/chat/completions",
                                "https://openrouter.ai/api/v1/chat/completions",
                                "https://openrouter.ai/api/v1/images"])

    def test_atomic_rebuild_and_dense_modes(self):
        import pypdfium2 as pdfium
        def fake_embed(texts, model, query=False):
            return np.tile(np.array([[1.,0.]], dtype=np.float32), (len(texts),1))
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(models,"embed",side_effect=fake_embed), \
             patch.object(models,"versions",return_value={models.A:"test"}):
            root = Path(temp)
            def replace(filename, n):
                with pdfium.PdfDocument(next(PDF_DIR.glob(filename))) as src, pdfium.PdfDocument.new() as doc:
                    doc.import_pages(src, [n])
                    doc.save(root / "sample.pdf")
            replace("OpenStax*.pdf", 26)
            before = ingest_documents(root, root=root/"index")
            for strategy in before["counts"]:
                for mode in ("bm25", "semantic", "hybrid"):
                    idx = Index(root/"index", strategy, mode)
                    self.assertTrue(idx.retrieve_chunks("eclipse"))
            replace("Ch06*.pdf", 14)
            after = ingest_documents(root, root=root/"index")
            self.assertNotEqual(before["build"], after["build"])
            self.assertFalse(Index(root/"index",mode="bm25").retrieve_chunks("eclipse"))
            (root / "sample.pdf").write_bytes(b"invalid")
            with self.assertRaises(Exception):
                ingest_documents(root, root=root/"index")
            self.assertEqual(Index(root/"index").data["build"], after["build"])
