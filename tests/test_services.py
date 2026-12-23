import unittest
from types import SimpleNamespace

from humanwrite.services.analysis_service import analyze_text, split_sentences
from humanwrite.services.document_service import extract_text, DocumentError
from humanwrite.services.improvement_service import improve_text


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            DETECTOR_MODEL_PATH="",
            DETECTOR_AI_LABEL="ai",
            DETECTOR_THRESHOLD=0.5,
            MIN_DOCUMENT_WORDS=300,
            OLLAMA_BASE_URL="http://127.0.0.1:1",
            OLLAMA_MODEL="offline-test",
            OLLAMA_TIMEOUT_SECONDS=1,
        )

    def test_sentence_split(self):
        self.assertEqual(split_sentences("First sentence. Second sentence!"), ["First sentence.", "Second sentence!"])

    def test_analysis_never_calls_style_signal_ai_probability(self):
        result = analyze_text("It is important to note that this example is a test. The system has two parts.", self.config)
        self.assertEqual(result["classifier_status"], "not_configured")
        self.assertIsNone(result["predicted_ai_sentence_share"])
        self.assertGreater(result["writing_signal_share"], 0)
        self.assertIsNone(result["sentences"][0]["ai_probability"])

    def test_configured_classifier_requires_minimum_document_length(self):
        self.config.DETECTOR_MODEL_PATH = "models/not-installed"
        result = analyze_text("This is a short document with just a few words.", self.config)
        self.assertEqual(result["classifier_status"], "insufficient_length")
        self.assertIsNone(result["predicted_ai_sentence_share"])

    def test_txt_extraction(self):
        self.assertEqual(extract_text("sample.txt", b"Hello world"), "Hello world")

    def test_unsupported_document(self):
        with self.assertRaises(DocumentError):
            extract_text("file.exe", b"content")

    def test_local_rewrite_preserves_main_content(self):
        result = improve_text("It is important to note that security plays a crucial role in this system.", self.config)
        self.assertIn("security", result["revised_text"].lower())
        self.assertIn("system", result["revised_text"].lower())
        self.assertEqual(result["engine"], "local_rules")


if __name__ == "__main__":
    unittest.main()
