import io
import tempfile
from pathlib import Path
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from fastapi.testclient import TestClient
from backend.main import app


def _whisper_model(text="hello there"):
    model = MagicMock()
    segments = [] if text is None else [SimpleNamespace(text=text)]
    model.transcribe.return_value = (segments, MagicMock())
    return model


def _workflow(reply="This is a response", intent="general_chat", session_id="voice-session"):
    return {
        "module_output": {"formatted": reply},
        "intent": intent,
        "session_id": session_id,
    }


class TestVoiceEndpoint(unittest.TestCase):
    def setUp(self):
        database_dir = tempfile.TemporaryDirectory()
        self.addCleanup(database_dir.cleanup)
        database_patch = patch("graph.working_memory.DB_PATH", Path(database_dir.name) / "session.db")
        database_patch.start()
        self.addCleanup(database_patch.stop)
        self.client = TestClient(app)

    def test_voice_requires_file_upload(self):
        response = self.client.post("/voice")
        self.assertEqual(response.status_code, 422)

    def test_empty_upload_returns_clear_error(self):
        response = self.client.post(
            "/voice",
            files={"file": ("voice.webm", io.BytesIO(b""), "audio/webm")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"], "empty audio upload")

    @patch("backend.main.run_workflow", new_callable=AsyncMock)
    @patch("backend.main.get_model")
    def test_transcription_returns_text_and_reply(self, mock_get_model, mock_workflow):
        mock_get_model.return_value = _whisper_model("hello there")
        mock_workflow.return_value = _workflow()

        response = self.client.post(
            "/voice",
            files={"file": ("voice.webm", io.BytesIO(b"webm-data"), "audio/webm")},
            data={"session_id": "voice-session"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "hello there")
        self.assertEqual(response.json()["reply"], "This is a response")
        mock_workflow.assert_awaited_once_with("hello there", "voice-session")

    @patch("backend.main.run_workflow", new_callable=AsyncMock)
    @patch("backend.main.get_model")
    def test_browser_media_type_is_preserved_for_decoder(self, mock_get_model, mock_workflow):
        model = _whisper_model("test")
        seen = {}

        def transcribe(path, **kwargs):
            seen["path"] = path
            seen["kwargs"] = kwargs
            return ([SimpleNamespace(text="test")], MagicMock())

        model.transcribe.side_effect = transcribe
        mock_get_model.return_value = model
        mock_workflow.return_value = _workflow()

        self.client.post(
            "/voice",
            files={"file": ("voice.webm", io.BytesIO(b"webm-data"), "audio/webm;codecs=opus")},
        )

        self.assertTrue(seen["path"].endswith(".webm"))
        self.assertTrue(seen["kwargs"]["vad_filter"])

    @patch("backend.main.run_workflow", new_callable=AsyncMock)
    @patch("backend.main.get_model")
    def test_empty_transcription_does_not_run_workflow(self, mock_get_model, mock_workflow):
        mock_get_model.return_value = _whisper_model(None)

        response = self.client.post(
            "/voice",
            files={"file": ("voice.m4a", io.BytesIO(b"m4a-data"), "audio/mp4")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "")
        self.assertFalse(response.json()["workflow_executed"])
        mock_workflow.assert_not_awaited()

    @patch("backend.main.get_model")
    def test_transcription_error_is_returned_to_frontend(self, mock_get_model):
        mock_get_model.side_effect = RuntimeError("decoder failed")

        response = self.client.post(
            "/voice",
            files={"file": ("voice.ogg", io.BytesIO(b"ogg-data"), "audio/ogg")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("decoder failed", response.json()["reply"])
        self.assertFalse(response.json()["workflow_executed"])

    @patch("backend.main.run_workflow", new_callable=AsyncMock)
    @patch("backend.main.get_model")
    def test_voice_uses_existing_chat_session(self, mock_get_model, mock_workflow):
        mock_get_model.return_value = _whisper_model("continue our trip")
        mock_workflow.return_value = _workflow(session_id="existing-session")

        response = self.client.post(
            "/voice",
            files={"file": ("voice.webm", io.BytesIO(b"webm-data"), "audio/webm")},
            data={"session_id": "existing-session"},
        )

        self.assertEqual(response.json()["session_id"], "existing-session")
        mock_workflow.assert_awaited_once_with("continue our trip", "existing-session")


if __name__ == "__main__":
    unittest.main()


class TestTranscriptionOnly(unittest.TestCase):
    @patch("backend.main.run_workflow", new_callable=AsyncMock)
    @patch("backend.main.get_model")
    def test_transcription_only_does_not_execute_or_create_session(self, get_model, workflow):
        get_model.return_value = _whisper_model("Schedule a meeting tomorrow")
        with patch("backend.main.start_session") as start_session:
            response = TestClient(app).post(
                "/voice", files={"file": ("voice.webm", b"audio", "audio/webm")},
                data={"transcribe_only": "true"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["text"], "Schedule a meeting tomorrow")
        self.assertFalse(response.json()["workflow_executed"])
        workflow.assert_not_awaited()
        start_session.assert_not_called()
