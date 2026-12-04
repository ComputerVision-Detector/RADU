import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from src.web.backend import diagram_comparisons as comparisons


class DiagramComparisonTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(comparisons.router)
        self.client = TestClient(app)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name)
        store_patch = patch.object(comparisons, "STORE", self.store)
        store_patch.start()
        self.addCleanup(store_patch.stop)

    def test_rotation_matches_shared_image_and_partial_result_can_be_reopened(self):
        upload = io.BytesIO()
        image = Image.new("RGB", (11, 7), "white")
        exif = image.getexif()
        exif[274] = 6
        image.save(upload, "JPEG", exif=exif)
        recovered = {}

        def compare(path, workdir):
            recovered["input"] = path.read_bytes()
            with Image.open(path) as page:
                self.assertEqual(page.size, (7, 11))
            return {"width": 7, "height": 11, "arms": {
                "legacy": {"status": "error", "error": "invalid JSON"},
                "team": {"status": "ok", "nodes": [], "arrows": [], "relations": []}}}

        with patch.object(comparisons, "compare_diagram_adapters", side_effect=compare) as run:
            result = self.client.post("/api/diagram-comparisons", content=upload.getvalue(),
                                      headers={"X-File-Name": "%EB%AC%B8%EC%84%9C.jpg"})
        self.assertEqual(result.status_code, 200, result.text)
        record = result.json()
        self.assertEqual(record["filename"], "문서.jpg")
        self.assertEqual(self.client.get(record["image_url"]).content, recovered["input"])
        self.assertEqual(self.client.get("/api/diagram-comparisons/" + record["id"]).json(), record)
        run.assert_called_once()

    def test_unreadable_upload_does_not_publish_or_start_inference(self):
        with patch.object(comparisons, "compare_diagram_adapters") as run:
            response = self.client.post("/api/diagram-comparisons", content=b"not an image")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(list(self.store.iterdir()), [])
        run.assert_not_called()
