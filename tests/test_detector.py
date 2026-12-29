from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from wildlife_datasets.datasets import WildlifeDataset

import animal_re_id.models.detector as detector_module
from animal_re_id.models.detector import run_detection_cached, turtle_detector


class TestTurtleDetector:
    def test_downloads_model_and_loads_yolo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_download = MagicMock(return_value="/cache/turtle_detector.pt")
        fake_yolo = MagicMock(return_value="yolo_model")
        monkeypatch.setattr(detector_module, "hf_hub_download", fake_download)
        monkeypatch.setattr(detector_module, "YOLO", fake_yolo)

        result = turtle_detector()

        fake_download.assert_called_once_with(repo_id="BVRA/TurtleDetector", filename="turtle_detector.pt")
        fake_yolo.assert_called_once_with("/cache/turtle_detector.pt")
        assert result == "yolo_model"

    def test_custom_repo_and_filename_are_forwarded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_download = MagicMock(return_value="/cache/custom.pt")
        fake_yolo = MagicMock(return_value="yolo_model")
        monkeypatch.setattr(detector_module, "hf_hub_download", fake_download)
        monkeypatch.setattr(detector_module, "YOLO", fake_yolo)

        turtle_detector(repo_id="Org/Model", filename="custom.pt")

        fake_download.assert_called_once_with(repo_id="Org/Model", filename="custom.pt")
        fake_yolo.assert_called_once_with("/cache/custom.pt")


class TestRunDetectionCached:
    def test_retry_only_the_failed_photo(self, tmp_path: Path) -> None:
        metadata = pd.DataFrame({"image_id": ["a", "b"], "path": ["one.jpg", "two.jpg"], "identity": ["unknown", "unknown"]})
        dataset = WildlifeDataset(root=str(tmp_path), df=metadata, check_files=False)
        cache = str(tmp_path / "segmentation.csv")
        model = MagicMock()
        empty = SimpleNamespace(masks=None, names={})
        model.predict.side_effect = [OSError("Could not open photo"), [empty], [empty]]

        first = run_detection_cached(dataset, model, cache)
        assert first["image_id"].tolist() == ["b"]
        assert model.predict.call_count == 2

        second = run_detection_cached(dataset, model, cache)
        assert second["image_id"].tolist() == ["a", "b"]
        assert model.predict.call_count == 3
        assert model.predict.call_args.kwargs["source"] == str(tmp_path / "one.jpg")

        run_detection_cached(dataset, model, cache)
        assert model.predict.call_count == 3
