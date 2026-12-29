import os
import pickle
import tempfile
from typing import Any


class SimilarityCache:
    def __init__(self, root: str) -> None:
        self.root = root

    def path(self, key_parts: list[Any]) -> str:
        file_name = "_".join(str(part) for part in key_parts)
        return os.path.join(self.root, f"{file_name}.pkl")

    def exists(self, key_parts: list[Any]) -> bool:
        return os.path.exists(self.path(key_parts))

    def save(self, key_parts: list[Any], data: dict[str, Any]) -> None:
        os.makedirs(self.root, exist_ok=True)
        # A file at the final path makes the next run skip this job.
        with tempfile.TemporaryDirectory(dir=self.root) as tmpdir:
            temporary = os.path.join(tmpdir, "result")
            with open(temporary, "wb") as file:
                pickle.dump(data, file)
            os.replace(temporary, self.path(key_parts))

    def load(self, key_parts: list[Any]) -> dict[str, Any]:
        with open(self.path(key_parts), "rb") as file:
            return pickle.load(file)
