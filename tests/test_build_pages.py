from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.paths import project_root
from scripts.build_pages import _load_representatives, build_pages


class BuildPagesTests(unittest.TestCase):
    def test_build_emits_static_demo_and_manifest_images_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pages"

            data = build_pages(project_root(), output)

            self.assertEqual(len(data["memes"]), 8)
            self.assertEqual(len(data["scenarios"]), 5)
            self.assertTrue((output / "index.html").is_file())
            self.assertTrue((output / "demo-data.js").is_file())
            self.assertTrue((output / ".nojekyll").is_file())
            self.assertFalse(
                (output / "assets" / "memes" / "manifest.json").exists()
            )

            emitted = json.loads(
                (output / "demo-data.json").read_text(encoding="utf-8")
            )
            for meme in emitted["memes"]:
                self.assertTrue((output / meme["file"]).is_file())

    def test_build_replaces_its_own_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pages"
            build_pages(project_root(), output)
            stale = output / "stale.txt"
            stale.write_text("remove me", encoding="utf-8")

            build_pages(project_root(), output)

            self.assertFalse(stale.exists())
            self.assertTrue((output / ".mimlork-pages-artifact").is_file())

    def test_build_refuses_to_replace_unrecognized_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pages"
            output.mkdir()

            with self.assertRaisesRegex(RuntimeError, "unrecognized"):
                build_pages(project_root(), output)

    def test_manifest_cannot_publish_a_file_outside_the_pack(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = root / "pack"
            pack.mkdir()
            manifest = pack / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "assets": [
                            {
                                "id": "unsafe",
                                "file": "../private.jpg",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "private.jpg").write_bytes(b"not public")

            with self.assertRaisesRegex(RuntimeError, "escapes the pack"):
                _load_representatives(manifest, pack)


if __name__ == "__main__":
    unittest.main()
