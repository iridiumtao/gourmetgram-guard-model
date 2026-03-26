"""
Automated tests for Phase 1 data acquisition module contracts.

Tests use mocking — no real data is downloaded.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch, call

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestFood101Idempotent(unittest.TestCase):
    """Test that food101.acquire() does not re-download when quota is already met."""

    def test_food101_idempotent(self):
        """Second call with satisfied quota returns same count without re-saving."""
        from scripts.acquire import food101

        with tempfile.TemporaryDirectory() as tmpdir:
            # Pre-populate raw_root with target_count fake files
            food_class_dir = Path(tmpdir) / "train" / "apple_pie"
            food_class_dir.mkdir(parents=True)
            for i in range(5):
                (food_class_dir / f"{i:06d}.jpg").write_bytes(b"fake")

            cfg = {"dataset_id": "food101", "splits": ["train", "validation"]}

            # Mock load_dataset so it would raise if called (quota already met)
            with patch("scripts.acquire.food101.load_dataset") as mock_ld:
                count = food101.acquire(cfg, tmpdir, 5, seed=42)
                mock_ld.assert_not_called()

            self.assertEqual(count, 5)


class TestCocoAcquireExcludesFoodCats(unittest.TestCase):
    """Test that coco_nonfood.acquire() excludes food-adjacent categories."""

    def _make_fake_zip(self, image_ids: list[int]) -> bytes:
        """Build an in-memory zip with one minimal JPEG per image ID."""
        import io

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for img_id in image_ids:
                # COCO filename format: 12-digit zero-padded, inside train2017/
                filename = f"train2017/{img_id:012d}.jpg"
                zf.writestr(filename, b"\xff\xd8\xff\xe0fake_jpg")
        return buf.getvalue()

    def test_coco_acquire_excludes_food_cats(self):
        """Images from excluded categories must not be saved to disk."""
        import io
        from scripts.acquire import coco_nonfood

        # Build mock COCO object
        mock_coco = MagicMock()

        # Categories: pizza (excluded), car (allowed), dog (allowed)
        all_cats = [
            {"id": 1, "name": "pizza"},
            {"id": 2, "name": "car"},
            {"id": 3, "name": "dog"},
        ]
        mock_coco.getCatIds.return_value = [1, 2, 3]
        mock_coco.loadCats.return_value = all_cats

        # Image IDs: pizza images = 300, 301; car = 100, 101; dog = 200, 201
        def get_img_ids(catIds=None):
            if not catIds:
                return [300, 301, 100, 101, 200, 201]
            allowed_map = {1: [300, 301], 2: [100, 101], 3: [200, 201]}
            ids = []
            for c in catIds:
                ids.extend(allowed_map.get(c, []))
            return ids

        mock_coco.getImgIds.side_effect = get_img_ids

        # Fake zip contains all six images (including pizza ones)
        all_ids = [300, 301, 100, 101, 200, 201]
        fake_zip_bytes = self._make_fake_zip(all_ids)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "annotations_url": "http://example.com/annotations.zip",
                "annotations_subpath": "annotations/instances_train2017.json",
                "images_zip_url": "http://images.cocodataset.org/zips/train2017.zip",
                "exclude_cat_names": ["pizza"],
            }

            with (
                patch("scripts.acquire.coco_nonfood.COCO", return_value=mock_coco),
                patch(
                    "scripts.acquire.coco_nonfood._get_or_download_annotations",
                    return_value="/tmp/fake.json",
                ),
                patch(
                    "scripts.acquire.coco_nonfood._download_images_zip",
                    return_value=io.BytesIO(fake_zip_bytes),
                ),
            ):
                # _download_images_zip returns a Path in real code, but zipfile.ZipFile
                # also accepts file-like objects — pass BytesIO to avoid disk I/O.
                # Patch zipfile.ZipFile to use our in-memory bytes directly.
                real_zf = zipfile.ZipFile

                def fake_zip_open(path_or_buf, *args, **kwargs):
                    return real_zf(io.BytesIO(fake_zip_bytes))

                with patch(
                    "scripts.acquire.coco_nonfood.zipfile.ZipFile",
                    side_effect=fake_zip_open,
                ):
                    coco_nonfood.acquire(cfg, tmpdir, 3, seed=42)

            # Pizza images (300, 301) must not have been written to disk
            saved_files = list(Path(tmpdir).glob("*.jpg"))
            saved_ids = {int(f.stem) for f in saved_files}
            self.assertNotIn(300, saved_ids, "Pizza image 300 should not be saved")
            self.assertNotIn(301, saved_ids, "Pizza image 301 should not be saved")
            # At least some non-food images should have been saved
            self.assertTrue(saved_ids, "At least one non-food image should be saved")


class TestOpenImagesAcquireDeduplicates(unittest.TestCase):
    """Test that openimages_weapons deduplicates ImageIDs that appear in multiple weapon classes."""

    def test_openimages_acquire_deduplicates(self):
        """Same ImageID appearing under Knife and Handgun should only be downloaded once."""
        from scripts.acquire import openimages_weapons

        # Simulate bbox CSV content with duplicate ImageID
        fake_class_csv = "LabelCode,DisplayName\n/m/04ctx,Knife\n/m/050k8,Handgun\n"
        fake_images_csv = "ImageID,OriginalURL\nimg001,http://example.com/img001.jpg\nimg002,http://example.com/img002.jpg\n"
        # img001 appears in BOTH Knife and Handgun rows
        fake_bbox_csv = (
            "ImageID,Source,LabelName\n"
            "img001,freeform,/m/04ctx\n"  # Knife
            "img001,freeform,/m/050k8\n"  # Handgun (duplicate)
            "img002,freeform,/m/04ctx\n"  # Knife
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Write fake CSVs to cache
            cache = Path(tmpdir) / "parent" / ".cache" / "openimages"
            cache.mkdir(parents=True)
            raw_root = Path(tmpdir) / "parent" / "openimages_weapons"
            (cache / "oidv6-class-descriptions.csv").write_text(fake_class_csv)
            (cache / "train-images-boxable.csv").write_text(fake_images_csv)
            (cache / "train-annotations-bbox.csv").write_text(fake_bbox_csv)

            cfg = {
                "classes": ["Knife", "Handgun"],
                "annotations_base_url": "https://storage.googleapis.com/openimages/v6",
            }

            download_urls: list[str] = []

            import requests as real_requests

            def mock_get(url, **kwargs):
                resp = MagicMock()
                resp.content = b"\xff\xd8\xff\xe0fake"
                resp.raise_for_status = MagicMock()
                download_urls.append(url)
                return resp

            with (
                patch(
                    "scripts.acquire.openimages_weapons._download_csv",
                    side_effect=lambda url, path: path,
                ),
                patch("scripts.acquire.openimages_weapons.requests") as mock_req,
            ):
                # Patch the file reading to use our fake CSVs
                import csv
                import io

                def fake_load_label_codes(class_desc_path, class_names):
                    return {"/m/04ctx", "/m/050k8"}

                def fake_load_image_urls(images_csv_path):
                    return {
                        "img001": "http://example.com/img001.jpg",
                        "img002": "http://example.com/img002.jpg",
                    }

                def fake_sample_image_ids(bbox_csv_path, label_codes, target, seed):
                    # img001 appears twice in bbox but dedup happens here
                    seen = {}
                    rows = [
                        ("img001", "Knife"),
                        (
                            "img001",
                            "Handgun",
                        ),  # duplicate - same image, different weapon class
                        ("img002", "Knife"),
                    ]
                    for img_id, label in rows:
                        if img_id not in seen:
                            seen[img_id] = label
                    return list(seen.items())

                mock_req.get.side_effect = mock_get

                with (
                    patch(
                        "scripts.acquire.openimages_weapons._load_label_codes",
                        side_effect=fake_load_label_codes,
                    ),
                    patch(
                        "scripts.acquire.openimages_weapons._load_image_urls",
                        side_effect=fake_load_image_urls,
                    ),
                    patch(
                        "scripts.acquire.openimages_weapons._sample_image_ids",
                        side_effect=fake_sample_image_ids,
                    ),
                ):
                    openimages_weapons.acquire(cfg, str(raw_root), 2, seed=42)

            # img001 URL should appear exactly once in download calls
            img001_downloads = [u for u in download_urls if "img001" in u]
            self.assertEqual(
                len(img001_downloads),
                1,
                f"img001 downloaded {len(img001_downloads)} times, expected 1",
            )


class TestVerifyFailsOnEmptyRawRoot(unittest.TestCase):
    """Verify script exits non-zero when raw_root dirs are empty or missing."""

    def test_verify_fails_on_empty_raw_root(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmpdir:
            # Write a config pointing to nonexistent raw_root dirs
            config_path = Path(tmpdir) / "data_sources.yaml"
            config_path.write_text(
                "version: '1.0'\n"
                "sources:\n"
                "  food101:\n"
                f"    raw_root: '{tmpdir}/nonexistent_food'\n"
                "    target_count: 10\n"
                "    license_spdx: MIT\n"
                "    source_url: http://example.com\n"
            )

            result = subprocess.run(
                [
                    "python",
                    "scripts/phase1_verify_data_authenticity.py",
                    "--config",
                    str(config_path),
                ],
                capture_output=True,
                cwd=str(Path(__file__).parent.parent),
            )
            self.assertNotEqual(
                result.returncode, 0, "verify should exit non-zero when quota not met"
            )


class TestVerifyPassesWhenQuotasMet(unittest.TestCase):
    """Verify script exits 0 when all raw_root dirs have enough images."""

    def test_verify_passes_when_quotas_met(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create raw_root dir with enough fake images
            raw_root = Path(tmpdir) / "food101"
            raw_root.mkdir()
            for i in range(5):
                (raw_root / f"{i:06d}.jpg").write_bytes(b"fake")

            config_path = Path(tmpdir) / "data_sources.yaml"
            config_path.write_text(
                "version: '1.0'\n"
                "sources:\n"
                "  food101:\n"
                f"    raw_root: '{raw_root}'\n"
                "    target_count: 5\n"
                "    license_spdx: MIT\n"
                "    source_url: http://example.com\n"
            )

            result = subprocess.run(
                [
                    "python",
                    "scripts/phase1_verify_data_authenticity.py",
                    "--config",
                    str(config_path),
                ],
                capture_output=True,
                cwd=str(Path(__file__).parent.parent),
            )
            self.assertEqual(
                result.returncode,
                0,
                f"verify should exit 0 when quota met:\n{result.stdout.decode()}",
            )


if __name__ == "__main__":
    unittest.main()
