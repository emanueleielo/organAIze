"""Tests for the file handling around the CLIP classifier.

The real model is replaced by a stub, so these tests need no network
access: an image whose width is ``10 * (i + 1)`` is classified as
``tags[i]``.
"""
import os
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import classifier


class FakeProcessor:
    def __call__(self, text, images, return_tensors, padding):
        return {"width": images.size[0], "n_tags": len(text)}


class FakeModel:
    def __call__(self, width, n_tags):
        logits = torch.zeros(1, n_tags)
        logits[0, width // 10 - 1] = 10.0
        return SimpleNamespace(logits_per_image=logits)


class FakeLog:
    def __init__(self):
        self.lines = []

    def insert(self, _index, text):
        self.lines.append(text)

    def see(self, _index):
        pass


@pytest.fixture(autouse=True)
def fake_clip(monkeypatch):
    monkeypatch.setattr(classifier, "_clip", (FakeProcessor(), FakeModel()))


def make_image(path, tag_index, fmt=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (10 * (tag_index + 1), 8), "red").save(path, fmt)


def listing(root):
    return sorted(
        os.path.relpath(os.path.join(d, f), root) for d, _, files in os.walk(root) for f in files
    )


def run(input_dir, output_dir, tags, recursive=False, total=None):
    progress = []
    log = FakeLog()
    classifier.classify_images_with_tags(
        str(input_dir), str(output_dir), tags, log, recursive, total or 1, progress.append
    )
    return log, progress


def test_images_are_copied_into_predicted_tag_folder(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    make_image(str(src / "a.png"), 0)
    make_image(str(src / "b.jpg"), 1)
    (src / "notes.txt").write_text("not an image")

    run(src, out, ["cat", "dog"], total=2)

    assert listing(out) == ["cat/a.png", "dog/b.jpg"]


def test_non_recursive_ignores_subfolders(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    make_image(str(src / "top.png"), 0)
    make_image(str(src / "sub" / "nested.png"), 0)

    run(src, out, ["cat", "dog"])

    assert listing(out) == ["cat/top.png"]


def test_recursive_includes_subfolders(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    make_image(str(src / "top.png"), 0)
    make_image(str(src / "sub" / "nested.png"), 1)

    run(src, out, ["cat", "dog"], recursive=True, total=2)

    assert listing(out) == ["cat/top.png", "dog/nested.png"]


def test_unreadable_image_is_logged_and_skipped(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    (src).mkdir()
    (src / "broken.png").write_bytes(b"not really a png")
    make_image(str(src / "ok.png"), 0)

    log, _ = run(src, out, ["cat"], total=2)

    assert listing(out) == ["cat/ok.png"]
    assert any("Failed to process broken.png" in line for line in log.lines)


def test_find_images_returns_only_image_files(tmp_path):
    make_image(str(tmp_path / "a.PNG"), 0, "PNG")
    make_image(str(tmp_path / "sub" / "b.jpeg"), 0)
    (tmp_path / "readme.txt").write_text("x")
    (tmp_path / "sub" / "data.csv").write_text("x")
    (tmp_path / "folder.png").mkdir()

    flat = classifier.find_images(str(tmp_path), recursive=False)
    deep = classifier.find_images(str(tmp_path), recursive=True)

    assert [os.path.relpath(p, tmp_path) for p in flat] == ["a.PNG"]
    assert [os.path.relpath(p, tmp_path) for p in deep] == ["a.PNG", "sub/b.jpeg"]


def test_recursive_progress_reaches_one_with_mixed_files(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    make_image(str(src / "sub" / "a.png"), 0)
    (src / "sub" / "notes.txt").write_text("x")
    (src / "sub" / "more.txt").write_text("x")

    total = len(classifier.find_images(str(src), recursive=True))
    _, progress = run(src, out, ["cat"], recursive=True, total=total)

    assert progress == [1.0]


def test_recursive_skips_output_folder_inside_input(tmp_path):
    src = tmp_path / "in"
    out = src / "sorted"
    make_image(str(src / "a.png"), 0)
    make_image(str(out / "cat" / "old.png"), 1)  # result of a previous run

    run(src, out, ["cat", "dog"], recursive=True)

    assert listing(out) == ["cat/a.png", "cat/old.png"]


@pytest.mark.parametrize(
    "tag, expected",
    [
        ("dog", "dog"),
        ("../../escape", "_.._escape"),
        ("a/b", "a_b"),
        ("a\\b", "a_b"),
        ("..", "untagged"),
        ("  ", "untagged"),
        ("what?", "what_"),
    ],
)
def test_tag_folder_name(tag, expected):
    assert classifier.tag_folder_name(tag) == expected


def test_tag_cannot_write_outside_output_folder(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    make_image(str(src / "a.png"), 0)

    run(src, out, ["../../escape"])

    assert listing(tmp_path) == ["in/a.png", "out/_.._escape/a.png"]


def test_original_file_is_copied_byte_for_byte(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    # High quality + EXIF: re-encoding with Pillow defaults would change both
    exif = Image.Exif()
    exif[0x010F] = "TestCam"  # Make
    Image.effect_noise((10, 8), 64).convert("RGB").save(src / "photo.jpg", quality=98, exif=exif)

    run(src, out, ["cat"])

    assert (out / "cat" / "photo.jpg").read_bytes() == (src / "photo.jpg").read_bytes()


def test_same_name_images_do_not_overwrite_each_other(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    make_image(str(src / "a" / "img.png"), 0)
    make_image(str(src / "b" / "img.png"), 0)

    run(src, out, ["cat"], recursive=True, total=2)

    assert listing(out) == ["cat/img.png", "cat/img_1.png"]
