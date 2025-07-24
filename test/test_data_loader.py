"""Unit tests for CatalogIQ catalog CSV and image loading utilities."""

import pytest
from PIL import Image

from catalogiq.data_loader import list_image_files, load_catalog, load_image
from catalogiq.errors import CatalogDataError


def test_load_catalog_valid_and_image_resolution(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    Image.new("RGB", (8, 8), color="blue").save(images_dir / "101.jpg")

    csv_path = tmp_path / "styles.csv"
    csv_path.write_text(
        "id,gender,masterCategory,subCategory,articleType,baseColour,season,usage,productDisplayName\n"
        "101,Men,Apparel,Topwear,Shirts,Blue,Summer,Casual,Blue Cotton Shirt\n"
        "102,,Apparel,Bottomwear,Jeans,,Winter,,\n",
        encoding="utf-8",
    )

    catalog = load_catalog(csv_path, images_dir=images_dir)

    assert len(catalog) == 2
    assert catalog["101"].title == "Blue Cotton Shirt"
    assert catalog["101"].image_path == str(images_dir / "101.jpg")
    assert catalog["102"].gender == "Unisex"
    assert catalog["102"].image_path is None


def test_load_catalog_errors(tmp_path):
    with pytest.raises(CatalogDataError):
        load_catalog(tmp_path / "missing.csv")

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("name,color\nShirt,Red\n", encoding="utf-8")
    with pytest.raises(CatalogDataError):
        load_catalog(bad_csv)


def test_list_image_files_and_load_image(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    img_a = images_dir / "b.png"
    img_b = images_dir / "a.jpg"
    Image.new("L", (4, 4)).save(img_a)
    Image.new("RGB", (4, 4)).save(img_b)
    (images_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    files = list_image_files(images_dir)
    assert files == [img_b, img_a]

    rgb_img = load_image(img_a)
    assert rgb_img.mode == "RGB"

    with pytest.raises(CatalogDataError):
        list_image_files(tmp_path / "no_dir")

    corrupt = images_dir / "corrupt.jpg"
    corrupt.write_bytes(b"not-an-image")
    with pytest.raises(CatalogDataError):
        load_image(corrupt)
