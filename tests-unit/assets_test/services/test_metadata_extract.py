import pytest

from app.assets.services.metadata_extract import (
    ExtractedMetadata,
    _extract_safetensors_metadata,
)


@pytest.mark.parametrize("bad_tag_freq", ["[1, 2]", '"plain"', "null", "42"])
def test_non_dict_ss_tag_frequency_does_not_abort_metadata_extraction(bad_tag_freq):
    meta = ExtractedMetadata()
    _extract_safetensors_metadata(
        {
            "__metadata__": {
                "ss_tag_frequency": bad_tag_freq,
                "trained_words": "cat, dog",
                "air": "urn:air:sdxl:lora:1",
                "repo_id": "org/model",
            }
        },
        meta,
    )

    assert meta.trained_words == ["cat", "dog"]
    assert meta.air == "urn:air:sdxl:lora:1"
    assert meta.repo_id == "org/model"


def test_valid_ss_tag_frequency_extracts_sorted_unique_tags():
    meta = ExtractedMetadata()
    _extract_safetensors_metadata(
        {
            "__metadata__": {
                "ss_tag_frequency": '{"ds1": {"dog": 3, "cat": 1}, "ds2": {"cat": 2, "bird": 4}}',
            }
        },
        meta,
    )

    assert meta.trained_words == ["bird", "cat", "dog"]
