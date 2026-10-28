"""CPU regression tests for Reviewer 2's cluster-alignment concern."""

from types import SimpleNamespace

import numpy as np
import pytest

from emotion_pipeline.palette_transfer.aligned_frequency import (
    FREQUENCY_SCHEME,
    ImageColorPartition,
    fit_aligned_class_frequency,
    frequency_metadata,
    nearest_reference_ids,
)
from emotion_pipeline.palette_transfer.palette_builder_base import AbstractPaletteBuilder


COLORS = np.array([[50.0, 60.0, 40.0], [30.0, 10.0, -60.0]])


def partition(index, colors, proportions, class_id=0):
    return ImageColorPartition(index, class_id, np.asarray(colors), np.asarray(proportions))


def test_swapped_local_labels_do_not_mix_different_colors():
    records = [partition(0, COLORS, [.8, .2]), partition(1, COLORS[::-1], [.7, .3])]
    reference = fit_aligned_class_frequency(records, n_clusters=2)
    # Red: (.8 + .3) / 2; blue: (.2 + .7) / 2, not naive ID frequencies .75/.25.
    np.testing.assert_allclose(reference.for_local_centers(COLORS), [.55, .45])
    np.testing.assert_allclose(reference.for_local_centers(COLORS[::-1]), [.45, .55])


def test_reference_fit_is_invariant_to_local_label_permutations_and_image_order():
    extra = np.array([[75.0, -25.0, 20.0]])
    colors = np.vstack([COLORS, extra])
    original = [partition(0, colors, [.2, .3, .5]), partition(1, colors + 1, [.6, .3, .1])]
    perm = np.array([2, 0, 1])
    permuted = [partition(p.dataset_index, p.centers_lab[perm], p.proportions[perm])
                for p in original[::-1]]
    expected = fit_aligned_class_frequency(original, n_clusters=2, seed=7)
    actual = fit_aligned_class_frequency(permuted, n_clusters=2, seed=7)
    np.testing.assert_allclose(actual.centers_lab, expected.centers_lab)
    np.testing.assert_allclose(actual.frequencies, expected.frequencies)


def test_reference_fit_uses_pixel_proportions():
    reference = fit_aligned_class_frequency([partition(0, COLORS, [.9, .1])], n_clusters=1)
    np.testing.assert_allclose(reference.centers_lab[0], .9 * COLORS[0] + .1 * COLORS[1])
    np.testing.assert_allclose(reference.frequencies, [1.0])


def test_many_to_one_matching_preserves_total_area_mass():
    records = [partition(0, COLORS, [.4, .6]), partition(1, COLORS + 2, [.9, .1])]
    reference = fit_aligned_class_frequency(records, n_clusters=1)
    np.testing.assert_allclose(reference.frequencies, [1.0])
    np.testing.assert_allclose(reference.for_local_centers(COLORS), [1.0, 1.0])


def test_empty_and_duplicate_color_bins_do_not_create_spurious_mass():
    colors = np.vstack([COLORS[0], COLORS[0], COLORS[1]])
    reference = fit_aligned_class_frequency([partition(0, colors, [.3, .7, 0])], n_clusters=12)
    np.testing.assert_allclose(reference.centers_lab, COLORS[:1])
    np.testing.assert_allclose(reference.frequencies, [1.0])


@pytest.mark.parametrize("proportions", [[-.1, 1.1], [0, 0], [.2, .2], [np.nan, .5], [1]])
def test_invalid_proportions_are_rejected(proportions):
    with pytest.raises(ValueError):
        fit_aligned_class_frequency([partition(0, COLORS, proportions)], 2)


def test_classes_cannot_be_mixed_in_one_reference():
    with pytest.raises(ValueError, match="single class"):
        fit_aligned_class_frequency([
            partition(0, COLORS, [.5, .5], 0), partition(1, COLORS, [.5, .5], 1)
        ], 2)


def test_nearest_matching_rejects_nonfinite_colors():
    with pytest.raises(ValueError, match="finite"):
        nearest_reference_ids(np.array([[np.inf, 0, 0]]), COLORS)


class PartitionOnlyBuilder(AbstractPaletteBuilder):
    def build(self, dataset, output_path, **kwargs):
        raise NotImplementedError


def test_reference_pass_is_class_specific_and_respects_fixed_image_cap():
    red = np.full((4, 4, 3), [220, 20, 30], dtype=np.uint8)
    blue = np.full((4, 4, 3), [20, 20, 220], dtype=np.uint8)
    dataset = [(red, np.int64(0), None), (blue, np.int64(1), None),
               (blue, np.int64(0), None)]
    builder = PartitionOnlyBuilder(None, SimpleNamespace(), ["first", "second"])
    records, references = builder.prepare_aligned_frequency(
        dataset, lambda image: image, global_k=12, sample_size=16, max_images_per_class=1
    )
    assert [p.dataset_index for p in records] == [0, 1]
    assert set(references) == {0, 1}
    assert not np.allclose(references[0].centers_lab, references[1].centers_lab)
    for reference in references.values():
        np.testing.assert_allclose(reference.frequencies, [1.0])
    metadata = frequency_metadata(records, references, ["first", "second"], seed=42)
    assert str(metadata["frequency_scheme"]) == FREQUENCY_SCHEME
    np.testing.assert_array_equal(metadata["first_frequency_source_indices"], [0])
    np.testing.assert_array_equal(metadata["second_frequency_source_indices"], [1])


def test_reference_pass_rejects_empty_dataset():
    builder = PartitionOnlyBuilder(None, SimpleNamespace(), ["first"])
    with pytest.raises(ValueError, match="No images"):
        builder.prepare_aligned_frequency([], lambda image: image, 2, 16, 1)


def test_monochrome_image_uses_one_local_cluster():
    builder = PartitionOnlyBuilder(None, SimpleNamespace(), ["first"])
    lab = np.full((2, 2, 3), [50.0, 0.0, 0.0], dtype=np.float32)
    labels, centers = builder.compute_global_color_kmeans(lab, k=12, sample_size=8000)
    assert centers.shape == (1, 3)
    np.testing.assert_array_equal(labels, np.zeros((2, 2), dtype=int))
