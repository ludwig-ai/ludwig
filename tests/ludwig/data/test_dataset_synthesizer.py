import copy

from ludwig.data import dataset_synthesizer


def test_build_synthetic_dataset(tmpdir):
    features = [
        {"name": "text", "type": "text"},
        {"name": "category", "type": "category"},
        {"name": "number", "type": "number"},
        {"name": "binary", "type": "binary"},
        {"name": "set", "type": "set"},
        {"name": "bag", "type": "bag"},
        {"name": "sequence", "type": "sequence"},
        {"name": "timeseries", "type": "timeseries"},
        {"name": "date", "type": "date"},
        {"name": "h3", "type": "h3"},
        {"name": "vector", "type": "vector"},
        {"name": "audio", "type": "audio"},
        {"name": "image", "type": "image"},
    ]
    assert len(list(dataset_synthesizer.build_synthetic_dataset(100, features, tmpdir))) == 101  # Extra for the header.


def test_build_synthetic_dataset_does_not_modify_the_features():
    features = [
        {"name": "category", "type": "category", "decoder": {"vocab_size": 3}},
        {"name": "sequence", "type": "sequence", "encoder": {"type": "embed", "vocab_size": 4, "max_len": 5}},
    ]
    expected_features = copy.deepcopy(features)

    rows = list(dataset_synthesizer.build_synthetic_dataset(20, features))

    assert features == expected_features
    # The generation parameters nested in the decoder and encoder are still used.
    assert len({row[0] for row in rows[1:]}) <= 3
    assert all(len(row[1].split()) == 5 for row in rows[1:])
    assert len({token for row in rows[1:] for token in row[1].split()}) <= 4


def test_build_synthetic_dataset_reads_top_level_generation_parameters():
    features = [{"name": "text", "type": "text", "vocab_size": 2, "max_len": 3}]

    rows = list(dataset_synthesizer.build_synthetic_dataset(20, features))

    assert all(len(row[0].split()) <= 3 for row in rows[1:])
    assert len({token for row in rows[1:] for token in row[0].split()}) <= 2
