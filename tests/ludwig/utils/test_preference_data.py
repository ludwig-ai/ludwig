import pandas as pd
import pytest

from ludwig.backend import LOCAL_BACKEND
from ludwig.schema.model_config import ModelConfig
from ludwig.utils.preference_data import check_preference_columns, get_preference_features, parse_preference_labels


def _config(trainer: dict) -> dict:
    return ModelConfig.from_dict(
        {
            "model_type": "llm",
            "base_model": "facebook/opt-350m",
            "input_features": [{"name": "prompt", "type": "text"}],
            "output_features": [{"name": "response", "type": "text", "preprocessing": {"max_sequence_length": 7}}],
            "trainer": trainer,
        }
    ).to_dict()


@pytest.mark.parametrize("trainer_type", ["dpo", "orpo"])
def test_rejected_response_is_preprocessed_like_the_chosen_one(trainer_type):
    config = _config({"type": trainer_type, "rejected_column": "worse.answer"})
    (feature,) = get_preference_features(config)
    assert feature["type"] == "text"
    assert feature["column"] == "worse_answer"  # sanitized like the columns of the dataset
    assert feature["preprocessing"] == config["output_features"][0]["preprocessing"]
    assert feature["proc_column"] != config["output_features"][0]["proc_column"]


def test_kto_label_is_a_binary_feature():
    (feature,) = get_preference_features(_config({"type": "kto", "label_column": "liked"}))
    assert (feature["type"], feature["column"]) == ("binary", "liked")


def test_other_trainers_have_no_preference_feature():
    assert get_preference_features(_config({"type": "finetune"})) == []
    assert get_preference_features({"model_type": "ecd", "trainer": {}}) == []


def test_missing_column_error_names_the_parameter_and_the_columns():
    with pytest.raises(ValueError, match=r"`rejected` \(`trainer.rejected_column`\).*\['prompt', 'response'\]"):
        check_preference_columns(_config({"type": "dpo"}), ["prompt", "response"])


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([True, False], [True, False]),
        ([1, 0], [True, False]),
        (["yes", "no"], [True, False]),
        # Binary features read any number but 0 as true, which would reward the responses labeled -1.
        ([1, -1], [True, False]),
        (["true", None], [True, None]),
    ],
)
def test_parse_labels(labels, expected):
    columns = {"label": pd.Series(labels, dtype=object)}
    parse_preference_labels(_config({"type": "kto"}), columns, LOCAL_BACKEND.df_engine)
    parsed = [None if pd.isna(label) else label for label in columns["label"]]
    assert parsed == expected


def test_parse_labels_rejects_values_without_a_certain_meaning():
    columns = {"label": pd.Series(["good", "bad", "yes"])}
    with pytest.raises(ValueError, match="must hold booleans.*good.*bad"):
        parse_preference_labels(_config({"type": "kto"}), columns, LOCAL_BACKEND.df_engine)
