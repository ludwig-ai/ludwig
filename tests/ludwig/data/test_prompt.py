import ast
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from ludwig.backend import LOCAL_BACKEND
from ludwig.constants import CATEGORY, COLUMN, DECODER, ENCODER, NAME, TEXT, TYPE
from ludwig.data.preprocessing import handle_features_with_prompt_config
from ludwig.data.prompt import _leave_out_query_row, format_input_with_prompt, IS_INDEXED_ROW
from ludwig.models.retrieval import RandomRetrieval, RetrievalModel, SemanticRetrieval


def test_few_shot_query_uses_only_the_indexed_column():
    """The retrieval query has only the input column, so labels and other fields don't change the neighbors."""
    df = pd.DataFrame({"label": ["good", "bad"], "review": ["same", "same"], "split": [1, 2], "price": [2.5, 3.0]})
    context = [{"review": "training review", "label": "good"}]

    def search(query, backend, k, return_data):
        pd.testing.assert_frame_equal(query, df[["review"]])
        return [context] * len(query)

    prompts = format_input_with_prompt(
        "review",
        df,
        LOCAL_BACKEND,
        "Rate",
        retrieval_model=Mock(spec=RetrievalModel, search=search),
        k=1,
        template="{__task__} {__sample__} at {price:.2f} with {__context__}",
    )

    assert prompts.tolist() == [f"Rate same at 2.50 with {context}", f"Rate same at 3.00 with {context}"]


def test_training_rows_leave_themselves_out_of_the_context():
    """A training row is in the index, so its context leaves it out and keeps k other examples."""
    df = pd.DataFrame({"review": ["a", "b", "c"], "label": ["good", "bad", "good"]})
    split = pd.Series([0, 0, 2])
    retrieved = {
        "a": [{"review": "a", "label": "good"}, {"review": "b", "label": "bad"}, {"review": "d", "label": "bad"}],
        "b": [{"review": "a", "label": "good"}, {"review": "b", "label": "bad"}, {"review": "d", "label": "bad"}],
        "c": [{"review": "a", "label": "good"}, {"review": "b", "label": "bad"}, {"review": "d", "label": "bad"}],
    }

    def search(query, backend, k, return_data):
        assert k == 3
        return [retrieved[review] for review in query["review"]]

    prompts = format_input_with_prompt(
        "review",
        df,
        LOCAL_BACKEND,
        None,
        retrieval_model=Mock(spec=RetrievalModel, search=search),
        k=2,
        template="{__sample__} with {__context__}",
        split_col=split,
    )

    assert prompts.tolist() == [
        f"a with {[retrieved['a'][1], retrieved['a'][2]]}",
        f"b with {[retrieved['b'][0], retrieved['b'][2]]}",
        f"c with {retrieved['c'][:2]}",
    ]
    assert IS_INDEXED_ROW not in df.columns


def test_leave_out_query_row_matches_values_read_back_from_csv():
    """An index loaded from the cache can read the string "3" back as the number 3."""
    examples = [{"x": 3, "y": "a"}, {"x": 4, "y": "b"}]
    assert _leave_out_query_row(examples, {"x": "3"}, k=1) == [{"x": 4, "y": "b"}]
    assert _leave_out_query_row(examples, {"x": "5"}, k=1) == [{"x": 3, "y": "a"}]


def test_few_shot_retrieval_with_a_column_that_is_not_the_feature_name(tmp_path, monkeypatch):
    """The index reads the dataset columns, and no training row is in its own context, with real random retrieval."""
    monkeypatch.setenv("LUDWIG_CACHE", str(tmp_path))
    num_training_rows = 4
    df = pd.DataFrame(
        {
            "review_text": ["r0", "r1", "r2", "r3", "r4", "r5"],
            "rating": ["good", "bad", "good", "bad", "good", "bad"],
            "split": [0] * num_training_rows + [2, 2],
        }
    )
    # Preprocessing tells input and output features apart by their encoder and decoder.
    input_feature = {NAME: "review", COLUMN: "review_text", TYPE: TEXT, ENCODER: {}, "preprocessing": {}}
    output_feature = {NAME: "label", COLUMN: "rating", TYPE: CATEGORY, DECODER: {}, "preprocessing": {}}
    config = {
        "prompt": {
            "template": "{__sample__} ||| {__context__}",
            "task": None,
            # As many examples as training rows: before leaving the row out, every context had the row itself.
            "retrieval": {"type": "random", "index_name": None, "model_name": None, "k": num_training_rows},
        }
    }

    dataset_cols = handle_features_with_prompt_config(
        config, df, [input_feature, output_feature], backend=LOCAL_BACKEND, split_col=df["split"]
    )

    for prompt, split in zip(dataset_cols["review_text"], df["split"]):
        sample, context = prompt.split(" ||| ")
        examples = ast.literal_eval(context)
        assert all(set(example) == {"review_text", "rating"} for example in examples)
        reviews = [example["review_text"] for example in examples]
        if split == 0:
            assert sample not in reviews
            assert len(reviews) == num_training_rows - 1
        else:
            assert sorted(reviews) == ["r0", "r1", "r2", "r3"]


@pytest.mark.parametrize("retrieval_type", ["random", "semantic"])
def test_retrieval_returns_the_whole_index_when_k_is_larger(retrieval_type):
    """With fewer rows than k, every row comes once: FAISS pads with -1, which iloc read as the last row."""
    index_df = pd.DataFrame({"review": ["a", "b", "c"], "label": ["good", "bad", "good"]})
    if retrieval_type == "semantic":
        pytest.importorskip("faiss")
        # Skips loading a sentence transformer: one-hot embeddings of the reviews are enough for the index.
        model = SemanticRetrieval.__new__(SemanticRetrieval)
        model.best_batch_size = None
        vectors = {'{"review": "%s"}' % review: np.eye(4, dtype=np.float32)[i] for i, review in enumerate("abcd")}
        model._encode = lambda row_strs, backend: np.stack([vectors[row_str] for row_str in row_strs])
    else:
        model = RandomRetrieval()
    model.create_dataset_index(index_df, LOCAL_BACKEND, columns_to_index=["review"])

    results = model.search(pd.DataFrame({"review": ["a", "d"]}), LOCAL_BACKEND, k=5, return_data=True)

    for examples in results:
        assert sorted(example["review"] for example in examples) == ["a", "b", "c"]
