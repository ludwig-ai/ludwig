from unittest.mock import Mock

import pandas as pd

from ludwig.backend import LOCAL_BACKEND
from ludwig.data.preprocessing import is_input_feature
from ludwig.data.prompt import format_input_with_prompt
from ludwig.models.retrieval import RetrievalModel
from tests.integration_tests.utils import text_feature


def test_is_input_feature():
    # Adds encoder when output_feature=False
    assert is_input_feature(text_feature(output_feature=False)) is True
    # Adds decoder when output_feature=True
    assert is_input_feature(text_feature(output_feature=True)) is False


def test_few_shot_query_uses_only_the_indexed_column():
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
