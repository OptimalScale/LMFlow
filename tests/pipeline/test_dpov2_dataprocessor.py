import pytest

from lmflow.pipeline.utils.dpov2_dataprocessor import PreferenceDataCollatorWithPadding


class CharacterTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(map(ord, text)), "attention_mask": [1] * len(text)}


@pytest.mark.parametrize("long_side", ["chosen", "rejected"])
@pytest.mark.parametrize("mode", ["keep_start", "keep_end"])
def test_response_budget_uses_retained_prompt_length(long_side, mode):
    tokenizer = CharacterTokenizer()
    collator = PreferenceDataCollatorWithPadding(
        tokenizer=tokenizer, max_length=8, max_prompt_length=5, truncation_mode=mode
    )
    short_side = "rejected" if long_side == "chosen" else "chosen"
    responses = {long_side: "abcdefgh", short_side: "xyz"}
    batch = collator.tokenize_batch_element("hi", **responses)

    for side, response in responses.items():
        expected = (list(map(ord, response)) + [tokenizer.eos_token_id])[:6]
        assert batch[f"{side}_input_ids"] == list(map(ord, "hi")) + expected
        assert batch[f"{side}_labels"] == [-100, -100] + expected
        assert batch[f"{side}_attention_mask"] == [1] * (2 + len(expected))
