import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.text_encoders.longcat_image import split_quotation  # noqa: E402


def test_split_quotation_keeps_multiple_contractions():
    assert split_quotation("I can't and won't") == [("I can't and won't", False)]
    assert split_quotation("a woman's hat and a man's coat, a sign reads \"don't panic\"") == [
        ("a woman's hat and a man's coat, a sign reads ", False),
        ("\"don't panic\"", True),
    ]


def test_split_quotation_adjacent_and_nested_contractions():
    # "man's" is a substring of "woman's"; "can't" and "can'tcan" must not be confused
    assert split_quotation("woman's man's") == [("woman's man's", False)]
    assert split_quotation("can'tcan can't") == [("can'tcan can't", False)]
    # words glued together come back unchanged
    assert split_quotation("can'tcan't can't") == [("can'tcan't can't", False)]
    assert split_quotation("can'tcan'tcan't can't can'tcan't") == [
        ("can'tcan'tcan't can't can'tcan't", False)
    ]
    assert split_quotation("can't can't can't") == [("can't can't can't", False)]
    assert split_quotation("a don't b \"don't panic\"") == [("a don't b ", False), ("\"don't panic\"", True)]


def test_split_quotation_keeps_apostrophes_inside_words():
    assert split_quotation("a rock'n'roll band, a sign reads 'hello'") == [
        ("a rock'n'roll band, a sign reads ", False),
        ("'hello'", True),
    ]


def test_split_quotation_keeps_placeholder_like_text():
    prompt = "longcat_$##0##$_longcat and longcat_$##$_longcat can't"
    assert split_quotation(prompt) == [(prompt, False)]


def test_split_quotation_closing_quote_next_to_text():
    assert split_quotation("a sign 'it's'beautiful day") == [
        ("a sign ", False),
        ("'it's'", True),
        ("beautiful day", False),
    ]
    assert split_quotation("'rock'n'roll' band") == [("'rock'n'roll'", True), (" band", False)]
