from comfy.text_encoders.longcat_image import split_quotation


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
    # two adjacent placeholders must not read as one longer placeholder
    assert split_quotation("can'tcan't can't") == [("can'tcan't can't", False)]
    assert split_quotation("can'tcan'tcan't can't can'tcan't") == [
        ("can'tcan'tcan't can't can'tcan't", False)
    ]
    assert split_quotation("can't can't can't") == [("can't can't can't", False)]
    assert split_quotation("a don't b \"don't panic\"") == [("a don't b ", False), ("\"don't panic\"", True)]
