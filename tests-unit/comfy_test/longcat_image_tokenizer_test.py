from comfy.text_encoders.longcat_image import split_quotation


def test_split_quotation_keeps_multiple_contractions():
    assert split_quotation("I can't and won't") == [("I can't and won't", False)]
    assert split_quotation("a woman's hat and a man's coat, a sign reads \"don't panic\"") == [
        ("a woman's hat and a man's coat, a sign reads ", False),
        ("\"don't panic\"", True),
    ]
