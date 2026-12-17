"""The amount in words: a cheque often ends the line with "seulement" ("Mille cinq cents dirhams seulement").
That word has no value but used to make the whole line unreadable, so a CORRECT reading was thrown away by every check that compares the words with
the figures (the first reading, the extra passes, reconcile_amounts) and a wrong reading (35 500,60 instead of 1 500,00) was the only one left."""
import pytest

from documind.inference import cheques


@pytest.mark.parametrize("text", [
    "Mille cinq cent dirhams seulement",
    "Mille cinq cents dirhams seulement",
    "Mille cinq cent dirhams seulement.",
    "mille cinq cent dirhams uniquement",
    "Mille cinq cent dirhams sevlement",            # one letter wrong (OCR)
    "Mille cinq cent dirhams seulemert",
    "Mille cinq cent dirhams",
])
def test_filler_word_after_the_amount_is_ignored(text):
    assert cheques.words_to_number(text) == (1500, 0, "MAD")


def test_filler_word_with_centimes():
    assert cheques.words_to_number("Quarante euros et cinquante centimes seulement") == (40, 50, "EUR")


def test_filler_word_does_not_make_garbage_readable():
    assert cheques.words_to_number("Mille cinq cent banane seulement") is None
    assert cheques.words_to_number("seulement") is None or cheques.words_to_number("seulement") == (0, 0, "")


def test_figures_and_words_agree_when_the_words_end_with_seulement():
    got = {"amount_digits": {"raw_text": "1 500,00", "bbox": [0, 0, 1, 1]},
           "amount_words": {"raw_text": "Mille cinq cent dirhams seulement", "bbox": [0, 0, 1, 1]}}
    r = cheques.interpret(got)
    assert r["checks"]["amount_match"] is True and r["values"]["currency"] == "MAD"
    assert not [w for w in r["warnings"] if w["code"] in ("amount_mismatch", "amount_not_checked")]


def test_a_wrong_reading_still_raises_the_mismatch_warning():
    got = {"amount_digits": {"raw_text": "1 500,00", "bbox": [0, 0, 1, 1]},
           "amount_words": {"raw_text": "Trente cinq mille cinq cent dirhams soixante centimes", "bbox": [0, 0, 1, 1]}}
    r = cheques.interpret(got)
    assert r["checks"]["amount_match"] is False
    assert any(w["code"] == "amount_mismatch" and "35,500.60" in w["message"] for w in r["warnings"])


@pytest.mark.parametrize("text", [
    "pavez contrece cheque . Mille cing cent dirhams seulement ...",          # real readings of the handwriting model
    "pavez contrececreque . Mille cing cent dirhams seulement ... .",
    "Payez contre ce ch\u00e8que Mille cinq cent dirhams seulement",
    "Payez contre ce ch\u00e8que non endossable Mille cinq cent dirhams",
])
def test_printed_sentence_before_the_amount_is_ignored(text):
    assert cheques.words_to_number(text) == (1500, 0, "MAD")


def test_text_without_the_printed_sentence_is_left_alone():
    for t in ("Mille cinq cent dirhams", "Cent dirhams", "Trente-cinq mille dirhams", "One Hundred Pounds Only"):
        assert cheques.strip_printed_label(t) == t

