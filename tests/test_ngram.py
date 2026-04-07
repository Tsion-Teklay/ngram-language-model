import pytest
from src.ngram import NGramModel

def setup_model():
    model = NGramModel()
    data = [
        ["i", "love", "pizza"],
        ["i", "love", "food"]
    ]
    model.train(data)
    return model

def test_unigram_probability():
    model = setup_model()
    logp = model.unigram_prob("love")
    assert logp != float("-inf")
    assert logp <= 0

def test_bigram_probability_seen():
    model = setup_model()
    logp = model.bigram_prob("love", "pizza")
    assert logp != float("-inf")

def test_bigram_probability_unseen():
    model = setup_model()
    logp = model.bigram_prob("pizza", "love")
    assert logp == float("-inf")

def test_trigram_probability_seen():
    model = setup_model()
    logp = model.trigram_prob("i", "love", "pizza")
    assert logp != float("-inf")

def test_get_log_probability_unigram():
    model = setup_model()
    # Now correctly passes 1 argument
    logp = model.get_log_probability("pizza")
    assert logp != float("-inf")

def test_get_log_probability_bigram():
    model = setup_model()
    # Now correctly passes 2 arguments
    logp = model.get_log_probability("love", "pizza")
    assert logp != float("-inf")

def test_get_log_probability_trigram():
    model = setup_model()
    # Now correctly passes 3 arguments
    logp = model.get_log_probability("i", "love", "pizza")
    assert logp != float("-inf")

def test_invalid_ngram_length():
    model = setup_model()
    # This will now correctly trigger the ValueError we added
    with pytest.raises(ValueError):
        model.get_log_probability("i", "love", "pizza", "today")

def test_probability_order():
    model = setup_model()
    seen = model.bigram_prob("love", "pizza")
    unseen = model.bigram_prob("pizza", "love")
    assert seen > unseen