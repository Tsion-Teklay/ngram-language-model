from src.ngram import NGramModel
from src.smoothing import InterpolatedModel


def setup_model():
    model = NGramModel()
    data = [
        ["i", "love", "pizza"],
        ["i", "love", "food"]
    ]
    model.train(data)
    return model


def test_interpolation_seen():
    base_model = setup_model()
    interp = InterpolatedModel(base_model)

    logp = interp.get_log_probability("i", "love", "pizza")
    assert logp != float("-inf")


def test_interpolation_unseen():
    base_model = setup_model()
    interp = InterpolatedModel(base_model)

    # unseen trigram but unigram exists
    logp = interp.get_log_probability("pizza", "pizza", "food")
    assert logp != float("-inf")


def test_interpolation_prob_positive():
    base_model = setup_model()
    interp = InterpolatedModel(base_model)

    prob = interp.get_probability("i", "love", "pizza")
    assert prob > 0