from src.preprocessing import tokenize, build_vocab, replace_unk, add_sentence_tokens

def test_tokenize():
    text = "Hello, World! This is a test."
    expected_tokens = ["hello", "world", "this", "is", "a", "test"]
    assert tokenize(text) == expected_tokens

def test_add_sentence_tokens():
    tokens = ["hello", "world"]
    # Testing for the trigram-ready double start token
    assert add_sentence_tokens(tokens) == ["<s>", "<s>", "hello", "world", "</s>"]

def test_build_vocab():
    tokenized_texts = [
        ["hello", "world"],
        ["hello", "test"],
        ["test", "case"],
        ["example", "text"]
    ]
    vocab = build_vocab(tokenized_texts, min_freq=1)
    assert "hello" in vocab
    assert "test" in vocab
    assert "<UNK>" in vocab
    assert "<s>" in vocab

def test_replace_unk():
    tokens = ["hello", "world", "test", "case"]
    vocab = {"hello", "test", "<UNK>"}
    expected_tokens = ["hello", "<UNK>", "test", "<UNK>"]
    assert replace_unk(tokens, vocab) == expected_tokens