import random

from app.tags import TagFilter


def run(chunks):
    f = TagFilter()
    out = "".join(f.feed(c) for c in chunks) + f.flush()
    return out, f.tags


def test_tag_at_start():
    assert run(["<<P1>>Fine. I moved the car."]) == ("Fine. I moved the car.", ["P1"])


def test_tag_split_across_chunks():
    text, tags = run(["<", "<P", "3", ">", "> I may have gone up."])
    assert text == " I may have gone up."
    assert tags == ["P3"]


def test_plain_angle_brackets_pass_through():
    assert run(["a < b and c <x> d"]) == ("a < b and c <x> d", [])


def test_random_chunking_is_stable():
    src = "<<CONFESS>>All right... <<P2>>I did it. 3 < 4."
    for seed in range(200):
        rng = random.Random(seed)
        chunks, i = [], 0
        while i < len(src):
            n = rng.randint(1, 5)
            chunks.append(src[i:i + n])
            i += n
        assert run(chunks) == ("All right... I did it. 3 < 4.", ["CONFESS", "P2"])


def test_text_streams_without_waiting_for_tags():
    f = TagFilter()
    assert f.feed("Hello detective") == "Hello detective"
