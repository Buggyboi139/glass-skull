import json

import glass_skull.benchmarks as bench


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_load_benchmark_jsonl_and_choice_index(tmp_path) -> None:
    path = _write(tmp_path / "qa.jsonl", "\n".join([
        json.dumps({"question": "2+2?", "answer": "4"}),
        json.dumps({"prompt": "Pick one", "choices": ["red", "blue"], "answer": 1}),
        "not json",
        json.dumps({"no_question_field": True}),
    ]))
    items = bench.load_benchmark(path)
    assert len(items) == 2
    assert items[0] == {"question": "2+2?", "answer": "4"}
    assert items[1]["answer"] == "B"  # integer answer with choices -> letter
    assert items[1]["choices"] == ["red", "blue"]


def test_load_benchmark_json_containers_and_csv_headers(tmp_path) -> None:
    json_path = _write(tmp_path / "qa.json", json.dumps({
        "questions": [{"problem": "17*6?", "solution": "102"}],
    }))
    assert bench.load_benchmark(json_path) == [{"question": "17*6?", "answer": "102"}]
    list_path = _write(tmp_path / "list.json", json.dumps([{"q": "capital of France?", "a": "Paris"}]))
    assert bench.load_benchmark(list_path)[0]["answer"] == "Paris"
    # headers are case/space-insensitive (GPQA-style "Correct Answer")
    csv_path = _write(tmp_path / "qa.csv", "Question,Correct Answer\nWho wrote Hamlet?,Shakespeare\n")
    assert bench.load_benchmark(csv_path) == [{"question": "Who wrote Hamlet?", "answer": "Shakespeare"}]


def test_load_benchmark_cache_invalidates_on_change(tmp_path) -> None:
    path = _write(tmp_path / "qa.jsonl", json.dumps({"question": "q1", "answer": "a1"}))
    assert len(bench.load_benchmark(path)) == 1
    _write(path, "\n".join([
        json.dumps({"question": "q1", "answer": "a1"}),
        json.dumps({"question": "q2", "answer": "a2"}),
    ]))
    assert len(bench.load_benchmark(path)) == 2


def test_list_benchmarks_skips_metadata_only_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GLASS_SKULL_BENCHMARK_DIR", str(tmp_path))
    _write(tmp_path / "sub" / "qa.jsonl", json.dumps({"question": "q", "answer": "a"}))
    _write(tmp_path / "metadata.json", json.dumps({"benchmarks": [{"name": "GPQA", "source_url": "x"}]}))
    _write(tmp_path / "notes.txt", "not a benchmark")
    found = bench.list_benchmarks()
    assert [entry["name"] for entry in found] == ["sub/qa.jsonl"]
    assert found[0]["title"] == "sub/qa.jsonl (1 question)"
    assert found[0]["items"] == 1


def test_render_question_formats_choices() -> None:
    text = bench.render_question({"question": "Pick", "answer": "B", "choices": ["red", "blue"]})
    assert "A) red" in text and "B) blue" in text and "letter" in text
    plain = bench.render_question({"question": "2+2?", "answer": "4"})
    assert "final answer" in plain and "A)" not in plain


def test_grade_response_multiple_choice_and_free_answers() -> None:
    choices = ["red", "blue", "green"]
    assert bench.grade_response("B", "B", choices)
    assert bench.grade_response("The answer is (b).", "B", choices)
    assert not bench.grade_response("A", "B", choices)
    # no standalone letter: fall back to the chosen answer's text
    assert bench.grade_response("definitely blue", "B", choices)
    # short answers need whole-token matches: "4" must not match "42"
    assert bench.grade_response("It equals 4.", "4")
    assert not bench.grade_response("It equals 42.", "4")
    # longer answers grade by normalized containment
    assert bench.grade_response("Plants absorb Carbon Dioxide from air.", "carbon dioxide")
    assert not bench.grade_response("", "x")
    assert not bench.grade_response("anything", "")


def test_multiple_choice_answers_given_as_text_or_said_in_words(tmp_path) -> None:
    # the model is asked for a letter, so an answer given as a choice's text becomes its letter
    path = _write(tmp_path / "qa.jsonl", "\n".join(json.dumps(row) for row in [
        {"question": "Capital of Italy?", "choices": ["Paris", "Rome"], "answer": "Rome"},
        {"question": "1+1?", "choices": ["1", "2", "3"], "answer": "2"},
        {"question": "Universal recipient?", "choices": ["A", "B", "AB", "O"], "answer": "AB"},
        {"question": "Pick", "choices": ["red", "blue"], "answer": "B"},
        {"question": "Pick", "choices": ["red", "blue"], "answer": "yellow"},
    ]))
    assert [item["answer"] for item in bench.load_benchmark(path)] == ["B", "B", "C", "B", "yellow"]

    choices = ["red", "blue", "green"]
    assert bench.grade_response("I think B", "B", choices)
    assert bench.grade_response("It's B.", "B", choices)
    assert not bench.grade_response("I think C", "B", choices)


def test_run_benchmark_goes_on_after_an_empty_reply() -> None:
    from glass_skull.llama_client import EmptyReply

    def fake_chat(base_url, prompt, **kwargs):
        if "q1" in prompt:
            raise EmptyReply("llama.cpp returned no assistant text.")
        return "yes"

    items = [{"question": f"q{i}", "answer": "yes"} for i in range(3)]
    result = bench.run_benchmark("http://local", items, chat_fn=fake_chat)
    assert (result["asked"], result["correct"]) == (3, 2)
    assert result["results"][1] == {"question": "q1", "answer": "yes", "response": "", "correct": False}


def test_run_benchmark_grades_counts_and_caps(tmp_path) -> None:
    items = [{"question": f"q{i}", "answer": "yes"} for i in range(4)]
    calls = []

    def fake_chat(base_url, prompt, direct_activation_steering=None, **kwargs):
        calls.append({"prompt": prompt, "steering": direct_activation_steering, "temp": kwargs.get("temperature")})
        return "yes" if len(calls) % 2 else "no"

    payload = {"enabled": True, "targets": []}
    result = bench.run_benchmark("http://local", items, steering_payload=payload, max_questions=3, chat_fn=fake_chat)
    assert result["asked"] == 3 and result["total"] == 4
    assert result["correct"] == 2 and result["score"] == 2 / 3
    assert len(result["results"]) == 3 and result["results"][0]["correct"] is True
    assert all(call["steering"] is payload and call["temp"] == 0.0 for call in calls)
    unsteered = bench.run_benchmark("http://local", items[:1], chat_fn=lambda *a, **k: "yes")
    assert unsteered["score"] == 1.0
