import json
from datetime import datetime, timezone

import pytest

import glass_skull.activation_graft as graft


@pytest.fixture(autouse=True)
def _tmp_graft_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(graft, "CONCEPT_DIR", tmp_path / "concepts")
    monkeypatch.setattr(graft, "RUN_DIR", tmp_path / "runs")
    monkeypatch.setattr(graft, "GRAFT_PINS_PATH", tmp_path / "pins.json")


def _fake_trace_factory():
    def fake_trace(base_url, prompt, model_alias=None, layers=None, include_vectors=True):
        # positive prompts get +2.0 on dim 1 at every layer; shared content on dim 0
        boost = 2.0 if "POS" in prompt else 0.0
        return {
            "layer_inputs": [
                {"layer": layer, "token_index": tok, "vector": [5.0, boost if tok == 1 else 0.0, -1.0, 0.25]}
                for layer in (layers or [1, 2])
                for tok in (0, 1)
            ]
        }
    return fake_trace


def test_parse_prompt_pairs_line_matching() -> None:
    pairs = graft.parse_prompt_pairs("a POS\nb POS", "a\nb")
    assert len(pairs) == 2 and pairs[0]["positive_prompt"] == "a POS"
    with pytest.raises(ValueError):
        graft.parse_prompt_pairs("one\ntwo", "one")
    with pytest.raises(ValueError):
        graft.parse_prompt_pairs("", "x")


def test_middle_layers_covers_40_to_70_percent() -> None:
    layers = graft.middle_layers(30)
    assert layers[0] == 12 and layers[-1] == 21
    assert graft.middle_layers(1) == [0]


def test_build_concept_averages_pair_deltas_and_persists() -> None:
    pairs = graft.parse_prompt_pairs("q1 POS\nq2 POS", "q1\nq2")
    concept = graft.build_concept(
        "http://local", "sarcasm", pairs, layer_count=30, model_label="test-model",
        trace_fn=_fake_trace_factory(), chat_fn=lambda *a, **k: "sample reply",
        template_fn=None,
    )
    stats = concept["summary_stats"]
    assert stats["pair_count"] == 2
    assert stats["distinct_pair_count"] == 2
    assert stats["layers"] == graft.middle_layers(30)
    assert stats["hidden_size"] == 4
    assert stats["template_aligned"] is False  # template_fn=None -> raw prompts
    # resident magnitude of the positive final-token vector: [5, 2, -1, 0.25]
    expected_resid = (5.0**2 + 2.0**2 + 1.0**2 + 0.25**2) ** 0.5
    assert stats["mean_resid_norm"] == pytest.approx(expected_resid)
    assert concept["sample_response"] == "sample reply"
    # delta isolates the contrast dim: final token has +2.0 on dim 1, 0 elsewhere
    first_layer = str(stats["layers"][0])
    assert concept["concept_vectors"][first_layer] == [0.0, 2.0, 0.0, 0.0]
    saved = json.loads((graft.CONCEPT_DIR / f"{concept['id']}.json").read_text(encoding="utf-8"))
    assert saved["name"] == "sarcasm"
    assert graft.list_concepts()[0]["id"] == concept["id"]


def test_build_concept_traces_templated_prompts_when_available() -> None:
    pairs = graft.parse_prompt_pairs("q1 POS", "q1")
    traced = []

    def spy_trace(base_url, prompt, model_alias=None, layers=None, include_vectors=True):
        traced.append(prompt)
        return _fake_trace_factory()(base_url, prompt, model_alias, layers, include_vectors)

    concept = graft.build_concept(
        "http://local", "c", pairs, layer_count=30,
        trace_fn=spy_trace, chat_fn=lambda *a, **k: "r",
        template_fn=lambda base_url, prompt, model_alias=None: f"<sys><user>{prompt}<model>",
    )
    assert traced == ["<sys><user>q1 POS<model>", "<sys><user>q1<model>"]
    assert concept["summary_stats"]["template_aligned"] is True
    assert concept["summary_stats"]["token_strategy"] == "final_prompt_token_templated"

    # empty render (endpoint missing) falls back to the raw prompt
    fallback = graft.build_concept(
        "http://local", "c2", pairs, layer_count=30,
        trace_fn=_fake_trace_factory(), chat_fn=lambda *a, **k: "r",
        template_fn=lambda *a, **k: "",
    )
    assert fallback["summary_stats"]["template_aligned"] is False


def test_steering_payload_modes_scale_per_target_deltas() -> None:
    concept = {"concept_vectors": {"10": [0.0, 3.0, -1.0, 0.0]}, "name": "c"}
    norm = (3.0**2 + 1.0**2) ** 0.5
    scale = graft.TARGET_APPLY_NORM / norm
    plan = graft.steering_payload_from_concept(concept, "difference", token_scope="generated", top_dims=2)
    payload = plan["payload"]
    assert payload["token_scope"] == "generated"
    by_node = {t["node_id"]: t["delta"] for t in payload["targets"]}
    assert by_node == {"L10-N1": pytest.approx(3.0 * scale), "L10-N2": pytest.approx(-1.0 * scale)}
    inverse = graft.steering_payload_from_concept(concept, "inverse", top_dims=2)["payload"]
    inverse_by_node = {t["node_id"]: t["delta"] for t in inverse["targets"]}
    assert inverse_by_node == {"L10-N1": pytest.approx(-3.0 * scale), "L10-N2": pytest.approx(1.0 * scale)}
    strong = graft.steering_payload_from_concept(concept, "strong_blend", top_dims=1)
    assert strong["payload"]["targets"][0]["delta"] == pytest.approx(3.0 * 1.5 * scale)
    assert 0 < strong["norm_coverage"] <= 1.0


def test_default_payload_keeps_dims_until_coverage_target() -> None:
    # one dominant dim + a long tail: a fixed small cap would drop most of the
    # norm; the coverage default keeps enough tail dims to stay >= 95%
    tail = [0.5] * 60
    concept = {"concept_vectors": {"7": [10.0] + tail}, "name": "c"}
    plan = graft.steering_payload_from_concept(concept, "difference")
    assert plan["norm_coverage"] >= graft.NORM_COVERAGE_TARGET
    assert 1 < plan["target_count"] <= 61
    # explicit top_dims still applies a hard per-layer cap
    capped = graft.steering_payload_from_concept(concept, "difference", top_dims=1)
    assert capped["target_count"] == 1


def test_resid_norms_drive_apply_strength_when_present() -> None:
    # concept with build-time resid stats: each layer is normalized to
    # RESID_APPLY_FRACTION of the model's own resid_pre magnitude
    concept = {
        "concept_vectors": {"10": [3.0, 4.0], "11": [0.0, 10.0]},
        "summary_stats": {"mean_resid_norm": 250.0},
        "name": "c",
    }
    apply_norm = graft.RESID_APPLY_FRACTION * 250.0
    plan = graft.steering_payload_from_concept(concept, "difference", top_dims=2)
    by_node = {t["node_id"]: t["delta"] for t in plan["payload"]["targets"]}
    # layer 10 norm 5 -> scaled x3; layer 11 norm 10 -> scaled x1.5
    assert by_node["L10-N0"] == pytest.approx(3.0 * apply_norm / 5.0)
    assert by_node["L10-N1"] == pytest.approx(4.0 * apply_norm / 5.0)
    assert by_node["L11-N1"] == pytest.approx(apply_norm)
    # legacy concept without resid stats keeps the fixed-norm behavior
    legacy = {"concept_vectors": {"10": [3.0, 4.0]}, "name": "c"}
    legacy_plan = graft.steering_payload_from_concept(legacy, "difference", top_dims=2)
    legacy_by_node = {t["node_id"]: t["delta"] for t in legacy_plan["payload"]["targets"]}
    assert legacy_by_node["L10-N1"] == pytest.approx(4.0 * graft.TARGET_APPLY_NORM / 5.0)


def test_apply_norm_is_independent_of_pair_dilution() -> None:
    # same direction, 4x weaker raw norm (as if averaging diluted it):
    # applied deltas must be identical
    strong_concept = {"concept_vectors": {"10": [4.0, 0.0]}, "name": "a"}
    diluted_concept = {"concept_vectors": {"10": [1.0, 0.0]}, "name": "b"}
    strong_delta = graft.steering_payload_from_concept(strong_concept, "difference", top_dims=1)["payload"]["targets"][0]["delta"]
    diluted_delta = graft.steering_payload_from_concept(diluted_concept, "difference", top_dims=1)["payload"]["targets"][0]["delta"]
    assert strong_delta == pytest.approx(diluted_delta)
    assert strong_delta == pytest.approx(graft.TARGET_APPLY_NORM)


def test_run_steering_produces_baseline_steered_and_diff_summary() -> None:
    concept = {"id": "c1", "name": "sarcasm", "concept_vectors": {"5": [1.0, 0.0]}}

    def fake_chat(base_url, prompt, direct_activation_steering=None, **kwargs):
        return "steered output text" if direct_activation_steering else "baseline output text"

    run = graft.run_steering("http://local", concept, ["explain DNS"], "difference", chat_fn=fake_chat)
    result = run["results"][0]
    assert result["baseline"] == "baseline output text"
    assert result["steered"] == "steered output text"
    assert 0 < result["change_score"] < 1
    assert run["steering_mode"] == "difference"
    assert (graft.RUN_DIR / f"{run['id']}.json").exists()


def test_runs_created_at_same_instant_get_distinct_file_names(monkeypatch) -> None:
    concept = {"id": "c1", "name": "c", "concept_vectors": {"5": [1.0, 0.0]}}
    fake_chat = lambda *a, **k: "steered text" if k.get("direct_activation_steering") else "base text"

    class FixedDatetime:
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)

    monkeypatch.setattr(graft, "datetime", FixedDatetime)

    first = graft.run_steering("http://local", concept, ["p"], "difference", chat_fn=fake_chat)
    second = graft.run_steering("http://local", concept, ["p"], "difference", chat_fn=fake_chat)

    assert first["id"] != second["id"]
    assert {path.stem for path in graft.RUN_DIR.glob("*.json")} == {second["id"]}


def test_saving_run_preserves_it_across_later_runs() -> None:
    concept = {"id": "c1", "name": "c", "concept_vectors": {"5": [1.0, 0.0]}}
    fake_chat = lambda *a, **k: "steered text" if k.get("direct_activation_steering") else "base text"
    first = graft.run_steering("http://local", concept, ["p1"], "difference", chat_fn=fake_chat)

    saved = graft.save_run_pin(first["id"], title="Keep this run", notes="worth comparing later")
    second = graft.run_steering("http://local", concept, ["p2"], "difference", chat_fn=fake_chat)

    assert saved["saved"] is True
    assert saved["title"] == "Keep this run"
    remaining = {path.stem for path in graft.RUN_DIR.glob("*.json")}
    assert first["id"] in remaining
    assert second["id"] in remaining
    assert [item["id"] for item in graft.list_saved_runs()] == [first["id"]]


def test_saving_run_preserves_associated_concept_across_later_builds() -> None:
    pairs = graft.parse_prompt_pairs("a POS", "a")
    kwargs = dict(layer_count=30, trace_fn=_fake_trace_factory(), chat_fn=lambda *a, **k: "r", template_fn=None)
    concept = graft.build_concept("http://local", "saved-concept", pairs, **kwargs)
    fake_chat = lambda *a, **k: "steered text" if k.get("direct_activation_steering") else "base text"
    run = graft.run_steering("http://local", concept, ["p"], "difference", chat_fn=fake_chat)

    graft.save_run_pin(run["id"], title="Saved with concept", notes="")
    graft.build_concept("http://local", "newer-one", pairs, **kwargs)
    graft.build_concept("http://local", "newer-two", pairs, **kwargs)

    concepts = {item["id"]: item for item in graft.list_concepts()}
    assert concept["id"] in concepts
    assert concepts[concept["id"]]["pinned"] is True


def test_unsaving_last_pin_releases_concept_globally() -> None:
    pairs = graft.parse_prompt_pairs("a POS", "a")
    kwargs = dict(layer_count=30, trace_fn=_fake_trace_factory(), chat_fn=lambda *a, **k: "r", template_fn=None)
    concept = graft.build_concept("http://local", "tied", pairs, **kwargs)
    fake_chat = lambda *a, **k: "steered text" if k.get("direct_activation_steering") else "base text"
    run = graft.run_steering("http://local", concept, ["p"], "difference", chat_fn=fake_chat)
    graft.save_run_pin(run["id"], title="Tied pin", notes="")
    assert concept["id"] in graft.load_pinned_concepts()

    unsaved = graft.unsave_run(run["id"])

    assert unsaved["released_concept_id"] == concept["id"]
    assert concept["id"] not in graft.load_pinned_concepts()
    # the transient marker must not be persisted
    persisted = json.loads((graft.RUN_DIR / f"{run['id']}.json").read_text(encoding="utf-8"))
    assert "released_concept_id" not in persisted
    # with keep and pin both gone, the next build prunes the concept
    graft.build_concept("http://local", "successor", pairs, **kwargs)
    assert concept["id"] not in {item["id"] for item in graft.list_concepts()}


def test_unsave_keeps_concept_while_another_pin_references_it() -> None:
    concept = {"id": "c-shared", "name": "c", "concept_vectors": {"5": [1.0, 0.0]}}
    fake_chat = lambda *a, **k: "steered text" if k.get("direct_activation_steering") else "base text"
    first = graft.run_steering("http://local", concept, ["p1"], "difference", chat_fn=fake_chat)
    graft.save_run_pin(first["id"], title="one", notes="")
    second = graft.run_steering("http://local", concept, ["p2"], "difference", chat_fn=fake_chat)
    graft.save_run_pin(second["id"], title="two", notes="")

    unsaved = graft.unsave_run(first["id"])

    assert "released_concept_id" not in unsaved
    assert "c-shared" in graft.load_pinned_concepts()

    graft.unsave_run(second["id"])
    assert "c-shared" not in graft.load_pinned_concepts()


def test_release_concept_unsaves_every_linked_pin() -> None:
    concept = {"id": "c-rel", "name": "c", "concept_vectors": {"5": [1.0, 0.0]}}
    other = {"id": "c-other", "name": "o", "concept_vectors": {"5": [1.0, 0.0]}}
    fake_chat = lambda *a, **k: "steered text" if k.get("direct_activation_steering") else "base text"
    first = graft.run_steering("http://local", concept, ["p1"], "difference", chat_fn=fake_chat)
    graft.save_run_pin(first["id"], title="one", notes="")
    second = graft.run_steering("http://local", concept, ["p2"], "difference", chat_fn=fake_chat)
    graft.save_run_pin(second["id"], title="two", notes="")
    unrelated = graft.run_steering("http://local", other, ["p3"], "difference", chat_fn=fake_chat)
    graft.save_run_pin(unrelated["id"], title="other concept", notes="")

    released = graft.release_concept("c-rel")

    assert sorted(released["unsaved_run_ids"]) == sorted([first["id"], second["id"]])
    assert "c-rel" not in graft.load_pinned_concepts()
    assert graft.load_run(first["id"])["saved"] is False
    assert graft.load_run(second["id"])["saved"] is False
    # pins for other concepts are untouched
    assert graft.load_run(unrelated["id"])["saved"] is True
    assert "c-other" in graft.load_pinned_concepts()


def test_prune_concepts_protects_saved_run_concepts_without_pin_entry() -> None:
    pairs = graft.parse_prompt_pairs("a POS", "a")
    kwargs = dict(layer_count=30, trace_fn=_fake_trace_factory(), chat_fn=lambda *a, **k: "r", template_fn=None)
    concept = graft.build_concept("http://local", "orphan-guard", pairs, **kwargs)
    fake_chat = lambda *a, **k: "steered text" if k.get("direct_activation_steering") else "base text"
    run = graft.run_steering("http://local", concept, ["p"], "difference", chat_fn=fake_chat)
    graft.save_run_pin(run["id"], title="pin", notes="")
    # simulate a desynced pins file (hand-edited or legacy)
    graft.GRAFT_PINS_PATH.write_text("[]", encoding="utf-8")

    graft.build_concept("http://local", "successor", pairs, **kwargs)

    assert concept["id"] in {item["id"] for item in graft.list_concepts()}


def test_run_pin_title_and_notes_edits_persist() -> None:
    concept = {"id": "c1", "name": "c", "concept_vectors": {"5": [1.0, 0.0]}}
    fake_chat = lambda *a, **k: "steered text" if k.get("direct_activation_steering") else "base text"
    run = graft.run_steering("http://local", concept, ["p"], "difference", chat_fn=fake_chat)

    graft.save_run_pin(run["id"], title="First title", notes="first note")
    graft.save_run_pin(run["id"], title="Edited title", notes="edited\nnote")

    loaded = graft.load_run(run["id"])
    assert loaded["saved"] is True
    assert loaded["title"] == "Edited title"
    assert loaded["notes"] == "edited\nnote"
    assert loaded["updated_at"]
    persisted = json.loads((graft.RUN_DIR / f"{run['id']}.json").read_text(encoding="utf-8"))
    assert persisted["title"] == "Edited title"
    assert persisted["notes"] == "edited\nnote"


def test_unsaved_run_pin_becomes_eligible_for_pruning() -> None:
    concept = {"id": "c1", "name": "c", "concept_vectors": {"5": [1.0, 0.0]}}
    fake_chat = lambda *a, **k: "steered text" if k.get("direct_activation_steering") else "base text"
    first = graft.run_steering("http://local", concept, ["p1"], "difference", chat_fn=fake_chat)
    graft.save_run_pin(first["id"], title="Temporary", notes="")
    second = graft.run_steering("http://local", concept, ["p2"], "difference", chat_fn=fake_chat)

    unsaved = graft.unsave_run(first["id"])
    third = graft.run_steering("http://local", concept, ["p3"], "difference", chat_fn=fake_chat)

    remaining = {path.stem for path in graft.RUN_DIR.glob("*.json")}
    assert unsaved["saved"] is False
    assert first["id"] not in remaining
    assert second["id"] not in remaining
    assert third["id"] in remaining


def test_legacy_run_json_loads_with_unsaved_metadata_defaults() -> None:
    legacy = {
        "id": "legacy_run",
        "created_at": "2026-01-01T00:00:00+00:00",
        "concept_id": "c1",
        "concept_label": "legacy",
        "steering_mode": "difference",
        "token_scope": "generated",
        "strength_multiplier": 1.0,
        "target_count": 1,
        "norm_coverage": 1.0,
        "results": [],
    }
    graft.RUN_DIR.mkdir(parents=True, exist_ok=True)
    (graft.RUN_DIR / "legacy_run.json").write_text(json.dumps(legacy), encoding="utf-8")

    loaded = graft.load_run("legacy_run")

    assert loaded["saved"] is False
    assert loaded["title"] == ""
    assert loaded["notes"] == ""
    assert loaded["updated_at"] == "2026-01-01T00:00:00+00:00"
    assert graft.list_saved_runs() == []


def test_prune_runs_skips_unreadable_json() -> None:
    graft.RUN_DIR.mkdir(parents=True, exist_ok=True)
    corrupt = graft.RUN_DIR / "recoverable_saved_pin.json"
    corrupt.write_text("{", encoding="utf-8")

    deleted = graft.prune_runs(set())

    assert deleted == []
    assert corrupt.exists()


def test_run_steering_auto_tunes_down_when_first_output_degrades() -> None:
    concept = {"id": "c1", "name": "c", "concept_vectors": {"5": [10.0, 0.0]}}
    coherent_below = graft.TARGET_APPLY_NORM * 0.7  # deltas under this behave

    def fake_chat(base_url, prompt, direct_activation_steering=None, **kwargs):
        if direct_activation_steering is None:
            return "a calm normal baseline answer about things"
        peak = max(abs(t["delta"]) for t in direct_activation_steering["targets"])
        if peak > coherent_below:
            return '*"*"*"*"*"*"*"*"*"*"*"*"*"'  # symbol soup
        return "a calm answer about things, but sarcastic now"

    run = graft.run_steering("http://local", concept, ["p1", "p2"], "difference", chat_fn=fake_chat, auto_tune=True)
    assert run["auto_tuned"] is True
    assert run["requested_multiplier"] == 1.0
    assert run["strength_multiplier"] == pytest.approx(graft.AUTO_TUNE_FACTOR)
    for result in run["results"]:
        assert result["degradation"] == []
        assert "sarcastic" in result["steered"]

    # manual strength is the driver: without auto_tune the multiplier is
    # respected verbatim even when output degrades
    manual = graft.run_steering("http://local", concept, ["p1"], "difference", chat_fn=fake_chat)
    assert manual["auto_tuned"] is False
    assert manual["strength_multiplier"] == 1.0
    assert manual["results"][0]["degradation"] != []


def test_run_steering_keeps_an_empty_reply_as_a_degraded_result() -> None:
    from glass_skull.llama_client import EmptyReply

    concept = {"id": "c1", "name": "c", "concept_vectors": {"5": [10.0, 0.0]}}

    def fake_chat(base_url, prompt, direct_activation_steering=None, **kwargs):
        if direct_activation_steering and max(abs(t["delta"]) for t in direct_activation_steering["targets"]) > graft.TARGET_APPLY_NORM * 0.7:
            raise EmptyReply("llama.cpp returned no assistant text.")  # what chat_completion does with one
        return "a calm answer about things"

    # it used to end the run, and Autotune with it, on the case Autotune is for
    manual = graft.run_steering("http://local", concept, ["p1", "p2"], "difference", chat_fn=fake_chat)
    assert [result["steered"] for result in manual["results"]] == ["", ""]
    assert manual["results"][0]["degradation"] == ["empty output"]

    tuned = graft.run_steering("http://local", concept, ["p1", "p2"], "difference", chat_fn=fake_chat, auto_tune=True)
    assert tuned["strength_multiplier"] == pytest.approx(graft.AUTO_TUNE_FACTOR)
    assert all(result["steered"] and not result["degradation"] for result in tuned["results"])


def test_run_steering_does_not_tune_when_output_is_coherent() -> None:
    concept = {"id": "c1", "name": "c", "concept_vectors": {"5": [1.0, 0.0]}}

    def fake_chat(base_url, prompt, direct_activation_steering=None, **kwargs):
        return "steered but coherent answer" if direct_activation_steering else "baseline answer text here"

    run = graft.run_steering("http://local", concept, ["p1"], "difference", chat_fn=fake_chat, auto_tune=True)
    assert run["auto_tuned"] is False
    assert run["strength_multiplier"] == 1.0


def test_new_build_dumps_previous_unpinned_concepts() -> None:
    pairs = graft.parse_prompt_pairs("a POS", "a")
    kwargs = dict(layer_count=30, trace_fn=_fake_trace_factory(), chat_fn=lambda *a, **k: "r", template_fn=None)
    first = graft.build_concept("http://local", "one", pairs, **kwargs)
    graft.toggle_pinned_concept(first["id"])
    second = graft.build_concept("http://local", "two", pairs, **kwargs)
    third = graft.build_concept("http://local", "three", pairs, **kwargs)
    ids = {item["id"] for item in graft.list_concepts()}
    assert first["id"] in ids      # pinned survives
    assert second["id"] not in ids  # unpinned dumped by the next build
    assert third["id"] in ids       # newest kept
    assert graft.list_concepts()[-1]["pinned"] is True or any(item["pinned"] for item in graft.list_concepts())


def test_new_steering_run_dumps_previous_run_records() -> None:
    concept = {"id": "c1", "name": "c", "concept_vectors": {"5": [1.0, 0.0]}}
    fake_chat = lambda *a, **k: "same text output" if k.get("direct_activation_steering") else "base text output"
    first = graft.run_steering("http://local", concept, ["p"], "difference", chat_fn=fake_chat)
    second = graft.run_steering("http://local", concept, ["p"], "difference", chat_fn=fake_chat)
    remaining = {path.stem for path in graft.RUN_DIR.glob("*.json")}
    assert remaining == {second["id"]}


def test_degradation_flags_catch_repetition_and_empty() -> None:
    assert graft._degradation_flags("") == ["empty output"]
    assert "heavy repetition" in graft._degradation_flags("claro claro claro claro claro claro")
    assert graft._degradation_flags("a perfectly normal sentence with variety") == []


def test_latest_saved_run_for_concept_prefers_newest_saved_pin() -> None:
    def _write_run(run_id: str, concept_id: str, saved: bool, updated_at: str, strength: float) -> None:
        graft.save_run({
            "id": run_id,
            "concept_id": concept_id,
            "saved": saved,
            "created_at": updated_at,
            "updated_at": updated_at,
            "steering_mode": "difference",
            "token_scope": "generated",
            "strength_multiplier": strength,
            "results": [],
        })

    _write_run("old_pin", "c1", True, "2026-07-01T00:00:00+00:00", 0.8)
    _write_run("new_pin", "c1", True, "2026-07-02T00:00:00+00:00", 1.6)
    _write_run("newest_but_unsaved", "c1", False, "2026-07-03T00:00:00+00:00", 2.0)
    _write_run("other_concept_pin", "c2", True, "2026-07-04T00:00:00+00:00", 1.0)

    pin = graft.latest_saved_run_for_concept("c1")
    assert pin is not None
    assert pin["id"] == "new_pin"  # newest SAVED pin wins; unsaved runs are ignored
    assert pin["strength_multiplier"] == 1.6
    assert graft.latest_saved_run_for_concept("c2")["id"] == "other_concept_pin"
    assert graft.latest_saved_run_for_concept("no-such-concept") is None
    assert graft.latest_saved_run_for_concept("") is None


def test_append_concept_benchmark_accumulates_notes() -> None:
    graft.save_concept({"id": "c1", "name": "c", "concept_vectors": {"5": [1.0]}})
    note = {"benchmark": "sample_qa.jsonl", "score": 0.8, "correct": 4, "asked": 5, "total": 5, "strength": 1.0}
    graft.append_concept_benchmark("c1", note)
    graft.append_concept_benchmark("c1", {**note, "score": 0.6})
    saved = graft.load_concept("c1")
    assert [n["score"] for n in saved["benchmark_results"]] == [0.8, 0.6]
    summary = next(item for item in graft.list_concepts() if item["id"] == "c1")
    assert [n["score"] for n in summary["benchmark_results"]] == [0.8, 0.6]
