import json

import numpy as np
import pytest

import glass_skull.jacobian_lens as jlens
from pathlib import Path
from glass_skull.llama_client import (
    jacobian_lens_supported,
    steering_project_out_supported,
)


LENS_CAPS = {"capabilities": {"jacobian_lens": {"supported": True, "final_residual_layer_id": 4}}}
PROJECT_OUT_CAPS = {"capabilities": {"direct_activation_steering": {"project_out": {"supported": True}}}}


def _accumulate_stats(X: np.ndarray, Y: np.ndarray, dtype=np.float64) -> dict:
    """Accumulate fit statistics exactly per the server spec."""
    Xa = X.astype(dtype)
    return {
        "gram": Xa.T @ Xa,
        "cross": Xa.T @ Y.astype(dtype),
        "sx": X.sum(axis=0).astype(np.float64),
        "sy": Y.sum(axis=0).astype(np.float64),
        "n": X.shape[0],
    }


def test_ridge_solve_recovers_affine_map() -> None:
    rng = np.random.default_rng(7)
    d, n = 8, 4000
    A_true = rng.normal(size=(d, d))
    b_true = rng.normal(size=d)
    X = rng.normal(size=(n, d)) + 0.5
    Y = X @ A_true.T + b_true + rng.normal(scale=1e-3, size=(n, d))
    stats = _accumulate_stats(X, Y)
    A, b = jlens.ridge_solve(stats["gram"], stats["cross"], stats["sx"], stats["sy"], stats["n"])
    assert np.allclose(A, A_true, atol=5e-3)
    assert np.allclose(b, b_true, atol=5e-3)


def test_ridge_solve_f32_accumulation_stays_bounded() -> None:
    rng = np.random.default_rng(11)
    d, n = 8, 4000
    A_true = rng.normal(size=(d, d))
    X = rng.normal(size=(n, d))
    Y = X @ A_true.T
    stats = _accumulate_stats(X, Y, dtype=np.float32)
    A, _ = jlens.ridge_solve(stats["gram"], stats["cross"], stats["sx"], stats["sy"], stats["n"])
    assert np.allclose(A, A_true, atol=5e-2)


def test_lens_gguf_roundtrip(tmp_path) -> None:
    pytest.importorskip("gguf")
    rng = np.random.default_rng(3)
    d = 6
    jacobians = {1: rng.normal(size=(d, d)).astype(np.float32), 3: rng.normal(size=(d, d)).astype(np.float32)}
    biases = {1: rng.normal(size=d).astype(np.float32)}
    path = tmp_path / "lens.gguf"
    jlens.write_lens_gguf(
        path,
        jacobians,
        d_model=d,
        biases=biases,
        n_prompts=42,
        target_layer=4,
        base_model="tiny-test",
        h_rms={1: 5.5, 3: 7.25},
    )
    lens = jlens.read_lens_gguf(path)
    assert lens["d_model"] == d
    assert lens["source_layers"] == [1, 3]
    assert lens["n_prompts"] == 42
    assert lens["target_layer"] == 4
    assert lens["fit_method"] == "regression"
    assert lens["base_model"] == "tiny-test"
    assert lens["h_rms"] == {1: 5.5, 3: 7.25}
    # J matrices survive the f16 storage; the bias stays f32-exact
    assert np.allclose(lens["jacobians"][1], jacobians[1], atol=2e-3)
    assert np.allclose(lens["jacobians"][3], jacobians[3], atol=2e-3)
    assert np.allclose(lens["biases"][1], biases[1])
    assert 3 not in lens["biases"]


def test_identity_lens(tmp_path) -> None:
    pytest.importorskip("gguf")
    path = jlens.write_identity_lens(tmp_path / "identity.gguf", 4, [0, 2])
    lens = jlens.read_lens_gguf(path)
    assert lens["fit_method"] == "identity"
    assert np.allclose(lens["jacobians"][2], np.eye(4))


def test_lens_gguf_rejects_bad_shapes_and_arch(tmp_path) -> None:
    pytest.importorskip("gguf")
    with pytest.raises(ValueError):
        jlens.write_lens_gguf(tmp_path / "bad.gguf", {0: np.zeros((2, 3))}, d_model=2)
    not_a_lens = tmp_path / "not_a_lens.gguf"
    import gguf

    writer = gguf.GGUFWriter(str(not_a_lens), arch="llama")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with pytest.raises(ValueError):
        jlens.read_lens_gguf(not_a_lens)


def test_fit_lens_driver_recovers_map_via_stubbed_session(tmp_path) -> None:
    pytest.importorskip("gguf")
    rng = np.random.default_rng(5)
    d, n = 6, 5000
    layers = [1, 3]
    A_true = {l: rng.normal(size=(d, d)) for l in layers}
    b_true = {l: rng.normal(size=d) for l in layers}
    X = {l: rng.normal(size=(n, d)) + 0.25 for l in layers}
    stats = {}
    sy = None
    for l in layers:
        Y = X[l] @ A_true[l].T + b_true[l]
        stats[l] = _accumulate_stats(X[l], Y)
        sy = stats[l]["sy"]  # target stream differs per layer in this stub; keep last

    calls = {"aborts": 0}

    def begin_fn(base_url, **kwargs):
        assert kwargs["layers"] == layers
        return {"session_id": "s1", "estimated_bytes": 1234}

    def accumulate_fn(base_url, session_id, prompt, model_alias=None):
        assert session_id == "s1"
        return {"n_positions_used": 10, "n_samples_total": n}

    def finalize_fn(base_url, session_id, model_alias=None):
        return {
            "layers": layers,
            "d": d,
            "n_samples": n,
            "n_prompts": 2,
            "target_layer": 9,
            "sx": {str(l): stats[l]["sx"].tolist() for l in layers},
            "sy": sy.tolist(),
            "h_rms": {str(l): 4.0 + l for l in layers},
        }

    def matrix_fn(base_url, session_id, layer, kind, model_alias=None):
        return stats[layer]["gram" if kind == "gram" else "cross"].astype(np.float32)

    def abort_fn(base_url, session_id=None, model_alias=None):
        calls["aborts"] += 1
        return {}

    result = jlens.fit_lens(
        "http://local",
        ["prompt one", "prompt two"],
        layers,
        out_path=tmp_path / "fit.gguf",
        base_model="tiny",
        corpus_label="stub",
        begin_fn=begin_fn,
        accumulate_fn=accumulate_fn,
        finalize_fn=finalize_fn,
        matrix_fn=matrix_fn,
        abort_fn=abort_fn,
    )
    assert calls["aborts"] == 1
    lens = jlens.read_lens_gguf(result["path"])
    assert lens["target_layer"] == 9
    assert lens["h_rms"][3] == 7.0
    # layer 3's target used its own Y; only check the layer whose sy matches
    assert np.allclose(lens["jacobians"][3], A_true[3], atol=2e-2)
    manifest = json.loads((tmp_path / "fit.json").read_text(encoding="utf-8"))
    assert manifest["corpus"] == "stub" and manifest["n_samples"] == n


def test_fit_lens_aborts_session_on_failure(tmp_path) -> None:
    calls = {"aborts": 0}

    def abort_fn(base_url, session_id=None, model_alias=None):
        calls["aborts"] += 1
        return {}

    def accumulate_fn(base_url, session_id, prompt, model_alias=None):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        jlens.fit_lens(
            "http://local",
            ["p"],
            [1],
            out_path=tmp_path / "x.gguf",
            begin_fn=lambda base_url, **k: {"session_id": "s2"},
            accumulate_fn=accumulate_fn,
            finalize_fn=lambda *a, **k: {},
            matrix_fn=lambda *a, **k: None,
            abort_fn=abort_fn,
        )
    assert calls["aborts"] == 1


def test_steer_targets_norm_coverage_and_scaling() -> None:
    vector = [4.0, 0.1, -3.0, 0.05, 0.02, 0.01]
    targets = jlens.steer_targets_from_direction(2, vector, strength=1.0, resid_norm=100.0)
    kept_dims = {t["node"] for t in targets}
    assert {0, 2} <= kept_dims and len(targets) < len(vector)
    kept_sq = sum(vector[d] ** 2 for d in kept_dims)
    assert kept_sq / sum(v * v for v in vector) >= jlens.NORM_COVERAGE_TARGET ** 2
    # applied norm over kept dims ~= coverage * RESID_APPLY_FRACTION * resid_norm
    applied = sum(t["delta"] ** 2 for t in targets) ** 0.5
    expected = jlens.RESID_APPLY_FRACTION * 100.0
    assert 0.9 * expected <= applied <= expected + 1e-9
    assert all(t["node_id"] == f"L2-N{t['node']}" for t in targets)

    suppressed = jlens.steer_targets_from_direction(2, vector, resid_norm=100.0, sign=-1.0)
    assert suppressed[0]["delta"] == -targets[0]["delta"]

    with pytest.raises(ValueError):
        jlens.steer_targets_from_direction(2, [0.0, 0.0])


def test_project_out_entries_unit_and_sorted() -> None:
    entries = jlens.project_out_entries([5, 3, 5], [3.0, 4.0])
    assert [e["layer"] for e in entries] == [3, 5]
    assert all(abs(sum(v * v for v in e["vector"]) - 1.0) < 1e-6 for e in entries)
    with pytest.raises(ValueError):
        jlens.project_out_entries([1], [0.0, 0.0])


def test_merge_interventions_payloads_and_guards() -> None:
    steer = {"kind": "steer", "layer": 2, "vector": [1.0, 2.0], "strength": 1.0, "resid_norm": 50.0}
    ablate = {"kind": "ablate", "layer": 4, "vector": [0.0, 1.0]}

    assert jlens.merge_interventions([], PROJECT_OUT_CAPS) is None

    payload = jlens.merge_interventions([steer], {})
    assert payload["enabled"] is True and payload["targets"] and "project_out" not in payload

    with pytest.raises(RuntimeError, match="project-out"):
        jlens.merge_interventions([ablate], {})

    payload = jlens.merge_interventions([steer, ablate], PROJECT_OUT_CAPS)
    assert payload["project_out"][0]["layer"] == 4
    assert payload["token_scope"] == "all"

    with pytest.raises(ValueError):
        jlens.merge_interventions([{"kind": "warp", "layer": 1, "vector": [1.0]}], PROJECT_OUT_CAPS)
    with pytest.raises(ValueError):
        jlens.merge_interventions([{"kind": "steer", "layer": 1}], PROJECT_OUT_CAPS)


def test_heatmap_frame_shapes_and_holes() -> None:
    def row(layer, pos, tokens, piece=None):
        item = {"layer": layer, "token_index": pos, "lens": {"top_tokens": tokens}}
        if piece:
            item["piece"] = piece
        return item

    payload = {
        "layer_inputs": [
            row(0, 0, [{"id": 7, "piece": "cat", "prob": 0.5}, {"id": 8, "piece": "dog", "prob": 0.25}], piece="The"),
            row(2, 0, [{"id": 9, "piece": "sky", "prob": 0.9}]),
            row(2, 1, [{"id": 10, "piece": "sea", "prob": 0.4}], piece="cap"),
            {"layer": 1, "token_index": 0, "norm": 3.0},  # no lens block -> ignored
        ]
    }
    frame = jlens.heatmap_frame(payload)
    assert frame["layers"] == [0, 2]
    assert frame["positions"] == [0, 1]
    assert frame["pieces"] == ["The", "cap"]
    assert frame["z"][0] == [0.5, None]
    assert frame["top1"][1] == ["sky", "sea"]
    assert "dog" in frame["hover"][0][0]
    assert jlens.heatmap_frame({})["layers"] == []


def test_model_lens_fingerprint_and_store(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(jlens, "LENS_DIR", tmp_path / "lenses")
    fp = jlens.model_lens_fingerprint("/models/My Model v2.Q4_0.gguf", 5376)
    assert fp == "My_Model_v2.Q4_0-d5376"
    assert jlens.list_lenses(fp) == []
    lens_dir = jlens.lens_dir_for(fp)
    lens_dir.mkdir(parents=True)
    (lens_dir / "a.gguf").write_bytes(b"x")
    jlens.save_lens_manifest(lens_dir / "a.gguf", {"corpus": "sample"})
    entries = jlens.list_lenses(fp)
    assert entries[0]["name"] == "a"
    assert entries[0]["manifest"]["corpus"] == "sample"


def test_capability_probes() -> None:
    assert jacobian_lens_supported(LENS_CAPS)
    assert not jacobian_lens_supported({})
    assert not jacobian_lens_supported(None)
    assert not jacobian_lens_supported({"capabilities": {"jacobian_lens": {"supported": False}}})
    assert steering_project_out_supported(PROJECT_OUT_CAPS)
    assert not steering_project_out_supported(LENS_CAPS)


def test_intervention_strength_widgets_use_stable_ids() -> None:
    main_source = Path("main.py").read_text(encoding="utf-8")
    assert 'key=f"jlens_intervention_strength_{intervention_id}"' in main_source
    assert 'key=f"jlens_intervention_strength_{index}"' not in main_source


def test_plain_chat_skips_lens_status_on_unsupported_servers() -> None:
    main_source = Path("main.py").read_text(encoding="utf-8")
    assert "if st.session_state.jlens_auto_trace and jacobian_lens_supported(info):" in main_source


def test_live_model_invalidation_does_not_replay_cached_server_info() -> None:
    main_source = Path("main.py").read_text(encoding="utf-8")
    assert "invalidate_live_model_dependent_state(st.session_state, local_glass_info)" not in main_source


def test_ablation_ui_does_not_offer_ignored_strength_control() -> None:
    main_source = Path("main.py").read_text(encoding="utf-8")
    assert 'if item["kind"] == "ablate":' in main_source
    assert 'cols[1].caption("Full projection")' in main_source


def test_load_corpus_file(tmp_path) -> None:
    long_block = "x" * 500
    (tmp_path / "corpus.txt").write_text(f"{long_block}\n\nshort\n\n{long_block}", encoding="utf-8")
    prompts = jlens.load_corpus_file(tmp_path / "corpus.txt", n_prompts=10, min_chars=400)
    assert len(prompts) == 2
    prompts = jlens.load_corpus_file(tmp_path / "corpus.txt", n_prompts=1, min_chars=400)
    assert len(prompts) == 1


def test_default_fit_layers() -> None:
    assert jlens.default_fit_layers(10, 3) == [0, 3, 6, 9]
    assert jlens.default_fit_layers(4, 1) == [0, 1, 2, 3]
