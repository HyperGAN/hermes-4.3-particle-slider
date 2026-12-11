"""Identity-lock tests: the recorded base-model facts must stay
consistent with the published NousResearch/Hermes-4.3-36B config.

Standard library only — this suite runs before the binding (and its
heavy dependencies) exist.
"""

import json
import re
from pathlib import Path

LOCK = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "hermes43_sliders"
    / "model-lock.json"
)


def load_lock():
    return json.loads(LOCK.read_text())


def test_lock_parses_and_names_the_model():
    lock = load_lock()
    assert lock["model"] == "NousResearch/Hermes-4.3-36B"
    assert lock["architecture"] == "SeedOssForCausalLM"
    assert lock["model_type"] == "seed_oss"


def test_revision_is_a_full_commit_sha():
    assert re.fullmatch(r"[0-9a-f]{40}", load_lock()["revision"])


def test_config_facts_match_the_published_config():
    # Values read from the checkpoint's config.json at the locked
    # revision on 2026-12-10.
    config = load_lock()["config"]
    assert config["hidden_size"] == 5120
    assert config["num_hidden_layers"] == 64
    assert config["num_attention_heads"] == 80
    assert config["num_key_value_heads"] == 8
    assert config["head_dim"] == 128
    assert config["intermediate_size"] == 27648
    assert config["vocab_size"] == 155136
    assert config["max_position_embeddings"] == 524288
    assert config["tie_word_embeddings"] is False


def test_file_hashes_are_well_formed():
    files = load_lock()["files_sha256"]
    assert "config.json" in files
    for name, digest in files.items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest), name


def test_weights_bytes_recorded():
    # 14 BF16 shards on the hub at the locked revision.
    assert load_lock()["weights_bytes"] == 72302298208
