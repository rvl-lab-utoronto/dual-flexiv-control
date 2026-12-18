"""Check the actual Claude user checkpoint and tool schema without a provider."""
import json

from dfc_agent.persistent import _checkpoint, _simulation_tools


def checkpoint(offer):
    return json.loads(_checkpoint(offer, False)[0]["text"])


def test_prompt_exposes_only_discovery_metadata_and_recommends_checking_saved_layouts():
    project = {"name": "table21", "revision": 3, "summary": "December table", "digest": "a" * 64}
    offer = {"question": "Next?", "choices": ["hold", "pick"], "tools": ["simulate", "list_simulations"],
             "context": {"simulations": [{**project, "files": {"simulator.py": "private"}}],
                         "simulation_default": "jenga", "simulations_truncated": True}}
    prompt = checkpoint(offer)
    assert prompt["simulations"] == [project]
    assert prompt["choices"] == offer["choices"] and not prompt["skills"]
    assert "before the next attempt" in prompt["simulation_guidance"]
    assert "historical layouts" in prompt["simulation_guidance"]
    assert "auto-detects" in prompt["simulation_guidance"] and "saved snapshot" in prompt["simulation_guidance"]
    assert "list_simulations" in prompt["simulation_discovery"]
    tool = next(t for t in _simulation_tools(offer) if t["name"] == "simulate")
    assert "auto-detects" in tool["description"] and "scene.json" in tool["description"]
    assert tool["input_schema"]["required"] == []
    assert "default" not in tool["input_schema"]["properties"]["simulation"]


def test_legacy_and_unavailable_catalogs_never_assume_or_require_a_saved_project():
    offer = {"question": "Next?", "choices": ["hold"], "tools": ["simulate"],
             "context": {"simulations": [{"name": "hidden"}]}}
    assert "simulations" not in checkpoint(offer)
    offer["tools"].append("list_simulations")
    offer["context"] = {"simulations_unavailable": True, "simulation_default": None}
    assert "list_simulations" in checkpoint(offer)["simulation_discovery"]
    assert "simulation_guidance" not in checkpoint(offer)
    tool = next(t for t in _simulation_tools(offer) if t["name"] == "simulate")
    assert "auto-detects" not in tool["description"]
    assert tool["input_schema"]["required"] == ["simulation"]
