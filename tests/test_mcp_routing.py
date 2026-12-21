"""Tests for memory-backed dynamic MCP routing rules and voice/chat management commands."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

from hal9000_inside.cognition.mcp_routing import (
    DEFAULT_COGNITION_TERMS,
    MCP_ROUTING_CATEGORY,
    ensure_default_routing_memories,
    handle_mcp_routing_command,
    load_mcp_routing_rules,
    match_mcp_routing_servers,
)
from hal9000_inside.ipc.protocol import MessageType
from hal9000_inside.ipc_handlers import process_silent_chat_turn


class InMemoryStore:
    """Minimal MemoryStore double supporting inspect_all, remember, correct, forget."""

    def __init__(self):
        self._items = []
        self._next = 1

    def inspect_all(self):
        return list(self._items)

    def remember(self, text, category="fact", **kwargs):
        mid = f"mem_{self._next}"
        self._next += 1
        self._items.append({"id": mid, "text": text, "category": category, **kwargs})
        return mid

    def correct(self, mem_id, new_text):
        for item in self._items:
            if item["id"] == mem_id:
                item["text"] = new_text
                return True
        return False

    def forget(self, mem_id):
        self._items = [i for i in self._items if i["id"] != mem_id]


def test_default_cognition_routing_seeded_into_memory():
    mem = InMemoryStore()
    assert ensure_default_routing_memories(mem) is True
    # Idempotent on second call
    assert ensure_default_routing_memories(mem) is False

    rules = load_mcp_routing_rules(mem)
    assert "cognition" in rules
    for term in ("canonical", "openstack", "sunbeam", "juju"):
        assert term in rules["cognition"]
    assert len(rules["cognition"]) == len(DEFAULT_COGNITION_TERMS)
    assert mem.inspect_all()[0]["category"] == MCP_ROUTING_CATEGORY


def test_add_remove_move_set_and_list_mcp_routing_commands():
    mem = InMemoryStore()
    avail = ["cognition", "snapstats", "pragma"]

    # Add terms to cognition
    reply = handle_mcp_routing_command("Add ceph and keystone to cognition routing", mem, available_servers=avail)
    assert reply and "ceph" in reply and "keystone" in reply
    assert "cognition" in match_mcp_routing_servers("What are the latest ceph issues?", memory_store=mem)
    assert "cognition" in match_mcp_routing_servers("Check keystone token rotation?", memory_store=mem)

    # Route terms to another MCP server
    reply = handle_mcp_routing_command("Route snap downloads and snap installs to snapstats MCP", mem, available_servers=avail)
    assert reply and "snapstats" in reply
    assert "snapstats" in match_mcp_routing_servers("Show me snap downloads this week", memory_store=mem)

    # Move term from cognition to pragma
    reply = handle_mcp_routing_command("Move openstack from cognition to pragma", mem, available_servers=avail)
    assert reply and "pragma" in reply
    rules = load_mcp_routing_rules(mem)
    assert "openstack" not in rules["cognition"]
    assert "openstack" in rules["pragma"]

    # Remove term from cognition
    reply = handle_mcp_routing_command("Remove ceph from cognition routing", mem, available_servers=avail)
    assert reply and "Removed ceph" in reply
    assert "ceph" not in load_mcp_routing_rules(mem)["cognition"]

    # List routing rules
    reply = handle_mcp_routing_command("Show MCP routing rules", mem, available_servers=avail)
    assert reply and "cognition" in reply and "snapstats" in reply and "pragma" in reply


def test_silent_chat_executes_mcp_routing_command_directly():
    mem = InMemoryStore()
    events = []

    class FakeIpc:
        def broadcast_event(self, event_type, payload, **_kwargs):
            events.append((event_type, payload))

    assistant = SimpleNamespace(
        _turn_sequence=0,
        _active_chat_cancel_scope=None,
        is_sleeping=False,
        current_episode_id="ep1",
        retrieval_deadline_ms=200,
        system_prompt="",
        indicator_resolver=MagicMock(),
        _emit_indicator_status=MagicMock(),
        memory=mem,
        mcp=SimpleNamespace(_sessions={"cognition": object(), "snapstats": object()}),
        context_manager=SimpleNamespace(remote_context="", local_context=""),
        persona_store=MagicMock(format_for_prompt=MagicMock(return_value="")),
        router=MagicMock(),
        ipc_server=FakeIpc(),
    )
    mem.start_episode = MagicMock(return_value="ep1")
    mem.record_turn = MagicMock()

    asyncio.run(process_silent_chat_turn(assistant, "Add cinder to cognition routing", "msg_route"))

    done = [p for t, p in events if t == MessageType.EVT_CHAT_DONE]
    assert len(done) == 1
    assert "cinder" in done[0]["text"].lower()
    assert "cinder" in load_mcp_routing_rules(mem)["cognition"]


def test_spoken_stt_routing_command_with_fillers_and_spaced_mcp():
    mem = InMemoryStore()
    avail = ["cognition", "snapstats", "pragma"]

    reply = handle_mcp_routing_command(
        "Okay, so I will ask you to put Kubernetes as uh cognition M C P server routing.",
        mem,
        available_servers=avail,
    )
    assert reply and "kubernetes" in reply.lower() and "cognition" in reply.lower()
    assert "kubernetes" in load_mcp_routing_rules(mem)["cognition"]
    assert "cognition" in match_mcp_routing_servers(
        "What is the latest issue for Kubernetes?",
        memory_store=mem,
    )
