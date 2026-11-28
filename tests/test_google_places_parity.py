"""
Parity tests: the Google Places tool must expose exactly what upstream does.

The places provider restructure moved the shared find_places identity
into a base class, and a later round showed how a shared-layer wording
change silently steers the Google tool too. These tests pin the surface
the Google tool exposes (name, descriptions, annotations, and the query
parameter schema) to upstream's original values, so any future change
to shared places code that alters the Google tool fails here first.

Pinned values are verbatim from upstream master
cc5dd2b621c03fe99c599e5d70e1d67d1fb308a0,
custom_components/llm_intents/google_places.py. If upstream changes
them deliberately, update the pins when the branch is rebased.
"""

from typing import Any
from unittest.mock import Mock

import voluptuous as vol

from custom_components.llm_intents.google_places import FindPlacesTool
from custom_components.llm_intents.openstreetmap_places import (
    OpenStreetMapPlacesTool,
)

UPSTREAM_NAME = "find_places"

UPSTREAM_DESCRIPTION = (
    "Use this tool to search Google Places when the user requests or infers they are after any of the following information for a business or location:\n"
    "- Address\n"
    "- Contact telephone number\n"
    "- Regular Open & Close times\n"
    "- Average user rating"
)

UPSTREAM_PROMPT_DESCRIPTION = (
    "Use the `find_places` tool to search for information about a business or public location:\n"
    "- This includes address, phone number, and opening hours."
)

UPSTREAM_RESPONSE_DIRECTIVE = (
    "Use the search results to answer the users query.\n"
    "Focus on answering the users request directly, rather than repeating the entirety of the results to them."
)

UPSTREAM_QUERY_DESCRIPTION = "The place or location to search for. Results are limited to places near the home, so searching a business type alone returns the nearby locations."


def _query_schema(tool: Any) -> dict:
    """Normalize a tool's parameters schema for comparison."""
    normalized = {}
    for marker, value_type in tool.parameters.schema.items():
        assert isinstance(marker, vol.Required)
        normalized[marker.schema] = {
            "description": marker.description,
            "type": value_type,
        }
    return normalized


def test_google_tool_matches_upstream_surface() -> None:
    """The Google tool exposes upstream's name, texts, and schema."""
    tool = FindPlacesTool({}, Mock())

    assert tool.name == UPSTREAM_NAME
    assert tool.description == UPSTREAM_DESCRIPTION
    assert tool.prompt_description == UPSTREAM_PROMPT_DESCRIPTION
    assert tool.response_directive == UPSTREAM_RESPONSE_DIRECTIVE
    assert _query_schema(tool) == {
        "query": {"description": UPSTREAM_QUERY_DESCRIPTION, "type": str}
    }


def test_google_tool_matches_upstream_annotations() -> None:
    """The Google tool exposes upstream's tool annotations."""
    tool = FindPlacesTool({}, Mock())

    assert tool.annotations.read_only is True
    assert tool.annotations.destructive is False
    assert tool.annotations.idempotent is True
    assert tool.annotations.open_world is True


def test_osm_guidance_lives_in_osm_tool_only() -> None:
    """The OSM query wording differs from Google's, in the OSM tool only."""
    google_schema = _query_schema(FindPlacesTool({}, Mock()))
    osm_schema = _query_schema(OpenStreetMapPlacesTool({}, Mock()))

    assert osm_schema != google_schema
    # The OSM wording keeps a named place in the query, so a search for
    # somewhere else still works with this provider.
    assert "different place" in osm_schema["query"]["description"]
