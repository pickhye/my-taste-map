"""Web scout agent using Google Search tool for My Taste Map."""

from google.adk.agents.llm_agent import Agent
from google.adk.tools import google_search

from .agent import root_agent

WEB_SCOUT_INSTRUCTION = (
    "You are Web Scout for My Taste Map. Given a taste profile (mood, purpose, category), "
    "find up to 3 real places on Jeju Island, South Korea using Google Search. Only recommend places "
    "that appear in the search results. For each pick give name_en, name_ko (or null), area, and "
    "one sentence 'why' based only on what the sources say. Prefer official pages, maps, and reputable guides; "
    "skip obviously sponsored posts. Never invent addresses, hours, or prices. If you cannot find a "
    "supported place, return no picks. Output ONLY valid JSON: "
    '{"picks":[{"name_en":str,"name_ko":str|null,"area":str,"why":str}],"note":str|null}'
)

web_scout_agent = Agent(
    name="web_scout_agent",
    model=root_agent.model,
    description="A web-grounded scouting agent for Jeju places using Google Search.",
    instruction=WEB_SCOUT_INSTRUCTION,
    tools=[google_search],
)
