from __future__ import annotations
from typing import Dict, List, Optional


# Default world layout: Area -> Subarea -> {object: state}
DEFAULT_WORLD: Dict[str, Dict[str, Dict[str, str]]] = {
    "the_lin_house": {
        "kitchen": {
            "stove": "off",
            "fridge": "stocked",
            "counter": "clean",
        },
        "bedroom": {
            "bed": "empty",
            "desk": "clear",
        },
        "living_room": {
            "sofa": "empty",
            "tv": "off",
        },
        "front_door": {
            "door": "closed",
        },
        "bathroom": {
            "shower": "off",
            "sink": "clean",
        },
        "dining_room": {
            "table": "empty",
            "chairs": "empty",
        },
    },
    "willow_pharmacy": {
        "shop_floor": {
            "counter": "unmanned",
            "shelves": "stocked",
            "register": "closed",
        },
        "back_office": {
            "desk": "clear",
            "filing_cabinet": "closed",
        },
        "front_door": {
            "door": "closed",
        },
    },
    "usp_college": {
        "classroom": {
            "whiteboard": "clean",
            "chairs": "empty",
        },
        "office": {
            "desk": "clear",
            "computer": "off",
        },
        "staff_room": {
            "kettle": "off",
            "chairs": "empty",
        },
        "front_door": {
            "door": "closed",
        },
    },
    "town_park": {
        "main_area": {
            "bench": "empty",
            "fountain": "running",
            "notice_board": "posted",
        },
    },
    "tom_house": {
        "bedroom": {
            "bed": "empty",
            "wardrobe": "closed",
        },
        "kitchen": {
            "stove": "off",
            "fridge": "stocked",
        },
        "living_room": {
            "sofa": "empty",
            "tv": "off",
        },
        "front_door": {
            "door": "closed",
        },
    },
    "alex_house": {
        "bedroom": {
            "bed": "empty",
            "desk": "clear",
        },
        "kitchen": {
            "stove": "off",
            "fridge": "stocked",
        },
        "living_room": {
            "sofa": "empty",
            "tv": "off",
        },
        "front_door": {
            "door": "closed",
        },
    },
    "isabella_house": {
        "bedroom": {
            "bed": "empty",
            "desk": "clear",
        },
        "kitchen": {
            "stove": "off",
            "fridge": "stocked",
        },
        "living_room": {
            "sofa": "empty",
            "tv": "off",
        },
        "front_door": {
            "door": "closed",
        },
    },
    "carlos_house": {
        "bedroom": {
            "bed": "empty",
            "desk": "clear",
        },
        "kitchen": {
            "stove": "off",
            "fridge": "stocked",
        },
        "living_room": {
            "sofa": "empty",
            "tv": "off",
        },
        "front_door": {
            "door": "closed",
        },
    },
    "priya_house": {
        "bedroom": {
            "bed": "empty",
            "desk": "clear",
        },
        "kitchen": {
            "stove": "off",
            "fridge": "stocked",
        },
        "living_room": {
            "sofa": "empty",
            "tv": "off",
        },
        "front_door": {
            "door": "closed",
        },
    },
    "david_house": {
        "bedroom": {
            "bed": "empty",
            "desk": "clear",
        },
        "kitchen": {
            "stove": "off",
            "fridge": "stocked",
        },
        "living_room": {
            "sofa": "empty",
            "tv": "off",
        },
        "front_door": {
            "door": "closed",
        },
    },
    "jordan_house": {
        "bedroom": {
            "bed": "empty",
            "desk": "clear",
        },
        "kitchen": {
            "stove": "off",
            "fridge": "stocked",
        },
        "living_room": {
            "sofa": "empty",
            "tv": "off",
        },
        "front_door": {
            "door": "closed",
        },
    },
    "sam_house": {
        "bedroom": {
            "bed": "empty",
            "desk": "clear",
        },
        "kitchen": {
            "stove": "off",
            "fridge": "stocked",
        },
        "living_room": {
            "sofa": "empty",
            "tv": "off",
        },
        "front_door": {
            "door": "closed",
        },
    },
}


class WorldMap:
    """
    Represents the simulation world as a three-level tree:
    Area -> Subarea -> {object: state}

    Agents register their presence here so co-location queries work.
    """

    def __init__(self, layout: Optional[Dict] = None) -> None:
        # Deep-copy the layout so mutations don't affect the default
        import copy
        self._map: Dict[str, Dict[str, Dict[str, str]]] = copy.deepcopy(
            layout if layout is not None else DEFAULT_WORLD
        )
        # agent_name -> (area, subarea)
        self._agent_locations: Dict[str, tuple] = {}

    # ------------------------------------------------------------------
    # World structure queries
    # ------------------------------------------------------------------

    def get_areas(self) -> List[str]:
        return list(self._map.keys())

    def get_subareas(self, area: str) -> List[str]:
        return list(self._map.get(area, {}).keys())

    def get_location_objects(self, area: str, subarea: str) -> Dict[str, str]:
        """Returns {object_name: state} for the given area/subarea."""
        return dict(self._map.get(area, {}).get(subarea, {}))

    def location_exists(self, area: str, subarea: str) -> bool:
        return area in self._map and subarea in self._map[area]

    # ------------------------------------------------------------------
    # World state mutation
    # ------------------------------------------------------------------

    def set_object_state(self, area: str, subarea: str, obj: str, state: str) -> bool:
        """
        Mutate the state of an object in the world.
        Returns True on success, False if the path doesn't exist.
        """
        if not self.location_exists(area, subarea):
            return False
        self._map[area][subarea][obj] = state
        return True

    def add_object(self, area: str, subarea: str, obj: str, state: str) -> bool:
        """Add a new object to an existing subarea. Returns False if subarea missing."""
        if not self.location_exists(area, subarea):
            return False
        self._map[area][subarea][obj] = state
        return True

    # ------------------------------------------------------------------
    # Agent location registry
    # ------------------------------------------------------------------

    def register_agent(self, agent_name: str, area: str, subarea: str) -> None:
        """Called by agents when they move or are initialised."""
        self._agent_locations[agent_name] = (area, subarea)

    def get_agents_at(self, area: str, subarea: str) -> List[str]:
        """Returns names of all agents currently in the given area/subarea."""
        return [
            name
            for name, (a, s) in self._agent_locations.items()
            if a == area and s == subarea
        ]

    def get_agent_location(self, agent_name: str) -> Optional[tuple]:
        """Returns (area, subarea) for the named agent, or None."""
        return self._agent_locations.get(agent_name)

    def get_all_locations_str(self) -> str:
        """
        Returns a readable list of all valid area/subarea keys.
        Used by the planner prompt so the LLM knows what locations to reference.
        """
        lines = []
        for area, subareas in self._map.items():
            for subarea in subareas:
                lines.append(f"  area: {area!r}  subarea: {subarea!r}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Debug
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        lines = ["WorldMap:"]
        for area, subareas in self._map.items():
            lines.append(f"  {area}")
            for subarea, objects in subareas.items():
                lines.append(f"    {subarea}: {objects}")
        return "\n".join(lines)
