from __future__ import annotations

from typing import Dict, Callable


class StreamRouter:
    """
    Route streaming events based on type and content.
    """

    def __init__(self):
        self.routes: dict[str, Callable[[Dict], None]] = {}

    def register(
        self,
        event_type: str,
        handler: Callable[[Dict], None],
    ) -> None:
        self.routes[event_type] = handler

    def route(self, event: Dict) -> None:
        event_type = event.get("event_type")

        if event_type not in self.routes:
            raise ValueError(f"No route for event_type={event_type}")

        self.routes[event_type](event)
