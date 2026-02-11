from __future__ import annotations

import json
from typing import Iterator, Dict
from kafka import KafkaConsumer


class EventConsumer:
    """
    Production-grade Kafka consumer.
    """

    def __init__(
        self,
        topic: str,
        bootstrap_servers: list[str],
        group_id: str,
    ):
        self.consumer = KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            group_id=group_id,
            enable_auto_commit=False,
            auto_offset_reset="earliest",
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        )

    def consume(self) -> Iterator[Dict]:
        """
        Yield events one-by-one with manual commit control.
        """
        for msg in self.consumer:
            yield msg.value
            self.consumer.commit()
