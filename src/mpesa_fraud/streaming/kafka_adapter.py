"""Broker abstraction allowing seamless swap between in-memory queue and Apache Kafka."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterator
from typing import Any, Protocol

from mpesa_fraud.utils.logging import get_logger

logger = get_logger(__name__)


class TransactionEventBroker(Protocol):
    """Protocol for publishing and consuming payment transaction events."""

    def publish(self, topic: str, event: dict[str, Any]) -> None: ...

    def consume(self, topic: str, max_messages: int | None = None) -> Iterator[dict[str, Any]]: ...


class InMemoryEventBroker:
    """Zero-dependency in-memory broker for local stream simulation and tests."""

    def __init__(self) -> None:
        self._topics: dict[str, deque[dict[str, Any]]] = {}

    def publish(self, topic: str, event: dict[str, Any]) -> None:
        if topic not in self._topics:
            self._topics[topic] = deque()
        self._topics[topic].append(event)

    def consume(self, topic: str, max_messages: int | None = None) -> Iterator[dict[str, Any]]:
        q = self._topics.get(topic, deque())
        count = 0
        while q and (max_messages is None or count < max_messages):
            yield q.popleft()
            count += 1


class KafkaEventBroker:
    """Kafka-compatible broker adapter for connecting to a live payment event stream."""

    def __init__(self, bootstrap_servers: str = "localhost:9092", group_id: str = "mpesa-fraud-scorer") -> None:
        self.bootstrap_servers = bootstrap_servers
        self.group_id = group_id
        self._producer: Any | None = None

    def _ensure_producer(self) -> Any:
        if self._producer is not None:
            return self._producer
        try:
            from kafka import KafkaProducer
        except ImportError as exc:
            raise RuntimeError(
                "Kafka client library ('kafka-python') is not installed. "
                "Add it with `uv add kafka-python` to enable live Kafka streaming."
            ) from exc
        self._producer = KafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
        )
        return self._producer

    def publish(self, topic: str, event: dict[str, Any]) -> None:
        producer = self._ensure_producer()
        producer.send(topic, value=event)
        producer.flush()

    def consume(self, topic: str, max_messages: int | None = None) -> Iterator[dict[str, Any]]:
        try:
            from kafka import KafkaConsumer
        except ImportError as exc:
            raise RuntimeError(
                "Kafka client library ('kafka-python') is not installed."
            ) from exc
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=self.bootstrap_servers,
            group_id=self.group_id,
            auto_offset_reset="latest",
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
        )
        count = 0
        try:
            for msg in consumer:
                yield msg.value
                count += 1
                if max_messages is not None and count >= max_messages:
                    break
        finally:
            consumer.close()
