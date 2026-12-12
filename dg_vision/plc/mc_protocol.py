"""Mitsubishi SLMP/MC Protocol 3E binary TCP client.

Safe by default: write operations are disabled unless allow_writes=True is
explicitly supplied by the caller. This client supports D word devices only.
"""
from __future__ import annotations

import logging
import socket
from dataclasses import dataclass

log = logging.getLogger(__name__)


class PlcProtocolError(RuntimeError):
    pass


@dataclass
class PlcConnectionSettings:
    host: str
    port: int = 5000
    timeout: float = 2.0
    network: int = 0
    pc: int = 0xFF
    io_number: int = 0x03FF
    station: int = 0
    monitor_timer: int = 0x0010


class MitsubishiMcClient:
    DEVICE_CODES = {"D": 0xA8}

    def __init__(self, settings: PlcConnectionSettings, allow_writes: bool = False,
                 socket_factory=socket.create_connection):
        self.settings = settings
        self.allow_writes = bool(allow_writes)
        self.socket_factory = socket_factory

    @staticmethod
    def _validate_range(start: int, count: int):
        if not isinstance(start, int) or start < 0 or start > 0xFFFFFF:
            raise ValueError("Device address must be between 0 and 0xFFFFFF")
        if not isinstance(count, int) or count < 1 or count > 960:
            raise ValueError("Word count must be between 1 and 960")

    def _device(self, device: str, start: int, count: int) -> bytes:
        code = self.DEVICE_CODES.get(device.upper())
        if code is None:
            raise ValueError("Only D word devices are supported in this release")
        self._validate_range(start, count)
        return start.to_bytes(3, "little") + bytes([code]) + count.to_bytes(2, "little")

    def _request(self, command: int, payload: bytes) -> bytes:
        s = self.settings
        body = (
            int(s.monitor_timer).to_bytes(2, "little")
            + int(command).to_bytes(2, "little")
            + (0).to_bytes(2, "little")
            + payload
        )
        frame = (
            b"\x50\x00"
            + bytes([s.network & 0xFF, s.pc & 0xFF])
            + int(s.io_number).to_bytes(2, "little")
            + bytes([s.station & 0xFF])
            + len(body).to_bytes(2, "little")
            + body
        )
        with self.socket_factory((s.host, s.port), timeout=s.timeout) as sock:
            sock.sendall(frame)
            header = self._recv_exact(sock, 9)
            if header[:2] != b"\xD0\x00":
                raise PlcProtocolError(f"Unexpected MC response subheader: {header[:2].hex()}")
            length = int.from_bytes(header[7:9], "little")
            if length < 2 or length > 4096:
                raise PlcProtocolError(f"Invalid MC response length: {length}")
            body = self._recv_exact(sock, length)
        end_code = int.from_bytes(body[:2], "little")
        if end_code != 0:
            raise PlcProtocolError(f"PLC returned end code 0x{end_code:04X}")
        return body[2:]

    @staticmethod
    def _recv_exact(sock, count: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < count:
            part = sock.recv(count - len(chunks))
            if not part:
                raise PlcProtocolError("PLC closed the connection before the response was complete")
            chunks.extend(part)
        return bytes(chunks)

    def read_words(self, start: int, count: int = 1, device: str = "D") -> list[int]:
        payload = self._device(device, start, count)
        response = self._request(0x0401, payload)
        if len(response) != count * 2:
            raise PlcProtocolError(
                f"Expected {count * 2} data bytes, received {len(response)}"
            )
        return [
            int.from_bytes(response[index:index + 2], "little")
            for index in range(0, len(response), 2)
        ]

    def write_words(self, start: int, values: list[int], device: str = "D") -> None:
        if not self.allow_writes:
            raise PermissionError("PLC writes are disabled. Explicitly enable writes after commissioning.")
        if not values:
            raise ValueError("At least one word value is required")
        payload = self._device(device, start, len(values))
        words = bytearray()
        for value in values:
            if not isinstance(value, int) or value < 0 or value > 0xFFFF:
                raise ValueError("PLC word values must be integers from 0 to 65535")
            words.extend(value.to_bytes(2, "little"))
        self._request(0x1401, payload + bytes(words))
        log.warning("PLC write completed: device=%s start=%d count=%d", device, start, len(values))
