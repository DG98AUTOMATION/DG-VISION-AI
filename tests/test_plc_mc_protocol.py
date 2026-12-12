import pytest

from dg_vision.plc.mc_protocol import (
    MitsubishiMcClient, PlcConnectionSettings, PlcProtocolError
)


class FakeSocket:
    def __init__(self, response):
        self.response = bytearray(response)
        self.sent = b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def sendall(self, data):
        self.sent = data

    def recv(self, count):
        result = self.response[:count]
        del self.response[:count]
        return bytes(result)


def make_response(data=b"\x34\x12", end_code=0):
    body = int(end_code).to_bytes(2, "little") + data
    header = b"\xD0\x00\x00\xFF\xFF\x03\x00" + len(body).to_bytes(2, "little")
    return header + body


def test_read_d_words_builds_mc_3e_request():
    fake = FakeSocket(make_response(b"\x34\x12\x78\x56"))
    client = MitsubishiMcClient(
        PlcConnectionSettings("127.0.0.1"),
        socket_factory=lambda *a, **k: fake,
    )
    assert client.read_words(100, 2) == [0x1234, 0x5678]
    assert fake.sent[:2] == b"\x50\x00"
    assert fake.sent[11:13] == b"\x01\x04"


def test_writes_disabled_by_default():
    client = MitsubishiMcClient(PlcConnectionSettings("127.0.0.1"))
    with pytest.raises(PermissionError):
        client.write_words(100, [1])


def test_write_words_encodes_little_endian_payload():
    fake = FakeSocket(make_response(b""))
    client = MitsubishiMcClient(
        PlcConnectionSettings("127.0.0.1"),
        allow_writes=True,
        socket_factory=lambda *a, **k: fake,
    )
    client.write_words(200, [0x1234, 0xABCD])
    assert fake.sent[21:] == b"\x34\x12\xCD\xAB"


def test_rejects_non_d_device_and_bad_values():
    client = MitsubishiMcClient(PlcConnectionSettings("127.0.0.1"), allow_writes=True)
    with pytest.raises(ValueError):
        client.read_words(0, device="M")
    with pytest.raises(ValueError):
        client.write_words(0, [-1])


def test_plc_end_code_is_reported():
    fake = FakeSocket(make_response(b"", end_code=0x00C0))
    client = MitsubishiMcClient(
        PlcConnectionSettings("127.0.0.1"),
        socket_factory=lambda *a, **k: fake,
    )
    with pytest.raises(PlcProtocolError, match="0x00C0"):
        client.read_words(0)
