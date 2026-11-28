"""The example payload the README sends with curl must be a valid request, so the documented command really works."""

import json
from pathlib import Path

from serving.schemas import TransactionRequest

EXAMPLE = Path(__file__).resolve().parent.parent / "docs" / "examples" / "payload.json"


def test_the_documented_example_payload_passes_the_request_schema():
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    request = TransactionRequest(**payload)
    assert request.transaction_id == "example-1"
