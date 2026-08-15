from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

from backend.model_gateway import ModelGateway


class _Response:
    status = 200

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class ModelGatewayTests(unittest.TestCase):
    def test_length_finish_reason_is_reported_as_truncation(self) -> None:
        response = _Response({
            "choices": [{"finish_reason": "length", "message": {"content": '{"partial":'}}]
        })
        with patch.object(ModelGateway, "enabled", True), patch(
            "backend.model_gateway.urllib.request.urlopen", return_value=response
        ):
            result = ModelGateway().generate_json("system", {"stage": "designer_narrative"})
        self.assertIsNone(result.data)
        self.assertIn("truncated at token limit", result.error)
        self.assertEqual(result.raw_text, '{"partial":')


if __name__ == "__main__":
    unittest.main()
