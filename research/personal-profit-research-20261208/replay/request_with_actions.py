"""Preserve a frozen replay request, replacing only its verified action descriptor."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_request", type=Path)
    parser.add_argument("original_sha256")
    parser.add_argument("action_descriptor", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-cache-symbols", type=int)
    args = parser.parse_args()
    original_bytes = args.original_request.read_bytes()
    if sha256(original_bytes).hexdigest() != args.original_sha256:
        raise ValueError("Frozen request digest mismatch")
    action = json.loads(args.action_descriptor.read_bytes())
    root = Path(action["root"]).resolve()
    if sha256((root / "corporate-actions.json").read_bytes()).hexdigest() != action["sha256"]:
        raise ValueError("Action evidence digest mismatch")
    if args.output.resolve().is_relative_to(root):
        raise ValueError("Replay request must remain outside the evidence root")
    request = json.loads(original_bytes)
    request["corporate_actions"] = action
    if args.source_cache_symbols is not None:
        if args.source_cache_symbols < 1:
            raise ValueError("Source cache size must be positive")
        request["source_cache_max_symbols"] = args.source_cache_symbols
    payload = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
