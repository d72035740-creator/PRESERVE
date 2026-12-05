"""Run a contextual evaluation or export the wire schemas."""

import argparse
import json
from pathlib import Path

from .contracts import Report, Request
from .providers import CompatibleProvider
from .service import ContextualService


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, nargs="?")
    parser.add_argument("--schemas", action="store_true")
    parser.add_argument("--trace-dir", type=Path, default=Path("contextual-traces"))
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    if args.schemas:
        print(
            json.dumps(
                {"request": Request.model_json_schema(), "report": Report.model_json_schema()},
                indent=2,
            )
        )
        return
    if args.request is None:
        parser.error("a request file is required")
    with args.request.open("rb") as stream:
        data = stream.read(50_000_001)
    if len(data) > 50_000_000:
        parser.error("request exceeds 50 MB")
    request = Request.model_validate_json(data)
    service = ContextualService(args.trace_dir, provider=CompatibleProvider.from_env())
    print(service.evaluate(request, timeout_s=args.timeout).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
