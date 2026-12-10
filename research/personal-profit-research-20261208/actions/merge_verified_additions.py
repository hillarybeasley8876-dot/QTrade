"""Combine staged action terms using the project native evidence validator."""

import argparse
from pathlib import Path

from scripts.build_personal_p3_actions import build, pin, read, write


def pinned_file(path):
    return {"path": str(path), "sha256": pin(path)["sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_descriptor", type=Path)
    parser.add_argument("calendar", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("additions", type=Path, nargs="+")
    args = parser.parse_args()
    output = args.output.resolve()
    additions = []
    for directory in (path.resolve() for path in args.additions):
        additions.append({
            "publication": {"root": str(directory), "sha256": pin(directory / "publication-evidence.json")["sha256"]},
            "terms": pinned_file(directory / "terms.json"),
            "source_terms": pinned_file(directory / "source-terms.json"),
        })
    request = {
        "schema_version": "qtrade.personal-p3-action-bundle-build.v1",
        "old_actions": read(args.parent_descriptor),
        "calendar": pinned_file(args.calendar.resolve()),
        "additions": additions,
    }
    write(output.with_name(output.name + "-request.json"), request)
    receipt = build(request, output)
    descriptor = output.with_name(output.name + "-descriptor.json")
    write(descriptor, {"root": str(output), "sha256": receipt["action_sha256"]})
    write(output.with_name(output.name + "-receipt.json"), receipt)
    print(descriptor)


if __name__ == "__main__":
    main()
