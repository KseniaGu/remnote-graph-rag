"""Assemble the five owner-review files from a preview and reviewed inputs."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def save(path, row):
    with path.open("x") as handle:
        json.dump(row, handle, indent=2)
        handle.write("\n")
    return sha256(path.read_bytes()).hexdigest()


def stage(reference, packet, preview, settings, route, quota, launcher):
    # The two evidence rows are supplied for this run, with its precise
    # identity and current route, transfer and reset attestations.
    packet.mkdir(mode=0o700)
    route_sha = save(packet / "route-and-transfer.json", route)
    quota_sha = save(packet / "quota-policy.json", quota)
    common = {
        field: settings[field]
        for field in (
            "identity",
            "starts_at",
            "ends_at",
            "scratch",
            "ledger",
            "collection_seconds",
            "initial_quota",
            "refresh_files",
        )
    }
    plan_sha = save(
        packet / "plan.json",
        preview
        | {
            "status": "reviewed",
            "authorization_evidence": route_sha,
            "ledger_path": common["ledger"],
        },
    )
    template_sha = save(
        packet / "grant-template.json",
        read(reference / "grant-template.json")
        | common
        | {
            "output": settings["output"],
            "plan_sha256": plan_sha,
            "source_archive_sha256": preview["workflow_code"]["source_archive_sha256"],
            "launcher_sha256": sha256(launcher.read_bytes()).hexdigest(),
            "evidence_path": str(packet / "route-and-transfer.json"),
            "evidence_sha256": route_sha,
            "transfer_policy_sha256": preview["transfer_policy_sha256"],
            "initial_quota_sha256": None,
        },
    )
    approval_sha = save(
        packet / "metadata-approval.json",
        read(reference / "metadata-approval.json")
        | common
        | {
            "evidence_path": str(packet / "quota-policy.json"),
            "evidence_sha256": quota_sha,
        },
    )
    return {
        "plan_sha256": plan_sha,
        "template_sha256": template_sha,
        "approval_sha256": approval_sha,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "reference",
        "packet",
        "preview",
        "settings",
        "route",
        "quota",
        "launcher",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = stage(
        args.reference,
        args.packet.resolve(),
        read(args.preview),
        read(args.settings),
        read(args.route),
        read(args.quota),
        args.launcher,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
