"""Finalize one approved application grant and start its quota supervisor."""

import argparse
import os
import signal
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from scripts import run_wp3d_baseline as app
from scripts import wp3d_quota_metadata as metadata


def durable_slots(path, day, daily_limit, provider_slots=None):
    if os.path.lexists(path):
        app.require(app.private(path), "durable ledger is not owner-only")
        state, _ = app.read_private(path)
        app.require(
            state["version"] == "request-guard-v1" and isinstance(state["days"], dict),
            "durable ledger schema differs",
        )
        row = state["days"].get(day, {})
    else:
        row = {}
    ceiling = row.get("ceiling", daily_limit)
    reservations = row.get("reservations", [])
    app.require(
        type(ceiling) is int
        and ceiling >= 0
        and isinstance(reservations, list)
        and isinstance(row.get("observations", {}), dict)
        and isinstance(row.get("refreshes", []), list)
        and all(isinstance(item, dict) for item in row.get("refreshes", []))
        and all(app.utc_time(item).date().isoformat() == day for item in reservations),
        "durable ledger day is malformed",
    )
    ceiling = min(ceiling, daily_limit)
    if provider_slots is not None:
        ceiling = min(ceiling, provider_slots)
    return ceiling - len(reservations)


def bind(
    config,
    template_path,
    template_sha,
    grant_path,
    plan,
    selection,
    key,
    *,
    operator=None,
):
    template, _ = metadata._read_control(template_path, template_sha)
    daily_limit = app.approved_daily_batch_limit(plan, template)
    attempts, _ = app.grant_limits(template["authorization"])
    try:
        observed, initial_sha = metadata._initial(config)
        quota, checked_sha = app.read_quota(
            config.initial_quota, config.identity, template["demo_reserve"], daily_limit
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        app.EvaluationGuardUnavailable,
    ):
        raise metadata.MetadataError(
            metadata.MetadataFailure.EVIDENCE, phase="initial"
        ) from None
    now = datetime.now(UTC)
    if not (
        template["initial_quota_sha256"] is None
        and checked_sha == initial_sha
        and timedelta(0) <= now - observed <= timedelta(seconds=metadata.STARTUP_MAX)
        and now.date() == observed.date()
        and durable_slots(
            config.ledger,
            now.date().isoformat(),
            daily_limit,
            quota["remaining_requests"] - quota["demo_reserve"],
        )
        >= attempts
    ):
        raise metadata.MetadataError(
            metadata.MetadataFailure.ADMISSION, phase="initial"
        )
    final = template | {"initial_quota_sha256": initial_sha}
    metadata._publish(grant_path, final)
    saved, final_sha = metadata._read_control(grant_path)
    app.require(saved == final, "grant changed during publication")
    metadata._checked_grant(config, grant_path, final_sha)
    grant_args = SimpleNamespace(
        grant=grant_path,
        grant_sha256=final_sha,
        scratch=config.scratch,
        panel_release=getattr(operator, "panel_release", None),
        panel_release_sha256=getattr(operator, "panel_release_sha256", None),
    )
    app.verified_grant(grant_args, plan, template["plan_sha256"], selection, key)
    return final_sha


def prepare(args, initial_key, run_key):
    app.require(initial_key == run_key, "inherited evaluation credentials differ")
    config = metadata.load_approval(args.approval, args.approval_sha256, initial_key)
    app.require(
        app.is_digest(args.template_sha256), "approved template hash is required"
    )
    template, _ = metadata._read_control(args.template, args.template_sha256)
    plan, plan_sha = app.read_private(args.plan)
    _, selection, _ = app.reviewed_selection(plan)
    app.require(
        plan.get("environment") == app.environment(plan["schema_version"]),
        "reviewed trial environment differs",
    )
    grant_args = SimpleNamespace(
        grant=args.template,
        grant_sha256=args.template_sha256,
        scratch=config.scratch,
        panel_release=getattr(args, "panel_release", None),
        panel_release_sha256=getattr(args, "panel_release_sha256", None),
    )
    app.verified_grant(grant_args, plan, plan_sha, selection, run_key)
    panel = plan["schema_version"] == app.FINAL_PANEL_PLAN
    if panel:
        from scripts.wp4_final_panel import admission

        app.require(
            template["metadata_approval_sha256"] == args.approval_sha256,
            "final panel quota approval differs from the trial template",
        )
        admission(
            config.ledger,
            template["trial"],
            grant_args.panel_binding[0],
            recovery="interrupted_execution" in plan,
        )
        args.panel_groq_key_sha256 = grant_args.panel_binding[1]
    slots = (config.initial_quota, *config.refresh_files)
    output = Path(template["output"])
    cpus = {int(cpu) for cpu in args.cpuset.split(",")}
    transfer_path = Path(plan["transfer_policy_path"])
    protected_dirs = (
        Path.cwd(),
        *(
            Path(plan["assets"][name]).resolve()
            for name in ("storage_dir", "embedder_model_path", "postprocess_path")
        ),
    )
    read_roots = (
        transfer_path,
        args.archive,
        args.pilot_support,
        args.plan,
        args.template,
        args.grant,
        *protected_dirs,
    )
    write_roots = (config.scratch, config.ledger.parent)
    fresh_paths = (args.grant, output, *slots, *map(metadata._claim_path, slots))
    app.require(
        template["initial_quota_sha256"] is None
        and template["identity"] == config.identity
        and template["scratch"] == str(config.scratch)
        and template["ledger"] == plan["ledger_path"] == str(config.ledger)
        and template["initial_quota"] == str(config.initial_quota)
        and template["refresh_files"] == list(map(str, config.refresh_files))
        and template["collection_seconds"] == config.collection_seconds
        and app.utc_time(template["ends_at"]) == config.ends
        and len(cpus) == 2
        and cpus <= os.sched_getaffinity(0)
        and app.private(args.grant.parent, directory=True)
        and output.parent == config.scratch
        and output.resolve() == output
        and all(path.is_absolute() and path.resolve() == path for path in read_roots)
        and not any(
            path.is_relative_to(root) or root.is_relative_to(path)
            for path in read_roots
            for root in write_roots
        )
        and all(
            app.private(config.scratch / leaf, directory=True)
            for leaf in ("home", "tmp", "cache", "hf", "nltk")
        )
        and len(set(fresh_paths)) == len(fresh_paths)
        and not any(
            os.path.lexists(path)
            or any(path.is_relative_to(root) for root in protected_dirs)
            for path in fresh_paths
        )
        and all(
            not os.path.lexists(path) or app.private(path)
            for path in (config.ledger, config.ledger.with_suffix(".lock"))
        )
        and not os.path.lexists(
            config.ledger.parent / f"wp3d-{config.identity['grant_id']}.claim"
        ),
        "static paths, time, capacity or fresh slots differ",
    )
    app.require(
        plan_sha == template["plan_sha256"]
        and plan["workflow_code"] == app.source_controls(args.archive)
        and plan["pilot_support_sha256"] == app.digest(args.pilot_support)
        and plan["asset_controls"] == app.verify_assets(plan["assets"]),
        "reviewed plan, source, serving or assets differ",
    )
    app.verify_role_serving(plan, plan["roles"] if panel else plan["wire"])
    app.load_transfer_policy(transfer_path, plan["transfer_policy_sha256"])
    day = datetime.now(UTC).date().isoformat()
    daily_limit = app.approved_daily_batch_limit(plan, template)
    attempts, _ = app.grant_limits(template["authorization"])
    if durable_slots(config.ledger, day, daily_limit) < attempts:
        raise metadata.MetadataError(
            metadata.MetadataFailure.ADMISSION, phase="initial"
        )
    return config, plan, selection


def execute(args, initial_key, run_key):
    config, plan, selection = prepare(args, initial_key, run_key)
    panel = plan.get("schema_version") == app.FINAL_PANEL_PLAN
    if panel:
        from scripts.wp4_final_panel import verify_descriptor

        app.require(
            type(args.groq_key_fd) is int, "a protected Groq descriptor is required"
        )
        args.panel_groq_key = metadata._key(args.groq_key_fd)
        verify_descriptor(args.panel_groq_key, args.panel_groq_key_sha256)
    started = monotonic()
    metadata.publish_initial(config, initial_key)
    args.grant_sha256 = bind(
        config,
        args.template,
        args.template_sha256,
        args.grant,
        plan,
        selection,
        run_key,
        **({"operator": args} if panel else {}),
    )
    app.require(
        0 <= monotonic() - started <= metadata.STARTUP_MAX,
        "startup elapsed beyond 60 seconds",
    )
    return metadata.run_operator(config, run_key, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("approval", "template", "grant", "archive", "pilot-support", "plan"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("approval-sha256", "template-sha256", "cpuset"):
        parser.add_argument(f"--{name}", required=True)
    for name in ("initial-key-fd", "run-key-fd"):
        parser.add_argument(f"--{name}", required=True, type=int)
    parser.add_argument("--panel-release", type=Path)
    parser.add_argument("--panel-release-sha256")
    parser.add_argument("--groq-key-fd", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    app.require(
        args.initial_key_fd != args.run_key_fd
        and args.groq_key_fd not in (args.initial_key_fd, args.run_key_fd),
        "each credential requires a separate descriptor",
    )
    app.require(
        not any(
            os.environ.get(name)
            for name in (
                "OFFLINE_NETWORK_LOG",
                "SSLKEYLOGFILE",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
            )
        ),
        "live operator requires a clean environment",
    )
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, metadata._terminate)
    try:
        return execute(
            args, metadata._key(args.initial_key_fd), metadata._key(args.run_key_fd)
        )
    except metadata.MetadataError as exc:
        raise SystemExit(f"WP3D stopped. {exc}.") from None
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        app.EvaluationGuardUnavailable,
        KeyboardInterrupt,
    ):
        raise SystemExit(
            "WP3D stopped. Inspect the private claims, grant and launch receipts."
        ) from None


if __name__ == "__main__":
    raise SystemExit(main())
