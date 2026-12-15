"""Bindings for the one sealed mixed WP4 application panel."""

import hashlib
import os
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel

from backend.evaluation.groq_application import (
    GROQ_MODEL,
    GROQ_URL,
    INPUT_TOKEN_BOUND,
    NVIDIA_MODEL,
    NVIDIA_PROVIDER,
    OPENROUTER_URL,
    PANEL_PAID_ATTEMPTS,
    PANEL_PAID_MAX_USD,
    PANEL_TRIAL_MAX_USD,
    PANEL_TRIALS,
)
from backend.evaluation.private_review import _bindings, effective_role_configuration
from scripts import run_wp3d_baseline as app

CONTROLLERS = {"orchestrator", "retriever"}
INTERRUPTED_RELEASE = "030d28a7ab5a0e14153aa55b00841cfed4347ef7ebe50439b01295bf178e91ee"
INTERRUPTED_INVENTORY = (
    "2ee58b4ca97847b514abbdba6d98e44011b1a804031384b11b96a4e6e925cb36"
)
INTERRUPTED_COST = Decimal("0.00056309")
INTERRUPTED_RESERVATION = "2026-12-14T00:28:53.477140+00:00"


def verify_interruption(archive):
    """Bind the recovered budget to the sealed, reconciled interruption."""
    inventory = archive / "SHA256SUMS"
    app.require(
        app.private(inventory) and app.digest(inventory) == INTERRUPTED_INVENTORY,
        "interrupted execution inventory differs",
    )
    for row in inventory.read_text().splitlines():
        expected, name = row.split("  ", 1)
        path = archive / name
        app.require(
            path.resolve().is_relative_to(archive) and app.digest(path) == expected,
            "interrupted execution artifact differs",
        )
    receipt, _ = app.read_private(archive / "trial-01/scratch/execution-receipt.json")
    app.require(
        receipt["accounting_reconciled"] is True
        and (receipt["ledger_before"], receipt["ledger_after"]) == (0, 1)
        and (
            receipt["provider_attempts"],
            receipt["openrouter_attempts"],
            receipt["groq_attempts"],
        )
        == (3, 1, 2)
        and Decimal(receipt["groq_settled_usd"]) == INTERRUPTED_COST
        and Decimal(receipt["groq_unsettled_reservation_usd"]) == 0,
        "interrupted accounting is incomplete or differs",
    )


def serving_bindings(wire):
    free = {role: row for role, row in wire.items() if role not in CONTROLLERS}
    app.require(
        set(free)
        == {"analyst", "mentor", "researcher_with_tools", "researcher_structured"}
        and all(
            wire[role]["endpoint"] == GROQ_URL
            and wire[role]["model"] == GROQ_MODEL
            and wire[role]["provider"] == "groq"
            for role in CONTROLLERS
        ),
        "final panel routes differ from the frozen composition",
    )
    return app.fixed_role_serving(free) | {
        role: {
            "configured_sha256": app.content_sha256(["groq", GROQ_MODEL, GROQ_URL]),
            "observed_sha256": None,
        }
        for role in CONTROLLERS
    }


def role_bindings(wrapper, controls):
    workflow = wrapper._workflow
    prompts, settings, _ = effective_role_configuration(workflow)
    wire = {}
    for role, parameters in settings.items():
        bindings = [
            {
                field: value.model_json_schema()
                if isinstance(value, type) and issubclass(value, BaseModel)
                else value
                for field, value in binding.items()
            }
            for binding in _bindings(getattr(workflow, role))
        ]
        if role in CONTROLLERS:
            route = {
                "provider": "groq",
                "model": GROQ_MODEL,
                "endpoint": GROQ_URL,
                "reasoning_effort": "low",
                "stream": False,
                "max_completion_tokens": parameters["max_tokens"],
            }
        else:
            route = {
                "provider": {"only": [NVIDIA_PROVIDER], "allow_fallbacks": False},
                "model": NVIDIA_MODEL,
                "endpoint": OPENROUTER_URL,
            }
        wire[role] = parameters | route | {"bindings": bindings}
    return {
        "effective_controls": controls,
        "roles": wire,
        "role_serving": serving_bindings(wire),
        "prompt_sha256": {
            role: app.content_sha256(prompt) for role, prompt in prompts.items()
        },
    }


def verify_release(args, plan, grant, now):
    """Verify the independent panel release, exact ordinal and current account scope."""
    path = args.panel_release
    app.require(
        isinstance(path, Path) and app.is_digest(args.panel_release_sha256),
        "an independently approved final panel release is required",
    )
    release, release_sha = app.read_private(path)
    trial = grant["trial"]
    recovery = plan.get("interrupted_execution")
    app.require(
        args.panel_release_sha256 == release_sha
        and release["authorization"] == app.FINAL_PANEL_AUTHORIZATION
        and release["plan_sha256"] == grant["plan_sha256"]
        and release["recipient_scope_sha256"] == plan["recipient_scope_sha256"]
        and release["application_transfer_approved"] is True
        and release["max_exposure_usd"] == str(PANEL_PAID_MAX_USD)
        and release.get("interrupted_execution") == recovery
        and type(trial) is int
        and trial in PANEL_TRIALS
        and len(release["trial_template_sha256"]) == len(PANEL_TRIALS)
        and len(set(release["trial_template_sha256"])) == len(PANEL_TRIALS)
        and release["trial_template_sha256"][trial - 1]
        == app.content_sha256(grant | {"initial_quota_sha256": None})
        and PANEL_TRIAL_MAX_USD * len(PANEL_TRIALS)
        + (INTERRUPTED_COST if recovery else 0)
        <= PANEL_PAID_MAX_USD,
        "independent final panel release or trial scope differs",
    )
    if recovery is not None:
        archive = Path(recovery)
        app.require(
            archive.is_absolute()
            and archive.resolve() == archive
            and archive.name == "execution-20261214"
            and release.get("original_release_sha256") == INTERRUPTED_RELEASE
            and release.get("interruption_inventory_sha256") == INTERRUPTED_INVENTORY
            and release.get("source_archive_sha256")
            == plan["workflow_code"]["source_archive_sha256"]
            and all(
                not archive.is_relative_to(root)
                for root in (Path(grant["scratch"]), Path(grant["ledger"]).parent)
            )
            and grant["identity"]["grant_id"]
            == f"wp4-panel-recovery-20261214-{trial:02}",
            "interruption archive or recovery ordinal differs",
        )
        verify_interruption(archive)
    account_path = Path(release["groq_evidence_path"])
    account, evidence_sha = app.read_private(account_path)
    available_usd = Decimal(account["available_usd"])
    app.require(
        evidence_sha == release["groq_evidence_sha256"]
        and app.is_digest(account["key_sha256"])
        and account["key_sha256"] != grant["identity"]["key_sha256"]
        and account["model"] == GROQ_MODEL
        and account["endpoint"] == GROQ_URL
        and account["account_plan"] == "Developer PayGo"
        and bool(account["project"])
        and app.utc_time(account["verified_at"]).date() == now.date()
        and app.utc_time(account["verified_at"]) <= now
        and now + timedelta(seconds=grant["collection_seconds"])
        <= app.utc_time(account["valid_until"])
        and account["rates_usd_per_million"] == ["0.17", "0.36"]
        and available_usd.is_finite()
        and available_usd >= PANEL_PAID_MAX_USD
        and type(account["available_attempts"]) is int
        and account["available_attempts"] >= PANEL_PAID_ATTEMPTS * len(PANEL_TRIALS)
        and type(account["available_tpm"]) is int
        and account["available_tpm"] >= INPUT_TOKEN_BOUND + 2048
        and all(
            account.get(field) is True
            for field in (
                "global_zdr",
                "inference_zdr",
                "batch_disabled",
                "fine_tuning_and_lora_disabled",
                "no_metered_extras",
                "reasoning_billed_as_completion",
            )
        ),
        "current Groq project, privacy, limits or uncached tariff differs",
    )
    for control in (path, account_path):
        app.require(
            all(
                not control.resolve().is_relative_to(root)
                for root in (Path(grant["scratch"]), Path(grant["ledger"]).parent)
            ),
            "final panel approval must be outside the live write roots",
        )
    return release_sha, account["key_sha256"]


def verify_descriptor(value, approved_sha):
    app.require(
        hashlib.sha256(value.encode()).hexdigest() == approved_sha,
        "Groq descriptor differs from the approved evaluation project",
    )


def admission(ledger, trial, release_sha, *, recovery=False):
    """Check serial progression under the same canonical ledger lock as reservations."""
    app.require(type(trial) is int and trial in PANEL_TRIALS, "invalid panel trial")
    prefix = "wp4-final-panel-recovery-20261214" if recovery else "wp4-final-panel"
    marker = f"{prefix}-{trial}"
    if recovery:
        original = ledger.parent / "wp3d-wp4-final-panel-1.claim"
        app.require(
            original.is_file()
            and app.private(original)
            and original.read_text() == INTERRUPTED_RELEASE + "\n"
            and all(
                not os.path.lexists(
                    ledger.parent / f"wp3d-wp4-final-panel-{ordinal}.claim"
                )
                for ordinal in PANEL_TRIALS[1:]
            )
            and all(
                not os.path.lexists(
                    ledger.parent / f"wp3d-wp4-final-panel-{ordinal}-reconciled.claim"
                )
                for ordinal in PANEL_TRIALS
            ),
            "original panel claim is missing or original panel progressed",
        )
        state, _ = app.read_private(ledger)
        app.require(
            state["version"] == "request-guard-v1"
            and state["days"]["2026-12-14"]["reservations"][:1]
            == [INTERRUPTED_RESERVATION],
            "original NVIDIA reservation is missing",
        )
    app.require(
        not os.path.lexists(ledger.parent / f"wp3d-{marker}.claim"),
        "final panel trial already claimed",
    )
    if trial > 1:
        previous = ledger.parent / f"wp3d-{prefix}-{trial - 1}-reconciled.claim"
        app.require(
            previous.is_file()
            and app.private(previous)
            and previous.read_text() == release_sha + "\n",
            "the preceding final panel trial has not reconciled under this release",
        )
    return marker
