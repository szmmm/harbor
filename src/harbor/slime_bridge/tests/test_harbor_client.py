"""Tests for harbor.slime_bridge.harbor_client -- harbor's TrialResult -> TrialRollout.

The mapping is a pile of ``metadata.get(...)`` calls, so a field harbor records
and this module forgets to read is silent: the trial converts fine, the training
step succeeds, and the data is simply absent.  ``trajectory_scores`` -- the
reward -- is the expensive version of that mistake.  Every key harbor's ddb agent
writes to ``context.metadata`` is pinned here, including the one we drop on
purpose: ``trajectories`` is skipped for size, and the test below is what keeps
that a decision rather than the silent omission it would otherwise look like.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from slime.utils.types import Sample

from harbor.slime_bridge.convert import trial_to_samples
from harbor.slime_bridge.harbor_client import (
    HarborConfig,
    HarborRolloutClient,
    _is_usable_result,
    _surplus_canceller,
    _to_trial_rollout,
)
from harbor.slime_bridge.reward import harbor_verifier_reward

from .test_convert import MAIN

#: One agent's entry in metadata["trajectories"], per harbor's
#: agents/installed/ddb.py::_parse_record.  Recorded by harbor, deliberately not
#: carried by TrialRollout.
TRAJECTORY = {
    "messages": [
        {"role": "user", "content": "build a todo app"},
        {"role": "assistant", "content": "ok", "tool_calls": []},
    ],
    "model": "Qwen3.5-35B-A3B",
}


def trial_result(**metadata):
    """A harbor TrialResult, reduced to the attributes _to_trial_rollout reads."""
    return SimpleNamespace(
        trial_name="task-000001__abc123",
        agent_result=SimpleNamespace(metadata=metadata),
        verifier_result=SimpleNamespace(rewards={"reward": 0.75}),
        exception_info=None,
    )


def full_metadata():
    return {
        "token_ids": {"ddt_agentabababababababababababababababab": [1, 2, 3]},
        "masks": {"ddt_agentabababababababababababababababab": [0, 0, 1]},
        "logprobs": {"ddt_agentabababababababababababababababab": [0.0, 0.0, -0.25]},
        "finish_reasons": {"ddt_agentabababababababababababababababab": "stop"},
        "trajectories": {"ddt_agentabababababababababababababababab": TRAJECTORY},
        "trajectory_scores": {"ddt_agentabababababababababababababababab": 0.5},
        "weight_versions": {"ddt_agentabababababababababababababababab": ["v1"]},
        "proxy_session_id": "deadbeef",
        "ddb_task_id": "task-42",
        "ddb_revision_id": "revision-9",
    }


def test_every_recorded_metadata_key_reaches_the_trial():
    trial = _to_trial_rollout("task-000001", trial_result(**full_metadata()))

    assert trial.task_id == "task-000001"
    assert trial.verifier_scores == {"ddt_agentabababababababababababababababab": 0.75}
    assert trial.trajectory_scores == {"ddt_agentabababababababababababababababab": 0.5}
    assert trial.token_ids == {"ddt_agentabababababababababababababababab": [1, 2, 3]}
    assert trial.masks == {"ddt_agentabababababababababababababababab": [0, 0, 1]}
    assert trial.logprobs == {"ddt_agentabababababababababababababababab": [0.0, 0.0, -0.25]}
    assert trial.finish_reasons == {"ddt_agentabababababababababababababababab": "stop"}
    assert trial.weight_versions == {"ddt_agentabababababababababababababababab": ["v1"]}
    assert trial.session_id == "deadbeef"
    assert trial.ddb_task_id == "task-42"
    assert trial.ddb_revision_id == "revision-9"


def test_the_two_scores_come_from_different_places():
    """The reward is per agent and comes from the agent's metadata; the judge's
    score is per trial and comes from the verifier's rewards dict."""
    metadata = full_metadata()
    metadata["trajectory_scores"] = {"ddt_agentabababababababababababababababab": 0.25, "rewritercdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd": 1.0}
    result = trial_result(**metadata)
    result.verifier_result = SimpleNamespace(rewards={"reward": 0.4})

    trial = _to_trial_rollout("t", result)

    assert trial.verifier_scores == {"ddt_agentabababababababababababababababab": 0.4}
    assert trial.trajectory_scores == {"ddt_agentabababababababababababababababab": 0.25, "rewritercdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd": 1.0}


def test_a_service_recording_no_trajectory_scores_is_not_an_error_here(caplog):
    """convert.py is where an unscored stream is dropped. This layer only reports
    what harbor returned -- but it warns, because the trainer will then have
    nothing to train on and the cause is visible here first."""
    metadata = full_metadata()
    del metadata["trajectory_scores"]

    with caplog.at_level(logging.WARNING):
        trial = _to_trial_rollout("t", trial_result(**metadata))

    assert trial.trajectory_scores == {}
    assert "no trajectory_scores" in caplog.text


def test_verifier_score_comes_from_the_rewards_dict_key_named_reward():
    """The rename is ours; the verifier still writes rewards["reward"]."""
    result = trial_result(**full_metadata())
    result.verifier_result = SimpleNamespace(rewards={"reward": 0.4, "other": 9.0})

    assert _to_trial_rollout("t", result).verifier_scores == {"ddt_agentabababababababababababababababab": 0.4}


def test_verifier_components_carry_the_per_leg_scores_but_never_the_reward():
    """reward.json's tracking keys ride TrialRollout.verifier_components for
    wandb monitoring; the product and the 0/1 gates stay out, so nothing can
    mistake the components for the RL signal."""
    result = trial_result(**full_metadata())
    result.verifier_result = SimpleNamespace(
        rewards={"reward": 12.0, "CODE_REVIEW_EVAL": 1, "code_review_score": 15.0, "VLM_STATIC_EVAL": 1, "vlm_static_score": 0.8}
    )

    assert _to_trial_rollout("t", result).verifier_components == {"code_review_score": 15.0, "vlm_static_score": 0.8}


def test_a_disabled_legs_sentinel_never_becomes_a_component():
    """test.py writes -1 for a leg whose gate is off; a wandb mean over
    sentinels would read as a policy regression."""
    result = trial_result(**full_metadata())
    result.verifier_result = SimpleNamespace(
        rewards={"reward": 15.0, "CODE_REVIEW_EVAL": 1, "code_review_score": 15.0, "VLM_STATIC_EVAL": 0, "vlm_static_score": -1}
    )

    assert _to_trial_rollout("t", result).verifier_components == {"code_review_score": 15.0}


def test_a_verifier_that_reported_nothing_has_no_components_either():
    result = trial_result(**full_metadata())
    result.verifier_result = None

    assert _to_trial_rollout("t", result).verifier_components == {}


def test_the_verifier_score_is_broadcast_to_every_recorded_stream():
    """The judge scored the built app, not any one agent, so each recorded stream
    carries the trial's number -- keyed off token_ids, as harbor-rollout does.
    Streams the agent recorded but the judge never saw individually still get it;
    that is what makes it an ORM."""
    metadata = full_metadata()
    metadata["token_ids"] = {"ddt_agentabababababababababababababababab": [1, 2, 3], "rewritercdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd": [4, 5]}
    result = trial_result(**metadata)
    result.verifier_result = SimpleNamespace(rewards={"reward": 0.6})

    trial = _to_trial_rollout("t", result)

    assert trial.verifier_scores == {"ddt_agentabababababababababababababababab": 0.6, "rewritercdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd": 0.6}


@pytest.mark.parametrize(
    "verifier_result",
    [
        None,
        SimpleNamespace(rewards=None),
        SimpleNamespace(rewards={}),
        SimpleNamespace(rewards={"reward": None}),
        SimpleNamespace(rewards={"other": 9.0}),
    ],
    ids=["no result", "rewards=None", "rewards={}", "reward=None", "no reward key"],
)
def test_a_verifier_that_reported_nothing_is_not_a_zero(verifier_result):
    """The expensive version of the mistake: the trial ran, the agent built
    something, and the *verifier* is what broke -- a crashed container, absent VLM
    credentials, no route to the preview URL. All four shapes are reachable;
    VerifierResult.rewards is `dict | None` and verifier_result itself is
    optional on TrialResult.

    A 0 here would be indistinguishable from the judge seeing a blank page, and
    under harbor_verifier_reward it would enter the task's GRPO baseline as a
    policy failure the policy never earned.
    convert.py carries the absence through as None -- which it can only do if
    the absence survives this layer. harbor's own telemetry skips these trials
    for the same reason (telemetry.py::_standard_rewards)."""
    result = trial_result(**full_metadata())
    result.verifier_result = verifier_result

    trial = _to_trial_rollout("t", result)

    assert trial.has_tokens is True
    assert trial.verifier_scores == {}


def test_a_judged_zero_is_still_a_score():
    """The counterpart, and why this is not just "drop falsy scores":
    rewards["reward"] == 0.0 is the judge saying the app does not work. That is a
    real observation and has to reach training as one."""
    result = trial_result(**full_metadata())
    result.verifier_result = SimpleNamespace(rewards={"reward": 0.0})

    assert _to_trial_rollout("t", result).verifier_scores == {"ddt_agentabababababababababababababababab": 0.0}


@pytest.mark.parametrize("raw", [True, False, "0.8", [], {}], ids=repr)
def test_a_non_numeric_verifier_reward_is_not_a_score(raw):
    """bool is the one that matters: float(True) would otherwise score a trial
    1.0, and float(False) 0.0. Mirrors harbor's telemetry guard."""
    result = trial_result(**full_metadata())
    result.verifier_result = SimpleNamespace(rewards={"reward": raw})

    assert _to_trial_rollout("t", result).verifier_scores == {}


def test_a_trial_the_verifier_never_scored_warns(caplog):
    """Same reasoning as the trajectory_scores warning: the cause is visible here
    and nowhere near where the trainer notices the empty batch."""
    result = trial_result(**full_metadata())
    result.verifier_result = None

    with caplog.at_level(logging.WARNING):
        _to_trial_rollout("t", result)

    assert "verifier reported no score" in caplog.text


def test_an_unscored_verifier_fails_at_the_rm_not_as_a_fake_reward():
    """The two halves have to agree, and this is the seam where they did not.

    Leaving the score out here is only correct because convert.py carries it as
    None and the verifier RM then refuses it. If this layer fabricated a 0, the
    trial would silently train as a judged failure -- which is what makes this
    a cross-module test rather than two local ones."""
    result = trial_result(
        token_ids={MAIN: [1, 2, 3]},
        masks={MAIN: [0, 0, 1]},
        logprobs={MAIN: [0.0, 0.0, -0.25]},
        trajectory_scores={MAIN: 0.5},
    )
    result.verifier_result = None

    trial = _to_trial_rollout("t", result)
    [sample] = trial_to_samples(Sample(), trial, rollout_uid=0)

    assert sample.metadata["verifier_score"] is None
    with pytest.raises(ValueError, match="verifier_score"):
        asyncio.run(harbor_verifier_reward(None, sample))


def test_a_trial_with_no_streams_carries_no_verifier_score_rather_than_a_zero():
    """There is nothing to attribute the judge's score to, and a 0 would read
    as "the judge saw a blank page" -- an infra failure reported as a policy
    failure."""
    metadata = full_metadata()
    metadata["token_ids"] = {}
    result = trial_result(**metadata)
    result.verifier_result = SimpleNamespace(rewards={"reward": 0.0})

    assert _to_trial_rollout("t", result).verifier_scores == {}


def test_the_decoded_conversation_is_not_carried_over_the_wire():
    """harbor records metadata["trajectories"] -- every agent's decoded
    conversation -- and we drop it. It is the same content the token streams
    encode and the largest thing in a trial, and cli.py asdict()s the whole
    TrialRollout into JSON for the GPU node, so carrying it costs that payload
    every step for a field nothing reads."""
    trial = _to_trial_rollout("t", trial_result(**full_metadata()))

    assert not hasattr(trial, "trajectories")


def test_failed_trial_reports_its_error_and_carries_no_score():
    """Named for what it asserts: a trial that failed outright is *unscored*, not
    scored 0 -- there is neither a stream to attribute a score to nor a verifier
    result to take one from."""
    result = trial_result()
    result.agent_result = None
    result.verifier_result = None
    result.exception_info = SimpleNamespace(exception_message="task timed out")

    trial = _to_trial_rollout("t", result)

    assert trial.has_tokens is False
    assert trial.verifier_scores == {}
    assert trial.error == "task timed out"


# --------------------------------------------------------------------------
# surplus cancellation (n_targets)
# --------------------------------------------------------------------------


def hook_event(task_id: str, result) -> SimpleNamespace:
    """A TrialHookEvent reduced to what _surplus_canceller reads.  The task id
    comes from config.task.get_task_id().get_name() -- the task directory's
    basename -- NOT from event.task_name, which harbor may prefix with the
    dataset source ("my-dataset/...")."""
    task_id_obj = SimpleNamespace(get_name=lambda: task_id)
    return SimpleNamespace(
        config=SimpleNamespace(task=SimpleNamespace(get_task_id=lambda: task_id_obj)),
        result=result,
    )


class FakeJob:
    def __init__(self):
        self.cancelled_tasks: list[str] = []

    def cancel_trials_for_task(self, task_name: str) -> list[str]:
        self.cancelled_tasks.append(task_name)
        return [f"{task_name}__surplus"]


def failed_result():
    result = trial_result(**full_metadata())
    result.exception_info = SimpleNamespace(exception_type="RuntimeError", exception_message="agent crashed")
    return result


def cancelled_result():
    result = trial_result()
    result.agent_result = None
    result.exception_info = SimpleNamespace(
        exception_type="CancelledError", exception_message=""
    )
    return result


def test_usable_means_no_exception_and_recorded_tokens():
    assert _is_usable_result(trial_result(**full_metadata())) is True
    assert _is_usable_result(failed_result()) is False, "an exception is not usable"
    assert _is_usable_result(trial_result()) is False, "no token streams recorded"
    tokenless = trial_result()
    tokenless.agent_result = None
    assert _is_usable_result(tokenless) is False, "no agent result at all"


def test_a_rewriter_only_trial_is_not_usable():
    """The trainer converts such a trial to nothing (no trained-role stream),
    so counting it here would spend the early-stop target on it and cancel
    genuine spares -- the 2026-08-18 shape: DDB completed tasks in seconds
    with only the rewriter recorded, and both affected groups came back one
    short despite scored spares having been in flight."""
    metadata = full_metadata()
    metadata["token_ids"] = {"rewritercdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd": [1, 2, 3]}
    assert _is_usable_result(trial_result(**metadata)) is False

    metadata["token_ids"] = {"null": [1, 2, 3]}
    assert _is_usable_result(trial_result(**metadata)) is False, (
        "a malformed agent id must not match (and must not raise)"
    )


def test_the_target_th_usable_trial_cancels_the_rest_once():
    job = FakeJob()
    cancel = _surplus_canceller(job, {"task-a": 2})

    asyncio.run(cancel(hook_event("task-a", trial_result(**full_metadata()))))
    assert job.cancelled_tasks == [], "one usable of two wanted: too early"

    asyncio.run(cancel(hook_event("task-a", trial_result(**full_metadata()))))
    assert job.cancelled_tasks == ["task-a"]

    asyncio.run(cancel(hook_event("task-a", trial_result(**full_metadata()))))
    assert job.cancelled_tasks == ["task-a"], "a straggler must not re-cancel"


def test_unusable_trials_do_not_count_toward_the_target():
    """The whole point: a failed spare must not spend the target, and the END
    event of a trial this canceller itself cancelled must not either."""
    job = FakeJob()
    cancel = _surplus_canceller(job, {"task-a": 1})

    asyncio.run(cancel(hook_event("task-a", failed_result())))
    asyncio.run(cancel(hook_event("task-a", cancelled_result())))
    assert job.cancelled_tasks == []

    asyncio.run(cancel(hook_event("task-a", trial_result(**full_metadata()))))
    assert job.cancelled_tasks == ["task-a"]


def test_tasks_without_a_target_are_never_cancelled():
    job = FakeJob()
    cancel = _surplus_canceller(job, {"task-a": 1})

    asyncio.run(cancel(hook_event("task-b", trial_result(**full_metadata()))))

    assert job.cancelled_tasks == []


def result_task_id(name: str) -> SimpleNamespace:
    """A TrialResult.task_id reduced to what _collect reads: LocalTaskId.get_name(),
    the task directory's basename."""
    return SimpleNamespace(get_name=lambda: name)


def test_collect_drops_cancelled_trials():
    """A trial cancelled as surplus must not reach the trainer: it would log as
    a lost trial ("no token data") and inflate the attempt count rollout_uids
    are offset by."""
    ok = trial_result(**full_metadata())
    ok.task_id = result_task_id("task-000001")
    cancelled = cancelled_result()
    cancelled.task_id = result_task_id("task-000001")

    out = HarborRolloutClient._collect(
        ["task-000001"],
        SimpleNamespace(trial_results=[ok, cancelled]),
    )

    assert len(out["task-000001"]) == 1
    assert out["task-000001"][0].error is None


def test_collect_keys_by_task_directory_basename_not_task_name():
    """What keeps the bridge dataset-agnostic: results map back to the slime
    task id via TrialResult.task_id.get_name() -- the basename of the directory
    resolve_task_dir built the TaskConfig from.  task_name comes from task.toml
    and may carry a dataset-source prefix no string munging here should know
    about."""
    ok = trial_result(**full_metadata())
    ok.task_name = "my-dataset/000001"
    ok.task_id = result_task_id("task-000001")

    out = HarborRolloutClient._collect(
        ["task-000001"],
        SimpleNamespace(trial_results=[ok]),
    )

    assert len(out["task-000001"]) == 1
    assert "my-dataset/000001" not in out


def make_client(tmp_path) -> HarborRolloutClient:
    return HarborRolloutClient(
        HarborConfig(
            dataset_dir=tmp_path,
            proxy_url="http://proxy",
            ddb_base_url="http://ddb",
            ddb_api_key="key",
            ddb_preview_base_url="http://preview",
            code_review_eval="1",
            code_review_issue_cap=16,
            code_review_times=2,
            code_review_timeout_sec=7200,
            code_review_critical_weight=2,
            code_review_high_weight=1,
            vlm_static_eval="1",
            vlm_api_base_url="http://vlm",
            vlm_api_key="key",
            vlm_model="judge",
            model_name="rl-exp-model",
        )
    )


def test_run_rejects_targets_for_tasks_not_in_the_request(tmp_path):
    with pytest.raises(ValueError, match="not in this request"):
        asyncio.run(make_client(tmp_path).run(["a"], n_targets={"b": 1}))


def test_run_rejects_non_positive_targets(tmp_path):
    with pytest.raises(ValueError, match=">= 1"):
        asyncio.run(make_client(tmp_path).run(["a"], n_targets={"a": 0}))


def test_resolve_task_dir_rejects_dot_and_dotdot(tmp_path):
    """ "." and ".." satisfy the character regex but resolve outside (or to)
    the dataset directory -- and both always exist, so only the explicit
    rejection stands between an unauthenticated /rollout and a path escape."""
    client = make_client(tmp_path)
    for task_id in (".", ".."):
        with pytest.raises(ValueError, match="invalid task id"):
            client.resolve_task_dir(task_id)


@pytest.mark.parametrize(
    ("settings", "expected_ddb", "expected_multiplier"),
    [
        ({}, 4500.0, 4.0),
        (
            {"DDB_TASK_TIMEOUT_SEC": "9000", "HARBOR_TIMEOUT_MULTIPLIER": "8"},
            9000.0,
            8.0,
        ),
    ],
)
def test_job_uses_configured_timeouts(
    tmp_path, monkeypatch, settings, expected_ddb, expected_multiplier
):
    from harbor.slime_bridge import harbor_client as hc

    for name in ("DDB_TASK_TIMEOUT_SEC", "HARBOR_TIMEOUT_MULTIPLIER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in settings.items():
        monkeypatch.setenv(name, value)

    (tmp_path / "task-a").mkdir()
    captured = {}

    async def fake_create(config):
        captured["config"] = config

        async def fake_run():
            return SimpleNamespace(trial_results=[])

        return SimpleNamespace(run=fake_run)

    monkeypatch.setattr(hc, "Job", SimpleNamespace(create=fake_create))

    cfg = HarborConfig.from_env(
        dataset_dir=tmp_path,
        proxy_url="http://proxy",
        ddb_base_url="http://ddb",
        ddb_api_key="test",
        ddb_preview_base_url="http://preview",
        vlm_api_base_url="http://judge",
        vlm_api_key="test",
        vlm_model="test",
    )
    asyncio.run(HarborRolloutClient(cfg).run(["task-a"]))

    job = captured["config"]
    assert job.agents[0].kwargs["task_timeout_sec"] == expected_ddb
    assert job.timeout_multiplier == expected_multiplier


@pytest.mark.parametrize("disable", [False, True])
def test_job_verification_is_opt_in_disabled(monkeypatch, tmp_path, disable):
    from unittest.mock import AsyncMock

    from harbor.slime_bridge import harbor_client

    (tmp_path / "one").mkdir()
    cfg = HarborConfig.from_env(
        dataset_dir=tmp_path,
        proxy_url="http://proxy",
        ddb_base_url="http://ddb",
        ddb_api_key="test",
        ddb_preview_base_url="http://preview",
        vlm_api_base_url="http://judge",
        vlm_api_key="test",
        vlm_model="test",
    )
    create = AsyncMock(
        return_value=SimpleNamespace(
            run=AsyncMock(return_value=SimpleNamespace(trial_results=[]))
        )
    )
    monkeypatch.setattr(harbor_client.Job, "create", create)
    asyncio.run(HarborRolloutClient(cfg).run(["one"], disable_verification=disable))
    job = create.call_args.args[0]
    assert job.verifier.disable is disable
    assert job.agents[0].kwargs["log_preview_state"] is disable
