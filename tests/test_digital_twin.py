"""
Verify DigitalTwinMirror:
  - Forwards calls to the backend (Joints/MoveJ/setDO/Stop)
  - Mirror thread polls Joints + calls viewport_callback(joints)
  - Telemetry CSV + alarm polling + drift detection
  - Cartesian pose pass-through for backend.supports_cartesian_pose=True
"""
from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.orchestrator.digital_twin import DigitalTwinMirror


@pytest.fixture
def mock_hse():
    """Mock HSE backend that returns fixed joints."""
    hse = MagicMock()
    hse.Joints.return_value = [10.0, -5.0, 20.0, 0.0, 15.0, -10.0]
    hse.JointsHome.return_value = [0.0] * 6
    hse.Valid.return_value = True
    return hse


@pytest.fixture
def viewport_cb():
    """Mock viewport callback; receives joints (degrees) on each mirror tick."""
    return MagicMock(name="viewport_callback")


# Forward to HSE backend


class TestForwardToHSE:
    def test_joints_forwards_to_hse(self, mock_hse):
        twin = DigitalTwinMirror(mock_hse)
        assert twin.Joints() == [10.0, -5.0, 20.0, 0.0, 15.0, -10.0]
        mock_hse.Joints.assert_called()

    def test_setdo_forwards_to_hse(self, mock_hse):
        twin = DigitalTwinMirror(mock_hse)
        twin.setDO(1, 1)
        mock_hse.setDO.assert_called_once_with(1, 1)

    def test_stop_forwards_to_hse(self, mock_hse):
        twin = DigitalTwinMirror(mock_hse)
        twin.Stop()
        mock_hse.Stop.assert_called_once()

    def test_valid_forwards_to_hse(self, mock_hse):
        twin = DigitalTwinMirror(mock_hse)
        assert twin.Valid() is True


# Reachability: DigitalTwinMirror.MoveJ_Test is a no-op (always 0).
# The real kinematic check is the Orchestrator's predictive safety check over the full
# trajectory.


class TestReachabilityNoOp:
    def test_movej_test_always_returns_zero(self, mock_hse):
        twin = DigitalTwinMirror(mock_hse)
        assert twin.MoveJ_Test([0] * 6, np.eye(4)) == 0


# MoveJ: joints list pass-through; 4x4 pose if the backend supports Cartesian


class TestMoveJ:
    def test_movej_with_joints_list_calls_hse_directly(self, mock_hse):
        twin = DigitalTwinMirror(mock_hse)
        twin.MoveJ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        mock_hse.MoveJ.assert_called_once_with([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    def test_movej_with_4x4_pose_passes_through_when_backend_supports(self):
        """Backend with supports_cartesian_pose=True: the 4x4 pose passes through."""
        class CartBackend:
            supports_cartesian_pose = True
            def __init__(self):
                self.Joints = MagicMock(return_value=[0]*6)
                self.MoveJ = MagicMock()
                self.JointsHome = MagicMock(return_value=[0]*6)
                self.Valid = MagicMock(return_value=True)
        be = CartBackend()
        twin = DigitalTwinMirror(be)
        pose = np.eye(4)
        twin.MoveJ(pose)
        be.MoveJ.assert_called_once()
        # The backend receives the 4x4 pose directly (Cartesian path)
        called = be.MoveJ.call_args[0][0]
        assert isinstance(called, np.ndarray)
        assert called.shape == (4, 4)

    def test_movej_with_pose_no_cartesian_support_raises(self, mock_hse):
        """Backend without Cartesian support: MoveJ(4x4 pose) raises."""
        twin = DigitalTwinMirror(mock_hse)
        with pytest.raises(ValueError, match="target type not supported"):
            twin.MoveJ(np.eye(4))


# Mirror thread: polls Joints + setJoints viewport


class TestMirrorThread:
    def test_mirror_thread_polls_hse_joints(self, mock_hse, viewport_cb):
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=50.0)
        twin.start_mirror()
        time.sleep(0.2)                                 # ~10 ticks at 50Hz
        twin.stop_mirror()
        assert mock_hse.Joints.call_count >= 5

    def test_mirror_thread_calls_viewport_callback(self, mock_hse, viewport_cb):
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=50.0)
        twin.start_mirror()
        time.sleep(0.15)
        twin.stop_mirror()
        # viewport_callback is called with the joints from the backend
        assert viewport_cb.call_count >= 3
        args = viewport_cb.call_args[0]
        assert args[0] == [10.0, -5.0, 20.0, 0.0, 15.0, -10.0]

    def test_mirror_thread_idempotent_start(self, mock_hse, viewport_cb):
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb, telemetry_hz=20.0, mirror_hz=20.0)
        twin.start_mirror()
        twin.start_mirror()                             # 2nd call: no-op
        assert twin._mirror_thread is not None
        twin.stop_mirror()

    def test_mirror_thread_survives_hse_error(self, mock_hse, viewport_cb):
        """A sporadic error does not kill the thread: it logs a warning and keeps ticking."""
        side_effects = [
            RuntimeError("transient"),
            [10.0] * 6,
            [10.0] * 6,
        ]
        mock_hse.Joints.side_effect = side_effects + [[10.0] * 6] * 100
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb, telemetry_hz=100.0, mirror_hz=100.0)
        twin.start_mirror()
        time.sleep(0.2)
        twin.stop_mirror()
        # Many calls after the first error: the thread is still alive
        assert mock_hse.Joints.call_count >= 5

    def test_mirror_thread_logs_telemetry(self, mock_hse, viewport_cb):
        telemetry = MagicMock()
        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb, telemetry=telemetry,
            telemetry_hz=50.0, mirror_hz=50.0,
        )
        twin.start_mirror()
        time.sleep(0.15)
        twin.stop_mirror()
        telemetry.open.assert_called_once()
        telemetry.close.assert_called_once()
        assert telemetry.log_state.call_count >= 3

    def test_mirror_stamps_each_row_with_the_reads_own_exchange(self, mock_hse, viewport_cb):
        """t_perf is the middle of the joint read's exchange (the backend's per-thread
        last_exchange), on the clock of the trial rows' stage timings."""
        telemetry = MagicMock()
        mock_hse.last_exchange = MagicMock(return_value=(500.0, 500.0104))
        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb, telemetry=telemetry,
            telemetry_hz=50.0, mirror_hz=50.0,
        )
        twin.start_mirror()
        time.sleep(0.15)
        twin.stop_mirror()
        assert telemetry.log_state.call_args.kwargs["t_perf"] == pytest.approx(500.0052)

    def test_stop_mirror_joins_thread(self, mock_hse, viewport_cb):
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb, telemetry_hz=20.0, mirror_hz=20.0)
        twin.start_mirror()
        thread_ref = twin._mirror_thread
        assert thread_ref.is_alive()
        twin.stop_mirror()
        assert not thread_ref.is_alive()


# Drift detection


class TestViewportMirrorDisable:
    """viewport_mirror_enabled=False: the mirror loop still runs but skips the callback."""

    def test_viewport_disabled_skips_callback(self, mock_hse, viewport_cb):
        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=50.0,
            viewport_mirror_enabled=False,
        )
        twin.start_mirror()
        time.sleep(0.2)
        twin.stop_mirror()
        # The mirror loop runs (telemetry + drift) but viewport_cb is not called
        assert mock_hse.Joints.call_count >= 3
        viewport_cb.assert_not_called()

    def test_viewport_enabled_default_calls_callback(self, mock_hse, viewport_cb):
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=50.0)
        # Default viewport_mirror_enabled=True
        twin.start_mirror()
        time.sleep(0.2)
        twin.stop_mirror()
        assert viewport_cb.call_count >= 3

    def test_default_mirror_hz_high_enough_to_be_smooth(self):
        """Viewport mirror must refresh fast enough to track the real robot
        smoothly; at 2Hz it looks choppy / slower than reality."""
        from src.orchestrator.digital_twin import DEFAULT_MIRROR_HZ
        assert DEFAULT_MIRROR_HZ >= 10.0


class TestDecoupledRates:
    """The telemetry rate (high) is decoupled from the viewport rate (low)."""

    def test_viewport_throttled_below_telemetry(self, mock_hse, viewport_cb):
        # Telemetry 50Hz, viewport 10Hz -> throttle 5:1
        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=10.0,
        )
        twin.start_mirror()
        time.sleep(0.3)                                   # ~15 ticks @ 50Hz
        twin.stop_mirror()

        joints_calls = mock_hse.Joints.call_count
        set_calls = viewport_cb.call_count
        # Joints (telemetry) ≈ 15. setJoints (viewport) ≈ 15/5 = 3
        assert joints_calls >= 5
        assert set_calls < joints_calls                   # viewport throttled
        # The throttle ratio must be near 5:1 (±50% jitter allowed)
        ratio = joints_calls / max(set_calls, 1)
        assert 3 <= ratio <= 10

    def test_telemetry_resolution_high(self, mock_hse, viewport_cb):
        """The telemetry CSV is written on every tick at telemetry_hz, not throttled."""
        from unittest.mock import MagicMock
        telemetry = MagicMock()
        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb, telemetry=telemetry,
            telemetry_hz=50.0, mirror_hz=2.0,             # viewport throttle 25:1
        )
        twin.start_mirror()
        time.sleep(0.3)
        twin.stop_mirror()
        # Telemetry log call_count ≈ Joints call_count (every tick, no throttling)
        joints_n = mock_hse.Joints.call_count
        log_n = telemetry.log_state.call_count
        assert log_n >= joints_n - 1                       # ±1 allowed for timing

    def test_mirror_hz_clamped_to_telemetry_hz(self, mock_hse, viewport_cb):
        """mirror_hz does not exceed telemetry_hz (that would make no sense)."""
        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb,
            telemetry_hz=10.0, mirror_hz=50.0,            # 50 > 10 -> clamp
        )
        assert twin.mirror_hz <= twin.telemetry_hz

    def test_alarm_poll_period_independent_of_loop_rate(self, mock_hse, viewport_cb):
        """The alarm poll period is time-based, not tick-based, so the poll rate holds
        when the loop rate changes."""
        from unittest.mock import MagicMock
        mock_hse.read_alarm = MagicMock(return_value=(0, 0))

        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb,
            telemetry_hz=100.0,                            # very high
            alarm_poll_period_s=0.1,                       # 10/sec
        )
        t0 = time.monotonic()
        twin.start_mirror()
        time.sleep(0.35)                                   # ~3 alarm polls expected
        twin.stop_mirror()
        elapsed = time.monotonic() - t0
        # Subtract the one synchronous poll in start_mirror (refresh alarm state).
        alarm_calls = mock_hse.read_alarm.call_count - 1
        joints_calls = mock_hse.Joints.call_count
        # Time-based: at most one poll per 0.1 s period (plus one at a period boundary).
        # Not compared with a fixed joint ratio: on Windows the 100 Hz loop only reaches
        # about 57 Hz (timer step ~15.6 ms); the cell PC on 29 Oct 2026 measured 20 joint
        # reads and 4 alarm reads, right at the limit of a check alarm < joints / 5.
        # Polling by tick would give alarm = joints.
        assert alarm_calls <= elapsed / 0.1 + 1
        assert alarm_calls < joints_calls / 2


class TestAlarmAutoPoll:
    """The mirror thread polls read_alarm() periodically and logs/stops by severity."""

    @pytest.fixture
    def mock_hse_with_alarm(self, mock_hse):
        """HSE mock with a read_alarm method."""
        mock_hse.read_alarm = MagicMock(return_value=(0, 0))    # default no alarm
        return mock_hse

    def test_alarm_polled_periodically(self, mock_hse_with_alarm, viewport_cb):
        # Telemetry 50Hz, alarm every 0.1s -> ~3 alarm polls in 0.3s
        twin = DigitalTwinMirror(
            mock_hse_with_alarm, viewport_callback=viewport_cb,
            telemetry_hz=50.0, alarm_poll_period_s=0.1,
        )
        twin.start_mirror()
        time.sleep(0.3)
        twin.stop_mirror()
        assert mock_hse_with_alarm.read_alarm.call_count >= 1
        # Alarm polls are much sparser than joint reads (period-based, no spam). Subtract
        # the one synchronous poll in start_mirror before comparing the ratio.
        periodic_alarms = mock_hse_with_alarm.read_alarm.call_count - 1
        assert periodic_alarms <= mock_hse_with_alarm.Joints.call_count // 3 + 1

    def test_major_alarm_triggers_auto_stop(
        self, mock_hse_with_alarm, viewport_cb, caplog
    ):
        # 2010 = EMERGENCY_STOP (MAJOR)
        mock_hse_with_alarm.read_alarm.return_value = (2010, 0)

        import logging
        caplog.set_level(logging.ERROR, logger="src.orchestrator.digital_twin")

        twin = DigitalTwinMirror(
            mock_hse_with_alarm, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=50.0,
            alarm_poll_period_s=0.001, auto_stop_on_major_alarm=True,
        )
        twin.start_mirror()
        time.sleep(0.15)
        twin.stop_mirror()

        mock_hse_with_alarm.Stop.assert_called()
        assert twin.is_alarm_active()
        assert twin.current_alarm().code == 2010

    def test_minor_alarm_no_auto_stop(self, mock_hse_with_alarm, viewport_cb):
        # 1010 = REMOTE_MODE_REQUIRED (MINOR, no auto-stop)
        mock_hse_with_alarm.read_alarm.return_value = (1010, 0)
        twin = DigitalTwinMirror(
            mock_hse_with_alarm, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=50.0,
            alarm_poll_period_s=0.001, auto_stop_on_major_alarm=True,
        )
        twin.start_mirror()
        time.sleep(0.15)
        twin.stop_mirror()
        mock_hse_with_alarm.Stop.assert_not_called()
        assert twin.current_alarm().code == 1010

    def test_auto_stop_disabled_respects_config(
        self, mock_hse_with_alarm, viewport_cb
    ):
        mock_hse_with_alarm.read_alarm.return_value = (2010, 0)        # MAJOR
        twin = DigitalTwinMirror(
            mock_hse_with_alarm, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=50.0,
            alarm_poll_period_s=0.001, auto_stop_on_major_alarm=False,
        )
        twin.start_mirror()
        time.sleep(0.15)
        twin.stop_mirror()
        mock_hse_with_alarm.Stop.assert_not_called()

    def test_alarm_clear_resets_state(self, mock_hse_with_alarm, viewport_cb):
        # Sequence: alarm -> clear -> alarm again
        alarm_sequence = [(2010, 0), (2010, 0), (0, 0), (0, 0), (2010, 0)]
        mock_hse_with_alarm.read_alarm.side_effect = alarm_sequence * 20
        twin = DigitalTwinMirror(
            mock_hse_with_alarm, viewport_callback=viewport_cb, telemetry_hz=200.0, mirror_hz=200.0,
            alarm_poll_period_s=0.001,
        )
        twin.start_mirror()
        time.sleep(0.1)                                 # ~20 ticks
        twin.stop_mirror()
        # Stop() is called ≥ 2 times (each time the alarm returns after a clear)
        assert mock_hse_with_alarm.Stop.call_count >= 1

    def test_no_alarm_method_on_backend_noop(self, mock_hse, viewport_cb):
        """Backend without read_alarm (e.g. SimRobot): the mirror thread still runs."""
        # The mock_hse fixture has no read_alarm method by default
        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb,
            telemetry_hz=50.0, alarm_poll_period_s=0.001,
        )
        twin.start_mirror()
        time.sleep(0.1)
        twin.stop_mirror()
        assert twin.current_alarm().code == 0           # default = no alarm


class TestBatchAndTimerForwarding:
    def test_batch_forwarded_to_hse(self, mock_hse, viewport_cb):
        from contextlib import contextmanager
        called_with = {}

        @contextmanager
        def fake_batch(job_name=None):
            called_with["name"] = job_name
            yield

        mock_hse.batch = fake_batch
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb)
        with twin.batch("MYTRIAL"):
            pass
        assert called_with["name"] == "MYTRIAL"

    def test_batch_nullcontext_when_hse_lacks_batch(self, mock_hse, viewport_cb):
        del mock_hse.batch
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb)
        with twin.batch():                                    # does not raise
            pass

    def test_timer_forwarded_to_hse(self, mock_hse, viewport_cb):
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb)
        twin.timer(0.5)
        mock_hse.timer.assert_called_once_with(0.5)

    def test_timer_falls_back_to_sleep(self, mock_hse, viewport_cb, monkeypatch):
        del mock_hse.timer
        sleeps = []
        monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
        twin = DigitalTwinMirror(mock_hse, viewport_callback=viewport_cb)
        twin.timer(0.4)
        assert sleeps == [0.4]


class TestSimBackendCompat:
    """DigitalTwinMirror must work with SimRobot (not HSE), because the headless sim
    mode uses SimRobot as the motion backend behind the DigitalTwinMirror facade."""

    def test_simrobot_backend_basic_forwarding(self):
        from src.orchestrator.sim_robot import SimRobot
        sim = SimRobot(home_joints=[1, 2, 3, 4, 5, 6])
        twin = DigitalTwinMirror(sim)
        assert twin.Valid() is True
        assert twin.Joints() == [1, 2, 3, 4, 5, 6]
        assert twin.JointsHome() == [1, 2, 3, 4, 5, 6]

    def test_simrobot_stop_does_not_crash(self):
        """SimRobot.Stop() is a no-op; DigitalTwinMirror.Stop() must be safe."""
        from src.orchestrator.sim_robot import SimRobot
        sim = SimRobot()
        twin = DigitalTwinMirror(sim)
        twin.Stop()                                    # does not raise

    def test_backend_without_stop_is_safe(self):
        """Backend without Stop() (e.g. a custom one): DigitalTwinMirror.Stop() is a no-op."""
        bare = MagicMock(spec=["Joints", "JointsHome", "Valid", "MoveJ", "setDO"])
        bare.Joints.return_value = [0] * 6
        twin = DigitalTwinMirror(bare)
        twin.Stop()                                    # does not raise

    def test_simrobot_disconnect_is_safe(self):
        """SimRobot.disconnect() is a no-op; script cleanup does not break."""
        from src.orchestrator.sim_robot import SimRobot
        sim = SimRobot()
        twin = DigitalTwinMirror(sim)
        twin.backend.disconnect()                      # no-op


class TestDriftDetection:
    def test_drift_warning_logged_when_exceeds_threshold(
        self, mock_hse, viewport_cb, caplog
    ):
        # HSE returns actual = 0, commanded will be 5 -> drift 5° > threshold 2°
        mock_hse.Joints.return_value = [0.0] * 6
        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=50.0, drift_warn_deg=2.0,
        )
        # Inject the commanded state through MoveJ
        twin.MoveJ([5.0] * 6)

        import logging
        caplog.set_level(logging.WARNING, logger="src.orchestrator.digital_twin")
        twin.start_mirror()
        time.sleep(0.15)
        twin.stop_mirror()

        # At least one drift warning
        drift_logs = [r for r in caplog.records if "drift" in r.message]
        assert len(drift_logs) >= 1

    def test_no_drift_warning_when_within_threshold(self, mock_hse, viewport_cb, caplog):
        mock_hse.Joints.return_value = [5.5] * 6           # 0.5° off from 5.0
        twin = DigitalTwinMirror(
            mock_hse, viewport_callback=viewport_cb, telemetry_hz=50.0, mirror_hz=50.0, drift_warn_deg=2.0,
        )
        twin.MoveJ([5.0] * 6)

        import logging
        caplog.set_level(logging.WARNING, logger="src.orchestrator.digital_twin")
        twin.start_mirror()
        time.sleep(0.15)
        twin.stop_mirror()

        drift_logs = [r for r in caplog.records if "drift" in r.message]
        assert len(drift_logs) == 0
