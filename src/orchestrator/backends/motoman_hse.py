"""
MotomanHSEBackend: communicates directly with YRC1000 via UDP HSE protocol.

No RoboDK driver, MotoCom32 DLL or ROS 2 / MotoPlus flash is needed; it only requires:
  - YRC1000 with "High-Speed Ethernet Server function" enabled (Maintenance mode)
  - PC on the same subnet as YRC1000

Implemented features:
  - Connect / status / disconnect
  - Joints() reads joint angles in real time and mirrors them to the digital twin
  - setDO(index, value) writes network I/O
  - MoveJ: one direct HSE MOVE (0x8B joint pulses, or 0x8A for a 4x4 BASE pose);
    no job file is written
  - MoveL: a 4x4 BASE pose is a direct HSE MOVE (0x8A) too; a joint target
    becomes an INFORM (.JBI) job
  - batch(): one INFORM job per trial; in ultra-fast mode a P-variable template
    job is uploaded once per trial structure, and each trial only writes its
    P-variables and starts the job
  - INFORM jobs come from inform_codegen.py; upload_job sends them over FTP
    (ftplib), then JOB_SELECT + START run them
  - run_dtwinrun_motion: writes P000-P003 and starts the taught DTWINRUN job

Safety notes:
  - Setup should only be tested with robot in REMOTE mode (key switch on TP)
  - Speed: every MOVE command and INFORM job carries its own speed, and setSpeed is a
    no-op. Joint moves (0x8B, 0x8A MOVJ, and MOVJ in generated jobs) are capped at
    max_speed_pct
  - Stop() sends HOLD_SERVO command for emergency stop (physical E-stop also available)
"""
from __future__ import annotations

import contextlib
import ftplib
import io
import logging
import socket
import os
import struct
import threading
import time
from typing import Any, Iterator

import numpy as np

from .hse_protocol import (
    Command,
    DataType,
    HSEDecodeError,
    POSITION_INSTANCE_R1_CARTESIAN,
    HSEResponse,
    HSERequest,
    Service,
    encode_cartesian_position,
    parse_cartesian_position_response,
    parse_position_response,
    pulse_to_deg,
)
from .inform_codegen import InformJobBuilder, gen_pvar_template_job

logger = logging.getLogger(__name__)

# Default UDP port per Yaskawa HSE Server spec
HSE_PORT_ROBOT = 10040
HSE_PORT_FILE = 10041

# Max stale datagrams to drain while looking for a matching request_id before
# giving up and using the last response (prevents an infinite loop if the peer
# never echoes the expected id).
_MAX_DRAIN = 8


class JobUploadError(RuntimeError):
    """FTP upload of a .JBI was refused because the job cannot be overwritten on the
    controller (it is the currently-SELECTED job, or write-protected). Carries the
    job name so the GUI can offer to rename it. `job_name` excludes the .JBI suffix."""

    def __init__(self, message: str, job_name: str = "") -> None:
        super().__init__(message)
        self.job_name = job_name


class MotionHaltedError(RuntimeError):
    """A motion command (START / direct MOVE) was refused because Stop() latched
    the halt. Cleared by servo_on(). The robot was NOT commanded to move."""


class RobotAlarmError(RuntimeError):
    """A job/move did not complete cleanly: the controller raised an alarm. Carries
    (code, sub_code) so the caller can decode it instead of reporting false success."""

    def __init__(self, code: int, sub_code: int) -> None:
        super().__init__(f"Robot alarm {code}/{sub_code} during motion")
        self.code = int(code)
        self.sub_code = int(sub_code)

# Network I/O range for writable bits (YRC1000):
# 27010-27020 = general purpose network I/O (CIO ladder accessible).
# Purpose for gripper: bind 1 bit here to a physical Y-output via CIO ladder
# on the controller.
NETWORK_IO_BASE = 27010


class MotomanHSEBackend:
    """YRC1000 backend via UDP HSE protocol.

    Duck-typed to match RoboDK Item interface (Joints, MoveJ, setDO, ...)
    so the Orchestrator can call it unchanged.

    Args:
        ip: IP address of the YRC1000.
        port: UDP port (default 10040 for robot commands).
        timeout_s: Socket timeout per request.
        request_id_seed: Starting value of request_id (auto-incremented).
    """

    # Class-level marker: backend supports 4x4 pose input for MoveJ/MoveL
    # (YRC1000 computes IK internally). DigitalTwinMirror checks this flag to
    # distinguish from MagicMock / generic backends; avoids false-positive duck-type detection.
    supports_cartesian_pose: bool = True

    def __init__(
        self,
        ip: str,
        port: int = HSE_PORT_ROBOT,
        timeout_s: float = 2.0,
        request_id_seed: int = 0,
        ftp_user: str = "",
        ftp_pass: str = "",
        ftp_job_dir: str = "/JOB",
        max_speed_pct: float = 20.0,
        job_name_prefix: str = "DTWIN",
        wait_completion_timeout_s: float = 30.0,
        reach_envelope: Any = None,
        tool_no: int = 1,
    ) -> None:
        self.ip = ip
        self.port = port
        self.timeout_s = timeout_s
        self._sock: socket.socket | None = None
        self._request_id = request_id_seed % 256
        self._lock = threading.Lock()       # request_id ++ must be atomic
        # Per-thread record of the exchanges each thread made (_exchanges), so the
        # mirror's polling never touches the orchestrator's timing of a job.
        self._tls = threading.local()
        # Cache for JointsHome, set via config from orchestrator
        self._home_joints: list[float] = [0.0] * 6
        # FTP credentials for job upload (YRC1000 defaults to "" / "")
        self.ftp_user = ftp_user or os.getenv("YRC_FTP_USER", "")
        self.ftp_pass = ftp_pass or os.getenv("YRC_FTP_PASS", "")
        self.ftp_job_dir = ftp_job_dir
        # Safety + naming
        self.max_speed_pct = max_speed_pct

        # Give every Python session its own YRC1000 JOB namespace.
        # This avoids collisions with DTWIN jobs that may still be
        # selected/current on the controller from an earlier run.
        #
        # Example:
        #   DTWIN2609281530280001
        #   DTWIN2609281530280002
        #
        # yy mm dd HH MM SS + 4-digit counter
        _session_tag = time.strftime("%y%m%d%H%M%S")
        _base_prefix = str(job_name_prefix).upper().strip() or "DTWIN"

        # Keep generated INFORM names comfortably below YRC1000 name limits.
        _base_prefix = _base_prefix[:8]

        self.job_name_prefix = f"{_base_prefix}{_session_tag}"
        self._job_counter = 0

        logger.info(
            "JOB name prefix (uploaded jobs only; direct HSE moves write no job): %s",
            self.job_name_prefix,
        )

        self.wait_completion_timeout_s = wait_completion_timeout_s
        # Bounded window for _wait_idle to confirm a started job asserted its
        # Running bit before polling for completion (job_start() returns on the
        # START ack, before the controller's start latency). Must exceed the
        # worst-case START->Running latency; generous because _wait_idle's Phase 1
        # breaks as soon as Running is seen. 0 disables Phase 1 (unit tests only).
        self.start_confirm_timeout_s = 3.0
        # Optional kinematic envelope for a client-side MoveJ_Test.
        self.reach_envelope = reach_envelope
        # TOOL coordinate number; must match TOOL01 configured on teach pendant
        # (TCP offset of gripper). Default = 1 (TOOL01).
        self.tool_no = int(tool_no)
        # Batch state: None = non-batch (each joint MoveL = 1 INFORM upload). Active builder
        # while inside `with backend.batch():`; motion + IO calls accumulated here.
        self._batch_builder: InformJobBuilder | None = None
        self._batch_pos_counter = 0
        self._batch_name = ""
        # Halt latch: Stop() sets it, servo_on() clears it. A batch dispatch
        # (upload+JOB_SELECT+START) checks it so a Stop() that lands mid-batch
        # cannot issue a START after the halt. _halt_lock makes the
        # check-then-START atomic w.r.t. Stop() (the long FTP upload runs outside
        # the lock so Stop() is never blocked behind it).
        self._halted = False
        self._halt_lock = threading.Lock()

        # Ultra-fast P-variable mode state
        self._ultra_fast_mode = False
        self._pvar_template_name = ""        # name of the uploaded template
        self._pvar_template_signature = ""   # trial structure signature ("MMMDMM" etc.)
        # None = not in batch. List = inside batch context (append ops).
        # Record format: ("movj", joints), ("movl", joints), ("dout", value_int),
        # ("timer", seconds_float), collected during batch context.
        self._pvar_batch_buffer: list[tuple[str, Any]] | None = None

    # Lifecycle
    def connect(self) -> None:
        """Open UDP socket. Does not verify with robot; call Joints() to verify."""
        if self._sock is not None:
            logger.debug("HSE socket already open")
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(self.timeout_s)
        self._sock = sock
        logger.info("HSE UDP socket opened (%s:%d, timeout %.1fs)", self.ip, self.port, self.timeout_s)

    def disconnect(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None
            logger.info("HSE UDP socket closed")

    def __del__(self) -> None:
        try:
            self.disconnect()
        except Exception:                       # noqa: BLE001
            pass

    # Helpers
    def _send_request(
        self,
        command: int,
        instance: int = 1,
        attribute: int = 0,
        service: int = Service.GET_ATTRIBUTE_ALL,
        payload: bytes = b"",
    ) -> HSEResponse:
        """Send request, wait for response. Raises on timeout / decode error / status != 0.

        Thread-safe: the entire sendto + recvfrom is wrapped in `self._lock` so
        two concurrent threads cannot swap responses. UDP does not guarantee
        ordering. Without the lock, thread A could send req_id=5 and thread B
        req_id=6; if response B arrived first, A would receive it and see an id
        mismatch.
        """
        if self._sock is None:
            raise RuntimeError("HSE socket not connected; call connect() first")

        with self._lock:
            # Atomic: id increment + send + recv. UDP delivery may still be out-of-order
            # with multi-packet bursts, but since 1 request -> 1 response and the lock
            # only releases after receiving, no other thread can interleave.
            self._request_id = (self._request_id + 1) % 256
            request_id = self._request_id
            req = HSERequest(
                command=command, instance=instance, attribute=attribute,
                service=service, payload=payload, request_id=request_id,
            )
            packet = req.encode()
            t_send = time.perf_counter()
            self._sock.sendto(packet, (self.ip, self.port))

            try:
                raw, _ = self._sock.recvfrom(2048)
            except socket.timeout as e:
                # Flush any datagram that arrives late for this now-abandoned
                # request, so a stale reply can't be mis-read as the answer to
                # the next request (UDP keeps it buffered otherwise).
                self._drain_socket()
                self._exchanges().timeouts += 1
                raise TimeoutError(
                    f"HSE request 0x{command:02X} timeout {self.timeout_s}s: "
                    f"YRC1000 not responding. Check ping + HSE Server function."
                ) from e
            t_recv = time.perf_counter()

        try:
            resp = HSEResponse.decode(raw)
        except HSEDecodeError:
            logger.error("HSE response decode error, raw bytes: %s", raw.hex())
            raise

        rec = self._exchanges()
        rec.last = (t_send, t_recv)
        # request_id is warned on but not enforced: the YRC1000 does not
        # reliably echo it, so discarding mismatches would drop valid replies. The
        # _drain_socket() on the timeout path is the actual stale-datagram guard.
        if resp.request_id != request_id:
            rec.mismatches += 1
            logger.warning(
                "HSE request_id mismatch: sent=%d got=%d", request_id, resp.request_id
            )

        resp.raise_for_status()
        return resp

    def _exchanges(self) -> threading.local:
        """The calling thread's record of its HSE exchanges: last, the
        perf_counter instants just before sendto and just after recvfrom of its
        latest one, taken inside the lock so waiting for another thread's exchange
        does not enter; status, (running, hold, last) of its latest READ_STATUS;
        timeouts and mismatches, counts of timed-out requests and request_id
        mismatches; job, the end of the last job it waited for (_wait_idle)."""
        tls = self.__dict__.get("_tls")
        if tls is None:                          # a backend built without __init__
            tls = self._tls = threading.local()
        if not hasattr(tls, "timeouts"):
            tls.last, tls.status, tls.job = None, None, None
            tls.timeouts = tls.mismatches = 0
        return tls

    def last_exchange(self) -> tuple[float, float] | None:
        """Send and receive instants (perf_counter) of the calling thread's latest
        HSE exchange, or None."""
        return self._exchanges().last

    def last_job_timing(self) -> dict | None:
        """The end of the last job the calling thread waited for, from the status
        reads _wait_idle made, or None. Keys: lo and hi, the send of the last read
        that saw the job running or held and the receipt of the first that saw it
        over, between which Running cleared; end, the middle of those two
        exchanges' midpoints, or None when no bracket could be formed; flags,
        held (a HOLD during the job), race (the read that ended the wait showed a
        hold its follow-up did not, so the job may have resumed), untimed (a read
        of the bracket carried no instants), timeout, mismatch and error (a
        timed-out request, a request_id mismatch, or another failed read during
        the job)."""
        return self._exchanges().job

    def _drain_socket(self) -> None:
        """Discard any datagrams currently buffered on the socket, e.g. a late
        reply to a request that already timed out. Non-blocking, bounded by
        _MAX_DRAIN so a flood can't stall us. Called only on the timeout path so
        the happy path is unchanged."""
        if self._sock is None:
            return
        try:
            self._sock.setblocking(False)
            for _ in range(_MAX_DRAIN):
                try:
                    self._sock.recvfrom(2048)
                except (BlockingIOError, socket.timeout, OSError):
                    break
        finally:
            self._sock.setblocking(True)
            self._sock.settimeout(self.timeout_s)

    # RoboDK Item-like interface
    def Valid(self) -> bool:
        """Heartbeat: attempts ReadStatus. True if socket + controller alive."""
        try:
            self._send_request(Command.READ_STATUS, instance=1)
            return True
        except Exception as e:                  # noqa: BLE001
            logger.warning("HSE Valid() probe fail: %s", e)
            return False

    def Joints(self) -> list[float]:
        """Read current joint angles from YRC1000 (degrees).

        Uses READ_POSITION (0x75) with data_type pulse, then converts to degrees.
        """
        resp = self._send_request(
            Command.READ_POSITION, instance=1,
            service=Service.GET_ATTRIBUTE_ALL,
        )
        parsed = parse_position_response(resp.payload)
        return pulse_to_deg(parsed["joints_raw"])

    def read_cartesian(self) -> dict:
        """Read the tool center point of R1 as the controller reports it (READ-ONLY).

        READ_POSITION (0x75) instance 101: the Cartesian value in the robot BASE
        frame, of the tool whose number the reply carries. Returns the dict of
        `parse_cartesian_position_response` (xyz_mm, rxyz_deg, tool_no, form, ...).
        """
        resp = self._send_request(
            Command.READ_POSITION, instance=POSITION_INSTANCE_R1_CARTESIAN,
            service=Service.GET_ATTRIBUTE_ALL,
        )
        return parse_cartesian_position_response(resp.payload)

    def JointsHome(self) -> list[float]:
        """Home joints, set via config from Orchestrator (cell_layout.yaml)."""
        return list(self._home_joints)

    def set_home_joints(self, joints_deg: list[float]) -> None:
        """Setter for home; called by Orchestrator after init."""
        if len(joints_deg) != 6:
            raise ValueError(f"Home requires 6 joints, got {len(joints_deg)}")
        self._home_joints = list(joints_deg)

    def Parent(self) -> Any:
        """HSE has no concept of a parent frame (unlike RoboDK items)."""
        return None

    # Job upload + execute
    def upload_job(self, job_text: str, job_name: str) -> None:
        """Upload INFORM .JBI text to YRC1000 via FTP.

        YRC1000 runs an FTP server on port 21 (anonymous) by default. File is
        stored in `ftp_job_dir` (default /JOB on YRC1000) so JOB_SELECT can find it.

        Args:
            job_text: INFORM content (rendered from InformJobBuilder).
            job_name: File name (.JBI suffix optional, added automatically).
        """
        filename = job_name if job_name.upper().endswith(".JBI") else f"{job_name}.JBI"
        # Yaskawa INFORM uses Shift-JIS encoding but ASCII-only is safe for both.
        # Normalise line endings to CRLF: the YRC1000 job parser expects CRLF
        # record terminators, but the Run-on-Robot path reads the rendered job via
        # Path.read_text() (universal newlines), which collapses the file's CRLF to
        # LF. An LF-only job transfers OK yet the controller refuses to CLOSE/save
        # it -> "451 Error closing file.--[5130]--". Collapse-then-expand is
        # idempotent for already-CRLF text (the one-off / batch builder paths).
        job_text = (job_text.replace("\r\n", "\n").replace("\r", "\n")
                    .replace("\n", "\r\n"))
        data = job_text.encode("ascii", errors="strict")

        logger.info("FTP upload '%s' (%d bytes) to %s%s",
                    filename, len(data), self.ip, self.ftp_job_dir)
        ftp = ftplib.FTP()
        try:
            ftp.connect(self.ip, 21, timeout=self.timeout_s)
            ftp.login(self.ftp_user, self.ftp_pass)
            ftp.cwd(self.ftp_job_dir)
            # YRC1000 FTP refuses to STOR over an existing file ("503 Bad sequence of
            # commands. Can't overwrite JOB-file"), so delete it first. A 550 (no such
            # file) is expected/fine. The controller will not delete the currently
            # selected job, so if delete is refused, give a clear teach-pendant hint.
            _job = filename[:-4] if filename.upper().endswith(".JBI") else filename
            try:
                ftp.delete(filename)
            except ftplib.error_perm as e:
                if not str(e).strip().startswith("550"):
                    raise JobUploadError(
                        f"Cannot overwrite job '{_job}' on the controller "
                        f"({str(e).strip()}). It is likely the CURRENTLY-SELECTED job: "
                        f"rename the job in the app, or deselect/CANCEL it on the "
                        f"teach pendant, then Run on Robot again.", _job) from e
            try:
                ftp.storbinary(f"STOR {filename}", io.BytesIO(data))
            except ftplib.error_perm as e:
                raise JobUploadError(
                    f"Upload of job '{_job}' refused ({str(e).strip()}). If it is the "
                    f"active job, rename it in the app or deselect it on the teach "
                    f"pendant; also check it is not write-protected.", _job) from e
            except ftplib.error_temp as e:
                # ftplib raises error_temp for every 4xx STOR reply; distinguish:
                msg = str(e).strip()
                if msg.startswith(("451", "450", "452")):
                    # "451 Error closing file.--[5130]--": the controller accepted the
                    # byte transfer but refused to save/close the job. Not a job-
                    # content problem: a byte-exact valid teach-pendant export (e.g.
                    # PP1.JBI) is rejected the same way, so it is controller-side: FTP
                    # account lacks job-WRITE permission, or operation mode / security
                    # level / an edit-lock prohibits saving. Not an overwrite, so no
                    # rename dialog.
                    raise RuntimeError(
                        f"Controller refused to SAVE job '{_job}' ({msg}). The .JBI "
                        f"transferred OK but could not be written. Check on the "
                        f"controller: (1) the FTP account has job WRITE permission "
                        f"(not read-only), (2) job editing is allowed in the current "
                        f"operation mode / security level, (3) the job is not open or "
                        f"edit-locked on the teach pendant.") from e
                # 425/426/other 4xx = data-connection / transfer failure (not a save
                # refusal); report it as a network error so the operator checks the
                # network, not job permissions.
                raise RuntimeError(
                    f"FTP transfer of job '{_job}' failed ({msg}); data-connection / "
                    f"network error, not a controller save-refusal. Check the network "
                    f"link to the controller and retry.") from e
        finally:
            try:
                ftp.quit()
            except Exception:                       # noqa: BLE001
                pass
            try:
                ftp.close()                         # always release the socket even
            except Exception:                       # if quit() failed (broken conn)
                pass                                # noqa: BLE001

    def job_select(self, job_name: str) -> None:
        """JOB_SELECT (0x87): selects the uploaded job as current. Must be called before START.

        Per the Yaskawa HSE spec (Job Selection and Start): command 0x87, instance 1
        (= set executing job), Service 0x02 (Set_Attribute_All), Attribute FIXED 0x00.
        Attribute must be 0x00: the controller rejects attribute 1 with status 0x1F
        / added_status 0xA002 ("Attribute error"), and JOB_SELECT then has no effect.
        """
        name = job_name.upper().removesuffix(".JBI").encode("ascii")
        # Payload: 32-byte job name (null-padded) + 4-byte line number (uint32 LE, 0=top)
        payload = name.ljust(32, b"\x00") + struct.pack("<I", 0)
        self._send_request(
            Command.JOB_SELECT, instance=1, attribute=0,
            service=Service.SET_ATTRIBUTE_ALL, payload=payload,
        )
        logger.debug("JOB_SELECT '%s'", job_name)

    def job_start(self) -> None:
        """START selected JOB only when the real controller is motion-ready."""

        if self._halted:
            raise MotionHaltedError(
                "START refused: motion is halted; servo_on() must be called "
                "after the operator clears the cell."
            )

        status = self.read_controller_status()

        if status.get("running", False):
            raise RuntimeError(
                f"START refused (controller is already running a JOB): {status}"
            )

        if not status.get("remote", False):
            raise RuntimeError(
                f"START refused (YRC1000 is not in REMOTE mode): {status}"
            )

        if status.get("alarm", False):
            raise RuntimeError(
                f"START refused (YRC1000 has an active alarm): {status}"
            )

        if status.get("error", False):
            raise RuntimeError(
                f"START refused (YRC1000 reports controller error): {status}"
            )

        if status.get("hold", False):
            raise RuntimeError(
                f"START refused (YRC1000 HOLD is active): {status}"
            )

        if not status.get("servo", False):
            raise RuntimeError(
                f"START refused (YRC1000 servo is OFF): {status}"
            )

        self._send_request(
            Command.START,
            instance=1,
            attribute=1,
            service=Service.SET_ATTRIBUTE_SINGLE,
            payload=struct.pack("<I", 1),
        )

        logger.info("JOB_START accepted (REMOTE + SERVO ON verified)")

    def servo_on(self) -> None:
        """Enable servo and verify controller status before allowing motion."""
        self._send_request(
            Command.HOLD_SERVO,
            instance=2,
            attribute=1,
            service=Service.SET_ATTRIBUTE_SINGLE,
            payload=struct.pack("<I", 1),   # 1 = servo ON
        )

        deadline = time.monotonic() + 1.5
        last_status = None

        while time.monotonic() < deadline:
            last_status = self.read_controller_status()

            if last_status.get("servo", False):
                with self._halt_lock:
                    self._halted = False

                logger.info(
                    "HSE servo ON verified: mode=%s alarm=%s error=%s hold=%s",
                    last_status.get("mode"),
                    last_status.get("alarm"),
                    last_status.get("error"),
                    last_status.get("hold"),
                )
                return

            time.sleep(0.05)

        raise RuntimeError(
            f"SERVO ON command was sent but controller still reports servo OFF: "
            f"{last_status}"
        )
    def servo_off(self) -> None:
        """Disable servo and verify controller status.

        Used between physical trials so the operator can safely enter the cell.
        """
        # Block every pending START before sending servo OFF.
        with self._halt_lock:
            self._halted = True

        self._send_request(
            Command.HOLD_SERVO,
            instance=2,
            attribute=1,
            service=Service.SET_ATTRIBUTE_SINGLE,
            payload=struct.pack("<I", 2),   # 2 = servo OFF
        )

        deadline = time.monotonic() + 1.5
        last_status = None

        while time.monotonic() < deadline:
            last_status = self.read_controller_status()

            if not last_status.get("servo", True):
                logger.info("HSE servo OFF verified")
                return

            time.sleep(0.05)

        raise RuntimeError(
            f"SERVO OFF command was sent but controller still reports servo ON: "
            f"{last_status}"
        )
    # Direct real-time motion (RoboDK-style, no job upload)
    # move_type instances (per Yaskawa HSE / fs100): 1 = joint absolute,
    # 2 = linear absolute, 3 = linear incremental. speed_class 0 = percent.
    def move_pulse(self, pulses: list[int], speed_pct: float = 5.0,
                   move_type: int = 1, tool_no: int | None = None) -> None:
        """Direct MOVE to an absolute joint pulse target via HSE (0x8B); no FTP/job.
        This is how online jogging works (cf. RoboDK MotomanHSE driver).

        Requires servo ON + REMOTE mode. speed_pct is % of max joint speed.
        SAFETY: real motion; keep speed low and a hand on the E-stop. Payload
        layout follows the FS100 HSE reference (88 bytes).
        """
        if self._halted:
            # Gate the direct (no-job) MOVE path on the halt latch too, matching
            # job_start; otherwise live-jog could keep streaming after a Stop().
            raise MotionHaltedError("MOVE refused: motion halted (call servo_on to resume)")
        if tool_no is None:
            tool_no = self.tool_no
        # SAFETY: reject malformed input; a short pulse list would pad missing
        # axes to encoder-0 and drive them there (big unexpected move).
        if len(pulses) not in (6, 7):
            raise ValueError(
                f"move_pulse needs 6 (or 7 w/ ext axis) pulses, got {len(pulses)}")
        if speed_pct <= 0.0:
            raise ValueError(f"move_pulse speed_pct must be > 0, got {speed_pct}")
        # SAFETY: cap to the configured max on the direct (no-job) path too, as the
        # INFORM codegen path does with max_speed_pct.
        speed_pct = min(float(speed_pct), float(self.max_speed_pct))
        p = list(pulses)[:7] + [0] * (7 - len(pulses))      # pad to 7 axes
        speed = int(max(1, min(10000, round(speed_pct * 100))))  # 0.01% units
        payload = (
            struct.pack("<I", 1)            # robot_no
            + struct.pack("<I", 0)          # station_no
            + struct.pack("<I", 0)          # speed_class = PERCENT
            + struct.pack("<I", speed)      # speed (0.01 %)
            + struct.pack("<7i", *p)        # 7 axis pulses
            + struct.pack("<I", 0)          # reserved
            + struct.pack("<I", int(tool_no))   # tool_no
            + bytes(36)                     # padding -> 88 bytes total
        )
        self._send_request(
            Command.MOVE_PULSE, instance=int(move_type), attribute=1,
            service=Service.SET_ATTRIBUTE_ALL, payload=payload,
        )
        logger.debug("HSE MOVE_PULSE type=%d speed=%.1f%% pulses=%s",
                     move_type, speed_pct, p[:6])

    def move_joints(self, joints_deg: list[float], speed_pct: float = 5.0) -> None:
        """Direct MOVE to absolute joint angles (deg); converts to pulses with
        GP7_PULSE_PER_DEG and calls move_pulse. For real-time joint jog."""
        from .hse_protocol import GP7_JOINT_LIMITS_DEG, GP7_PULSE_PER_DEG
        if len(joints_deg) != len(GP7_PULSE_PER_DEG):
            raise ValueError(
                f"move_joints needs {len(GP7_PULSE_PER_DEG)} angles, got {len(joints_deg)}")
        # SAFETY (defense-in-depth): refuse an out-of-limit absolute target; don't
        # rely solely on GUI slider bounds + the controller's soft-limit alarm.
        for i, (d, (lo, hi)) in enumerate(zip(joints_deg, GP7_JOINT_LIMITS_DEG)):
            if not (lo - 1e-6 <= float(d) <= hi + 1e-6):
                raise ValueError(
                    f"move_joints: axis {i} = {float(d):.2f}° outside GP7 limit "
                    f"[{lo:.0f}, {hi:.0f}]")
        pulses = [int(round(d * r)) for d, r in zip(joints_deg, GP7_PULSE_PER_DEG)]
        self.move_pulse(pulses, speed_pct=speed_pct, move_type=1)

    def read_status_running(self) -> bool:
        """READ_STATUS (0x72): returns True if robot is executing a job."""
        resp = self._send_request(
            Command.READ_STATUS, instance=1,
            service=Service.GET_ATTRIBUTE_ALL,
        )
        # Status Data 1 (low byte) flag layout per Yaskawa HSE spec:
        #   bit0=Step  bit1=1-Cycle  bit2=Continuous  bit3=Running(operating)
        #   bit4=SpeedLimited  bit5=Teach  bit6=Play  bit7=Remote
        # "Running" is bit3 (0x08); 0x02 is the 1-Cycle MODE flag, and reading it
        # would make _wait_idle mis-detect completion. If payload empty -> idle.
        # Verify against the real controller; see Stop()'s caveat.
        p = resp.payload or b""
        running = bool(p[0] & 0x08) if p else False
        rec = self._exchanges()
        # The hold bits of this same reply (Data2 bits 1-3), for timing the job.
        rec.status = (running, bool(p[4] & 0x0E) if len(p) >= 5 else False, rec.last)
        return running

    def read_controller_status(self) -> dict:
        """READ_STATUS (0x72) decoded into operation mode / cycle / servo / alarm.

        Data1 bits: 0 step, 1 1-cycle, 2 auto, 3 running, 4 safeguard, 5 teach,
        6 play, 7 remote.  Data2 bits: 1 hold(PP), 2 hold(ext), 3 hold(cmd),
        4 alarm, 5 error, 6 servo on.  (Verified vs Yaskawa HSE "Controller Status
        Reading" tables.) In REMOTE the controller sets BOTH the play and remote
        bits, so `mode` checks `remote` first.
        """
        resp = self._send_request(
            Command.READ_STATUS, instance=1, service=Service.GET_ATTRIBUTE_ALL)
        p = resp.payload or b""
        d1 = p[0] if len(p) >= 1 else 0
        d2 = p[4] if len(p) >= 5 else 0
        rec = self._exchanges()
        rec.status = (bool(d1 & 0x08), bool(d2 & 0x0E), rec.last)
        remote, play, teach = bool(d1 & 0x80), bool(d1 & 0x40), bool(d1 & 0x20)
        return {
            "data1": d1, "data2": d2,
            "mode": "REMOTE" if remote else ("PLAY" if play else ("TEACH" if teach else "?")),
            "remote": remote, "play": play, "teach": teach,
            "auto": bool(d1 & 0x04), "running": bool(d1 & 0x08),
            "servo": bool(d2 & 0x40), "alarm": bool(d2 & 0x10),
            "error": bool(d2 & 0x20), "hold": bool(d2 & 0x0E),
        }

    # P-variable write (ultra-fast P-variable mode)
    def write_position_var(
        self, p_index: int, joints_deg: list[float],
        tool_no: int = 0, user_frame: int = 0,
    ) -> None:
        """Write P-variable (PULSE form) via HSE; no FTP upload required.

        P-variables (P000-P127) are runtime-mutable position variables. Ultra-fast
        workflow: upload INFORM template using P-vars once; each trial only calls
        WRITE_VAR (~10ms/call) + JOB_START, zero FTP overhead per trial.

        Args:
            p_index: 0-127, P-variable index.
            joints_deg: 6 joint angles (degrees). Converted to pulses via
                GP7_PULSE_PER_DEG ratio.
            tool_no: Tool number (default 0).
            user_frame: User frame number (default 0).
        """
        if not (0 <= p_index <= 127):
            raise ValueError(f"P-variable index 0-127, got {p_index}")
        if len(joints_deg) != 6:
            raise ValueError(f"Expected 6 joints, got {len(joints_deg)}")
        # Validate tool/frame like encode_cartesian_position does; an out-of-range
        # value would pack a wrong TCP/frame for a real move (or struct.error if <0).
        if not (0 <= tool_no <= 63):
            raise ValueError(f"tool_no must be 0-63, got {tool_no}")
        if not (0 <= user_frame <= 63):
            raise ValueError(f"user_frame must be 0-63, got {user_frame}")

        # Convert deg -> pulse (same ratio as INFORM C-variable)
        from .hse_protocol import GP7_PULSE_PER_DEG
        pulses = [int(round(d * r)) for d, r in zip(joints_deg, GP7_PULSE_PER_DEG)]

        # Payload format per WRITE_POSITION_VAR spec:
        #   [0-3]   data_type (0 = PULSE)
        #   [4-7]   form/figure (0 default)
        #   [8-11]  tool_no
        #   [12-15] user_frame
        #   [16-19] extended_form (0)
        #   [20-43] 6 × int32 joint pulses
        #   [44-51] 2 × int32 axis 7-8 (unused for GP7)
        payload = struct.pack(
            "<5I 8i",
            0,                  # PULSE
            0,                  # form
            tool_no,
            user_frame,
            0,                  # extended_form
            *pulses,            # 6 joints
            0, 0,               # axis 7, 8 (unused)
        )
        self._send_request(
            Command.WRITE_POS_VAR, instance=p_index, attribute=0,
            service=Service.SET_ATTRIBUTE_ALL, payload=payload,
        )
        logger.debug("HSE WRITE_POS_VAR P%03d <- %s deg", p_index, joints_deg)

    def write_pose_var(
        self,
        p_index: int,
        T_base: Any,                           # 4x4 numpy in robot BASE frame
        tool_no: int = 0,
        user_frame: int = 0,
        form: int = 0,
        data_type: int = DataType.BASE,
    ) -> None:
        """Write P-variable as Cartesian pose (BASE coordinate) via HSE.

        This path lets YRC1000 compute IK internally (controller's own kinematics)
        instead of on the PC, avoiding DH parameter discrepancies.

        Args:
            p_index: 0-127, P-variable index.
            T_base: 4x4 pose in robot BASE frame (mm). Orchestrator calls
                `world_to_robot_base()` to convert from world frame first.
            tool_no: TCP tool number (1 = gripper TOOL01 configured on TP).
            user_frame: 0 for BASE coordinate.
            form: IK config branch (0 = front + elbow up + no flip default).
            data_type: BASE/ROBOT/USER/TOOL (default BASE).
        """
        from src.orchestrator.frame_convert import matrix_to_xyzrpy_yaskawa

        if not (0 <= p_index <= 127):
            raise ValueError(f"P-variable index 0-127, got {p_index}")

        x, y, z, rx, ry, rz = matrix_to_xyzrpy_yaskawa(T_base)
        payload = encode_cartesian_position(
            x_mm=x, y_mm=y, z_mm=z,
            rx_deg=rx, ry_deg=ry, rz_deg=rz,
            tool_no=tool_no, user_frame=user_frame,
            form=form, data_type=int(data_type),
        )
        self._send_request(
            Command.WRITE_POS_VAR, instance=p_index, attribute=0,
            service=Service.SET_ATTRIBUTE_ALL, payload=payload,
        )
        logger.debug(
            "HSE WRITE_POS_VAR P%03d Cartesian: xyz=(%.1f, %.1f, %.1f)mm "
            "rpy=(%.1f, %.1f, %.1f)deg tool=%d form=%d",
            p_index, x, y, z, rx, ry, rz, tool_no, form,
        )

    def read_alarm(self) -> tuple[int, int]:
        """READ_ALARM (0x70): reads current alarm code + sub-code.

        Returns:
            (code, sub_code). (0, 0) = no alarm.
            Use `alarm_codes.decode_alarm(code)` to translate to name + recovery hint.
        """
        resp = self._send_request(
            Command.READ_ALARM, instance=1,
            service=Service.GET_ATTRIBUTE_ALL,
        )
        # Alarm payload per spec: [0-3] code (uint32 LE), [4-7] sub_code, [8-11] type, ...
        if len(resp.payload) < 8:
            return (0, 0)
        code = struct.unpack("<I", resp.payload[0:4])[0]
        sub_code = struct.unpack("<I", resp.payload[4:8])[0]
        return (int(code), int(sub_code))

    def _raise_if_alarm(self) -> None:
        """Raise RobotAlarmError if the controller currently reports an alarm.
        Best-effort: a READ_ALARM transport error is logged, not raised."""
        try:
            code, sub = self.read_alarm()
        except Exception as e:                      # noqa: BLE001
            logger.warning("READ_ALARM failed during completion check: %s", e)
            return
        if code != 0:
            raise RobotAlarmError(code, sub)

    def _wait_idle(self, timeout_s: float | None = None) -> None:
        """Wait for a started job to complete, then verify it was not alarm-aborted.

        job_start() returns on the START ack, before the controller asserts its
        Running bit, so a status poll landing inside the start latency reads idle
        and we would return while the robot is still moving.

        Guarantee: we never report completion before having confirmed the job ran.
        Phase 1 polls (up to start_confirm_timeout_s) until Running asserts; if it
        never asserts within that window the job did not start (wrong mode / servo
        off / alarm), so raise rather than fall through and falsely report success.
        Phase 2 then waits for Running to clear and checks the alarm state; an
        alarm-aborted job must not be reported as success (the caller would
        otherwise drive the gripper / next move blind). start_confirm_timeout_s
        must exceed the controller's worst-case START->Running latency; the default
        is generous and Phase 1 breaks as soon as Running is seen. Setting it to 0
        skips Phase 1 (unit tests only; no real start latency to cover).

        It also times the job's end (last_job_timing) from the reads it makes
        anyway: Running clears between the last read that saw the job running or
        held (L) and the first whose own reply shows it neither (U). The end is
        taken as the middle of the two exchanges' midpoints, so the poll interval
        and the alarm and HOME reads after U do not run into it. The timing sends
        nothing extra."""
        total = timeout_s or self.wait_completion_timeout_s
        deadline = time.monotonic() + total
        rec = self._exchanges()
        rec.job = None
        counts0 = (rec.timeouts, rec.mismatches)
        in_job = None                       # L: the last read showing Running or a hold
        held = False
        errors = 0                          # failed reads other than timeouts
        # Phase 1: confirm the job actually started (Running asserted).
        confirm = min(self.start_confirm_timeout_s, total)
        if confirm > 0:
            confirm_deadline = time.monotonic() + confirm
            running_seen = False
            while time.monotonic() < confirm_deadline:
                try:
                    rec.status = None
                    running = self.read_status_running()
                    if rec.status is not None and rec.status[1]:
                        held = True                 # a hold inside the start latency
                    if running:
                        in_job = rec.status
                        running_seen = True
                        break                        # started; go wait for it to finish
                except Exception as e:              # noqa: BLE001
                    errors += not isinstance(e, TimeoutError)
                    logger.warning("READ_STATUS error while confirming start: %s", e)
                time.sleep(0.02)
            if not running_seen:
                # Running never asserted within the start window: the job did not
                # start. Do not fall through to Phase 2 (which would read idle and
                # falsely report success while the robot may still be about to move).
                self._raise_if_alarm()
                raise TimeoutError(
                    f"Job did not start (Running not asserted within {confirm:.1f}s); "
                    f"check REMOTE mode / servo ON / teach-pendant alarm.")
        # Phase 2: wait for completion, then verify no alarm aborted the job.
        # HOLD pauses a job without ending it: Running clears while the robot
        # waits mid-job. On 20 Oct 2026 (development session B4, trial 14) the PC
        # took the cycle as over with the robot held at the pick, and the robot
        # finished the job afterwards. While a hold is on, keep waiting for the job
        # to resume and end, or for the timeout.
        held_logged = False
        while time.monotonic() < deadline:
            try:
                rec.status = None
                running = self.read_status_running()
                first = rec.status                   # this read's own reply
                if first is not None and (first[0] or first[1]):
                    in_job, held = first, held or first[1]
                if not running:
                    rec.status = None
                    if self.read_controller_status().get("hold"):
                        if rec.status is not None:
                            in_job = rec.status
                        held = True
                        if not held_logged:
                            logger.warning("Job on HOLD: waiting for it to resume "
                                           "and finish")
                            held_logged = True
                        time.sleep(0.1)
                        continue
                    self._record_job_end(rec, in_job, first, held, counts0, errors)
                    self._raise_if_alarm()
                    return
            except RobotAlarmError:
                raise
            except Exception as e:                  # noqa: BLE001
                errors += not isinstance(e, TimeoutError)
                logger.warning("READ_STATUS error while polling: %s", e)
            time.sleep(0.1)
        self._raise_if_alarm()                       # surface an alarm behind a timeout
        raise TimeoutError(
            f"Job did not complete within {total}s; check teach pendant / alarm."
        )

    @staticmethod
    def _record_job_end(rec, in_job, over, held: bool, counts0: tuple[int, int],
                        errors: int = 0) -> None:
        """Store last_job_timing from L (in_job) and U (over), each (running,
        hold, (t_send, t_recv)) or None. A hold in U's own reply means the wait
        ended on a follow-up read that saw none, so the job may have resumed: no
        end then (race), and the trial is flagged rather than timed. errors counts
        the reads that failed other than by a timeout (error)."""
        flags = ["held"] if held else []
        lo = hi = end = None
        if over is not None and over[1]:
            flags.append("race")
        elif over is None or in_job is None or over[2] is None or in_job[2] is None:
            flags.append("untimed")
        else:
            (ls, lr), (us, ur) = in_job[2], over[2]
            lo, hi, end = ls, ur, 0.25 * (ls + lr + us + ur)
        if rec.timeouts > counts0[0]:
            flags.append("timeout")
        if rec.mismatches > counts0[1]:
            flags.append("mismatch")
        if errors:
            flags.append("error")
        rec.job = {"lo": lo, "hi": hi, "end": end, "flags": flags}

    def _next_job_name(self) -> str:
        self._job_counter += 1
        return f"{self.job_name_prefix}{self._job_counter:04d}"

    # Ultra-fast P-variable mode
    def enable_ultra_fast(self, enabled: bool = True) -> None:
        """Enable/disable ultra-fast mode.

        When True, `batch()` uses P-variables instead of C-variables:
          - First run: upload INFORM template + WRITE_POS_VAR + START
          - Subsequent runs (matching template signature): only WRITE_POS_VAR + START
            (0 FTP roundtrips, ~50ms/trial overhead)

        Template signature = string characterizing trial structure ("MMDMM" = 5
        movj instructions with DOUT in the middle). When signature changes (e.g.
        asymmetric trial), a new template is uploaded.
        """
        self._ultra_fast_mode = bool(enabled)
        logger.info("Ultra-fast P-var mode: %s", "ON" if enabled else "OFF")

    def _build_trial_signature(self) -> tuple[str, list[str], int | None, int | None]:
        """Analyze the batch buffer into signature + motion_kinds + gripper indices.

        Returns: (signature, motion_kinds, close_at, open_at)
            signature: "MMMDMM..." (M=movj, L=movl, D=dout) for template comparison
            motion_kinds: list of movj/movl in P-variable order
            close_at, open_at: P-index at which to insert DOUT ON/OFF
        """
        signature = ""
        motion_kinds: list[str] = []
        close_at: int | None = None
        open_at: int | None = None
        pos_idx = 0
        for op, value in self._pvar_batch_buffer:
            if op == "movj":
                signature += "M"
                motion_kinds.append("movj")
                pos_idx += 1
            elif op == "movl":
                signature += "L"
                motion_kinds.append("movl")
                pos_idx += 1
            elif op == "dout":
                signature += "D" if value else "d"
                # Index of the NEXT motion (not yet added)
                if value and close_at is None:
                    close_at = pos_idx
                elif not value and open_at is None:
                    open_at = pos_idx
            elif op == "timer":
                pass                                 # timer always follows dout, not separated
        return signature, motion_kinds, close_at, open_at

    def _execute_ultra_fast_batch(self) -> None:
        """Render the buffer into a P-var template + WRITE_POS_VARs + JOB_START."""
        if not self._pvar_batch_buffer:
            return
        # SAFETY: skip dispatch if a Stop() halted motion during the batch.
        if self._halted:
            logger.warning("Ultra-fast batch dropped: motion halted (Stop) during batch")
            return

        signature, motion_kinds, close_at, open_at = self._build_trial_signature()
        num_pos = sum(1 for op, _ in self._pvar_batch_buffer if op in ("movj", "movl"))

        # Upload template only when signature changes (first run or different structure).
        if (signature != self._pvar_template_signature
                or not self._pvar_template_name):
            template_name = f"{self.job_name_prefix}TPL"
            text = gen_pvar_template_job(
                name=template_name,
                num_positions=num_pos,
                motion_kinds=motion_kinds,
                gripper_close_at=close_at,
                gripper_open_at=open_at,
                max_speed_pct=self.max_speed_pct,
            )
            self.upload_job(text, template_name)
            self._pvar_template_name = template_name
            self._pvar_template_signature = signature
            logger.info(
                "Ultra-fast template uploaded: '%s' (signature=%s, %d positions)",
                template_name, signature, num_pos,
            )

        # WRITE_POS_VAR for each joint waypoint
        p_idx = 0
        for op, value in self._pvar_batch_buffer:
            if op in ("movj", "movl"):
                # value is joints list[float] degrees
                self.write_position_var(p_idx, value)        # type: ignore[arg-type]
                p_idx += 1
            # dout + timer are already encoded in the template, skip here

        self.job_select(self._pvar_template_name)
        with self._halt_lock:                    # atomic halt re-check vs Stop()
            if self._halted:
                logger.warning("Ultra-fast batch dropped: motion halted before START")
                return
            self.job_start()
        self._wait_idle()

    # Batch mode
    @contextlib.contextmanager
    def batch(self, job_name: str | None = None) -> Iterator[None]:
        """Batch context: accumulates MoveJ/MoveL/setDO/timer into one INFORM job.

        Inside batch:
          - All MoveJ/MoveL/setDO/timer calls append to the builder instead of sending immediately
          - On context exit: render INFORM -> FTP upload -> JOB_SELECT -> START -> wait_idle
          - Reduces overhead from N FTP/JOB_START calls to 1 per trial

        Non-batch (default): each joint MoveL is an independent INFORM job (~200-300ms
        overhead); MoveJ is a direct HSE MOVE.
        Batch: entire pick-and-place trial ~200ms overhead total (5-10x speedup).

        Usage:
            with backend.batch():
                backend.MoveJ(approach_joints)
                backend.MoveL(grasp_joints)
                backend.setDO(1, 1)
                backend.timer(0.3)
                ...
            # Batch auto-executes on context exit

        Raises:
            RuntimeError: Nested batch.
        """
        if self._batch_builder is not None or self._pvar_batch_buffer is not None:
            raise RuntimeError("Nested batch not supported")

        if self._ultra_fast_mode:
            # Ultra-fast path: buffer ops, execute via P-vars
            self._pvar_batch_buffer = []
            try:
                yield
            except Exception:
                self._pvar_batch_buffer = None
                raise
            try:
                self._execute_ultra_fast_batch()
            finally:
                self._pvar_batch_buffer = None
            return

        # Standard batch path: single INFORM upload + execute
        name = job_name or self._next_job_name()
        self._batch_name = name
        self._batch_builder = InformJobBuilder(
            name=name, max_speed_pct=self.max_speed_pct,
        )
        self._batch_pos_counter = 0
        self._batch_builder.comment(f"Auto-gen batch #{self._job_counter}")

        try:
            yield
        except Exception:
            # Exception inside batch: drop builder, do not upload (safe)
            self._batch_builder = None
            raise

        # Snapshot + clear state before uploading (safe if upload accidentally
        # triggers re-entry)
        builder = self._batch_builder
        self._batch_builder = None
        # If batch has no instructions besides a comment, skip upload
        if not builder._positions:
            logger.debug("Batch '%s' empty (no motion), skip upload", name)
            return
        # SAFETY: a Stop() that landed mid-batch latched _halted; do not dispatch a
        # START after a halt (servo is off; this prevents the documented
        # "no commands after hold" invariant from being violated by a racing batch).
        if self._halted:
            logger.warning("Batch '%s' dropped: motion halted (Stop) during batch", name)
            return

        text = builder.render()
        self.upload_job(text, name)              # slow (FTP); intentionally outside the lock
        self.job_select(name)
        # Re-check the halt latch atomically with the START: a Stop() during the
        # (long) upload above latches _halted under _halt_lock, so either we see
        # it here and skip, or job_start runs and a subsequent Stop() servo-OFFs.
        with self._halt_lock:
            if self._halted:
                logger.warning("Batch '%s' dropped: motion halted (Stop) before START", name)
                return
            self.job_start()
        self._wait_idle()

    def _batch_append_motion(self, target: Any, kind: str) -> None:
        """Helper: queue MoveJ/MoveL into the batch builder."""
        joints = self._to_joint_list(target)
        pos_name = f"p{self._batch_pos_counter}"
        self._batch_pos_counter += 1
        self._batch_builder.add_position(pos_name, joints)
        if kind == "movj":
            self._batch_builder.movj(pos_name)
        else:
            self._batch_builder.movl(pos_name)

    # Motion (branched by batch state)
    def _is_pose_4x4(self, target: Any) -> bool:
        """Detect whether target is a 4x4 pose (numpy/list-of-lists)."""
        try:
            arr = target if hasattr(target, "shape") else None
            if arr is not None and getattr(arr, "shape", None) == (4, 4):
                return True
            # list of lists 4x4
            if (isinstance(target, (list, tuple)) and len(target) == 4
                    and all(hasattr(r, "__len__") and len(r) == 4 for r in target)):
                return True
        except Exception:                                # noqa: BLE001
            pass
        return False

    def MoveJ(self, target: Any) -> None:
        """Joint move to target.

        Polymorphic; auto-detects target type:
          - list/tuple of 6 floats: joint angles (degrees), sent as pulse counts
          - 4x4 matrix: Cartesian pose in the BASE frame; the YRC1000 computes
            the IK

        Non-batch: one direct HSE MOVE packet, then wait for the controller to
        assert and clear RUNNING. No job file is written, which saves the
        200-300 ms that an upload + JOB_START costs.
        Batch: appends instruction to batch builder (immediate return).
        Ultra-fast batch (P-variable mode): appends to pvar buffer.
        """
        # Cartesian path (4x4 numpy/list-of-lists)
        if self._is_pose_4x4(target):
            return self._move_pose(target, kind="movj")

        if self._pvar_batch_buffer is not None:
            self._pvar_batch_buffer.append(("movj", self._to_joint_list(target)))
            return
        if self._batch_builder is not None:
            self._batch_append_motion(target, "movj")
            return

        joints = self._to_joint_list(target)
        self.move_joints(
            joints,
            speed_pct=float(self.max_speed_pct),
        )
        self._wait_direct_move_complete()

    def MoveL(self, target: Any) -> None:
        """Linear move; polymorphic like MoveJ (joints or 4x4 Cartesian)."""
        if self._is_pose_4x4(target):
            return self._move_pose(target, kind="movl")

        if self._pvar_batch_buffer is not None:
            self._pvar_batch_buffer.append(("movl", self._to_joint_list(target)))
            return
        if self._batch_builder is not None:
            self._batch_append_motion(target, "movl")
            return

        joints = self._to_joint_list(target)
        job_name = self._next_job_name()
        job_text = (
            InformJobBuilder(name=job_name, max_speed_pct=self.max_speed_pct)
            .add_position("target", joints)
            .comment(f"Auto-gen MoveL #{self._job_counter}")
            .movl("target", speed_mm_s=20.0)
            .render()
        )
        self.upload_job(job_text, job_name)
        self.job_select(job_name)
        self.job_start()
        self._wait_idle()


    def _wait_direct_move_complete(self, timeout_s: float | None = None) -> None:
        # Wait for an HSE direct MOVE (0x8A/0x8B) to actually run and finish.
        total = float(timeout_s or self.wait_completion_timeout_s)
        deadline = time.monotonic() + total
        confirm = min(float(self.start_confirm_timeout_s), total)

        # A non-positive confirm window disables the start check, matching
        # _wait_idle. Unit tests set it to 0 because their mock never asserts
        # RUNNING; real hardware keeps the 3 s default.
        running_seen = confirm <= 0.0
        confirm_deadline = time.monotonic() + confirm

        while not running_seen and time.monotonic() < confirm_deadline:
            st = self.read_controller_status()

            if st["alarm"]:
                self._raise_if_alarm()
                raise RuntimeError("Direct HSE MOVE aborted: controller alarm")
            if st["error"]:
                raise RuntimeError("Direct HSE MOVE aborted: controller ERROR is ON")
            if st["hold"]:
                raise RuntimeError("Direct HSE MOVE aborted: HOLD is ON")
            if not st["servo"]:
                raise RuntimeError("Direct HSE MOVE aborted: SERVO turned OFF")

            if st["running"]:
                running_seen = True
                break
            time.sleep(0.02)

        if not running_seen:
            self._raise_if_alarm()
            raise TimeoutError(
                "Direct HSE MOVE did not assert RUNNING within "
                f"{confirm:.1f}s; refusing to send the next motion."
            )

        while time.monotonic() < deadline:
            st = self.read_controller_status()

            if st["alarm"]:
                self._raise_if_alarm()
                raise RuntimeError("Direct HSE MOVE aborted: controller alarm")
            if st["error"]:
                raise RuntimeError("Direct HSE MOVE aborted: controller ERROR is ON")
            if st["hold"]:
                raise RuntimeError("Direct HSE MOVE aborted: HOLD is ON")
            if not st["servo"]:
                raise RuntimeError("Direct HSE MOVE aborted: SERVO turned OFF")

            if not st["running"]:
                self._raise_if_alarm()
                return

            time.sleep(0.05)

        self._raise_if_alarm()
        raise TimeoutError(
            f"Direct HSE MOVE did not complete within {total:.1f}s"
        )

    def move_cartesian(
        self,
        T_base: Any,
        *,
        move_type: int,
        joint_speed_pct: float | None = None,
        linear_speed_mm_s: float | None = None,
        tool_no: int | None = None,
        form: int = 4,
    ) -> None:
        # Direct Cartesian MOVE via Yaskawa HSE command 0x8A.
        # move_type 1 = link/joint absolute (MOVJ-like)
        # move_type 2 = straight absolute (MOVL-like)
        # No P-variable write, FTP upload, JOB_SELECT or JOB_START is used.
        if self._halted:
            raise MotionHaltedError(
                "MOVE refused - motion halted (call servo_on to resume)"
            )

        if move_type not in (1, 2):
            raise ValueError(f"move_cartesian move_type must be 1 or 2, got {move_type}")

        if tool_no is None:
            tool_no = self.tool_no
        tool_no = int(tool_no)
        if not (0 <= tool_no <= 63):
            raise ValueError(f"tool_no must be 0..63, got {tool_no}")

        st = self.read_controller_status()
        problems = []
        if not st["remote"]:
            problems.append("REMOTE is OFF")
        if not st["servo"]:
            problems.append("SERVO is OFF")
        if st["running"]:
            problems.append("controller is already RUNNING")
        if st["hold"]:
            problems.append("HOLD is ON")
        if st["alarm"]:
            problems.append("ALARM is ON")
        if st["error"]:
            problems.append("ERROR is ON")
        if problems:
            raise RuntimeError(
                "Direct HSE MOVE precheck blocked: " + "; ".join(problems)
            )

        from src.orchestrator.frame_convert import matrix_to_xyzrpy_yaskawa
        x, y, z, rx, ry, rz = matrix_to_xyzrpy_yaskawa(T_base)

        # HSES 0x8A units: XYZ=0.001 mm, angles=0.0001 degree.
        pos = [
            int(round(float(x) * 1000.0)),
            int(round(float(y) * 1000.0)),
            int(round(float(z) * 1000.0)),
            int(round(float(rx) * 10000.0)),
            int(round(float(ry) * 10000.0)),
            int(round(float(rz) * 10000.0)),
            0,
        ]

        if move_type == 1:
            pct = float(
                self.max_speed_pct if joint_speed_pct is None else joint_speed_pct
            )
            pct = min(pct, float(self.max_speed_pct))
            if pct <= 0.0:
                raise ValueError(f"joint speed must be > 0, got {pct}")
            speed_class = 0
            speed = int(round(pct * 100))
            speed_desc = f"{pct:.2f}%"
        else:
            v = 20.0 if linear_speed_mm_s is None else float(linear_speed_mm_s)
            if v <= 0.0:
                raise ValueError(f"linear speed must be > 0, got {v}")
            speed_class = 1
            speed = int(round(v * 10))
            speed_desc = f"{v:.1f} mm/s"

        # BASE coordinate = 16.
        payload = struct.pack(
            "<IIIII7iIIIII",
            1,
            0,
            speed_class,
            speed,
            16,
            *pos,
            0,
            int(form),
            0,
            tool_no,
            0,
        ) + bytes(36)

        self._send_request(
            0x8A,
            instance=int(move_type),
            attribute=1,
            service=Service.SET_ATTRIBUTE_ALL,
            payload=payload,
        )

        logger.info(
            "HSE DIRECT CARTESIAN 0x8A: %s xyz=(%.1f, %.1f, %.1f) "
            "rpy=(%.1f, %.1f, %.1f) speed=%s TOOL%02d",
            "MOVJ" if move_type == 1 else "MOVL",
            x, y, z, rx, ry, rz, speed_desc, tool_no,
        )

    def _move_pose(self, T_base: Any, kind: str) -> None:
        # Cartesian real motion using direct HSE 0x8A; no FTP/JOB files.
        if self._batch_builder is not None or self._pvar_batch_buffer is not None:
            raise NotImplementedError(
                "Direct Cartesian HSE path must run outside batch mode."
            )

        if kind == "movj":
            self.move_cartesian(
                T_base,
                move_type=1,
                joint_speed_pct=float(self.max_speed_pct),
                tool_no=self.tool_no,
            )
        elif kind == "movl":
            self.move_cartesian(
                T_base,
                move_type=2,
                linear_speed_mm_s=20.0,
                tool_no=self.tool_no,
            )
        else:
            raise ValueError(f"Unknown Cartesian move kind: {kind!r}")

        self._wait_direct_move_complete()


    def run_dtwinrun_motion(
        self,
        pick_T_base: Any,
        approach_T_base: Any,
        place_T_base: Any,
        job_name: str = "DTWINRUN",
    ) -> None:
        # Fixed YRC INFORM job using runtime P000-P003 plus taught P004 HOME.
        # P000=P0, P001=P1, P002=P2, P003=P3; P004 HOME is YRC-taught.
        # Runtime performs zero FTP uploads.
        # Gripper close/open and the wait for the carrier-detect sensor are in
        # the taught job, supervised by the PLC; this method sends no I/O.
        self._exchanges().job = None          # no timing left over from a job before
        if self._halted:
            raise MotionHaltedError(
                "DTWINRUN refused - motion halted (call servo_on to resume)"
            )

        st = self.read_controller_status()
        problems = []
        if not st["remote"]:
            problems.append("REMOTE is OFF")
        if not st["servo"]:
            problems.append("SERVO is OFF")
        if st["running"]:
            problems.append("controller already RUNNING")
        if st["hold"]:
            problems.append("HOLD is ON")
        if st["alarm"]:
            problems.append("ALARM is ON")
        if st["error"]:
            problems.append("ERROR is ON")
        if problems:
            raise RuntimeError("DTWINRUN precheck blocked: " + "; ".join(problems))

        # Build P003 = PLACE approach/retreat.
        #
        # P3.X/Y/orientation = P2
        # P3.Z = max(P2.Z + (P1.Z - P0.Z), P1.Z)
        #
        # The approach height of the pick, but never below P1, so the
        # transfer does not descend over a support (place_approach_base).
        import numpy as _np

        _p0_arr = _np.asarray(pick_T_base, dtype=float)
        _p1_arr = _np.asarray(approach_T_base, dtype=float)
        _p2_arr = _np.asarray(place_T_base, dtype=float)

        for _name, _pose in (
            ("P0", _p0_arr),
            ("P1", _p1_arr),
            ("P2", _p2_arr),
        ):
            if _pose.shape != (4, 4):
                raise ValueError(
                    f"{_name} must be a 4x4 pose, got {_pose.shape}"
                )

        _place_dz = float(
            _p1_arr[2, 3] - _p0_arr[2, 3]
        )

        if _place_dz <= 1e-6:
            raise RuntimeError(
                "DTWINRUN P3 refused: expected P1.Z > P0.Z in "
                f"YRC BASE, got dz={_place_dz:.3f} mm"
            )

        # Same X, Y and orientation as P2. Raise only BASE Z.
        from src.orchestrator.frame_convert import place_approach_base
        p3_base = place_approach_base(_p0_arr, _p1_arr, _p2_arr)

        self.write_pose_var(
            p_index=0,
            T_base=pick_T_base,
            tool_no=self.tool_no,
            user_frame=0,
            form=4,
            data_type=DataType.BASE,
        )
        self.write_pose_var(
            p_index=1,
            T_base=approach_T_base,
            tool_no=self.tool_no,
            user_frame=0,
            form=4,
            data_type=DataType.BASE,
        )
        self.write_pose_var(
            p_index=2,
            T_base=place_T_base,
            tool_no=self.tool_no,
            user_frame=0,
            form=4,
            data_type=DataType.BASE,
        )

        self.write_pose_var(
            p_index=3,
            T_base=p3_base,
            tool_no=self.tool_no,
            user_frame=0,
            form=4,
            data_type=DataType.BASE,
        )

        from src.orchestrator.frame_convert import matrix_to_xyzrpy_yaskawa
        p0 = matrix_to_xyzrpy_yaskawa(pick_T_base)
        p1 = matrix_to_xyzrpy_yaskawa(approach_T_base)
        p2 = matrix_to_xyzrpy_yaskawa(place_T_base)
        p3 = matrix_to_xyzrpy_yaskawa(p3_base)

        logger.info(
            "DTWINRUN P-VARS: P000(P0)=(%.1f,%.1f,%.1f) "
            "P001(P1)=(%.1f,%.1f,%.1f) "
            "P002(P2 PLACE)=(%.1f,%.1f,%.1f) "
            "P003(P3 SAFE)=(%.1f,%.1f,%.1f) "
            "P004(HOME)=TAUGHT_ON_YRC "
            "TOOL%02d FORM=4",
            p0[0], p0[1], p0[2],
            p1[0], p1[1], p1[2],
            p2[0], p2[1], p2[2],
            p3[0], p3[1], p3[2],
            int(self.tool_no),
        )

        self.job_select(job_name)
        with self._halt_lock:
            if self._halted:
                raise MotionHaltedError(
                    "DTWINRUN START refused - Stop() latched before START"
                )
            self.job_start()

        logger.info(
            "DTWINRUN STARTED: MOVJ P001 -> MOVL P000 -> TIMER 1.5 "
            "-> MOVL P001 -> MOVJ P003 -> MOVL P002 -> MOVL P003 "
            "-> MOVJ P004(HOME)"
        )
        self._wait_idle()
        logger.info("DTWINRUN COMPLETE")

    def timer(self, seconds: float) -> None:
        """Pause for `seconds`.

        Non-batch: time.sleep; script thread waits.
        Batch: appends INFORM TIMER; robot waits during job execution.
        Ultra-fast (P-variable mode): TIMER baked into template (after DOUT), buffer
        only tracks.
        """
        if self._pvar_batch_buffer is not None:
            self._pvar_batch_buffer.append(("timer", float(seconds)))
            return
        if self._batch_builder is not None:
            self._batch_builder.timer(seconds)
        else:
            time.sleep(seconds)

    @staticmethod
    def _to_joint_list(target: Any) -> list[float]:
        """Convert MoveJ target to list[float] of 6 elements (degrees)."""
        if isinstance(target, (list, tuple)) and len(target) >= 6:
            return [float(j) for j in target[:6]]
        raise NotImplementedError(
            "HSE backend MoveJ/MoveL take joints (list of 6 elements, degrees) or, "
            "outside batch mode, a 4x4 pose in the robot BASE frame."
        )

    def MoveJ_Test(self, j_start: Any, target: Any, *args: Any) -> int:
        """Reachability check via sphere envelope (if provided), does not call YRC1000.

        RoboDK convention: 0 = OK, < 0 = unreachable.

        If `reach_envelope` is set at construction, uses it. Otherwise, returns
        permissive 0; the caller is responsible (the Orchestrator applies its own
        reach envelope and the predictive safety check over the full trajectory).
        """
        if self.reach_envelope is None:
            return 0
        # A 6-element joint list is not a Cartesian point; the sphere envelope would
        # mis-read its first 3 values as XYZ mm. Be permissive for joint targets
        # (their reach is bounded by the joint-limit check); only sphere-check an
        # actual 4x4 pose or 3-vector.
        try:
            if np.asarray(target, dtype=float).shape == (6,):
                return 0
        except Exception:                               # noqa: BLE001
            pass
        return 0 if self.reach_envelope.can_reach(target) else -1

    def SolveIK(self, pose: Any, joints_approx: Any = None) -> Any:
        """HSE has no IK solver. Must be computed client-side (kinematics/pieper_gp7.py)."""
        raise NotImplementedError(
            "IK via HSE: must be computed client-side. See "
            "src/orchestrator/kinematics/pieper_gp7.py."
        )

    # I/O
    def setDO(self, index: int, value: int) -> None:
        """Write digital output to control gripper.

        Non-batch: WRITE_IO command via HSE (sets network I/O bit via CIO ladder).
        Batch: appends DOUT instruction to INFORM job (sets Y-output directly
        when job execution reaches that point).

        Non-batch mapping: index -> bit NETWORK_IO_BASE + (index-1). CIO ladder
        on YRC1000 must route this bit to a physical Y-output.
        """
        if self._pvar_batch_buffer is not None:
            self._pvar_batch_buffer.append(("dout", int(bool(value))))
            return
        if self._batch_builder is not None:
            self._batch_builder.dout(index, bool(value))
            return

        bit_addr = NETWORK_IO_BASE + (index - 1) * 1     # 1 bit/index
        # WRITE_IO command 0x78, service SET_ATTRIBUTE_SINGLE (0x10)
        # Payload: 4-byte uint32 = value (0 or 1)
        payload = struct.pack("<I", 1 if value else 0)
        self._send_request(
            Command.WRITE_IO, instance=bit_addr, attribute=1,
            service=Service.SET_ATTRIBUTE_SINGLE, payload=payload,
        )
        logger.debug("HSE setDO(index=%d -> bit %d) = %d", index, bit_addr, value)

    def set_io(self, bit_addr: int, value: int) -> None:
        """Write 1 network I/O bit via HSE WRITE_IO at an absolute bit address.

        Unlike `setDO(index)` (relative to NETWORK_IO_BASE), `set_io` uses
        an absolute address, required for CC-Link bits (range ~30010+) or
        I/O modules not mapped to the general network range 27010.

        Args:
            bit_addr: Absolute bit address (e.g. 30010 for CC-Link output).
            value: 0 or 1.
        """
        payload = struct.pack("<I", 1 if value else 0)
        self._send_request(
            Command.WRITE_IO, instance=bit_addr, attribute=1,
            service=Service.SET_ATTRIBUTE_SINGLE, payload=payload,
        )
        logger.debug("HSE set_io(bit=%d) = %d", bit_addr, value)

    def read_io(self, bit_addr: int) -> int:
        """Read 1 network I/O bit via HSE READ_IO (cmd 0x78).

        Used to read sensor feedback from PLC via CC-Link bridge:
        - Gripper position sensors (X503 UnClamp, X504 Clamp)
        - Object detect sensor (X505 Carrier)

        Args:
            bit_addr: Absolute bit address. E.g. 30050 for clamp sensor (CC-Link mapped).

        Returns:
            0 or 1. -1 on error.
        """
        try:
            resp = self._send_request(
                Command.READ_IO, instance=bit_addr, attribute=1,
                service=Service.GET_ATTRIBUTE_SINGLE,
            )
            if not resp.payload:
                return -1
            # Payload: 4-byte uint32 = value (0 or 1)
            value = struct.unpack("<I", resp.payload[:4])[0]
            return int(value & 0x01)
        except Exception as e:                              # noqa: BLE001
            logger.warning("read_io(%d) error: %s", bit_addr, e)
            return -1

    def setSpeed(self, linear_mm_s: float, joint_deg_s: float = -1) -> None:
        """No-op: HSE does not control speed directly. Speed is set inside the INFORM job."""
        logger.debug(
            "setSpeed(linear=%.1f, joint=%.1f) - HSE no-op, set in INFORM",
            linear_mm_s, joint_deg_s,
        )

    def Stop(self) -> bool:
        """Emergency stop: turns off servo on YRC1000.

        HOLD_SERVO (0x83), instance 2 = Servo-ON control, data part 1=ON / 2=OFF
        per the Yaskawa HSE spec. Value 0 is not a valid data value: the controller
        rejects it (status != 0), which would make the E-stop a silent no-op, so
        2 = servo OFF is sent. To resume, re-enable servo + reset alarm on the TP.

        SAFETY: this is software stop only; verify the value/instance against the
        actual controller; never rely on it in place of a physical E-stop.
        """
        with self._halt_lock:                     # atomic vs the dispatch re-check
            self._halted = True                   # latch: block any pending START
        try:
            import struct as _struct
            self._send_request(
                Command.HOLD_SERVO, instance=2, attribute=1,
                service=Service.SET_ATTRIBUTE_SINGLE,
                payload=_struct.pack("<I", 2),    # 2 = servo OFF (1 = ON)
            )
            logger.warning("HSE Stop(): servo OFF sent to YRC1000")
            return True
        except Exception as e:                    # noqa: BLE001
            logger.error("HSE Stop() error: %s; use physical E-stop!", e)
            return False     # caller may escalate; never relied on vs physical E-stop
