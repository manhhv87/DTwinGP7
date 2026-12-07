r"""ftp_bisect_pp1.py: find the cause of the Run-on-Robot "451 Error closing file [5130]".

Run this on the robot PC (same subnet as the YRC1000), after a minimal job has
been confirmed to STOR OK (tools/ftp_write_test.py -> STOR: OK).

It STORs several controlled variants of the job PP1.JBI (examples/jobs/, or --jbi)
and reports which ones the controller saves and which it rejects with 451. Each
variant changes exactly one thing against the others, so the PASS/FAIL pattern
shows the cause in a single run on hardware.

Background
----------
A minimal CRLF job (A0) that saves shows that the controller accepts job writes, so
a 451 on PP1 comes from its content or from the way it is uploaded. Real
teach-pendant .JBI files use CRLF. A YRC1000 that expects CRLF record terminators
accepts an LF-only transfer but fails to close/save the job, which gives exactly
"451 Error closing file.--[5130]--". The Run-on-Robot path of the app reads the
rendered job with Path.read_text(), whose universal-newline mode turns CRLF into
LF; motoman_hse.upload_job turns it back into CRLF before STOR. This tool STORs
the bytes as given, so T1 (CRLF) against T2 (LF) tests the line endings directly.

Variants (all STOR'd under throwaway names and deleted afterwards; the optional
real-name test is off by default and does not delete afterwards):
  A0  ZZTEST01, CRLF                  sanity anchor  (expect: OK, as in ftp_write_test.py)
  T1  PP1 exact on-disk bytes, CRLF   PP1 content as a real pendant file (CRLF)
  T2  PP1 content, LF-only            the text as Path.read_text() returns it
  T3  PP1 content minus FOLDERNAME    isolates the ///FOLDERNAME FOLDER001 line
  T4  PP1 exact bytes under name PP1  isolates name/selection/edit-lock (--real-name)

The variants assume a CRLF file, as the pendant exports it. The copy in examples/jobs/
is stored with LF line endings, so T1, T2 and T3 coincide for it: pass the pendant's
own PP1.JBI with --jbi.

Reading the result (printed at the end):
  A0 ok, T1 ok, T2 FAIL          -> line endings: the controller needs CRLF.
                                    upload_job sends CRLF; any other upload path
                                    must too.
  A0 ok, T1 FAIL, T3 ok          -> FOLDERNAME: upload without ///FOLDERNAME, or
                                    create the folder on the controller first.
  A0 ok, T1 ok, (T4 FAIL)        -> name/selection/edit-lock on PP1: deselect it
                                    on the teach pendant, then retry.
  A0 ok, T1 ok, T2 ok, T3 ok     -> PP1 saves in every form tested: the 451 does
                                    not come from its content.
  A0 FAIL                        -> the controller refuses every job write: check
                                    the FTP account write permission / operation
                                    mode / edit-lock.

Usage (defaults: example IP 192.168.1.100, the Yaskawa default FTP login, /JOB):
    python tools/ftp_bisect_pp1.py
    python tools/ftp_bisect_pp1.py 192.168.1.100 rcmaster 9999999999999999 /JOB
    python tools/ftp_bisect_pp1.py --real-name          # also test under name PP1
    python tools/ftp_bisect_pp1.py --jbi C:\path\to\PP1.JBI
"""
from __future__ import annotations

import ftplib
import io
import sys
from pathlib import Path

# Argument parsing (flags first, then positional, like ftp_write_test.py)
_argv = sys.argv[1:]
TEST_REAL_NAME = "--real-name" in _argv
_argv = [a for a in _argv if a != "--real-name"]
_jbi_override = ""
if "--jbi" in _argv:
    i = _argv.index("--jbi")
    _jbi_override = _argv[i + 1] if i + 1 < len(_argv) else ""
    del _argv[i:i + 2]

IP = _argv[0] if len(_argv) > 0 else "192.168.1.100"
USER = _argv[1] if len(_argv) > 1 else "rcmaster"
PW = _argv[2] if len(_argv) > 2 else "9999999999999999"
JOBDIR = _argv[3] if len(_argv) > 3 else "/JOB"

# Locate PP1.JBI (default: relative to the repo of this script)
if _jbi_override:
    PP1_PATH = Path(_jbi_override)
else:
    PP1_PATH = Path(__file__).resolve().parent.parent / "examples" / "jobs" / "PP1.JBI"

# A0: the minimal CRLF job of ftp_write_test.py.
ZZTEST01_CRLF = (
    "/JOB\r\n//NAME ZZTEST01\r\n//POS\r\n///NPOS 0,0,0,1,0,0\r\n///TOOL 0\r\n"
    "///POSTYPE PULSE\r\n///PULSE\r\nP00000=0,0,0,0,0,0\r\n//INST\r\n"
    "///DATE 2026/01/01 00:00\r\n///ATTR SC,RW\r\n///GROUP1 RB1\r\nNOP\r\n"
    "MOVJ P000 VJ=5.00\r\nEND\r\n"
).encode("ascii")


def to_lf(data: bytes) -> bytes:
    """Collapse CRLF/CR to LF, as Path.read_text() does on read."""
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def strip_foldername(crlf: bytes) -> bytes:
    """Remove any ///FOLDERNAME line, preserving CRLF framing."""
    parts = crlf.split(b"\r\n")
    kept = [ln for ln in parts if not ln.startswith(b"///FOLDERNAME")]
    return b"\r\n".join(kept)


def crlf_summary(data: bytes) -> str:
    cr = data.count(b"\r")
    lf = data.count(b"\n")
    crlf = data.count(b"\r\n")
    kind = "CRLF" if crlf and cr == lf == crlf else ("LF-only" if cr == 0 and lf else "MIXED")
    return f"{len(data)}B {kind} (CR={cr} LF={lf} CRLF={crlf})"


def stor_variant(ftp_factory, name: str, data: bytes, cleanup: bool) -> str:
    """Run motoman_hse.upload_job's FTP sequence (DELE, then STOR) for one variant,
    but send the bytes as given, without its CRLF conversion.

    Returns one of: 'OK', '451:<msg>', '4xx:<msg>', '5xx:<msg>', 'ERR:<msg>'.
    """
    filename = f"{name}.JBI"
    ftp = ftp_factory()
    try:
        ftp.connect(IP, 21, timeout=5.0)
        ftp.login(USER, PW)
        ftp.cwd(JOBDIR)
    except Exception as e:                                   # noqa: BLE001
        return f"ERR:connect/login/cwd {e!r}"

    # DELE before STOR (550 = not found is fine), then STOR, as in upload_job.
    try:
        ftp.delete(filename)
    except ftplib.error_perm as e:
        if not str(e).strip().startswith("550"):
            try:
                ftp.quit()
            except Exception:                                # noqa: BLE001
                pass
            return f"5xx:DELE-refused {str(e).strip()}"      # selected/locked job
    except Exception:                                        # noqa: BLE001
        pass

    verdict = "OK"
    try:
        ftp.storbinary(f"STOR {filename}", io.BytesIO(data))
    except ftplib.error_temp as e:                           # 4xx, e.g. 451
        msg = str(e).strip()
        verdict = (f"451:{msg}" if msg.startswith(("451", "450", "452"))
                   else f"4xx:{msg}")
    except ftplib.error_perm as e:                           # 5xx
        verdict = f"5xx:{str(e).strip()}"
    except Exception as e:                                   # noqa: BLE001
        verdict = f"ERR:{e!r}"

    if cleanup and verdict == "OK":
        try:
            ftp.delete(filename)
        except Exception:                                    # noqa: BLE001
            pass
    try:
        ftp.quit()
    except Exception:                                        # noqa: BLE001
        pass
    return verdict


def main() -> int:
    print(f"FTP bisect  {USER}@{IP}{JOBDIR}\n")
    if not PP1_PATH.exists():
        print(f"FAIL: cannot find PP1.JBI at {PP1_PATH}\n"
              f"      pass it explicitly:  python tools/ftp_bisect_pp1.py --jbi <path>")
        return 1

    pp1_crlf = PP1_PATH.read_bytes()                         # exact on-disk bytes
    print(f"source PP1.JBI : {PP1_PATH}\n               : {crlf_summary(pp1_crlf)}\n")

    variants = [
        ("A0", "ZZTEST01", ZZTEST01_CRLF, True,
         "minimal job, CRLF (sanity anchor)"),
        ("T1", "ZZBIS1", pp1_crlf, True,
         "PP1 exact bytes, CRLF"),
        ("T2", "ZZBIS2", to_lf(pp1_crlf), True,
         "PP1 content, LF-only (as read_text returns it)"),
        ("T3", "ZZBIS3", strip_foldername(pp1_crlf), True,
         "PP1 content minus ///FOLDERNAME, CRLF"),
    ]
    if TEST_REAL_NAME:
        variants.append(
            ("T4", "PP1", pp1_crlf, False,
             "PP1 exact bytes, CRLF, REAL name PP1 (left on controller)"))

    results: dict[str, str] = {}
    print(f"{'id':<3} {'name':<9} {'bytes/kind':<28} desc")
    print("-" * 78)
    for vid, name, data, cleanup, desc in variants:
        print(f"{vid:<3} {name:<9} {crlf_summary(data):<28} {desc}")
        results[vid] = stor_variant(ftplib.FTP, name, data, cleanup)
    print()

    print("=== RESULTS ===")
    for vid, name, *_ in variants:
        r = results[vid]
        tag = "PASS" if r == "OK" else "FAIL"
        print(f"  {vid}  {name:<9} {tag:<4} {('' if r == 'OK' else r)}")
    print()

    def ok(v: str) -> bool:
        return results.get(v) == "OK"

    print("=== VERDICT ===")
    if not ok("A0"):
        print("A0 (minimal CRLF) FAILED: the controller refuses every job write.")
        print("=> Controller side: FTP account job write permission / operation mode /")
        print("   security level / edit-lock. Re-run tools/ftp_write_test.py to confirm.")
    elif ok("T1") and not ok("T2"):
        print("ROOT CAUSE: line endings. PP1 saves as CRLF (T1 PASS) but fails as")
        print("    LF-only (T2 FAIL): the controller needs CRLF record terminators.")
        print("    motoman_hse.upload_job converts every job to CRLF before STOR. Any")
        print("    other upload path must send CRLF too: send the bytes of the file")
        print("    (read_bytes()), or read it with read_text(newline='') to keep its")
        print("    line endings.")
    elif not ok("T1") and ok("T3"):
        print("ROOT CAUSE: ///FOLDERNAME. PP1 with the folder tag fails (T1) but saves")
        print("    once the tag is removed (T3). Upload the job without the")
        print("    ///FOLDERNAME line, or create/enter the folder on the controller")
        print("    before STOR.")
    elif ok("T1") and TEST_REAL_NAME and not ok("T4"):
        print("ROOT CAUSE: name / selection / edit-lock on PP1. The content saves under a")
        print("    throwaway name (T1) but not under the real name PP1 (T4). Deselect/CANCEL")
        print("    PP1 on the teach pendant (and clear any edit-lock), then retry.")
    elif ok("T1") and ok("T2") and ok("T3"):
        print("PP1 content saves in every form tested (incl. LF-only), so a 451 does not")
        print("come from the job content. Try Run-on-Robot; if --real-name was off, re-run")
        print("with --real-name to rule out the name lock.")
    else:
        print("Mixed result: see the table above and note the exact 451 text.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
