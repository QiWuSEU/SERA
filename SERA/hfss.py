"""One dedicated AEDT desktop, one private project per evaluation."""
import os
import warnings
from dataclasses import dataclass
from contextlib import contextmanager
from threading import Lock, get_ident
import time
import pythoncom
from win32com.client import Dispatch
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from geometry import VARIABLE_NAMES, FULL_LB, FULL_UB

MODEL = Path(__file__).with_name("CP.aedt")


def executable():
    path = os.environ.get("SERA_AEDT")
    if path:
        return Path(path)
    for key in sorted(os.environ, reverse=True):
        if key.startswith("ANSYSEM_ROOT"):
            exe = Path(os.environ[key]) / "ansysedt.exe"
            if exe.is_file():
                return exe
    raise RuntimeError("Set SERA_AEDT to the full path of ansysedt.exe")


def connect(pid):
    # Bind the calling thread to this exact Desktop, never to the active one.
    rot = pythoncom.GetRunningObjectTable()
    context = pythoncom.CreateBindCtx(0)
    for item in rot:
        try:
            name = item.GetDisplayName(context, None)
        except pythoncom.com_error:
            continue
        if name.startswith("ElectronicsDesktop.") and name.endswith(f":{pid}"):
            desktop = Dispatch(rot.GetObject(item).QueryInterface(pythoncom.IID_IDispatch))
            if int(desktop.GetProcessID()) == pid:
                return desktop
    raise RuntimeError(f"AEDT PID {pid} is not registered")


@contextmanager
def session(work):
    process = subprocess.Popen([str(executable())])
    deadline = time.monotonic() + 120
    while True:
        if process.poll() is not None:
            raise RuntimeError("AEDT exited before registration")
        try:
            desktop = connect(process.pid)
            break
        except (RuntimeError, pythoncom.com_error):
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)
    print(f"AEDT {desktop.GetVersion()} PID {process.pid}", flush=True)
    # Some installations create an empty ProjectN on startup.
    initial = set(desktop.GetProjectList() or ())
    for name in initial:
        p = desktop.SetActiveProject(name)
        if (name.startswith("Project") and name[7:].isdigit()
                and not p.GetTopDesignList()
                and not (Path(p.GetPath() or ".") / (name + ".aedt")).exists()):
            desktop.CloseProject(name)
    baseline = set(desktop.GetProjectList() or ())
    try:
        yield SharedDesktop(process.pid, work, baseline)
    finally:
        if not desktop.GetProjectList():
            desktop.QuitApplication()


def cleanup(folder, root):
    # Only remove the unique scratch directory created for this attempt.
    if folder.resolve().parent != Path(root).resolve() or not folder.name.startswith("cp_"):
        raise RuntimeError(f"Unexpected scratch path: {folder}")
    if (folder / (folder.name + ".aedt.lock")).exists():
        warnings.warn(f"Leaving locked HFSS project in {folder}")
        return
    for delay in (0, .2, .5, 1, 2):
        time.sleep(delay)
        try:
            shutil.rmtree(folder)
            return
        except OSError as exc:
            reason = str(exc)
    warnings.warn(f"Could not remove scratch directory {folder}: {reason}")


class SharedDesktop:
    def __init__(self, pid, work, baseline):
        self.baseline = baseline
        self.owner = get_ident()
        self.pid = pid
        self.work = work
        self.lock = Lock()

    def solve(self, x, check=None):
        x = np.asarray(x, dtype=float)
        if x.shape != FULL_LB.shape or not np.all((FULL_LB <= x) & (x <= FULL_UB)):
            raise ValueError("Invalid antenna dimensions")
        folder = Path(tempfile.mkdtemp(prefix="cp_", dir=self.work)).resolve()
        project = folder / (folder.name + ".aedt")
        try:
            shutil.copyfile(MODEL, project)
            # The session owner already holds a live COM connection.
            if get_ident() == self.owner:
                result = self._evaluate(project, x, check)
            else:
                pythoncom.CoInitialize()
                try:
                    result = self._evaluate(project, x, check)
                finally:
                    pythoncom.CoUninitialize()
        except BaseException as exc:
            cleanup(folder, self.work)
            if isinstance(exc, pythoncom.com_error):
                raise RuntimeError(f"HFSS error in {folder}: {exc}") from exc
            raise
        if check is not None:
            cleanup(folder, self.work)
        else:
            # Transfer ownership to the writer until both CSVs are durable.
            result.scratch = folder
        return result

    def _evaluate(self, project, x, check):
        name = project.stem
        folder = project.parent
        with self.lock:
            desktop = connect(self.pid)
            if name in (desktop.GetProjectList() or ()):
                raise RuntimeError(f"Project name collision: {name}")
        try:
            with self.lock:
                desktop.OpenProject(str(project))
                p = desktop.SetActiveProject(name)
                d = p.SetActiveDesign("Antenna")
            for key, value in zip(VARIABLE_NAMES, x):
                d.SetVariableValue(key, f"{value:.4f}mm")
            reports = d.GetModule("ReportSetup")
            if ("Setup1" not in d.GetModule("AnalysisSetup").GetSetups()
                    or not {"S11", "AR", "Gain"}.issubset(reports.GetAllReportNames())):
                raise RuntimeError(f"Missing HFSS setup or reports in {folder}")
            p.Save()
            if check is not None:
                if d.ValidateDesign() != 1:
                    raise RuntimeError(f"Validation failed in {folder}")
                check.wait(timeout=180)
                try:
                    with self.lock:
                        projects = set(desktop.GetProjectList()) - self.baseline
                        if name not in projects or len(projects) != check.parties:
                            raise RuntimeError(f"Unexpected projects: {projects}")
                        print(self.pid, name, len(projects), flush=True)
                except BaseException:
                    check.abort()
                    raise
                check.wait(timeout=180)
                return
            # Each worker has its own design handle. Only desktop operations serialize.
            d.Analyze("Setup1")
            for report in ("S11", "AR", "Gain"):
                reports.ExportToFile(report, str(folder / (report + ".txt")))
            return read_reports(folder)
        finally:
            with self.lock:
                if name in (desktop.GetProjectList() or ()):
                    desktop.CloseProject(name)
                    if name in (desktop.GetProjectList() or ()):
                        raise RuntimeError(f"Could not close {name}")


@dataclass
class Response:
    samples: np.ndarray
    scratch: Path | None = None

    @property
    def objectives(self):
        _, s11, ar, gain = self.samples.T
        return np.array([s11.max(), ar.max(), -gain.min()])


def read_reports(folder):
    bands = []
    for name in ("S11", "AR", "Gain"):
        report = np.loadtxt(folder / (name + ".txt"), skiprows=7)
        if (report.ndim != 2 or report.shape[0] != 9 or report.shape[1] < 2
                or not np.isfinite(report[:, :2]).all()
                or not np.allclose(report[:, 0], np.arange(23, 32))):
            raise ValueError(f"Invalid {name} report in {folder}")
        bands.append(report[:, 1])
    return Response(np.column_stack((np.arange(23, 32), *bands)))
