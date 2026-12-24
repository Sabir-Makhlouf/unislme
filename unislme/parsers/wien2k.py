"""Native semantic parser for WIEN2k optics output.

Reads ``*.epsilon`` (OPTIC -> JOINT -> KRAM) and the paired metadata files
``*.scf``, ``*.energy``, ``*.struct``, ``*.inop`` and ``*.inkram``.

File names are NEVER hard-coded: every folder is scanned for ``*.epsilon``
(``run.epsilon``, ``<case>.epsilon``, ...) and the paired files are matched
by the same case stem, falling back to the unique file with that extension.

The parser returns the *raw* numbers exactly as written by WIEN2k; all
cleaning (sorting, NaN removal, clipping) is done transparently and reported
by :func:`unislme.core.validator.validate_optical_data`.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PAIRED_EXTENSIONS = ("scf", "energy", "struct", "inop", "inkram")
_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"
RY_TO_EV = 13.605693122994


# --------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------
def discover_wien2k_files(folder: str | Path) -> dict[str, Path | None]:
    """Auto-discover ``*.epsilon`` and its paired WIEN2k files in *folder*."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"WIEN2k folder not found: {folder}")
    eps_files = sorted(p for p in folder.glob("*.epsilon") if p.is_file())
    if not eps_files:
        raise FileNotFoundError(
            f"No '*.epsilon' file found in {folder} (run optic/joint/kram first)."
        )
    if len(eps_files) > 1:
        scf_stems = {p.stem for p in folder.glob("*.scf")}
        preferred = [p for p in eps_files if p.stem in scf_stems]
        chosen = (preferred or eps_files)[0]
        warnings.warn(
            f"{folder}: several *.epsilon files {[p.name for p in eps_files]}; "
            f"using '{chosen.name}'.",
            stacklevel=2,
        )
    else:
        chosen = eps_files[0]
    case = chosen.stem
    out: dict[str, Path | None] = {"epsilon": chosen}
    for ext in PAIRED_EXTENSIONS:
        same = folder / f"{case}.{ext}"
        if same.is_file():
            out[ext] = same
            continue
        cands = sorted(p for p in folder.glob(f"*.{ext}") if p.is_file())
        out[ext] = cands[0] if len(cands) == 1 else None
    return out


# --------------------------------------------------------------------------
# *.epsilon
# --------------------------------------------------------------------------
@dataclass
class Wien2kEpsilon:
    path: Path
    case: str
    energy: np.ndarray
    eps_real: dict[str, np.ndarray]
    eps_imag: dict[str, np.ndarray]
    components_in_file: list[str]
    header: dict = field(default_factory=dict)
    n_bad_lines: int = 0

    @property
    def n_components(self) -> int:
        return len(self.components_in_file)

    def tensor(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Diagonal tensor (xx, yy, zz) using WIEN2k symmetry conventions.

        1 component (cubic)       : xx = yy = zz
        2 components (tetra/hex)  : xx, zz  ->  yy = xx
        3 components (orthorhombic): xx, yy, zz
        """
        c = self.components_in_file
        get = lambda k: (self.eps_real[k], self.eps_imag[k])  # noqa: E731
        diag = [k for k in c if k in ("xx", "yy", "zz")]
        if len(diag) == 0:
            raise ValueError(f"{self.path}: no diagonal components in {c}")
        xx = get("xx") if "xx" in diag else get(diag[0])
        zz = get("zz") if "zz" in diag else xx
        yy = get("yy") if "yy" in diag else xx
        return {"xx": xx, "yy": yy, "zz": zz}

    def isotropic(self) -> tuple[np.ndarray, np.ndarray]:
        t = self.tensor()
        e1 = (t["xx"][0] + t["yy"][0] + t["zz"][0]) / 3.0
        e2 = (t["xx"][1] + t["yy"][1] + t["zz"][1]) / 3.0
        return e1, e2

    def direction(self, comp: str) -> tuple[np.ndarray, np.ndarray]:
        if comp == "iso":
            return self.isotropic()
        return self.tensor()[comp]


def _parse_epsilon_header(lines: list[str]) -> dict:
    h: dict = {
        "gamma_ev": None,
        "energy_shift_ev": None,
        "intraband_added": False,
        "wp_ev": None,
        "drude_gamma_ev": None,
        "columns": [],
        "energy_unit": None,
        "raw": [ln.rstrip() for ln in lines],
    }
    for ln in lines:
        low = ln.lower()
        m = re.search(r"gamma\s*=\s*(" + _FLOAT + ")", ln)
        if m and "lorentzian" in low:
            h["gamma_ev"] = float(m.group(1))
        elif m and h["intraband_added"]:
            h["drude_gamma_ev"] = float(m.group(1))
        m = re.search(r"shifted by\s*(" + _FLOAT + ")", ln)
        if m:
            h["energy_shift_ev"] = float(m.group(1))
        if "intraband contributions added" in low and "no intraband" not in low:
            h["intraband_added"] = True
            m = re.search(r"w_p\s*=\s*(" + _FLOAT + ")", ln)
            if m:
                h["wp_ev"] = float(m.group(1))
        if "energy" in low and ("eps" in low or "re_" in low):
            m = re.search(r"\[([^\]]+)\]", ln)
            if m:
                h["energy_unit"] = m.group(1).strip()
            h["columns"] = re.findall(r"(?:Re|Im)_eps_\w+", ln)
    return h


def parse_epsilon(path: str | Path) -> Wien2kEpsilon:
    """Parse a WIEN2k ``*.epsilon`` file (1, 2, 3 or more tensor components)."""
    path = Path(path)
    header_lines: list[str] = []
    rows: list[list[float]] = []
    bad = 0
    with path.open("r", errors="replace") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#"):
                header_lines.append(ln)
                continue
            try:
                rows.append([float(t.replace("D", "E").replace("d", "e")) for t in s.split()])
            except ValueError:
                bad += 1
    if not rows:
        raise ValueError(f"{path}: no numeric data rows")
    ncol = max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
    good = [r for r in rows if len(r) == ncol]
    bad += len(rows) - len(good)
    data = np.array(good, dtype=float)
    if (ncol - 1) % 2 != 0 or ncol < 3:
        raise ValueError(f"{path}: unexpected column count {ncol}")
    ncomp = (ncol - 1) // 2
    header = _parse_epsilon_header(header_lines)
    labels: list[str] = []
    for cname in header["columns"][0::2]:
        labels.append(cname.split("_eps_")[-1].lower())
    if len(labels) != ncomp:
        labels = {1: ["xx"], 2: ["xx", "zz"], 3: ["xx", "yy", "zz"]}.get(
            ncomp, [f"c{i}" for i in range(ncomp)]
        )
    header["n_columns"] = ncol
    eps_r = {lab: data[:, 1 + 2 * i].copy() for i, lab in enumerate(labels)}
    eps_i = {lab: data[:, 2 + 2 * i].copy() for i, lab in enumerate(labels)}
    return Wien2kEpsilon(path, path.stem, data[:, 0].copy(), eps_r, eps_i, labels, header, bad)


# --------------------------------------------------------------------------
# metadata files
# --------------------------------------------------------------------------
def _last(pattern: str, text: str, group: int = 1):
    found = re.findall(pattern, text, flags=re.MULTILINE)
    if not found:
        return None
    v = found[-1]
    return v[group - 1] if isinstance(v, tuple) else v


def parse_scf(path: str | Path) -> dict:
    text = Path(path).read_text(errors="replace")
    out: dict = {"path": str(path)}
    g = _last(r"^:GAP.*?=\s*(" + _FLOAT + r")\s*eV", text)
    out["gap_ev"] = float(g) if g is not None else None
    out["is_metal_flag"] = bool(re.search(r"^:GAP.*\(metal\)", text, flags=re.MULTILINE))
    r = _last(r"^:RKM.*?RKM=\s*(" + _FLOAT + ")", text)
    out["rkm"] = float(r) if r else None
    fer = _last(r"^:FER.*?=\s*(" + _FLOAT + ")", text)
    out["fermi_ry"] = float(fer) if fer else None
    ene = _last(r"^:ENE.*?=\s*(" + _FLOAT + ")", text)
    out["total_energy_ry"] = float(ene) if ene else None
    kpt = _last(r"^:KPT.*?K-POINTS:\s*(\d+)", text)
    out["n_kpoints_scf"] = int(kpt) if kpt else None
    ite = _last(r"^:ITE(\d+)", text)
    out["n_iterations"] = int(ite) if ite else None
    pot = _last(r"^:POT\s*:\s*POTENTIAL OPTION\s*(.*)$", text)
    out["potential"] = pot.strip() if pot else None
    if pot:
        out["functional_detected"] = (
            "TB-mBJ" if "MBJ" in pot.upper() else
            "PBE" if "PBE" in pot.upper() and "SOL" not in pot.upper() else
            "LDA" if "LDA" in pot.upper() else pot.strip()
        )
    gm = _last(r"^:GMA.*?CUT-OFF\s*(" + _FLOAT + ")", text)
    out["gmax"] = float(gm) if gm else None
    out["soc_detected"] = bool(re.search(r"^:SO[CM]|LAPWSO|spin-orbit", text, flags=re.MULTILINE | re.I))
    return out


def parse_energy(path: str | Path) -> dict:
    """Count k-points / bands in ``*.energy`` (k-point header lines)."""
    nk, nbands = 0, []
    kline = re.compile(rf"^\s*{_FLOAT}\s*{_FLOAT}\s*{_FLOAT}\s+\S+\s+(\d+)\s+(\d+)\s+{_FLOAT}\s*$")
    with Path(path).open(errors="replace") as f:
        for ln in f:
            m = kline.match(ln)
            if m:
                nk += 1
                nbands.append(int(m.group(2)))
    return {"path": str(path), "n_kpoints": nk,
            "n_bands_min": min(nbands) if nbands else None,
            "n_bands_max": max(nbands) if nbands else None}


def parse_struct(path: str | Path) -> dict:
    lines = Path(path).read_text(errors="replace").splitlines()
    out: dict = {"path": str(path), "title": lines[0].strip() if lines else ""}
    if len(lines) > 1:
        m = re.search(r"^(\S+)\s+LATTICE,NONEQUIV\.ATOMS:?\s*(\d+)\s*(\d+)?\s*(\S+)?", lines[1])
        if m:
            out["lattice"] = m.group(1)
            out["n_nonequiv_atoms"] = int(m.group(2))
            out["space_group_number"] = int(m.group(3)) if m.group(3) else None
            out["space_group"] = m.group(4)
    for ln in lines[2:5]:
        nums = re.findall(_FLOAT, ln)
        if len(nums) >= 6:
            out["lattice_abc_bohr"] = [float(x) for x in nums[:3]]
            out["angles_deg"] = [float(x) for x in nums[3:6]]
            break
    return out


def parse_inop(path: str | Path) -> dict:
    lines = [ln for ln in Path(path).read_text(errors="replace").splitlines()]
    out: dict = {"path": str(path)}
    try:
        t = lines[1].split()
        out["emin_ry"], out["emax_ry"] = float(t[0]), float(t[1])
        ncol = int(lines[2].split()[0])
        out["n_choices"] = ncol
        out["choices"] = [lines[3 + i].split(None, 1)[1].strip() if len(lines[3 + i].split()) > 1
                          else lines[3 + i].strip() for i in range(ncol)]
    except (IndexError, ValueError):
        out["parse_error"] = True
    return out


def parse_inkram(path: str | Path) -> dict:
    lines = Path(path).read_text(errors="replace").splitlines()
    out: dict = {"path": str(path)}
    try:
        out["gamma_ev"] = float(lines[0].split()[0])
        out["energy_shift_ev"] = float(lines[1].split()[0])
        out["intraband"] = int(lines[2].split()[0]) == 1
        out["wp_ev"] = float(lines[3].split()[0])
        out["drude_gamma_ev"] = float(lines[4].split()[0])
    except (IndexError, ValueError):
        out["parse_error"] = True
    return out


# --------------------------------------------------------------------------
# folder loader
# --------------------------------------------------------------------------
@dataclass
class Wien2kCalculation:
    folder: Path
    files: dict
    epsilon: Wien2kEpsilon
    scf: dict | None = None
    energy: dict | None = None
    struct: dict | None = None
    inop: dict | None = None
    inkram: dict | None = None
    cross_checks: list = field(default_factory=list)

    @property
    def case(self) -> str:
        return self.epsilon.case


def _cross_check(calc: Wien2kCalculation) -> list[dict]:
    chk: list[dict] = []
    h = calc.epsilon.header

    def add(name, a, b, tol):
        ok = None if (a is None or b is None) else abs(float(a) - float(b)) <= tol
        chk.append({"check": name, "epsilon_header": a, "input_file": b, "consistent": ok})

    if calc.inkram:
        add("broadening gamma [eV] (epsilon vs inkram)", h.get("gamma_ev"), calc.inkram.get("gamma_ev"), 1e-3)
        add("energy shift [eV] (epsilon vs inkram)", h.get("energy_shift_ev"), calc.inkram.get("energy_shift_ev"), 1e-3)
        ib = calc.inkram.get("intraband")
        chk.append({"check": "intraband flag (epsilon vs inkram)", "epsilon_header": h.get("intraband_added"),
                    "input_file": ib, "consistent": None if ib is None else bool(ib) == bool(h.get("intraband_added"))})
        if h.get("intraband_added"):
            add("plasma frequency w_p [eV] (epsilon vs inkram)", h.get("wp_ev"), calc.inkram.get("wp_ev"), 1e-2)
    if calc.inop:
        n_in = calc.inop.get("n_choices")
        chk.append({"check": "tensor components (epsilon vs inop)", "epsilon_header": calc.epsilon.n_components,
                    "input_file": n_in, "consistent": None if n_in is None else n_in == calc.epsilon.n_components})
    return chk


def load_wien2k_folder(folder: str | Path) -> Wien2kCalculation:
    files = discover_wien2k_files(folder)
    calc = Wien2kCalculation(Path(folder), files, parse_epsilon(files["epsilon"]))
    for key, fn in (("scf", parse_scf), ("energy", parse_energy), ("struct", parse_struct),
                    ("inop", parse_inop), ("inkram", parse_inkram)):
        if files.get(key) is not None:
            try:
                setattr(calc, key, fn(files[key]))
            except Exception as exc:  # pragma: no cover - reported, not hidden
                warnings.warn(f"Could not parse {files[key]}: {exc}", stacklevel=2)
    calc.cross_checks = _cross_check(calc)
    return calc
