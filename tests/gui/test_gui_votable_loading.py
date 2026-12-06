"""VOTables and Gaia tables in the GUI: notes, the import-dialog fallback, messages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

import gaia_fixtures as gf
from cuperiod.core.columns import ColumnMap
from cuperiod.core.errors import ColumnResolutionError
from cuperiod.core.lightcurve import LightCurve, MultiBandLightCurve
from cuperiod.gui.dialogs import FakeDialogProvider
from cuperiod.gui.loaders import (
    LOAD_NOTES_KEY,
    ImportChoice,
    load_path,
    preview_file,
    preview_table,
)
from cuperiod.gui.main_window import MainWindow, explain_failure
from cuperiod.gui.qt import QtCore, QtWidgets

N_ROWS = 60


@pytest.fixture(autouse=True)
def _isolated_qsettings(tmp_path: Path) -> None:
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.Format.IniFormat)
    QtCore.QSettings.setPath(
        QtCore.QSettings.Format.IniFormat,
        QtCore.QSettings.Scope.UserScope,
        str(tmp_path / "settings"),
    )


def _votable(path: Path, names: tuple[str, str, str], trailer: str = "") -> Path:
    t = np.linspace(100.0, 160.0, N_ROWS)
    y = 12.0 + 0.2 * np.sin(2 * np.pi * t / 0.83)
    rows = "".join(
        f"<TR><TD>{a!r}</TD><TD>{b!r}</TD><TD>0.01</TD></TR>"
        for a, b in zip(t.tolist(), y.tolist(), strict=True)
    )
    fields = "".join(f'<FIELD name="{n}" datatype="double"/>' for n in names)
    path.write_text(
        '<?xml version="1.0"?><VOTABLE version="1.4"><RESOURCE>'
        f"<TABLE>{fields}<DATA><TABLEDATA>{rows}</TABLEDATA></DATA></TABLE>"
        f"{trailer}</RESOURCE></VOTABLE>",
        encoding="utf-8",
    )
    return path


def _window(qtbot: QtBot, provider: FakeDialogProvider) -> MainWindow:
    app = QtWidgets.QApplication.instance()
    assert isinstance(app, QtWidgets.QApplication)
    window = MainWindow(app)
    qtbot.addWidget(window)
    window.set_dialog_provider(provider)
    window.show()
    return window


# --- load notes -----------------------------------------------------------------------


def test_a_votable_cut_short_is_a_load_note(tmp_path: Path) -> None:
    path = _votable(
        tmp_path / "overflow.xml",
        ("time", "mag", "mag_err"),
        '<INFO name="QUERY_STATUS" value="OVERFLOW">truncated</INFO>',
    )
    curve = load_path(path)
    assert isinstance(curve, LightCurve) and curve.n == N_ROWS
    notes = curve.meta[LOAD_NOTES_KEY]
    assert any("cut this result short" in note for note in notes)


def test_a_gaia_table_is_noted_with_or_without_chosen_columns(tmp_path: Path) -> None:
    table = gf.dr3_flat_table(gf.source_columns(5, n_visits=15))
    path = tmp_path / "EPOCH_PHOTOMETRY-Gaia DR3 5.xml"
    table.write(path, format="votable")
    detected = load_path(path)
    assert isinstance(detected, MultiBandLightCurve)
    (note,) = [n for n in detected.meta[LOAD_NOTES_KEY] if "Gaia" in n]
    assert "read_gaia_epoch_photometry" in note and "pooled" not in note
    # What the import dialog hands over: chosen columns, the band left out.
    chosen = load_path(
        path, columns=ColumnMap(time="time", value="flux", error="flux_error", band="")
    )
    assert isinstance(chosen, LightCurve)
    (note,) = [n for n in chosen.meta[LOAD_NOTES_KEY] if "Gaia" in n]
    assert "read_gaia_epoch_photometry" in note and "pooled" in note


def test_ordinary_files_get_no_gaia_note(tmp_path: Path) -> None:
    path = _votable(tmp_path / "plain.xml", ("time", "mag", "mag_err"))
    curve = load_path(path, columns=ColumnMap(time="time", value="mag"))
    assert LOAD_NOTES_KEY not in curve.meta


# --- the failure message --------------------------------------------------------------


def test_the_gaia_pointer_stays_in_the_summary(tmp_path: Path) -> None:
    path = tmp_path / "EPOCH_PHOTOMETRY-Gaia DR4 42.xml"
    gf.standard_votable(gf.source_columns(42), path)
    with pytest.raises(ColumnResolutionError) as caught:
        load_path(path)
    message = f"Could not load {path.name}:\nColumnResolutionError: {caught.value}"
    summary, details = explain_failure(message)
    assert summary.startswith(f"Could not load {path.name}:")
    assert "read_gaia_epoch_photometry" in summary
    assert "Name the columns" not in summary  # renaming would load it wrongly
    assert details == message
    plain = "Could not load x.csv:\nColumnResolutionError: could not resolve a time"
    assert "Name the columns" in explain_failure(plain)[0]


def test_the_astrometry_pointer_stays_in_the_summary() -> None:
    names = [
        "source_id", "centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle",
        "parallax_factor_al", "obs_time_tcb",
    ]
    with pytest.raises(ColumnResolutionError) as caught:
        ColumnMap().resolve(names)
    summary, _ = explain_failure(f"ColumnResolutionError: {caught.value}")
    assert "read_gaia_epoch_astrometry" in summary
    # Advice the user can follow: the photometry advice (save the reader's light
    # curve and open that) cannot be, since this reader returns no light curve.
    assert "has no astrometric search" in summary
    assert "astrometric_periodogram from Python" in summary
    assert "light curve to a file" not in summary
    assert "Name the columns" not in summary
    photometry, _ = explain_failure(
        "ColumnResolutionError: could not resolve a time column. This looks like "
        "Gaia epoch photometry, which keeps each band in its own columns: read it "
        "with cuperiod.read_gaia_epoch_photometry(...)."
    )
    assert "save its light curve to a file" in photometry
    assert "astrometric search" not in photometry


# --- choosing the columns of a file without a cheap preview ---------------------------


def test_preview_table_reads_structured_files(tmp_path: Path) -> None:
    path = _votable(tmp_path / "odd.xml", ("obs_epoch", "brightness", "sigma"))
    assert preview_file(path) is None  # not cheaply previewable
    preview = preview_table(path)
    assert preview is not None
    assert preview.columns == ["obs_epoch", "brightness", "sigma"]
    assert preview.n_rows == N_ROWS and len(preview.rows) == 12
    assert preview.mapping == {} and preview.loadable
    assert float(preview.rows[0][0]) == pytest.approx(100.0)
    assert preview_table(tmp_path / "missing.xml") is None


def test_an_undetected_votable_opens_the_import_dialog(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _votable(tmp_path / "odd.xml", ("obs_epoch", "brightness", "sigma"))
    choice = ImportChoice(
        columns=ColumnMap(time="obs_epoch", value="brightness", error="sigma")
    )
    provider = FakeDialogProvider([choice])
    window = _window(qtbot, provider)
    warned: list[str] = []
    monkeypatch.setattr(window, "_warn", warned.append)
    window._load_file(path)
    assert provider.calls[-1][0] == "import_file"
    assert warned == []
    lc = window.controller.state.current_lc
    assert isinstance(lc, LightCurve) and lc.n == N_ROWS
    window.controller.shutdown()


def test_a_gaia_table_gets_its_pointer_not_the_dialog(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "EPOCH_PHOTOMETRY-Gaia DR4 42.xml"
    gf.standard_votable(gf.source_columns(42), path)
    provider = FakeDialogProvider()
    window = _window(qtbot, provider)
    warned: list[str] = []
    monkeypatch.setattr(window, "_warn", warned.append)
    window._load_file(path)
    assert not any(call[0] == "import_file" for call in provider.calls)
    (message,) = warned
    assert "read_gaia_epoch_photometry" in explain_failure(message)[0]
    window.controller.shutdown()


def test_a_failed_batch_votable_offers_to_choose_its_columns(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _votable(tmp_path / "a_good.xml", ("time", "mag", "mag_err"))
    _votable(tmp_path / "b_odd.xml", ("obs_epoch", "brightness", "sigma"))
    provider = FakeDialogProvider()
    window = _window(qtbot, provider)
    monkeypatch.setattr(window._controls, "request_compute", lambda: None)
    window._load_folder(tmp_path)
    window._select_source(1)
    assert window._banner_action.isVisible()
    window._banner_action.click()
    assert provider.calls[-1][0] == "import_file"
    window.controller.shutdown()


def test_a_failed_batch_gaia_table_is_not_offered_the_import_dialog(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The banner says no choice of columns reads a Gaia epoch table right, so it must
    # not offer "Choose columns..." next to that (as _offer_columns refuses the dialog
    # for the same file opened alone): that action loaded a G-only curve on Gaia's
    # raw time scale.
    _votable(tmp_path / "a_good.xml", ("time", "mag", "mag_err"))
    gf.standard_votable(
        gf.source_columns(42), tmp_path / "b_EPOCH_PHOTOMETRY-Gaia DR4 42.xml"
    )
    choice = ImportChoice(columns=ColumnMap(time="g_obs_time", value="g_mag"))
    provider = FakeDialogProvider([choice])
    window = _window(qtbot, provider)
    monkeypatch.setattr(window._controls, "request_compute", lambda: None)
    window._load_folder(tmp_path)
    good = window.controller.state.current_lc
    window._select_source(1)
    assert "read_gaia_epoch_photometry" in window._banner.text()
    assert not window._banner_action.isVisible()
    window._banner_action.click()  # a hidden action does nothing if triggered
    assert not any(call[0] == "import_file" for call in provider.calls)
    assert window.controller.state.current_lc is good
    window.controller.shutdown()
