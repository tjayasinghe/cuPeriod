"""ESA's Gaia DR4 error renormalisation: found, downloaded on request and applied.

ESA's coefficient tables are under the Gaia data licence (CC BY-NC 3.0 IGO), so they do
not ship with cuPeriod. These tests never touch the network or the user's own cache:
the cache folder and ``CUPERIOD_GAIA_RENORMALISATION`` point into ``tmp_path``, the
tables are made up in ESA's layout, and downloads come from ``file://`` URLs.
"""

from __future__ import annotations

import copy
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest

import cuperiod as cup
import gaia_fixtures as gf
from cuperiod.core.errors import ColumnResolutionError
from cuperiod.surveys import gaia
from cuperiod.surveys.gaia import (
    GAIA_BANDS,
    GAIA_DR4_RENORMALISATION_URL,
    GaiaErrorRenormalisation,
    download_gaia_error_renormalisation,
    find_gaia_error_renormalisation,
    read_gaia_epoch_photometry,
)

SID = 4111834567779557376
ARCHIVE = "gaia-dr4-coefficients-for-photometric-error-renormalization.zip"


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "cache"
    gf.isolate_renormalisation(monkeypatch, folder)
    # The "tables not found" warning is given once per process: start each test afresh.
    monkeypatch.setattr(gaia, "_missing_tables_warned", False)
    return folder


@pytest.fixture
def source() -> dict[str, np.ndarray]:
    return gf.source_columns(SID, seed=3)


@pytest.fixture
def model(tmp_path: Path) -> GaiaErrorRenormalisation:
    return GaiaErrorRenormalisation.read(gf.write_coefficients(tmp_path / "made-up"))


# --- nothing of ESA's ships -----------------------------------------------------------


def test_esas_tables_do_not_ship_with_cuperiod() -> None:
    from importlib.util import find_spec

    assert find_spec("cuperiod.surveys.data") is None
    assert not hasattr(GaiaErrorRenormalisation, "bundled")
    package = Path(cup.__file__).parent
    assert not list(package.rglob("AdditionalErrors*.csv"))
    assert GAIA_DR4_RENORMALISATION_URL == (
        "https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/" + ARCHIVE
    )
    assert cup.download_gaia_error_renormalisation is (
        download_gaia_error_renormalisation
    )
    assert "download_gaia_error_renormalisation" in cup.__all__
    for name in ("download_gaia_error_renormalisation",
                 "find_gaia_error_renormalisation", "GAIA_DR4_RENORMALISATION_URL"):
        assert name in cup.surveys.__all__


# --- "auto" ---------------------------------------------------------------------------


def test_auto_without_tables_reads_published_errors_and_warns_once(
    source: dict[str, np.ndarray]
) -> None:
    table = gf.gaia_table([source])
    assert find_gaia_error_renormalisation() is None
    with pytest.warns(UserWarning, match="download_gaia_error_renormalisation") as rec:
        lc = read_gaia_epoch_photometry(table)
    message = " ".join(str(w.message) for w in rec)
    assert "CUPERIOD_GAIA_RENORMALISATION" in message and "ESA" in message
    assert lc.meta["errors_renormalised"] is False
    assert all(band.meta["errors_renormalised"] is False for band in lc.bands.values())
    plain = read_gaia_epoch_photometry(table, error_renormalisation=None)
    np.testing.assert_array_equal(lc.bands["G"].error, plain.bands["G"].error)
    # Once per session.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read_gaia_epoch_photometry(table)
        list(cup.iter_gaia_epoch_photometry(table, bands="G"))


def test_dr3_data_and_none_never_warn(source: dict[str, np.ndarray]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dr3 = read_gaia_epoch_photometry(gf.dr3_flat_table(source))
        read_gaia_epoch_photometry(gf.gaia_table([source]), error_renormalisation=None)
    assert dr3.meta["errors_renormalised"] is False
    assert gaia._missing_tables_warned is False


def test_the_environment_variable_names_the_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: dict[str, np.ndarray]
) -> None:
    table = gf.gaia_table([source])
    archive = gf.write_coefficients(tmp_path / "coefficients")
    explicit = read_gaia_epoch_photometry(table, error_renormalisation=archive)
    for where in (archive, tmp_path / "coefficients"):
        monkeypatch.setenv("CUPERIOD_GAIA_RENORMALISATION", str(where))
        assert find_gaia_error_renormalisation() == where
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            lc = read_gaia_epoch_photometry(table)
        assert lc.meta["errors_renormalised"] is True
        for band in GAIA_BANDS:
            np.testing.assert_array_equal(
                lc.bands[band].error, explicit.bands[band].error
            )
    # A variable that names nothing is a mistake worth hearing about.
    monkeypatch.setenv("CUPERIOD_GAIA_RENORMALISATION", str(tmp_path / "missing.zip"))
    with pytest.raises(FileNotFoundError, match="CUPERIOD_GAIA_RENORMALISATION"):
        read_gaia_epoch_photometry(table)
    # An empty variable is unset.
    monkeypatch.setenv("CUPERIOD_GAIA_RENORMALISATION", "  ")
    assert find_gaia_error_renormalisation() is None


# --- downloading ----------------------------------------------------------------------


def test_download_saves_esas_archive_where_the_readers_look(
    tmp_path: Path, cache: Path, source: dict[str, np.ndarray]
) -> None:
    published = gf.write_coefficients(tmp_path / "esa")
    saved = download_gaia_error_renormalisation(url=published.as_uri())
    assert saved == cache / ARCHIVE
    assert saved.read_bytes() == published.read_bytes()
    assert find_gaia_error_renormalisation() == saved
    assert sorted(p.name for p in cache.iterdir()) == [ARCHIVE]  # no partial file
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lc = read_gaia_epoch_photometry(gf.gaia_table([source]))
    assert lc.meta["errors_renormalised"] is True

    # An existing file is reused unless asked to download again.
    rows = dict(gf.COEFFICIENT_ROWS)
    rows["Gfov"] = ("gfov_mag", [(13.0, 41.0), (15.0, 21.5), (17.0, 11.0)])
    revised = gf.write_coefficients(tmp_path / "revised", rows)
    assert download_gaia_error_renormalisation(url=revised.as_uri()) == saved
    assert saved.read_bytes() == published.read_bytes()
    download_gaia_error_renormalisation(url=revised.as_uri(), overwrite=True)
    assert saved.read_bytes() == revised.read_bytes()
    assert GaiaErrorRenormalisation.read(saved).extra_error("G", [15.0])[0] == 21.5


def test_download_destination_folder_or_file(tmp_path: Path) -> None:
    published = gf.write_coefficients(tmp_path / "esa")
    folder = tmp_path / "data" / "gaia"
    saved = download_gaia_error_renormalisation(folder, url=published.as_uri())
    assert saved == folder / ARCHIVE and saved.is_file()
    named = download_gaia_error_renormalisation(
        tmp_path / "mine.zip", url=published.as_uri()
    )
    assert named == tmp_path / "mine.zip" and named.is_file()
    # Saved outside the cache, it is not picked up by "auto".
    assert find_gaia_error_renormalisation() is None


def test_a_download_that_is_not_the_archive_is_not_kept(
    tmp_path: Path, cache: Path
) -> None:
    page = tmp_path / "error.html"
    page.write_text("<html><body>Service unavailable</body></html>")
    with pytest.raises(ValueError, match="zip"):
        download_gaia_error_renormalisation(url=page.as_uri())
    import zipfile

    wrong = tmp_path / "wrong.zip"
    with zipfile.ZipFile(wrong, "w") as zf:
        zf.writestr("README.txt", "no tables here")
    with pytest.raises(ValueError, match="no renormalisation table"):
        download_gaia_error_renormalisation(url=wrong.as_uri())
    assert not cache.exists() or not list(cache.iterdir())
    assert find_gaia_error_renormalisation() is None


def test_the_cache_folder_follows_the_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUPERIOD_CACHE_DIR", str(tmp_path / "mine"))
    assert gaia._cache_dir() == tmp_path / "mine"
    monkeypatch.delenv("CUPERIOD_CACHE_DIR")
    monkeypatch.setattr(gaia.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert gaia._cache_dir() == tmp_path / "local" / "cuperiod"
    monkeypatch.setattr(gaia.sys, "platform", "darwin")
    assert gaia._cache_dir() == Path.home() / "Library" / "Caches" / "cuperiod"
    monkeypatch.setattr(gaia.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert gaia._cache_dir() == tmp_path / "xdg" / "cuperiod"
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/ignored")
    assert gaia._cache_dir() == Path.home() / ".cache" / "cuperiod"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert gaia._cache_dir() == Path.home() / ".cache" / "cuperiod"


# --- reading the tables ---------------------------------------------------------------


def test_a_rewritten_archive_is_read_again(tmp_path: Path) -> None:
    # A long session re-downloads ESA's revised archive over the old file: read() must
    # not hand back the tables it cached for that path.
    archive = gf.write_coefficients(tmp_path / "c")
    first = GaiaErrorRenormalisation.read(archive)
    assert first.extra_error("G", [15.0])[0] == 20.0
    assert GaiaErrorRenormalisation.read(archive) is first  # unchanged: cached
    rows = dict(gf.COEFFICIENT_ROWS)
    rows["Gfov"] = ("gfov_mag", [(13.0, 40.0), (15.0, 999.5), (17.0, 10.0)])
    gf.write_coefficients(tmp_path / "c", rows)
    status = archive.stat()
    os.utime(archive, ns=(status.st_atime_ns, status.st_mtime_ns + 2_000_000_000))
    assert GaiaErrorRenormalisation.read(archive).extra_error("G", [15.0])[0] == 999.5
    # The unpacked folder too.
    assert GaiaErrorRenormalisation.read(tmp_path / "c").extra_error(
        "G", [15.0]
    )[0] == 999.5
    archive.unlink()
    with pytest.raises(FileNotFoundError):
        GaiaErrorRenormalisation.read(archive)


def test_the_tables_cannot_be_changed_in_place(
    model: GaiaErrorRenormalisation, source: dict[str, np.ndarray]
) -> None:
    # read() shares one object per file: changing it would change every later read.
    mag, extra = model.tables["G"]
    with pytest.raises(ValueError, match="read-only"):
        extra *= 0.0
    with pytest.raises(TypeError):
        model.tables["G"] = (mag, extra * 0.0)  # type: ignore[index]
    assert model.extra_error("G", [15.0])[0] == 20.0
    # Tables built by hand are copied (and sorted for the interpolation).
    nodes = np.array([17.0, 13.0])
    values = np.array([10.0, 40.0])
    own = GaiaErrorRenormalisation({band: (nodes, values) for band in GAIA_BANDS})
    values[:] = 0.0
    assert own.extra_error("BP", [15.0])[0] == pytest.approx(25.0)
    with pytest.raises(ValueError, match="same"):
        GaiaErrorRenormalisation({"G": (np.array([1.0, 2.0]), np.array([1.0]))})


def test_the_tables_can_be_pickled_and_copied(
    model: GaiaErrorRenormalisation, source: dict[str, np.ndarray]
) -> None:
    # A process pool handed error_renormalisation=<the tables> pickles them, and
    # copy.deepcopy of anything holding them does too: the read-only mapping that
    # protects them must not stop either.
    table = gf.gaia_table([source])
    expected = read_gaia_epoch_photometry(table, error_renormalisation=model)
    for clone in (
        pickle.loads(pickle.dumps(model)),
        copy.deepcopy(model),
        copy.copy(model),
    ):
        assert type(clone) is GaiaErrorRenormalisation
        assert set(clone.tables) == set(GAIA_BANDS)
        for band in GAIA_BANDS:
            for got, want in zip(clone.tables[band], model.tables[band], strict=True):
                np.testing.assert_array_equal(got, want)
                assert not got.flags.writeable  # still frozen
        with pytest.raises(TypeError):
            clone.tables["G"] = model.tables["G"]  # type: ignore[index]
        lc = read_gaia_epoch_photometry(table, error_renormalisation=clone)
        for band in GAIA_BANDS:
            np.testing.assert_array_equal(
                lc.bands[band].error, expected.bands[band].error
            )


# --- applying them --------------------------------------------------------------------


def test_a_flux_only_table_is_looked_up_at_its_magnitude(
    tmp_path: Path, source: dict[str, np.ndarray]
) -> None:
    # Without magnitude columns the table is looked up at zp - 2.5 log10(flux), not at
    # -2.5 log10(flux) (about -10.6 here), where ESA's bright end holds ~1e7 e-/s.
    rows = {
        name: (mag, [(3.25, 9.6e6), *pairs])
        for name, (mag, pairs) in gf.COEFFICIENT_ROWS.items()
    }
    model = GaiaErrorRenormalisation.read(gf.write_coefficients(tmp_path / "c", rows))
    table = gf.gaia_table([source])
    flux_only = table.copy()
    flux_only.remove_columns(["g_mag", "bp_mag", "rp_mag"])
    with_mag = read_gaia_epoch_photometry(
        table, domain="flux", error_renormalisation=model
    )
    without = read_gaia_epoch_photometry(
        flux_only, domain="flux", error_renormalisation=model
    )
    assert without.meta["errors_renormalised"] is True
    for band in GAIA_BANDS:
        # The fixture's zero points differ from Gaia's by 0.05-0.11 mag.
        np.testing.assert_allclose(
            without.bands[band].error, with_mag.bands[band].error, rtol=5e-3
        )


def test_magnitude_errors_without_a_flux_column_are_renormalised(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: GaiaErrorRenormalisation,
    source: dict[str, np.ndarray],
) -> None:
    table = gf.gaia_table([source])
    no_flux = table.copy()
    no_flux.remove_columns(["g_flux", "bp_flux", "rp_flux"])
    full = read_gaia_epoch_photometry(table, error_renormalisation=model)
    read = read_gaia_epoch_photometry(no_flux, error_renormalisation=model)
    plain = read_gaia_epoch_photometry(no_flux, error_renormalisation=None)
    assert read.meta["errors_renormalised"] is True
    for band in GAIA_BANDS:
        # flux_error * flux_over_error stands in for the flux.
        np.testing.assert_allclose(
            read.bands[band].error, full.bands[band].error, rtol=1e-5
        )
        assert np.all(read.bands[band].error > plain.bands[band].error)
    # With only the flux error there is no magnitude error to renormalise: an
    # explicit request is refused, "auto" reports it as not applied.
    bare = no_flux.copy()
    bare.remove_column("g_flux_over_error")
    with pytest.raises(ColumnResolutionError, match="error_renormalisation"):
        read_gaia_epoch_photometry(bare, bands="G", error_renormalisation=model)
    monkeypatch.setenv(
        "CUPERIOD_GAIA_RENORMALISATION", str(gf.write_coefficients(tmp_path / "auto"))
    )
    g = read_gaia_epoch_photometry(bare, bands="G")
    assert g.meta["errors_renormalised"] is False and g.error is None


@pytest.fixture(scope="module")
def environment_seen_by_a_module_fixture() -> tuple[str | None, str | None]:
    return (
        os.environ.get("CUPERIOD_GAIA_RENORMALISATION"),
        os.environ.get("CUPERIOD_CACHE_DIR"),
    )


def test_the_test_session_ignores_the_developers_own_tables(
    environment_seen_by_a_module_fixture: tuple[str | None, str | None],
) -> None:
    # conftest isolates the session at configure time, so fixtures of every scope
    # read Gaia data as on a machine without ESA's tables.
    tables, cache = environment_seen_by_a_module_fixture
    assert tables is None
    assert cache is not None and "cuperiod-tests-no-cache" in cache
    assert not Path(cache).exists()
