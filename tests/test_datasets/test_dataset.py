# License: BSD 3-Clause
from __future__ import annotations

import logging
import os
import pickle
import shutil
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import pytest
import requests

import openml
from openml.datasets import OpenMLDataFeature, OpenMLDataset

SPARSE_DATASET_ID = 4136


def test_repr():
    """Test dataset repr doesn't crash."""
    # create a bare-bones dataset as would be returned by
    # create_dataset
    data = openml.datasets.OpenMLDataset(name="somename", description="a description")
    str(data)


def test_init_string_validation():
    """Test that invalid characters in dataset fields raise ValueError."""
    with pytest.raises(ValueError, match="Invalid symbols ' ' in name"):
        openml.datasets.OpenMLDataset(name="some name", description="a description")

    with pytest.raises(ValueError, match="Invalid symbols 'ï' in description"):
        openml.datasets.OpenMLDataset(name="somename", description="a descriptïon")

    with pytest.raises(ValueError, match="Invalid symbols 'ü' in citation"):
        openml.datasets.OpenMLDataset(
            name="somename",
            description="a description",
            citation="Something by Müller",
        )


def test__unpack_categories_with_nan_likes():
    """Test that unpacking categories with NaN-like values works correctly."""
    # unpack_categories decodes numeric categorical values according to the header
    # Containing a 'non' category in the header shouldn't lead to failure.
    categories = ["a", "b", None, float("nan"), np.nan]
    series = pd.Series([0, 1, None, float("nan"), np.nan, 1, 0])
    clean_series = OpenMLDataset._unpack_categories(series, categories)

    expected_values = ["a", "b", np.nan, np.nan, np.nan, "b", "a"]
    assert list(clean_series.values) == expected_values
    assert list(clean_series.cat.categories.values) == list("ab")


@pytest.mark.production_server
def test_get_data_pandas():
    """Test get_data returns correct pandas DataFrame."""
    titanic_dataset = openml.datasets.get_dataset(40945)
    data, _, _, _ = titanic_dataset.get_data()
    assert isinstance(data, pd.DataFrame)
    assert data.shape[1] == len(titanic_dataset.features)
    assert data.shape[0] == 1309
    # Dynamically detect what this version of Pandas calls string columns.
    str_dtype = data["name"].dtype.name

    col_dtype = {
        "pclass": "uint8",
        "survived": "category",
        "name": str_dtype,
        "sex": "category",
        "age": "float64",
        "sibsp": "uint8",
        "parch": "uint8",
        "ticket": str_dtype,
        "fare": "float64",
        "cabin": str_dtype,
        "embarked": "category",
        "boat": str_dtype,
        "body": "float64",
        "home.dest": str_dtype,
    }
    for col_name in data.columns:
        assert data[col_name].dtype.name == col_dtype[col_name]

    X, y, _, _ = titanic_dataset.get_data(
        target=titanic_dataset.default_target_attribute,
    )
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert X.shape == (1309, 13)
    assert y.shape == (1309,)
    for col_name in X.columns:
        assert X[col_name].dtype.name == col_dtype[col_name]
    assert y.dtype.name == col_dtype["survived"]


@pytest.mark.production_server
def test_get_data_boolean_pandas(monkeypatch):
    """Test boolean data is converted to categorical when loading from arff."""
    # At some point we decided to convert bool-ey features to
    # categories, because from the ARFF file we technically can't
    # specify which is which (#1106, #1157).
    # This seems mostly historical after conversion to parquet,
    # which does load as boolean.
    monkeypatch.setenv(openml.config.OPENML_SKIP_PARQUET_ENV_VAR, "true")
    jm1_dataset = openml.datasets.get_dataset(1053)
    data, _, _, _ = jm1_dataset.get_data()
    assert data["defects"].dtype.name == "category"
    assert set(data["defects"].cat.categories) == {True, False}

    pc4_dataset = openml.datasets.get_dataset(1049)
    data, _, _, _ = pc4_dataset.get_data()
    assert data["c"].dtype.name == "category"
    assert set(data["c"].cat.categories) == {True, False}


def _check_expected_type(dtype, is_cat, col):
    """Helper to check expected pandas dtype."""
    if is_cat:
        expected_type = "category"
    elif not col.isna().any() and (col.astype("uint8") == col).all():
        expected_type = "uint8"
    else:
        expected_type = "float64"

    assert dtype.name == expected_type


def test_get_data_with_rowid(static_cache_dir):
    """Test get_data with row_id_attribute."""
    openml.config.set_root_cache_directory(static_cache_dir)
    anneal_dataset = openml.datasets.get_dataset(2)

    anneal_dataset.row_id_attribute = "condition"
    rval, _, categorical, _ = anneal_dataset.get_data(include_row_id=True)
    assert isinstance(rval, pd.DataFrame)
    for dtype, is_cat, col in zip(rval.dtypes, categorical, rval, strict=False):
        _check_expected_type(dtype, is_cat, rval[col])
    assert rval.shape == (898, 39)
    assert len(categorical) == 39

    rval, _, categorical, _ = anneal_dataset.get_data()
    assert isinstance(rval, pd.DataFrame)
    for dtype, is_cat, col in zip(rval.dtypes, categorical, rval, strict=False):
        _check_expected_type(dtype, is_cat, rval[col])
    assert rval.shape == (898, 38)
    assert len(categorical) == 38


def test_get_data_with_target_pandas(static_cache_dir):
    """Test get_data with target specified."""
    openml.config.set_root_cache_directory(static_cache_dir)
    anneal_dataset = openml.datasets.get_dataset(2)
    X, y, categorical, attribute_names = anneal_dataset.get_data(target="class")
    assert isinstance(X, pd.DataFrame)
    for dtype, is_cat, col in zip(X.dtypes, categorical, X, strict=False):
        _check_expected_type(dtype, is_cat, X[col])
    assert isinstance(y, pd.Series)
    assert y.dtype.name == "category"

    assert X.shape == (898, 38)
    assert len(attribute_names) == 38
    assert y.shape == (898,)

    assert "class" not in attribute_names


def test_get_data_rowid_and_ignore_and_target(static_cache_dir):
    """Test get_data with rowid, ignore and target attributes."""
    openml.config.set_root_cache_directory(static_cache_dir)
    anneal_dataset = openml.datasets.get_dataset(2)
    anneal_dataset.ignore_attribute = ["condition"]
    anneal_dataset.row_id_attribute = ["hardness"]
    X, y, categorical, _names = anneal_dataset.get_data(target="class")
    assert X.shape == (898, 36)
    assert len(categorical) == 36
    cats = [True] * 3 + [False, True, True, False] + [True] * 23 + [False] * 3 + [True] * 3
    assert categorical == cats
    assert y.shape == (898,)


def test_get_data_with_ignore_attributes(static_cache_dir):
    """Test get_data with ignore_attribute."""
    openml.config.set_root_cache_directory(static_cache_dir)
    anneal_dataset = openml.datasets.get_dataset(2)
    anneal_dataset.ignore_attribute = ["condition"]
    rval, _, categorical, _ = anneal_dataset.get_data(include_ignore_attribute=True)
    for dtype, is_cat, col in zip(rval.dtypes, categorical, rval, strict=False):
        _check_expected_type(dtype, is_cat, rval[col])
    assert rval.shape == (898, 39)
    assert len(categorical) == 39

    rval, _, categorical, _ = anneal_dataset.get_data(include_ignore_attribute=False)
    for dtype, is_cat, col in zip(rval.dtypes, categorical, rval, strict=False):
        _check_expected_type(dtype, is_cat, rval[col])
    assert rval.shape == (898, 38)
    assert len(categorical) == 38


@pytest.mark.test_server
def test_get_data_corrupt_pickle():
    """Test that corrupt pickle files are handled gracefully.

    The pickle file is stored for fast-load convenience only, but the
    primary file is the parquet (or aff) file. If a pickle file is corrupted
    the file should be loaded from the parquet (or arff) file instead.

    This feature will be removed when arff support is removed (#1027).
    """
    iris_dataset = openml.datasets.get_dataset(128, download_data=True)
    # Only on first load would the pickle file actually be created.
    iris_dataset.get_data()
    iris_data_file = Path(iris_dataset.data_pickle_file)
    assert iris_data_file.stat().st_size > 0

    iris_data_file.write_bytes(b"")
    assert iris_data_file.stat().st_size == 0

    # Despite the corrupt file, the data should be loaded from the ARFF file.
    # A warning message is written to the python logger.
    xy, _, _, _ = iris_dataset.get_data()
    assert isinstance(xy, pd.DataFrame)
    assert xy.shape == (150, 5)


@pytest.mark.test_server
def test_lazy_loading_metadata(mocker):
    """Test lazy loading of dataset metadata."""
    # The test automatically executes with a temporary cache directory,
    # that means files should be downloaded:
    spy = mocker.spy(requests.sessions.Session, "request")
    _compare_dataset = openml.datasets.get_dataset(
        2,
        download_data=False,
        download_features_meta_data=True,
        download_qualities=True,
    )
    eager_download_call_count = spy.call_count
    assert eager_download_call_count > 0, (
        "Eager download should make network call if cache is empty."
    )

    _dataset = openml.datasets.get_dataset(
        2,
        download_data=False,
        download_features_meta_data=False,
        download_qualities=False,
    )

    assert spy.call_count == eager_download_call_count, (
        "Lazy instantiation with description in cache shouldn't make network call."
    )

    assert _dataset.features == _compare_dataset.features
    assert _dataset.qualities == pytest.approx(_compare_dataset.qualities, nan_ok=True)
    assert spy.call_count == eager_download_call_count, (
        "Lazy loading with files in cache shouldn't make network calls."
    )

    # -- Test without cache
    shutil.rmtree(openml.config.get_cache_directory())
    _dataset = openml.datasets.get_dataset(
        2,
        download_data=False,
        download_features_meta_data=False,
        download_qualities=False,
    )

    assert _dataset.features == _compare_dataset.features
    assert _dataset.qualities == pytest.approx(_compare_dataset.qualities, nan_ok=True)
    lazy_download_call_count = spy.call_count - eager_download_call_count
    assert lazy_download_call_count == eager_download_call_count, (
        "Lazy fetching of files should result in the same number of calls "
        "if all attributes have been accessed."
    )


@pytest.mark.test_server
def test_equality_comparison():
    """Test dataset equality comparison."""
    dataset_a = openml.datasets.get_dataset(1)
    dataset_a2 = openml.datasets.get_dataset(1)
    dataset_b = openml.datasets.get_dataset(2)

    assert dataset_a == dataset_a2
    assert dataset_a != dataset_b
    assert dataset_a != "not any dataset"


@pytest.mark.test_server
def test_tagging():
    dataset = openml.datasets.get_dataset(125, download_data=False)

    # tags can be at most 64 alphanumeric (+ underscore) chars
    unique_indicator = str(time()).replace(".", "")
    tag = f"test_tag_OpenMLDatasetTestOnTestServer_{unique_indicator}"
    datasets = openml.datasets.list_datasets(tag=tag)
    assert datasets.empty
    dataset.push_tag(tag)
    datasets = openml.datasets.list_datasets(tag=tag)
    assert len(datasets) == 1
    assert 125 in datasets["did"]
    dataset.remove_tag(tag)
    datasets = openml.datasets.list_datasets(tag=tag)
    assert datasets.empty


@pytest.mark.test_server
def test_get_feature_with_ontology_data_id_11():
    # test on car dataset, which has built-in ontology references
    dataset = openml.datasets.get_dataset(11)
    assert len(dataset.features) == 7
    assert len(dataset.features[1].ontologies) >= 2
    assert len(dataset.features[2].ontologies) >= 1
    assert len(dataset.features[3].ontologies) >= 1


@pytest.mark.test_server
def test_add_remove_ontology_to_dataset():
    did = 1
    feature_index = 1
    ontology = "https://www.openml.org/unittest/" + str(time())
    openml.datasets.functions.data_feature_add_ontology(did, feature_index, ontology)
    openml.datasets.functions.data_feature_remove_ontology(did, feature_index, ontology)


@pytest.mark.test_server
def test_add_same_ontology_multiple_features():
    did = 1
    ontology = "https://www.openml.org/unittest/" + str(time())

    for i in range(3):
        openml.datasets.functions.data_feature_add_ontology(did, i, ontology)


@pytest.mark.test_server
def test_add_illegal_long_ontology():
    did = 1
    ontology = "http://www.google.com/" + ("a" * 257)
    try:
        openml.datasets.functions.data_feature_add_ontology(did, 1, ontology)
        raise AssertionError()
    except openml.exceptions.OpenMLServerException as e:
        assert e.code == 1105  # noqa: PT017


@pytest.mark.test_server
def test_add_illegal_url_ontology():
    did = 1
    ontology = "not_a_url" + str(time())
    try:
        openml.datasets.functions.data_feature_add_ontology(did, 1, ontology)
        raise AssertionError()
    except openml.exceptions.OpenMLServerException as e:
        assert e.code == 1106  # noqa: PT017


@pytest.mark.production_server
def test_get_sparse_dataset_dataframe_with_target():
    """Test sparse dataset with target."""
    sparse_dataset = openml.datasets.get_dataset(4136, download_data=False)
    X, y, _, attribute_names = sparse_dataset.get_data(target="class")
    assert isinstance(X, pd.DataFrame)
    assert isinstance(X.dtypes.iloc[0], pd.SparseDtype)
    assert X.shape == (600, 20000)

    assert isinstance(y, pd.Series)
    assert isinstance(y.dtypes, pd.SparseDtype)
    assert y.shape == (600,)

    assert len(attribute_names) == 20000
    assert "class" not in attribute_names


@pytest.mark.production_server
def test_get_sparse_dataset_dataframe():
    sparse_dataset = openml.datasets.get_dataset(4136, download_data=False)
    """Test sparse dataset returns sparse DataFrame."""
    rval, *_ = sparse_dataset.get_data()
    assert isinstance(rval, pd.DataFrame)
    np.testing.assert_array_equal(
        [pd.SparseDtype(np.float32, fill_value=0.0)] * len(rval.dtypes),
        rval.dtypes,
    )
    assert rval.shape == (600, 20001)


@pytest.mark.production_server
def test_get_sparse_dataset_rowid_and_ignore_and_target():
    """Test sparse dataset with row_id, ignore and target attributes."""
    sparse_dataset = openml.datasets.get_dataset(4136, download_data=False)
    # TODO: re-add row_id and ignore attributes
    sparse_dataset.ignore_attribute = ["V256"]
    sparse_dataset.row_id_attribute = ["V512"]
    X, y, categorical, _ = sparse_dataset.get_data(
        target="class",
        include_row_id=False,
        include_ignore_attribute=False,
    )
    assert all(dtype == pd.SparseDtype(np.float32, fill_value=0.0) for dtype in X.dtypes)
    # array format returned dense, but now we only return sparse and let the user handle it.
    assert isinstance(y.dtypes, pd.SparseDtype)
    assert X.shape == (600, 19998)

    assert len(categorical) == 19998
    assert categorical == [False] * 19998
    assert y.shape == (600,)


@pytest.mark.production_server
def test_get_sparse_categorical_data_id_395():
    """Test sparse categorical dataset."""
    dataset = openml.datasets.get_dataset(395, download_data=True)
    feature = dataset.features[3758]
    assert isinstance(dataset, OpenMLDataset)
    assert isinstance(feature, OpenMLDataFeature)
    assert dataset.name == "re1.wc"
    assert feature.name == "CLASS_LABEL"
    assert feature.data_type == "nominal"
    assert len(feature.nominal_values) == 25


@pytest.mark.test_server
def test__read_features(mocker, workdir, static_cache_dir):
    """Test we read the features from the xml if no cache pickle is available.
    This test also does some simple checks to verify that the features are read correctly
    """
    filename_mock = mocker.patch("openml.datasets.dataset._get_features_pickle_file")
    pickle_mock = mocker.patch("openml._api.resources.dataset.pickle")

    filename_mock.return_value = os.path.join(workdir, "features.xml.pkl")  # noqa: PTH118
    pickle_mock.load.side_effect = FileNotFoundError

    features = openml.datasets.dataset._read_features(
        os.path.join(  # noqa: PTH118
            static_cache_dir,
            "org",
            "openml",
            "test",
            "api",
            "v1",
            "xml",
            "data",
            "features",
            "2",
            "body.xml",
        ),
    )
    assert isinstance(features, dict)
    assert len(features) == 39
    assert isinstance(features[0], OpenMLDataFeature)
    assert features[0].name == "family"
    assert len(features[0].nominal_values) == 9
    # pickle.load is never called because the features pickle file didn't exist
    assert pickle_mock.load.call_count == 0
    assert pickle_mock.dump.call_count == 1


@pytest.mark.test_server
def test__read_qualities(static_cache_dir, workdir, mocker):
    """Test we read the qualities from the xml if no cache pickle is available.
    This test also does some minor checks to ensure that the qualities are read correctly.
    """
    filename_mock = mocker.patch("openml.datasets.dataset._get_qualities_pickle_file")
    pickle_mock = mocker.patch("openml._api.resources.dataset.pickle")

    filename_mock.return_value = os.path.join(workdir, "qualities.xml.pkl")  # noqa: PTH118
    pickle_mock.load.side_effect = FileNotFoundError

    qualities = openml.datasets.dataset._read_qualities(
        os.path.join(  # noqa: PTH118
            static_cache_dir,
            "org",
            "openml",
            "test",
            "api",
            "v1",
            "xml",
            "data",
            "qualities",
            "2",
            "body.xml",
        ),
    )
    assert isinstance(qualities, dict)
    assert len(qualities) == 106
    assert pickle_mock.load.call_count == 0
    assert pickle_mock.dump.call_count == 1


_CORRUPT_CACHE_ARFF = """@relation test
@attribute a numeric
@attribute class {x,y}
@data
1,x
2,y
3,x
"""


def _corrupt_cache_dataset(tmp_path, cache_format="pickle", *, downloadable=True):
    data_file = tmp_path / "dataset.arff"
    data_file.write_text(_CORRUPT_CACHE_ARFF)
    kwargs = {}
    if downloadable:
        kwargs = {"dataset_id": 999999, "url": "https://example.invalid/dataset.arff"}
    return OpenMLDataset(
        name="test",
        description="test",
        data_file=str(data_file),
        cache_format=cache_format,
        **kwargs,
    )


def _mock_redownload(monkeypatch, tmp_path, *, healthy=True):
    calls = []

    def fake_download(self):
        calls.append(1)
        target = tmp_path / "redownloaded.arff"
        target.write_text(
            _CORRUPT_CACHE_ARFF if healthy else "@relation broken\n@data\nnot,valid\x00",
        )
        self.parquet_file = None
        self.data_file = str(target)

    monkeypatch.setattr(OpenMLDataset, "_download_data", fake_download)
    return calls


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(lambda p: p.write_bytes(b""), id="empty"),
        pytest.param(lambda p: p.write_bytes(b"not a pickle \x00\x01 garbage"), id="garbage"),
        pytest.param(
            lambda p: p.write_bytes(p.read_bytes()[: len(p.read_bytes()) // 2]),
            id="truncated",
        ),
        pytest.param(
            lambda p: p.write_bytes(pickle.dumps(("nonsense",))),
            id="wrong-content",
        ),
    ],
)
def test_get_data_corrupt_pickle_cache_rebuilt(tmp_path, caplog, corrupt):
    """Corrupt pickle cache is removed and rebuilt from the primary file (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path)
    dataset.get_data()
    pickle_file = Path(dataset.data_pickle_file)
    corrupt(pickle_file)

    reloaded = _corrupt_cache_dataset(tmp_path)
    with caplog.at_level(logging.WARNING, logger="openml.datasets.dataset"):
        data, _, _, _ = reloaded.get_data()

    assert data.shape == (3, 2)
    assert str(pickle_file) in caplog.text
    # The corrupt file was replaced, so the next load needs no recovery.
    assert pickle_file.stat().st_size > 0
    data, _, _, _ = _corrupt_cache_dataset(tmp_path).get_data()
    assert data.shape == (3, 2)


@pytest.mark.parametrize("corrupt_target", ["feather", "feather_attributes"])
def test_get_data_corrupt_feather_cache_rebuilt(tmp_path, caplog, corrupt_target):
    """Corrupt feather cache (or its attributes file) is rebuilt (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path, cache_format="feather")
    dataset.get_data()
    target = Path(
        dataset.data_feather_file
        if corrupt_target == "feather"
        else dataset.feather_attribute_file,
    )
    target.write_bytes(b"garbage, not feather/pickle data")

    reloaded = _corrupt_cache_dataset(tmp_path, cache_format="feather")
    with caplog.at_level(logging.WARNING, logger="openml.datasets.dataset"):
        data, _, _, _ = reloaded.get_data()

    assert data.shape == (3, 2)
    assert str(target) in caplog.text
    assert target.stat().st_size > 0


def test_get_data_corrupt_arff_redownloaded_once(tmp_path, monkeypatch, caplog):
    """A corrupt downloaded ARFF file is cleared and re-downloaded once (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path)
    Path(dataset.data_file).write_text("@relation broken\n@data\nnot,valid\x00")
    calls = _mock_redownload(monkeypatch, tmp_path)

    with caplog.at_level(logging.WARNING, logger="openml.datasets.dataset"):
        data, _, _, _ = dataset.get_data()

    assert data.shape == (3, 2)
    assert len(calls) == 1
    assert not (tmp_path / "dataset.arff").exists()
    assert "dataset.arff" in caplog.text


def test_get_data_corrupt_parquet_redownloaded_once(tmp_path, monkeypatch):
    """A corrupt downloaded parquet file is cleared and re-downloaded once (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path)
    parquet_file = tmp_path / "dataset.pq"
    parquet_file.write_bytes(b"garbage parquet")
    dataset.parquet_file = str(parquet_file)
    calls = _mock_redownload(monkeypatch, tmp_path)

    data, _, _, _ = dataset.get_data()

    assert data.shape == (3, 2)
    assert len(calls) == 1
    assert not parquet_file.exists()


def test_get_data_corrupt_cache_and_missing_primary_redownloaded(tmp_path, monkeypatch):
    """Corrupt pickle plus a missing primary file recovers via re-download (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path)
    dataset.get_data()
    Path(dataset.data_pickle_file).write_bytes(b"garbage")
    Path(dataset.data_file).unlink()
    calls = _mock_redownload(monkeypatch, tmp_path)

    reloaded = _corrupt_cache_dataset(tmp_path)
    Path(reloaded.data_file).unlink()  # helper rewrites it; keep it missing
    data, _, _, _ = reloaded.get_data()

    assert data.shape == (3, 2)
    assert len(calls) == 1


def test_get_data_still_corrupt_after_redownload_clear_error(tmp_path, monkeypatch):
    """If the re-download is also corrupt, fail clearly after one retry (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path)
    Path(dataset.data_file).write_text("@relation broken\n@data\nnot,valid\x00")
    calls = _mock_redownload(monkeypatch, tmp_path, healthy=False)

    with pytest.raises(ValueError, match="corrupt"):
        dataset.get_data()

    assert len(calls) == 1


def test_get_data_corrupt_local_file_not_deleted(tmp_path):
    """Without a download source, a corrupt local file is kept and explained (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path, downloadable=False)
    Path(dataset.data_file).write_text("@relation broken\n@data\nnot,valid\x00")

    with pytest.raises(ValueError, match="corrupt"):
        dataset.get_data()

    assert Path(dataset.data_file).exists()


def test_get_data_healthy_cache_no_redownload(tmp_path, monkeypatch):
    """A healthy cache is used as-is, without any re-download (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path)
    dataset.get_data()

    def fail_download(_dataset):
        raise AssertionError("healthy cache must not trigger a download")

    monkeypatch.setattr(OpenMLDataset, "_download_data", fail_download)
    data, _, _, _ = _corrupt_cache_dataset(tmp_path).get_data()
    assert data.shape == (3, 2)


def test_get_data_dependency_error_cache_not_deleted(tmp_path, monkeypatch):
    """Dependency errors are not corruption: keep the cache file (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path)
    dataset.get_data()
    pickle_file = Path(dataset.data_pickle_file)
    original = pickle_file.read_bytes()

    def raise_dependency_error(_fh):
        raise ModuleNotFoundError("No module named 'gone'")

    monkeypatch.setattr("openml.datasets.dataset.pickle.load", raise_dependency_error)
    data, _, _, _ = _corrupt_cache_dataset(tmp_path).get_data()

    assert data.shape == (3, 2)
    assert pickle_file.read_bytes() == original


def test_get_data_permission_error_not_suppressed(tmp_path, monkeypatch):
    """Permission errors propagate and the cache file is kept (#1012)."""
    dataset = _corrupt_cache_dataset(tmp_path)
    dataset.get_data()
    pickle_file = Path(dataset.data_pickle_file)

    def raise_permission_error(_fh):
        raise PermissionError("denied")

    monkeypatch.setattr("openml.datasets.dataset.pickle.load", raise_permission_error)
    with pytest.raises(PermissionError):
        _corrupt_cache_dataset(tmp_path).get_data()

    assert pickle_file.exists()
