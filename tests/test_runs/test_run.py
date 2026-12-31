# License: BSD 3-Clause
from __future__ import annotations

import os
import random
from time import time
from types import SimpleNamespace

import numpy as np
import pytest
import xmltodict
from openml_sklearn import SklearnExtension
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import openml
from openml import OpenMLRun
from openml.testing import SimpleImputer, TestBase


def _run_with_predictions(monkeypatch, labels, rows, confidence_order=None, task_type=None):
    """Create a run from rows of (fold, probability per label, prediction, truth)."""
    if confidence_order is None:
        confidence_order = labels
    attributes = [("repeat", "NUMERIC"), ("fold", "NUMERIC")]
    attributes += [(f"confidence.{label}", "NUMERIC") for label in confidence_order]
    attributes += [("prediction", labels), ("correct", labels), ("truth", labels)]
    data = [
        [0, fold, *(probs[label] for label in confidence_order), prediction, truth, truth]
        for fold, probs, prediction, truth in rows
    ]
    run = OpenMLRun(task_id=1, flow_id=None, dataset_id=None, data_content=data)
    if task_type is None:
        task_type = openml.tasks.TaskType.SUPERVISED_CLASSIFICATION
    task = SimpleNamespace(task_type_id=task_type)
    monkeypatch.setattr("openml.runs.run.get_task", lambda _: task)
    monkeypatch.setattr(
        run, "_generate_arff_dict", lambda: {"attributes": attributes, "data": data}
    )
    return run


# Every row is predicted "no", but the probabilities rank fold 0 perfectly and fold 1 inversely.
BINARY_ROWS = [
    (0, {"no": 0.9, "yes": 0.1}, "no", "no"),
    (0, {"no": 0.6, "yes": 0.4}, "no", "yes"),
    (1, {"no": 0.6, "yes": 0.4}, "no", "no"),
    (1, {"no": 0.9, "yes": 0.1}, "no", "yes"),
]


# "yes" first is not alphabetical, and makes "no" the second (positive) class.
@pytest.mark.parametrize("labels", [["no", "yes"], ["yes", "no"]])
@pytest.mark.parametrize("confidence_order", [["no", "yes"], ["yes", "no"]])
def test_get_metric_fn_use_probs_binary(monkeypatch, labels, confidence_order):
    run = _run_with_predictions(monkeypatch, labels, BINARY_ROWS, confidence_order)

    assert run.get_metric_fn(roc_auc_score, use_probs=True).tolist() == [1.0, 0.0]
    np.testing.assert_allclose(
        run.get_metric_fn(log_loss, use_probs=True),
        [-np.log([0.9, 0.4]).mean(), -np.log([0.6, 0.1]).mean()],
    )


def test_get_metric_fn_uses_labels_by_default(monkeypatch):
    run = _run_with_predictions(monkeypatch, ["no", "yes"], BINARY_ROWS)

    assert run.get_metric_fn(accuracy_score).tolist() == [0.5, 0.5]
    assert run.get_metric_fn(roc_auc_score).tolist() == [0.5, 0.5]


def test_get_metric_fn_use_probs_multiclass_with_class_missing_from_fold(monkeypatch):
    rows = [
        (0, {"c": 0.7, "a": 0.2, "b": 0.1}, "c", "c"),
        (0, {"c": 0.3, "a": 0.6, "b": 0.1}, "a", "a"),
    ]
    run = _run_with_predictions(
        monkeypatch, ["c", "a", "b"], rows, confidence_order=["a", "b", "c"]
    )

    scores = run.get_metric_fn(log_loss, kwargs={"labels": range(3)}, use_probs=True)

    np.testing.assert_allclose(scores, [-np.log([0.7, 0.6]).mean()])


def test_get_metric_fn_use_probs_requires_confidences(monkeypatch):
    run = _run_with_predictions(monkeypatch, ["no", "yes"], BINARY_ROWS, confidence_order=["no"])

    with pytest.raises(ValueError, match=r"missing attributes: \['confidence.yes'\]"):
        run.get_metric_fn(roc_auc_score, use_probs=True)


def test_get_metric_fn_use_probs_rejects_regression(monkeypatch):
    run = _run_with_predictions(
        monkeypatch,
        ["no", "yes"],
        BINARY_ROWS,
        task_type=openml.tasks.TaskType.SUPERVISED_REGRESSION,
    )

    with pytest.raises(ValueError, match="only supported for classification"):
        run.get_metric_fn(mean_squared_error, use_probs=True)


class TestRun(TestBase):
    # Splitting not helpful, these test's don't rely on the server and take
    # less than 1 seconds

    @pytest.mark.skip(reason="Affected by lowered result limit #1757")
    @pytest.mark.test_server
    def test_tagging(self):
        runs = openml.runs.list_runs(size=1)
        assert not runs.empty, "Test server state is incorrect"
        run_id = runs["run_id"].iloc[0]
        run = openml.runs.get_run(run_id)
        # tags can be at most 64 alphanumeric (+ underscore) chars
        unique_indicator = str(time()).replace(".", "")
        tag = f"test_tag_TestRun_{unique_indicator}"
        runs = openml.runs.list_runs(tag=tag)
        assert len(runs) == 0
        run.push_tag(tag)
        runs = openml.runs.list_runs(tag=tag)
        assert len(runs) == 1
        assert run_id in runs["run_id"]
        run.remove_tag(tag)
        runs = openml.runs.list_runs(tag=tag)
        assert len(runs) == 0

    @staticmethod
    def _test_prediction_data_equal(run, run_prime):
        # Determine which attributes are numeric and which not
        num_cols = np.array(
            [d_type == "NUMERIC" for _, d_type in run._generate_arff_dict()["attributes"]],
        )
        # Get run data consistently
        #   (For run from server, .data_content does not exist)
        run_data_content = run.predictions.values
        run_prime_data_content = run_prime.predictions.values

        # Assert numeric and string parts separately
        numeric_part = np.array(run_data_content[:, num_cols], dtype=float)
        numeric_part_prime = np.array(run_prime_data_content[:, num_cols], dtype=float)
        string_part = run_data_content[:, ~num_cols]
        string_part_prime = run_prime_data_content[:, ~num_cols]
        np.testing.assert_array_almost_equal(numeric_part, numeric_part_prime)
        np.testing.assert_array_equal(string_part, string_part_prime)

    def _test_run_obj_equals(self, run, run_prime):
        for dictionary in ["evaluations", "fold_evaluations", "sample_evaluations"]:
            if getattr(run, dictionary) is not None:
                self.assertDictEqual(getattr(run, dictionary), getattr(run_prime, dictionary))  # noqa: PT009
            else:
                # should be none or empty
                other = getattr(run_prime, dictionary)
                if other is not None:
                    self.assertDictEqual(other, {})  # noqa: PT009
        assert run._to_xml() == run_prime._to_xml()
        self._test_prediction_data_equal(run, run_prime)

        # Test trace
        run_trace_content = run.trace.trace_to_arff()["data"] if run.trace is not None else None

        if run_prime.trace is not None:
            run_prime_trace_content = run_prime.trace.trace_to_arff()["data"]
        else:
            run_prime_trace_content = None

        if run_trace_content is not None:

            def _check_array(array, type_):
                for line in array:
                    for entry in line:
                        assert isinstance(entry, type_)

            int_part = [line[:3] for line in run_trace_content]
            _check_array(int_part, int)
            int_part_prime = [line[:3] for line in run_prime_trace_content]
            _check_array(int_part_prime, int)

            float_part = np.array(
                np.array(run_trace_content)[:, 3:4],
                dtype=float,
            )
            float_part_prime = np.array(
                np.array(run_prime_trace_content)[:, 3:4],
                dtype=float,
            )
            bool_part = [line[4] for line in run_trace_content]
            bool_part_prime = [line[4] for line in run_prime_trace_content]
            for bp, bpp in zip(bool_part, bool_part_prime, strict=False):
                assert bp in ["true", "false"]
                assert bpp in ["true", "false"]
            string_part = np.array(run_trace_content)[:, 5:]
            string_part_prime = np.array(run_prime_trace_content)[:, 5:]

            np.testing.assert_array_almost_equal(int_part, int_part_prime)
            np.testing.assert_array_almost_equal(float_part, float_part_prime)
            assert bool_part == bool_part_prime
            np.testing.assert_array_equal(string_part, string_part_prime)
        else:
            assert run_prime_trace_content is None

    @pytest.mark.sklearn
    @pytest.mark.test_server
    def test_to_from_filesystem_vanilla(self):
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("classifier", DecisionTreeClassifier(max_depth=1)),
            ],
        )
        task = openml.tasks.get_task(119)  # diabetes; crossvalidation
        run = openml.runs.run_model_on_task(
            model=model,
            task=task,
            add_local_measures=False,
            upload_flow=True,
        )

        cache_path = os.path.join(  # noqa: PTH118
            self.workdir,
            "runs",
            str(random.getrandbits(128)),
        )
        run.to_filesystem(cache_path)

        run_prime = openml.runs.OpenMLRun.from_filesystem(cache_path)
        # The flow has been uploaded to server, so only the reference flow_id should be present
        assert run_prime.flow_id is not None
        assert run_prime.flow is None
        self._test_run_obj_equals(run, run_prime)
        run_prime.publish()
        TestBase._mark_entity_for_removal("run", run_prime.run_id)
        TestBase.logger.info(
            f"collected from {__file__.split('/')[-1]}: {run_prime.run_id}",
        )

    @pytest.mark.sklearn
    @pytest.mark.flaky
    @pytest.mark.test_server
    def test_to_from_filesystem_search(self):
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("classifier", DecisionTreeClassifier(max_depth=1)),
            ],
        )
        model = GridSearchCV(
            estimator=model,
            param_grid={
                "classifier__max_depth": [1, 2, 3, 4, 5],
                "imputer__strategy": ["mean", "median"],
            },
        )

        task = openml.tasks.get_task(119)  # diabetes; crossvalidation
        run = openml.runs.run_model_on_task(
            model=model,
            task=task,
            add_local_measures=False,
        )

        cache_path = os.path.join(self.workdir, "runs", str(random.getrandbits(128)))  # noqa: PTH118
        run.to_filesystem(cache_path)

        run_prime = openml.runs.OpenMLRun.from_filesystem(cache_path)
        self._test_run_obj_equals(run, run_prime)
        run_prime.publish()
        TestBase._mark_entity_for_removal("run", run_prime.run_id)
        TestBase.logger.info(
            f"collected from {__file__.split('/')[-1]}: {run_prime.run_id}",
        )

    @pytest.mark.sklearn
    @pytest.mark.test_server
    def test_to_from_filesystem_no_model(self):
        model = Pipeline(
            [("imputer", SimpleImputer(strategy="mean")), ("classifier", DummyClassifier())],
        )
        task = openml.tasks.get_task(119)  # diabetes; crossvalidation
        run = openml.runs.run_model_on_task(model=model, task=task, add_local_measures=False)

        cache_path = os.path.join(self.workdir, "runs", str(random.getrandbits(128)))  # noqa: PTH118
        run.to_filesystem(cache_path, store_model=False)
        # obtain run from filesystem
        openml.runs.OpenMLRun.from_filesystem(cache_path, expect_model=False)
        # assert default behaviour is throwing an error
        with self.assertRaises(ValueError, msg="Could not find model.pkl"):  # noqa: PT027
            openml.runs.OpenMLRun.from_filesystem(cache_path)

    @staticmethod
    def _cat_col_selector(X):
        return X.select_dtypes(include=["object", "category"]).columns

    @staticmethod
    def _get_models_tasks_for_tests():
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder

        basic_preprocessing = [
            (
                "cat_handling",
                ColumnTransformer(
                    transformers=[
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore"),
                            TestRun._cat_col_selector,
                        )
                    ],
                    remainder="passthrough",
                ),
            ),
            ("imp", SimpleImputer()),
        ]
        model_clf = Pipeline(
            [
                *basic_preprocessing,
                ("classifier", DummyClassifier(strategy="prior")),
            ],
        )
        model_reg = Pipeline(
            [
                *basic_preprocessing,
                (
                    "regressor",
                    # LR because dummy does not produce enough float-like values
                    LinearRegression(),
                ),
            ],
        )

        task_clf = openml.tasks.get_task(119)  # diabetes; hold out validation
        task_reg = openml.tasks.get_task(733)  # quake; crossvalidation

        return [(model_clf, task_clf), (model_reg, task_reg)]

    @staticmethod
    def assert_run_prediction_data(task, run, model):
        # -- Get y_pred and y_true as it should be stored in the run
        n_repeats, n_folds, n_samples = task.get_split_dimensions()
        if (n_repeats > 1) or (n_samples > 1):
            raise ValueError("Test does not support this task type's split dimensions.")

        X, y = task.get_X_and_y()

        # Check correctness of y_true and y_pred in run
        for fold_id in range(n_folds):
            # Get data for fold
            _, test_indices = task.get_train_test_split_indices(repeat=0, fold=fold_id, sample=0)
            train_mask = np.full(len(X), True)  # noqa: FBT003
            train_mask[test_indices] = False

            # Get train / test
            X_train = X[train_mask]
            y_train = y[train_mask]
            X_test = X[~train_mask]
            y_test = y[~train_mask]

            # Get y_pred
            y_pred = model.fit(X_train, y_train).predict(X_test)

            # Get stored data for fold
            saved_fold_data = run.predictions[run.predictions["fold"] == fold_id].sort_values(
                by="row_id",
            )
            saved_y_pred = saved_fold_data["prediction"].values
            gt_key = "truth" if "truth" in list(saved_fold_data) else "correct"
            saved_y_test = saved_fold_data[gt_key].values

            assert_method = np.testing.assert_array_almost_equal
            if task.task_type == "Supervised Classification":
                assert_method = np.testing.assert_array_equal
            y_test = y_test.values

            # Assert correctness
            assert_method(y_pred, saved_y_pred)
            assert_method(y_test, saved_y_test)

    @pytest.mark.sklearn
    @pytest.mark.test_server
    def test_publish_with_local_loaded_flow(self):
        """
        Publish a run tied to a local flow after it has first been saved to
         and loaded from disk.
        """
        extension = SklearnExtension()

        for model, task in self._get_models_tasks_for_tests():
            # Make sure the flow does not exist on the server yet.
            flow = extension.model_to_flow(model)
            self._add_sentinel_to_flow_name(flow)
            assert not openml.flows.flow_exists(flow.name, flow.external_version)

            run = openml.runs.run_flow_on_task(
                flow=flow,
                task=task,
                add_local_measures=False,
                upload_flow=False,
            )

            # Make sure that the flow has not been uploaded as requested.
            assert not openml.flows.flow_exists(flow.name, flow.external_version)

            # Make sure that the prediction data stored in the run is correct.
            self.assert_run_prediction_data(task, run, clone(model))

            cache_path = os.path.join(self.workdir, "runs", str(random.getrandbits(128)))  # noqa: PTH118
            run.to_filesystem(cache_path)
            # obtain run from filesystem
            loaded_run = openml.runs.OpenMLRun.from_filesystem(cache_path)
            loaded_run.publish()

            # Clean up
            TestBase._mark_entity_for_removal("run", loaded_run.run_id)
            TestBase.logger.info(
                f"collected from {__file__.split('/')[-1]}: {loaded_run.run_id}",
            )

            # make sure the flow is published as part of publishing the run.
            assert openml.flows.flow_exists(flow.name, flow.external_version)
            openml.runs.get_run(loaded_run.run_id)

    @pytest.mark.sklearn
    @pytest.mark.test_server
    @pytest.mark.skip(reason="https://github.com/openml/openml-python/issues/1586")
    def test_offline_and_online_run_identical(self):
        extension = SklearnExtension()

        for model, task in self._get_models_tasks_for_tests():
            # Make sure the flow does not exist on the server yet.
            flow = extension.model_to_flow(model)
            self._add_sentinel_to_flow_name(flow)
            assert not openml.flows.flow_exists(flow.name, flow.external_version)

            run = openml.runs.run_flow_on_task(
                flow=flow,
                task=task,
                add_local_measures=False,
                upload_flow=False,
            )

            # Make sure that the flow has not been uploaded as requested.
            assert not openml.flows.flow_exists(flow.name, flow.external_version)

            # Load from filesystem
            cache_path = os.path.join(self.workdir, "runs", str(random.getrandbits(128)))  # noqa: PTH118
            run.to_filesystem(cache_path)
            loaded_run = openml.runs.OpenMLRun.from_filesystem(cache_path)

            # Assert identical for offline - offline
            self._test_run_obj_equals(run, loaded_run)

            # Publish and test for offline - online
            run.publish()
            assert openml.flows.flow_exists(flow.name, flow.external_version)

            try:
                online_run = openml.runs.get_run(run.run_id, ignore_cache=True)
                self._test_prediction_data_equal(run, online_run)
            finally:
                # Clean up
                TestBase._mark_entity_for_removal("run", run.run_id)
                TestBase.logger.info(
                    f"collected from {__file__.split('/')[-1]}: {loaded_run.run_id}",
                )

    def test_run_setup_string_included_in_xml(self):
        SETUP_STRING = "setup-string"
        run = OpenMLRun(
            task_id=0,
            flow_id=None,  # if not none, flow parameters are required.
            dataset_id=0,
            setup_string=SETUP_STRING,
        )
        xml = run._to_xml()
        run_dict = xmltodict.parse(xml)["oml:run"]
        assert "oml:setup_string" in run_dict
        assert run_dict["oml:setup_string"] == SETUP_STRING

        recreated_run = openml.runs.functions._create_run_from_xml(xml, from_server=False)
        assert recreated_run.setup_string == SETUP_STRING
