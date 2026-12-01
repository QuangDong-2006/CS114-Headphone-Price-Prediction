"""Regression checks for split isolation and inference-time preprocessing.

Run from the project root: python -m unittest discover -s tests -v
"""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chung


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = chung.doc_du_lieu_tho()
        cls.clean, _, _ = chung.lam_sach(cls.raw)
        cls.abt, cls.manifest = chung.tao_phan_hoach(cls.clean)
        cls.parts = chung.doc_phan_hoach(cls.abt)

    def fixtures(self):
        """Independent examples covering applicable versus inapplicable blanks."""
        frame = pd.concat([self.raw.iloc[[0]]] * 4, ignore_index=True)
        frame['ID'] = ['fixture_0', 'fixture_1', 'fixture_2', 'fixture_3']
        frame['Brand'] = ['Example'] * len(frame)
        frame['Model'] = ['Model A', 'Model B', 'Model C', 'Model D']
        frame['Type'] = ['Wired', 'Wireless', 'Wireless', 'Wireless']
        frame['Connectivity'] = ['3.5mm', 'Bluetooth', 'Bluetooth', 'Bluetooth']
        frame['Battery (hrs)'] = [np.nan, 24.0, np.nan, 30.0]
        frame['Cable Length (m)'] = [1.5, np.nan, np.nan, np.nan]
        frame['BT Version'] = [np.nan, 'Multipoint 5.3', np.nan, '5.2']
        frame['Codecs'] = [np.nan, 'aptX HD,SBC', np.nan, 'NEW-CODEC']
        frame['Charging Port'] = [np.nan, 'USB-C', 'USB-C', 'USB-C']
        frame['Water Rating'] = ['None', 'IPX4', 'None', 'None']
        frame['Microphone'] = ['False', 'True', 'False', 'True']
        return frame

    def test_csv_preserves_literal_none_and_structural_blanks(self):
        self.assertGreater((self.raw['Water Rating'] == 'None').sum(), 0)
        self.assertFalse(self.raw['Water Rating'].isna().any())
        wired = self.raw['Type'].eq('Wired')
        wireless = self.raw['Type'].eq('Wireless')
        self.assertTrue(self.raw.loc[wired, 'Battery (hrs)'].isna().all())
        self.assertTrue(self.raw.loc[wireless, 'Cable Length (m)'].isna().all())

    def test_cleaning_groups_aliases_but_keeps_conflicting_records(self):
        frame = self.fixtures()
        frame.loc[0, ['Brand', 'Model']] = [' HiFiMAN ', ' Test  Model ']
        frame.loc[1, ['Brand', 'Model']] = ['HIFIMAN', 'test\tmodel']
        frame.loc[2, ['Brand', 'Model']] = ['Other Brand', 'Test Model']
        frame.loc[1, chung.TARGET_COLUMN] = frame.loc[0, chung.TARGET_COLUMN] + 10
        original = frame.copy(deep=True)
        clean, _, _ = chung.lam_sach(frame)
        self.assertEqual(len(clean), len(frame))
        indexed = clean.set_index('ID')
        self.assertEqual(indexed.loc['fixture_0', 'product_group_id'],
                         indexed.loc['fixture_1', 'product_group_id'])
        self.assertNotEqual(indexed.loc['fixture_0', 'product_group_id'],
                            indexed.loc['fixture_2', 'product_group_id'])
        pd.testing.assert_frame_equal(frame, original)

    def test_holdout_and_each_saved_fold_have_no_shared_groups(self):
        train = self.parts['train']
        test = self.parts['test']
        self.assertFalse(set(train['product_group_id']) & set(test['product_group_id']))
        self.assertFalse(set(train['ID']) & set(test['ID']))
        self.assertEqual(len(train) + len(test), len(self.clean))
        validation_seen = np.zeros(len(train), dtype=int)
        for training_idx, validation_idx in self.parts['cv']:
            validation_seen[validation_idx] += 1
            training_groups = set(train.iloc[training_idx]['product_group_id'])
            validation_groups = set(train.iloc[validation_idx]['product_group_id'])
            self.assertFalse(training_groups & validation_groups)
            self.assertEqual(train.iloc[validation_idx]['fold'].nunique(), 1)
        np.testing.assert_array_equal(validation_seen, np.ones(len(train), dtype=int))
        self.assertTrue(test['fold'].eq(-1).all())

    def test_repartition_is_reproducible_and_does_not_use_price(self):
        repeated, _ = chung.tao_phan_hoach(self.clean)
        changed_price = self.clean.copy(deep=True)
        changed_price[chung.TARGET_COLUMN] = np.arange(len(changed_price)) + 10000.0
        repriced, _ = chung.tao_phan_hoach(changed_price)
        columns = ['ID', 'product_group_id', 'split', 'fold']
        expected = self.abt[columns].sort_values('ID').reset_index(drop=True)
        pd.testing.assert_frame_equal(expected,
            repeated[columns].sort_values('ID').reset_index(drop=True))
        pd.testing.assert_frame_equal(expected,
            repriced[columns].sort_values('ID').reset_index(drop=True))

    def test_features_distinguish_not_applicable_from_unknown(self):
        features = chung.tao_preprocessor().named_steps['build_features'].fit_transform(self.fixtures())
        self.assertEqual(features.loc[0, 'Battery (hrs)'], 0)
        self.assertEqual(features.loc[0, 'bt_version_num'], 0)
        self.assertEqual(features.loc[1, 'Cable Length (m)'], 0)
        self.assertTrue(np.isnan(features.loc[2, 'Battery (hrs)']))
        self.assertTrue(np.isnan(features.loc[2, 'bt_version_num']))
        self.assertEqual(features.loc[1, 'bt_version_num'], 5.3)
        self.assertEqual(features.loc[1, 'has_multipoint'], 1)
        self.assertEqual(features.loc[0, 'Water Rating'], 'None')
        self.assertEqual(features.loc[0, 'Microphone'], 0)
        self.assertEqual(features.loc[1, 'Microphone'], 1)

    def test_codec_tokens_are_not_substring_matches(self):
        features = chung.tao_preprocessor().named_steps['build_features'].fit_transform(self.fixtures())
        self.assertEqual(features.loc[1, 'codec_aptx_hd'], 1)
        self.assertEqual(features.loc[1, 'codec_sbc'], 1)
        self.assertEqual(features.loc[1, 'codec_aptx'], 0)
        self.assertEqual(features.loc[1, 'codec_aptx_adaptive'], 0)
        self.assertEqual(features.loc[0, 'codecs_missing'], 0)
        self.assertEqual(features.loc[2, 'codecs_missing'], 1)
        self.assertEqual(features.loc[3, 'codec_unknown'], 1)

    def test_preprocessor_ignores_target_metadata_and_accepts_unseen_brand(self):
        frame = self.fixtures()
        prep = chung.tao_preprocessor()
        prep.fit(frame)
        before = prep.transform(frame)
        changed = frame.copy(deep=True)
        for column in ['ID', 'Model', 'Connectivity', 'Primary Use']:
            changed[column] = 'arbitrary excluded information'
        for column in [chung.TARGET_COLUMN, 'Avg Rating', 'Review Count']:
            changed[column] = 1e9
        np.testing.assert_allclose(before, prep.transform(changed))
        inference = frame.loc[[1], list(chung.CORE_FEATURE_COLUMNS)].copy()
        inference['Brand'] = 'Brand never observed during fit'
        inference['Battery (hrs)'] = np.nan
        transformed = prep.transform(inference)
        self.assertEqual(transformed.shape[1], before.shape[1])
        self.assertTrue(np.isfinite(transformed).all())

    def test_numeric_statistics_are_fit_only_on_training_rows(self):
        frame = self.fixtures().iloc[:2].copy()
        frame['Weight (g)'] = [10.0, 30.0]
        prep = chung.tao_preprocessor()
        training_values = prep.fit_transform(frame)
        names = list(prep.get_feature_names_out())
        weight_indices = [i for i, name in enumerate(names)
                          if name == 'numeric__Weight (g)']
        self.assertEqual(len(weight_indices), 1)
        weight_idx = weight_indices[0]
        self.assertAlmostEqual(training_values[:, weight_idx].mean(), 0.0)
        held_out = frame.iloc[[0]].copy()
        held_out['Weight (g)'] = 1000.0
        test_value = prep.transform(held_out)[0, weight_idx]
        self.assertAlmostEqual(test_value, 98.0)
        np.testing.assert_allclose(training_values, prep.transform(frame))

    def test_new_inference_missing_value_has_a_flag_and_train_only_imputation(self):
        frame = self.fixtures().iloc[:2].copy()
        frame['Weight (g)'] = [10.0, 30.0]
        prep = chung.tao_preprocessor().fit(frame)
        names = list(prep.get_feature_names_out())
        numeric_index = names.index('numeric__Weight (g)')
        missing_index = names.index('missing__missingindicator_Weight (g)')
        self.assertTrue((prep.transform(frame)[:, missing_index] == 0).all())
        inference = frame.iloc[[1]].copy()
        inference['Weight (g)'] = np.nan
        transformed = prep.transform(inference)
        self.assertAlmostEqual(transformed[0, numeric_index], 0.0)
        self.assertEqual(transformed[0, missing_index], 1)

    def test_inference_validity_rules_match_cleaning_before_structural_fill(self):
        bad = self.fixtures()
        bad.loc[0, 'Weight (g)'] = -5.0
        bad.loc[0, 'Freq Low (Hz)'] = 30.0
        bad.loc[0, 'Freq High (Hz)'] = 20.0
        bad['Release Year'] = bad['Release Year'].astype(float)
        bad.loc[0, 'Release Year'] = 2020.5
        bad.loc[0, 'Warranty (yrs)'] = -1.0
        bad.loc[0, 'Sensitivity (dB)'] = -2.0
        bad.loc[0, 'Battery (hrs)'] = -10.0
        bad.loc[1, 'Battery (hrs)'] = -10.0
        bad.loc[1, 'Cable Length (m)'] = -1.0
        bad.loc[1, 'THD (%)'] = -0.01
        clean, _, _ = chung.lam_sach(bad)
        raw_features = chung.FeatureBuilder().fit_transform(bad)
        clean_features = chung.FeatureBuilder().fit_transform(clean)
        pd.testing.assert_frame_equal(raw_features, clean_features)
        for column in ['Weight (g)', 'Freq Low (Hz)', 'Freq High (Hz)',
                       'Release Year', 'Warranty (yrs)']:
            self.assertTrue(np.isnan(raw_features.loc[0, column]), column)
        self.assertEqual(raw_features.loc[0, 'Sensitivity (dB)'], -2.0)
        self.assertEqual(raw_features.loc[0, 'Battery (hrs)'], 0.0)
        self.assertEqual(raw_features.loc[1, 'Cable Length (m)'], 0.0)
        self.assertTrue(np.isnan(raw_features.loc[1, 'Battery (hrs)']))
        self.assertTrue(np.isnan(raw_features.loc[1, 'THD (%)']))
        prep = chung.tao_preprocessor().fit(self.fixtures())
        values = prep.transform(bad)
        names = list(prep.get_feature_names_out())
        self.assertEqual(values[0, names.index('missing__missingindicator_Weight (g)')], 1)
        self.assertEqual(values[1, names.index('missing__missingindicator_Battery (hrs)')], 1)
        self.assertEqual(values[0, names.index('missing__missingindicator_Battery (hrs)')], 0)
        self.assertTrue(np.isfinite(values).all())

    def test_brand_median_uses_training_targets_and_global_fallback(self):
        X = pd.DataFrame({'Brand': ['Brand A', 'brand a', 'Brand B']})
        model = chung.BrandMedianRegressor().fit(X, np.array([10.0, 30.0, 100.0]))
        query = pd.DataFrame({'Brand': [' BRAND A ', 'unseen brand']})
        np.testing.assert_allclose(model.predict(query), [20.0, 30.0])

    def test_metrics_and_oof_are_in_usd_and_validation_only(self):
        metrics = chung.tinh_thang_do(np.array([10.0, 20.0]), np.array([13.0, 16.0]))
        self.assertAlmostEqual(metrics['rmse_usd'], np.sqrt(12.5))
        self.assertAlmostEqual(metrics['mae_usd'], 3.5)
        X = pd.DataFrame({'Brand': ['A', 'A', 'B', 'B']})
        y = pd.Series([10.0, 30.0, 100.0, 300.0])
        cv = [(np.array([0, 1]), np.array([2, 3])),
              (np.array([2, 3]), np.array([0, 1]))]
        estimator = DummyRegressor(strategy='mean')
        folds, oof = chung.danh_gia_cv(estimator, X, y, cv,
            ids=pd.Series(['a', 'b', 'c', 'd']), groups=pd.Series(['A', 'A', 'B', 'B']))
        self.assertEqual(len(folds), 2)
        self.assertEqual(len(oof), len(y))
        predictions = oof.set_index('ID')['y_pred']
        np.testing.assert_allclose(predictions.loc[['a', 'b', 'c', 'd']],
                                   [200.0, 200.0, 20.0, 20.0])
        self.assertFalse(hasattr(estimator, 'constant_'))


if __name__ == '__main__':
    unittest.main()
