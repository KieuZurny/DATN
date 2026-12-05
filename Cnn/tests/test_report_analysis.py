import csv

import pytest

from Cnn.report_analysis import enrich_scenario_report


def make_report(tmp_path, predictions):
    directory = tmp_path / 'test_by_scenario/TH1/branch_A/seed_2026'
    directory.mkdir(parents=True)
    path = directory / 'predictions_test.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['frame_id', 'y_true', 'y_pred', 'snr', 'channel_type'])
        writer.writeheader()
        writer.writerows(predictions)
    return {'results': [{'scenario': 'TH1', 'branch': 'A', 'seed': 2026,
        'class_names': ['QPSK', '16QAM', '64QAM'], 'confusion_matrix': [[1, 1, 0], [0, 1, 0], [0, 0, 1]]}]}


def records():
    return [
        {'frame_id': 1, 'y_true': 0, 'y_pred': 1, 'snr': -2, 'channel_type': 'awgn'},
        {'frame_id': 2, 'y_true': 1, 'y_pred': 1, 'snr': 0, 'channel_type': 'rayleigh'},
        {'frame_id': 3, 'y_true': 2, 'y_pred': 2, 'snr': 8, 'channel_type': 'awgn'},
        {'frame_id': 4, 'y_true': 0, 'y_pred': 0, 'snr': 10, 'channel_type': 'awgn'},
    ]


def test_backfill_snr_matrices_preserves_exact_bins_channels_and_counts(tmp_path):
    report = enrich_scenario_report(tmp_path, make_report(tmp_path, records()))
    groups = report['results'][0]['confusion_matrices_by_snr']
    assert set(groups) == {'-2.0', '0.0', '8.0', '10.0'}
    assert groups['-2.0']['raw'][0][1] == 1
    assert groups['0.0']['by_channel']['rayleigh'][1][1] == 1
    assert 'awgn' not in groups['0.0']['by_channel']
    assert sum(sum(map(sum, g['raw'])) for g in groups.values()) == 4


@pytest.mark.parametrize('change', [
    {'snr': float('nan')}, {'y_pred': 9}, {'frame_id': 2},
])
def test_reject_invalid_prediction_provenance(tmp_path, change):
    predictions = records()
    predictions[0].update(change)
    with pytest.raises(ValueError):
        enrich_scenario_report(tmp_path, make_report(tmp_path, predictions))


def test_do_not_mix_prediction_file_with_another_confusion_report(tmp_path):
    report = make_report(tmp_path, records())
    report['results'][0]['confusion_matrix'][0][0] += 1
    with pytest.raises(ValueError, match='do not match'):
        enrich_scenario_report(tmp_path, report)


def test_missing_predictions_remain_unavailable(tmp_path):
    row = {'scenario': 'TH1', 'branch': 'A', 'seed': 2026, 'class_names': ['QPSK']}
    enrich_scenario_report(tmp_path, {'results': [row]})
    assert 'confusion_matrices_by_snr' not in row
