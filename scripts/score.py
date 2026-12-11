#!/usr/bin/env python3
"""Score saved predictions with the fixed report decoder (presence >= 0.2, temporal NMS 0.5, at most 10 moments).

    python scripts/score.py --input <output_root>/<name>/results [--datasets omtg_bench ...]

Writes <input>/scored/<dataset>/metrics.json and <input>/report_metrics.{json,csv}.
The paper tables use scripts/score_paper.py, which also reports the linear_weight_loo decoder.
"""
from pathlib import Path
import argparse
import csv
import json
import sys

import yaml

from _common import CODE, CONFIGS

sys.path[:0] = [str(CODE / 'report_metrics'), str(CODE)]
import consensus  # noqa: E402
from scorer import ScoredQuery, score_single, score_multi, empty_gt_stats, FRAME_BACKEND  # noqa: E402
from vtg.frame_eval import score_frame_records  # noqa: E402


def score_records(records, task):
    assert task in ('single', 'multi')
    ids = [str(r['sample_id']) for r in records]
    assert len(ids) == len(set(ids))
    queries = []
    for r in records:
        assert r['protocol_version'] == 'frame-v1'
        assert r['num_gt'] == len(r['gt_frame_spans'])
        decoded = consensus.decode(consensus.prepare(r['slots'], r['valid_length']), {'mode': 'baseline', 'alpha': 0})
        queries.append(ScoredQuery(query_id=str(r['sample_id']), task=task, scope='positive' if r['num_gt'] else 'empty_gt',
                                   gt_spans=r['gt_frame_spans'], top1=decoded['top1'], committed=decoded['committed'],
                                   candidates=decoded['candidates'], parse_status='ok', n_pred_raw=len(r['slots'])))
    metrics = (score_single if task == 'single' else score_multi)(queries, FRAME_BACKEND)
    positive = sum(q.scope == 'positive' for q in queries)
    return {'queries': len(records), 'task': task, 'metrics': metrics, 'empty_gt_report': empty_gt_stats(queries, FRAME_BACKEND),
            'mean_submitted_on_positive': sum(len(q.committed) for q in queries if q.scope == 'positive') / max(1, positive),
            'frame_metrics': score_frame_records(records, presence_threshold=.2, nms_threshold=.5, max_candidates=10)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', required=True)
    p.add_argument('--datasets', nargs='+')
    a = p.parse_args()
    settings = yaml.safe_load((CONFIGS / 'evaluation.yaml').read_text())
    fixed = (settings['presence_threshold'], settings['nms_threshold'], settings['max_candidates'], settings['postprocessor'])
    assert fixed == (.2, .5, 10, 'original'), 'This scorer keeps the fixed decoding protocol'
    root = Path(a.input)
    summary = {}
    rows = []
    for ds in a.datasets or settings['datasets']:
        source = root / ds / 'frame_predictions.jsonl'
        records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        meta = json.loads((root / ds / 'eval_summary.json').read_text())
        assert len(records) == meta['n_queries']
        kind = settings['datasets'][ds]
        if kind != 'split_single_multi':
            groups = [(ds, kind, records)]
        else:
            groups = [(ds + '_single', 'single', [r for r in records if r['num_gt'] == 1]),
                      (ds + '_multi', 'multi', [r for r in records if r['num_gt'] >= 2])]
        for name, task, group in groups:
            value = score_records(group, task)
            value.update(dataset=name, source_predictions=str(source),
                         scoring={'presence_threshold': .2, 'nms_threshold': .5, 'max_candidates': 10, 'postprocessor': 'original'})
            out = root / 'scored' / name
            out.mkdir(parents=True, exist_ok=True)
            (out / 'metrics.json').write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
            summary[name] = value['metrics']
            rows.append({'dataset': name, 'queries': len(group), **value['metrics']['new'],
                         'tf1_0.5': value['metrics']['old'].get('tf1_0.5')})
    (root / 'report_metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (root / 'report_metrics.csv').open('w') as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'groups': len(summary), 'results': str(root / 'report_metrics.json')}))


if __name__ == '__main__':
    main()
