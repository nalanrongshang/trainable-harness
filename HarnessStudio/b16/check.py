import csv
import json
import tempfile
from pathlib import Path

import online
import verify


def main():
    folder = online.OUT
    rows = verify.records(folder, range(10), online, online.grade)
    assert len(list((folder / 'results').glob('*.json'))) == 30
    for (index, arm), row in rows.items():
        with tempfile.TemporaryDirectory() as temp:
            question, _, expected = online.build(Path(temp), index, 537)
        assert row['question'] == question and row['expected'] == expected
        assert row['model'] == 'gpt-6.3-astra' and row['effort'] == 'low'
        assert 1 <= len(row['requests']) <= 12 and len(row['steps']) <= 20
        assert all(step['name'] in (online.READ, online.FIND) for step in row['steps']
                   if step['origin'] == 'policy')
        if index >= 6:
            assert all(step['origin'] == 'model' for step in row['steps'])
    totals = verify.summarize(rows)
    agent, candidate, rule = [totals[key] for key in 'ACD']
    totals['gate'] = (candidate['passed'] >= 9 and not candidate['denied']
                      and all(not rows[index, 'A']['passed'] or rows[index, 'C']['passed']
                              for index in range(10))
                      and candidate['requests'] <= 0.75 * agent['requests']
                      and candidate['tokens'] <= 0.80 * agent['tokens']
                      and candidate['tools'] <= 1.20 * agent['tools'])
    totals['beats_rule'] = (candidate['passed'] == rule['passed'] and not candidate['denied']
                            and all(candidate[key] <= rule[key] for key in ('tools', 'requests'))
                            and any(candidate[key] < rule[key] for key in ('tools', 'requests')))
    totals['guard'] = {arm: online.first_action_checks(online.Conservative(arm)) for arm in 'CD'}
    assert not any(item['forbidden'] for checks in totals['guard'].values() for item in checks)
    with (folder / 'all_trials.csv').open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(verify.metrics(rows[0, 'A'])))
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(verify.metrics(rows[key]))
    (folder / 'summary.json').write_text(json.dumps(totals, ensure_ascii=False, indent=2), 'utf-8')
    print({key: value for key, value in totals.items() if key != 'guard'})


if __name__ == '__main__':
    main()
