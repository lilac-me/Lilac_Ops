import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aisbench_result import number, read_result


class AISBenchResultTests(unittest.TestCase):
    def make_result(self, root, failures=0):
        path = Path(root)/'synthetic.json'
        values = {'Total Requests':8, 'Success Requests':8-failures,
                  'Failed Requests':failures, 'Total Input Tokens':16384,
                  'Total Generated Tokens':4096, 'Output Token Throughput':'1024 token/s',
                  'Request Throughput':'2 req/s', 'Benchmark Duration':'4000 ms'}
        path.write_text(json.dumps({k:{'total':v} for k,v in values.items()}))
        with path.with_suffix('.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['Performance Parameters','Stage','Average','P99','N'])
            for name in ['TTFT','TPOT','ITL','E2EL']:
                w.writerow([name,'total','10','12',8])
            w.writerow(['OutputTokenThroughput','total',777,999,8])
        return path

    def test_uses_service_throughput_and_preserves_unverified_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            r=read_result(self.make_result(d),8,16384,4096)
        self.assertEqual(r['metrics']['output_token_throughput'],1024)
        self.assertEqual(r['operator_acceptance'],'NOT_VERIFIED')

    def test_failed_requests_cannot_look_like_success(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'incomplete'):
                read_result(self.make_result(d,1),8,16384,4096)

    def test_changed_output_work_cannot_look_like_speedup(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'output_tokens'):
                read_result(self.make_result(d),8,16384,8192)

    def test_units_and_nonfinite_values_fail_closed(self):
        for value in ['nan','inf','-1','10 req/s',True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                number(value,'token/s')
        self.assertEqual(number('1.024e3 token/s','token/s'),1024)

    def test_first_token_only_uses_ttft_and_end_to_end_latency(self):
        with tempfile.TemporaryDirectory() as d:
            path=self.make_result(d)
            data=json.loads(path.read_text())
            data['Total Generated Tokens']['total']=8
            data['Output Token Throughput']['total']='2 token/s'
            path.write_text(json.dumps(data))
            csv_path=path.with_suffix('.csv')
            with csv_path.open(newline='') as f:
                reader=csv.DictReader(f)
                fields=reader.fieldnames
                rows=[r for r in reader if r['Performance Parameters'] in ('TTFT','E2EL')]
            with csv_path.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            metrics=read_result(path,8,16384,8)['metrics']
            self.assertEqual(metrics['output_tokens'],8)
            self.assertIn('ttft_p99_ms',metrics)
            self.assertNotIn('tpot_p99_ms',metrics)
            self.assertNotIn('itl_p99_ms',metrics)

    def test_inconsistent_service_throughput_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=self.make_result(d)
            data=json.loads(path.read_text())
            data['Output Token Throughput']['total']='2048 token/s'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'inconsistent'):
                read_result(path,8,16384,4096)


if __name__=='__main__':
    unittest.main()
