import unittest
from src.evaluation.shared_benchmark_report import segments, bootstrap
from src.evaluation.ocr_metrics import score, normalize


class ReportMathTests(unittest.TestCase):
    def test_alignment_preserves_reference_and_prediction_even_for_code(self):
        reference='가\n a <script> X ×'
        prediction='가  b </script> x'
        parts=segments(reference,prediction)
        self.assertEqual(''.join(x['text'] for x in parts if x['kind']!='extra'),normalize(reference))
        self.assertEqual(''.join(x['text'] for x in parts if x['kind']!='missing'),normalize(prediction))

    def test_paired_bootstrap_recomputes_micro_denominator(self):
        # Ten errors on a long page versus one on a short page: micro and macro differ.
        rows=[{'paddle':score('a'*100,'b'*10+'a'*90),'hybrid':score('a'*100,'a'*100)},
              {'paddle':score('a','a'),'hybrid':score('a','b')}]
        result=bootstrap(rows,1000)
        self.assertEqual(result,bootstrap(rows,1000))
        low,high=result['cer_reduction_pp_95ci']
        self.assertEqual(low,-100)
        self.assertEqual(high,10)
        self.assertIsNone(bootstrap([]))


if __name__=='__main__':unittest.main()
