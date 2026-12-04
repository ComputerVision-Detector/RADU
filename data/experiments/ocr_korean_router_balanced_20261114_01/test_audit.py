"""Server integration: derive new metadata even when prior experiment has none."""
import pathlib,shutil,tempfile,unittest
from unittest.mock import patch
import audit,common
class AuditTests(unittest.TestCase):
    def test_strata_are_derived_from_old_train_not_expected_as_previous_files(self):
        with tempfile.TemporaryDirectory(prefix='audit-fixture-',dir=common.ROOT) as d:
            root=pathlib.Path(d)
            for n in ['PLAN.md','protocol.py','guard_net.py','previous_guard_net.py','fit.py','audit.py','common.py']:
                shutil.copyfile(common.ROOT/n,root/n)
            with patch.object(audit,'ROOT',root),patch.object(common,'ROOT',root):
                try:audit.main()
                except FileNotFoundError as e:self.fail('new strata metadata must be derived without a previous strata file: '+str(e))
                rows=common.read(root/'train-strata.json');rule=common.read(root/'strata-rule.json')
                self.assertEqual(len(rows),11875);self.assertEqual(rule['train_counts'],dict(korean=1400,english_text=9193,math_code=1282))
                self.assertEqual(len(common.read(root/'train-rows.json')),11875)
if __name__=='__main__':unittest.main()
