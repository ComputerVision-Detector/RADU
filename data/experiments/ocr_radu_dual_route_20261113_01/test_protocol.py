import unittest
import protocol

class ProtocolTests(unittest.TestCase):
    def test_public_training_excludes_korean_replay_and_structure_completion(self):
        manifests=[dict(id='fc_a:p1',split='train',completion='STRUCTURE ONLY')]
        rows=[dict(id='r1',page_id='fc_a:p1',domain='fc_a',text='i=0'),dict(id='r2',page_id='hf:p2',domain='mixed',text='한글')]
        chosen=protocol.public_training(rows,manifests)
        self.assertEqual([r['text'] for r in chosen],['i=0'])
        self.assertEqual(manifests[0]['completion'],'STRUCTURE ONLY')

    def test_training_rejects_page_not_in_manifest_train(self):
        with self.assertRaises(ValueError):protocol.public_training([dict(page_id='fc_a:test1',domain='fc_a',text='X')],[dict(id='fc_a:test1',split='test')])

    def test_no_qualified_combination_disables_new_adapter(self):
        r=protocol.select_combination([dict(eligible=False,rank=0.01,diagram_choices=99,epoch=1,policy=dict(threshold=.5))])
        self.assertFalse(r['policy']['enabled'])
        self.assertFalse(r['adopt'])
        self.assertEqual(r['diagram_choices'],0)

    def test_selection_uses_eligible_validation_only_with_fewer_switches_tie(self):
        candidates=[dict(eligible=False,rank=.001,diagram_choices=100,epoch=1,policy={}),dict(eligible=True,rank=.2,diagram_choices=12,epoch=1,policy={}),dict(eligible=True,rank=.2,diagram_choices=10,epoch=2,policy={})]
        self.assertEqual(protocol.select_combination(candidates)['epoch'],2)

    def test_loss_mass_is_balanced_without_korean_samples(self):
        w=protocol.domain_weights(dict(fc_a=2,hdbpmn=8))
        self.assertAlmostEqual(w['fc_a']*2,w['hdbpmn']*8)

if __name__=='__main__':unittest.main()
