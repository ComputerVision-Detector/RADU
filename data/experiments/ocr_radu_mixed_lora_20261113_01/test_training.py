import unittest,torch,tempfile,pathlib,hashlib
import torch.nn.functional as F
try:import train_job as t
except ModuleNotFoundError:t=None
class TrainingTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(t,'training objective not implemented')
    def test_completion_loss_ignores_prompt_and_padding_and_shifts_once(self):
        logits=torch.tensor([[[2.,0.,0.],[0.,2.,0.],[0.,0.,2.],[2.,0.,0.],[0.,2.,0.]]],requires_grad=True)
        labels=torch.tensor([[-100,-100,1,2,-100]])
        loss=t.completion_losses(logits,labels)
        expected=F.cross_entropy(logits[0,1:3],torch.tensor([1,2]))
        self.assertTrue(torch.allclose(loss[0],expected))
        loss.sum().backward();self.assertEqual(float(logits.grad[0,0].abs().sum()),0);self.assertEqual(float(logits.grad[0,3:].abs().sum()),0)
    def test_domain_weighting_keeps_short_accumulation_window_sample_denominator(self):
        x=torch.tensor([1.,2.,3.],requires_grad=True);w=torch.tensor([2.,1.,.5])
        a=t.window_loss(x[:2],w[:2],3)+t.window_loss(x[2:],w[2:],3)
        b=(x*w).sum()/3;self.assertTrue(torch.allclose(a,b));a.backward();self.assertTrue(torch.allclose(x.grad,w/3))
    def test_no_completion_is_rejected(self):
        with self.assertRaises(ValueError):t.completion_losses(torch.zeros(1,3,4),torch.full((1,3),-100))
    def test_full_public_validation_failure_cannot_hide_in_risk_subset(self):
        m={d:dict(all=dict(cer=.1,failures=1,limits=1),clean=dict(cer=.1,failures=0,limits=0)) for d in ['mixed','fc_a','hdbpmn']}
        out=t.primary(m);self.assertEqual(out['hdbpmn']['failures'],1);self.assertEqual(out['hdbpmn']['limits'],1)
    def test_referenced_source_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=pathlib.Path(folder)/'source';p.write_bytes(b'original');h=hashlib.sha256(p.read_bytes()).hexdigest()
            t.verify_sources({str(p):h});p.write_bytes(b'changed')
            with self.assertRaises(AssertionError):t.verify_sources({str(p):h})
    def test_missing_or_incomplete_training_receipt_blocks_selection(self):
        with self.assertRaises(ValueError):t.validate_training_receipt(None,10)
        with self.assertRaises(ValueError):t.validate_training_receipt(dict(optimizer_steps=10,frozen_parameters_unchanged=False,adapter_max_change=.01,fresh_reload_matches=8),10)
        with self.assertRaises(ValueError):t.validate_training_receipt(dict(optimizer_steps=9,frozen_parameters_unchanged=True,adapter_max_change=.01,fresh_reload_matches=8),10)
        self.assertTrue(t.validate_training_receipt(dict(optimizer_steps=10,frozen_parameters_unchanged=True,adapter_max_change=.01,fresh_reload_matches=8),10))
if __name__=='__main__':unittest.main()
