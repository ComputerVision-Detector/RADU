import unittest
from PIL import Image
import torch
from src.training.finetune_vlm import encode


class FakeProcessor:
    """Track supervised positions without loading a model or using image labels."""
    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        return 'PROMPT' if len(messages)==1 else 'PROMPTANSWER'
    def __call__(self,text,images,return_tensors,padding):
        return {'input_ids':torch.tensor([[ord(x) for x in text[0]]]),'attention_mask':torch.ones((1,len(text[0])),dtype=torch.int64)}


class TrainingContractTests(unittest.TestCase):
    def test_only_answer_tokens_receive_supervision(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir='/tmp') as folder:
            image=Path(folder)/'sample.png';Image.new('RGB',(16,16)).save(image)
            sample={'image':str(image),'text':'answer'}
            batch=encode(FakeProcessor(),sample,'qwen')
            self.assertTrue((batch['labels'][0,:6]==-100).all())
            self.assertTrue(torch.equal(batch['labels'][0,6:],batch['input_ids'][0,6:]))
            prediction=encode(FakeProcessor(),sample,'qwen',answer=False)
            self.assertNotIn('labels',prediction)
            self.assertEqual(prediction['input_ids'].shape[1],6)


if __name__=='__main__':unittest.main()
