import json
import tempfile
import unittest
from pathlib import Path
from shared_experiments import prepare_data, load_examples, load_inputs, generate_predictions, format_prompt

class SharedTests(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            sample=[dict(date='2026-10-01',prompts=[dict(q='Café plants',tiers=[dict(name='Deep cut',picks=['  034 avocado ', '034 avocado','Too clever (2) Iran',''])])])]
            full=[dict(dive_id='2026-11-01',questions=[dict(prompt_id='prompt-p1',question='Animals',answers=[dict(rarity='Plankton',valid_answers=['Cat'])])])]
            for name,obj in [('sample',sample),('full',full)]:
                (p/name).write_text(json.dumps(obj),encoding='utf-8')
            prepare_data(p/'sample',p/'full',p/'data')
            examples=load_examples('train',p/'data')
            self.assertEqual([r['target_answer'] for r in examples],['034 avocado'])
            self.assertIn('Café',examples[0]['input_text'])
            self.assertEqual(examples[0]['input_text'],format_prompt('Café plants','Deep cut'))
            self.assertNotIn('answers',load_inputs('dev',data_dir=p/'data')[0])
            class Fake:
                name='fake'
                def generate(self,request,n,seed):
                    self.request=request
                    return ['Cat']*n
            candidate=Fake()
            predictions=generate_predictions(candidate,'dev',p/'run',data_dir=p/'data')
            self.assertTrue(predictions.exists())
            self.assertNotIn('answers',candidate.request)
            with self.assertRaises(ValueError): load_examples('test',p/'data')
            with self.assertRaises(FileExistsError): prepare_data(p/'sample',p/'full',p/'data')
            class Bad(Fake):
                def generate(self,*args): return []
            with self.assertRaises(ValueError): generate_predictions(Bad(),'dev',p/'bad',data_dir=p/'data')
            self.assertFalse(json.loads((p/'bad/run.json').read_text())['complete'])

if __name__=='__main__': unittest.main()
