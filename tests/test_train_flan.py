import tempfile
import unittest
from pathlib import Path
from train_flan import select_examples, parse_args


class TrainingTests(unittest.TestCase):
    def test_filter(self):
        rows = [{'target_tier':'Deep cut'}, {'target_tier':'Plankton'}]
        self.assertEqual(select_examples(rows, 'A'), rows)
        self.assertEqual(select_examples(rows, 'C'), rows)
        self.assertEqual(select_examples(rows, 'B'), rows[:1])
        with self.assertRaises(ValueError): select_examples(rows, 'invalid')

    def test_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp)/'new')
            a = parse_args(['--stage','A','--output-dir',output])
            self.assertEqual(a.steps,1000)
            b = parse_args(['--stage','B','--output-dir',output,'--parent-adapter',tmp])
            self.assertEqual(b.steps,300)
            for extra in [[], ['--parent-adapter',tmp,'--steps','0']]:
                with self.assertRaises(SystemExit):
                    parse_args(['--stage','B','--output-dir',output]+extra)

