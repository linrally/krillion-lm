"""Exercise notebook setup/data contracts without downloading ML dependencies."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from shared_experiments import prepare_data


NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/train_flan.ipynb'


def sources():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    return {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}


class TrainingNotebookTests(unittest.TestCase):
    def test_code_cells_compile_and_have_no_saved_execution(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        self.assertEqual(notebook['nbformat'], 4)
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), str(NOTEBOOK) + '#' + cell['id'], 'exec')
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])

    def test_split_audit_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = [dict(date='2026-10-01', prompts=[dict(q='Training question', tiers=[
                dict(name='Deep cut', picks=['A']), dict(name='Plankton', picks=['B'])])])]
            full = [dict(dive_id=date, questions=[dict(prompt_id='prompt-p1', question=text,
                    answers=[dict(rarity='Deep cut', valid_answers=['C'])])])
                    for date, text in [('2026-11-01', 'Development question'), ('2026-11-15', 'Test question')]]
            (root/'sample.json').write_text(json.dumps(sample), encoding='utf-8')
            (root/'full.json').write_text(json.dumps(full), encoding='utf-8')
            prepare_data(root/'sample.json', root/'full.json', root/'prepared')
            env = {'DATA_DIR': root/'prepared'}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(sources()['data'], env)
            self.assertEqual(len(env['train_examples']), 2)
            (root/'prepared/train_examples.json').write_text('[]', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                exec(sources()['data'], env)

    def test_stage_filtering_and_output_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [dict(target_tier='Deep cut'), dict(target_tier='Plankton')]
            env = dict(train_examples=rows, dev_examples=rows, LIMIT_EXAMPLES=None,
                       MODE='smoke',
                       torch=SimpleNamespace(utils=SimpleNamespace(data=SimpleNamespace(Dataset=object))),
                       STEPS={'A': 1000, 'B': 300, 'C': 300}, EFFECTIVE_BATCH_SIZE=16)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(sources()['datasets'], env)
            self.assertEqual(env['examples_for_stage']('A'), (rows, rows[:1]))
            self.assertEqual(env['examples_for_stage']('B'), (rows[:1], rows[:1]))
            self.assertEqual(env['examples_for_stage']('C'), (rows, rows[:1]))
            with self.assertRaises(ValueError):
                env['examples_for_stage']('test')
            env['OUTPUT_ROOT'] = Path(tmp)
            (Path(tmp)/'A').mkdir()
            exec(sources()['training-loop'], env)
            with self.assertRaises(FileExistsError):
                env['train_stage']('A')
            env.update(DATA_DIR=Path(tmp), digest=lambda path: 'expected-hash',
                       read=lambda path: {'complete': False, 'stage': 'A'})
            with self.assertRaisesRegex(ValueError, 'completed A'):
                env['train_stage']('B')
            env['read'] = lambda path: {
                'complete': True, 'stage': 'A', 'manifest_hash': 'wrong-hash'}
            with self.assertRaisesRegex(ValueError, 'dataset mismatch'):
                env['train_stage']('C')
            env['MODE'] = 'evaluate'
            with self.assertRaisesRegex(RuntimeError, 'never trains'):
                env['train_stage']('A')

    def test_evaluate_mode_uses_repo_without_creating_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(PROJECT=Path(tmp), IN_COLAB=False, Path=Path)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(sources()['config'], env)
            self.assertEqual(env['MODE'], 'evaluate')
            self.assertEqual(env['OUTPUT_ROOT'], Path(tmp)/'results/flan-abc-full-v1')
            self.assertFalse(env['USE_GOOGLE_DRIVE'])
            self.assertFalse(env['OUTPUT_ROOT'].exists())
            for cell in ('run-a', 'run-b', 'run-c'):
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(sources()[cell], env)

    def test_saved_bundle_checks_lfs_pointers_and_dataset_hashes(self):
        from shared_experiments import digest, read
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'data'
            data.mkdir()
            for name in ('manifest.json', 'train_examples.json', 'dev_examples.json'):
                (data/name).write_text('{}', encoding='utf-8')
            for stage in 'ABC':
                directory = root/stage
                directory.mkdir()
                for name in ('metrics.json', 'loss_history.json', 'adapter_config.json',
                             'adapter_model.safetensors', 'tokenizer_config.json', 'tokenizer.json'):
                    (directory/name).write_text('{}', encoding='utf-8')
                config = dict(stage=stage, complete=True, base_model='test-model',
                              base_revision='test-revision', parent_hashes={},
                              manifest_hash=digest(data/'manifest.json'),
                              train_hash=digest(data/'train_examples.json'),
                              dev_hash=digest(data/'dev_examples.json'))
                (directory/'run_config.json').write_text(json.dumps(config), encoding='utf-8')
            env = dict(MODE='smoke', read=read, digest=digest, BASE_MODEL='test-model')
            exec(sources()['saved-result-check'], env)
            self.assertEqual(set(env['validate_saved_results'](root, data)), set('ABC'))
            weights = root/'B/adapter_model.safetensors'
            weights.write_text('version https://git-lfs.github.com/spec/v1\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'git lfs pull'):
                env['validate_saved_results'](root, data)
            weights.write_text('{}', encoding='utf-8')
            (data/'train_examples.json').write_text('[]', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'different dataset'):
                env['validate_saved_results'](root, data)


if __name__ == '__main__':
    unittest.main()
