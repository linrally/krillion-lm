"""Minimal A/B/C FLAN LoRA experiment. Heavy imports happen only during training."""
import argparse
import importlib.metadata
import math
import time
from pathlib import Path

from shared_experiments import DEFAULT, digest, load_examples, read, write

BASE = 'google/flan-t5-base'


def select_examples(examples, stage):
    if stage not in ('A', 'B', 'C'):
        raise ValueError('Stage must be A, B or C')
    return [e for e in examples if stage != 'B' or e['target_tier'] == 'Deep cut']


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, choices=['A', 'B', 'C'])
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--parent-adapter', type=Path)
    p.add_argument('--data-dir', type=Path, default=DEFAULT)
    p.add_argument('--steps', type=int)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--gradient-accumulation', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit-examples', type=int, help='Smoke tests only; applies to train and dev')
    a = p.parse_args(argv)
    a.steps = a.steps if a.steps is not None else (1000 if a.stage == 'A' else 300)
    if (a.stage == 'A') != (a.parent_adapter is None):
        p.error('Only B/C require --parent-adapter; A must not supply it')
    if min(a.steps, a.batch_size, a.gradient_accumulation) < 1 or (a.limit_examples is not None and a.limit_examples < 1):
        p.error('Step, batch, accumulation and example limits must be positive')
    if a.output_dir.exists():
        p.error('Output directory already exists')
    return a


def main(argv=None):
    a = parse_args(argv)
    import torch
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                              DataCollatorForSeq2Seq, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments, set_seed)
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required; select a GPU runtime in Colab')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('This experiment expects exactly one visible CUDA GPU')
    set_seed(a.seed)
    manifest_hash = digest(a.data_dir/'manifest.json')
    train_hash = digest(a.data_dir/'train_examples.json')
    dev_hash = digest(a.data_dir/'dev_examples.json')
    parent = None
    if a.parent_adapter:
        parent = read(a.parent_adapter/'run_config.json')
        if parent['stage'] != 'A' or not parent.get('complete') or parent['base_model'] != BASE:
            raise ValueError('Parent must be a completed stage A run')
        if (parent['manifest_hash'], parent['train_hash'], parent['dev_hash']) != (manifest_hash, train_hash, dev_hash):
            raise ValueError('Parent dataset differs')
    train = select_examples(load_examples('train', a.data_dir), a.stage)
    dev = select_examples(load_examples('dev', a.data_dir), 'B')
    if a.limit_examples:
        train, dev = train[:a.limit_examples], dev[:a.limit_examples]
    if not train or not dev:
        raise ValueError('Training and development examples must be nonempty')
    revision = parent['base_revision'] if parent else 'main'
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=revision)
    base_revision = model.config._commit_hash
    lora = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=['q', 'v'])
    if parent:
        model = PeftModel.from_pretrained(model, a.parent_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, **lora))
    print(torch.cuda.get_device_name(0))
    model.print_trainable_parameters()

    class Examples(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.rows = []
            self.truncated_inputs = self.truncated_targets = 0
            for e in rows:
                inputs = tokenizer(e['input_text'], truncation=False)['input_ids']
                targets = tokenizer(text_target=e['target_answer'], truncation=False)['input_ids']
                self.truncated_inputs += len(inputs) > 256
                self.truncated_targets += len(targets) > 64
                item = tokenizer(e['input_text'], max_length=256, truncation=True)
                item['labels'] = tokenizer(text_target=e['target_answer'], max_length=64, truncation=True)['input_ids']
                self.rows.append(item)
        def __len__(self): return len(self.rows)
        def __getitem__(self, index): return self.rows[index]

    train_data, dev_data = Examples(train), Examples(dev)
    config = dict(stage=a.stage, base_model=BASE, base_revision=base_revision,
                  manifest_hash=manifest_hash, train_hash=train_hash, dev_hash=dev_hash,
                  parent_adapter=str(a.parent_adapter) if parent else None,
                  parent_hashes={p.name:digest(p) for p in a.parent_adapter.iterdir() if p.is_file()} if parent else {},
                  steps=a.steps, seed=a.seed, batch_size=a.batch_size,
                  gradient_accumulation=a.gradient_accumulation,
                  effective_batch_size=a.batch_size*a.gradient_accumulation,
                  train_examples=len(train), dev_examples=len(dev), lora=lora,
                  learning_rate=1e-4, weight_decay=0, warmup_steps=math.ceil(a.steps*0.1),
                  optimizer='adamw_torch', scheduler='linear', max_grad_norm=1.0,
                  precision='float32', optimizer_reset=True, limit_examples=a.limit_examples,
                  gpu=torch.cuda.get_device_name(0), complete=False,
                  truncation={s:dict(inputs=d.truncated_inputs, targets=d.truncated_targets) for s,d in [('train',train_data),('dev',dev_data)]},
                  versions={p:importlib.metadata.version(p) for p in ['torch','transformers','peft','accelerate','sentencepiece']})
    print('Truncation:', config['truncation'])
    a.output_dir.mkdir(parents=True, exist_ok=False)
    write(a.output_dir/'run_config.json', config)
    args = Seq2SeqTrainingArguments(
        output_dir=str(a.output_dir), max_steps=a.steps, learning_rate=1e-4,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.gradient_accumulation, optim='adamw_torch',
        weight_decay=0, warmup_steps=config['warmup_steps'], lr_scheduler_type='linear',
        max_grad_norm=1.0, fp16=False, bf16=False, seed=a.seed, data_seed=a.seed,
        logging_steps=100, eval_strategy='steps', eval_steps=100,
        save_strategy='no', report_to='none', predict_with_generate=False)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_data,
        eval_dataset=dev_data, data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100))
    start = time.monotonic()
    try:
        trainer.train()
        metrics = trainer.evaluate()
        trainer.save_model(str(a.output_dir))
        tokenizer.save_pretrained(a.output_dir)
        write(a.output_dir/'metrics.json', metrics)
        config['complete'] = True
    finally:
        config['seconds'] = time.monotonic()-start
        write(a.output_dir/'loss_history.json', trainer.state.log_history)
        write(a.output_dir/'run_config.json', config)


if __name__ == '__main__':
    main()
