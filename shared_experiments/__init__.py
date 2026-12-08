"""Model-independent, versioned Krillion experiment utilities."""
import hashlib
import json
import platform
import re
import subprocess
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'data/processed/v1'
SCORES = {'Plankton': 1, 'Schooler': 2, 'Rare': 3, 'Deep cut': 4, 'One in a Krillion': 5, 'Too clever': 0, 'No match': 0}

def clean(s):
    return ' '.join(unicodedata.normalize('NFC', s).split())

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def format_prompt(question, target_tier):
    if target_tier not in SCORES or target_tier in ('Too clever', 'No match'):
        raise ValueError('Unsupported requested tier')
    return f'Question: {question}\nRequested rarity: {target_tier}\nGive one valid answer at the requested rarity. Return only the answer.\nAnswer:'

def prepare_data(sampled=ROOT/'data/krillion_dives.json', full=ROOT/'data/eval_dives.json', output=DEFAULT):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows, audit = {}, []
    for source, dives in [('sampled', read(sampled)), ('full', read(full))]:
        for d in dives:
            date = d.get('date', d.get('dive_id'))
            for i, q in enumerate(d.get('prompts', d.get('questions', [])), 1):
                pid = q.get('prompt_id', f'prompt-p{i}')
                if pid != f'prompt-p{i}':
                    raise ValueError('Unexpected question ordering')
                key = f'{date}/{pid}'
                text = clean(q.get('q', q.get('question')))
                row = rows.setdefault(key, dict(id=key, date=date, prompt_id=pid, question=text))
                if row['question'].casefold() != text.casefold():
                    audit.append(dict(id=key, reason='source question mismatch; sampled answers excluded', sampled_question=row['question'], full_question=text))
                    row.pop('sampled', None)
                    row['question'] = text
                tiers = {}
                for t in q.get('tiers', q.get('answers', [])):
                    tier = t.get('name', t.get('rarity'))
                    if tier not in SCORES or tier == 'No match':
                        raise ValueError(tier)
                    tiers.setdefault(tier, [])
                    seen = set()
                    for answer in t.get('picks', t.get('valid_answers', [])):
                        answer = clean(answer)
                        if not answer or re.match(r'^(Too clever|One in a Krillion|Deep cut|Rare|Schooler|Plankton)\s*\(\d+\)', answer, re.I):
                            audit.append(dict(id=key, source=source, answer=answer, reason='empty or embedded heading'))
                        elif answer.casefold() not in seen:
                            tiers[tier].append(answer)
                            seen.add(answer.casefold())
                owners = Counter(a.casefold() for answers in tiers.values() for a in answers)
                for tier, answers in tiers.items():
                    for a in answers:
                        if owners[a.casefold()] > 1:
                            audit.append(dict(id=key, source=source, answer=a, reason='conflicting tiers'))
                    tiers[tier] = [a for a in answers if owners[a.casefold()] == 1]
                row[source] = tiers
    def split(r):
        return 'train' if r['date'] < '2026-11-01' else 'dev' if r['date'] < '2026-11-15' else 'test'
    order = {'train': 0, 'dev': 1, 'test': 2}
    latest = {}
    for r in rows.values():
        k = r['question'].casefold()
        latest[k] = max(latest.get(k, 0), order[split(r)])
    artifacts, counts = {}, {}
    for s in order:
        selected = []
        for r in sorted(rows.values(), key=lambda r: r['id']):
            if split(r) != s:
                continue
            if order[s] != latest[r['question'].casefold()]:
                audit.append(dict(id=r['id'], reason='cross-split question'))
                continue
            if s == 'train' and 'sampled' not in r:
                continue
            if s != 'train' and 'full' not in r:
                continue
            selected.append(r)
        counts[s] = len(selected)
        artifacts[f'{s}_inputs.json'] = [{k:r[k] for k in ('id','date','prompt_id','question')} for r in selected]
        if s != 'train':
            artifacts[f'{s}_references.json'] = [dict(r, answers=r['full']) for r in selected]
            for r in artifacts[f'{s}_references.json']:
                r.pop('sampled', None); r.pop('full', None)
        if s != 'test':
            artifacts[f'{s}_examples.json'] = [dict(id=r['id'], question=r['question'], target_tier=t, input_text=format_prompt(r['question'],t), target_answer=a, source='sampled') for r in selected for t, answers in r.get('sampled',{}).items() if t not in ('Too clever','No match') for a in answers]
    output.mkdir(parents=True)
    for name, value in artifacts.items():
        write(output/name, value)
    write(output/'cleaning_report.json', dict(excluded=audit, counts=counts, empty_tiers=dict(Counter(t for r in rows.values() for t,a in r.get('sampled',{}).items() if not a)), limitation='Sampled answers may be alphabetically biased; related paraphrases may cross splits.'))
    write(output/'manifest.json', dict(version=1, source_hashes={'sampled':digest(sampled),'full':digest(full)}, counts=counts, split_rules='train before Nov 1; dev Nov 1-14; test Nov 15 onward; latest split wins repeated question text', membership={s:[r['id'] for r in artifacts[f'{s}_inputs.json']] for s in order}, artifacts={n:digest(output/n) for n in artifacts}))
    return output

def load_examples(split, data_dir=DEFAULT):
    if split not in ('train','dev'):
        raise ValueError('Only train/dev examples are available')
    return read(Path(data_dir)/f'{split}_examples.json')

def load_inputs(split, target_tier='Deep cut', data_dir=DEFAULT):
    if split not in ('dev','test'):
        raise ValueError('Use dev or test')
    return [dict(r, target_tier=target_tier, input_text=format_prompt(r['question'],target_tier)) for r in read(Path(data_dir)/f'{split}_inputs.json')]

class ExperimentCandidate(Protocol):
    name: str
    def generate(self, request: dict, n: int, seed: int) -> list[str]: ...

def generate_predictions(candidate, split, output_dir, data_dir=DEFAULT, target_tier='Deep cut', n=5, seed=42, metadata=None):
    if n < 1:
        raise ValueError('n must be positive')
    requests = load_inputs(split,target_tier,data_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    config = dict(candidate=candidate.name, split=split, target_tier=target_tier, n=n, seed=seed, manifest_hash=digest(Path(data_dir)/'manifest.json'), metadata=metadata or {}, python=platform.python_version(), hardware=platform.platform(), complete=False)
    write(out/'run.json',config)
    try:
        with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
            for r in requests:
                local_seed = int(hashlib.sha256(f'{seed}:{r["id"]}'.encode()).hexdigest()[:8],16)
                answers = candidate.generate(r,n,local_seed)
                if not isinstance(answers,list) or len(answers)!=n or any(not isinstance(a,str) for a in answers):
                    raise ValueError('Candidate must return exactly n strings')
                f.write(json.dumps(dict(id=r['id'], answers=[a.strip() for a in answers], seed=local_seed),ensure_ascii=False)+'\n'); f.flush()
        config['complete'] = True
    except Exception as e:
        write(out/'failure.json',dict(error=repr(e)))
        raise
    finally:
        config['seconds'] = time.monotonic()-start
        write(out/'run.json',config)
    return out/'predictions.jsonl'

def grade_predictions(predictions_path, grader, data_dir=DEFAULT, output_dir=None):
    from scraper import KrillionQuestion, KrillionAnswerTier
    path = Path(predictions_path)
    config = read(path.parent/'run.json')
    if not config['complete'] or config['manifest_hash'] != digest(Path(data_dir)/'manifest.json'):
        raise ValueError('Incomplete run or dataset mismatch')
    refs = {r['id']:r for r in read(Path(data_dir)/f'{config["split"]}_references.json')}
    predictions = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if len(predictions)!=len(refs) or {p['id'] for p in predictions}!=set(refs):
        raise ValueError('Prediction coverage mismatch')
    results=[]
    for p in predictions:
        r=refs[p['id']]
        if len(p['answers'])!=config['n'] or any(not isinstance(a,str) for a in p['answers']):
            raise ValueError('Invalid answers')
        q=KrillionQuestion(r['date'],r['prompt_id'],r['question'],[KrillionAnswerTier(t,a) for t,a in r['answers'].items()])
        grades=[grader.grade(q,a) for a in p['answers']]
        results.append(dict(id=p['id'],answers=p['answers'],tiers=grades,scores=[SCORES[t] for t in grades]))
    total=sum(len(r['scores']) for r in results)
    summary=dict(questions=len(results),answers=total,tier_counts=dict(Counter(t for r in results for t in r['tiers'])), match_rate=sum(t!='No match' for r in results for t in r['tiers'])/total, mean_rarity=sum(sum(r['scores']) for r in results)/total, first_answer_match_rate=sum(r['tiers'][0]!='No match' for r in results)/len(results), first_answer_rarity=sum(r['scores'][0] for r in results)/len(results), oracle_best_of_n_rarity=sum(max(r['scores']) for r in results)/len(results),unique_answer_rate=sum(len({clean(a).casefold() for a in r['answers']})/len(r['answers']) for r in results)/len(results))
    def git(*args):
        p=subprocess.run(['git',*args],cwd=ROOT,capture_output=True,text=True)
        return p.stdout.strip() if p.returncode==0 else 'unavailable: '+p.stderr.strip()
    destination=Path(output_dir) if output_dir else path.parent/'grades'
    destination.mkdir(parents=True,exist_ok=False)
    write(destination/'results.json',results)
    write(destination/'summary.json',dict(summary=summary, grader=type(grader).__qualname__, settings={k:v for k,v in vars(grader).items() if not k.startswith('_')}, git_revision=git('rev-parse','HEAD'),git_status=git('status','--porcelain'),scores=SCORES,predictions_hash=digest(path)))
    return summary
