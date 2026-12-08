import argparse
import importlib
from . import prepare_data, generate_predictions, grade_predictions, DEFAULT

parser = argparse.ArgumentParser(description='Shared Krillion experiments')
parser.add_argument('command', choices=['prepare','generate','grade'])
parser.add_argument('--data-dir', default=str(DEFAULT))
parser.add_argument('--candidate', help='module:zero_argument_factory')
parser.add_argument('--split', choices=['dev','test'], default='dev')
parser.add_argument('--output')
parser.add_argument('--predictions')
parser.add_argument('--fuzzy', action='store_true')
args = parser.parse_args()
if args.command == 'prepare':
    prepare_data(output=args.data_dir)
elif args.command == 'generate':
    if not args.candidate or not args.output:
        parser.error('generate needs --candidate and --output')
    module, name = args.candidate.split(':')
    generate_predictions(getattr(importlib.import_module(module), name)(), args.split, args.output, data_dir=args.data_dir)
else:
    from grader import Grader
    if not args.predictions:
        parser.error('grade needs --predictions')
    print(grade_predictions(args.predictions, Grader(use_fuzzy=args.fuzzy), data_dir=args.data_dir, output_dir=args.output))
