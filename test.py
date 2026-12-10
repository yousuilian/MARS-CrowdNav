"""Evaluate MARS with ORCA pedestrians by default."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import sys
import types

MODEL_DIR = 'trained_models/Ours'


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_dir', '--model-dir', default=MODEL_DIR)
    parser.add_argument('--test_model', '--checkpoint',
                        help='Checkpoint filename under the model directory checkpoints/')
    parser.add_argument('--episodes', type=int, default=250)
    parser.add_argument('--seed', type=int, help='Override the seed saved with the selected model')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--human-policy', choices=['orca', 'social_force'], default='orca')
    parser.add_argument('--output-dir', default=None, help='New output directory; never writes into saved models')
    parser.add_argument('--describe-config', action='store_true', help='Print effective settings without running episodes')
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--test_case', '--test-case', type=int, default=-1)
    parser.add_argument('--render_traj', action='store_true')
    parser.add_argument('--save_slides', action='store_true')
    return parser


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = build_parser()
    cli = parser.parse_args(argv)
    if cli.episodes < 1:
        parser.error('--episodes must be positive')
    import os
    root = Path(__file__).resolve().parent
    model_dir = Path(cli.model_dir).resolve()
    if not model_dir.is_dir():
        model_dir = root / cli.model_dir
    model_dir = model_dir.resolve()
    os.chdir(root)
    for relative in ['arguments.py', 'configs/config.py']:
        if not (model_dir / relative).is_file():
            parser.error('Missing model resource: ' + str(model_dir / relative))

    import torch
    from rl.networks.envs import make_vec_envs
    from rl.evaluation import evaluate
    from rl.networks.model import Policy

    # Historical parsers see their saved defaults, not the release CLI flags.
    saved_argv = sys.argv[:]
    sys.argv = [str(model_dir / 'arguments.py')]
    try:
        # Keep historical relative imports such as ``from ..arguments`` working
        # without requiring model directory names to be valid Python identifiers.
        for name, directory in [('_release_saved_model', model_dir),
                                ('_release_saved_model.configs', model_dir / 'configs')]:
            package = types.ModuleType(name)
            package.__path__ = [str(directory)]
            sys.modules[name] = package
        args = load_module(model_dir / 'arguments.py', '_release_saved_model.arguments').get_args()
        config = load_module(model_dir / 'configs/config.py', '_release_saved_model.configs.config').Config()
    finally:
        sys.argv = saved_argv
    cuda = torch.cuda.is_available()
    if cli.device == 'cuda' and not cuda:
        parser.error('--device cuda requested but CUDA is unavailable')
    args.cuda = cuda if cli.device == 'auto' else cli.device == 'cuda'
    args.no_cuda = not args.cuda
    device = torch.device('cuda' if args.cuda else 'cpu')
    config.training.device = str(device)
    saved_seed = args.seed
    if cli.seed is not None:
        args.seed = cli.seed
    config.args = args
    common = json.loads((root / 'configs/test_settings.json').read_text())
    scene_overrides = []
    for section, values in common['settings'].items():
        target = getattr(config, section)
        for key, value in values.items():
            previous = getattr(target, key, None)
            if previous != value:
                scene_overrides.append({'setting': section + '.' + key,
                                        'saved': previous, 'effective': value})
            setattr(target, key, value)
    config.humans.policy = cli.human_policy
    for name in ['noise_clip_for_conformity_scores', 'noise_std_for_conformity_scores',
                 'noise_std_for_cost', 'noise_clip_for_cost']:
        setattr(config.aci_related, name, 0.0)
    if not hasattr(config.reward, 'base_collision_penalty'):
        config.reward.base_collision_penalty = config.reward.collision_penalty
    config.reward.base_collision_penalty = -20
    model_name = getattr(args, 'model_name', model_dir.name)
    upstream_model = model_dir == root / 'trained_models/GensafeNav'
    checkpoint = cli.test_model or ('05207.pt' if upstream_model else '00000.pt')
    weight = model_dir / 'checkpoints' / checkpoint
    learned = config.robot.policy not in ['orca', 'social_force']
    if learned and not weight.is_file():
        hint = ' (prepare_resources.py --with-gensafenav)' if upstream_model else ''
        parser.error('Missing policy weight: ' + str(weight) + hint)
    predictor = root / config.pred.model_dir / 'checkpoint'
    for filename in ('args.pickle', 'epoch_100.pt'):
        if not (predictor / filename).is_file():
            parser.error('Missing GST resource: ' + str(predictor / filename))
    sections = ['env', 'sim', 'robot', 'humans', 'action_space', 'orca', 'sf', 'reward', 'aci_related']
    effective = {'model': model_name, 'checkpoint': checkpoint if learned else None,
                 'checkpoint_sha256': hashlib.sha256(weight.read_bytes()).hexdigest() if learned else None,
                 'episodes': cli.episodes, 'saved_argument_seed': saved_seed,
                 'evaluation_seed': args.seed, 'device': str(device),
                 'saved_mechanisms': {name: bool(getattr(args, name, False)) for name in
                                      ('use_power_law_reward', 'use_dynamic_cost_limit', 'use_dual_timescale_head')},
                 'robot_policy': config.robot.policy, 'human_policy': config.humans.policy,
                 'common_scene_overrides': scene_overrides,
                 'test_case': cli.test_case,
                 'config': {name: vars(getattr(config, name)).copy() for name in sections}}
    if cli.describe_config:
        print(json.dumps(effective, indent=2))
        return
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = Path(cli.output_dir).resolve() if cli.output_dir else root / 'outputs' / (model_name + '-' + stamp)
    output.mkdir(parents=True, exist_ok=False)
    for name in ['test', 'eval']:
        (output / name).mkdir()
    (output / 'effective-config.json').write_text(json.dumps(effective, indent=2) + '\n')
    logging.basicConfig(level=logging.INFO,
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(output / 'test/evaluation.log')],
        format='%(asctime)s %(levelname)s: %(message)s')
    logging.info('Robot=%s; pedestrians=%s; model=%s; episodes=%s; seed=%s',
                 config.robot.policy, config.humans.policy, model_name, cli.episodes, args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if args.cuda:
        torch.backends.cudnn.benchmark = not args.cuda_deterministic
        torch.backends.cudnn.deterministic = args.cuda_deterministic
    torch.set_num_threads(1)
    visualize = cli.visualize or cli.save_slides
    ax = None
    if visualize:
        from matplotlib import pyplot as plt
        _, ax = plt.subplots(figsize=(7, 7))
        ax.set_xlim(-6.5, 6.5)
        ax.set_ylim(-6.5, 6.5)
        ax.axes.xaxis.set_visible(False)
        ax.axes.yaxis.set_visible(False)
        plt.ion()
        plt.show()
    config.render_traj = cli.render_traj
    config.save_slides = cli.save_slides
    config.save_path = str(output / 'social_eval')
    envs = make_vec_envs(args.env_name, args.seed, 1, args.gamma, str(output / 'eval'), device,
        allow_early_resets=True, config=config, ax=ax, test_case=cli.test_case,
        pretext_wrapper=config.env.use_wrapper)
    try:
        actor = None
        if learned:
            actor = Policy(envs.observation_space.spaces, envs.action_space, config,
                           base_kwargs=args, base=config.robot.policy)
            actor.load_state_dict(torch.load(str(weight), map_location=device), strict=True)
            actor.base.nenv = 1
            actor.to(device)
        evaluate(actor, envs, 1, device, cli.episodes, logging, config, args, str(output), visualize)
    finally:
        envs.close()
    logging.info('Outputs: %s', output)


if __name__ == '__main__':
    main()
