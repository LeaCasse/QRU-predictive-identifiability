"""Reproduce figures, scientific checks or one experiment. Outputs go to build/."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    'twins': 'latent_twins', 'streams': 'predictive_identifiability',
    'real': 'predictive_identifiability', 'observability': 'observability',
    'two-qubit': 'two_qubit', 'optimizer': 'optimizer',
    'detectability': 'detectability', 'finite-alternatives': 'finite_alternatives',
    'local-information': 'local_information', 'local-stream': 'local_stream',
    'classical-stream': 'classical_stream', 'pilot-geometry': 'pilot_geometry',
    'reference': 'reference', 'path-geometry': 'path_geometry',
    'phase-design': 'phase_design', 'branch-selection': 'branch_selection',
    'algebraic-fiber': 'algebraic_fiber', 'hardware-noise': 'hardware/noise_diagnostic',
    'attainable-set': 'attainable_set', 'control-design': 'control_design',
    'noisy-streams': 'dephased_streams', 'noisy-transfer': 'noisy_transfer', 'shot-covariance': 'shot_covariance',
    'channel-probes': 'channel_probes', 'latent-monitoring': 'latent_monitoring',
    'review-controls': 'review_controls', 'interval-noise': 'hardware/interval_diagnostic',
    'depth-family': 'depth_family', 'branch-robustness': 'branch_robustness', 'metric-noise': 'hardware/metric_noise',
}

def run(script, args=()):
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[key] = '1'
    subprocess.run([sys.executable, *script, *args], cwd=ROOT, env=env, check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=['checks','figures',*EXPERIMENTS])
    argv = sys.argv[1:]
    if argv and argv[0] in EXPERIMENTS:
        args = parser.parse_args(argv[:1])
        extra = argv[1:]
    else:
        args, extra = parser.parse_known_args(argv)
    if args.target in ('checks', 'figures') and extra:
        parser.error('This target takes no additional arguments.')
    if args.target == 'checks':
        run(['experiments/reference.py'])
        run(['-m','unittest','discover','-s','tests','-v'])
    elif args.target == 'figures':
        for script, options in [('build_main_figures.py',[]),
                                ('build_figures.py',[]),
                                ('build_supporting_figures.py',['--all']),
                                ('build_dephasing_figure.py',[]),
                                ('build_branch_figure.py',[]),
                                ('build_depth_figure.py',[]),
                                ('build_fiber_figure.py',[]),
                                ('build_transfer_figure.py',[])]:
            run(['figures/'+script], options)
        print('26 article figures: build/figures/ (PDF and PNG).')
    else:
        if args.target == 'reference':
            run(['experiments/reference.py'],extra)
            return
        if not any(x=='--output' or x.startswith('--output=') for x in extra):
            extra += ['--output',str(ROOT/'build/runs'/(args.target+'.json'))]
        if args.target == 'real':
            # The real replay is independent of the controlled experiment.
            extra += ['--real-only']
        script=EXPERIMENTS[args.target]
        run([script+'.py' if script.startswith('hardware/') else 'experiments/'+script+'.py'], extra)

if __name__ == '__main__':
    main()
