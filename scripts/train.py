try:from . import _bootstrap
except ImportError:import _bootstrap
import argparse
from src.config import load_config
from src.training import train

def main(default_model=None):
    model_label=default_model or 'generator'
    p=argparse.ArgumentParser(description=f'Train the TriFace {model_label} on a single device.')
    p.add_argument('--config',required=default_model is None,
        default=f'configs/{default_model}.yaml' if default_model else None)
    p.add_argument('--set',action='append',default=[])
    p.add_argument('--resume',help='Path to last.pt from the training run')
    a=p.parse_args();cfg=load_config(a.config,a.set)
    if default_model and cfg.get('model',{}).get('name')!=default_model:raise ValueError('Wrong model config for wrapper')
    print('Checkpoint:',train(cfg,a.resume))
if __name__=='__main__':main()
