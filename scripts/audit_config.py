try:from . import _bootstrap
except ImportError:import _bootstrap
import argparse,json
from src.config import load_config,validate_config,CAPS
from src.runtime import json_save,environment

def main():
    p=argparse.ArgumentParser(description='Audit TriFace parameter counts, sampling budgets, and effective batch sizes.')
    p.add_argument('--config',nargs='+',default=['configs/vae.yaml','configs/diffusion.yaml','configs/flow.yaml'])
    p.add_argument('--out',default='docs/validation/config_audit.json');a=p.parse_args();rows=[]
    for filename in a.config:
        cfg=load_config(filename)
        audit=validate_config(cfg,'train');name=cfg['model']['name']
        row={'model':name,'parameters':audit['parameters'],'cap':CAPS[name],'nfe':audit['nfe'],
             'effective_batch':cfg['training']['micro_batch']*cfg['training']['accumulation'],
             'config':filename,'empirical_fid':None}
        print(json.dumps(row));rows.append(row)
    json_save({'environment':environment(),'models':rows,'quality_claim':'No empirical FID measurement in this audit'},a.out)
if __name__=='__main__':main()
