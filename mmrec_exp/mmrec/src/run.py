
import os
import argparse
from utils.combinations import get_combinations
import time

from config import get_config, to_yaml, get_configs_features, get_models, get_hp_space

from utils.quick_start import quick_start
os.environ['NUMEXPR_MAX_THREADS'] = '48'


def clean_pt_files(dataset):
    if 'dbbook' in dataset:
        dataset_dir = 'data_dbbook'
    elif 'movielens_1m' in dataset:
        dataset_dir = 'data_ml1m'
    else:
        raise AttributeError('Error on clean data folder')
    print(f"\nClean {dataset_dir} directory")

    for filename in os.listdir(f"../{dataset_dir}/{dataset}"):
        full_path = os.path.join(f"../{dataset_dir}/{dataset}", filename)
        if os.path.isfile(full_path) and '.pt' in filename:
            print(f"File Removed: {filename}")
            os.remove(full_path)




def main():
    parser = argparse.ArgumentParser(description='MMrec multimodal RecSys pipeline')

    parser.add_argument('--model', '-m', type=str, default=None, help='Model name (if empty, all models)')
    parser.add_argument('--dataset', '-d', type=str, choices=['ML1M', 'DBBOOK'], default=None, help='Dataset name (ML1M or DBBOOK)')
    parser.add_argument('--basedir', '-b', type=str, default='EXPERIMENT', help='Base output experiment directory')    

    args, _ = parser.parse_known_args()

    if args.dataset is None:
        raise Exception("Dataset is None ['ML1M', 'DBBOOK']")

    models = [args.model] if args.model is not None else get_models()    
    
    data_str = 'processed_movielens_1m' if args.dataset == 'ML1M' else 'processed_dbbook'

    dataset_kf = [f"{data_str}_fold_{i}" for i in range(5)]

    config_features = get_configs_features()

    for model in models:
        
        combinations = get_combinations(get_hp_space(model=model))
        model_dir = f"{args.basedir}/{model}"

        for dataset in dataset_kf:
            for config in config_features:
                try:                    
                    config_dict = get_config(config=config, model=model, dataset=dataset, base_dir=model_dir)
                    
                    is_saved = to_yaml(config_dict=config_dict, save_to=f"configs/model/{dataset}_{model}_{config}.yaml")        
                    
                    if is_saved:            
                        quick_start(model=model, dataset=dataset, config_dict=config_dict, save_model=True, base_dir=model_dir, combinations=combinations)                            
                        clean_pt_files(dataset=dataset)            
                            
                except Exception as e:
                    print('ERROR')
                    print(f"Exception type: {type(e).__name__}")
                    print(f"Exception message: {str(e)}")
                    import traceback
                    traceback.print_exc()
                    raise


if __name__ == "__main__":    
    main()
    # === Model VBPR === 
    # python run.py --dataset DBBOOK --basedir EXPERIMENT_TEST
    # python run.py --model VBPR --dataset DBBOOK --basedir EXPERIMENT_TEST
    
    # === All Models === 
    # python run.py
    

