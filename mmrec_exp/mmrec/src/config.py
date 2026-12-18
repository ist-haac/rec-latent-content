
import yaml
import os
import numpy as np

def get_config(config: str, model: str = None, dataset: str = None, base_dir: str = None):
    
    if config is None or model is None or dataset is None or base_dir is None:
        raise Exception("Param [config] or [model] or [dataset] is None or [base_dir] is None") 

    return get_model_config(model=model, config=config, dataset=dataset, base_dir=base_dir)



def get_model_config(model, config, dataset, base_dir):
        
    model_config = get_hp_space(model=model)

    feature_files = get_feature_file(config=config, model=model)
    model_config.update(feature_files)
        
    model_config["mm_data_name"] = config
    
    model_config["save_recommended_topk"] = True
    model_config["recommend_topk"] = f"{base_dir}/RESULTS/{dataset}/{config}/recs"
    
    return model_config


def get_feature_file(config, model):
    config_list = config.split('+')
    if len(config_list) == 1:        
        if model in ['SLMRec']:
            print(f"\n\nUsing {len(config_list)} side features --> {config_list[0]} as <vision_feature_file>\n\n")
            return {"vision_feature_file": f"{config_list[0]}.npy"}
        else:
            print(f"\n\nUsing {len(config_list)} side features --> {config_list[0]} as <text_feature_file>\n\n")
            return {"text_feature_file": f"{config_list[0]}.npy"}
    elif len(config_list) == 2:
        print(f"\n\nUsing {len(config_list)} side features --> {config_list[0]} as <text_feature_file> AND {config_list[1]} as <vision_feature_file>\n\n")
        return {
            "text_feature_file": f"{config_list[0]}.npy",
            "vision_feature_file": f"{config_list[1]}.npy",
        }


class IndentedDumper(yaml.Dumper):
    def increase_indent(self, flow=False, indentless=False):
        return super(IndentedDumper, self).increase_indent(flow, False)


def represent_list(dumper, data):    
    if len(data) > 0 and (all(isinstance(item, str) for item in data) or all(isinstance(item, int) for item in data)):
        return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)
    return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=False)


def to_yaml(config_dict: dict = None, save_to: str = None):
    if config_dict is None or save_to is None:
        # TODO: raise
        return None
    
    try:
        IndentedDumper.add_representer(list, represent_list)        
        with open(f"{save_to}", 'w') as f:
            yaml.dump(config_dict, f, Dumper=IndentedDumper, default_flow_style=False, sort_keys=False)
        print(f"Saved to: {save_to}")
        return True
    except: 
        return False


hp_space = {
    "VBPR": {
        "embedding_size": 64,    
        "hyper_parameters": [], 
    },

    "MMGCN": {
        "embedding_size": 64,
        "n_layers": [1, 2],                 
        "hyper_parameters": ["n_layers"], 
    },

    "LATTICE": {
        "embedding_size": 64,
        "weight_size": [64, 64],
        "knn_k": [10, 20],
        "n_layers": [1, 2],
        "lambda_coeff": 0.9,
        "mess_dropout": [0, 0],
        "cf_model": "lightgcn",
        "hyper_parameters": ["knn_k", "n_layers"], 
    },

    "FREEDOM": {
        "embedding_size": 64,
        "knn_k": [10, 20],
        "lambda_coeff": 0.9,
        "cf_model": "lightgcn",
        "weight_size": [64, 64],
        "n_mm_layers": [1, 2],
        "n_ui_layers": [1, 2],        
        "dropout": [0, 0.1, 0.2],
        "mm_image_weight": 0.5,
        "hyper_parameters": ["knn_k", "n_mm_layers", "n_ui_layers", "dropout"], 
    },
    
    "SLMRec" : {
        "recdim": 64,
        "layer_num": [1, 2],
        "ssl_task": 'FAC',
        "ssl_alpha": [0.1, 0.5],
        "ssl_temp": [0.1, 0.5],
        "dropout_rate": [0, 0.1, 0.2],
        "mm_fusion_mode": 'concat',
        "temp": 0.2,
        "init": 'xavier',
        "adj_type": 'pre',        
        "hyper_parameters": ["layer_num", "dropout_rate", "ssl_alpha", "ssl_temp"], 
    },

    "SMORE": {
        "embedding_size": 64,
        "n_ui_layers": [1, 2],
        "n_layers": [1, 2],
        "cl_loss": [0.001, 0.01], 
        "image_knn_k": [10, 20],
        "text_knn_k": [10, 20],
        "dropout_rate": [0.1, 0.2, 0.3],
        "hyper_parameters": ["n_ui_layers", "n_layers", "cl_loss", "image_knn_k", "text_knn_k", "dropout_rate"], 
    },
    "MSCA": {
        "embedding_size": 64,
        "n_layers": [1, 2],
        "knn_k": 10,
        "is_sparse": True,
        "fusion_coeff": [0.1, 0.2, 0.3, 0.4, 0.5], 
        "tau": 0.2,
        "cl_weight": [0.0001, 0.001, 0.01], 
        "hyper_parameters": ["knn_k", "n_layers", "fusion_coeff", "cl_weight"], 
    },
    
    "PGL" : {
        "mode": 'local',
        "embedding_size": 64,
        "feat_embed_dim": 64,
        "knn_k": [10, 20],
        "lambda_coeff": 0.5,
        "n_mm_layers": [1,2],
        "n_ui_layers": [1,2],
        "mm_image_weight": 0.5, 
        "dropout": [0, 0.1, 0.2],        
        "hyper_parameters": ["knn_k", "n_mm_layers", "n_ui_layers", "dropout"], 
    },

    "DRAGON": {
        "embedding_size": 64,
        "feat_embed_dim": 64,
        "n_mm_layers": [1,2],
        "n_layers": [1, 2],
        "knn_k": [10, 20],
        "mm_image_weight": 0.5,
        "aggr_mode": "add",    
        "dropout_rate": [0, 0.1, 0.2],        
        "hyper_parameters": ["n_mm_layers", "n_layers", "knn_k", "dropout_rate"], 
    },    
}

def get_hp_space(model=None):
    if model is None:
        raise AttributeError('Model is None')
    
    model_hp_space = hp_space[model].copy()
    model_hp_space["learning_rate"] = np.round(np.linspace(0.001, 0.0001, 10), 4).tolist()
    model_hp_space["reg_weight"] = np.sort(np.concatenate([[0], np.logspace(-5, -1, 5), np.logspace(-5, -3, 3) * 5])).tolist()
    model_hp_space["train_batch_size"] = [1024, 2048]
    model_hp_space["hyper_parameters"] = ["learning_rate", "reg_weight", "train_batch_size"] + model_hp_space["hyper_parameters"]
    
    return model_hp_space


def get_configs_features():
    return [
        "genres",
        "genres+aspect", "genres+interpretation", "genres+manifestation",
        "plot",
        "plot+aspect", "plot+interpretation", "plot+manifestation",
        "genres_plot",
        "genres_plot+aspect", "genres_plot+interpretation", "genres_plot+manifestation",
        "genres_plot+aspect_interpretation_manifestation"        
    ]

def get_models():
    return list(hp_space.keys())