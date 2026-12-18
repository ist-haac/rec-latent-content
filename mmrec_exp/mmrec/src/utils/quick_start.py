# coding: utf-8
# @email: enoche.chow@gmail.com

"""
Run application
##########################
"""
from logging import getLogger
from itertools import product
from utils.dataset import RecDataset
from utils.dataloader import TrainDataLoader, EvalDataLoader
from utils.logger import init_logger
from utils.configurator import Config
from utils.utils import init_seed, get_model, get_trainer, dict2str
import platform
import os


def quick_start(model, dataset, config_dict, save_model=True, mg=False, base_dir=None, combinations=None):
    # merge config dict
    config = Config(model, dataset, config_dict, mg)
    init_logger(config, base_dir=base_dir)
    logger = getLogger()
    # print config infor
    logger.info('██Server: \t' + platform.node())
    logger.info('██Dir: \t' + os.getcwd() + '\n')
    logger.info(config)

    # load data
    dataset = RecDataset(config)
    # print dataset statistics
    logger.info(str(dataset))

    train_dataset, valid_dataset, test_dataset = dataset.split()
    logger.info('\n====Training====\n' + str(train_dataset))
    logger.info('\n====Validation====\n' + str(valid_dataset))
    logger.info('\n====Testing====\n' + str(test_dataset))

    # wrap into dataloader
    # train_data = TrainDataLoader(config, train_dataset, batch_size=config['train_batch_size'], shuffle=True)
    # (valid_data, test_data) = (
    #     EvalDataLoader(config, valid_dataset, additional_dataset=train_dataset, batch_size=config['eval_batch_size']),
    #     EvalDataLoader(config, test_dataset, additional_dataset=train_dataset, batch_size=config['eval_batch_size']))

    ############ Dataset loadded, run model
    hyper_ret = []
    val_metric = config['valid_metric'].lower()
    best_test_value = 0.0
    idx = best_test_idx = 0

    logger.info('\n\n=================================\n\n')

    # hyper-parameters    
    hyper_ls = []
    if "seed" not in config['hyper_parameters']:
        config['hyper_parameters'] = ['seed'] + config['hyper_parameters']    

    for i in config['hyper_parameters']:
        hyper_ls.append(config[i] or [None])

    # combinations
    combinators = list(product(*hyper_ls)) if not combinations else combinations
    total_loops = len(combinators)

    ######!
    previous_train_batch_size = None

    for hyper_tuple in combinators:
        # random seed reset
        for j, k in zip(config['hyper_parameters'], hyper_tuple):
            config[j] = k
        init_seed(config['seed'])

        if previous_train_batch_size != config['train_batch_size']:
            train_data = TrainDataLoader(config, train_dataset, batch_size=config['train_batch_size'], shuffle=True)
            (valid_data, test_data) = (
                EvalDataLoader(config, valid_dataset, additional_dataset=train_dataset, batch_size=config['eval_batch_size']),
                EvalDataLoader(config, test_dataset, additional_dataset=train_dataset, batch_size=config['eval_batch_size']))
            previous_train_batch_size = config['train_batch_size']

        logger.info('========={}/{}: Parameters:{}={}======='.format(
            idx+1, total_loops, config['hyper_parameters'], hyper_tuple))

        # set random state of dataloader
        train_data.pretrain_setup()
        
        # model loading and initialization
        model = get_model(config['model'])(config, train_data).to(config['device'])   
        
        logger.info(model)                

        # trainer loading and initialization
        trainer = get_trainer()(config, model, mg)
        # debug
        # model training    
        best_valid_score, best_valid_result, best_test_upon_valid = trainer.fit(train_data, valid_data=valid_data, test_data=test_data, saved=save_model, idx=idx)


        #########
        hyper_ret.append((hyper_tuple, best_valid_result, best_test_upon_valid))

        # save best test
        if best_test_upon_valid[val_metric] > best_test_value:
            best_test_value = best_test_upon_valid[val_metric]
            best_test_idx = idx
        idx += 1

        logger.info('best valid result: {}'.format(dict2str(best_valid_result)))
        logger.info('test result: {}'.format(dict2str(best_test_upon_valid)))
        logger.info('████Current BEST████:\nParameters: {}={},\n'
                    'Valid: {},\nTest: {}\n\n\n'.format(config['hyper_parameters'],
            hyper_ret[best_test_idx][0], dict2str(hyper_ret[best_test_idx][1]), dict2str(hyper_ret[best_test_idx][2])))

    # log info
    logger.info('\n============All Over=====================')
    for (p, k, v) in hyper_ret:
        logger.info('Parameters: {}={},\n best valid: {},\n best test: {}'.format(config['hyper_parameters'],
                                                                                  p, dict2str(k), dict2str(v)))

    logger.info('\n\n█████████████ BEST ████████████████')
    logger.info('\tParameters: {}={},\nValid: {},\nTest: {}\n\n'.format(config['hyper_parameters'],
                                                                   hyper_ret[best_test_idx][0],
                                                                   dict2str(hyper_ret[best_test_idx][1]),
                                                                   dict2str(hyper_ret[best_test_idx][2])))
    
    ######! 
    import pandas as pd
    val_df_res = pd.DataFrame([hyper_ret[best_test_idx][1]])
    test_df_res = pd.DataFrame([hyper_ret[best_test_idx][2]])
    val_df_res["split"] = "val"
    test_df_res["split"] = "test"
    val_df_res["best_test_idx"] = best_test_idx
    test_df_res["best_test_idx"] = best_test_idx
    df_res = pd.concat([val_df_res, test_df_res])

    save_res_to = config["recommend_topk"].replace("recs", "")
    df_res.to_csv(f"{save_res_to}/results.csv", index=False)


    ######!
    target = f"{config['model']}-{config['dataset']}-idx{best_test_idx}-top{max(config['topk'])}"
    dir_path = config["recommend_topk"]

    matching_files = []
    other_files = []
    for filename in os.listdir(dir_path):
        if target in filename:
            matching_files.append(filename)
        else:
            other_files.append(filename)

    
    if matching_files:
        matching_files.sort()  # Sort by timestamp
        keep_file = matching_files[-1]  # Most recent        
                
        for filename in matching_files[:-1]:
            os.remove(os.path.join(dir_path, filename))

    for filename in other_files:
        os.remove(os.path.join(dir_path, filename))

    
    logger.info(f"\n\nBest results saved in: {save_res_to}/results.csv")