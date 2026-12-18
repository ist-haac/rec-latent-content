import logging


class Logger:
    def __init__(self, out_path:str = '.', model_name:str = '__MODEL_NAME__', active:bool = True) -> None:
        self.__setup(out_path=out_path, model_name=model_name, active=active)

    def __setup(self, out_path: str, model_name, active):
        self.active = active

        if self.active: 
            self.__success_logger = logging.getLogger('success')
            self.__termination_logger = logging.getLogger('termination')
            self.__timeout_logger = logging.getLogger('timeout')
            self.__failure_logger = logging.getLogger('failure')

            self.__success_logger.handlers.clear()
            self.__termination_logger.handlers.clear()
            self.__timeout_logger.handlers.clear()
            self.__failure_logger.handlers.clear()

            success_handler = logging.FileHandler(f'{out_path}/logger_success.log', mode='a')
            termination_handler = logging.FileHandler(f'{out_path}/logger_termination.log', mode='a')
            timeout_handler = logging.FileHandler(f'{out_path}/logger_timeout.log', mode='a')
            failure_handler = logging.FileHandler(f'{out_path}/logger_failure.log', mode='a')

            formatter = logging.Formatter('%(asctime)s;%(levelname)s;%(message)s')

            success_handler.setFormatter(formatter)
            termination_handler.setFormatter(formatter)
            timeout_handler.setFormatter(formatter)
            failure_handler.setFormatter(formatter)

            self.__success_logger.addHandler(success_handler)
            self.__termination_logger.addHandler(termination_handler)
            self.__timeout_logger.addHandler(timeout_handler)
            self.__failure_logger.addHandler(failure_handler)

            self.__success_logger.setLevel(logging.INFO)        # Allow INFO and above
            self.__termination_logger.setLevel(logging.INFO)    # Allow INFO and above 
            self.__timeout_logger.setLevel(logging.WARNING)     # Allow WARNING and above
            self.__failure_logger.setLevel(logging.WARNING)     # Allow WARNING and above

            logging.getLogger("httpx").setLevel(logging.WARNING)
            logging.getLogger("httpcore").setLevel(logging.WARNING)

            stats = {'total_duration':'total_duration', 'eval_duration':'eval_duration', 'prompt_eval_count':'prompt_eval_count','eval_count':'eval_count'}

            self.success(item='item', stats=stats)
            self.timeout('item', 'timeout', 'attempt')
            self.failure('item', 'reason')

    
    def success(self, item, stats):        
        if self.active:
            # NB: total_duration and eval_duration MUST be devided by 1e9 (e.g., stats.get('total_duration')/1e9)
            self.__success_logger.info(f"{item};{stats.get('total_duration')};{stats.get('eval_duration')};{stats.get('prompt_eval_count')};{stats.get('eval_count')}")

    def terminate(self, n_items, total_duration):
        if self.active:
            self.__termination_logger.warning(f'{n_items};{total_duration}')

    def timeout(self, item, timeout, attempt):
        if self.active:
            self.__timeout_logger.warning(f'{item};{timeout};{attempt}')

    def failure(self, item, reason):
        if self.active:
            self.__failure_logger.warning(f'{item};{reason}')