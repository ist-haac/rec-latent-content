from dotenv import load_dotenv
import os
import sys
import httpx
from typing import Optional, Dict, Any, Union, Literal
import re
import pandas as pd
from tqdm import tqdm
import time
from ollama import Client
from logger import Logger
from system_prompts.system_prompts import get_chat_template_sys_user
from system_prompts.output_schema import AspectList
from clean_response import clean

load_dotenv()


class ExtractorLLM:
    """
    LLM Extractor
    """
    def __init__(
            self, 
            model_name: str,
            item_type: str,
            plot_dir = str,
            item_list_csv = str,
            item_id_col = str,            
            logs: bool = False,
            client_timeout: int = 300,
            opt_gen: Optional[Dict[str, Any]] = None,
            ollama_host: Optional[str] = None,
            ollama_headers: Optional[Dict[str, Any]] = None,
            test_dir: str = None,
        ) -> None:
        """
        __init__
        
        Args:
            model_name: LLM name
            item_type: item type (movie, book)
            ollama_host: Ollama server host URL. Defaults None (localhost).
            ollama_headers: HTTP headers for client requests. Defaults None (localhost).
            client_timeout: Request timeout in seconds. Defaults to 300.            
            logs: Whether to enable logging
        """
        self.model_name = model_name
        self.prompt_version = None

        self.plot_dir = plot_dir
        self.item_list_csv = item_list_csv
        self.item_id_col = item_id_col

        # Ollama client creation
        self.__create_client(host=ollama_host, headers=ollama_headers, timeout=client_timeout)
        self.__CLIENT_MAX_ATTEMPT = 3
        self.__client_def_timeout = client_timeout
        
        test_dir_str = '' if test_dir is None else test_dir
        self.base_dir = f'out_{item_type}{test_dir_str}_ALL/{model_name.replace("/","-")}'

        if logs:
            os.makedirs(f'{self.base_dir}/logs', exist_ok=True)
        
        # Model and generation options
        self.__item_type = item_type  
        self.__opt_gen = opt_gen        
        
        self.__logger = Logger(out_path=f'{self.base_dir}/logs', model_name=self.model_name, active=logs)
        print(90*"##")
        print(f"ExtractorLLM [model='{self.model_name}'] successfully created.")
        print(f"Model: {self.model_name}")


    def __update_timeout(self, timeout: int) -> None:
        """
        Update client timeout

        Args:
            timeout: Request timeout in seconds
        """
        self.__client._client.timeout = self.__client._client.timeout.__class__(timeout=timeout)   


    def __create_client(self, host: str, headers: dict, timeout: int) -> None:
        """
        Creates and configures the Ollama client connection.    

        Args:
            host: Ollama server host URL
            headers: HTTP headers for client requests  
            timeout: Request timeout in seconds
        """
        self.__client = Client(host=host, headers=headers, timeout=timeout)

        try:                
            if self.model_name not in [el.model for el in self.__client.list()['models']]:
                sys.exit(f'*** Error ****\nModel {self.model_name} does not exist.')

        except ConnectionError as ce:
            sys.exit(
                f'ConnectionError: Failed to connect to Ollama Server.\n \
                Make sure that Ollama is running and try again.\n \
                Exception error:\n{ce}'
            )


    def set_prompt_version(self, system: int, user: int, turn: bool = False):
        self.prompt_version = {
            'system' : f'{system}',
            'user' : f'{user}',
            'turn' : turn,
        }
        print(f'{10*"="} Set prompt_version to: {self.prompt_version} {10*"="}')

    
    def __get_prompt_version(self):
        return f"system:{self.prompt_version['system']}-user:{self.prompt_version['user']}-turn:{self.prompt_version['turn']}"
    
    
    def __build_chat_prompt(self, item_title, item_genres, item_text) -> str:
        """
        Constructs prompt for the LLM.
        """
        if not self.prompt_version['turn']:
            return get_chat_template_sys_user(
                    sys_version=self.prompt_version['system'], 
                    user_version=self.prompt_version['user'], 
                    plot=item_text,
                    item_type=self.__item_type,       
                    genres=item_genres,
                    title=item_title
                )
        else:
            return 'Error __build_chat_prompt'
                

    def __clean_response(self, response: Optional[str]) -> Optional[str]:
        return None if response is None else re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).replace("\n","")
    

    def extract(self, generator: callable, prompt: str, item_id: Union[str, int], attempt: int = 0) -> str:
        """
        Generates LLM response with automatic retry logic and timeout handling.

        Args:
            prompt: Input text for the LLM
            generator: Function to use for calling the Ollama client (APIs: generate/chat)
            item_id: Unique identifier for logging purposes
            attempt: Current retry attempt number (internal use)
        """
        if attempt >= self.__CLIENT_MAX_ATTEMPT:
            self.__logger.failure(item_id, 'max_attempt_reached')
            self.__update_timeout(self.__client_def_timeout)     
            return None
        
        try:
            response = generator(prompt=prompt)

            if response.get('response') is None:
                self.__logger.failure(item_id, 'response_content_None')
                return None
            if self.__client._client.timeout.read > self.__client_def_timeout:
                self.__update_timeout(self.__client_def_timeout)

            self.__logger.success(item_id, response.get('stats'))
            
            return self.__clean_response(response.get('response'))

        except httpx.ReadTimeout as rt:
            self.__logger.timeout(item_id, self.__client._client.timeout.read, attempt)
            new_timeout = self.__client._client.timeout.read * 2
            self.__update_timeout(new_timeout)            
            time.sleep(10)
            return self.extract(generator=generator, prompt=prompt, item_id=item_id, attempt=attempt + 1)
        
        except Exception as e:
            print(e)
            self.__logger.failure(item_id, 'exception')
            return None



    def chat(self, prompt: str) -> dict:
        """
        Client API call: ollama "chat" endpoint
        
        Args:
            prompt: Input text for the LLM
        """
        response = self.__client.chat(model=self.model_name, 
                                        messages=prompt,
                                        options=self.__opt_gen, 
                                        stream=False, 
                                        format=AspectList.model_json_schema(),
                                        keep_alive="1h"
                                        )
        return {
            'response': response.get('message', {}).get('content') if response else None,
            'stats' : response
        }
        

    def __load_item_data(self, item_id: Union[str, int]) -> str:
        """
        Loads text data for a specific item from the file system.

        Args:
            item_id: Unique identifier for the item
        """
        with open(f'{self.plot_dir}/{item_id}.txt', "r") as file:
            data = file.read()
        return data
    

    def __write_extraction_out(self, item_id: str, item_name: str, data: str) -> None:
        """
        Writes extracted data to an output file (csv).
        
        Args:
            item_id: item_id
            data: Extracted content to write
        """ 
        out_row = pd.DataFrame([{"item_id": item_id, "prompt_version" : self.__get_prompt_version(), "item_name": item_name ,"extraction": data}])
        out_row.to_csv(f'{self.base_dir}/out_all.csv', mode='a', header=False, index=False, sep=';')



    def __write_columns_out(self) -> None:
        if not os.path.exists(f'{self.base_dir}/out_all.csv'):
            df_out = pd.DataFrame(columns=[self.item_id_col, "prompt_version", "item_name", "extraction"])
            df_out.to_csv(f'{self.base_dir}/out_all.csv', index=False, sep=';')
    


    def process_batch(self) -> None:
        """
        Executes the complete extraction pipeline for all items.
        """

        if self.prompt_version is None:
            print("No prompt_version. Exit.")
            return
        
        df_items = pd.read_csv(f'{self.item_list_csv}')

        self.__write_columns_out()

        t0 = time.time()


        for _, item in tqdm(df_items.iterrows(), total=len(df_items), desc="Processing items"):
            item_id = item[self.item_id_col]        

            item_data = self.__load_item_data(item_id)
            item_genres = item.get('genres', None)
            item_title = item.get('title', None)
            prompt = self.__build_chat_prompt(item_title=item_title, item_genres=item_genres, item_text=item_data)


            extraction = self.extract(generator=self.chat, 
                                  prompt=prompt,
                                  item_id=item_id)

            if extraction is not None:
                self.__write_extraction_out(item_id=item_id, item_name=item_title, data=extraction)
        

            
        self.prompt_version = None
        print(f"Extration done (ExtractorLLM [model='{self.model_name}'])\nNB: prompt_version now is None.")
        print(f'*** TOTAL EXTRACTION DURATION: {round(time.time() - t0, 3)} sec ({len(df_items)} items)\n\n')
        self.__logger.terminate(len(df_items), time.time() - t0)



import argparse
from extractor import ExtractorLLM
import gc
import time

def main():
    import json
    parser = argparse.ArgumentParser(description='LLM Extractor for movie/book processing')
    parser.add_argument('--model', type=str, default=os.getenv("model"))
    parser.add_argument('--item_type', type=str, choices=['movie', 'book'], default='movie')
    args = parser.parse_args()

    
    opt = json.loads(os.getenv("OPT"))
        
    if not (model_name := args.model):
        raise ValueError("Model not defined")  


    # ========================================================================
    # ========================================================================
    # MOVIES
    # item_type = 'movie'
    # BOOKS

    # item_type = 'movie'
    item_type = args.item_type
    print(item_type)

    item_str = 'MOVIES' if item_type == 'movie' else 'BOOKS'
    item_id_col = 'imdbId' if item_type == 'movie' else 'item_id'
    
    extractor = ExtractorLLM(model_name=model_name,
                        item_type=item_type,
                        plot_dir=f'../data_textual_features/extractions_and_plots_{item_str}/plots',
                        item_list_csv=f'{item_type}_id_ALL_{item_str}_300.csv', 
                        item_id_col=item_id_col,
                        logs=True,
                        opt_gen=opt,
                        test_dir=None)

    time_0 = time.time()
    
    extractor.set_prompt_version(system=1, user=1, turn=False)
    extractor.process_batch()

    print(f'*** main time: {round(time.time() - time_0, 3)} sec \n\n')    

    del extractor
    gc.collect()

    clean(
        csv_id_file=f'{item_type}_id_ALL_{item_str}.csv',
        csv_extraction_file='out_all.csv', 
        out_filename='out_all_clean.csv', 
        csv_extraction_dir=f'out_{item_type}_ALL', 
        media=item_type, 
        schema=AspectList
    )



if __name__ == "__main__":
    """
    How to run:    
        python extractor.py --model qwen3:30b-a3b
        python extractor.py --model gemma3:27b
    """
    main()