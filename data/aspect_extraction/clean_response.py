import pandas as pd
import json
import argparse

from pydantic import BaseModel, ValidationError
from typing import List

class Aspect(BaseModel):
    aspect: str
    definition: str
    manifestation: str

class AspectList(BaseModel):
    aspects: List[Aspect]


def parse_aspect(aspect, row_dict):
    """Parse a single aspect and merge with row data."""
    new_row = row_dict.copy()
    
    if isinstance(aspect, dict):
        new_row['aspect'] = aspect.get('aspect')
        new_row['definition'] = aspect.get('definition')
        new_row['manifestation'] = aspect.get('manifestation')
        new_row['error'] = None
    else:
        new_row['aspect'] = None
        new_row['definition'] = None
        new_row['manifestation'] = None
        new_row['error'] = row_dict['extraction']
    
    return new_row

def create_error_row(row_dict, error_msg=None):
    """Create a row for validation/parsing errors."""
    print(row_dict)
    print('\n\n')
    print(f'-> {error_msg}')
    return {
        **row_dict,
        'aspect': None,
        'definition': None,
        'manifestation': None,
        'error': error_msg or row_dict['extraction']
    }


def clean_aspects(df, item_identifier, schema):
    all_aspects = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        
        try:
            # Validate using Pydantic model
            schema.model_validate_json(row["extraction"])

            extraction = json.loads(row["extraction"]).get("aspects", None)
            
            if extraction and isinstance(extraction, list):
                all_aspects.extend(parse_aspect(aspect, row_dict) for aspect in extraction)
            else:            
                all_aspects.append(create_error_row(row_dict, "No aspects found"))        
                
        except ValidationError as e:
            all_aspects.append(create_error_row(row_dict, str(e)))

    dataframe = pd.DataFrame(all_aspects)
    return dataframe[[item_identifier, 'item_name', 'prompt_version', 'aspect', 'definition', 'manifestation', 'error']]




def clean(csv_id_file=None, 
         csv_extraction_file=None, 
         csv_extraction_dir=None, 
         out_filename=None,
         media=None, 
         schema=None):
    
    if csv_id_file is None or csv_extraction_dir is None or media is None or schema is None:
        print('Specify .csv file and dir for IDs and OUT to parse and clean.')
        return
    
    parser = argparse.ArgumentParser(description='Clean extractions')
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--item_type', type=str, choices=['movie', 'book'], default='movie')
    args = parser.parse_args()

    df_items = pd.read_csv(f"{csv_id_file}")

    _df = pd.read_csv(f'{csv_extraction_dir}/{args.model}/{csv_extraction_file}', sep=';')
    df = _df.copy()

    item_identifier = 'imdbId' if media == 'movie' else 'item_id'
    df_cleaned = clean_aspects(df, item_identifier=item_identifier, schema=schema)

    df_cleaned = df_items.merge(df_cleaned, left_on=item_identifier, right_on=item_identifier, how='inner')
    if media == 'movie':
        df_cleaned = df_cleaned[['item_id', 'imdbId', 'item_name', 'prompt_version', 'aspect', 'definition', 'manifestation', 'error']]
    else:
        df_cleaned = df_cleaned[['item_id', 'item_name', 'prompt_version', 'aspect', 'definition', 'manifestation', 'error']]
    


    df_cleaned.to_csv(f'{csv_extraction_dir}/{args.model}/{out_filename}', sep=';', index=False)
    print(f'Model: {args.model}')
    print(f'Saved in {csv_extraction_dir}/{args.model}/{out_filename}')



# if __name__ == "__main__":
#     """
#     Example usage:    
#     python clean_response.py --model qwen3:30b-a3b
#     """
    
#     csv_id_file = 'book_id_ALL_BOOKS_ALL.csv'
#     csv_extraction_dir = 'out_book_ALL'
#     csv_extraction_file = 'out_all.csv'
#     out_filename='out_all.csv'

#     clean(csv_id_file=csv_id_file, 
#          csv_extraction_file=csv_extraction_file, 
#          out_filename=out_filename, 
#          csv_extraction_dir=csv_extraction_dir, 
#          media='book', 
#          schema=AspectList
#     )