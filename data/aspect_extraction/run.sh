# python extractor.py --model qwen3:30b-a3b
# ollama stop qwen3:30b-a3b
python extractor.py --model gpt-oss:20b --item_type movie

sleep 200

python extractor.py --model gpt-oss:20b --item_type book

ollama stop gpt-oss:20b


sleep 600


python extractor.py --model gemma3:27b --item_type movie

sleep 200

python extractor.py --model gemma3:27b --item_type book

ollama stop gemma3:27b