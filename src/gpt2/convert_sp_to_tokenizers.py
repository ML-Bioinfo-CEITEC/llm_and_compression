from transformers import AutoTokenizer
from transformers.convert_slow_tokenizer import GPT2Converter, SentencePieceExtractor

extractor = SentencePieceExtractor("tokenizers/dna_sp_tokenizer_512.model")
vocab, merges = extractor.extract()

checkpoint = "vojtam/gengpt2_1024_medium"
old_tokenizer = AutoTokenizer.from_pretrained(checkpoint)

gpt2_conv = GPT2Converter(old_tokenizer)
converted_tokenizer = gpt2_conv.converted(vocab, merges)
