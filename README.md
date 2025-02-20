# LLM & Compression: genomic sequences

[Progress report](https://vojtam.github.io/LLM_and_compression_report/)

## Tasks

1. Test existing genomic language models.
2. Determine their compression ratio on the human genome (or other organisms) and compare it with standard compression models (e.g., gzip, 7zip).
3. It could also be interesting to analyze how much of the compression is attributed to the tokenizer versus the language model itself.
4. Since, unlike natural language, the compressibility of different genomic regions will vary significantly, it might be interesting to create an "information content map" across the human genome.
5. As a bonus task, test whether such a map could be used to improve language model training (e.g., training more intensively on information-dense regions).

- `src/llm_and_compression/arithmetic_encoder/LLMProbabilityModel.py` - LLM interface responsible for token-by-token language modelling designed to be plugged into Arithmetic encoder.
- `src/llm_and_compression/arithmetic_encoder/coder.py` - implementation of the encoding algorithm.