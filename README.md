# LLM & Compression: genomic sequences
* [basic demo](basic_demo.ipynb): basic idea how to combine 🤗 `transformer` and `arithmetic_compressor` packages, compression ratio on some DNA
* [webapp demo](https://vojtam-dna-llm-compress-frontend.static.hf.space) using the LLM compression - select a region on igv (by zooming or panning) and run the encoder
> note that the api runs on low-tier single-core cpu and anything larger than 512 bp will probably take a lot of time. 


