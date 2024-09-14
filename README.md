# LLM & Compression: genomic sequences
* [basic demo](basic_demo.ipynb): basic idea how to combine 🤗 `transformer` and `arithmetic_compressor` packages, compression ratio on some DNA
* [webapp demo](https://vojtam-dna-llm-compress-frontend.static.hf.space) using the LLM compression - select a region on igv (by zooming or panning) and run the encoder
> Note that the API runs on a low-tier single-core CPU, and therefore, anything larger than 512 bp will probably take a lot of time.
> see [API documentation](https://vojtam-dna-llm-compressor.hf.space/docs) for description of the endpoints. 


