# Kaggle GPU offload: embeddings + OCR

Run every local command from the repository root, and never while a build is running.

1. **Kaggle account.** Sign in at kaggle.com and verify your phone number (Settings > Phone verification). Kaggle only allows GPU and Internet after that.
2. **Create the dataset.** Datasets > New Dataset, name it `kb-offload`, keep it Private, and upload these 4 files:
   - `gpu_offload/missing.jsonl` (641 MB)
   - `gpu_offload/scanned_pdfs.zip` (35 scanned PDFs; Kaggle may unpack it into a folder, which the notebook handles)
   - `embed_on_gpu.py`
   - `ocr_on_gpu.py`
3. **Import the notebook.** Code > New Notebook, then File > Import Notebook and upload `gpu_offload/kaggle_kb.ipynb`. In the right-hand panel: Add Input > Your Datasets > `kb-offload`. Under Settings, set Accelerator to **GPU T4 x2** (or P100) and turn **Internet on**.
4. **Run it.** Click Save Version > Save & Run All (Commit). It runs in the background, so you can close the tab. Expect about 3-5 hours, well inside Kaggle's 12-hour limit: the embeddings take 10-40 min, then OCR takes the rest. The last cell prints the vector count, which should equal the line count, and the OCR page total.
5. **Download.** Open the finished version > Output. Download every file in `emb_out/` (4 `.npy` files and 4 `_keys.json` files) into `gpu_offload/emb_out/`, and `ocr_out.zip` into `gpu_offload/`. If you use "Download all", unzip it so that the same two paths exist.
6. **Import and finish locally:**
   ```
   python build_knowledge.py import-vectors gpu_offload/emb_out
   python build_knowledge.py import-ocr gpu_offload/ocr_out.zip
   python build_knowledge.py
   python build_knowledge.py index-extras
   python eval/run_eval.py --modes dense bm25 hybrid
   ```
   `import-vectors` should report about 629,053 imported vectors. The build should then embed only a few thousand new chunks on the CPU (the OCR text plus the fixed algorithmica repo), not hundreds of thousands. If it starts embedding far more, stop it and check the import step.

If the commit fails partway, run it again. Finished embedding parts and OCR'd PDFs in `/kaggle/working` are skipped only within the same interactive session; a new commit starts from scratch.
