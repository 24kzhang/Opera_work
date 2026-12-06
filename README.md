# Repository Structure

- [Embedding](Embedding/) contains the exported vectors, their metadata, and the Qwen3-VL-Embedding-2B LoRA adapter.
- [ImageGenerate](ImageGenerate/) contains the code for prompt parsing, retrieval, image generation, evaluation, and revision.
- [KnowledgeGraph](KnowledgeGraph/) contains the graph construction and data processing code, the graph export, and the original opera image archive.
- [SQLLite](SQLLite/) contains the SQLite databases for the knowledge graph and visual evidence.
- [run](run/) contains the core code.

# Environment

## Backend and Data Services

| Component | Version or configuration |
| --- | --- |
| Operating system | Ubuntu 22.04.4 LTS (x86_64) |
| Python virtual environment | Python 3.11.7 in `.venv` |
| Numerical computing and image processing | NumPy 2.4.6, Pillow 12.3.0 |
| Image model inference | ONNX Runtime 1.28.0 with `CPUExecutionProvider` |
| Knowledge graph storage | SQLite 3.41.2 with FTS5 |
| Vector database | Milvus 2.6.17, PyMilvus 2.6.17, etcd 3.5.28 |

## LoRA Training and Evaluation

| Component | Version or configuration used |
| --- | --- |
| Operating system and Python | Ubuntu 22.04.4 LTS (x86_64), Python 3.12.8 in the Conda `qwen` environment |
| GPU and driver | NVIDIA H20-3e, driver 550.163.01 |
| Deep learning framework | PyTorch 2.10.0 built with CUDA 12.8 |
| Model and training frameworks | Transformers 4.57.6, ms-swift 4.2.3, PEFT 0.19.1 |
| GPU acceleration | FlashAttention 2.8.3, Accelerate 1.13.0 |
| Data and image dependencies | Datasets 3.6.0, qwen-vl-utils 0.0.14, NumPy 1.26.4, Pillow 11.3.0 |
