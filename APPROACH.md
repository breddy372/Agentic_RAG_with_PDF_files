# Project Approach and Architectural Decisions

This document outlines the design decisions, assumptions, challenges, and optimizations made while building the LangGraph-based Hybrid RAG application.

## 1. Architectural Approach
The system was designed as a modular, API-first Retrieval-Augmented Generation (RAG) pipeline using **FastAPI** for serving, **LangGraph** for workflow orchestration, and **FAISS/BM25** for hybrid retrieval.

* **Workflow Orchestration (LangGraph):** The core logic is structured as a state graph (`validate_input` -> `retrieve` -> `bot_response`). This ensures a predictable, atomic execution flow. A `MemorySaver` checkpointer is attached to the graph, enabling out-of-the-box conversational memory keyed by `thread_id`.
* **Hybrid Retrieval:** The system employs a dual-search strategy to maximize recall and precision:
  * **Dense Search (Semantic):** Uses `all-MiniLM-L6-v2` local embeddings stored in a FAISS vector database to find contextually similar snippets.
  * **Sparse Search (Keyword):** Uses `BM25Okapi` to find precise keyword matches, particularly useful for specific acronyms or employee plan codes.
  * **Fusion Pipeline:** Results from both indexers are merged using **Reciprocal Rank Fusion (RRF)**. This algorithm mathematically balances the rankings, ensuring documents that score well in both semantic meaning and keyword presence rise to the top.
* **Open-Source LLM Integration:** The system uses the HuggingFace Inference API with the `meta-llama/Llama-3.1-8B-Instruct` model (via the free `novita` provider). This decouples the project from expensive proprietary APIs like OpenAI.

## 2. Key Design Choices & Optimizations
* **Local Embeddings for Cost & Speed:** Instead of hitting cloud APIs for embeddings, the system runs `sentence-transformers/all-MiniLM-L6-v2` locally. This guarantees zero cost during the heavy indexing phase and eliminates network latency during retrieval.
* **Conversational Memory via Context Injection:** Rather than passing the entire conversation history into a massive prompt wall, the `bot_response_node` dynamically transforms the LangChain `state["messages"]` into a clean HuggingFace-compatible message array. The retrieved context is only injected into the *final* user prompt. This preserves the LLM's understanding of the back-and-forth chat history without diluting attention.
* **File Structure & Metadata Preservation:** When parsing the raw `.txt` files from the `extracted_data/` directory, the code uses folder hierarchies to infer metadata (`document_name`, `page_number`, `content_type`). This metadata is passed into the Vector Store, ensuring the LLM can cite its sources precisely.

## 3. Assumptions
* **Clean Data Input:** The system assumes the input data inside `extracted_data/` has been reasonably cleaned. It treats each `.txt` file as a distinct, retrieveable chunk.
* **Serverless Inference Reliability:** The HuggingFace free tier API is utilized for the LLM. While highly cost-effective, it assumes occasional rate limits or cold starts are acceptable for this proof-of-concept phase.
* **Memory Constraints:** The FAISS and BM25 indexes are loaded entirely into RAM. Given the current dataset (174 chunks), this requires minimal memory (~50MB). For gigabyte-scale datasets, a disk-backed vector store (like Milvus or Qdrant) would be implemented.

## 4. Challenges Addressed
* **LLM Provider Compatibility:** Initial attempts to use `Mistral-7B-Instruct-v0.3` failed on the free HuggingFace tier due to specific "chat_completion" endpoint restrictions. The client was refactored to explicitly use the `novita` provider routing to `meta-llama/Llama-3.1-8B-Instruct`, stabilizing the pipeline.
* **Conversational Context Loss:** Early tests showed the LLM forgetting the thread history. The fix involved refactoring the `bot_response_node` to pass the entire list of historical messages to the LLM's chat API, rather than manually flattening them into a single string.
* **Dependency Conflicts:** The local environment suffered a broken `scipy` installation which blocked the HuggingFace embeddings. A forced reinstallation of the core math libraries (`numpy`, `scipy`) resolved the block before building the index.

## 5. Test Results
The API was tested end-to-end via Swagger and automated scripts.

**Test 1: Hybrid Retrieval Effectiveness**
* **Query:** *"what info I can get from benefit options pdf"*
* **Semantic Only:** Found general benefits information.
* **Keyword Only:** Found exact matches for the term 'options'.
* **Hybrid (RRF):** Successfully balanced both, surfacing the `Benefit_Options` document on Page 1 as a top hit alongside deeply detailed coverage documents.

**Test 2: Conversational Memory Validation**
Using a fixed `thread_id`:
1. **User:** *"What information is available in the benefit options pdf?"* 
   * **Bot:** Acknowledged the title but correctly noted the specific chunk lacked deep details.
2. **User:** *"Can you summarize the vision coverage details from that plan?"*
   * **Bot:** Correctly carried over the context of the health plans, outlining exams, glasses, and contact lenses coverage.
3. **User:** *"What was the very first question I asked you in this conversation?"*
   * **Bot:** Accurately repeated: *"What information is available in the benefit options pdf?"* — proving multi-turn state persistence is fully functional.
