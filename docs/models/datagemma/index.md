---
title: DataGemma
description: DataGemma was a 2024 research release exploring how to ground Gemma 2 models in statistical data from Data Commons. The hosted endpoint and companion Colab notebooks have been retired.
models: [datagemma]
source_url: "https://ai.google.dev/gemma/docs/datagemma.md.txt"
---
# DataGemma

!!! note "Completed 2024 research release"
    DataGemma was a 2024 research release. The hosted DataGemma endpoint and companion Colab notebooks have been retired. Developers looking to ground Gemini and other AI models in Data Commons today can use the [Data Commons MCP Server](https://docs.datacommons.org/mcp/).

DataGemma was a research tool that explored answering plain-language questions using
publicly available statistical data in the [Data Commons](https://datacommons.org/)
repository. The project used fine-tuned versions of [Gemma 2](../gemma-2/index.md),
the [Gemini API](https://ai.google.dev/gemini-api) with Gemini 1.5 Pro, and a set of
libraries built to query Data Commons.

DataGemma explored two techniques for grounding responses in Data Commons statistical
data:

- **Retrieval-Interleaved Generation (RIG)**: A variant of Gemma 2 fine-tuned to recognize when to replace a generated number with statistical information from Data Commons. Model weights remain available for reference on [Kaggle](https://www.kaggle.com/models/google/datagemma-rig){ data-model="datagemma" } and [Hugging Face](https://huggingface.co/google/datagemma-rig-27b-it){ data-model="datagemma" }.
- **Retrieval-Augmented Generation (RAG)**: A variant of Gemma 2 fine-tuned to retrieve relevant statistical queries from Data Commons and build an extended prompt for Gemini 1.5 Pro. Model weights remain available for reference on [Kaggle](https://www.kaggle.com/models/google/datagemma-rag){ data-model="datagemma" } and [Hugging Face](https://huggingface.co/google/datagemma-rag-27b-it){ data-model="datagemma" }.

For research and technical details, see the
[DataGemma technical paper](https://datacommons.org/link/DataGemmaPaper){ data-model="datagemma" }.

## Learn more

### [Data Commons MCP Server](https://docs.datacommons.org/mcp/)

Ground Gemini, Gemma, and other AI models in Data Commons today using the Data Commons MCP Server.

### [DataGemma on Hugging Face](https://huggingface.co/collections/google/datagemma-release){ data-model="datagemma" }

View the archived DataGemma RIG and RAG model cards and weights on Hugging Face.

### [DataGemma RIG on Kaggle](https://www.kaggle.com/models/google/datagemma-rig){ data-model="datagemma" }

View the archived DataGemma RIG model card and weights on Kaggle.

### [DataGemma RAG on Kaggle](https://www.kaggle.com/models/google/datagemma-rag){ data-model="datagemma" }

View the archived DataGemma RAG model card and weights on Kaggle.
