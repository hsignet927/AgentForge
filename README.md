# AgentForge

**A framework for building and rigorously testing agents that process complex context, execute defined operations, and fuse derived data models.**

AgentForge is a comprehensive framework designed to handle the entire lifecycle of sophisticated autonomous agents. It provides the architecture, core algorithms, and evaluation modules necessary to create agents that are not only capable executors but also rigorous processors of complex information.

## ✨ Features

*   **Complex Context Processing:** Advanced systems for ingesting, compressing, and managing complex multi-modal context data through features like context compression and structured data models.
*   **Intelligent Action Execution:** Core machinery for defining, tracking, and executing defined operations, utilizing a sophisticated tool and sandbox execution layer.
*   **Data Model Fusion:** Implements algorithms for fusing derived data models, ensuring that all resulting insights are coherent and reliable.
*   **Agent Core Architecture:** Built around a solid LADO (Language Agent Discovery & Orchestration) architecture, providing predictable state management and cohesive operation planning.
*   **Rigorous Testing and Evaluation:** Comprehensive testing suites, including automated lifecycle testing and humanevaling of agent outputs, ensuring agent reliability and factual correctness.
*   **LLM Integration:** Modular API layers designed for seamless integration with various Large Language Models (LLMs), facilitating sophisticated prompt building and response handling.
*   **Cost and Performance Monitoring:** Built-in monitoring modules for tracking operational costs and performance across agent execution.

## 🛠 Setup and Installation

Due to the complexity and nature of AgentForge, specific configuration depends on the intended implementation (e.g., CLI wrapper, backend service).

### Prerequisites

*   Python 3.x
*   Dependencies as specified in `requirements.txt` (if available in the full project structure)

### Getting Started

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/hsignet927/AgentForge.git
    cd AgentForge
    ```
2.  **Set up the Environment:**
    Environment variables related to LLM access, API keys, and execution credentials must be configured (details described in `config/settings.env`).
3.  **Initialize Agent:** Use the CLI entry point (referenced by `agt_adapter_cli.py`) to define an initial goal and context:
    ```bash
    python src/agt_adapter_cli.py build [task] --context [data]
    ```

## 🧠 Core Components

AgentForge is structured around several interconnected core modules that handle the critical aspects of agent operation:

### Architecture

*   **LADON Architecture (`src/core/ladon_architecture.py`):** Defines the systemic backbone for agent planning, discovery, and orchestration.
*   **Object Model (`src/core/object_model.py`):** The schema foundation for all data, agent states, and executed operations.
*   **Cost Monitor (`src/core/cost_monitor.py`):** Tracks resource consumption and operational costs.
*   **FM Fusion Algorithm (`src/core/fm_fusion_algorithm.py`):** The mechanism responsible for combining diverse data inputs into cohesive derived data models.

### Data and Context Management

*   **Context Data (`src/context_data.py`):** Manages the flow, compression, and handling of input context provided to the agent.
*   **Data Ingestion (`src/data_ingestion.py`):** Interfaces with external sources to bring raw data into the agent's operating memory.
*   **Context Compression (`src/compress_context.py`):** Handles minimizing the necessary context while retaining critical information for efficient processing.

### Interaction and Tools

*   **Tool Registry (`src/core/tool_registry.py`):** A registry mapping available tools and functions that agents can use during execution.
*   **Sandbox Executor (`src/network/sandbox_executor.py`):** Provides a controlled environment for safe execution of tools, ensuring isolation and reliable operation.
*   **LLM API (`src/api/llama_model.py`, `src/api/prompt_builder.py`):** Handlers for interacting with Language Models, enabling agents to formulate plans and generate conclusions.

## 📚 Documentation and Evaluation

Documentation exists separately for module context and user guides focusing on best practices for operational setup and rigorous validation.

*   View detailed Module Documentation in `terraform_module_documentation`.
*   Context details for system setup are found in `src/ciphertax.md`.
*   Rigorous performance validation is handled by the extensive testing suite located in the `tests/` directory, including `test_server.py`, `test_async_lifecycle.py`, and agent evaluation routines (`humaneval_evaluator.py`).