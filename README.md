

# Locally Deployed LLM Inference Platform

A self-hosted Large Language Model (LLM) inference platform built using **vLLM, Azure Kubernetes Service (AKS), Terraform, and NVIDIA GPU Operator**. The project provisions GPU-enabled infrastructure, deploys Qwen2.5-7B-Instruct-AWQ for inference, and provides a multi-user FastAPI client for interacting with the model through an OpenAI-compatible API.

## Overview

The objective of this project is to build an infrastructure for hosting and serving an open-weight LLM without depending on external inference APIs such as OpenAI or Anthropic.

The platform uses:

- **Qwen2.5-7B-Instruct-AWQ** as the self-hosted language model.
- **vLLM** as the inference and serving engine.
- **Azure Kubernetes Service (AKS)** for container orchestration.
- **NVIDIA GPU Operator** for GPU driver, device plugin, and container toolkit management.
- **Terraform** for infrastructure provisioning.
- **FastAPI** for building a multi-user inference client.

The model is deployed on an NVIDIA T4 GPU-backed AKS node and exposed through an OpenAI-compatible inference endpoint.

## Architecture

```text
                    Users
                      |
                      |
             Multi-User FastAPI Client
                      |
             User and Session Management
                      |
              Conversation Histories
                      |
                      |
              vLLM Inference API
               /v1/chat/completions
                      |
                      |
             Kubernetes Service
                      |
                      |
              vLLM Deployment
                      |
             Qwen2.5-7B-Instruct-AWQ
                      |
                      |
                NVIDIA T4 GPU
                      |
              Azure AKS Cluster
                      |
              NVIDIA GPU Operator

       Infrastructure Provisioning
                      |
                   Terraform
                      |
                  Microsoft Azure
```

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Infrastructure as Code | Terraform | Provisioning Azure infrastructure |
| Cloud Platform | Microsoft Azure | Hosting infrastructure |
| Container Orchestration | Kubernetes / AKS | Scheduling and managing workloads |
| GPU Management | NVIDIA GPU Operator | GPU drivers and device management |
| Inference Engine | vLLM | LLM inference and serving |
| Language Model | Qwen2.5-7B-Instruct-AWQ | Open-weight LLM |
| Quantization | AWQ | Reduced model memory requirements |
| Backend Client | FastAPI | Multi-user API |
| HTTP Client | HTTPX | Asynchronous inference requests |
| Container Runtime | Docker / containerd | Container execution |

## Infrastructure Provisioning

Terraform provisions the Azure Kubernetes Service cluster with separate system and GPU node pools.

### Node Pool Configuration

| Node Pool | VM Size | Purpose |
|---|---|---|
| System | Standard_D2s_v3 | Kubernetes system workloads |
| GPU | Standard_NC4as_T4_v3 | LLM inference workloads |

The GPU node uses an NVIDIA T4 GPU with 16 GB marketed VRAM capacity.

The GPU node pool is configured with:

- Kubernetes label: `workload=gpu`
- GPU taint: `nvidia.com/gpu=present:NoSchedule`
- GPU resource allocation: `nvidia.com/gpu: 1`
- Ubuntu 22.04

The GPU node is isolated from general workloads using Kubernetes taints and tolerations.

### Terraform Components

- `versions.tf` – Terraform and provider version constraints, HCP Terraform backend.
- `providers.tf` – Azure, Kubernetes, and Helm provider configuration.
- `variables.tf` – Infrastructure configuration variables.
- `aks.tf` – AKS cluster and node pool provisioning.
- `gpu-operator.tf` – NVIDIA GPU Operator installation.
- `outputs.tf` – Cluster information and access commands.

## NVIDIA GPU Operator

The NVIDIA GPU Operator manages the GPU software stack within the Kubernetes cluster.

It handles:

- NVIDIA GPU drivers.
- NVIDIA Container Toolkit.
- Kubernetes NVIDIA Device Plugin.
- GPU resource discovery and allocation.
- GPU monitoring components.

The GPU Operator is installed through Terraform using Helm.

This eliminates the need to manually configure GPU drivers and device plugins on individual Kubernetes nodes.

## LLM Deployment with vLLM

The platform uses **Qwen2.5-7B-Instruct-AWQ**, an instruction-tuned open-weight language model.

vLLM serves the model through an OpenAI-compatible API.

### Inference Configuration

| Parameter | Configuration |
|---|---|
| Model | Qwen/Qwen2.5-7B-Instruct-AWQ |
| Inference Engine | vLLM |
| Quantization | AWQ |
| Data Type | FP16 |
| GPU | NVIDIA T4 |
| GPU Memory Utilization | 0.90 |
| Maximum Model Length | 4096 tokens |
| Maximum Concurrent Sequences | 8 |
| CUDA Graphs | Disabled using `--enforce-eager` |
| API Port | 8000 |

### GPU Memory Optimization

The NVIDIA T4 has approximately 15 GiB of usable GPU memory.

The inference configuration uses AWQ quantization to reduce model weight memory requirements.

Important optimization techniques include:

**1. AWQ Quantization**

Uses 4-bit weight quantization to reduce GPU memory consumption while retaining useful model quality.

**2. FP16 Execution**

Uses half-precision floating-point computation, compatible with the T4 architecture.

**3. KV Cache Management**

vLLM maintains Key-Value (KV) cache entries to avoid recomputing attention states for previously processed tokens.

The available KV cache memory determines how many tokens and concurrent sequences can be accommodated.

**4. Concurrency Configuration**

The `--max-num-seqs=8` setting limits the maximum number of concurrently scheduled sequences.

These configurations balance GPU memory consumption, inference capacity, and execution overhead.

## Multi-User Inference Client

A FastAPI-based client provides a multi-user interface to the shared vLLM inference endpoint.

Multiple users can interact with the same deployed model while maintaining separate conversation sessions.

### Features

- User registration with unique user IDs.
- Independent conversation sessions.
- User-specific conversation histories.
- Concurrent inference requests.
- Session retrieval and deletion.
- Asynchronous HTTP communication with vLLM.

### Request Flow

1. A user registers through the FastAPI client.
2. The application generates a unique user ID.
3. The user creates an independent conversation session.
4. Messages are sent to the FastAPI `/chat` endpoint.
5. The client forwards the conversation context to the vLLM API.
6. vLLM processes the request using the shared Qwen model.
7. The generated response is returned to the requesting user.
8. Conversation history is maintained separately for each user and session.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/users` | Register a new user |
| GET | `/users` | Retrieve registered users |
| POST | `/users/{user_id}/sessions` | Create a conversation session |
| POST | `/chat` | Send a message to the LLM |
| GET | `/users/{user_id}/sessions/{session_id}` | Retrieve conversation history |
| DELETE | `/users/{user_id}/sessions/{session_id}` | Delete a conversation session |
| GET | `/health` | Check client health |

### Multi-User Architecture

Each user has a separate session collection.

```text
User 1
  |
  +-- Session A
  |     +-- Message History
  |
  +-- Session B
        +-- Message History


User 2
  |
  +-- Session C
  |     +-- Message History
  |
  +-- Session D
        +-- Message History


              |
              |
         Shared vLLM
              |
         Qwen Model
              |
          NVIDIA T4
```

All users share the same inference engine and GPU resources, while their conversation histories are maintained independently by the client.

**Note:** The current implementation uses in-memory conversation storage and a local JSON file for user records. It is a multi-user prototype, not a production authentication system. Authentication, persistent database storage, authorization, and secure public access are future enhancements.

## Project Structure

```text
.
├── terraform/
│   ├── versions.tf
│   ├── providers.tf
│   ├── variables.tf
│   ├── aks.tf
│   ├── gpu-operator.tf
│   ├── outputs.tf
│   └── .terraform.lock.hcl
│
├── k8s/
│   └── vllm-deployment.yaml
│
├── scripts/
│   ├── gpu-nodes-scaling.sh
│   └── verify.sh
│
├── client/
│   ├── multi_user_client.py
│   └── users.json
│
└── README.md
```

## Deployment Guide

### Prerequisites

- Azure subscription.
- Terraform installed.
- Azure CLI installed.
- kubectl installed.
- Helm installed.
- Docker installed.
- Access to an Azure region with available NVIDIA T4 GPU quota.
- HCP Terraform workspace configured for local execution.

### 1. Authenticate with Azure

```bash
az login
```

Set the appropriate subscription:

```bash
az account set --subscription "<SUBSCRIPTION_ID>"
```

### 2. Provision Infrastructure

Navigate to the Terraform directory:

```bash
cd terraform
```

Initialize Terraform:

```bash
terraform init
```

Review the infrastructure plan:

```bash
terraform plan
```

Provision the AKS cluster and GPU infrastructure:

```bash
terraform apply
```

### 3. Configure Kubernetes Access

Retrieve AKS credentials:

```bash
az aks get-credentials \
  --resource-group rg-vllm-serving-aks \
  --name vllm-serving-aks
```

Verify the nodes:

```bash
kubectl get nodes
```

Verify GPU availability:

```bash
kubectl get nodes -l workload=gpu
```

### 4. Deploy vLLM

Navigate to the Kubernetes manifest:

```bash
kubectl apply -f k8s/vllm-deployment.yaml
```

Monitor deployment status:

```bash
kubectl get pods -w
```

Check the logs:

```bash
kubectl logs deployment/vllm
```

### 5. Verify Inference

Run the verification script:

```bash
bash scripts/verify.sh
```

Alternatively, expose the service locally through port forwarding:

```bash
kubectl port-forward svc/vllm 8000:8000
```

Verify the model endpoint:

```bash
curl http://localhost:8000/v1/models
```

### 6. Start the Multi-User Client

Install the client dependencies:

```bash
pip install fastapi uvicorn httpx
```

Initialize the user configuration:

```bash
echo '{}' > client/users.json
```

Configure the vLLM endpoint:

```bash
export VLLM_URL=http://localhost:8000/v1
```

Start the FastAPI client:

```bash
cd client
python multi_user_client.py
```

The client will be available at:

```text
http://localhost:8080
```

Interactive API documentation:

```text
http://localhost:8080/docs
```

## Cost Management

GPU-backed cloud infrastructure can become expensive when left running.

The project includes a GPU node scaling script to manage the lifecycle of the GPU node pool.

Check the current status:

```bash
bash scripts/gpu-nodes-scaling.sh status
```

Scale the GPU node pool to zero:

```bash
bash scripts/gpu-nodes-scaling.sh in
```

Scale the GPU node pool back to one:

```bash
bash scripts/gpu-nodes-scaling.sh out
```

When the infrastructure is no longer required, destroy it:

```bash
cd terraform
terraform destroy
```

**Important:** Scaling the GPU node pool to zero does not eliminate the cost of the remaining AKS system infrastructure. Destroy the Terraform-managed infrastructure when the project is not in use.

## Current Limitations

- Single vLLM replica.
- Single NVIDIA T4 GPU.
- No public ingress or TLS configuration.
- No production-grade user authentication or authorization.
- Conversation histories are stored in memory.
- User records are stored in a local JSON file.
- No persistent model-weight cache.
- No distributed session management.
- No production load-testing or continuous observability stack.

## Future Enhancements

- Add JWT-based authentication and role-based access control.
- Introduce PostgreSQL or Redis for persistent user and session storage.
- Deploy the FastAPI client inside Kubernetes.
- Configure HTTPS ingress and secure external access.
- Add Prometheus and Grafana for inference monitoring.
- Integrate LangSmith for LLM tracing and observability.
- Implement workload-based autoscaling for inference workers.
- Introduce persistent model caching to reduce cold-start time.
- Evaluate TTFT, TPOT, average latency, P95/P99 latency, and throughput under concurrent workloads.

## Key Learning Outcomes

- Self-hosting open-weight language models on cloud GPU infrastructure.
- Deploying and managing GPU workloads using Kubernetes.
- Understanding vLLM inference serving and KV-cache management.
- Working with AWQ quantization and GPU memory constraints.
- Provisioning cloud infrastructure using Terraform.
- Integrating NVIDIA GPU Operator with AKS.
- Building asynchronous multi-user inference clients.
- Managing concurrent requests and independent conversation sessions.

---

**Project Focus:** Cloud Infrastructure | LLM Inference Serving | GPU Optimization | Kubernetes | Multi-User AI Systems

