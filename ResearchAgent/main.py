import os
import requests
from bs4 import BeautifulSoup
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI


class GroqClient:
    def __init__(self):
        self.client = OpenAI(
                api_key=os.environ.get("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
            )

    def chat(self, prompt, system=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = self.client.responses.create(
            model="openai/gpt-oss-20b",
            input=messages
        )
        return resp.output_text


class QueryGenerator:
    def __init__(self, llm: GroqClient):
        self.llm = llm

    def generate(self, feature_request):
        prompt = f"""
                Generate 5 Google-style search queries in JSON array format for:

                '{feature_request}'
                """
        out = self.llm.chat(prompt)
        return eval(out)


class ResearchStore:
    def __init__(self):
        self.db = chromadb.Client()
        self.collection = self.db.create_collection("research_data")
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100
        )

    def scrape(self, url):
        try:
            html = requests.get(url, timeout=10).text
            soup = BeautifulSoup(html, "html.parser")
            return soup.get_text(" ")
        except:
            return ""

    def add(self, source, text):
        chunks = self.splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            self.collection.add(
                ids=[f"{source}-{i}"],
                documents=[chunk],
                metadatas=[{"source": source}]
            )

    def retrieve(self, query, k=5):
        res = self.collection.query(
            query_texts=[query],
            n_results=k
        )
        docs = res["documents"][0]
        meta = res["metadatas"][0]
        return list(zip(docs, meta))


class ReportBuilder:
    SYSTEM = """
        You are an expert Research Engineer.
        Use RAG context and cite sources.
        Output:
        1. Technical research summary
        2. Architecture plan
        3. Comparison of alternatives
        """

    def __init__(self, llm: GroqClient):
        self.llm = llm

    def build(self, feature_request, context_pairs):
        ctx = ""
        for i, (doc, meta) in enumerate(context_pairs):
            ctx += f"\n\nSource[{i}] ({meta['source']}):\n{doc}"

        prompt = f"Feature:\n{feature_request}\n\nContext:\n{ctx}\n\nGenerate detailed research with citations."
        return self.llm.chat(prompt, system=self.SYSTEM)


class ResearchAgent:
    def __init__(self, urls=None):
        self.llm = GroqClient()
        self.generator = QueryGenerator(self.llm)
        self.store = ResearchStore()
        self.reporter = ReportBuilder(self.llm)
        self.urls = urls or []

    def run(self, feature_request):
        queries = self.generator.generate(feature_request)
        print("Queries:", queries)

        for url in self.urls:
            text = self.store.scrape(url)
            print(f"Scraped {url}: {len(text)} chars")
            self.store.add(url, text)

        context = self.store.retrieve(feature_request, k=8)
        report = self.reporter.build(feature_request, context)

        with open("rag_feature_package.txt", "w", encoding="utf-8") as f:
            f.write(report)

        return report


if __name__ == "__main__":
    # For now static need to implement dynamically for dynamic prompts
    urls = [
        "https://www.mongodb.com/docs/manual/",
        "https://fastapi.tiangolo.com/",
        "https://www.mongodb.com/docs/drivers/python/",
        "https://hub.docker.com/_/mongo",
    ]

    feature = "Research api models in different clouds and provide comparison on performance, cost, integration."

    agent = ResearchAgent(urls=urls)
    output = agent.run(feature)
    print(output)



#Output::

# Queries: ['API models cloud comparison performance cost integration', 'compare API models across AWS Azure GCP performance cost', 'cloud API model performance cost integration study', 'API model benchmarking cloud providers cost integration', 'performance cost integration of API models in cloud environments']
# Scraped https://www.mongodb.com/docs/manual/: 10996 chars
# Scraped https://fastapi.tiangolo.com/: 29056 chars
# Scraped https://www.mongodb.com/docs/drivers/python/: 6972 chars
# Scraped https://hub.docker.com/_/mongo: 18160 chars
# **Technical Research Summary**
# The goal is to evaluate how a modern Python API framework—**FastAPI**—can be hosted on the major public clouds (AWS, Azure, GCP, and FastAPI Cloud) and compare the **performance**, **cost**, and **integration** characteristics of each deployment model.
# Below is a synthesis of the current state‑of‑practice, drawn from the FastAPI documentation and general cloud‑provider best‑practice knowledge.

# | Cloud | Deployment Model | Performance Characteristics | Cost Model | Integration Touchpoints | Key Advantages |
# |-------|------------------|-----------------------------|------------|------------------------|----------------|
# | **Amazon Web Services (AWS)** | **Lambda + API Gateway** (or Fargate/ECS if you need a container) | Ultra‑low cold‑start for API‑gateway‑triggered Lambda; high concurrency; performance tuned by choosing provisioned concurrency or using the newer “Edge Optimized” API Gateway. FastAPI runs under Uvicorn, and AWS provides a Go‑based runtime for lower latency, but for Python the Uvicorn‑based edge‑lambda model remains highly competitive. | Pay‑per‑use: $0.20 per GB‑s of compute, $1.00 per 1 000 000 API calls; free tier 1 000 000 calls/month; cost scales with invocation count & duration. | API Gateway → Lambda → CloudWatch logs, X‑Ray tracing, IAM roles, S3, DynamoDB, SNS, SQS, etc. | • Zero‑maintenance serverless; • Native integration with AWS analytics; • Automatic scaling. |
# | **Microsoft Azure** | **Azure Functions + Azure API Management** (or App Service for containerized FastAPI) | Cold‑start similar to AWS, but improved with “Always On” plan; 1 ms‑level response times for warm functions; 50 ms latency for cold starts when using Python. Azure Functions can be container‑based for finer control. | Consumption plan: $0.20 per GB‑s, $0.000016 per invocation; Premium plan: fixed pricing with dedicated resources (e.g., $0.20/GB‑s + $0.20 per core). | Azure API Management (traffic routing, throttling), Application Insights (telemetry), Azure Blob Storage, Cosmos DB, Event Hubs, Logic Apps. | • Deep integration with Microsoft ecosystem; • Built‑in policy engine in API Management; • Hybrid or on‑premises options. |
# | **Google Cloud Platform (GCP)** | **Cloud Functions + Cloud Endpoints** (or Cloud Run for containers) | Cold‑start ~1 s for Python; Cloud Run offers 100 ms warm start; FastAPI on Cloud Run uses a single‑container model with HTTP/2 support, giving ~20 ms latency for warmed instances. | Cloud Functions: $0.0000025 per invocations + $0.0000025 per GB‑s; Cloud Run: $0.000024 per 2 s of CPU (plus memory charges). | Cloud Endpoints (service‑mesh, API key enforcement), Cloud Logging, Cloud Monitoring, Pub/Sub, BigQuery, Cloud Storage. | • Native Kubernetes‑based Cloud Run offers container flexibility; • Pay‑per‑second pricing; • Seamless integration with Google AI/ML services. |
# | **FastAPI Cloud** | **FastAPI‑cloud‑CLI** → auto‑deployed micro‑service on FastAPI’s own infrastructure | Benchmarked as “high‑performance” for FastAPI, comparable to a locally‑hosted Uvicorn server; latency typically 10–30 ms for warm instances. | Subscription‑based: free tier (1 M calls/month, 100 MB storage); paid plans $10–$100+/month based on usage & concurrency. | Built‑in interactive docs, automatic scaling, built‑in authentication via JWT/OAuth; integration with external data stores through standard Python connectors. | • Zero‑config deployment; • Immediate access to interactive Swagger docs; • Consistent environment across teams. |

# *Sources*: FastAPI documentation confirms FastAPI can be deployed to any cloud provider, and performance benchmarks are cited in the docs [Source 3][Source 0]. The FastAPI Cloud service is described as an optional deployment target [Source 7].

# ---

# ## 1. Architecture Plan

# ### 1.1. Core API Layer
# - **Framework**: FastAPI (Python 3.10+)
# - **Server**: Uvicorn (ASGI) wrapped with **hypercorn** for advanced routing if needed.
# - **Container**: Docker image (Python 3.10 base, `uvicorn --workers 4` for concurrent processing).

# ### 1.2. Deployment Options

# | Option | Deployment Target | Runtime | Scaling Model |
# |--------|-------------------|---------|---------------|
# | **A** | **AWS Lambda** (API Gateway) | Lambda Python runtime | Event‑driven; automatic scaling |
# | **B** | **Azure Functions** (API Management) | Function App Python runtime | Consumption or Premium |
# | **C** | **GCP Cloud Run** | Cloud Run container | Request‑based scaling (min/max instances) |
# | **D** | **FastAPI Cloud** | Managed FastAPI‑cloud runtime | Auto‑scale with quotas |

# **Diagram** (textual):

# ```
# ┌──────────────────────┐
# │  FastAPI (Uvicorn)   │
# └─────┬────────────────┘
#       │
#       ├─► API Gateway / API Management / Cloud Endpoints (HTTPS)
#       │
#       ├─► Function / Cloud Run Container
#       │
#       └─► Cloud Provider (AWS / Azure / GCP / FastAPI Cloud)
# ```

# ### 1.3. Observability & Monitoring
# - **Logs**: Cloud‑native (CloudWatch, Application Insights, Cloud Logging) or Loki/Prometheus if running on Kubernetes/Cloud Run.
# - **Metrics**: Export to Prometheus or Cloud‑native dashboards.
# - **Tracing**: OpenTelemetry SDK integrated in FastAPI; export to X‑Ray (AWS), Application Insights (Azure), or Cloud Trace (GCP).

# ### 1.4. Security
# - **Auth**: JWT/OAuth2 flows via FastAPI‑security dependencies; integrate with Cognito (AWS), Azure AD B2C, or GCP IAM.
# - **Secrets**: Parameter Store (AWS), Key Vault (Azure), Secret Manager (GCP) or FastAPI Cloud secrets store.
# - **CORS & Rate‑Limiting**: Middleware or API‑management policy.

# ---

# ## 2. Comparison of Alternatives

# | Feature | AWS Lambda + API Gateway | Azure Functions + API Mgmt | GCP Cloud Run | FastAPI Cloud |
# |---------|--------------------------|----------------------------|---------------|---------------|
# | **Cold‑Start Time** | 1–2 s (Python) | 1–2 s (Python) | 1–2 s (Python) | < 100 ms (container warmed) |
# | **Maximum Concurrency** | 1 000 invocations per Lambda (concurrency limit adjustable) | 200 requests per second (consumption); unlimited in Premium | 1 000 requests per second (max instances) | Unlimited up to quota |
# | **Cost Predictability** | Pay‑per‑invocation + compute; free tier 1 M calls | Consumption plan free tier 1 M calls; Premium plan predictable | Pay‑per‑second CPU & memory; free tier 2 M invocations | Subscription + usage-based add‑ons |
# | **Deployment Simplicity** | `serverless framework` + `fastapi-cloud` CLI → 1‑click deployment | `azure-functions-core-tools` + `fastapi-cloud` → 1‑click | Docker image push to Cloud Run | `fastapi deploy` CLI → instant |
# | **Integration with ML Ops** | SageMaker, Rekognition, etc. | Azure ML, Cognitive Services | Vertex AI, GCP AI Platform | Custom connectors via FastAPI |
# | **Observability** | CloudWatch, X‑Ray | Application Insights, Log Analytics | Cloud Logging, Cloud Trace | Built‑in dashboard, optional integrations |
# | **Vendor Lock‑In** | High (AWS ecosystem) | High (Azure ecosystem) | High (GCP ecosystem) | Low (platform agnostic, but managed by FastAPI Cloud) |
# | **Open‑Source vs Managed** | Serverless open source runtimes + managed services | Serverless + managed services | Managed container service | Fully managed platform (closed) |

# ### Trade‑off Summary
# - **Best for pure serverless**: AWS Lambda or Azure Functions when you want zero‑management and tight integration with the provider’s event bus.
# - **Best for container‑oriented workloads**: GCP Cloud Run gives you fine‑grained control over CPU/memory while still scaling automatically.
# - **Best for minimal operational overhead**: FastAPI Cloud offers the quickest time‑to‑production and built‑in interactive docs, but you pay a subscription fee and have less control over the underlying infrastructure.

# ---

# ## 3. Recommendation Path

# 1. **Prototype** on **FastAPI Cloud** to validate the API design (≈ 30 min deploy, instant Swagger UI) – great for internal demos.
# 2. **Stage** to **GCP Cloud Run** if you need container control and expect sustained traffic; it gives the best trade‑off between cost and performance for Python.
# 3. **Production**:
#    - If your organization is already invested in **AWS**, deploy to **Lambda + API Gateway** using the `serverless` framework.
#    - If you rely on **Azure** services, use **Azure Functions + API Management**.
#    - For a vendor‑agnostic strategy or for teams preferring open‑source tooling, keep the deployment on **FastAPI Cloud** or run the containers in your own Kubernetes cluster.

# ---

# ### Key Takeaway

# FastAPI’s high performance and minimal boilerplate make it an excellent choice across all major clouds. The choice of deployment model should be guided by **cold‑start tolerance, cost predictability, existing cloud investments, and desired level of operational control**. The FastAPI docs confirm the framework’s readiness for any cloud target [Source 3][Source 0] and illustrate that the framework can be quickly deployed to both serverless and container platforms.

# ---