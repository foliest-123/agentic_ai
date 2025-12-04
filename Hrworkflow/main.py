import asyncio
from pypdf import PdfReader
import glob
from langchain_text_splitters import CharacterTextSplitter
import datetime
import os
import re
import json
from openai import OpenAI

splitter = CharacterTextSplitter(chunk_size=512, chunk_overlap=20)


def clean_text(text):
    lines = text.split("\n")
    cleaned = []
    for l in lines:
        l = l.strip()
        if len(l) > 3 and not l.lower().startswith(("page", "copyright", "©")):
            cleaned.append(l)
    return "\n".join(cleaned)


def fix_json(text):
    try:
        return json.loads(text)
    except:
        try:
            return json.loads(text)
        except:
            return {"error": "Unable to parse model response"}


def extract_numeric_experience(exp_string: str) -> float:
    if not exp_string:
        return 0.0
    exp_string = exp_string.lower()
    match_years = re.search(r"(\d+(\.\d+)?)\s*\+?\s*year", exp_string)
    if match_years:
        return float(match_years.group(1))
    match_months = re.search(r"(\d+)\s*month", exp_string)
    if match_months:
        months = float(match_months.group(1))
        return months / 12
    return 0.0


class GroqClient:
    """Wrapper for Groq API via OpenAI SDK"""
    def __init__(self):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY Error")
        self.client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

    def chat(self, messages, temperature: float = 0.2):
        """
        messages: list of dicts [{"role": "user"/"system", "content": "text"}]
        returns parsed JSON or dict with error
        """
        try:
            resp = self.client.responses.create(
                model="openai/gpt-oss-20b",
                input=messages,
                temperature=temperature
            )
            text_output = resp.output_text
            print(text_output)
            return fix_json(text_output)
        except Exception as e:
            return {"error": str(e)}


class ResumeFilter:
    def __init__(self, groqClient: GroqClient, system_prompt: str, user_prompt: str):
        self.groqClient = groqClient
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt

    def read_pdf(self, path: str) -> str:
        # To-Do: Need to implement unwanted text removal
        try:
            reader = PdfReader(path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            return f"Error reading file: {e}"

    def chat(self, prompt, system=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.groqClient.chat(messages)

    async def execute_parallel_chains(self, chunks):
        max_concurrency = 2
        semaphore = asyncio.Semaphore(max_concurrency)
        tasks = []
        status = {}

        for idx, item in enumerate(chunks):
            chunk = item["chunk"]
            file = item["file"]
            status[idx] = "pending"
            tasks.append(
                asyncio.create_task(
                    self._process_chunk_concurrent(idx, semaphore, file, chunk, status)
                )
            )
        results = await asyncio.gather(*tasks)
        return results

    async def _process_chunk_concurrent(self, idx, semaphore, file, chunk, status):
        try:
            status[idx] = "waiting"
            async with semaphore:
                status[idx] = "processing"
                await asyncio.sleep(0)
                extracted = self.chat(chunk, system=self.system_prompt)

                status[idx] = "completed"
                return {"file": file, "result": extracted}
        except Exception as e:
            status[idx] = f"error: {str(e)}"
            return {"file": file, "result": None}

    def process_resumes(self, folder="resumes/*.pdf"):
        files = glob.glob(folder)
        print(f"Found {len(files)} resumes")
        all_chunks = []
        for file in files:
            raw_text = self.read_pdf(file)
            cleaned = clean_text(raw_text)
            resume_chunks = splitter.split_text(cleaned)
            for chunk in resume_chunks:
                all_chunks.append({"file": os.path.basename(file), "chunk": chunk})
        print(f"Total chunks: {len(all_chunks)}")
        return all_chunks


if __name__ == "__main__":
    async def run_parallel_resume_processing():
        system_prompt = """
            You are a resume analyst. Analyze the given resume chunk and strictly return a structured JSON.

            OUTPUT JSON FORMAT:
            {
                "candidate_name": "",       
                "skills": [],              
                "experience": "",           
                "matching_rate": 0,        
                "reason": []  
            }

            Instructions:
            - Extract only the information present in the resume chunk.
            - Include candidate_name if available.
            - Extract all relevant skills mentioned in the resume.
            - Extract total experience.
            - Calculate a matching_rate based on the required skills and experience (0-100).
            - Provide reasons in the "reason" array explaining the matching rate.
            - Return ONLY JSON. Do not include any extra text or explanation.
            """

        user_prompt = """
            Looking for a Data Engineer with 2+ years experience.
            Required Skills: SQL, Python, ETL, AWS, Airflow, Spark.
            """
        groqClient = GroqClient()
        resume_agent = ResumeFilter(
            groqClient=groqClient,
            system_prompt=system_prompt,
            user_prompt=user_prompt
        )
        chunks = resume_agent.process_resumes("resumes/*.pdf")

        start_time = datetime.datetime.now()
        print("\nProcessing Starting at... ", start_time)

        results = await resume_agent.execute_parallel_chains(chunks)

        end_time = datetime.datetime.now()
        total_minutes = (end_time - start_time).total_seconds() / 60

        for r in results:
            print("\nFILE:", r["file"])
            print(json.dumps(r["result"], indent=2))
            print("------------------------------------")

        print("\nProcessing Ending at... ", end_time)
        print(f"\nTotal Processing Time: {total_minutes:.2f} minutes")

    asyncio.run(run_parallel_resume_processing())



#Sample output
# Found 5 resumes
# Total chunks: 5

# Processing Starting at...  2025-12-04 22:06:30.319683
# {
#   "candidate_name": "Arjun Patel",
#   "skills": [
#     "Python",
#     "PySpark",
#     "SQL",
#     "AWS",
#     "Kafka",
#     "Airflow",
#     "Redshift"
#   ],
#   "experience": "3+ years",
#   "matching_rate": 95,
#   "reason": [
#     "Candidate has 3+ years of experience as a Data Engineer.",
#     "All core skills required for a typical Data Engineer role are present.",
#     "Experience includes building ETL pipelines with PySpark and Airflow.",
#     "Hands‑on work with AWS services (S3, Glue, Lambda, Redshift).",
#     "Proficiency in streaming with Kafka and data warehousing with Redshift.",
#     "Demonstrated SQL performance tuning and automated reporting."
#   ]
# }
# {
#   "candidate_name": "Sneha Ramesh",
#   "skills": [
#     "PostgreSQL",
#     "MySQL",
#     "Linux",
#     "Shell Scripting",
#     "Query Tuning",
#     "Replication"
#   ],
#   "experience": "4+ years",
#   "matching_rate": 100,
#   "reason": [
#     "Candidate has over 4 years of direct DBA experience.",
#     "Skills listed match core DBA responsibilities (PostgreSQL, MySQL, replication, query tuning).",
#     "Experience includes high availability setup and migration support, aligning with typical DBA requirements.",
#     "All key technical skills are present, indicating a strong fit."
#   ]
# }
# {"candidate_name":"Rohan Sharma","skills":["Python","SQL","Airflow","Docker","Git"],"experience":"2.5 years","matching_rate":80,"reason":["Candidate has core programming skills (Python, SQL) required for data engineering roles","Experience in building Airflow pipelines aligns with data pipeline responsibilities","Docker and Git experience supports modern DevOps practices","Total experience of 2.5 years is sufficient for entry‑to‑mid level data engineering positions","Overall skill set and experience match typical data engineering job requirements"]}
# {
#     "candidate_name": "Kavya K",
#     "skills": ["Hadoop", "Spark", "Hive", "HDFS", "Sqoop", "Kafka", "Python"],
#     "experience": "3.8 years",
#     "matching_rate": 95,
#     "reason": [
#         "Candidate possesses all core skills required for a Big Data Engineer role.",
#         "Experience of 3.8 years aligns well with typical industry expectations of 3-5 years.",
#         "Demonstrated expertise in Hadoop ecosystem, distributed systems, and ETL pipelines."
#     ]
# }
# {
#   "candidate_name": "Sanjay Kumar",
#   "skills": [
#     "Azure Data Factory",
#     "ADLS",
#     "SQL",
#     "Python",
#     "Databricks",
#     "Cosmos DB"
#   ],
#   "experience": "5+ years",
#   "matching_rate": 90,
#   "reason": [
#     "Candidate has over 5 years of experience in Azure data services, matching typical senior-level requirements.",
#     "All key Azure data platform skills (Data Factory, ADLS, Cosmos DB, SQL) are listed.",
#     "Python and Databricks experience adds value for modern data engineering roles.",
#     "Experience with both cloud and on-prem ETL tools (Informatica) demonstrates versatility."
#   ]
# }

# FILE: resume_1.pdf
# {
#   "candidate_name": "Arjun Patel",
#   "skills": [
#     "Python",
#     "PySpark",
#     "SQL",
#     "AWS",
#     "Kafka",
#     "Airflow",
#     "Redshift"
#   ],
#   "experience": "3+ years",
#   "matching_rate": 95,
#   "reason": [
#     "Candidate has 3+ years of experience as a Data Engineer.",
#     "All core skills required for a typical Data Engineer role are present.",
#     "Experience includes building ETL pipelines with PySpark and Airflow.",
#     "Hands\u2011on work with AWS services (S3, Glue, Lambda, Redshift).",
#     "Proficiency in streaming with Kafka and data warehousing with Redshift.",
#     "Demonstrated SQL performance tuning and automated reporting."
#   ]
# }
# ------------------------------------

# FILE: resume_2.pdf
# {
#   "candidate_name": "Sneha Ramesh",
#   "skills": [
#     "PostgreSQL",
#     "MySQL",
#     "Linux",
#     "Shell Scripting",
#     "Query Tuning",
#     "Replication"
#   ],
#   "experience": "4+ years",
#   "matching_rate": 100,
#   "reason": [
#     "Candidate has over 4 years of direct DBA experience.",
#     "Skills listed match core DBA responsibilities (PostgreSQL, MySQL, replication, query tuning).",
#     "Experience includes high availability setup and migration support, aligning with typical DBA requirements.",
#     "All key technical skills are present, indicating a strong fit."
#   ]
# }
# ------------------------------------

# FILE: resume_3.pdf
# {
#   "candidate_name": "Rohan Sharma",
#   "skills": [
#     "Python",
#     "SQL",
#     "Airflow",
#     "Docker",
#     "Git"
#   ],
#   "experience": "2.5 years",
#   "matching_rate": 80,
#   "reason": [
#     "Candidate has core programming skills (Python, SQL) required for data engineering roles",
#     "Experience in building Airflow pipelines aligns with data pipeline responsibilities",
#     "Docker and Git experience supports modern DevOps practices",
#     "Total experience of 2.5 years is sufficient for entry\u2011to\u2011mid level data engineering positions",
#     "Overall skill set and experience match typical data engineering job requirements"
#   ]
# }
# ------------------------------------

# FILE: resume_4.pdf
# {
#   "candidate_name": "Kavya K",
#   "skills": [
#     "Hadoop",
#     "Spark",
#     "Hive",
#     "HDFS",
#     "Sqoop",
#     "Kafka",
#     "Python"
#   ],
#   "experience": "3.8 years",
#   "matching_rate": 95,
#   "reason": [
#     "Candidate possesses all core skills required for a Big Data Engineer role.",
#     "Experience of 3.8 years aligns well with typical industry expectations of 3-5 years.",
#     "Demonstrated expertise in Hadoop ecosystem, distributed systems, and ETL pipelines."
#   ]
# }
# ------------------------------------

# FILE: resume_5.pdf
# {
#   "candidate_name": "Sanjay Kumar",
#   "skills": [
#     "Azure Data Factory",
#     "ADLS",
#     "SQL",
#     "Python",
#     "Databricks",
#     "Cosmos DB"
#   ],
#   "experience": "5+ years",
#   "matching_rate": 90,
#   "reason": [
#     "Candidate has over 5 years of experience in Azure data services, matching typical senior-level requirements.",
#     "All key Azure data platform skills (Data Factory, ADLS, Cosmos DB, SQL) are listed.",
#     "Python and Databricks experience adds value for modern data engineering roles.",
#     "Experience with both cloud and on-prem ETL tools (Informatica) demonstrates versatility."
#   ]
# }
# ------------------------------------

# Processing Ending at...  2025-12-04 22:06:41.536165

# Total Processing Time: 0.19 minutes