import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

_client = None

def get_groq_client():
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable is missing or empty.")
        _client = Groq(api_key=api_key)
    return _client


def explain_intrusion(context):
    try:
        client = get_groq_client()
        prompt = f"""
You are an expert cybersecurity analyst working in a Security Operations Center (SOC).

Your job is to analyze network behavior using retrieved threat intelligence.

Use ONLY the context provided below to answer.

---------------------
CONTEXT:
{context}
---------------------

Provide your response in this EXACT structured format:

Attack Type:
Risk Level: (Low / Medium / High)

Explanation:
(Explain clearly what is happening and why it is risky)

Indicators:
(List key signs from the data)

Prevention:
(Concrete steps to mitigate the threat)
"""

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a precise cybersecurity expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3  # 🔥 more deterministic = better for projects
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"⚠️ AI Explanation Failed: {str(e)}"