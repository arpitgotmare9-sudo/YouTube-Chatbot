from langchain_groq import ChatGroq
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

script_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=script_dir / "env.env")


model=ChatGroq(
    model="openai/gpt-oss-120b"
)

