from langchain_groq import ChatGroq
from dotenv import load_dotenv
from pathlib import Path
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

script_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=script_dir / "env.env")


model=ChatGroq(
    model="openai/gpt-oss-120b"
)

# Load the transcript
video_id="aircAruvnKk"
try:
    transcript_list=YouTubeTranscriptApi().fetch(video_id , languages=['en'])

    # Merge it into the plane text
    transcript=" ".join(chunk.text for chunk in transcript_list)
    #print(transcript)

except TranscriptsDisabled :
    # If no transcript is available.
    print("No Caption is available for this video")

# Splliting large text in chuncks for easy retrival

splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

chunks=splitter.create_documents([transcript])

print(f"Total no. of chunks: {len(chunks)}")

# Embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Created the embeddings of the chuncks and stored it in the vector store
vector_store = FAISS.from_documents(chunks, embeddings)

# Asigning the unique index id
vector_store.index_to_docstore_id

# Retriver
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

#print(retriever.invoke('What is neural network'))

# Prompt
prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)

# Fetched only the page content not the metadata or other stuff present in the document
question="How many neurons are in the input layer?"
docs_retrived=retriever.invoke(question)

contex="/n/n".join(doc.page_content for doc in docs_retrived)

#print(contex)

#Final prompt template that we use for the chatbot
final_prompt=prompt.invoke({'context':contex,'question':question})

result=model.invoke(final_prompt)

print(result.content)



