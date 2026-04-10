from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import os
import gradio as gr


retriever = None
def process_document(file_path):
    global retriever
    ext = os.path.splitext(file_path.name)[1].lower()
    
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        loader = TextLoader(file_path)
    
    docs= loader.load()
    splitter = RecursiveCharacterTextSplitter()
    chunks = splitter.split_documents(docs)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectordb = Chroma.from_documents(chunks, embeddings)
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    return "Resume uploaded and processed successfully "

llm = OllamaLLM(model="mistral")
prompt = ChatPromptTemplate.from_messages([
    ("system", 
    "You are an AI assistant that answers ONLY using the provided documents. "
     "If the documents do not explicitly state the answer, reply with exactly: 'I don't know'."
     "YOU ARE NOT TO CLAIM FACTS BY YOURSELF THAT ARE NEVER MENTIONED IN THE DOCUMENTS."
     "YOU MUST MAKE SURE THAT YOUR REPLY DOES NOT DEFY THE INFO IN THE DOCUMENT EVEN IN THE SLIGHTEST"),
    ("user", 
     "Documents:\n{context}\n\n"
     "Question: {input}\n\n"
     "Answer:")
])

def chatbot(query):
    global retriever
    if retriever is None:
        return " Please upload a resume first."
    doc_chain = create_stuff_documents_chain(llm, prompt)
    qa_chain = create_retrieval_chain(retriever, doc_chain)
    response = qa_chain.invoke({"input": query})
    return response["answer"]

with gr.Blocks(title="Resume Icebreaker Bot") as demo:
    gr.Markdown("##  Resume-based Icebreaker Bot")

    with gr.Row():
        with gr.Column():
            file_upload = gr.File(label="Upload Resume (PDF, DOCX, TXT)", type="filepath")
            upload_status = gr.Textbox(label="Status", interactive=False)

    file_upload.change(process_document, inputs=file_upload, outputs=upload_status)

    with gr.Row():
        with gr.Column():
            question = gr.Textbox(label="Your Question", placeholder="Ask something about the person", lines=2)
            submit_btn = gr.Button("Submit", variant="primary")
            answer = gr.Textbox(label="Response", placeholder="Model response", lines=8)

    question.submit(chatbot, inputs=question, outputs=answer)
    submit_btn.click(chatbot, inputs=question, outputs=answer)

demo.launch()