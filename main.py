import os
import uuid
from pathlib import Path
from dotenv import load_dotenv
from unstructured.partition.pdf import partition_pdf    
from langchain_groq import ChatGroq 
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_classic.storage import InMemoryStore
from langchain_classic.retrievers import MultiVectorRetriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import HumanMessage
from base64 import b64decode
import base64
from io import BytesIO
from PIL import Image

project_dir = Path(__file__).resolve().parent
load_dotenv(project_dir / ".env")

groq_key = os.getenv("GROQ_API_KEY", "").strip()
if not groq_key or groq_key == "your_groq_api_key_here":
    raise SystemExit("Set GROQ_API_KEY in .env before running. See .env.example.")

file_path = project_dir / "content" / "test.pdf"
if not file_path.is_file():
    raise SystemExit(f"PDF not found: {file_path}")

#partitioning the pdf
chunks = partition_pdf(

    filename = str(file_path),
    infer_table_structure = True,   #extract tables
    strategy = "hi_res",   #mandatory if you need to extract tables

    extract_image_block_types = ["Image"],  #add "Table" to get the tables as images
    extract_image_block_to_payload = True, #if true, it will extract base64 for API usage and this is mandatory for llm to read

    #partition format
    chunking_strategy = "by_title",
    max_characters = 10000,
    combine_text_under_n_chars = 2000,
    new_after_n_chars = 6000

)

print(len(chunks)) # verify if the chunk has been partitioned correctly. 

#extracting the chunks
tables = [] # stores all tables
texts  = [] # stores all texts

for chunk in chunks:

    if "Table" in str(type(chunk)):

        tables.append(chunk) #append all tabels into tabels[]

    if "CompositeElement" in str(type(chunk)):

        texts.append(chunk) #appends all texts into texts[]

def get_images_base64(chunks):

    images_b64 = [] #stores all images temporary

    for chunk in chunks:

        if "CompositeElement" in str(type(chunk)):

            chunk_elements = chunk.metadata.orig_elements #gets all the meta data

            for element in chunk_elements:

                if "Image" in str(type(element)):

                    images_b64.append(element.metadata.image_base64) #append all the images into images_b64[]

    return images_b64

images = get_images_base64(chunks) #stores all images permanently

#Prints the image
def display_base64_image(base64_code):

    missing_padding = len(base64_code) % 4

    if missing_padding:

        base64_code += "=" * (4 - missing_padding)
        
    image_data = base64.b64decode(base64_code)
    image = Image.open(BytesIO(image_data))
    
    # Opens the image in operating system's default viewer
    image.show()

#summary of all the data
##prompt
prompt_text = """

You are an assistant tasked with summarizing tables and text.
Give a concise summary of the table or text.

Respond only with the summary, no additionnal comment.
Do not start your message by saying "Here is a summary" or anything like that.
Just give the summary as it is.

Table or text chunk: {element}

"""

prompt = ChatPromptTemplate.from_template(prompt_text)

##summarize chain
model = ChatGroq(temperature = 0.5, model = "openai/gpt-oss-20b")
summarize_chain = {"element" : lambda x : x} | prompt | model | StrOutputParser()

##summarize text
text_summaries = summarize_chain.batch(texts, {"max_concurrency" : 3})

##summarize tables
tables_html = [table.metadata.text_as_html for table in tables]
table_summmaries = summarize_chain.batch(tables_html, {"max_concurrency" : 3})

#summarize images
prompt_template = """Describe the image in detail. For context,
                  the image is part of a research paper explaining the transformers
                  architecture. Be specific about graphs, such as bar plots."""

messages = [
    (
        "user",
        [
            {"type": "text", "text": prompt_template},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,{image}"},
            },
        ],
    )
]

prompt = ChatPromptTemplate.from_messages(messages)

model = ChatGroq(temperature = 0 ,model = "qwen/qwen3.8-27b", max_tokens = 700)

chain = {"image": lambda x : x} | prompt | model | StrOutputParser()

image_summaries = chain.batch(images)

#print(image_summaries) #used to test the code block for image summary.

#Create Vector store
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(collection_name = "rag_for_pdf", embedding_function = embeddings)

store = InMemoryStore()
id_key = "doc_id"

retriever = MultiVectorRetriever(

    vectorstore = vectorstore,
    docstore = store,
    id_key = id_key

)

#Load Data
#Load texts
doc_ids = [str(uuid.uuid4()) for _ in texts]

summary_texts = [

    Document(page_content = summary, metadata = {id_key : doc_ids[i]}) for i, summary in enumerate(text_summaries)

]

retriever.vectorstore.add_documents(summary_texts)
retriever.docstore.mset(list(zip(doc_ids, texts)))

#Load tables
table_ids = [str(uuid.uuid4()) for _ in tables]

summary_tables = [

    Document(page_content = summary, metadata = {id_key : table_ids[i]}) for i, summary in enumerate(table_summmaries)

]

retriever.vectorstore.add_documents(summary_tables)
retriever.docstore.mset(list(zip(table_ids, tables)))

#Load Images summaries
img_ids = [str(uuid.uuid4()) for _ in images]

summary_img = [

    Document(page_content = summary, metadata = {id_key : img_ids[i]}) for i, summary in enumerate(image_summaries)

]

retriever.vectorstore.add_documents(summary_img)
retriever.docstore.mset(list(zip(img_ids, images)))

'''
#Retrieve test
docs = retriever.invoke(

    "who are the authors of the paper?"

)

#for doc in docs:

    print(str(doc) + "\n\n" + "-" * 80)
'''

#RAG Pipeline
def parse_docs(docs):

    """Split base64-encoded images and texts"""

    b64  = []
    text = []

    for doc in docs:

        try:

            b64decode(doc)
            b64.append(doc)

        except Exception as error:

            text.append(doc)

    return {"images" : b64, "texts" : text}

def build_prompt(kwargs):

    docs_by_type  = kwargs["context"]
    user_question = kwargs["question"]

    context_text = ""

    if len(docs_by_type["texts"]) > 0:

        for text_element in docs_by_type["texts"]:

            context_text += text_element.text

    prompt_template = f"""

    Answer the question based only on the following context, which can include text, tables, and the below image.
    Context: {context_text}
    Question: {user_question}

    """

    prompt_content = [{"type" : "text", "text" : prompt_template}]

    if len(docs_by_type["images"]) > 0:

        for image in docs_by_type["images"]:

            prompt_content.append(

                {

                    "type" : "image_url",
                    "image_url" : {"url" : f"data:image/jpeg;base64,{image}"},
                    
                }
            )

    return ChatPromptTemplate.from_messages(
        [ 

            HumanMessage(content = prompt_content),
        
        ]
    )

chain = (

    {

        "context" : retriever | RunnableLambda(parse_docs),
        "question" : RunnablePassthrough(),

    }
    |RunnableLambda(build_prompt)
    |ChatGroq(model = "qwen/qwen3.8-27b")
    |StrOutputParser()

)

chain_with_sources = {

    "context"  : retriever | RunnableLambda(parse_docs),
    "question" : RunnablePassthrough()

} |RunnablePassthrough.assign(

    response = (

        RunnableLambda(build_prompt) | ChatGroq(model = "qwen/qwen3.8-27b") | StrOutputParser()

    )
)

while True:

    question = input("Enter your question: ")

    #menu
    print("""
        
        0.Exit
        1.Get your answer with source
        2.Get your answer without source
            
    """)

    try:

        choice = int(input("Enter your choice: "))

    except ValueError:

        print("Value Error: Please enter a valid value")

        continue
    
    if choice < 0 or choice > 2:

        print("Invalid Option")

        continue

    match choice:

        case 0: 

            print("Exiting the code!")

            break

        case 1:

            response = chain_with_sources.invoke(question)

            print("Response: ", response["response"])

            print("\n\nContext:")

            for text in response["context"]["texts"]:

                print(text.text)
                print("Page number: ", text.metadata.page_number)
                print("\n" + "-"*50 + "\n")

            for image in response["context"]["images"]:

                display_base64_image(image)
            
        case 2:

            response = chain_with_sources.invoke(question)

            print("Response: ", response["response"])

            image_keywords = ["image", "show", "picture", "figure", "diagram", "plot", "see"]

            if any(keyword in question.lower() for keyword in image_keywords):

                if len(response["context"]["images"]) > 0:

                    print("\n[Opening requested image...]")

                    for image in response["context"]["images"]:

                        display_base64_image(image)

                else:

                    print("\n[No image found in the retrieved context to display.]")